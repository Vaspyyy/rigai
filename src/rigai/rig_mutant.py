"""§8.1 RigMutant: Inverted RigSolver Mutation-Score Auditor & Oracle Integrity Gate.

Mechanizes Weak Oracle Trap prevention:
1. Reuses `generate_semantic_mutations` in reverse against a verified Rig body (+ explicit
   kernel bounds-check drop & early-guard drop mutants) across 8 physical 5800X cores.
2. Compiles & executes each mutant against the target oracle (`run_oracle` or custom outer
   oracle); skips non-compiling mutants so compile errors never inflate kill rate.
3. For every surviving mutant `f'_k`, runs a ~1 ms native compiled Rig differential fuzzer
   comparing `(f, f'_k)` over edge + pseudorandom inputs to separate equivalent mutants
   (e.g. `le.i64 %n, 0` vs `lt.i64 %n, 1`) from genuine oracle blind spots, extracting a
   concrete disagreeing input `x_diff` and a ~25-token Frontier disambiguation ping!
4. Enforces `true_kill_rate >= min_kill_rate` (default 0.90).
"""

from __future__ import annotations

import concurrent.futures
import re
import struct
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from rigai.compiler import (
    VerifierInfraError,
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    run_sandboxed_binary,
)
from rigai.oracles import run_oracle
from rigai.rig_solver import SemanticCandidate, generate_semantic_mutations
from rigai.rig_source import RigSourceError, parse_functions, replace_function_body


@dataclass(frozen=True)
class MutantSurvivor:
    op_desc: str
    guilty_lines: tuple[int, ...]
    classification: str  # "non_equivalent" | "likely_equivalent" | "unclassified"
    diff_input: dict[str, Any] | None = None
    orig_val: Any = None
    mut_val: Any = None
    disambiguation_ping: str | None = None
    fuzz_ms: float = 0.0


@dataclass(frozen=True)
class RigMutantAuditReport:
    fn_name: str
    check_name: str
    mutants_generated: int
    mutants_compiled: int
    mutants_killed: int
    survivors_total: int
    survivors_equivalent: int
    survivors_non_equivalent: int
    survivors_unclassified: int
    raw_kill_rate: float
    true_kill_rate: float  # killed / (killed + non_equivalent + unclassified)
    passed_gate: bool
    min_kill_rate: float
    elapsed_ms: float
    survivors: tuple[MutantSurvivor, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extra_guard_mutants(body: str, is_kernel: bool) -> list[SemanticCandidate]:
    """Add high-value security/boundary mutants (dropped GPU bounds check / empty guard)."""
    lines = body.strip("\n").splitlines()
    extras: list[SemanticCandidate] = []
    for idx, ln in enumerate(lines):
        # Drop conditional branch guard (`br %cond, t, f` -> `br f` or `br t`)
        m = re.match(
            r"^(\s+)br\s+%[A-Za-z_][A-Za-z0-9_]*\s*,\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*,\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$",
            ln,
        )
        if m and (is_kernel or idx <= 3):
            indent, t1, t2 = m.group(1), m.group(2), m.group(3)
            # Only drop guard when target takes no block params that aren't already supplied
            for tag, tgt in (("drop_guard_true", t1), ("drop_guard_false", t2)):
                nl = list(lines)
                nl[idx] = f"{indent}br {tgt}"
                extras.append(
                    SemanticCandidate(
                        op_desc=f"{tag}@L{idx+1}",
                        body="\n" + "\n".join(nl) + "\n",
                        guilty_lines=(idx + 1,),
                        priority=1,
                    )
                )
    return extras


# ---------------------------------------------------------------------------
# 1 ms Native Rig Differential Equivalent-Mutant Filter
# ---------------------------------------------------------------------------

def _clone_function_text(orig_fn_text: str, fn_name: str, clone_name: str, mut_body: str) -> str:
    """Create a renamed clone `fn <clone_name>(...)` carrying `mut_body`."""
    # Replace header name
    cloned = re.sub(
        rf"^((?:kernel\s+)?fn\s+){re.escape(fn_name)}(\s*\()",
        rf"\g<1>{clone_name}\g<2>",
        orig_fn_text,
        count=1,
        flags=re.MULTILINE,
    )
    # Replace body via replace_function_body on standalone snippet
    # Also rewrite self-recursive calls to `clone_name`
    mut_b = re.sub(rf"\bcall\s+{re.escape(fn_name)}\s*\(", f"call {clone_name}(", mut_body)
    cloned, _ = replace_function_body(cloned, clone_name, mut_b)
    return cloned


def _has_loop_or_div(body: str) -> tuple[bool, bool]:
    """Detect whether a Rig body has backward/loop branches or integer div/rem."""
    has_loop = False
    seen_labels: set[str] = set()
    for ln in body.splitlines():
        s = ln.strip()
        lm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\([^)]*\))?:\s*$", s)
        if lm:
            seen_labels.add(lm.group(1))
        elif s.startswith("br "):
            for tgt in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", s[3:]):
                if tgt in seen_labels:
                    has_loop = True
    has_div = bool(re.search(r"\b(?:sdiv|udiv|div|srem|urem|rem)\.(?:i64|i32)\b", body))
    return has_loop, has_div


def _build_scalar_int_diff_driver(
    fname: str,
    fn_name: str,
    clone_name: str,
    param_types: tuple[str, ...],
    ret_type: str,
    *,
    has_loop: bool = False,
    n_iters: int = 1024,
) -> str:
    """Emit a ~1 ms native Rig differential fuzzer over edge + xorshift64 scalar int inputs."""
    if has_loop:
        edges = [
            0, 1, -1, 2, -2, 3, -3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32,
            63, 64, -7, -8, -16, -32, 100, 127, 128, 255, 256,
        ]
    else:
        edges = [
            0, 1, -1, 2, -2, 3, -3, 4, 7, 8, 15, 16, 31, 32, 63, 64,
            127, 128, 255, 256, -128, -256, 1000, -1000,
            2147483647, -2147483648, 9223372036854775807, -9223372036854775808,
        ]
    n_edges = len(edges)
    arity = len(param_types)
    arg_setup: list[str] = []
    call_args: list[str] = []
    store_args: list[str] = []
    for k, pt in enumerate(param_types):
        arg_setup.append(f"  %sh{k}_1: i64 = shl.i64 %s{k}, 13:i64")
        arg_setup.append(f"  %sx{k}_1: i64 = xor.i64 %s{k}, %sh{k}_1")
        arg_setup.append(f"  %sh{k}_2: i64 = shr.i64 %sx{k}_1, 7:i64")
        arg_setup.append(f"  %sx{k}_2: i64 = xor.i64 %sx{k}_1, %sh{k}_2")
        arg_setup.append(f"  %sh{k}_3: i64 = shl.i64 %sx{k}_2, 17:i64")
        arg_setup.append(f"  %s{k+1}: i64 = xor.i64 %sx{k}_2, %sh{k}_3")
        arg_setup.append(f"  %eidx{k}: i64 = urem.i64 %s{k+1}, {n_edges}:i64")
        arg_setup.append(f"  %eoff{k}: i64 = mul.i64 %eidx{k}, 8:i64")
        arg_setup.append(f"  %ep{k}: ptr = ptradd.ptr %etbl, %eoff{k}")
        arg_setup.append(f"  %ev{k}: i64 = load.i64 %ep{k}")
        if has_loop:
            # Keep random inputs bounded to [-128, 127] so looping functions finish in <1 ms
            arg_setup.append(f"  %rm{k}: i64 = and.i64 %s{k+1}, 255:i64")
            arg_setup.append(f"  %rv{k}: i64 = sub.i64 %rm{k}, 128:i64")
            arg_setup.append(f"  %raw{k}: i64 = select.i64 %use_edge, %ev{k}, %rv{k}")
        else:
            arg_setup.append(f"  %raw{k}: i64 = select.i64 %use_edge, %ev{k}, %s{k+1}")
        if pt == "i32":
            arg_setup.append(f"  %a{k}: i32 = trunc.i32 %raw{k}")
            arg_setup.append(f"  %a{k}_log: i64 = sext.i64 %a{k}")
        else:
            arg_setup.append(f"  %a{k}: i64 = add.i64 %raw{k}, 0:i64")
            arg_setup.append(f"  %a{k}_log: i64 = add.i64 %a{k}, 0:i64")
        call_args.append(f"%a{k}")
        store_args.append(f"  %op_{k}: ptr = ptradd.ptr %out, {k * 8}:i64")
        store_args.append(f"  store.i64 %op_{k}, %a{k}_log")

    args_csv = ", ".join(call_args)
    if ret_type == "bool":
        call_cmp = (
            f"  %o0: bool = call {fn_name}({args_csv})\n"
            f"  %m0: bool = call {clone_name}({args_csv})\n"
            f"  %o_log: i64 = zext.i64 %o0\n"
            f"  %m_log: i64 = zext.i64 %m0\n"
            f"  %diff: bool = ne.i64 %o_log, %m_log"
        )
    elif ret_type == "i32":
        call_cmp = (
            f"  %o0: i32 = call {fn_name}({args_csv})\n"
            f"  %m0: i32 = call {clone_name}({args_csv})\n"
            f"  %o_log: i64 = sext.i64 %o0\n"
            f"  %m_log: i64 = sext.i64 %m0\n"
            f"  %diff: bool = ne.i64 %o_log, %m_log"
        )
    else:
        call_cmp = (
            f"  %o_log: i64 = call {fn_name}({args_csv})\n"
            f"  %m_log: i64 = call {clone_name}({args_csv})\n"
            f"  %diff: bool = ne.i64 %o_log, %m_log"
        )

    out_words = arity + 2
    out_bytes = out_words * 8
    store_args.append(f"  %op_o: ptr = ptradd.ptr %out, {arity * 8}:i64")
    store_args.append("  store.i64 %op_o, %o_log")
    store_args.append(f"  %op_m: ptr = ptradd.ptr %out, {(arity + 1) * 8}:i64")
    store_args.append("  store.i64 %op_m, %m_log")

    return f"""import "{fname}"

data EDGES: i64 [ {', '.join(str(x) for x in edges)} ]

fn main() -> i64 {{
entry:
  %etbl: ptr = data EDGES
  %out: ptr = alloca {out_bytes}:i64
  br loop(0:i64, 88172645463325252:i64)
loop(%i: i64, %s0: i64):
  %use_edge: bool = lt.i64 %i, 384:i64
{chr(10).join(arg_setup)}
{call_cmp}
  br %diff, found, cont
found:
{chr(10).join(store_args)}
  %nw: i64 = syscall 1:i64, 1:i64, %out, {out_bytes}:i64
  ret 42:i64
cont:
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n_iters}:i64
  br %more, loop(%i2, %s{arity}), eq_done
eq_done:
  ret 0:i64
}}
"""


def _build_scalar_float_diff_driver(
    fname: str,
    fn_name: str,
    clone_name: str,
    param_types: tuple[str, ...],
    ret_type: str,
) -> str:
    """Emit a ~1 ms native Rig differential fuzzer over diverse f32/f64 inputs."""
    vals = [-10.0, -3.5, -1.0, -0.5, -0.0, 0.0, 0.25, 0.5, 1.0, 2.5, 4.0, 10.0]
    arity = len(param_types)
    n_vals = len(vals)
    arg_setup: list[str] = []
    call_args: list[str] = []
    store_args: list[str] = []
    for k, pt in enumerate(param_types):
        arg_setup.append(f"  %sh{k}_1: i64 = shl.i64 %s{k}, 13:i64")
        arg_setup.append(f"  %sx{k}_1: i64 = xor.i64 %s{k}, %sh{k}_1")
        arg_setup.append(f"  %sh{k}_2: i64 = shr.i64 %sx{k}_1, 7:i64")
        arg_setup.append(f"  %s{k+1}: i64 = xor.i64 %sx{k}_1, %sh{k}_2")
        arg_setup.append(f"  %idx{k}: i64 = urem.i64 %s{k+1}, {n_vals}:i64")
        arg_setup.append(f"  %off{k}: i64 = mul.i64 %idx{k}, 8:i64")
        arg_setup.append(f"  %vp{k}: ptr = ptradd.ptr %ftbl, %off{k}")
        arg_setup.append(f"  %vd{k}: f64 = load.f64 %vp{k}")
        if pt == "f32":
            arg_setup.append(f"  %a{k}: f32 = fptrunc.f32 %vd{k}")
        elif pt == "f64":
            arg_setup.append(f"  %a{k}: f64 = add.f64 %vd{k}, 0.0:f64")
        elif pt == "i32":
            arg_setup.append(f"  %a{k}: i32 = fptosi.i32 %vd{k}")
        else:
            arg_setup.append(f"  %a{k}: i64 = fptosi.i64 %vd{k}")
        call_args.append(f"%a{k}")
        store_args.append(f"  %op_{k}: ptr = ptradd.ptr %out, {k * 8}:i64")
        store_args.append(f"  store.f64 %op_{k}, %vd{k}")

    args_csv = ", ".join(call_args)
    if ret_type == "f32":
        call_cmp = (
            f"  %o0: f32 = call {fn_name}({args_csv})\n"
            f"  %m0: f32 = call {clone_name}({args_csv})\n"
            f"  %od: f64 = fpext.f64 %o0\n"
            f"  %md: f64 = fpext.f64 %m0\n"
            f"  %subv: f64 = sub.f64 %od, %md\n"
            f"  %absv: f64 = abs.f64 %subv\n"
            f"  %diff: bool = gt.f64 %absv, 0.0001:f64"
        )
    elif ret_type == "f64":
        call_cmp = (
            f"  %od: f64 = call {fn_name}({args_csv})\n"
            f"  %md: f64 = call {clone_name}({args_csv})\n"
            f"  %subv: f64 = sub.f64 %od, %md\n"
            f"  %absv: f64 = abs.f64 %subv\n"
            f"  %diff: bool = gt.f64 %absv, 0.0001:f64"
        )
    elif ret_type == "bool":
        call_cmp = (
            f"  %o0: bool = call {fn_name}({args_csv})\n"
            f"  %m0: bool = call {clone_name}({args_csv})\n"
            f"  %oi: i64 = zext.i64 %o0\n"
            f"  %mi: i64 = zext.i64 %m0\n"
            f"  %od: f64 = sitofp.f64 %oi\n"
            f"  %md: f64 = sitofp.f64 %mi\n"
            f"  %diff: bool = ne.i64 %oi, %mi"
        )
    else:
        call_cmp = (
            f"  %oi: i64 = call {fn_name}({args_csv})\n"
            f"  %mi: i64 = call {clone_name}({args_csv})\n"
            f"  %od: f64 = sitofp.f64 %oi\n"
            f"  %md: f64 = sitofp.f64 %mi\n"
            f"  %diff: bool = ne.i64 %oi, %mi"
        )

    out_words = arity + 2
    out_bytes = out_words * 8
    store_args.append(f"  %op_o: ptr = ptradd.ptr %out, {arity * 8}:i64")
    store_args.append("  store.f64 %op_o, %od")
    store_args.append(f"  %op_m: ptr = ptradd.ptr %out, {(arity + 1) * 8}:i64")
    store_args.append("  store.f64 %op_m, %md")

    return f"""import "{fname}"

data FVALS: f64 [ {', '.join(str(x) for x in vals)} ]

fn main() -> i64 {{
entry:
  %ftbl: ptr = data FVALS
  %out: ptr = alloca {out_bytes}:i64
  br loop(0:i64, 1234567891234567:i64)
loop(%i: i64, %s0: i64):
{chr(10).join(arg_setup)}
{call_cmp}
  br %diff, found, cont
found:
{chr(10).join(store_args)}
  %nw: i64 = syscall 1:i64, 1:i64, %out, {out_bytes}:i64
  ret 42:i64
cont:
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, 512:i64
  br %more, loop(%i2, %s{arity}), eq_done
eq_done:
  ret 0:i64
}}
"""


def _build_ptr_diff_driver(
    fname: str,
    fn_name: str,
    clone_name: str,
    param_types: tuple[str, ...],
    ret_type: str,
    *,
    allow_negative_len: bool = True,
) -> str:
    """Emit a ~1 ms native Rig differential fuzzer for pointer+scalar buffer functions."""
    lens = [-2, -1, 0, 1, 2, 3, 4, 7, 8] if allow_negative_len else [0, 1, 2, 3, 4, 7, 8]
    fvals = [0.0, 0.25, -0.5, 1.0, 0.01, -1.5]
    # 64 diverse finite f32 values (256 bytes) — also clean non-zero u8 & i64 patterns
    init_f32 = [
        0.0, 1.0, -2.0, 3.0, -4.0, 0.25, -0.5, 1.5,
        -0.75, 2.5, 0.125, -3.5, 4.0, -1.25, 0.5, 0.0,
        -0.25, 1.75, -2.25, 0.75, 3.25, -0.125, 2.0, -1.0,
        0.375, -1.5, 2.75, -3.0, 0.625, 1.25, -0.875, 5.0,
    ]
    buf_bytes = 256  # 64 f32s / 32 i64s / 256 u8s (plenty for n<=8, rows<=8*cols<=8)
    buf_words = buf_bytes // 8  # 32 i64 words
    ptr_indices = [k for k, t in enumerate(param_types) if t == "ptr"]
    int_indices = [k for k, t in enumerate(param_types) if t in ("i64", "i32")]
    flt_indices = [k for k, t in enumerate(param_types) if t in ("f32", "f64")]

    allocs: list[str] = []
    copy_lines: list[str] = []
    cmp_lines: list[str] = []
    for k in ptr_indices:
        allocs.append(f"  %po_{k}: ptr = alloca {buf_bytes}:i64")
        allocs.append(f"  %pm_{k}: ptr = alloca {buf_bytes}:i64")
        copy_lines.append(f"  %co_{k}: ptr = ptradd.ptr %po_{k}, %cp_off")
        copy_lines.append(f"  %cm_{k}: ptr = ptradd.ptr %pm_{k}, %cp_off")
        copy_lines.append(f"  store.i64 %co_{k}, %seed_w")
        copy_lines.append(f"  store.i64 %cm_{k}, %seed_w")
        cmp_lines.append(f"  %mo_{k}: ptr = ptradd.ptr %po_{k}, %mc_off")
        cmp_lines.append(f"  %mm_{k}: ptr = ptradd.ptr %pm_{k}, %mc_off")
        cmp_lines.append(f"  %vo_{k}: i64 = load.i64 %mo_{k}")
        cmp_lines.append(f"  %vm_{k}: i64 = load.i64 %mm_{k}")
        cmp_lines.append(f"  %md_{k}: bool = ne.i64 %vo_{k}, %vm_{k}")
        cmp_lines.append(f"  %mem_diff_{k}: bool = or.bool %mem_diff_prev_{k}, %md_{k}")

    # Chain memory diff booleans cleanly
    chained_cmp: list[str] = ["  %mem_diff_init: bool = eq.i64 0:i64, 1:i64"]
    prev_b = "%mem_diff_init"
    for k in ptr_indices:
        chained_cmp.append(f"  %mo_{k}: ptr = ptradd.ptr %po_{k}, %mc_off")
        chained_cmp.append(f"  %mm_{k}: ptr = ptradd.ptr %pm_{k}, %mc_off")
        chained_cmp.append(f"  %vo_{k}: i64 = load.i64 %mo_{k}")
        chained_cmp.append(f"  %vm_{k}: i64 = load.i64 %mm_{k}")
        chained_cmp.append(f"  %md_{k}: bool = ne.i64 %vo_{k}, %vm_{k}")
        chained_cmp.append(f"  %mem_diff_{k}: bool = or.bool {prev_b}, %md_{k}")
        prev_b = f"%mem_diff_{k}"

    # Derive scalar args from iteration index %it
    arg_lines: list[str] = []
    orig_args: list[str] = []
    mut_args: list[str] = []
    n_lens = len(lens)
    n_fvals = len(fvals)
    for k, pt in enumerate(param_types):
        if pt == "ptr":
            # Offset by 16 bytes so negative/OOB writes by 1-2 elements stay in alloca & get caught!
            arg_lines.append(f"  %ao_{k}: ptr = ptradd.ptr %po_{k}, 16:i64")
            arg_lines.append(f"  %am_{k}: ptr = ptradd.ptr %pm_{k}, 16:i64")
            orig_args.append(f"%ao_{k}")
            mut_args.append(f"%am_{k}")
        elif pt in ("i64", "i32"):
            pos = int_indices.index(k)
            arg_lines.append(f"  %it_i{k}: i64 = udiv.i64 %it, {max(1, n_lens ** pos)}:i64")
            arg_lines.append(f"  %idx_i{k}: i64 = urem.i64 %it_i{k}, {n_lens}:i64")
            arg_lines.append(f"  %off_i{k}: i64 = mul.i64 %idx_i{k}, 8:i64")
            arg_lines.append(f"  %lp_i{k}: ptr = ptradd.ptr %ltbl, %off_i{k}")
            arg_lines.append(f"  %lv_i{k}: i64 = load.i64 %lp_i{k}")
            if pt == "i32":
                arg_lines.append(f"  %av_{k}: i32 = trunc.i32 %lv_i{k}")
            else:
                arg_lines.append(f"  %av_{k}: i64 = add.i64 %lv_i{k}, 0:i64")
            orig_args.append(f"%av_{k}")
            mut_args.append(f"%av_{k}")
        else:
            pos = flt_indices.index(k)
            arg_lines.append(f"  %it_f{k}: i64 = add.i64 %it, {pos}:i64")
            arg_lines.append(f"  %idx_f{k}: i64 = urem.i64 %it_f{k}, {n_fvals}:i64")
            arg_lines.append(f"  %off_f{k}: i64 = mul.i64 %idx_f{k}, 4:i64")
            arg_lines.append(f"  %fp_{k}: ptr = ptradd.ptr %ftbl, %off_f{k}")
            arg_lines.append(f"  %fv_{k}: f32 = load.f32 %fp_{k}")
            if pt == "f64":
                arg_lines.append(f"  %av_{k}: f64 = fpext.f64 %fv_{k}")
            else:
                arg_lines.append(f"  %av_{k}: f32 = add.f32 %fv_{k}, 0.0:f32")
            orig_args.append(f"%av_{k}")
            mut_args.append(f"%av_{k}")

    o_csv = ", ".join(orig_args)
    m_csv = ", ".join(mut_args)
    if ret_type == "void":
        call_block = (
            f"  call {fn_name}({o_csv})\n"
            f"  call {clone_name}({m_csv})\n"
            f"  %ret_diff: bool = eq.i64 0:i64, 1:i64"
        )
    elif ret_type == "f32":
        call_block = (
            f"  %ro: f32 = call {fn_name}({o_csv})\n"
            f"  %rm: f32 = call {clone_name}({m_csv})\n"
            f"  %rd: f32 = sub.f32 %ro, %rm\n"
            f"  %ra: f32 = abs.f32 %rd\n"
            f"  %ret_diff: bool = gt.f32 %ra, 0.0001:f32"
        )
    elif ret_type == "f64":
        call_block = (
            f"  %ro: f64 = call {fn_name}({o_csv})\n"
            f"  %rm: f64 = call {clone_name}({m_csv})\n"
            f"  %rd: f64 = sub.f64 %ro, %rm\n"
            f"  %ra: f64 = abs.f64 %rd\n"
            f"  %ret_diff: bool = gt.f64 %ra, 0.0001:f64"
        )
    elif ret_type == "i32":
        call_block = (
            f"  %ro: i32 = call {fn_name}({o_csv})\n"
            f"  %rm: i32 = call {clone_name}({m_csv})\n"
            f"  %ret_diff: bool = ne.i32 %ro, %rm"
        )
    elif ret_type == "bool":
        call_block = (
            f"  %ro: bool = call {fn_name}({o_csv})\n"
            f"  %rm: bool = call {clone_name}({m_csv})\n"
            f"  %roi: i64 = zext.i64 %ro\n"
            f"  %rmi: i64 = zext.i64 %rm\n"
            f"  %ret_diff: bool = ne.i64 %roi, %rmi"
        )
    else:
        call_block = (
            f"  %ro: i64 = call {fn_name}({o_csv})\n"
            f"  %rm: i64 = call {clone_name}({m_csv})\n"
            f"  %ret_diff: bool = ne.i64 %ro, %rm"
        )

    total_iters = min(64, max(n_lens * max(1, n_fvals), (n_lens ** max(1, len(int_indices)))))
    # Include an all-zero buffer pass on it % 4 == 3 to catch `+ eps` / `0`-vector blind spots!
    return f"""import "{fname}"

data LENS: i64 [ {', '.join(str(x) for x in lens)} ]
data FVALS: f32 [ {', '.join(f'{v:.6f}' for v in fvals)} ]
data SEEDF: f32 [ {', '.join(f'{v:.6f}' for v in init_f32)} ]

fn main() -> i64 {{
entry:
  %ltbl: ptr = data LENS
  %ftbl: ptr = data FVALS
  %stbl: ptr = data SEEDF
  %out: ptr = alloca 8:i64
{chr(10).join(allocs)}
  br outer(0:i64)
outer(%it: i64):
  %zmode_r: i64 = urem.i64 %it, 4:i64
  %zmode: bool = eq.i64 %zmode_r, 3:i64
  br init_loop(0:i64)
init_loop(%wi: i64):
  %cp_off: i64 = mul.i64 %wi, 8:i64
  %sidx: i64 = urem.i64 %wi, 16:i64
  %soff: i64 = mul.i64 %sidx, 8:i64
  %sp: ptr = ptradd.ptr %stbl, %soff
  %sw_raw: i64 = load.i64 %sp
  %seed_w: i64 = select.i64 %zmode, 0:i64, %sw_raw
{chr(10).join(copy_lines)}
  %wi2: i64 = add.i64 %wi, 1:i64
  %wmore: bool = lt.i64 %wi2, {buf_words}:i64
  br %wmore, init_loop(%wi2), run_calls
run_calls:
{chr(10).join(arg_lines)}
{call_block}
  br %ret_diff, found, cmp_mem(0:i64)
cmp_mem(%mi: i64):
  %mc_off: i64 = mul.i64 %mi, 8:i64
{chr(10).join(chained_cmp)}
  br {prev_b}, found, cmp_next
cmp_next:
  %mi2: i64 = add.i64 %mi, 1:i64
  %mmore: bool = lt.i64 %mi2, {buf_words}:i64
  br %mmore, cmp_mem(%mi2), next_it
found:
  store.i64 %out, %it
  %nw: i64 = syscall 1:i64, 1:i64, %out, 8:i64
  ret 42:i64
next_it:
  %it2: i64 = add.i64 %it, 1:i64
  %more: bool = lt.i64 %it2, {total_iters}:i64
  br %more, outer(%it2), eq_done
eq_done:
  ret 0:i64
}}
"""


def _check_algebraic_equivalence(ref_body: str, mut_body: str, op_desc: str) -> bool:
    """Fast static check for provable algebraic equivalences."""
    r_lines = ref_body.strip("\n").splitlines()
    m_lines = mut_body.strip("\n").splitlines()
    if len(r_lines) != len(m_lines):
        return False
    diffs = [(a.strip(), b.strip()) for a, b in zip(r_lines, m_lines) if a != b]
    if len(diffs) == 2 and op_desc.startswith("coupled:swap_params:"):
        # Check if swapping two read-only array params only swaps the two operands of a
        # single commutative op (`add`, `mul`, `and`, `or`, `xor`, `min`, `max`), e.g. `a[i] + b[i]`.
        m_sw = re.match(r"coupled:swap_params:(%[A-Za-z0-9_]+)<->(%[A-Za-z0-9_]+)", op_desc)
        if m_sw:
            p1, p2 = m_sw.group(1), m_sw.group(2)
            # Both diffs must be pure `ptradd.ptr <p1/p2>, <same_off>` defining two ptr regs
            def_regs: list[str] = []
            offs: list[str] = []
            for a_ln, b_ln in diffs:
                ma = re.match(r"^(%[A-Za-z0-9_]+):\s*ptr\s*=\s*ptradd\.ptr\s+(%[A-Za-z0-9_]+),\s*(%[A-Za-z0-9_]+)$", a_ln)
                mb = re.match(r"^(%[A-Za-z0-9_]+):\s*ptr\s*=\s*ptradd\.ptr\s+(%[A-Za-z0-9_]+),\s*(%[A-Za-z0-9_]+)$", b_ln)
                if not ma or not mb or ma.group(1) != mb.group(1) or ma.group(3) != mb.group(3):
                    def_regs = []
                    break
                if {ma.group(2), mb.group(2)} != {p1, p2}:
                    def_regs = []
                    break
                def_regs.append(ma.group(1))
                offs.append(ma.group(3))
            if len(def_regs) == 2 and offs[0] == offs[1]:
                # Trace loads from those two ptr regs and verify they feed a commutative op
                loaded: list[str] = []
                for preg in def_regs:
                    lm = re.search(rf"(%[A-Za-z0-9_]+):\s*[A-Za-z0-9_]+\s*=\s*load\.[A-Za-z0-9_]+\s+{re.escape(preg)}\b", ref_body)
                    if lm:
                        loaded.append(lm.group(1))
                if len(loaded) == 2:
                    v1, v2 = loaded
                    comm_pat = rf"\b(?:add|mul|and|or|xor|min|max)\.[A-Za-z0-9_]+\s+(?:{re.escape(v1)},\s*{re.escape(v2)}|{re.escape(v2)},\s*{re.escape(v1)})\b"
                    if re.search(comm_pat, ref_body):
                        # Ensure neither loaded value is used anywhere else
                        u1 = len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(v1)}(?![A-Za-z0-9_])", ref_body))
                        u2 = len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(v2)}(?![A-Za-z0-9_])", ref_body))
                        if u1 == 2 and u2 == 2:
                            return True
        return False
    if len(diffs) != 1:
        return False
    a, b = diffs[0]
    # 1. `add.i64 %x, 0:i64` <-> `sub.i64 %x, 0:i64`
    if (" 0:i64" in a and " 0:i64" in b) and (
        ("add.i64" in a and "sub.i64" in b) or ("sub.i64" in a and "add.i64" in b)
    ):
        return True
    # 2. Counted `0`-based `+1` loop exit guarded by `le.i64 %n, 0:i64` / `lt.i64 %n, 1:i64`:
    #    `lt.i64 %i2, %n` <-> `ne.i64 %i2, %n` or `ult.i64 %i2, %n` (identical for all %n > 0!)
    m_lt = re.match(r"^(%[A-Za-z0-9_]+:\s*bool\s*=\s*)lt\.i64(\s+%[A-Za-z0-9_]+,\s*(%[A-Za-z0-9_]+))$", a)
    if m_lt:
        prefix, tail, bound = m_lt.group(1), m_lt.group(2), m_lt.group(3)
        if b in (f"{prefix}ne.i64{tail}", f"{prefix}ult.i64{tail}"):
            if re.search(rf"\ble\.i64\s+{re.escape(bound)},\s*0:i64\b", ref_body) and re.search(
                r"\badd\.i64\s+%[A-Za-z0-9_]+,\s*1:i64\b", ref_body
            ):
                return True
    return False


def _run_diff_driver_once(
    rigc_bin: Path,
    combined_src: str,
    drv: str,
    target_filename: str,
    timeout_s: float,
) -> tuple[bool, Any]:
    """Compile and execute one differential fuzz driver; returns `(compiled_ok, RunResult | None)`."""
    with tempfile.TemporaryDirectory(prefix="rigmut_fuzz_") as tmp:
        td = Path(tmp)
        (td / target_filename).write_text(combined_src, encoding="utf-8")
        dp = td / "_diff_fuzz.rig"
        dp.write_text(drv, encoding="utf-8")
        out_bin = td / "fuzz_bin"
        try:
            comp = compile_rig(rigc_bin, dp, out_bin, stack_guard=True, timeout_s=1.0)
        except VerifierInfraError:
            return False, None
        if not comp.ok:
            return False, None
        rdir = td / "run"
        rdir.mkdir()
        rr = run_sandboxed_binary(out_bin, rdir, timeout_s=timeout_s)
        return True, rr


def differential_fuzz_survivor(
    *,
    rigc_bin: Path,
    base_source_with_ref: str,
    fn_name: str,
    ref_body: str,
    mut_body: str,
    op_desc: str,
    target_filename: str,
    timeout_s: float = 0.08,
) -> tuple[str, dict[str, Any] | None, Any, Any, float]:
    """Run ~1 ms native Rig differential fuzzing on `(ref_body, mut_body)`.

    Returns `(classification, diff_input, orig_val, mut_val, fuzz_ms)` where classification is
    `"non_equivalent"` | `"likely_equivalent"` | `"unclassified"`.
    """
    t0 = time.perf_counter()
    if _check_algebraic_equivalence(ref_body, mut_body, op_desc):
        return "likely_equivalent", None, None, None, (time.perf_counter() - t0) * 1000.0

    fns = parse_functions(base_source_with_ref)
    fn_item = fns.get(fn_name)
    if fn_item is None or fn_item.is_kernel or not fn_item.params:
        return "unclassified", None, None, None, (time.perf_counter() - t0) * 1000.0

    int_tys = {"i64", "i32"}
    flt_tys = {"f32", "f64"}
    all_ptr_tys = int_tys | flt_tys | {"ptr"}
    has_loop, _ = _has_loop_or_div(ref_body)

    if all(t in int_tys for t in fn_item.params) and fn_item.ret in (int_tys | {"bool"}):
        mode = "int"
    elif all(t in (flt_tys | int_tys) for t in fn_item.params) and fn_item.ret in (flt_tys | {"i64", "bool"}):
        mode = "float"
    elif any(t == "ptr" for t in fn_item.params) and all(t in all_ptr_tys for t in fn_item.params) and fn_item.ret in (
        {"void", "f32", "f64", "i64", "i32", "bool"}
    ):
        mode = "ptr"
    else:
        return "unclassified", None, None, None, (time.perf_counter() - t0) * 1000.0

    clone_name = f"__rigmut_{fn_name}"
    try:
        clone_text = _clone_function_text(fn_item.full_text, fn_name, clone_name, mut_body)
    except RigSourceError:
        return "unclassified", None, None, None, (time.perf_counter() - t0) * 1000.0

    combined_src = base_source_with_ref.rstrip() + "\n\n" + clone_text + "\n"

    def _make_drv(c_name: str, *, allow_neg: bool = True) -> str:
        if mode == "int":
            return _build_scalar_int_diff_driver(
                target_filename, fn_name, c_name, fn_item.params, fn_item.ret, has_loop=has_loop
            )
        if mode == "float":
            return _build_scalar_float_diff_driver(target_filename, fn_name, c_name, fn_item.params, fn_item.ret)
        return _build_ptr_diff_driver(
            target_filename, fn_name, c_name, fn_item.params, fn_item.ret, allow_negative_len=allow_neg
        )

    ok_c, rr = _run_diff_driver_once(rigc_bin, combined_src, _make_drv(clone_name, allow_neg=True), target_filename, timeout_s)
    if not ok_c or rr is None:
        return "unclassified", None, None, None, (time.perf_counter() - t0) * 1000.0

    fuzz_ms = (time.perf_counter() - t0) * 1000.0
    if rr.returncode == 0:
        return "likely_equivalent", None, None, None, fuzz_ms
    if rr.returncode == 42:
        if mode == "ptr":
            it_val = struct.unpack("<q", rr.stdout)[0] if len(rr.stdout) == 8 else -1
            return "non_equivalent", {"ptr_fuzz_case": int(it_val)}, "ref_buf/ret", "mut_buf/ret_mismatch", fuzz_ms
        n_words = len(fn_item.params) + 2
        if len(rr.stdout) == n_words * 8:
            if mode == "int":
                vals = list(struct.unpack(f"<{n_words}q", rr.stdout))
                args_v, ov, mv = vals[:-2], vals[-2], vals[-1]
            else:
                vals = list(struct.unpack(f"<{n_words}d", rr.stdout))
                args_v = [round(v, 5) for v in vals[:-2]]
                ov, mv = round(vals[-2], 6), round(vals[-1], 6)
            return "non_equivalent", {"args": args_v}, ov, mv, fuzz_ms
        return "non_equivalent", None, None, None, fuzz_ms

    # Crash or timeout: confirm `orig` alone does NOT crash/timeout on the same domain!
    ok_o, rr_orig = _run_diff_driver_once(
        rigc_bin, base_source_with_ref, _make_drv(fn_name, allow_neg=True), target_filename, timeout_s
    )
    fuzz_ms = (time.perf_counter() - t0) * 1000.0
    if ok_o and rr_orig is not None and rr_orig.returncode == 0:
        return (
            "non_equivalent",
            {"note": f"orig succeeded; mutant diverged (rc={rr.returncode}, timed_out={rr.timed_out})"},
            "normal_return",
            f"crash_or_timeout(rc={rr.returncode})",
            fuzz_ms,
        )
    # If `orig` itself crashed on negative lengths in ptr mode, retry on non-negative lengths!
    if mode == "ptr":
        ok_p, rr_pos = _run_diff_driver_once(
            rigc_bin, combined_src, _make_drv(clone_name, allow_neg=False), target_filename, timeout_s
        )
        fuzz_ms = (time.perf_counter() - t0) * 1000.0
        if ok_p and rr_pos is not None:
            if rr_pos.returncode == 0:
                return "likely_equivalent", None, None, None, fuzz_ms
            if rr_pos.returncode == 42:
                it_val = struct.unpack("<q", rr_pos.stdout)[0] if len(rr_pos.stdout) == 8 else -1
                return "non_equivalent", {"ptr_fuzz_case_nonneg": int(it_val)}, "ref_buf/ret", "mut_buf/ret_mismatch", fuzz_ms
    return "unclassified", None, None, None, fuzz_ms


# ---------------------------------------------------------------------------
# Main Public Auditor: `audit_oracle_with_rigmutant`
# ---------------------------------------------------------------------------

def audit_oracle_with_rigmutant(
    *,
    original_source: str,
    fn_name: str,
    verified_body: str,
    check_name: str,
    target_filename: str,
    rigc_bin: Path | None = None,
    custom_oracle_fn: Callable[[Path, Path], bool] | None = None,
    max_mutants: int = 64,
    max_workers: int = 8,
    mutant_timeout_s: float = 0.06,
    min_kill_rate: float = 0.90,
) -> RigMutantAuditReport:
    """Audit an oracle's bug-catching strength by injecting up to `max_mutants` semantic mutants."""
    t0 = time.perf_counter()
    rb = rigc_bin or default_rigc_bin()
    fns = parse_functions(original_source)
    fn_item = fns[fn_name]
    ref_source, norm_ref_body = replace_function_body(original_source, fn_name, verified_body)

    base_mutants = generate_semantic_mutations(
        norm_ref_body,
        fn_item.header,
        failure_kind="oracle_mismatch",
        max_candidates=max_mutants,
    )
    extra_mutants = _extra_guard_mutants(norm_ref_body, fn_item.is_kernel)
    # Deduplicate extras + base_mutants
    seen_b = {norm_ref_body}
    mutants: list[SemanticCandidate] = []
    for m in extra_mutants + base_mutants:
        if m.body not in seen_b:
            seen_b.add(m.body)
            mutants.append(m)
        if len(mutants) >= max_mutants:
            break

    def _eval_mutant(item: tuple[int, Path, SemanticCandidate]) -> tuple[SemanticCandidate, str]:
        """Returns `(cand, status)` where status is `'uncompilable' | 'killed' | 'survived'`."""
        idx_m, root_d, cand = item
        try:
            mut_src, _ = replace_function_body(ref_source, fn_name, cand.body)
        except RigSourceError:
            return cand, "uncompilable"
        mdir = root_d / f"m_{idx_m}"
        mdir.mkdir(exist_ok=True)
        mfile = mdir / target_filename
        mfile.write_text(mut_src, encoding="utf-8")
        ent = ensure_entry_wrapper(mdir, mfile)
        try:
            comp = compile_rig(rb, ent, mdir / "m_bin", stack_guard=True, timeout_s=1.5)
        except VerifierInfraError:
            return cand, "uncompilable"
        if not comp.ok:
            return cand, "uncompilable"
        try:
            if custom_oracle_fn is not None:
                passed = bool(custom_oracle_fn(rb, mfile))
            else:
                ores = run_oracle(check_name, rb, mfile, target_filename, timeout_s=mutant_timeout_s)
                passed = ores.passed
        except VerifierInfraError:
            return cand, "killed"
        return cand, ("survived" if passed else "killed")

    compiled = 0
    killed = 0
    raw_survivors: list[SemanticCandidate] = []

    with tempfile.TemporaryDirectory(prefix="rigmutant_audit_") as tmp:
        root_d = Path(tmp)
        items = [(i, root_d, m) for i, m in enumerate(mutants)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            for cand, st in pool.map(_eval_mutant, items):
                if st == "uncompilable":
                    continue
                compiled += 1
                if st == "killed":
                    killed += 1
                else:
                    raw_survivors.append(cand)

    # Differential-fuzz every survivor to filter equivalent mutants & produce ~25-token Frontier pings!
    survivor_records: list[MutantSurvivor] = []
    n_eq = 0
    n_noneq = 0
    n_unclass = 0
    for cand in raw_survivors:
        cls, dinp, ov, mv, fms = differential_fuzz_survivor(
            rigc_bin=rb,
            base_source_with_ref=ref_source,
            fn_name=fn_name,
            ref_body=norm_ref_body,
            mut_body=cand.body,
            op_desc=cand.op_desc,
            target_filename=target_filename,
        )
        ping: str | None = None
        if cls == "likely_equivalent":
            n_eq += 1
        elif cls == "non_equivalent":
            n_noneq += 1
            ping = (
                f"Oracle gap on {fn_name}: on {dinp}, impl={ov} vs "
                f"mutant({cand.op_desc})={mv} — which is right?"
            )
        else:
            n_unclass += 1
            ping = (
                f"Unkilled mutant on {fn_name}: {cand.op_desc} (L{list(cand.guilty_lines)}) "
                f"still passed '{check_name}' — add discriminating case?"
            )
        survivor_records.append(
            MutantSurvivor(
                op_desc=cand.op_desc,
                guilty_lines=cand.guilty_lines,
                classification=cls,
                diff_input=dinp,
                orig_val=ov,
                mut_val=mv,
                disambiguation_ping=ping,
                fuzz_ms=round(fms, 2),
            )
        )

    raw_kr = (killed / compiled) if compiled > 0 else 1.0
    non_eq_denom = killed + n_noneq + n_unclass
    true_kr = (killed / non_eq_denom) if non_eq_denom > 0 else 1.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return RigMutantAuditReport(
        fn_name=fn_name,
        check_name=check_name,
        mutants_generated=len(mutants),
        mutants_compiled=compiled,
        mutants_killed=killed,
        survivors_total=len(raw_survivors),
        survivors_equivalent=n_eq,
        survivors_non_equivalent=n_noneq,
        survivors_unclassified=n_unclass,
        raw_kill_rate=round(raw_kr, 4),
        true_kill_rate=round(true_kr, 4),
        passed_gate=(true_kr >= min_kill_rate),
        min_kill_rate=min_kill_rate,
        elapsed_ms=round(elapsed_ms, 2),
        survivors=tuple(survivor_records),
    )
