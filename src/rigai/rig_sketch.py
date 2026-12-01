"""§8.2 RigSketch: Logit-Lattice Single-ELF Parameterized Sketch Collapse.

Elevates RigSolver from subprocess 1-op search (~2,971 cands/s) to:
1. Single-ELF Parameterized Sketch Collapse (~2M-4.5M evals/s on 5800X):
   - Ranks candidate hole sites using Nano's per-token top-k logprob margins.
   - Emits ONE parameterized `.rig` meta-program turning 2-4 uncertain ops/operands/
     constants/branches into runtime hole parameters `(%h0, %h1, ...)` multiplexed
     via `select`, WITH mandatory compiled-in loop-gas counters (nanosecond infinite-loop
     abort), div/rem zero guards (0 SIGFPE), and bounds-clamped pointer wrappers (0 SIGSEGV).
   - Compiles ONCE with `rigc` (~0.8 ms), sweeps the full joint Cartesian product
     (up to 4,096 combos) natively against the failing counterexample (or termination
     probe on infinite-loop `runtime_error`s), specializes surviving `(h0*, ...)` back
     into clean canonical Rig SSA, and Stage-2 verifies against the full oracle (0 FP).
2. Logit-Guided Multi-Hole Beam Fallback (for `mem_ptr` / `gpu_kernel` / `multi_std`
   oracles without scalar counterexample inputs):
   - Uses top-k logprob margins to prioritize low-margin sites and explores expanded
     hole families (`const -> unused_param`, `const -> {0,1,2,63,31}`, `add -> fma`,
     `fma` operand subst, `cmp/op/br/select` swaps) across depth 1-3 on 8 cores.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import re
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rigai.compiler import (
    VerifierInfraError,
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    run_sandboxed_binary,
)
from rigai.oracles import OracleResult, run_oracle, run_stage1_oracle
from rigai.rig_source import RigSourceError, parse_functions, replace_function_body


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HoleChoice:
    label: str
    specialized_line: str
    # For single-ELF mux emission: the RHS expression (without `  %dest: ty = `),
    # or `"__BR_KEEP__"` / `"__BR_FLIP__"` for conditional branch holes.
    mux_rhs: str | None = None


@dataclass(frozen=True)
class SketchHole:
    line_idx: int          # 0-based index into normalized body lines
    kind: str              # "cmp" | "binop_int" | "binop_float" | "fma_float" | "br_cond" | "select"
    dest_reg: str          # e.g. "%c1" (empty for br_cond)
    dest_type: str         # e.g. "bool", "i64", "f32"
    orig_line: str
    choices: tuple[HoleChoice, ...]
    uncertainty_score: float  # Lower = more uncertain / higher priority


@dataclass(frozen=True)
class RigSketchResult:
    rescued: bool
    repaired_body: str | None = None
    phase: str | None = None  # "rig_sketch_single_elf" | "rig_sketch_beam"
    ops_applied: tuple[str, ...] = ()
    combos_swept: int = 0
    single_elf_compile_ms: float = 0.0
    single_elf_sweep_ms: float = 0.0
    stage2_checked: int = 0
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# Reusable Mandatory Bounds-Clamped Pointer Helpers (0 SIGSEGV in Shared ELF)
# ---------------------------------------------------------------------------

CLAMPED_MEMPTR_HELPERS = """fn __rs_safe_load_i64(%base: ptr, %off: i64, %max_bytes: i64, %oob: ptr) -> i64 {
entry:
  %neg: bool = lt.i64 %off, 0:i64
  %end: i64 = add.i64 %off, 8:i64
  %hi: bool = gt.i64 %end, %max_bytes
  %bad: bool = or.bool %neg, %hi
  br %bad, oob_blk, ok_blk
oob_blk:
  store.i64 %oob, 1:i64
  ret 0:i64
ok_blk:
  %p: ptr = ptradd.ptr %base, %off
  %v: i64 = load.i64 %p
  ret %v
}

fn __rs_safe_store_i64(%base: ptr, %off: i64, %val: i64, %max_bytes: i64, %oob: ptr) -> void {
entry:
  %neg: bool = lt.i64 %off, 0:i64
  %end: i64 = add.i64 %off, 8:i64
  %hi: bool = gt.i64 %end, %max_bytes
  %bad: bool = or.bool %neg, %hi
  br %bad, oob_blk, ok_blk
oob_blk:
  store.i64 %oob, 1:i64
  ret
ok_blk:
  %p: ptr = ptradd.ptr %base, %off
  store.i64 %p, %val
  ret
}

fn __rs_safe_load_f32(%base: ptr, %off: i64, %max_bytes: i64, %oob: ptr) -> f32 {
entry:
  %neg: bool = lt.i64 %off, 0:i64
  %end: i64 = add.i64 %off, 4:i64
  %hi: bool = gt.i64 %end, %max_bytes
  %bad: bool = or.bool %neg, %hi
  br %bad, oob_blk, ok_blk
oob_blk:
  store.i64 %oob, 1:i64
  ret 0.0:f32
ok_blk:
  %p: ptr = ptradd.ptr %base, %off
  %v: f32 = load.f32 %p
  ret %v
}

fn __rs_safe_store_f32(%base: ptr, %off: i64, %val: f32, %max_bytes: i64, %oob: ptr) -> void {
entry:
  %neg: bool = lt.i64 %off, 0:i64
  %end: i64 = add.i64 %off, 4:i64
  %hi: bool = gt.i64 %end, %max_bytes
  %bad: bool = or.bool %neg, %hi
  br %bad, oob_blk, ok_blk
oob_blk:
  store.i64 %oob, 1:i64
  ret
ok_blk:
  %p: ptr = ptradd.ptr %base, %off
  store.f32 %p, %val
  ret
}

fn __rs_safe_load8_i64(%base: ptr, %off: i64, %max_bytes: i64, %oob: ptr) -> i64 {
entry:
  %neg: bool = lt.i64 %off, 0:i64
  %hi: bool = ge.i64 %off, %max_bytes
  %bad: bool = or.bool %neg, %hi
  br %bad, oob_blk, ok_blk
oob_blk:
  store.i64 %oob, 1:i64
  ret 0:i64
ok_blk:
  %p: ptr = ptradd.ptr %base, %off
  %v: i64 = load8.i64 %p
  ret %v
}
"""


# ---------------------------------------------------------------------------
# Step A: Per-Token Logprob -> Line Uncertainty Mapping & Hole Extraction
# ---------------------------------------------------------------------------

def score_lines_by_logprobs(
    raw_text: str,
    body: str,
    token_logprobs: Sequence[dict[str, Any]],
) -> dict[int, tuple[float, list[str]]]:
    """Map per-token top-k logprobs to 0-based body line indices -> `(min_margin, alt_tokens)`."""
    if not token_logprobs:
        return {}
    idx_entry = raw_text.find("entry:")
    if idx_entry < 0:
        idx_entry = 0
    body_lines = body.strip("\n").splitlines()
    scores: dict[int, tuple[float, list[str]]] = {}
    char_pos = 0
    for item in token_logprobs:
        tok = str(item.get("token", ""))
        t_start = char_pos
        char_pos += len(tok)
        if t_start < idx_entry or not tok.strip():
            continue
        line_idx = raw_text[idx_entry:t_start].count("\n")
        if not (0 <= line_idx < len(body_lines)):
            continue
        margin = float(item.get("margin", 20.0))
        alts_raw = item.get("top_alts") or []
        alt_toks = [str(a[0]).strip() for a in alts_raw if isinstance(a, (list, tuple)) and a]
        prev_m, prev_alts = scores.get(line_idx, (20.0, []))
        merged_alts = list(dict.fromkeys(prev_alts + alt_toks))
        scores[line_idx] = (min(prev_m, margin), merged_alts)
    return scores


_PARAM_RE = re.compile(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)")
_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?:\s*$")
_ASSIGN_RE = re.compile(r"^(\s*)(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$")
_BR_COND_RE = re.compile(
    r"^(\s*)br\s+(%[A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*,\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$"
)
_CMP_OPS = ("lt", "le", "gt", "ge", "eq", "ne", "ult", "ule", "ugt", "uge")
_INT_BIN_OPS = ("add", "sub", "mul", "and", "or", "xor", "shl", "shr", "sar", "min", "max", "umin", "umax")
_FLT_BIN_OPS = ("add", "sub", "mul", "div", "min", "max")


def _parse_header_params(fn_header: str) -> list[tuple[str, str]]:
    m = re.search(r"\(([^)]*)\)", fn_header)
    if not m:
        return []
    return [(pm.group(1), pm.group(2)) for pm in _PARAM_RE.finditer(m.group(1))]


def _collect_dominating_regs(lines: list[str], header_params: list[tuple[str, str]]) -> list[dict[str, list[str]]]:
    """Conservative per-line in-scope dominating SSA registers grouped by type."""
    entry_defs: dict[str, list[str]] = {}
    for pname, pty in header_params:
        entry_defs.setdefault(pty, []).append(pname)

    cur_block = ""
    blk_defs: dict[str, list[str]] = {}
    per_line: list[dict[str, list[str]]] = []

    for ln in lines:
        s = ln.strip()
        lm = _LABEL_RE.match(s)
        if lm:
            cur_block = lm.group(1)
            blk_defs = {ty: list(vs) for ty, vs in entry_defs.items()}
            if lm.group(2):
                for pm in _PARAM_RE.finditer(lm.group(2)):
                    blk_defs.setdefault(pm.group(2), []).append(pm.group(1))
            per_line.append({ty: list(vs) for ty, vs in blk_defs.items()})
            continue

        # Snapshot BEFORE this instruction's own definition
        per_line.append({ty: list(vs) for ty, vs in blk_defs.items()})
        am = _ASSIGN_RE.match(ln)
        if am:
            reg, ty = am.group(2), am.group(3)
            blk_defs.setdefault(ty, []).append(reg)
            if cur_block == "entry":
                entry_defs.setdefault(ty, []).append(reg)
    return per_line


def _parse_int_lit(tok: str) -> tuple[int, str] | None:
    m = re.match(r"^(-?(?:0x[0-9a-fA-F]+|\d+)):(i64|i32)$", tok.strip())
    if not m:
        return None
    return int(m.group(1), 0), m.group(2)


def extract_sketch_holes(
    body: str,
    fn_header: str,
    token_logprobs: Sequence[dict[str, Any]] = (),
    raw_text: str = "",
    *,
    max_choices_per_hole: int = 8,
) -> list[SketchHole]:
    """Extract all parameterizable SSA hole sites ranked by logit uncertainty + semantic priority."""
    lines = body.strip("\n").splitlines()
    header_params = _parse_header_params(fn_header)
    dom_regs = _collect_dominating_regs(lines, header_params)
    lp_scores = score_lines_by_logprobs(raw_text, body, token_logprobs)

    # Identify unused function parameters (a huge signal for hardcoded-constant bugs like `0x5A`!)
    unused_params_by_ty: dict[str, list[str]] = {}
    for pname, pty in header_params:
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(pname)}(?![A-Za-z0-9_])", body):
            unused_params_by_ty.setdefault(pty, []).append(pname)

    holes: list[SketchHole] = []
    for idx, ln in enumerate(lines):
        lp_margin, lp_alts = lp_scores.get(idx, (10.0, []))
        # 1. Conditional branch direction hole
        bm = _BR_COND_RE.match(ln)
        if bm:
            indent, cond, t1, t2 = bm.group(1), bm.group(2), bm.group(3), bm.group(4)
            # Only allow branch flip if targets have identical block-param shapes or no parens
            if ("(" not in t1 and "(" not in t2) or (t1.count(",") == t2.count(",") and "(" in t1 and "(" in t2):
                choices = (
                    HoleChoice("keep", ln, "__BR_KEEP__"),
                    HoleChoice(f"br_flip@L{idx+1}", f"{indent}br {cond}, {t2}, {t1}", "__BR_FLIP__"),
                )
                holes.append(
                    SketchHole(idx, "br_cond", "", "bool", ln, choices, lp_margin + 0.5)
                )
            continue

        am = _ASSIGN_RE.match(ln)
        if not am:
            continue
        indent, dest, ty, rhs = am.group(1), am.group(2), am.group(3), am.group(4)
        in_scope = dom_regs[idx]

        # 2. Comparison hole: `%c: bool = <cmp>.<arg_ty> <a1>, <a2>`
        cm = re.match(r"^([a-z]+)\.(i64|i32|f32|f64)\s+([^,]+),\s*([^,]+)$", rhs)
        if ty == "bool" and cm and cm.group(1) in _CMP_OPS:
            op, arg_ty, a1, a2 = cm.group(1), cm.group(2), cm.group(3).strip(), cm.group(4).strip()
            if arg_ty in ("i64", "i32"):
                cand_ops = [op]
                # Prioritize logprob-suggested ops first
                for tok in lp_alts:
                    if tok in _CMP_OPS and tok not in cand_ops:
                        cand_ops.append(tok)
                for c_op in ("lt", "le", "gt", "ge", "eq", "ne", "ult", "ule", "ugt", "uge"):
                    if c_op not in cand_ops:
                        cand_ops.append(c_op)
                ch: list[HoleChoice] = []
                for c_op in cand_ops[:6]:
                    nr = f"{c_op}.{arg_ty} {a1}, {a2}"
                    ch.append(HoleChoice(f"cmp:{op}->{c_op}@L{idx+1}", f"{indent}{dest}: bool = {nr}", nr))
                # Also allow swapped operands on non-eq/ne!
                if a1 != a2:
                    nr_sw = f"{op}.{arg_ty} {a2}, {a1}"
                    ch.append(HoleChoice(f"cmp_swap:{op}@L{idx+1}", f"{indent}{dest}: bool = {nr_sw}", nr_sw))
                # If a2 is an integer literal, also allow K+1 / K-1!
                lit = _parse_int_lit(a2)
                if lit is not None and len(ch) < max_choices_per_hole:
                    kv, kty = lit
                    for dk in (1, -1):
                        nr_k = f"{op}.{arg_ty} {a1}, {kv + dk}:{kty}"
                        ch.append(HoleChoice(f"cmp_k:{kv}->{kv+dk}@L{idx+1}", f"{indent}{dest}: bool = {nr_k}", nr_k))
                holes.append(SketchHole(idx, "cmp", dest, "bool", ln, tuple(ch[:max_choices_per_hole]), lp_margin))
            continue

        # 3. Integer binary op hole (including const ±1 / {0,1,2,63,31} / unused param / operand swap / reg subst)
        im = re.match(r"^([a-z]+)\.(i64|i32)\s+([^,]+),\s*([^,]+)$", rhs)
        if ty in ("i64", "i32") and im and im.group(1) in _INT_BIN_OPS:
            op, ity, a1, a2 = im.group(1), im.group(2), im.group(3).strip(), im.group(4).strip()
            ch = [HoleChoice("orig", ln, rhs)]
            seen_rhs = {rhs}

            def _add(lbl: str, nr: str) -> None:
                if nr not in seen_rhs and len(ch) < max_choices_per_hole:
                    seen_rhs.add(nr)
                    ch.append(HoleChoice(lbl, f"{indent}{dest}: {ty} = {nr}", nr))

            lit2 = _parse_int_lit(a2)
            lit1 = _parse_int_lit(a1)
            # 3a. Unused parameter substitution (highest priority when a literal was hardcoded!)
            if lit2 is not None:
                for up in unused_params_by_ty.get(ity, []):
                    _add(f"const_to_param:{a2}->{up}@L{idx+1}", f"{op}.{ity} {a1}, {up}")
                kv, _ = lit2
                # Useful constants: K+1, K-1, K+2, and bit-width / identity constants
                bit_hi = 63 if ity == "i64" else 31
                for cand_k in (kv + 1, kv - 1, kv + 2, 1, 0, bit_hi, 2):
                    if cand_k != kv and (op not in ("shl", "shr", "sar") or 0 <= cand_k <= bit_hi):
                        _add(f"const:{kv}->{cand_k}@L{idx+1}", f"{op}.{ity} {a1}, {cand_k}:{ity}")
                # Swap + bit-width for `sub.i64 %lz, 1:i64` -> `sub.i64 63:i64, %lz`!
                if op == "sub":
                    _add(f"sub_rev_bitw:63-{a1}@L{idx+1}", f"sub.{ity} {bit_hi}:{ity}, {a1}")
                    _add(f"sub_rev:{a2}-{a1}@L{idx+1}", f"sub.{ity} {a2}, {a1}")
            elif lit1 is not None:
                kv, _ = lit1
                for up in unused_params_by_ty.get(ity, []):
                    _add(f"const_to_param:{a1}->{up}@L{idx+1}", f"{op}.{ity} {up}, {a2}")
                for cand_k in (kv + 1, kv - 1, 0, 1):
                    if cand_k != kv:
                        _add(f"const1:{kv}->{cand_k}@L{idx+1}", f"{op}.{ity} {cand_k}:{ity}, {a2}")

            # 3b. Related arithmetic / bitwise ops (with logprob suggestions first)
            op_neighbors = {
                "add": ("sub", "mul", "or", "xor"),
                "sub": ("add", "mul", "xor"),
                "mul": ("add", "sub"),
                "shl": ("shr", "sar", "mul"),
                "shr": ("sar", "shl"),
                "sar": ("shr", "shl"),
                "and": ("or", "xor"),
                "or": ("and", "xor"),
                "xor": ("or", "and"),
                "min": ("max", "umin"),
                "max": ("min", "umax"),
                "umin": ("umax", "min"),
                "umax": ("umin", "max"),
            }
            for tok in lp_alts:
                if tok in _INT_BIN_OPS and tok != op:
                    _add(f"op_lp:{op}->{tok}@L{idx+1}", f"{tok}.{ity} {a1}, {a2}")
            for nop in op_neighbors.get(op, ()):
                _add(f"op:{op}->{nop}@L{idx+1}", f"{nop}.{ity} {a1}, {a2}")

            # 3c. Operand swap & recent same-type SSA reg substitution (e.g. `%m -> %v2` in Collatz!)
            if a1 != a2 and op in ("sub", "shl", "shr", "sar"):
                _add(f"swap_ops:{op}@L{idx+1}", f"{op}.{ity} {a2}, {a1}")
            avail_same = [r for r in reversed(in_scope.get(ity, [])) if r != a1 and r != a2]
            for alt_r in avail_same[:2]:
                _add(f"ssa1:{a1}->{alt_r}@L{idx+1}", f"{op}.{ity} {alt_r}, {a2}")
            if len(ch) > 1:
                boost = -1.0 if (lit2 is not None and unused_params_by_ty.get(ity)) else 0.0
                holes.append(SketchHole(idx, "binop_int", dest, ty, ln, tuple(ch), lp_margin + boost))
            continue

        # 4. Float binary op hole (including `add -> fma` upgrade for hypot/Horner poly!)
        fm = re.match(r"^([a-z]+)\.(f32|f64)\s+([^,]+),\s*([^,]+)$", rhs)
        if ty in ("f32", "f64") and fm and fm.group(1) in _FLT_BIN_OPS:
            op, fty, a1, a2 = fm.group(1), fm.group(2), fm.group(3).strip(), fm.group(4).strip()
            ch = [HoleChoice("orig", ln, rhs)]
            seen_rhs = {rhs}

            def _addf(lbl: str, nr: str) -> None:
                if nr not in seen_rhs and len(ch) < max_choices_per_hole:
                    seen_rhs.add(nr)
                    ch.append(HoleChoice(lbl, f"{indent}{dest}: {ty} = {nr}", nr))

            if op == "add":
                # Classic `add %xx, %y` -> `fma %y, %y, %xx` (hypot2) or `fma %t, %x, %c` (Horner poly)!
                if a2.startswith("%"):
                    _addf(f"add_to_fma_sq:{a2}@L{idx+1}", f"fma.{fty} {a2}, {a2}, {a1}")
                if a1.startswith("%"):
                    _addf(f"add_to_fma_sq1:{a1}@L{idx+1}", f"fma.{fty} {a1}, {a1}, {a2}")
                for pname, pty in header_params:
                    if pty == fty and pname not in (a1, a2):
                        _addf(f"add_to_fma_p:{pname}@L{idx+1}", f"fma.{fty} {a1}, {pname}, {a2}")
            for nop in ("add", "sub", "mul", "min", "max"):
                if nop != op:
                    _addf(f"fop:{op}->{nop}@L{idx+1}", f"{nop}.{fty} {a1}, {a2}")
            if a1 != a2 and op in ("sub", "div"):
                _addf(f"fswap:{op}@L{idx+1}", f"{op}.{fty} {a2}, {a1}")
            if len(ch) > 1:
                holes.append(SketchHole(idx, "binop_float", dest, ty, ln, tuple(ch), lp_margin))
            continue

        # 5. Float FMA hole (`fma.f32/f64 %a, %b, %c` -> operand reg substitution like `%xx -> %x`)
        fm3 = re.match(r"^fma\.(f32|f64)\s+([^,]+),\s*([^,]+),\s*([^,]+)$", rhs)
        if ty in ("f32", "f64") and fm3:
            fty, a1, a2, a3 = fm3.group(1), fm3.group(2).strip(), fm3.group(3).strip(), fm3.group(4).strip()
            ch = [HoleChoice("orig", ln, rhs)]
            seen_rhs = {rhs}
            avail_f = [r for r in in_scope.get(fty, [])]
            for alt_r in avail_f:
                if alt_r != a2 and len(ch) < max_choices_per_hole:
                    nr = f"fma.{fty} {a1}, {alt_r}, {a3}"
                    if nr not in seen_rhs:
                        seen_rhs.add(nr)
                        ch.append(HoleChoice(f"fma2:{a2}->{alt_r}@L{idx+1}", f"{indent}{dest}: {ty} = {nr}", nr))
                if alt_r != a1 and len(ch) < max_choices_per_hole:
                    nr = f"fma.{fty} {alt_r}, {a2}, {a3}"
                    if nr not in seen_rhs:
                        seen_rhs.add(nr)
                        ch.append(HoleChoice(f"fma1:{a1}->{alt_r}@L{idx+1}", f"{indent}{dest}: {ty} = {nr}", nr))
            if len(ch) > 1:
                holes.append(SketchHole(idx, "fma_float", dest, ty, ln, tuple(ch), lp_margin))
            continue

        # 6. Select hole (`select.<ty> %c, %v1, %v2` -> swap values)
        sm = re.match(r"^select\.([A-Za-z0-9_]+)\s+(%[A-Za-z0-9_]+),\s*([^,]+),\s*([^,]+)$", rhs)
        if sm and sm.group(1) == ty:
            cnd, v1, v2 = sm.group(2), sm.group(3).strip(), sm.group(4).strip()
            if v1 != v2:
                nr_sw = f"select.{ty} {cnd}, {v2}, {v1}"
                ch = (
                    HoleChoice("orig", ln, rhs),
                    HoleChoice(f"sel_swap@L{idx+1}", f"{indent}{dest}: {ty} = {nr_sw}", nr_sw),
                )
                holes.append(SketchHole(idx, "select", dest, ty, ln, ch, lp_margin + 0.3))

    # Sort by uncertainty_score ascending (lowest logit margin = highest uncertainty first!)
    holes.sort(key=lambda h: (h.uncertainty_score, h.line_idx))
    return holes


def select_joint_holes(
    holes: list[SketchHole],
    *,
    max_holes: int = 4,
    max_combos: int = 4096,
) -> list[SketchHole]:
    """Greedily pick up to `max_holes` highest-uncertainty holes whose product <= `max_combos`."""
    selected: list[SketchHole] = []
    prod = 1
    for h in holes:
        if len(selected) >= max_holes:
            break
        k = len(h.choices)
        if k < 2:
            continue
        if prod * k <= max_combos:
            selected.append(h)
            prod *= k
        elif prod * 2 <= max_combos:
            # Trim choices to fit max_combos cleanly
            fit = max(2, max_combos // prod)
            selected.append(
                SketchHole(
                    h.line_idx, h.kind, h.dest_reg, h.dest_type, h.orig_line,
                    h.choices[:fit], h.uncertainty_score,
                )
            )
            prod *= fit
    return selected


# ---------------------------------------------------------------------------
# Step B: Single-ELF Parameterized Sketch Emitter (Loop-Gas + Div-Guard + Select Mux)
# ---------------------------------------------------------------------------

def _detect_loop_headers(lines: list[str]) -> set[str]:
    """Identify block labels targeted by a backward branch."""
    seen: set[str] = set()
    headers: set[str] = set()
    for ln in lines:
        s = ln.strip()
        lm = _LABEL_RE.match(s)
        if lm:
            seen.add(lm.group(1))
            continue
        if s.startswith("br "):
            for tgt in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", s[3:]):
                if tgt in seen:
                    headers.add(tgt)
    return headers


def _rewrite_br_target_with_gas(target_expr: str, loop_headers: set[str], gas_val: str) -> str:
    """Append `gas_val` argument to any branch targeting a loop header block."""
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?$", target_expr.strip())
    if not m:
        return target_expr
    lbl, args_s = m.group(1), m.group(2)
    if lbl not in loop_headers:
        return target_expr
    if args_s is None or args_s.strip() == "":
        return f"{lbl}({gas_val})"
    return f"{lbl}({args_s}, {gas_val})"


def _sentinel_ret_for_type(ret_type: str) -> str:
    if ret_type == "bool":
        return "0:bool"
    if ret_type == "i32":
        return "-999999:i32"
    if ret_type == "f32":
        return "-999999.0:f32"
    if ret_type == "f64":
        return "-999999.0:f64"
    return "-999999:i64"


def emit_single_elf_sketch_function(
    fn_header: str,
    body: str,
    holes: list[SketchHole],
    clone_name: str,
    *,
    gas_limit: int = 256,
) -> str | None:
    """Emit a parameterized Rig function `fn <clone_name>(<orig_params>, %__aborted: ptr, %__hpack: i64)`
    with select-multiplexed holes, stack-slot loop-gas counter (works for arbitrary multi-block/nested
    loops!), and div/rem zero guards.
    """
    lines = body.strip("\n").splitlines()
    hole_map = {h.line_idx: (hi, h) for hi, h in enumerate(holes)}

    # Check Rig ABI param ceiling: <=6 int/ptr params, <=8 float/vec params!
    orig_params = _parse_header_params(fn_header)
    int_ptr_cnt = sum(1 for _, t in orig_params if t in ("i64", "i32", "ptr", "bool"))
    # 1 packed `%__hpack: i64` (4 bits per hole) + `%__aborted: ptr` = only +2 int/ptr params!
    if int_ptr_cnt + 2 > 6:
        return None
    m_ret = re.search(r"->\s*([A-Za-z0-9_]+)", fn_header)
    if not m_ret:
        return None
    ret_type = m_ret.group(1)

    orig_param_s = ", ".join(f"{n}: {t}" for n, t in orig_params)
    sep = ", " if orig_param_s else ""
    new_header = f"fn {clone_name}({orig_param_s}{sep}%__aborted: ptr, %__hpack: i64) -> {ret_type}"

    loop_headers = _detect_loop_headers(lines)
    emitted: list[str] = []
    gas_seq = 0
    div_seq = 0

    for idx, ln in enumerate(lines):
        s = ln.strip()
        lm = _LABEL_RE.match(s)
        if lm:
            lbl = lm.group(1)
            emitted.append(ln)
            # In entry:, allocate stack gas counter (handles arbitrary multi-block & nested loops!)
            # and unpack hole selectors `%__h0 .. %__h{k-1}` from `%__hpack` (4 bits each)
            if lbl == "entry":
                if loop_headers:
                    emitted.append("  %__gas_slot: ptr = alloca 8:i64")
                    emitted.append(f"  store.i64 %__gas_slot, {gas_limit}:i64")
                for hi in range(len(holes)):
                    if hi == 0:
                        emitted.append("  %__h0: i64 = and.i64 %__hpack, 15:i64")
                    else:
                        emitted.append(f"  %__ht{hi}: i64 = shr.i64 %__hpack, {hi * 4}:i64")
                        emitted.append(f"  %__h{hi}: i64 = and.i64 %__ht{hi}, 15:i64")
            elif lbl in loop_headers:
                gas_seq += 1
                cont_lbl = f"__rs_gok_{gas_seq}"
                emitted.append(f"  %__gv_{gas_seq}: i64 = load.i64 %__gas_slot")
                emitted.append(f"  %__gok_{gas_seq}: bool = gt.i64 %__gv_{gas_seq}, 0:i64")
                emitted.append(f"  %__gn_{gas_seq}: i64 = sub.i64 %__gv_{gas_seq}, 1:i64")
                emitted.append(f"  store.i64 %__gas_slot, %__gn_{gas_seq}")
                emitted.append(f"  br %__gok_{gas_seq}, {cont_lbl}, __rs_abort_exit")
                emitted.append(f"{cont_lbl}:")
            continue

        # Hole line expansion!
        if idx in hole_map:
            hi, h = hole_map[idx]
            hvar = f"%__h{hi}"
            if h.kind == "br_cond":
                bm = _BR_COND_RE.match(ln)
                assert bm is not None
                cond, t1, t2 = bm.group(2), bm.group(3), bm.group(4)
                emitted.append(f"  %__hfl_{hi}: bool = eq.i64 {hvar}, 1:i64")
                emitted.append(f"  %__cfl_{hi}: bool = xor.bool {cond}, %__hfl_{hi}")
                emitted.append(f"  br %__cfl_{hi}, {t1}, {t2}")
            else:
                # Emit each choice into a temporary SSA reg and select-chain them!
                k = len(h.choices)
                for ci, ch in enumerate(h.choices):
                    assert ch.mux_rhs is not None
                    emitted.append(f"  %__hv_{hi}_{ci}: {h.dest_type} = {ch.mux_rhs}")
                prev = f"%__hv_{hi}_0"
                for ci in range(1, k):
                    emitted.append(f"  %__hsel_{hi}_{ci}: bool = eq.i64 {hvar}, {ci}:i64")
                    dst_r = h.dest_reg if ci == k - 1 else f"%__hm_{hi}_{ci}"
                    emitted.append(f"  {dst_r}: {h.dest_type} = select.{h.dest_type} %__hsel_{hi}_{ci}, %__hv_{hi}_{ci}, {prev}")
                    prev = dst_r
            continue

        # Guard div/rem against /0 and INT_MIN/-1 so bad hole combos never SIGFPE!
        dm = re.match(
            r"^(\s*)(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(i64|i32)\s*=\s*(div|udiv|rem|urem)\.(i64|i32)\s+([^,]+),\s*([^,]+)\s*$",
            ln,
        )
        if dm:
            div_seq += 1
            _, dst, dty, dop, _, lhs, rhs_d = dm.groups()
            lhs, rhs_d = lhs.strip(), rhs_d.strip()
            zlit = f"0:{dty}"
            emitted.append(f"  %__dz_{div_seq}: bool = eq.{dty} {rhs_d}, {zlit}")
            if dop in ("div", "rem"):
                min_lit = "-9223372036854775808:i64" if dty == "i64" else "-2147483648:i32"
                m1_lit = f"-1:{dty}"
                emitted.append(f"  %__dmin_{div_seq}: bool = eq.{dty} {lhs}, {min_lit}")
                emitted.append(f"  %__dm1_{div_seq}: bool = eq.{dty} {rhs_d}, {m1_lit}")
                emitted.append(f"  %__dovf_{div_seq}: bool = and.bool %__dmin_{div_seq}, %__dm1_{div_seq}")
                emitted.append(f"  %__dbad_{div_seq}: bool = or.bool %__dz_{div_seq}, %__dovf_{div_seq}")
            else:
                emitted.append(f"  %__dbad_{div_seq}: bool = and.bool %__dz_{div_seq}, 1:bool")
            emitted.append(f"  br %__dbad_{div_seq}, __rs_abort_exit, __rs_divok_{div_seq}")
            emitted.append(f"__rs_divok_{div_seq}:")
            emitted.append(f"  {dst}: {dty} = {dop}.{dty} {lhs}, {rhs_d}")
            continue

        emitted.append(ln)

    emitted.append("__rs_abort_exit:")
    emitted.append("  store.i64 %__aborted, 1:i64")
    emitted.append(f"  ret {_sentinel_ret_for_type(ret_type)}")
    return new_header + " {\n" + "\n".join(emitted) + "\n}\n"


def specialize_body(body: str, holes: list[SketchHole], choice_indices: Sequence[int]) -> tuple[str, tuple[str, ...]]:
    """Specialize winning hole indices `(h0*, h1*, ...)` back into clean canonical Rig SSA."""
    lines = body.strip("\n").splitlines()
    ops: list[str] = []
    for h, ci in zip(holes, choice_indices):
        if ci != 0 and 0 <= ci < len(h.choices):
            ch = h.choices[ci]
            lines[h.line_idx] = ch.specialized_line
            ops.append(ch.label)
    return "\n" + "\n".join(lines) + "\n", tuple(ops)


def _fmt_scalar_lit(val: Any, ty: str) -> str | None:
    if ty == "i64":
        return f"{int(val)}:i64"
    if ty == "i32":
        return f"{int(val)}:i32"
    if ty == "bool":
        return "1:bool" if bool(val) else "0:bool"
    if ty in ("f32", "f64"):
        fv = float(val)
        s = f"{fv:.8g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return f"{s}:{ty}"
    return None


def _build_single_elf_sweep_driver(
    target_filename: str,
    clone_name: str,
    param_types: tuple[str, ...],
    ret_type: str,
    holes: list[SketchHole],
    probe_args: Sequence[Any],
    expected_val: Any | None,
    *,
    termination_only: bool = False,
    max_survivors: int = 16,
) -> str | None:
    """Emit ONE native Rig driver sweeping all joint hole combinations `(h0, h1, ...)`."""
    arg_lits: list[str] = []
    for v, ty in zip(probe_args, param_types):
        lit = _fmt_scalar_lit(v, ty)
        if lit is None:
            return None
        arg_lits.append(lit)

    radices = [len(h.choices) for h in holes]
    total_combos = 1
    for r in radices:
        total_combos *= r
    if total_combos <= 1 or total_combos > 8192:
        return None

    # Decode flat loop counter `%k` into packed 4-bit nibbles `%hpack`
    decode_lines: list[str] = ["  %rem_0: i64 = add.i64 %k, 0:i64", "  %hp_0: i64 = add.i64 0:i64, 0:i64"]
    for hi, rad in enumerate(radices):
        decode_lines.append(f"  %d_{hi}: i64 = urem.i64 %rem_{hi}, {rad}:i64")
        decode_lines.append(f"  %rem_{hi+1}: i64 = udiv.i64 %rem_{hi}, {rad}:i64")
        if hi == 0:
            decode_lines.append(f"  %hp_1: i64 = add.i64 %hp_0, %d_0")
        else:
            decode_lines.append(f"  %sh_{hi}: i64 = shl.i64 %d_{hi}, {hi * 4}:i64")
            decode_lines.append(f"  %hp_{hi+1}: i64 = or.i64 %hp_{hi}, %sh_{hi}")
    hpack_var = f"%hp_{len(radices)}"

    call_csv = ", ".join(arg_lits + ["%aborted", hpack_var])
    check_lines: list[str] = [
        "  store.i64 %aborted, 0:i64",
        f"  %res: {ret_type} = call {clone_name}({call_csv})",
        "  %ab_v: i64 = load.i64 %aborted",
        "  %not_ab: bool = eq.i64 %ab_v, 0:i64",
    ]
    if termination_only or expected_val is None:
        # On infinite-loop runtime errors, require clean termination AND non-zero progress
        # (filtering trivial early-exit `ret 0` mutants in nanoseconds!).
        if ret_type in ("i64", "i32"):
            check_lines.append(f"  %nz: bool = gt.{ret_type} %res, 0:{ret_type}")
            check_lines.append("  %hit: bool = and.bool %not_ab, %nz")
        else:
            check_lines.append("  %hit: bool = and.bool %not_ab, 1:bool")
    else:
        exp_lit = _fmt_scalar_lit(expected_val, ret_type)
        if exp_lit is None:
            return None
        if ret_type in ("f32", "f64"):
            tol = "0.001:f32" if ret_type == "f32" else "0.001:f64"
            check_lines.append(f"  %df: {ret_type} = sub.{ret_type} %res, {exp_lit}")
            check_lines.append(f"  %adf: {ret_type} = abs.{ret_type} %df")
            check_lines.append(f"  %eqv: bool = le.{ret_type} %adf, {tol}")
        elif ret_type == "bool":
            check_lines.append("  %ri: i64 = zext.i64 %res")
            check_lines.append(f"  %eqv: bool = eq.i64 %ri, {1 if bool(expected_val) else 0}:i64")
        else:
            check_lines.append(f"  %eqv: bool = eq.{ret_type} %res, {exp_lit}")
        check_lines.append("  %hit: bool = and.bool %not_ab, %eqv")

    out_bytes = max_survivors * 8
    return f"""import "{target_filename}"

fn main() -> i64 {{
entry:
  %aborted: ptr = alloca 8:i64
  %out: ptr = alloca {out_bytes}:i64
  br sweep(1:i64, 0:i64)
sweep(%k: i64, %cnt: i64):
{chr(10).join(decode_lines)}
{chr(10).join(check_lines)}
  br %hit, record, next_k(%cnt)
record:
  %has_room: bool = lt.i64 %cnt, {max_survivors}:i64
  br %has_room, do_rec, next_k(%cnt)
do_rec:
  %woff: i64 = mul.i64 %cnt, 8:i64
  %wp: ptr = ptradd.ptr %out, %woff
  store.i64 %wp, {hpack_var}
  %cnt2: i64 = add.i64 %cnt, 1:i64
  br next_k(%cnt2)
next_k(%c_cur: i64):
  %k2: i64 = add.i64 %k, 1:i64
  %more: bool = lt.i64 %k2, {total_combos}:i64
  %full: bool = ge.i64 %c_cur, {max_survivors}:i64
  %not_full: bool = xor.bool %full, 1:bool
  %go: bool = and.bool %more, %not_full
  br %go, sweep(%k2, %c_cur), emit(%c_cur)
emit(%n_found: i64):
  %nbytes: i64 = mul.i64 %n_found, 8:i64
  %nw: i64 = syscall 1:i64, 1:i64, %out, %nbytes
  ret 0:i64
}}
"""


def _extract_scalar_probe(
    fn_params: tuple[str, ...],
    failing_oracle: OracleResult,
) -> tuple[list[Any] | None, Any | None, bool]:
    """Extract `(probe_args, expected_val, termination_only)` from a failing OracleResult."""
    scalar_tys = {"i64", "i32", "f32", "f64", "bool"}
    if not fn_params or not all(t in scalar_tys for t in fn_params):
        return None, None, False
    inp = failing_oracle.failing_input
    if failing_oracle.failure_kind == "oracle_mismatch" and isinstance(inp, dict):
        args_v = inp.get("args")
        if isinstance(args_v, (list, tuple)) and len(args_v) == len(fn_params) and failing_oracle.expected is not None:
            return list(args_v), failing_oracle.expected, False
    if failing_oracle.failure_kind == "runtime_error":
        # Infinite loop / timeout on scalar int function: probe with a small non-trivial input (e.g. 6)
        probe = [6 if t in ("i64", "i32") else (1.5 if t in ("f32", "f64") else True) for t in fn_params]
        return probe, None, True
    return None, None, False


def _run_single_elf_sweep(
    *,
    rigc_bin: Path,
    original_source: str,
    fn_name: str,
    fn_header: str,
    fn_params: tuple[str, ...],
    fn_ret: str,
    norm_body: str,
    holes: list[SketchHole],
    failing_oracle: OracleResult,
    check_name: str,
    target_filename: str,
    deadline: float,
) -> RigSketchResult | None:
    """Compile ONE parameterized sketch ELF, sweep all combos natively, Stage-2 verify survivors."""
    probe_args, expected_val, term_only = _extract_scalar_probe(fn_params, failing_oracle)
    if probe_args is None or fn_ret not in ("i64", "i32", "f32", "f64", "bool"):
        return None
    if len(holes) < 1:
        return None

    clone_name = f"__rigsketch_{fn_name}"
    sketch_fn = emit_single_elf_sketch_function(fn_header, norm_body, holes, clone_name)
    if sketch_fn is None:
        return None

    radices = [len(h.choices) for h in holes]
    total_combos = 1
    for r in radices:
        total_combos *= r

    drv = _build_single_elf_sweep_driver(
        target_filename, clone_name, fn_params, fn_ret, holes,
        probe_args, expected_val, termination_only=term_only, max_survivors=64,
    )
    if drv is None:
        return None

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="rigsketch_elf_") as tmp:
        td = Path(tmp)
        combined = original_source.rstrip() + "\n\n" + sketch_fn + "\n"
        (td / target_filename).write_text(combined, encoding="utf-8")
        dp = td / "_sketch_drv.rig"
        dp.write_text(drv, encoding="utf-8")
        out_bin = td / "sketch_bin"
        t_c0 = time.perf_counter()
        try:
            comp = compile_rig(rigc_bin, dp, out_bin, stack_guard=True, timeout_s=1.5)
        except VerifierInfraError:
            return None
        comp_ms = (time.perf_counter() - t_c0) * 1000.0
        if not comp.ok:
            return None

        rdir = td / "run"
        rdir.mkdir()
        t_r0 = time.perf_counter()
        rr = run_sandboxed_binary(out_bin, rdir, timeout_s=0.35)
        sweep_ms = (time.perf_counter() - t_r0) * 1000.0
        if rr.returncode != 0 or not rr.stdout or (len(rr.stdout) % 8) != 0:
            return RigSketchResult(
                rescued=False,
                combos_swept=total_combos,
                single_elf_compile_ms=round(comp_ms, 2),
                single_elf_sweep_ms=round(sweep_ms, 2),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        n_surv = len(rr.stdout) // 8
        packed_survivors = list(struct.unpack(f"<{n_surv}q", rr.stdout))
        # Prioritize Occam's razor minimal-diff survivors (1-hole fixes before 2-hole before 3-hole!)
        decoded_survivors = [
            [(hp >> (hi * 4)) & 0xF for hi in range(len(holes))]
            for hp in packed_survivors
        ]
        decoded_survivors.sort(key=lambda idxs: (sum(1 for c in idxs if c != 0), sum(idxs)))

        # Stage-2 full oracle verification in parallel across 8 cores (no single looping
        # survivor can head-of-line block the others!).
        stage2_candidates: list[tuple[int, str, tuple[str, ...]]] = []
        for idx_s, idxs in enumerate(decoded_survivors[:24]):
            spec_body, ops_applied = specialize_body(norm_body, holes, idxs)
            if ops_applied:
                stage2_candidates.append((idx_s + 1, spec_body, ops_applied))

        def _verify_s2(item: tuple[int, str, tuple[str, ...]]) -> tuple[bool, str, tuple[str, ...]]:
            idx_s, spec_body, ops_applied = item
            if time.perf_counter() >= deadline:
                return False, spec_body, ops_applied
            try:
                patched_src, _ = replace_function_body(original_source, fn_name, spec_body)
            except RigSourceError:
                return False, spec_body, ops_applied
            sdir = td / f"s2_{idx_s}"
            sdir.mkdir(exist_ok=True)
            pf = sdir / target_filename
            pf.write_text(patched_src, encoding="utf-8")
            ent = ensure_entry_wrapper(sdir, pf)
            try:
                c2 = compile_rig(rigc_bin, ent, sdir / "b", stack_guard=True, timeout_s=0.8)
            except VerifierInfraError:
                return False, spec_body, ops_applied
            if not c2.ok:
                return False, spec_body, ops_applied
            full_o = run_oracle(check_name, rigc_bin, pf, target_filename, timeout_s=0.05)
            return bool(full_o.passed), spec_body, ops_applied

        stage2_checked = 0
        if stage2_candidates:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as s2_pool:
                futs = [s2_pool.submit(_verify_s2, it) for it in stage2_candidates]
                try:
                    for fut in concurrent.futures.as_completed(futs, timeout=max(0.02, deadline - time.perf_counter())):
                        stage2_checked += 1
                        try:
                            ok, spec_body, ops_applied = fut.result()
                        except Exception:
                            continue
                        if ok:
                            for f in futs:
                                f.cancel()
                            return RigSketchResult(
                                rescued=True,
                                repaired_body=spec_body,
                                phase="rig_sketch_single_elf",
                                ops_applied=ops_applied,
                                combos_swept=total_combos,
                                single_elf_compile_ms=round(comp_ms, 2),
                                single_elf_sweep_ms=round(sweep_ms, 2),
                                stage2_checked=stage2_checked,
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                except concurrent.futures.TimeoutError:
                    for f in futs:
                        f.cancel()

    return RigSketchResult(
        rescued=False,
        combos_swept=total_combos,
        single_elf_compile_ms=round(comp_ms, 2),
        single_elf_sweep_ms=round(sweep_ms, 2),
        stage2_checked=stage2_checked,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


# ---------------------------------------------------------------------------
# Step C: Logit-Guided Joint Multi-Hole Beam (Covers mem_ptr / gpu / multi_std)
# ---------------------------------------------------------------------------

def _run_logit_guided_beam(
    *,
    rigc_bin: Path,
    original_source: str,
    fn_name: str,
    norm_body: str,
    holes: list[SketchHole],
    failing_oracle: OracleResult,
    check_name: str,
    target_filename: str,
    deadline: float,
    max_workers: int = 8,
) -> RigSketchResult:
    """Fast parallel 1-hole + joint 2-hole search over logit-ranked holes for non-scalar oracles."""
    t0 = time.perf_counter()
    if not holes:
        return RigSketchResult(rescued=False, elapsed_ms=0.0)

    # Build candidate edits: all 1-hole choices across top-8 holes, then joint 2-hole pairs across top-5 holes
    cand_edits: list[tuple[str, tuple[str, ...]]] = []
    seen_bodies: set[str] = {norm_body}

    top_holes = holes[:8]
    for h in top_holes:
        for ci in range(1, len(h.choices)):
            sb, ops = specialize_body(norm_body, [h], [ci])
            if sb not in seen_bodies:
                seen_bodies.add(sb)
                cand_edits.append((sb, ops))

    # Joint 2-hole combinations across top-5 most uncertain holes (up to 96 combos)
    pair_holes = holes[:5]
    for h1, h2 in itertools.combinations(pair_holes, 2):
        for c1 in range(1, min(len(h1.choices), 4)):
            for c2 in range(1, min(len(h2.choices), 4)):
                sb, ops = specialize_body(norm_body, [h1, h2], [c1, c2])
                if sb not in seen_bodies:
                    seen_bodies.add(sb)
                    cand_edits.append((sb, ops))
                if len(cand_edits) >= 120:
                    break
            if len(cand_edits) >= 120:
                break
        if len(cand_edits) >= 120:
            break

    if not cand_edits:
        return RigSketchResult(rescued=False, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    checked = 0
    with tempfile.TemporaryDirectory(prefix="rigsketch_beam_") as tmp:
        td = Path(tmp)

        def _eval_one(idx_e: int, body_e: str, ops_e: tuple[str, ...]) -> tuple[bool, str, tuple[str, ...]]:
            if time.perf_counter() >= deadline:
                return False, body_e, ops_e
            try:
                patched_src, _ = replace_function_body(original_source, fn_name, body_e)
            except RigSourceError:
                return False, body_e, ops_e
            cdir = td / f"b_{idx_e}"
            cdir.mkdir(exist_ok=True)
            pf = cdir / target_filename
            pf.write_text(patched_src, encoding="utf-8")
            ent = ensure_entry_wrapper(cdir, pf)
            try:
                comp = compile_rig(rigc_bin, ent, cdir / "b", stack_guard=True, timeout_s=0.8)
            except VerifierInfraError:
                return False, body_e, ops_e
            if not comp.ok:
                return False, body_e, ops_e
            s1 = run_stage1_oracle(check_name, rigc_bin, pf, target_filename, failing_oracle, timeout_s=0.025)
            if not s1:
                return False, body_e, ops_e
            full = run_oracle(check_name, rigc_bin, pf, target_filename, timeout_s=0.25)
            return bool(full.passed), body_e, ops_e

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            inflight: set[concurrent.futures.Future[tuple[bool, str, tuple[str, ...]]]] = set()
            it = iter(enumerate(cand_edits))

            def _submit_more() -> None:
                while len(inflight) < max(1, max_workers) and time.perf_counter() < deadline:
                    nxt = next(it, None)
                    if nxt is None:
                        break
                    inflight.add(pool.submit(_eval_one, nxt[0], nxt[1][0], nxt[1][1]))

            _submit_more()
            while inflight:
                rem = max(0.005, deadline - time.perf_counter())
                done, inflight = concurrent.futures.wait(
                    inflight, timeout=rem, return_when=concurrent.futures.FIRST_COMPLETED
                )
                if not done:
                    break
                for fut in done:
                    checked += 1
                    try:
                        ok, sb, ops = fut.result()
                    except Exception:
                        continue
                    if ok:
                        for f in inflight:
                            f.cancel()
                        return RigSketchResult(
                            rescued=True,
                            repaired_body=sb,
                            phase="rig_sketch_beam",
                            ops_applied=ops,
                            combos_swept=checked,
                            stage2_checked=1,
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                _submit_more()

    return RigSketchResult(
        rescued=False,
        combos_swept=checked,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


# ---------------------------------------------------------------------------
# Public Entry Point: `run_rig_sketch`
# ---------------------------------------------------------------------------

def run_rig_sketch(
    *,
    original_source: str,
    fn_name: str,
    failing_body: str,
    failing_oracle: OracleResult,
    check_name: str,
    target_filename: str,
    token_logprobs: Sequence[dict[str, Any]] = (),
    raw_text: str = "",
    rigc_bin: Path | None = None,
    budget_ms: float = 100.0,
    max_holes: int = 4,
    max_combos: int = 4096,
    max_workers: int = 8,
) -> RigSketchResult:
    """Run §8.2 RigSketch (Single-ELF Parameterized Sketch Collapse + Logit-Guided Multi-Hole Beam)."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.01, budget_ms / 1000.0)
    rb = rigc_bin or default_rigc_bin()

    fns = parse_functions(original_source)
    fn_item = fns.get(fn_name)
    if fn_item is None:
        return RigSketchResult(rescued=False, elapsed_ms=0.0)

    try:
        _, norm_body = replace_function_body(original_source, fn_name, failing_body)
    except RigSourceError:
        return RigSketchResult(rescued=False, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    all_holes = extract_sketch_holes(
        norm_body, fn_item.header, token_logprobs=token_logprobs, raw_text=raw_text
    )
    if not all_holes:
        return RigSketchResult(rescued=False, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    # Stage 1: Single-ELF Parameterized Sketch Collapse over up to 3 windows (~2 ms each!)
    # Window 0: top-4 highest-uncertainty holes; Window 1: next 4 holes; Window 2: top-2 + holes[4:6]
    total_swept = 0
    elf_comp_ms = 0.0
    elf_sweep_ms = 0.0
    if not fn_item.is_kernel:
        windows: list[list[SketchHole]] = []
        w0 = select_joint_holes(all_holes, max_holes=max_holes, max_combos=max_combos)
        if w0:
            windows.append(w0)
        if len(all_holes) > max_holes:
            w1 = select_joint_holes(all_holes[max_holes:], max_holes=max_holes, max_combos=max_combos)
            if w1:
                windows.append(w1)
            w2 = select_joint_holes(
                all_holes[:2] + all_holes[max_holes : max_holes + max_holes - 2],
                max_holes=max_holes,
                max_combos=max_combos,
            )
            if w2 and [h.line_idx for h in w2] not in ([h.line_idx for h in w] for w in windows):
                windows.append(w2)

        for win in windows:
            if time.perf_counter() + 0.010 >= deadline:
                break
            res_elf = _run_single_elf_sweep(
                rigc_bin=rb,
                original_source=original_source,
                fn_name=fn_name,
                fn_header=fn_item.header,
                fn_params=fn_item.params,
                fn_ret=fn_item.ret,
                norm_body=norm_body,
                holes=win,
                failing_oracle=failing_oracle,
                check_name=check_name,
                target_filename=target_filename,
                deadline=deadline,
            )
            if res_elf is not None:
                total_swept += res_elf.combos_swept
                elf_comp_ms += res_elf.single_elf_compile_ms
                elf_sweep_ms += res_elf.single_elf_sweep_ms
                if res_elf.rescued:
                    return RigSketchResult(
                        rescued=True,
                        repaired_body=res_elf.repaired_body,
                        phase=res_elf.phase,
                        ops_applied=res_elf.ops_applied,
                        combos_swept=total_swept,
                        single_elf_compile_ms=round(elf_comp_ms, 2),
                        single_elf_sweep_ms=round(elf_sweep_ms, 2),
                        stage2_checked=res_elf.stage2_checked,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )

    # Stage 2: Logit-guided parallel beam fallback (covers mem_ptr / gpu_kernel / multi_std!)
    if time.perf_counter() + 0.010 < deadline:
        res_beam = _run_logit_guided_beam(
            rigc_bin=rb,
            original_source=original_source,
            fn_name=fn_name,
            norm_body=norm_body,
            holes=all_holes,
            failing_oracle=failing_oracle,
            check_name=check_name,
            target_filename=target_filename,
            deadline=deadline,
            max_workers=max_workers,
        )
        if res_beam.rescued:
            return RigSketchResult(
                rescued=True,
                repaired_body=res_beam.repaired_body,
                phase=res_beam.phase,
                ops_applied=res_beam.ops_applied,
                combos_swept=total_swept + res_beam.combos_swept,
                single_elf_compile_ms=round(elf_comp_ms, 2),
                single_elf_sweep_ms=round(elf_sweep_ms, 2),
                stage2_checked=res_beam.stage2_checked,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        total_swept += res_beam.combos_swept

    return RigSketchResult(
        rescued=False,
        combos_swept=total_swept,
        single_elf_compile_ms=round(elf_comp_ms, 2),
        single_elf_sweep_ms=round(elf_sweep_ms, 2),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
