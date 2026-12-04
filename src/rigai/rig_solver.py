"""RigSolver: Deterministic 2-stage SSA repair engine + minimal-diff RLEF/EGCA teacher.

Sits between neural generation and Attempt-2 neural escalation:
- Phase 1 (0 neural tokens, ~0.5–5 ms): deterministic scope cleanup + iterative
  diagnostic-guided compile-error repairs (exploiting both pinned `rigc @ f51bb95`
  and Co-Evolution Wave 1 `rigc @ 562dc91` `got_type` + `hint` fields).
- Phase 2 (8 physical 5800X cores, wave-batched within strict wall-clock budget):
  2-stage bounded SSA mutation search:
    * Stage 1: compile + run ONLY the single failing counterexample across 8 cores
      with a tight timeout (rejects ~95%+ of wrong/infinite-loop mutations rapidly).
    * Stage 2: run `verify_map_scope` + the FULL multi-case independent oracle ONLY
      on Stage-1 survivors (zero overfitting, 100% harness verification parity).
- Self-teaching minimal-diff RLEF/EGCA harvester: logs every accepted repair as
  `(original_body, counterexample, exact_guilty_SSA_lines, minimal_patch_diff, verified_body)`
  into JSONL for zero-Frontier-cost Nano 3 training.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import math
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import (
    VerifierInfraError,
    compile_rig,
    ensure_entry_wrapper,
    inspect_map,
    verify_map_scope,
)
from rigai.oracles import OracleResult, run_oracle, run_stage1_oracle
from rigai.protocol import WorkOrder
from rigai.repair_slice import file_line_to_body_line
from rigai.rig_source import (
    RigSourceError,
    TOP_LEVEL_PREFIXES,
    replace_function_body,
    validate_candidate_body,
)

# ---------------------------------------------------------------------------
# Configuration & result dataclasses
# ---------------------------------------------------------------------------

_HARVEST_LOCK = threading.Lock()


@dataclass(frozen=True)
class RigSolverConfig:
    enabled: bool = True
    budget_ms: float = 50.0
    max_workers: int = 8
    wave_size: int = 8
    max_compile_steps: int = 6
    max_candidates: int = 160
    stage1_timeout_s: float = 0.020
    stage2_timeout_s: float = 1.0
    enable_scope_repair: bool = True
    enable_compile_repair: bool = True
    enable_semantic_search: bool = True
    use_rig_sketch: bool = False
    rig_sketch_budget_ms: float = 100.0
    harvest_path: str | None = None


@dataclass(frozen=True)
class RigSolverRepairRecord:
    order_id: str
    function_name: str
    compiler_revision: str
    failure_kind: str
    repair_phase: str
    mutation_ops: tuple[str, ...]
    guilty_lines: tuple[int, ...]
    original_body: str
    verified_body: str
    minimal_patch_diff: str
    counterexample: dict[str, Any] | None
    expected: Any
    actual: Any
    diagnostic: dict[str, Any] | None
    stage1_tested: int
    stage1_survivors: int
    stage2_tested: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RigSolverOutcome:
    rescued: bool
    verified_body: str | None = None
    patched_source: str | None = None
    compile_ms: float = 0.0
    oracle_ms: float = 0.0
    elapsed_ms: float = 0.0
    stage1_tested: int = 0
    stage1_survivors: int = 0
    stage2_tested: int = 0
    repair_record: RigSolverRepairRecord | None = None


# ---------------------------------------------------------------------------
# Lightweight Rig SSA parser & symbol table utilities
# ---------------------------------------------------------------------------

_VAL_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")
_PARAM_DECL_RE = re.compile(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)")
_BLOCK_HDR_RE = re.compile(
    r"^(?P<label>[A-Za-z_][A-Za-z0-9_]*)(?:\((?P<params>[^)]*)\))?"
    r"(?P<attrs>(?:\s+@[a-z]+\([^)]*\)|\s+align\(\d+\))*):\s*$"
)
_ASSIGN_RE = re.compile(
    r"^(?P<indent>\s+)(?P<lhs>%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[A-Za-z0-9_]+)\s*=\s*(?P<rhs>.+?)\s*$"
)
_OP_RHS_RE = re.compile(r"^(?P<op>[A-Za-z_][A-Za-z0-9_.]*)(?:\s+(?P<args>.*))?$")
_INT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_%])(-?\d+):(i64|i32|u8|bool)\b")
_FLT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_%])(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?):(f32|f64)\b")
_BR_COND_RE = re.compile(
    r"^(?P<indent>\s+)br\s+(?P<cond>%[A-Za-z_][A-Za-z0-9_]*|\d+:bool)\s*,\s*"
    r"(?P<t1>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*,\s*"
    r"(?P<t2>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$"
)
_BR_UNCOND_RE = re.compile(
    r"^(?P<indent>\s+)br\s+(?P<target>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>[^)]*)\)\s*$"
)
_RET_RE = re.compile(r"^(?P<indent>\s+)ret(?:\s+(?P<val>.+?))?\s*$")
_STORE_RE = re.compile(
    r"^(?P<indent>\s+)(?P<op>store(?:8|16|32|u)?\.[A-Za-z0-9_]+)\s+(?P<args>.+?)\s*$"
)
_CALL_VOID_RE = re.compile(
    r"^(?P<indent>\s+)call\s+(?P<fn>[A-Za-z_][A-Za-z0-9_.]*)\((?P<args>[^)]*)\)\s*$"
)

_CMP_OPS = ("lt", "le", "gt", "ge", "ult", "ule", "ugt", "uge", "eq", "ne")
_NON_COMMUTATIVE_BINOPS = {"sub", "div", "udiv", "rem", "urem", "shl", "shr", "sar"} | set(_CMP_OPS) - {"eq", "ne"}


def _split_top_args(arg_str: str) -> list[str]:
    """Split comma-separated SSA arguments while respecting parentheses."""
    if not arg_str or not arg_str.strip():
        return []
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in arg_str:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _parse_header_params(fn_header: str) -> dict[str, str]:
    m = re.search(r"\(([^)]*)\)", fn_header)
    if not m:
        return {}
    return {name: ty for name, ty in _PARAM_DECL_RE.findall(m.group(1))}


def _collect_symbol_table(
    lines: list[str],
    header_params: dict[str, str],
) -> tuple[dict[str, str], dict[int, int], set[str]]:
    """Return `(val_types, block_start_of_line, all_used_names)`."""
    val_types: dict[str, str] = dict(header_params)
    block_of: dict[int, int] = {}
    used: set[str] = set(header_params.keys())
    cur_blk = 0
    for idx, ln in enumerate(lines):
        for v in _VAL_RE.findall(ln):
            used.add(v)
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            cur_blk = idx
            block_of[idx] = idx
            if bm.group("params"):
                for name, ty in _PARAM_DECL_RE.findall(bm.group("params")):
                    val_types[name] = ty
                    used.add(name)
            continue
        block_of[idx] = cur_blk
        am = _ASSIGN_RE.match(ln)
        if am:
            val_types[am.group("lhs")] = am.group("ty")
            used.add(am.group("lhs"))
    return val_types, block_of, used


def _fresh_name(used: set[str], base: str = "%__rs") -> str:
    k = 1
    while f"{base}{k}" in used:
        k += 1
    name = f"{base}{k}"
    used.add(name)
    return name


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _compute_body_diff_and_lines(original_body: str, verified_body: str) -> tuple[str, tuple[int, ...]]:
    orig_lines = original_body.strip("\n").splitlines()
    ver_lines = verified_body.strip("\n").splitlines()
    diff = "".join(
        difflib.unified_diff(
            [ln + "\n" for ln in orig_lines],
            [ln + "\n" for ln in ver_lines],
            fromfile="a/body.rig",
            tofile="b/body.rig",
            n=1,
        )
    )
    guilty: list[int] = []
    sm = difflib.SequenceMatcher(a=orig_lines, b=ver_lines)
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if i1 < i2:
            guilty.extend(range(i1 + 1, i2 + 1))
        else:
            guilty.append(max(1, i1))
    return diff, tuple(sorted(set(guilty)))


def _append_harvest_record(harvest_path: str, record: RigSolverRepairRecord) -> None:
    p = Path(harvest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), separators=(",", ":")) + "\n"
    with _HARVEST_LOCK:
        with p.open("a", encoding="utf-8") as fh:
            fh.write(line)


# ---------------------------------------------------------------------------
# Phase 1A: Deterministic Scope / Formatting Sanitizer
# ---------------------------------------------------------------------------

_FENCE_OPEN_RE = re.compile(r"^\s*```(?:rig|ssa|ir)?\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")
_COL0_INST_RE = re.compile(
    r"^(?:%[A-Za-z_][A-Za-z0-9_]*\s*:|ret\b|br\b|br_if\b|store\w*\.\w+|call\s+|fence\b|barrier\b)"
)
_LABEL_NO_COLON_RE = re.compile(r"^(?P<lbl>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$")
_LABEL_WITH_RET_RE = re.compile(r"^(?P<lbl>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*->\s*[A-Za-z0-9_]+\s*:?\s*$")


def _strip_rig_comment(line: str) -> str:
    in_str = False
    i = 0
    while i < len(line):
        ch = line[i]
        if in_str:
            if ch == "\\" and i + 1 < len(line):
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in (";", "#") or (ch == "/" and i + 1 < len(line) and line[i + 1] == "/"):
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _normalize_line_spacing(line: str) -> str:
    if not line.strip():
        return ""
    if not line[0].isspace():
        # Block label: normalize `%x:i64` -> `%x: i64` inside block params
        m = _BLOCK_HDR_RE.match(line.strip())
        if m and m.group("params"):
            params = re.sub(r"(%[A-Za-z_][A-Za-z0-9_]*):(\S)", r"\1: \2", m.group("params"))
            params = re.sub(r",(\S)", r", \1", params)
            return f"{m.group('label')}({params}){m.group('attrs') or ''}:"
        return line.strip()
    s = line.strip()
    # Fix `%x:i64 =` -> `%x: i64 =`
    s = re.sub(r"^(%[A-Za-z_][A-Za-z0-9_]*):([A-Za-z0-9_]+)\s*=", r"\1: \2 =", s)
    # Fix missing space after comma outside strings
    if '"' not in s:
        s = re.sub(r",(\S)", r", \1", s)
    return "  " + s


def sanitize_candidate_body(raw_body: str, fn_name: str) -> list[tuple[str, str]]:
    """Deterministically recover clean Rig function body from scope/format slips.

    Strictly preserves scope: refuses bodies containing injected extra `fn` definitions.
    """
    text = raw_body.strip("\r\n")
    if not text.strip():
        return []

    ops: list[str] = []
    lines = text.splitlines()

    # Reject intentional multi-function injection (`}` followed by another `fn `)
    fn_decls = [ln.strip() for ln in lines if ln.strip().startswith(("fn ", "kernel fn "))]
    if len(fn_decls) > 1:
        return []
    if len(fn_decls) == 1:
        # Only unwrap if the single header matches `fn <fn_name>(`
        if re.match(rf"^(?:kernel\s+)?fn\s+{re.escape(fn_name)}\s*\(", fn_decls[0]):
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            if first_brace != -1:
                inner = text[first_brace + 1 : last_brace] if last_brace > first_brace else text[first_brace + 1 :]
                lines = inner.splitlines()
                ops.append("unwrap_target_header")
        else:
            return []

    # Strip leading / trailing markdown fences (even unclosed opening fence!)
    cleaned_lines: list[str] = []
    in_fence = False
    saw_fence = False
    for ln in lines:
        if _FENCE_OPEN_RE.match(ln) and not saw_fence:
            saw_fence = True
            in_fence = True
            ops.append("strip_fence")
            continue
        if _FENCE_CLOSE_RE.match(ln):
            if in_fence or cleaned_lines:
                ops.append("strip_close_fence")
                break
            continue
        cleaned_lines.append(ln)
    lines = cleaned_lines

    # Drop leading prose lines before the first block label (e.g. `entry:`)
    first_label_idx: int | None = None
    for idx, ln in enumerate(lines):
        st = _strip_rig_comment(ln).strip()
        if not st:
            continue
        if _BLOCK_HDR_RE.match(st) or _LABEL_WITH_RET_RE.match(st) or st == "entry":
            first_label_idx = idx
            break
    if first_label_idx is not None and first_label_idx > 0:
        lines = lines[first_label_idx:]
        ops.append("drop_leading_prose")

    # Strip trailing stray `}` if model closed the function body brace
    while lines and lines[-1].strip() == "}":
        lines.pop()
        ops.append("strip_trailing_brace")

    out: list[str] = []
    for ln in lines:
        no_cmt = _strip_rig_comment(ln)
        if no_cmt != ln.rstrip():
            if "strip_comment" not in ops:
                ops.append("strip_comment")
        st = no_cmt.strip()
        if not st:
            continue
        if any(st.startswith(pref) for pref in TOP_LEVEL_PREFIXES):
            return []
        if "{" in st or "}" in st:
            return []

        m_ret_lbl = _LABEL_WITH_RET_RE.match(st)
        if m_ret_lbl:
            out.append(_normalize_line_spacing(f"{m_ret_lbl.group('lbl')}:"))
            ops.append("fix_label_ret_arrow")
            continue

        if not no_cmt[0].isspace():
            if _BLOCK_HDR_RE.match(st):
                out.append(_normalize_line_spacing(st))
            elif _COL0_INST_RE.match(st):
                out.append(_normalize_line_spacing("  " + st))
                if "indent_col0_inst" not in ops:
                    ops.append("indent_col0_inst")
            elif _LABEL_NO_COLON_RE.match(st):
                out.append(_normalize_line_spacing(st + ":"))
                ops.append("add_label_colon")
            else:
                out.append(no_cmt)
        else:
            out.append(_normalize_line_spacing(no_cmt))

    if not out:
        return []
    candidate = "\n".join(out)
    try:
        norm = validate_candidate_body(candidate)
    except RigSourceError:
        return []
    if norm.strip("\n") == raw_body.strip("\n"):
        return []
    desc = "+".join(dict.fromkeys(ops)) if ops else "sanitize_body"
    return [(f"scope:{desc}", norm)]


# ---------------------------------------------------------------------------
# Phase 1B: Deterministic Compile-Error Repair Rules (f51bb95 + Wave-1 562dc91)
# ---------------------------------------------------------------------------

_OP_ALIASES: dict[str, str] = {
    "sdiv": "div",
    "srem": "rem",
    "mod": "rem",
    "smod": "rem",
    "umod": "urem",
    "ashr": "sar",
    "lshr": "shr",
    "lsl": "shl",
    "asr": "sar",
    "lsr": "shr",
    "popcount": "popcnt",
    "ctz": "tzcnt",
    "clz": "lzcnt",
    "bswap64": "bswap",
    "icmp": "",
}

_DOUBLE_DOT_CASTS: dict[str, str] = {
    "sext.i32.i64": "sext.i64",
    "zext.i32.i64": "zext.i64",
    "zext.bool.i64": "zext.i64",
    "zext.u8.i64": "zext.i64",
    "trunc.i64.i32": "trunc.i32",
    "fpext.f32.f64": "fpext.f64",
    "fptrunc.f64.f32": "fptrunc.f32",
    "sitofp.i64.f32": "sitofp.f32",
    "sitofp.i32.f32": "sitofp.f32",
    "sitofp.i64.f64": "sitofp.f64",
    "sitofp.i32.f64": "sitofp.f64",
    "fptosi.f32.i64": "fptosi.i64",
    "fptosi.f64.i64": "fptosi.i64",
    "fptosi.f32.i32": "fptosi.i32",
    "fptosi.f64.i32": "fptosi.i32",
    "load.f32x8": "loadu.f32x8",
    "store.f32x8": "storeu.f32x8",
    "load.f32x4": "loadu.f32x4",
    "store.f32x4": "storeu.f32x4",
    "load8.u8": "load8.i64",
    "store8.u8": "store8.i64",
}

_SAME_TYPE_OPS = {
    "add", "sub", "mul", "div", "rem", "udiv", "urem",
    "and", "or", "xor", "shl", "shr", "sar", "select",
    "min", "max", "fma", "sqrt", "abs", "floor", "ceil", "round",
    "load", "loadu", "splat", "popcnt", "tzcnt", "lzcnt", "bswap",
}


def _zero_lit(ty: str) -> str:
    if ty in ("f32", "f64"):
        return f"0.0:{ty}"
    return f"0:{ty}"


def _cast_instruction(src_val: str, src_ty: str, dst_ty: str, used: set[str]) -> list[tuple[str, list[str], str]]:
    """Return list of `(desc, inserted_lines, cast_val_name)` converting `src_val: src_ty` -> `dst_ty`."""
    if src_ty == dst_ty:
        return []
    out: list[tuple[str, list[str], str]] = []
    if src_ty == "bool" and dst_ty == "i64":
        v = _fresh_name(used)
        out.append(("cast:zext.i64", [f"  {v}: i64 = zext.i64 {src_val}"], v))
    elif src_ty == "bool" and dst_ty == "i32":
        v1 = _fresh_name(used)
        v2 = _fresh_name(used)
        out.append(("cast:zext+trunc.i32", [f"  {v1}: i64 = zext.i64 {src_val}", f"  {v2}: i32 = trunc.i32 {v1}"], v2))
    elif src_ty == "i32" and dst_ty == "i64":
        v1 = _fresh_name(set(used))
        out.append(("cast:sext.i64", [f"  {v1}: i64 = sext.i64 {src_val}"], v1))
        out.append(("cast:zext.i64", [f"  {v1}: i64 = zext.i64 {src_val}"], v1))
    elif src_ty == "i64" and dst_ty == "i32":
        v = _fresh_name(used)
        out.append(("cast:trunc.i32", [f"  {v}: i32 = trunc.i32 {src_val}"], v))
    elif src_ty in ("i64", "i32") and dst_ty == "bool":
        v = _fresh_name(used)
        out.append((f"cast:ne.{src_ty}", [f"  {v}: bool = ne.{src_ty} {src_val}, 0:{src_ty}"], v))
    elif src_ty in ("i64", "i32") and dst_ty in ("f32", "f64"):
        v = _fresh_name(used)
        out.append((f"cast:sitofp.{dst_ty}", [f"  {v}: {dst_ty} = sitofp.{dst_ty} {src_val}"], v))
    elif src_ty == "f32" and dst_ty == "f64":
        v = _fresh_name(used)
        out.append(("cast:fpext.f64", [f"  {v}: f64 = fpext.f64 {src_val}"], v))
    elif src_ty == "f64" and dst_ty == "f32":
        v = _fresh_name(used)
        out.append(("cast:fptrunc.f32", [f"  {v}: f32 = fptrunc.f32 {src_val}"], v))
    elif src_ty in ("f32", "f64") and dst_ty in ("i64", "i32"):
        v = _fresh_name(used)
        out.append((f"cast:fptosi.{dst_ty}", [f"  {v}: {dst_ty} = fptosi.{dst_ty} {src_val}"], v))
    elif src_ty == "f32" and dst_ty in ("f32x4", "f32x8"):
        v = _fresh_name(used)
        out.append((f"cast:splat.{dst_ty}", [f"  {v}: {dst_ty} = splat.{dst_ty} {src_val}"], v))
    return out


def _infer_arg_type(tok: str, val_types: dict[str, str]) -> str | None:
    tok = tok.strip()
    if tok in val_types:
        return val_types[tok]
    m = re.match(r"^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?:([A-Za-z0-9_]+)$", tok)
    if m:
        return m.group(1)
    return None


def _replace_word_val(line: str, old_val: str, new_val: str) -> str:
    return re.sub(rf"{re.escape(old_val)}(?![A-Za-z0-9_])", new_val, line)


def _lower_missing_op(
    lhs: str,
    ty: str,
    op_full: str,
    args: list[str],
    used: set[str],
) -> tuple[str, list[str]] | None:
    """Deterministically lower commonly hallucinated Rig ops into valid typed SSA."""
    parts = op_full.split(".")
    base = parts[0]
    op_ty = parts[1] if len(parts) == 2 else ty

    if base == "abs" and op_ty in ("i64", "i32") and len(args) == 1:
        x = args[0]
        v_neg = _fresh_name(used)
        v_lt = _fresh_name(used)
        return (
            f"lower:abs.{op_ty}",
            [
                f"  {v_neg}: {op_ty} = sub.{op_ty} 0:{op_ty}, {x}",
                f"  {v_lt}: bool = lt.{op_ty} {x}, 0:{op_ty}",
                f"  {lhs}: {ty} = select.{op_ty} {v_lt}, {v_neg}, {x}",
            ],
        )

    if base in ("min", "max", "umin", "umax") and op_ty in ("i64", "i32") and len(args) == 2:
        a, b = args
        cmp_op = {"min": "lt", "max": "gt", "umin": "ult", "umax": "ugt"}[base]
        v_c = _fresh_name(used)
        return (
            f"lower:{base}.{op_ty}",
            [
                f"  {v_c}: bool = {cmp_op}.{op_ty} {a}, {b}",
                f"  {lhs}: {ty} = select.{op_ty} {v_c}, {a}, {b}",
            ],
        )

    if base == "neg" and op_ty in ("i64", "i32", "f32", "f64") and len(args) == 1:
        x = args[0]
        return (
            f"lower:neg.{op_ty}",
            [f"  {lhs}: {ty} = sub.{op_ty} {_zero_lit(op_ty)}, {x}"],
        )

    if base == "not" and op_ty == "bool" and len(args) == 1:
        x = args[0]
        return (
            "lower:not.bool",
            [f"  {lhs}: bool = xor.bool {x}, 1:bool"],
        )

    if base == "fma" and op_ty in ("i64", "i32") and len(args) == 3:
        a, b, c = args
        v_p = _fresh_name(used)
        return (
            f"lower:fma.{op_ty}",
            [
                f"  {v_p}: {op_ty} = mul.{op_ty} {a}, {b}",
                f"  {lhs}: {ty} = add.{op_ty} {v_p}, {c}",
            ],
        )

    if base in ("clamp", "uclamp") and op_ty in ("i64", "i32", "f32", "f64") and len(args) == 3:
        x, lo, hi = args
        if op_ty in ("f32", "f64"):
            v_lo = _fresh_name(used)
            return (
                f"lower:clamp.{op_ty}",
                [
                    f"  {v_lo}: {op_ty} = max.{op_ty} {x}, {lo}",
                    f"  {lhs}: {ty} = min.{op_ty} {v_lo}, {hi}",
                ],
            )
        lt_op = "ult" if base == "uclamp" else "lt"
        gt_op = "ugt" if base == "uclamp" else "gt"
        v_c1 = _fresh_name(used)
        v_m1 = _fresh_name(used)
        v_c2 = _fresh_name(used)
        return (
            f"lower:{base}.{op_ty}",
            [
                f"  {v_c1}: bool = {lt_op}.{op_ty} {x}, {lo}",
                f"  {v_m1}: {op_ty} = select.{op_ty} {v_c1}, {lo}, {x}",
                f"  {v_c2}: bool = {gt_op}.{op_ty} {v_m1}, {hi}",
                f"  {lhs}: {ty} = select.{op_ty} {v_c2}, {hi}, {v_m1}",
            ],
        )

    return None


def _disambiguate_block(lines: list[str], idx: int) -> list[str] | None:
    """Retarget branches by arity when two blocks share a label."""
    duplicate = _BLOCK_HDR_RE.match(lines[idx])
    if not duplicate:
        return None
    label = duplicate["label"]
    headers = [m for ln in lines if (m := _BLOCK_HDR_RE.match(ln))]
    arities = [len(_PARAM_DECL_RE.findall(m["params"] or "")) for m in headers if m["label"] == label]
    if len(arities) != 2 or arities[0] == arities[1]:
        return None
    arity = len(_PARAM_DECL_RE.findall(duplicate["params"] or ""))
    fresh = _fresh_name({m["label"] for m in headers}, base=f"{label}_r")
    result = list(lines)
    result[idx] = fresh + lines[idx][len(label):]
    target = re.compile(rf"{re.escape(label)}(?:\(([^()]*)\))?")
    for i, ln in enumerate(lines):
        branch = re.fullmatch(r"(\s+br(?:\.prob\([^)]*\))?\s+)(.+)", ln)
        if not branch:
            continue
        args = _split_top_args(branch[2])
        for j, arg in enumerate(args):
            dest = target.fullmatch(arg)
            if dest and len(_split_top_args(dest[1] or "")) == arity:
                args[j] = fresh + arg[len(label):]
                result[i] = branch[1] + ", ".join(args)
    return result


def _propose_compile_fixes(
    body: str,
    diag: dict[str, Any] | None,
    body_line_1based: int | None,
    fn_header: str,
    expected_ret: str,
    helper_sigs: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Return prioritized `(op_desc, new_body)` compile-error repairs for one diagnostic."""
    lines = body.strip("\n").splitlines()
    if not lines:
        return []
    header_params = _parse_header_params(fn_header)
    val_types, block_of, used = _collect_symbol_table(lines, header_params)

    err = str(diag.get("err", "")) if diag else ""
    expected_str = str(diag.get("expected", "")) if diag and diag.get("expected") is not None else ""
    got_str = str(diag.get("got", "")) if diag and diag.get("got") is not None else ""
    got_type = str(diag.get("got_type", "")) if diag and diag.get("got_type") is not None else ""
    hint_str = str(diag.get("hint", "")) if diag and diag.get("hint") is not None else ""

    idx = (body_line_1based - 1) if (body_line_1based is not None and 1 <= body_line_1based <= len(lines)) else None
    proposals: list[tuple[str, str]] = []
    seen_bodies: set[str] = {body.strip("\n")}

    def _add(desc: str, new_lines: list[str]) -> None:
        txt = "\n".join(new_lines)
        if txt in seen_bodies:
            return
        try:
            norm = validate_candidate_body(txt)
        except RigSourceError:
            return
        if norm.strip("\n") in seen_bodies:
            return
        seen_bodies.add(norm.strip("\n"))
        proposals.append((desc, norm))

    if idx is None:
        return proposals

    cur_line = lines[idx]

    # --- 1. `redefined_value`: block-scoped SSA alpha-renaming ---
    if err == "redefined_value":
        am = _ASSIGN_RE.match(cur_line)
        bm = _BLOCK_HDR_RE.match(cur_line)
        if am:
            old_v = am.group("lhs")
            new_v = _fresh_name(set(used), base=f"{old_v}_r")
            nl = list(lines)
            # Rename ONLY LHS on defining line (RHS keeps reference to prior def!),
            # then rename all uses of old_v in the rest of this basic block.
            nl[idx] = f"{am.group('indent')}{new_v}: {am.group('ty')} = {am.group('rhs')}"
            j = idx + 1
            while j < len(nl) and not _BLOCK_HDR_RE.match(nl[j]):
                # Stop renaming if somehow redefined again later
                am_j = _ASSIGN_RE.match(nl[j])
                if am_j and am_j.group("lhs") == old_v:
                    nl[j] = f"{am_j.group('indent')}{am_j.group('lhs')}: {am_j.group('ty')} = {_replace_word_val(am_j.group('rhs'), old_v, new_v)}"
                    break
                nl[j] = _replace_word_val(nl[j], old_v, new_v)
                j += 1
            _add(f"alpha_rename:{old_v}->{new_v}@L{idx+1}", nl)
        elif bm and bm.group("params"):
            # Redefined block parameter name (e.g. `exit(%r: i64):` when `%r` was already used)
            bad_v = got_str if got_str.startswith("%") else None
            for param in reversed(list(_PARAM_DECL_RE.finditer(cur_line))):
                old_v = param[1]
                if bad_v and old_v != bad_v:
                    continue
                new_v = _fresh_name(set(used), base=f"{old_v}_b")
                nl = list(lines)
                # Rename a single declaration even when the name occurs twice
                # in this block's parameter list.
                start, end = param.span(1)
                nl[idx] = cur_line[:start] + new_v + cur_line[end:]
                j = idx + 1
                while j < len(nl) and not _BLOCK_HDR_RE.match(nl[j]):
                    nl[j] = _replace_word_val(nl[j], old_v, new_v)
                    j += 1
                _add(f"alpha_rename_bparam:{old_v}->{new_v}@L{idx+1}", nl)

    if err == "redefined_block":
        renamed = _disambiguate_block(lines, idx)
        if renamed:
            _add(f"rename_block@L{idx+1}", renamed)

    # --- 2. Inline `splat.*` hoisting (occurs as `syntax`) ---
    inline_splat = re.search(
        r"\b(splat\.(f32x8|f32x4)\s+(?:-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?:f32|%[A-Za-z_][A-Za-z0-9_]*))",
        cur_line,
    )
    if inline_splat and not re.match(r"^\s*%[A-Za-z_][A-Za-z0-9_]*\s*:\s*f32x[48]\s*=\s*splat\.", cur_line):
        splat_expr = inline_splat.group(1)
        vec_ty = inline_splat.group(2)
        v_sp = _fresh_name(set(used))
        nl = list(lines)
        nl[idx] = cur_line.replace(splat_expr, v_sp, 1)
        nl.insert(idx, f"  {v_sp}: {vec_ty} = {splat_expr}")
        _add(f"hoist_inline_splat:{vec_ty}@L{idx+1}", nl)

    # --- 3. Chained boolean comparisons (`ge.i64 ... and le.i64 ...` -> `syntax` / `missing_terminator`) ---
    am = _ASSIGN_RE.match(cur_line)
    if am:
        rhs = am.group("rhs")
        m_chain = re.match(
            r"^(?P<op1>(?:lt|le|gt|ge|ult|ule|ugt|uge|eq|ne)\.\w+\s+[^,]+,\s*[^\s]+)\s+"
            r"(?P<comb>and|or|&&|\|\|)(?:\s+bool)?\s+"
            r"(?P<op2>(?:lt|le|gt|ge|ult|ule|ugt|uge|eq|ne)\.\w+\s+.+)$",
            rhs,
        )
        if m_chain:
            comb = "and.bool" if m_chain.group("comb") in ("and", "&&") else "or.bool"
            u_copy = set(used)
            v1 = _fresh_name(u_copy)
            v2 = _fresh_name(u_copy)
            nl = list(lines)
            nl[idx : idx + 1] = [
                f"  {v1}: bool = {m_chain.group('op1').strip()}",
                f"  {v2}: bool = {m_chain.group('op2').strip()}",
                f"  {am.group('lhs')}: bool = {comb} {v1}, {v2}",
            ]
            _add(f"split_chained_bool:{comb}@L{idx+1}", nl)

    # --- 4. `bad_literal` or scalar literal inside SIMD op (`3.0:f32x8` or `0.5:f32` in `*.f32x8`) ---
    if am:
        lhs, ty, rhs = am.group("lhs"), am.group("ty"), am.group("rhs")
        op_m = _OP_RHS_RE.match(rhs)
        if op_m:
            op_full = op_m.group("op")
            op_args_str = op_m.group("args") or ""
            op_args = _split_top_args(op_args_str)

            # 4a. Vector literal like `3.0:f32x8` or scalar `0.5:f32` in `*.f32x8`/`*.f32x4`
            vec_match = re.search(r"\.(f32x8|f32x4)$", op_full)
            if vec_match and not op_full.startswith(("splat.", "insert.", "vec4.")):
                vec_ty = vec_match.group(1)
                bad_vlit = re.search(
                    r"(?<![A-Za-z0-9_%])(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?):(f32x8|f32x4|f32|f64|i64|i32)\b",
                    op_args_str,
                )
                if bad_vlit:
                    num = bad_vlit.group(1)
                    if "." not in num and "e" not in num and "E" not in num:
                        num = num + ".0"
                    v_sp = _fresh_name(set(used))
                    new_args = op_args_str[: bad_vlit.start()] + v_sp + op_args_str[bad_vlit.end() :]
                    nl = list(lines)
                    nl[idx : idx + 1] = [
                        f"  {v_sp}: {vec_ty} = splat.{vec_ty} {num}:f32",
                        f"  {lhs}: {ty} = {op_full} {new_args}",
                    ]
                    _add(f"hoist_simd_lit:{vec_ty}@L{idx+1}", nl)

            # 4b. Hallucinated op lowering (`abs.i64`, `min.i64`, `max.i64`, `neg.*`, `not.bool`, `fma.i64`, `clamp.*`)
            lowered = _lower_missing_op(lhs, ty, op_full, op_args, set(used))
            if lowered is not None:
                desc, repl = lowered
                nl = list(lines)
                nl[idx : idx + 1] = repl
                _add(f"{desc}@L{idx+1}", nl)

            # 4c. Double-dot casts & exact alias rewrites (`sext.i32.i64`, `sdiv.i64`, `cmp.lt.i64`, `load.f32x8`)
            if op_full in _DOUBLE_DOT_CASTS:
                new_op = _DOUBLE_DOT_CASTS[op_full]
                nl = list(lines)
                nl[idx] = f"  {lhs}: {ty} = {new_op}" + (f" {op_args_str}" if op_args_str else "")
                _add(f"alias_op:{op_full}->{new_op}@L{idx+1}", nl)
            elif op_full.startswith("cmp.") and len(op_full.split(".")) == 3:
                _, pred, cty = op_full.split(".")
                new_op = f"{pred}.{cty}"
                nl = list(lines)
                nl[idx] = f"  {lhs}: {ty} = {new_op} {op_args_str}"
                _add(f"alias_cmp:{op_full}->{new_op}@L{idx+1}", nl)
            elif "." in op_full:
                base, suf = op_full.split(".", 1)
                if base in _OP_ALIASES and _OP_ALIASES[base]:
                    new_op = f"{_OP_ALIASES[base]}.{suf}"
                    nl = list(lines)
                    nl[idx] = f"  {lhs}: {ty} = {new_op} {op_args_str}"
                    _add(f"alias_op:{op_full}->{new_op}@L{idx+1}", nl)
            elif op_full not in ("call", "alloca", "data", "global_id", "local_id", "group_id", "syscall"):
                # Missing `.type` suffix on op!
                if op_full in _CMP_OPS:
                    inferred = next((_infer_arg_type(a, val_types) for a in op_args if _infer_arg_type(a, val_types)), None)
                    if inferred:
                        nl = list(lines)
                        nl[idx] = f"  {lhs}: {ty} = {op_full}.{inferred} {op_args_str}"
                        _add(f"add_op_suffix:{op_full}.{inferred}@L{idx+1}", nl)
                else:
                    base = _OP_ALIASES.get(op_full, op_full)
                    if base:
                        nl = list(lines)
                        nl[idx] = f"  {lhs}: {ty} = {base}.{ty} {op_args_str}"
                        _add(f"add_op_suffix:{base}.{ty}@L{idx+1}", nl)

            # 4d. Op suffix vs LHS/operand mismatch (e.g. `%z: f32 = select.bool ...` or `lt.i32 %a64, 0:i64`)
            if "." in op_full:
                base, suf = op_full.split(".", 1)
                if base in _SAME_TYPE_OPS and suf != ty:
                    nl = list(lines)
                    nl[idx] = f"  {lhs}: {ty} = {base}.{ty} {op_args_str}"
                    _add(f"fix_op_suffix:{op_full}->{base}.{ty}@L{idx+1}", nl)
                    nl2 = list(lines)
                    nl2[idx] = f"  {lhs}: {suf} = {op_full} {op_args_str}"
                    _add(f"fix_lhs_type:{ty}->{suf}@L{idx+1}", nl2)
                elif base in _CMP_OPS:
                    if ty != "bool":
                        nl = list(lines)
                        nl[idx] = f"  {lhs}: bool = {op_full} {op_args_str}"
                        _add(f"fix_cmp_lhs:bool@L{idx+1}", nl)
                    arg_tys = [t for a in op_args if (t := _infer_arg_type(a, val_types)) is not None]
                    if arg_tys and arg_tys[0] != suf:
                        nl = list(lines)
                        nl[idx] = f"  {lhs}: {ty} = {base}.{arg_tys[0]} {op_args_str}"
                        _add(f"fix_cmp_suffix:{op_full}->{base}.{arg_tys[0]}@L{idx+1}", nl)

            # 4e. Bare numeric literals missing `:T` suffix (`add.i64 %x, 1` -> `1:i64`, `global_id 0` -> `0:i64`)
            lit_target_ty: str | None = None
            if "." in op_full:
                base, suf = op_full.split(".", 1)
                if base == "splat":
                    lit_target_ty = "f32"
                elif base == "ptradd":
                    lit_target_ty = "i64"
                else:
                    lit_target_ty = suf
            elif op_full in ("global_id", "local_id", "group_id", "alloca"):
                lit_target_ty = "i64"
            if lit_target_ty and op_args:
                fixed_args = []
                changed_lit = False
                for a in op_args:
                    if re.match(r"^-?\d+(?:\.\d+)?$", a):
                        num = a
                        if lit_target_ty in ("f32", "f64") and "." not in num:
                            num += ".0"
                        fixed_args.append(f"{num}:{lit_target_ty}")
                        changed_lit = True
                    else:
                        fixed_args.append(a)
                if changed_lit:
                    nl = list(lines)
                    nl[idx] = f"  {lhs}: {ty} = {op_full} {', '.join(fixed_args)}"
                    _add(f"add_lit_suffix:{lit_target_ty}@L{idx+1}", nl)

            # 4f. Mismatched literal suffix or operand type -> fix literal or insert explicit cast!
            if err in ("type_mismatch", "bad_literal", "bad_op_type"):
                # Determine expected operand type from op suffix or diagnostic `expected`
                exp_op_ty: str | None = None
                if expected_str in ("i64", "i32", "f32", "f64", "bool", "f32x4", "f32x8"):
                    exp_op_ty = expected_str
                elif "." in op_full:
                    base, suf = op_full.split(".", 1)
                    if base == "ptradd":
                        exp_op_ty = "i64"
                    elif base == "splat":
                        exp_op_ty = "f32"
                    elif suf in ("i64", "i32", "f32", "f64", "bool", "f32x4", "f32x8"):
                        exp_op_ty = suf

                if exp_op_ty and op_args:
                    # First try rewriting mismatched literal suffixes on this line
                    new_args_lit = list(op_args)
                    lit_changed = False
                    for ai, a in enumerate(op_args):
                        # Skip condition arg 0 of select (must stay bool) and ptr arg 0 of ptradd
                        if op_full.startswith("select.") and ai == 0:
                            continue
                        if op_full == "ptradd.ptr" and ai == 0:
                            continue
                        ml = re.match(r"^(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?):([A-Za-z0-9_]+)$", a)
                        if ml and ml.group(2) != exp_op_ty:
                            num = ml.group(1)
                            if exp_op_ty in ("f32", "f64"):
                                if "." not in num and "e" not in num and "E" not in num:
                                    num += ".0"
                            elif exp_op_ty in ("i64", "i32", "bool"):
                                num = num.split(".")[0]
                            new_args_lit[ai] = f"{num}:{exp_op_ty}"
                            lit_changed = True
                    if lit_changed:
                        nl = list(lines)
                        nl[idx] = f"  {lhs}: {ty} = {op_full} {', '.join(new_args_lit)}"
                        _add(f"fix_lit_type:{exp_op_ty}@L{idx+1}", nl)

                    # Second: insert explicit cast for mismatched SSA operand!
                    for ai, a in enumerate(op_args):
                        if op_full.startswith("select.") and ai == 0:
                            want_t = "bool"
                        elif op_full == "ptradd.ptr" and ai == 0:
                            continue
                        else:
                            want_t = exp_op_ty
                        if a.startswith("%"):
                            src_t = val_types.get(a) or (got_type if a == got_str else None)
                            if src_t and src_t != want_t:
                                casts = _cast_instruction(a, src_t, want_t, set(used))
                                # Prioritize cast suggested by Wave-1 rigc `hint`!
                                if hint_str:
                                    casts.sort(key=lambda c: 0 if c[0].split(":", 1)[-1] in hint_str else 1)
                                for c_desc, ins_lines, c_val in casts:
                                    na = list(op_args)
                                    na[ai] = c_val
                                    nl = list(lines)
                                    nl[idx : idx + 1] = ins_lines + [f"  {lhs}: {ty} = {op_full} {', '.join(na)}"]
                                    _add(f"{c_desc}:{a}@L{idx+1}", nl)

    # --- 5. `ret %v` type mismatch -> insert cast to `expected_ret` or fix bare literal ---
    rm = _RET_RE.match(cur_line)
    if rm and rm.group("val"):
        rv = rm.group("val").strip()
        if rv.startswith("%"):
            src_t = val_types.get(rv) or got_type
            if src_t and src_t != expected_ret:
                casts = _cast_instruction(rv, src_t, expected_ret, set(used))
                if hint_str:
                    casts.sort(key=lambda c: 0 if c[0].split(":", 1)[-1] in hint_str else 1)
                for c_desc, ins_lines, c_val in casts:
                    nl = list(lines)
                    nl[idx : idx + 1] = ins_lines + [f"  ret {c_val}"]
                    _add(f"ret_{c_desc}@L{idx+1}", nl)
        elif re.match(r"^-?\d+(?:\.\d+)?$", rv) and expected_ret != "void":
            num = rv + (".0" if expected_ret in ("f32", "f64") and "." not in rv else "")
            nl = list(lines)
            nl[idx] = f"  ret {num}:{expected_ret}"
            _add(f"ret_lit_suffix:{expected_ret}@L{idx+1}", nl)
        else:
            ml = re.match(r"^(-?\d+(?:\.\d+)?):([A-Za-z0-9_]+)$", rv)
            if ml and ml.group(2) != expected_ret and expected_ret != "void":
                num = ml.group(1)
                if expected_ret in ("f32", "f64") and "." not in num:
                    num += ".0"
                elif expected_ret in ("i64", "i32", "bool"):
                    num = num.split(".")[0]
                nl = list(lines)
                nl[idx] = f"  ret {num}:{expected_ret}"
                _add(f"ret_fix_lit:{expected_ret}@L{idx+1}", nl)

    # --- 6. `store` alias (`store.f32x8` -> `storeu.f32x8`, `store8.u8` -> `store8.i64`) & cast ---
    sm = _STORE_RE.match(cur_line)
    if sm:
        sop = sm.group("op")
        sargs = _split_top_args(sm.group("args"))
        if sop in _DOUBLE_DOT_CASTS:
            nl = list(lines)
            nl[idx] = f"  {_DOUBLE_DOT_CASTS[sop]} {sm.group('args')}"
            _add(f"alias_store:{sop}@L{idx+1}", nl)
        elif len(sargs) == 2 and "." in sop:
            want_t = sop.split(".", 1)[1]
            val_arg = sargs[1]
            if val_arg.startswith("%"):
                src_t = val_types.get(val_arg)
                if src_t and src_t != want_t:
                    for c_desc, ins_lines, c_val in _cast_instruction(val_arg, src_t, want_t, set(used)):
                        nl = list(lines)
                        nl[idx : idx + 1] = ins_lines + [f"  {sop} {sargs[0]}, {c_val}"]
                        _add(f"store_{c_desc}@L{idx+1}", nl)

    # --- 7. General syntax fixes on failing line (`br_if`, typed args `%x:i64`, missing `:`) ---
    if re.search(r"\bbr_if\b|\bbr\.cond\b", cur_line):
        nl = list(lines)
        nl[idx] = re.sub(r"\b(?:br_if|br\.cond)\b", "br", cur_line)
        _add(f"fix_br_if@L{idx+1}", nl)

    if am is None and not _BLOCK_HDR_RE.match(cur_line):
        # Strip accidental typed operands like `call foo(%a: i64, %b: i64)` or `br loop(%i: i64)`
        stripped_typed = re.sub(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z0-9_]+", r"\1", cur_line)
        if stripped_typed != cur_line:
            nl = list(lines)
            nl[idx] = stripped_typed
            _add(f"strip_arg_types@L{idx+1}", nl)
    elif am is not None:
        # Strip accidental typed operands on RHS only!
        rhs_clean = re.sub(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z0-9_]+", r"\1", am.group("rhs"))
        if rhs_clean != am.group("rhs"):
            nl = list(lines)
            nl[idx] = f"  {am.group('lhs')}: {am.group('ty')} = {rhs_clean}"
            _add(f"strip_rhs_arg_types@L{idx+1}", nl)

    # --- 8. `missing_terminator`: append `ret` at end of unterminated block ---
    if err == "missing_terminator":
        # Find end of the basic block containing `idx`
        end_idx = idx
        while end_idx + 1 < len(lines) and not _BLOCK_HDR_RE.match(lines[end_idx + 1]):
            end_idx += 1
        if expected_ret == "void":
            nl = list(lines)
            nl.insert(end_idx + 1, "  ret")
            _add(f"add_ret_void@L{end_idx+1}", nl)
        else:
            # Look backward in this block for last SSA def matching expected_ret
            for k in range(end_idx, block_of.get(idx, 0) - 1, -1):
                am_k = _ASSIGN_RE.match(lines[k])
                if am_k and am_k.group("ty") == expected_ret:
                    nl = list(lines)
                    nl.insert(end_idx + 1, f"  ret {am_k.group('lhs')}")
                    _add(f"add_ret:{am_k.group('lhs')}@L{end_idx+1}", nl)
                    break

    # --- 9. `undef_value`: fuzzy-match live `%val` or synthesize zero/one splat ---
    if err == "undef_value":
        undef_v = got_str if got_str.startswith("%") else None
        if undef_v is None:
            # Find any %val on RHS of `cur_line` not in earlier val_types
            earlier_types, _, _ = _collect_symbol_table(lines[:idx], header_params)
            rhs_part = am.group("rhs") if am else cur_line
            for v in _VAL_RE.findall(rhs_part):
                if v not in earlier_types:
                    undef_v = v
                    break
        if undef_v:
            # Check if `%z`/`%zero`/`%one` in vector context
            if undef_v in ("%z", "%zero", "%zeros", "%one", "%ones"):
                vec_ty = None
                if am and am.group("ty") in ("f32x4", "f32x8"):
                    vec_ty = am.group("ty")
                elif "f32x8" in cur_line or "f32x8" in fn_header:
                    vec_ty = "f32x8"
                elif "f32x4" in cur_line or "f32x4" in fn_header:
                    vec_ty = "f32x4"
                if vec_ty:
                    lit = "1.0:f32" if "one" in undef_v else "0.0:f32"
                    nl = list(lines)
                    nl.insert(idx, f"  {undef_v}: {vec_ty} = splat.{vec_ty} {lit}")
                    _add(f"synth_splat:{undef_v}@L{idx+1}", nl)

            # Fuzzy match live earlier SSA values (edit distance <= 2)
            earlier_types, _, _ = _collect_symbol_table(lines[:idx], header_params)
            # Also collect live suggestions from Wave-1 `hint` if present
            hint_vals = _VAL_RE.findall(hint_str)
            cands_v: list[tuple[int, str]] = []
            for lv in earlier_types:
                d = _edit_distance(undef_v, lv)
                if 1 <= d <= 2:
                    bonus = 0 if lv in hint_vals else 1
                    cands_v.append((d * 2 + bonus, lv))
            cands_v.sort()
            for _, lv in cands_v[:3]:
                nl = list(lines)
                if am:
                    nl[idx] = f"  {am.group('lhs')}: {am.group('ty')} = {_replace_word_val(am.group('rhs'), undef_v, lv)}"
                else:
                    nl[idx] = _replace_word_val(cur_line, undef_v, lv)
                _add(f"fuzzy_val:{undef_v}->{lv}@L{idx+1}", nl)

    # --- 10. `undef_fn`: `str.eq` -> `str_eq` or fuzzy match available helpers ---
    if err == "undef_fn":
        # Check dot-to-underscore (`call str.eq(...)` -> `call str_eq(...)`)
        m_dot = re.search(r"\bcall\s+([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_.]+)\s*\(", cur_line)
        if m_dot:
            bad_fn = m_dot.group(1)
            fixed_fn = bad_fn.replace(".", "_")
            nl = list(lines)
            nl[idx] = cur_line.replace(f"call {bad_fn}", f"call {fixed_fn}", 1)
            _add(f"fix_fn_dot:{bad_fn}->{fixed_fn}@L{idx+1}", nl)
        m_call = re.search(r"\bcall\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", cur_line)
        if m_call and helper_sigs:
            bad_fn = m_call.group(1)
            helper_names: list[str] = []
            for sig in helper_sigs:
                hm = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig)
                if hm:
                    helper_names.append(hm.group(1))
            ranked = sorted(
                ((_edit_distance(bad_fn, hn), hn) for hn in helper_names if hn != bad_fn),
                key=lambda x: x[0],
            )
            for dist, hn in ranked[:2]:
                if dist <= 3:
                    nl = list(lines)
                    nl[idx] = re.sub(rf"\bcall\s+{re.escape(bad_fn)}\b", f"call {hn}", cur_line, count=1)
                    _add(f"fuzzy_fn:{bad_fn}->{hn}@L{idx+1}", nl)

    return proposals


# ---------------------------------------------------------------------------
# Phase 2: Bounded Type-Preserving SSA Semantic Mutation Generator
# ---------------------------------------------------------------------------

_CMP_BOUNDARY_FLIPS: dict[str, tuple[str, ...]] = {
    "lt": ("le",),
    "le": ("lt",),
    "gt": ("ge",),
    "ge": ("gt",),
    "ult": ("ule",),
    "ule": ("ult",),
    "ugt": ("uge",),
    "uge": ("ugt",),
    "eq": ("ne",),
    "ne": ("eq",),
}

_CMP_SIGNEDNESS_FLIPS: dict[str, str] = {
    "lt": "ult", "ult": "lt",
    "le": "ule", "ule": "le",
    "gt": "ugt", "ugt": "gt",
    "ge": "uge", "uge": "ge",
}

_CMP_DIR_FLIPS: dict[str, tuple[str, ...]] = {
    "lt": ("gt", "ge"),
    "le": ("ge", "gt"),
    "gt": ("lt", "le"),
    "ge": ("le", "lt"),
    "ult": ("ugt", "uge"),
    "ule": ("uge", "ugt"),
    "ugt": ("ult", "ule"),
    "uge": ("ule", "ult"),
}

_ARITH_BIT_FLIPS: dict[str, tuple[str, ...]] = {
    "shr": ("sar", "shl"),
    "sar": ("shr", "shl"),
    "shl": ("shr", "sar"),
    "div": ("udiv", "rem"),
    "udiv": ("div", "urem"),
    "rem": ("urem", "div"),
    "urem": ("rem", "udiv"),
    "add": ("sub",),
    "sub": ("add",),
    "and": ("or", "xor"),
    "or": ("and", "xor"),
    "xor": ("or", "and"),
    "min": ("max", "umin"),
    "max": ("min", "umax"),
    "umin": ("umax", "min"),
    "umax": ("umin", "max"),
    "clamp": ("uclamp",),
    "uclamp": ("clamp",),
}

_ELEM_PTR_SWAPS: dict[str, tuple[str, ...]] = {
    "elem_ptr.i32": ("elem_ptr.i64", "elem_ptr.f32"),
    "elem_ptr.i64": ("elem_ptr.i32", "elem_ptr.f64"),
    "elem_ptr.f32": ("elem_ptr.f64", "elem_ptr.i32"),
    "elem_ptr.f64": ("elem_ptr.f32", "elem_ptr.i64"),
    "elem_ptr.f32x4": ("elem_ptr.f32x8", "elem_ptr.f32"),
    "elem_ptr.f32x8": ("elem_ptr.f32x4", "elem_ptr.f32"),
    "elem_ptr.i32x4": ("elem_ptr.i32x8", "elem_ptr.i32"),
    "elem_ptr.i32x8": ("elem_ptr.i32x4", "elem_ptr.i32"),
}

_CAST_FLIPS: dict[str, str] = {
    "sext.i64": "zext.i64",
    "zext.i64": "sext.i64",
}

_STRIDE_SWAPS: dict[int, tuple[int, ...]] = {
    2: (4, 8),
    4: (8, 2, 1),
    8: (4, 2, 1),
    16: (8, 4),
    32: (64, 31, 16),
    64: (32, 63),
    31: (32, 63),
    63: (64, 31),
}


# ---------------------------------------------------------------------------
# Failure-signature-guided general rescue operators (pure IR structure + diagnostics)
#
# Every operator below reads ONLY the typed-SSA structure of the body (CFG, dominators, def/use
# chains, opcodes, literal operands) and the generic oracle / compiler / stack-guard failure
# signature. None of them look at function names, task ids or benchmark-specific constants.
# ---------------------------------------------------------------------------

_GUARD_JSON_RE = re.compile(r"\{[^{}]*\"err\"\s*:\s*\"(?:stack_smash|segfault)\"[^{}]*\}")
_GUARD_BRACKET_RE = re.compile(r"\[(stack_smash|segfault)\b([^\]]*)\]")
_SIMD_MEM_RE = re.compile(r"\b(?:load|store|loadu|storeu)\.(?:f32|i32)x(4|8)\b")
_BR_BARE_RE = re.compile(r"^\s+br\s+([A-Za-z_][A-Za-z0-9_]*)\s*$")
_SIMPLE_RATIOS: tuple[float, ...] = (2.0, 0.5, 4.0, 0.25, 8.0, 0.125, -1.0, -2.0, -0.5)
_LOOP_CMP_TIGHTEN: dict[str, str] = {"le": "lt", "ge": "gt", "ule": "ult", "uge": "ugt"}
_ACC_OPS = frozenset({"add", "sub", "mul", "fma", "max", "min", "umax", "umin", "or", "xor", "and"})


def parse_runtime_guard_diagnostic(text: str | None) -> dict[str, Any] | None:
    """Parse Wave-3 `rigc --stack-guard` runtime JSON (`stack_smash` / `segfault`) from feedback text.

    Accepts the raw stderr JSON line (`{"err":"stack_smash","buf_size":N,"smash_offset":M,...}`) or the
    evaluator's bracketed rendering (`[stack_smash fn=.. buf_size=N smash_offset=M ...]`).
    """
    if not text:
        return None
    for m in _GUARD_JSON_RE.finditer(text):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(d, dict):
            return d
    bm = _GUARD_BRACKET_RE.search(text)
    if bm:
        d2: dict[str, Any] = {"err": bm.group(1)}
        for k, v in re.findall(r"([A-Za-z_]+)=(\S+)", bm.group(2)):
            d2[k] = int(v) if re.fullmatch(r"-?\d+", v) else v
        return d2
    return None


def _as_float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class FailureSignature:
    """Generic oracle/runtime failure signature that steers mutation priorities."""

    crash: bool = False  # any memory crash (stack-guard smash, SIGABRT guard byte, SIGSEGV)
    stack_smash: bool = False
    segfault: bool = False
    timeout: bool = False
    zero_output: bool = False  # actual == 0 while expected != 0
    expected_zero: bool = False  # expected == 0 while actual != 0 (missing clamp / ReLU / guard)
    nan_output: bool = False
    ratio: float | None = None  # actual / expected snapped to a simple power of two or -1
    overrun_bytes: int | None = None  # stack_smash: smash_offset - buf_size
    guard: dict[str, Any] | None = None


def classify_failure_signature(
    failure_kind: str | None,
    expected: Any = None,
    actual: Any = None,
    summary: str | None = None,
    diagnostic: dict[str, Any] | None = None,
) -> FailureSignature:
    text = summary or ""
    low = text.lower()
    guard = diagnostic if (isinstance(diagnostic, dict) and diagnostic.get("err") in ("stack_smash", "segfault")) else None
    guard = guard or parse_runtime_guard_diagnostic(text)
    g_err = guard.get("err") if guard else None
    rc_m = re.search(r"(?:exit(?:ed)?(?: with code)?|code|exit=|rc=?)\s*=?\s*(-?\d+)", low)
    rc = int(rc_m.group(1)) if rc_m else None
    stack_smash = g_err == "stack_smash" or rc in (134, -6) or "sigabrt" in low or "stack_smash" in low
    segfault = g_err == "segfault" or rc in (139, -11) or "sigsegv" in low or "segfault" in low
    timeout = "timed out" in low or "timeout" in low or (failure_kind or "") == "timeout"
    overrun: int | None = None
    if guard and isinstance(guard.get("buf_size"), int) and isinstance(guard.get("smash_offset"), int):
        overrun = int(guard["smash_offset"]) - int(guard["buf_size"])

    e, a = _as_float(expected), _as_float(actual)
    nan_out = a is not None and math.isnan(a)
    finite = e is not None and a is not None and math.isfinite(e) and math.isfinite(a)
    zero_out = finite and a == 0.0 and e != 0.0
    exp_zero = finite and e == 0.0 and a != 0.0
    ratio: float | None = None
    if finite and e != 0.0 and a != 0.0:
        r = a / e
        for k in _SIMPLE_RATIOS:
            if abs(r - k) <= 2e-3 * max(1.0, abs(k)):
                ratio = k
                break
    return FailureSignature(
        crash=stack_smash or segfault,
        stack_smash=stack_smash,
        segfault=segfault,
        timeout=timeout,
        zero_output=zero_out,
        expected_zero=exp_zero,
        nan_output=nan_out,
        ratio=ratio,
        overrun_bytes=overrun,
        guard=guard,
    )


@dataclass(frozen=True)
class _CfgInfo:
    labels: tuple[str, ...]  # block labels in textual order (index 0 = entry)
    start: dict[str, int]  # label -> header line index
    end: dict[str, int]  # label -> last line index (inclusive)
    succs: dict[str, tuple[str, ...]]
    dom: dict[str, frozenset[str]]  # label -> set of labels dominating it (incl. itself)
    in_loop: frozenset[str]  # labels that lie on a CFG cycle


def _br_targets(line: str) -> list[str]:
    brm = _BR_COND_RE.match(line)
    if brm:
        return [re.match(r"[A-Za-z_][A-Za-z0-9_]*", brm.group(g)).group(0) for g in ("t1", "t2")]  # type: ignore[union-attr]
    ubm = _BR_UNCOND_RE.match(line)
    if ubm:
        return [ubm.group("target")]
    bb = _BR_BARE_RE.match(line)
    if bb:
        return [bb.group(1)]
    return []


def _build_cfg(lines: list[str]) -> _CfgInfo | None:
    labels: list[str] = []
    start: dict[str, int] = {}
    for i, ln in enumerate(lines):
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            lab = bm.group("label")
            if lab in start:
                return None
            labels.append(lab)
            start[lab] = i
    if not labels or start[labels[0]] != 0:
        return None
    end: dict[str, int] = {}
    for k, lab in enumerate(labels):
        end[lab] = (start[labels[k + 1]] - 1) if k + 1 < len(labels) else len(lines) - 1
    succs: dict[str, tuple[str, ...]] = {}
    for lab in labels:
        ts: list[str] = []
        for i in range(start[lab] + 1, end[lab] + 1):
            for t in _br_targets(lines[i]):
                if t in start and t not in ts:
                    ts.append(t)
        succs[lab] = tuple(ts)
    preds: dict[str, list[str]] = {lab: [] for lab in labels}
    for lab, ts in succs.items():
        for t in ts:
            preds[t].append(lab)
    # Reachable set from entry
    reach: set[str] = set()
    stack = [labels[0]]
    while stack:
        cur = stack.pop()
        if cur in reach:
            continue
        reach.add(cur)
        stack.extend(succs[cur])
    all_set = frozenset(labels)
    dom: dict[str, frozenset[str]] = {lab: all_set for lab in labels}
    dom[labels[0]] = frozenset({labels[0]})
    changed = True
    while changed:
        changed = False
        for lab in labels[1:]:
            ps = [p for p in preds[lab] if p in reach]
            new = frozenset({lab}) | (frozenset.intersection(*(dom[p] for p in ps)) if ps else frozenset())
            if new != dom[lab]:
                dom[lab] = new
                changed = True
    in_loop: set[str] = set()
    for lab in labels:
        seen_l: set[str] = set()
        st = list(succs[lab])
        while st:
            cur = st.pop()
            if cur == lab:
                in_loop.add(lab)
                break
            if cur in seen_l:
                continue
            seen_l.add(cur)
            st.extend(succs[cur])
    return _CfgInfo(tuple(labels), start, end, succs, dom, frozenset(in_loop))


def _label_of_line(cfg: _CfgInfo, idx: int) -> str:
    cur = cfg.labels[0]
    for lab in cfg.labels:
        if cfg.start[lab] <= idx:
            cur = lab
        else:
            break
    return cur


def _line_uses(line: str) -> list[str]:
    """SSA values READ by a body line (block-header parameter declarations are not uses)."""
    if _BLOCK_HDR_RE.match(line):
        return []
    am = _ASSIGN_RE.match(line)
    if am:
        return _VAL_RE.findall(am.group("rhs"))
    return _VAL_RE.findall(line)


def _def_use_maps(lines: list[str]) -> tuple[dict[str, int], dict[str, list[int]]]:
    defs: dict[str, int] = {}
    uses: dict[str, list[int]] = {}
    for i, ln in enumerate(lines):
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            if bm.group("params"):
                for pn, _pt in _PARAM_DECL_RE.findall(bm.group("params")):
                    defs.setdefault(pn, i)
            continue
        am = _ASSIGN_RE.match(ln)
        if am:
            defs.setdefault(am.group("lhs"), i)
        for v in _line_uses(ln):
            lst = uses.setdefault(v, [])
            if i not in lst:
                lst.append(i)
    return defs, uses


def _dominates_line(cfg: _CfgInfo, def_idx: int, use_idx: int) -> bool:
    d_lab, u_lab = _label_of_line(cfg, def_idx), _label_of_line(cfg, use_idx)
    if d_lab == u_lab:
        return def_idx < use_idx
    return d_lab in cfg.dom[u_lab]


def _zero_for_type(ty: str) -> str | None:
    if ty in ("f32", "f64"):
        return f"0.0:{ty}"
    if ty in ("i64", "i32"):
        return f"0:{ty}"
    return None


def _signature_guided_mutations(
    lines: list[str],
    header_params: dict[str, str],
    val_types: dict[str, str],
    sig: FailureSignature,
    emit: Any,
) -> None:
    """Emit high-priority, strictly general rescue mutations steered by the failure signature.

    Runs BEFORE the generic tiers so a matching signature claims the (deduplicated) candidate with
    its boosted priority. Inserted helper values use fresh `%__rsN` names.
    """
    cfg = _build_cfg(lines)
    if cfg is None:
        return
    defs, uses = _def_use_maps(lines)
    used_names: set[str] = set(val_types) | set(header_params)
    for ln in lines:
        used_names.update(_VAL_RE.findall(ln))

    def _fresh() -> str:
        return _fresh_name(used_names, "%__rs")

    assigns: dict[int, tuple[str, str, str, str, list[str], str]] = {}
    for i, ln in enumerate(lines):
        am = _ASSIGN_RE.match(ln)
        if not am:
            continue
        op_m = _OP_RHS_RE.match(am.group("rhs"))
        if not op_m:
            continue
        op_full = op_m.group("op")
        assigns[i] = (am.group("indent"), am.group("lhs"), am.group("ty"), op_full, _split_top_args(op_m.group("args") or ""), op_full.partition(".")[0])

    def _set_assign(nl: list[str], i: int, op_full: str, args: list[str]) -> None:
        ind, lhs, ty, _o, _a, _b = assigns[i]
        nl[i] = f"{ind}{lhs}: {ty} = {op_full} {', '.join(args)}"

    def _insert_before(nl: list[str], ins: dict[int, list[str]]) -> list[str]:
        out: list[str] = []
        for k, ln in enumerate(nl):
            out.extend(ins.get(k, ()))
            out.append(ln)
        return out

    # -------- 1. Dead accumulator: `%acc2 = op %acc, ...` never used while `%acc` flows on --------
    for i, (_ind, lhs, ty, _op, args, base) in assigns.items():
        if uses.get(lhs) or base not in _ACC_OPS:
            continue
        for y in dict.fromkeys(a for a in args if a.startswith("%")):
            if y == lhs or val_types.get(y) != ty:
                continue
            targets = [
                j for j in uses.get(y, ())
                if j > i and not _ASSIGN_RE.match(lines[j]) and _dominates_line(cfg, i, j)
                and (_br_targets(lines[j]) or _RET_RE.match(lines[j]))
            ]
            if not targets:
                continue
            nl = list(lines)
            for j in targets:
                nl[j] = _replace_word_val(nl[j], y, lhs)
            prio = 1 if sig.zero_output else (3 if sig.ratio is not None else 5)
            emit(f"dead_acc:{y}->{lhs}@L{i+1}", nl, tuple(sorted({i + 1, *(j + 1 for j in targets)})), prio)

    # -------- 2. Dead value revival: a computed/loaded int never used replaces a constant scale --------
    for i, (_ind, lhs, ty, _op, _args, base) in assigns.items():
        if uses.get(lhs) or ty not in ("i64", "i32") or base in _CMP_OPS:
            continue
        n_emit = 0
        for j, (_ind2, _lhs2, ty2, op2, args2, base2) in assigns.items():
            if n_emit >= 4 or j <= i or ty2 != ty or not _dominates_line(cfg, i, j):
                continue
            if base2 in ("shl", "mul") and len(args2) == 2 and _INT_LIT_RE.fullmatch(args2[1]):
                nl = list(lines)
                _set_assign(nl, j, f"mul.{ty}", [args2[0], lhs])
                emit(f"dead_value_revive:{base2}_const->mul_{lhs}@L{j+1}", nl, (i + 1, j + 1), 4 if not sig.crash else 6)
                n_emit += 1

    # -------- 3. OOB crash repairs: bound tightening, SIMD tail masking, byte-stride halving --------
    simd_widths = sorted({int(m.group(1)) for ln in lines for m in _SIMD_MEM_RE.finditer(ln)})
    # smash_offset == buf_size means the very first byte past the buffer: a classic tail overrun.
    small_overrun = sig.overrun_bytes is not None and 0 <= sig.overrun_bytes <= 32
    if sig.crash or sig.timeout:
        for i, (_ind, _lhs, _ty, op_full, args, base) in assigns.items():
            suf = op_full.partition(".")[2]
            if base in _LOOP_CMP_TIGHTEN and suf in ("i64", "i32") and _label_of_line(cfg, i) in cfg.in_loop:
                nl = list(lines)
                _set_assign(nl, i, f"{_LOOP_CMP_TIGHTEN[base]}.{suf}", args)
                emit(f"oob_tighten:{base}->{_LOOP_CMP_TIGHTEN[base]}@L{i+1}", nl, (i + 1,), 1 if (sig.crash and not simd_widths) else 3)
    if sig.crash and simd_widths:
        for i, (ind, _lhs, _ty, op_full, args, base) in assigns.items():
            suf = op_full.partition(".")[2]
            if base not in ("lt", "le", "ult", "ule") or suf != "i64" or len(args) != 2:
                continue
            idx_v, bound = args
            if not bound.startswith("%") or not idx_v.startswith("%"):
                continue
            for w in simd_widths:
                prio = 1 if small_overrun else 2
                m_name = _fresh()
                nl = list(lines)
                _set_assign(nl, i, op_full, [idx_v, m_name])
                nl = _insert_before(nl, {i: [f"{ind}{m_name}: i64 = and.i64 {bound}, {-w}:i64"]})
                emit(f"simd_bound_mask:{bound}&-{w}@L{i+1}", nl, (i + 1,), prio)
                a_name = _fresh()
                nl = list(lines)
                strict = base in ("lt", "ult")
                cmp_op = ("ule" if base.startswith("u") else "le") if strict else base
                _set_assign(nl, i, f"{cmp_op}.i64", [a_name, bound])
                nl = _insert_before(nl, {i: [f"{ind}{a_name}: i64 = add.i64 {idx_v}, {w}:i64"]})
                emit(f"simd_bound_lookahead:{idx_v}+{w}<={bound}@L{i+1}", nl, (i + 1,), prio + 1)

    ptradd_offsets: dict[str, list[int]] = {}
    for i, (_ind, _lhs, ty, op_full, args, _base) in assigns.items():
        if op_full == "ptradd.ptr" and len(args) == 2 and args[1].startswith("%"):
            ptradd_offsets.setdefault(args[1], []).append(i)
    if sig.crash or sig.ratio is not None:
        too_big = sig.crash or (sig.ratio is not None and abs(sig.ratio) > 1.0)
        halving: list[tuple[int, list[str], str]] = []
        for off_v in ptradd_offsets:
            d = defs.get(off_v)
            if d is None or d not in assigns:
                continue
            _ind, _lhs, ty, op_full, args, base = assigns[d]
            if len(args) != 2:
                continue
            lm = _INT_LIT_RE.fullmatch(args[1])
            if not lm:
                continue
            k = int(lm.group(1))
            if base == "shl" and 1 <= k <= 4:
                new_k = k - 1 if too_big else k + 1
                halving.append((d, [args[0], f"{new_k}:{lm.group(2)}"], f"shl{k}->{new_k}"))
            elif base == "mul" and k in (2, 4, 8, 16):
                new_k = k // 2 if too_big else k * 2
                halving.append((d, [args[0], f"{new_k}:{lm.group(2)}"], f"mul{k}->{new_k}"))
        for d, nargs, desc in halving:
            nl = list(lines)
            _set_assign(nl, d, assigns[d][3], nargs)
            emit(f"byte_stride_{'halve' if too_big else 'double'}:{desc}@L{d+1}", nl, (d + 1,), 2 if sig.crash else 3)
        if len(halving) >= 2:
            nl = list(lines)
            for d, nargs, _desc in halving:
                _set_assign(nl, d, assigns[d][3], nargs)
            emit("coupled:byte_stride_" + ("halve" if too_big else "double"), nl, tuple(d + 1 for d, _a, _s in halving), 3)

    # -------- 3b. Element index used as a raw byte offset in `ptradd.ptr` (scale all its ptr uses) --------
    # Raw-index ptradd is a structural smell on any failure; the signature only sets the priority.
    if ptradd_offsets:
        for off_v, sites in ptradd_offsets.items():
            if val_types.get(off_v) != "i64":
                continue
            by_lab: dict[str, list[int]] = {}
            for s in sites:
                by_lab.setdefault(_label_of_line(cfg, s), []).append(s)
            for sh in (2, 3, 1):
                nl = list(lines)
                ins: dict[int, list[str]] = {}
                for _lab, ss in by_lab.items():
                    first = min(ss)
                    nm = _fresh()
                    ins[first] = [f"{assigns[first][0]}{nm}: i64 = shl.i64 {off_v}, {sh}:i64"]
                    for s in ss:
                        _set_assign(nl, s, "ptradd.ptr", [assigns[s][4][0], nm])
                nl = _insert_before(nl, ins)
                prio = 3 if sig.crash else (6 if (sig.ratio is not None or sig.zero_output) else 24)
                emit(f"ptradd_scale_index:{off_v}<<{sh}", nl, tuple(s + 1 for s in sites), prio + (0 if sh == 2 else 1))

    # -------- 4. Zero output: entry-guard arm flip, loop-continue direction flip --------
    def _is_exit_block(lab: str) -> bool:
        body_ls = lines[cfg.start[lab] + 1 : cfg.end[lab] + 1]
        return any(_RET_RE.match(x) for x in body_ls) and not any(_br_targets(x) for x in body_ls)

    for lab in cfg.labels:
        for i in range(cfg.start[lab] + 1, cfg.end[lab] + 1):
            brm = _BR_COND_RE.match(lines[i])
            if not brm or brm.group("t1") == brm.group("t2"):
                continue
            t_labs = _br_targets(lines[i])
            swapped = list(lines)
            swapped[i] = f"{brm.group('indent')}br {brm.group('cond')}, {brm.group('t2')}, {brm.group('t1')}"
            if lab not in cfg.in_loop and any(t in cfg.start and _is_exit_block(t) for t in t_labs):
                emit(f"br_swap:entry_guard@L{i+1}", swapped, (i + 1,), 2 if sig.zero_output else (5 if sig.crash else 15))
            elif lab in cfg.in_loop and any(t in cfg.dom[lab] for t in t_labs if t in cfg.start):
                emit(f"br_swap:loop_continue@L{i+1}", swapped, (i + 1,), 3 if (sig.zero_output or sig.timeout) else 15)

    # -------- 5. Simple-ratio (x2, x0.5, x4, -1 ...) rescues --------
    if sig.ratio is not None:
        r = sig.ratio
        mag_big = abs(r) > 1.0
        for i, (_ind, _lhs, ty, op_full, args, base) in assigns.items():
            if base in ("shl", "shr", "sar") and len(args) == 2:
                lm = _INT_LIT_RE.fullmatch(args[1])
                if lm and abs(r) != 1.0:
                    k = int(lm.group(1))
                    for dk in (-1, 1):
                        nk = k + dk
                        if nk < 0:
                            continue
                        good = (base == "shl") == (dk < 0) if mag_big else (base == "shl") == (dk > 0)
                        nl = list(lines)
                        _set_assign(nl, i, op_full, [args[0], f"{nk}:{lm.group(2)}"])
                        emit(f"ratio_shift:{base}{k}->{nk}@L{i+1}", nl, (i + 1,), 3 if good else 7)
            if base in ("mul", "fma", "div") and abs(r) != 1.0:
                for ai, a in enumerate(args):
                    fm = _FLT_LIT_RE.fullmatch(a)
                    if not fm:
                        continue
                    v = float(fm.group(1))
                    if v == 0.0:
                        continue
                    fac = (1.0 / abs(r)) if base != "div" else abs(r)
                    na = list(args)
                    na[ai] = f"{v * fac!r}:{fm.group(2)}"
                    nl = list(lines)
                    _set_assign(nl, i, op_full, na)
                    emit(f"ratio_scale_lit:{fm.group(1)}*{fac:g}@L{i+1}", nl, (i + 1,), 4)
            if base == "sub" and len(args) == 2 and args[0] != args[1] and r < 0:
                nl = list(lines)
                _set_assign(nl, i, op_full, [args[1], args[0]])
                emit(f"ratio_sub_swap@L{i+1}", nl, (i + 1,), 2)
            if base == "select" and len(args) == 3 and r < 0:
                nl = list(lines)
                _set_assign(nl, i, op_full, [args[0], args[2], args[1]])
                emit(f"ratio_select_swap@L{i+1}", nl, (i + 1,), 4)
            # Duplicate accumulation: an `add` that sums a value with a twin instead of the running
            # accumulator -> substitute a same-type value from a strictly dominating block.
            if base in ("add", "fma") and mag_big and r > 0 and all(a.startswith("%") for a in args):
                arg_idx = (0, 1) if base == "add" else (2,)
                lab_i = _label_of_line(cfg, i)
                # Running accumulators live in block parameters of strictly dominating (loop) blocks.
                dom_params = [
                    v for v, dl in defs.items()
                    if val_types.get(v) == ty and v not in args and _BLOCK_HDR_RE.match(lines[dl])
                    and _label_of_line(cfg, dl) in cfg.dom[lab_i] and _label_of_line(cfg, dl) != lab_i
                ]
                dom_params.sort(key=lambda v: _label_of_line(cfg, defs[v]) not in cfg.in_loop)
                for ai in arg_idx:
                    if ai >= len(args) or not args[ai].startswith("%"):
                        continue
                    for alt in dom_params[:4]:
                        na = list(args)
                        na[ai] = alt
                        nl = list(lines)
                        _set_assign(nl, i, op_full, na)
                        emit(f"dup_acc_subst:{args[ai]}->{alt}@L{i+1}", nl, (i + 1,), 5)

    # -------- 6. NaN rescues: denominator epsilon guard, sqrt/rsqrt domain guard, swapped sub --------
    if sig.nan_output:
        for i, (ind, _lhs, ty, op_full, args, base) in assigns.items():
            if ty not in ("f32", "f64"):
                continue
            if base == "div" and len(args) == 2 and args[1].startswith("%"):
                nm = _fresh()
                nl = list(lines)
                _set_assign(nl, i, op_full, [args[0], nm])
                nl = _insert_before(nl, {i: [f"{ind}{nm}: {ty} = max.{ty} {args[1]}, 1e-20:{ty}"]})
                emit(f"nan_div_eps_guard@L{i+1}", nl, (i + 1,), 2)
            if base in ("sqrt", "rsqrt") and len(args) == 1 and args[0].startswith("%"):
                nm = _fresh()
                floor = f"0.0:{ty}" if base == "sqrt" else f"1e-30:{ty}"
                nl = list(lines)
                _set_assign(nl, i, op_full, [nm])
                nl = _insert_before(nl, {i: [f"{ind}{nm}: {ty} = max.{ty} {args[0]}, {floor}"]})
                emit(f"nan_{base}_domain_guard@L{i+1}", nl, (i + 1,), 2)
                d = defs.get(args[0])
                if d in assigns and assigns[d][5] == "sub" and len(assigns[d][4]) == 2:
                    nl = list(lines)
                    _set_assign(nl, d, assigns[d][3], [assigns[d][4][1], assigns[d][4][0]])
                    emit(f"nan_sub_swap_before_{base}@L{d+1}", nl, (d + 1,), 3)

    # -------- 7. expected == 0 while actual != 0: missing zero clamp (ReLU / guard) --------
    if sig.expected_zero:
        for i, (ind, _lhs, ty, op_full, args, base) in assigns.items():
            if base not in ("max", "min") or len(args) != 2:
                continue
            for ai in (1, 0):
                if _FLT_LIT_RE.fullmatch(args[ai]) or _INT_LIT_RE.fullmatch(args[ai]):
                    continue
                z = _zero_for_type(ty)
                ins: dict[int, list[str]] = {}
                if z is None:
                    vm = re.fullmatch(r"(f32|i32)x(4|8)", ty)
                    if not vm:
                        continue
                    z = _fresh()
                    ins = {i: [f"{ind}{z}: {ty} = splat.{ty} {_zero_for_type(vm.group(1))}"]}
                na = list(args)
                na[ai] = z
                nl = list(lines)
                _set_assign(nl, i, op_full, na)
                nl = _insert_before(nl, ins)
                emit(f"zero_clamp:{base}_arg{ai}->0@L{i+1}", nl, (i + 1,), 3 if ai == 1 else 4)


@dataclass(frozen=True)
class SemanticCandidate:
    op_desc: str
    body: str
    guilty_lines: tuple[int, ...]
    priority: int  # Lower = tested earlier


def generate_semantic_mutations(
    body: str,
    fn_header: str,
    *,
    failure_kind: str = "oracle_mismatch",
    expected: Any = None,
    actual: Any = None,
    max_candidates: int = 160,
    summary: str | None = None,
    diagnostic: dict[str, Any] | None = None,
) -> list[SemanticCandidate]:
    """Generate prioritized, deduplicated, type-preserving Rig SSA semantic mutations.

    `summary` (oracle / runtime feedback text) and `diagnostic` (rich Wave-3 `rigc --stack-guard`
    JSON such as `{"err":"stack_smash","buf_size":N,"smash_offset":M}`) feed a generic
    `FailureSignature` (crash / zero output / NaN / simple ratio) that boosts strictly general,
    structure-only rescue operators ahead of the generic single-line tiers.
    """
    lines = body.strip("\n").splitlines()
    if not lines:
        return []
    header_params = _parse_header_params(fn_header)
    val_types, block_of, _ = _collect_symbol_table(lines, header_params)

    # Heuristic priority boosts from general mathematical properties of (expected, actual)
    is_timeout = failure_kind == "runtime_error"
    is_off_by_one = (
        isinstance(expected, int)
        and isinstance(actual, int)
        and not isinstance(expected, bool)
        and abs(expected - actual) == 1
    )
    is_negated = (
        isinstance(expected, (int, float))
        and isinstance(actual, (int, float))
        and not isinstance(expected, bool)
        and actual != 0
        and expected == -actual
    )

    orig_norm = "\n" + "\n".join(lines) + "\n"
    seen: dict[str, int] = {orig_norm: -1}  # body -> index in `cands` (-1 = the original body)
    cands: list[SemanticCandidate] = []

    def _emit(op_desc: str, new_lines: list[str], g_lines: tuple[int, ...], prio: int) -> None:
        norm = "\n" + "\n".join(new_lines) + "\n"
        k = seen.get(norm)
        if k is not None:
            # Same body from another operator: keep the first description, the best priority.
            if k >= 0 and prio < cands[k].priority:
                cands[k] = SemanticCandidate(cands[k].op_desc, cands[k].body, cands[k].guilty_lines, prio)
            return
        seen[norm] = len(cands)
        cands.append(SemanticCandidate(op_desc=op_desc, body=norm, guilty_lines=g_lines, priority=prio))

    # ------------------------------------------------------------------
    # Tier S: failure-signature-guided general rescue operators (claim boosted priority first)
    # ------------------------------------------------------------------
    sig = classify_failure_signature(failure_kind, expected, actual, summary, diagnostic)
    _signature_guided_mutations(lines, header_params, val_types, sig, _emit)

    # ------------------------------------------------------------------
    # Tier 0: Coupled whole-function mutations (1 candidate fixes multi-line consistent bugs!)
    # ------------------------------------------------------------------

    # 0a. Global shl <-> shr (fixes rotl <-> rotr, reversed bit packing!)
    sh_lines = [i for i, ln in enumerate(lines) if re.search(r"=\s*(?:shl|shr)\.(?:i64|i32)\b", ln)]
    if len(sh_lines) >= 2:
        nl = list(lines)
        for i in sh_lines:
            nl[i] = re.sub(
                r"(=\s*)(shl|shr)(\.(?:i64|i32)\b)",
                lambda m: m.group(1) + ("shr" if m.group(2) == "shl" else "shl") + m.group(3),
                nl[i],
                count=1,
            )
        _emit("coupled:shl<->shr", nl, tuple(i + 1 for i in sh_lines), 5)

    # 0b. Global signed <-> unsigned compares/div/rem (fixes uclamp, unsigned loops)
    su_lines = [i for i, ln in enumerate(lines) if re.search(r"=\s*(?:lt|le|gt|ge|ult|ule|ugt|uge|div|udiv|rem|urem)\.(?:i64|i32)\b", ln)]
    if len(su_lines) >= 2:
        su_map = {
            "lt": "ult", "ult": "lt", "le": "ule", "ule": "le",
            "gt": "ugt", "ugt": "gt", "ge": "uge", "uge": "ge",
            "div": "udiv", "udiv": "div", "rem": "urem", "urem": "rem",
        }
        nl = list(lines)
        for i in su_lines:
            nl[i] = re.sub(
                r"(=\s*)(lt|le|gt|ge|ult|ule|ugt|uge|div|udiv|rem|urem)(\.(?:i64|i32)\b)",
                lambda m: m.group(1) + su_map[m.group(2)] + m.group(3),
                nl[i],
                count=1,
            )
        _emit("coupled:signed<->unsigned", nl, tuple(i + 1 for i in su_lines), 6)

    # 0c. Global shr <-> sar
    ss_lines = [i for i, ln in enumerate(lines) if re.search(r"=\s*(?:shr|sar)\.(?:i64|i32)\b", ln)]
    if len(ss_lines) >= 2:
        nl = list(lines)
        for i in ss_lines:
            nl[i] = re.sub(
                r"(=\s*)(shr|sar)(\.(?:i64|i32)\b)",
                lambda m: m.group(1) + ("sar" if m.group(2) == "shr" else "shr") + m.group(3),
                nl[i],
                count=1,
            )
        _emit("coupled:shr<->sar", nl, tuple(i + 1 for i in ss_lines), 7)

    # 0d. Global sext.i64 <-> zext.i64
    ext_lines = [i for i, ln in enumerate(lines) if re.search(r"=\s*(?:sext|zext)\.i64\b", ln)]
    if len(ext_lines) >= 2:
        nl = list(lines)
        for i in ext_lines:
            nl[i] = re.sub(
                r"(=\s*)(sext|zext)(\.i64\b)",
                lambda m: m.group(1) + ("zext" if m.group(2) == "sext" else "sext") + m.group(3),
                nl[i],
                count=1,
            )
        _emit("coupled:sext<->zext", nl, tuple(i + 1 for i in ext_lines), 7)

    # 0e. Consistent byte-stride mistakes across index calculations.
    for stride in (2, 4, 8):
        literal = re.compile(rf"(?<![A-Za-z0-9_%-]){stride}:i64\b")
        sites = [i for i, ln in enumerate(lines) if " = mul.i64 " in ln and literal.search(ln)]
        if len(sites) >= 2:
            for replacement in (2, 4, 8):
                if replacement == stride:
                    continue
                nl = list(lines)
                for i in sites:
                    nl[i] = literal.sub(f"{replacement}:i64", nl[i])
                _emit(f"coupled:stride_{stride}->{replacement}", nl, tuple(i + 1 for i in sites), 8)

    # 0f. Coupled swap of ALL `select` arms (when 2+ selects exist)
    sel_lines = [i for i, ln in enumerate(lines) if re.search(r"=\s*select\.", ln)]
    if len(sel_lines) == 2:
        nl = list(lines)
        ok_both = True
        for i in sel_lines:
            am = _ASSIGN_RE.match(nl[i])
            if not am:
                ok_both = False
                break
            op_m = _OP_RHS_RE.match(am.group("rhs"))
            args = _split_top_args(op_m.group("args") or "") if op_m else []
            if len(args) != 3:
                ok_both = False
                break
            nl[i] = f"  {am.group('lhs')}: {am.group('ty')} = {op_m.group('op')} {args[0]}, {args[2]}, {args[1]}"
        if ok_both:
            _emit("coupled:swap_all_select_arms", nl, tuple(i + 1 for i in sel_lines), 9)

    # 0g. Coupled swap of two same-type function params across the whole body (e.g. swapped x/z or a/b!)
    params_by_ty: dict[str, list[str]] = {}
    for pname, pty in header_params.items():
        params_by_ty.setdefault(pty, []).append(pname)
    for pty, pnames in params_by_ty.items():
        if 2 <= len(pnames) <= 3:
            for a_i in range(len(pnames)):
                for b_i in range(a_i + 1, len(pnames)):
                    pa, pb = pnames[a_i], pnames[b_i]
                    tok_tmp = "%__RS_SWAP_TMP__"
                    nl = []
                    changed_ls: list[int] = []
                    for li, ln in enumerate(lines):
                        s1 = _replace_word_val(ln, pa, tok_tmp)
                        s2 = _replace_word_val(s1, pb, pa)
                        s3 = s2.replace(tok_tmp, pb)
                        if s3 != ln:
                            changed_ls.append(li + 1)
                        nl.append(s3)
                    if changed_ls:
                        _emit(f"coupled:swap_params:{pa}<->{pb}", nl, tuple(changed_ls), 18)

    # ------------------------------------------------------------------
    # Tier 1 & 2: Single-line mutations
    # ------------------------------------------------------------------

    # Pre-collect dominating values per line for SSA operand substitutions
    for idx, ln in enumerate(lines):
        # A. Conditional `br` target swap
        brm = _BR_COND_RE.match(ln)
        if brm:
            nl = list(lines)
            nl[idx] = f"{brm.group('indent')}br {brm.group('cond')}, {brm.group('t2')}, {brm.group('t1')}"
            _emit(f"br_swap@L{idx+1}", nl, (idx + 1,), 4 if is_timeout else 14)

            # Also tweak literal integer block arguments in conditional br targets
            for grp in ("t1", "t2"):
                tgt_txt = brm.group(grp)
                tm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\(([^)]+)\)$", tgt_txt)
                if not tm:
                    continue
                tname, targs_s = tm.group(1), tm.group(2)
                targs = _split_top_args(targs_s)
                for ai, a in enumerate(targs):
                    lm = _INT_LIT_RE.fullmatch(a)
                    if lm:
                        v_int, lty = int(lm.group(1)), lm.group(2)
                        if lty in ("i64", "i32"):
                            for delta in (1, -1):
                                repl = f"{v_int + delta}:{lty}"
                                na = list(targs)
                                na[ai] = repl
                                new_tgt = f"{tname}({', '.join(na)})"
                                nl2 = list(lines)
                                if grp == "t1":
                                    nl2[idx] = f"{brm.group('indent')}br {brm.group('cond')}, {new_tgt}, {brm.group('t2')}"
                                else:
                                    nl2[idx] = f"{brm.group('indent')}br {brm.group('cond')}, {brm.group('t1')}, {new_tgt}"
                                _emit(f"br_arg_const:{v_int}->{v_int+delta}@L{idx+1}", nl2, (idx + 1,), 22 if is_off_by_one else 32)
            continue

        # B. Unconditional `br target(args...)` tweaks (initial loop args!)
        ubm = _BR_UNCOND_RE.match(ln)
        if ubm:
            tname = ubm.group("target")
            targs = _split_top_args(ubm.group("args"))
            for ai, a in enumerate(targs):
                lm = _INT_LIT_RE.fullmatch(a)
                if lm:
                    v_int, lty = int(lm.group(1)), lm.group(2)
                    if lty in ("i64", "i32"):
                        for nv in (v_int + 1, v_int - 1):
                            na = list(targs)
                            na[ai] = f"{nv}:{lty}"
                            nl = list(lines)
                            nl[idx] = f"{ubm.group('indent')}br {tname}({', '.join(na)})"
                            _emit(f"init_arg:{v_int}->{nv}@L{idx+1}", nl, (idx + 1,), 20 if is_off_by_one else 28)
            # Swap adjacent same-type block args
            for ai in range(len(targs) - 1):
                ta, tb = _infer_arg_type(targs[ai], val_types), _infer_arg_type(targs[ai + 1], val_types)
                if ta and ta == tb and targs[ai] != targs[ai + 1]:
                    na = list(targs)
                    na[ai], na[ai + 1] = na[ai + 1], na[ai]
                    nl = list(lines)
                    nl[idx] = f"{ubm.group('indent')}br {tname}({', '.join(na)})"
                    _emit(f"swap_br_args:{ai}<->{ai+1}@L{idx+1}", nl, (idx + 1,), 38)
            continue

        # C. `ret %v`: try returning another dominating same-type SSA value defined nearby
        rm = _RET_RE.match(ln)
        if rm and rm.group("val") and rm.group("val").strip().startswith("%"):
            rv = rm.group("val").strip()
            rty = val_types.get(rv)
            if rty:
                # Candidate defs in the same block before `idx`
                blk_start = block_of.get(idx, 0)
                same_blk_vals: list[str] = []
                for k in range(idx - 1, blk_start - 1, -1):
                    am_k = _ASSIGN_RE.match(lines[k])
                    if am_k and am_k.group("ty") == rty and am_k.group("lhs") != rv:
                        same_blk_vals.append(am_k.group("lhs"))
                for alt_v in same_blk_vals[:4]:
                    nl = list(lines)
                    nl[idx] = f"{rm.group('indent')}ret {alt_v}"
                    _emit(f"ret_subst:{rv}->{alt_v}@L{idx+1}", nl, (idx + 1,), 36)
            continue

        # D. Assignment instructions `%lhs: ty = op args...`
        am = _ASSIGN_RE.match(ln)
        if not am:
            continue
        indent, lhs, ty, rhs = am.group("indent"), am.group("lhs"), am.group("ty"), am.group("rhs")
        op_m = _OP_RHS_RE.match(rhs)
        if not op_m:
            continue
        op_full = op_m.group("op")
        args_str = op_m.group("args") or ""
        args = _split_top_args(args_str)
        base, sep, suf = op_full.partition(".")

        # D1. Comparison flips (boundary, signedness, direction)
        if base in _CMP_BOUNDARY_FLIPS and sep:
            for alt in _CMP_BOUNDARY_FLIPS[base]:
                nl = list(lines)
                nl[idx] = f"{indent}{lhs}: {ty} = {alt}.{suf} {args_str}"
                _emit(f"cmp_flip:{base}->{alt}@L{idx+1}", nl, (idx + 1,), 6 if (is_timeout or is_off_by_one) else 10)
        if base in _CMP_SIGNEDNESS_FLIPS and suf in ("i64", "i32"):
            alt = _CMP_SIGNEDNESS_FLIPS[base]
            nl = list(lines)
            nl[idx] = f"{indent}{lhs}: {ty} = {alt}.{suf} {args_str}"
            _emit(f"cmp_sign:{base}->{alt}@L{idx+1}", nl, (idx + 1,), 11)
        if base in _CMP_DIR_FLIPS and sep:
            for alt in _CMP_DIR_FLIPS[base]:
                nl = list(lines)
                nl[idx] = f"{indent}{lhs}: {ty} = {alt}.{suf} {args_str}"
                _emit(f"cmp_dir:{base}->{alt}@L{idx+1}", nl, (idx + 1,), 16)

        # D2. `select` arm swap
        if base == "select" and len(args) == 3:
            nl = list(lines)
            nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {args[0]}, {args[2]}, {args[1]}"
            _emit(f"select_swap@L{idx+1}", nl, (idx + 1,), 12)

        # D3. Cast flip (`sext.i64` <-> `zext.i64`)
        if op_full in _CAST_FLIPS:
            alt = _CAST_FLIPS[op_full]
            nl = list(lines)
            nl[idx] = f"{indent}{lhs}: {ty} = {alt} {args_str}"
            _emit(f"cast_flip:{op_full}->{alt}@L{idx+1}", nl, (idx + 1,), 12)

        # D4. Arithmetic / shift / bitwise / Wave 2 min-max-clamp flips
        if base in _ARITH_BIT_FLIPS and sep:
            for k_alt, alt in enumerate(_ARITH_BIT_FLIPS[base]):
                if alt in ("min", "max") and suf not in ("i64", "i32", "f32", "f64", "f32x4", "f32x8"):
                    continue
                if alt in ("umin", "umax", "uclamp") and suf not in ("i64", "i32"):
                    continue
                if alt == "clamp" and suf not in ("i64", "i32", "f32", "f64"):
                    continue
                # `udiv`/`urem` only exist on i64/i32
                if alt in ("udiv", "urem", "div", "rem", "shr", "sar", "shl") and suf not in ("i64", "i32"):
                    continue
                if alt in ("and", "or", "xor") and suf not in ("i64", "i32", "bool"):
                    continue
                prio = 8 if (is_timeout and base in ("add", "sub", "shr", "sar")) else (13 + k_alt * 4)
                if is_negated and base in ("add", "sub"):
                    prio = 8
                nl = list(lines)
                nl[idx] = f"{indent}{lhs}: {ty} = {alt}.{suf} {args_str}"
                _emit(f"op_flip:{base}->{alt}@L{idx+1}", nl, (idx + 1,), prio)

        # D4b. Wave 2 `elem_ptr.*` element-stride swaps & `clamp`/`uclamp` bound swaps
        if op_full in _ELEM_PTR_SWAPS:
            for k_alt, alt in enumerate(_ELEM_PTR_SWAPS[op_full]):
                nl = list(lines)
                nl[idx] = f"{indent}{lhs}: {ty} = {alt} {args_str}"
                _emit(f"elem_ptr_flip:{op_full}->{alt}@L{idx+1}", nl, (idx + 1,), 14 + k_alt * 3)
        if base in ("clamp", "uclamp") and len(args) == 3 and args[1] != args[2]:
            nl = list(lines)
            nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {args[0]}, {args[2]}, {args[1]}"
            _emit(f"clamp_swap_bounds:{op_full}@L{idx+1}", nl, (idx + 1,), 13)

        # D5. Non-commutative binary operand swaps (`sub`, `shl`, `shr`, `sar`, `div`, `rem`, compares)
        if base in _NON_COMMUTATIVE_BINOPS and len(args) == 2 and args[0] != args[1]:
            nl = list(lines)
            nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {args[1]}, {args[0]}"
            prio = 9 if (is_negated and base == "sub") else 20
            _emit(f"swap_ops:{op_full}@L{idx+1}", nl, (idx + 1,), prio)

        # D6. `fma` operand permutations (`fma a, b, c` -> `(a, c, b)`, `(b, c, a)`)
        if base == "fma" and len(args) == 3:
            for perm_name, perm in (("acb", (args[0], args[2], args[1])), ("bca", (args[1], args[2], args[0]))):
                nl = list(lines)
                nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {perm[0]}, {perm[1]}, {perm[2]}"
                _emit(f"fma_perm:{perm_name}@L{idx+1}", nl, (idx + 1,), 18)

        # D7. Constant tweaks (off-by-one, stride 4<->8, width 32<->64, sign flip)
        for ai, a in enumerate(args):
            lm = _INT_LIT_RE.fullmatch(a)
            if lm:
                v_int, lty = int(lm.group(1)), lm.group(2)
                if lty in ("i64", "i32"):
                    # Stride / bitwidth swaps
                    if v_int in _STRIDE_SWAPS:
                        for sv in _STRIDE_SWAPS[v_int]:
                            na = list(args)
                            na[ai] = f"{sv}:{lty}"
                            nl = list(lines)
                            nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                            prio = 8 if (base == "mul" and v_int in (2, 4, 8)) else 24
                            _emit(f"const_swap:{v_int}->{sv}@L{idx+1}", nl, (idx + 1,), prio)
                    # Off-by-one (`c + 1`, `c - 1`)
                    if -1024 <= v_int <= 1024:
                        for delta in (1, -1):
                            nv = v_int + delta
                            na = list(args)
                            na[ai] = f"{nv}:{lty}"
                            nl = list(lines)
                            nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                            prio = 11 if is_off_by_one else 22
                            _emit(f"const_pm1:{v_int}->{nv}@L{idx+1}", nl, (idx + 1,), prio)
                    # Sign flip on small non-zero constants
                    if v_int != 0 and -1024 <= v_int <= 1024:
                        na = list(args)
                        na[ai] = f"{-v_int}:{lty}"
                        nl = list(lines)
                        nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                        _emit(f"const_neg:{v_int}->{-v_int}@L{idx+1}", nl, (idx + 1,), 14 if is_negated else 30)
                elif lty == "bool":
                    nv = 0 if v_int else 1
                    na = list(args)
                    na[ai] = f"{nv}:bool"
                    nl = list(lines)
                    nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                    _emit(f"bool_lit_flip:{v_int}->{nv}@L{idx+1}", nl, (idx + 1,), 15)
                continue

            fm = _FLT_LIT_RE.fullmatch(a)
            if fm:
                v_flt_s, fty = fm.group(1), fm.group(2)
                try:
                    v_flt = float(v_flt_s)
                except ValueError:
                    continue
                if v_flt != 0.0:
                    neg_s = v_flt_s[1:] if v_flt_s.startswith("-") else ("-" + v_flt_s)
                    na = list(args)
                    na[ai] = f"{neg_s}:{fty}"
                    nl = list(lines)
                    nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                    _emit(f"flt_neg:{v_flt_s}->{neg_s}@L{idx+1}", nl, (idx + 1,), 14 if is_negated else 28)
                if v_flt in (0.0, 1.0):
                    alt_s = "1.0" if v_flt == 0.0 else "0.0"
                    na = list(args)
                    na[ai] = f"{alt_s}:{fty}"
                    nl = list(lines)
                    nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                    _emit(f"flt_01:{v_flt_s}->{alt_s}@L{idx+1}", nl, (idx + 1,), 30)

        # D8. Same-type SSA operand substitution on `select` arms, `cmp`, `add`/`sub`/`mul` (capped!)
        if base in ("select", "add", "sub", "mul", "lt", "le", "gt", "ge", "ult", "ule", "ugt", "uge"):
            # Collect dominating values: function params + earlier defs in the same basic block
            blk_start = block_of.get(idx, 0)
            dom_by_ty: dict[str, list[str]] = {}
            for pn, pt in header_params.items():
                dom_by_ty.setdefault(pt, []).append(pn)
            bm_blk = _BLOCK_HDR_RE.match(lines[blk_start])
            if bm_blk and bm_blk.group("params"):
                for pn, pt in _PARAM_DECL_RE.findall(bm_blk.group("params")):
                    lst = dom_by_ty.setdefault(pt, [])
                    if pn not in lst:
                        lst.append(pn)
            for k in range(blk_start + 1, idx):
                am_k = _ASSIGN_RE.match(lines[k])
                if am_k:
                    lst = dom_by_ty.setdefault(am_k.group("ty"), [])
                    if am_k.group("lhs") not in lst:
                        lst.append(am_k.group("lhs"))

            arg_indices = (1, 2) if base == "select" else (0, 1)
            for ai in arg_indices:
                if ai >= len(args):
                    continue
                cur_a = args[ai]
                if not cur_a.startswith("%"):
                    continue
                aty = val_types.get(cur_a)
                if not aty:
                    continue
                alts = [v for v in dom_by_ty.get(aty, ()) if v != cur_a and v not in args]
                for alt_v in alts[-3:]:
                    na = list(args)
                    na[ai] = alt_v
                    nl = list(lines)
                    nl[idx] = f"{indent}{lhs}: {ty} = {op_full} {', '.join(na)}"
                    prio = 26 if base == "select" else 42
                    _emit(f"ssa_subst:{cur_a}->{alt_v}@L{idx+1}", nl, (idx + 1,), prio)

    cands.sort(key=lambda c: c.priority)
    return cands[:max_candidates]


# ---------------------------------------------------------------------------
# RigSolver Execution Engine (Phase 1 + 2-Stage Parallel Phase 2)
# ---------------------------------------------------------------------------

def _verify_stage2_full(
    rigc_bin: Path,
    order: WorkOrder,
    original_source: str,
    candidate_body: str,
    target_filename: str,
    baseline_fn_names: set[str],
    timeout_s: float,
) -> tuple[bool, str | None, str | None, float, float]:
    """Strict Stage-2 full verification: scope + rigc --stack-guard + --map + full multi-case oracle."""
    try:
        patched_source, norm_body = replace_function_body(
            original_source, order.scope.function_name, candidate_body
        )
    except RigSourceError:
        return False, None, None, 0.0, 0.0

    try:
        with tempfile.TemporaryDirectory(prefix="rigsolver_s2_") as tmp:
            tmp_dir = Path(tmp)
            patched_copy = tmp_dir / target_filename
            patched_copy.write_text(patched_source, encoding="utf-8")
            entry_path = ensure_entry_wrapper(tmp_dir, patched_copy)
            out_bin = tmp_dir / "unit_bin"
            comp = compile_rig(rigc_bin, entry_path, out_bin, stack_guard=True, timeout_s=2.0)
            if not comp.ok:
                return False, None, None, comp.elapsed_ms, 0.0
            patched_map = inspect_map(rigc_bin, entry_path, timeout_s=2.0)
            if verify_map_scope(patched_map, order.scope, baseline_fn_names) is not None:
                return False, None, None, comp.elapsed_ms, 0.0
            ores = run_oracle(
                order.acceptance.check_name,
                rigc_bin,
                patched_copy,
                target_filename,
                timeout_s=timeout_s,
            )
            return ores.passed, norm_body, patched_source, comp.elapsed_ms, ores.elapsed_ms
    except VerifierInfraError:
        return False, None, None, 0.0, 0.0


def _solve_compile_loop(
    rigc_bin: Path,
    order: WorkOrder,
    original_source: str,
    start_body: str,
    initial_diag: dict[str, Any] | None,
    fn_header: str,
    helper_sigs: tuple[str, ...],
    target_filename: str,
    baseline_fn_names: set[str],
    cfg: RigSolverConfig,
    deadline: float,
) -> tuple[bool, str, str | None, list[str], float]:
    """Iterative deterministic compile-error repair loop (up to `max_compile_steps`).

    Returns `(compiled_ok, best_body, patched_source_if_ok, applied_ops, total_compile_ms)`.
    """
    cur_body = start_body
    cur_diag = initial_diag
    applied_ops: list[str] = []
    total_compile_ms = 0.0
    fn_name = order.scope.function_name

    with tempfile.TemporaryDirectory(prefix="rigsolver_c_") as tmp:
        tmp_dir = Path(tmp)
        for _step in range(cfg.max_compile_steps):
            if time.perf_counter() >= deadline:
                break
            try:
                cur_patched, cur_body = replace_function_body(original_source, fn_name, cur_body)
            except RigSourceError:
                break

            body_line: int | None = None
            if cur_diag and isinstance(cur_diag.get("line"), int):
                body_line = file_line_to_body_line(cur_patched, fn_name, cur_diag["line"])

            fixes = _propose_compile_fixes(
                cur_body,
                cur_diag,
                body_line,
                fn_header,
                order.scope.expected_ret,
                helper_sigs,
            )
            if not fixes:
                break

            cur_err_line = cur_diag.get("line", 0) if cur_diag else 0
            cur_err_kind = cur_diag.get("err", "") if cur_diag else ""
            progressed = False

            for op_desc, cand_body in fixes[:6]:
                if time.perf_counter() >= deadline:
                    break
                try:
                    cand_patched, cand_norm = replace_function_body(original_source, fn_name, cand_body)
                except RigSourceError:
                    continue
                p_copy = tmp_dir / target_filename
                p_copy.write_text(cand_patched, encoding="utf-8")
                entry_path = ensure_entry_wrapper(tmp_dir, p_copy)
                out_bin = tmp_dir / "c_bin"
                try:
                    comp = compile_rig(rigc_bin, entry_path, out_bin, stack_guard=True, timeout_s=2.0)
                except VerifierInfraError:
                    continue
                total_compile_ms += comp.elapsed_ms

                if comp.ok:
                    try:
                        pmap = inspect_map(rigc_bin, entry_path, timeout_s=2.0)
                        if verify_map_scope(pmap, order.scope, baseline_fn_names) is None:
                            applied_ops.append(op_desc)
                            return True, cand_norm, cand_patched, applied_ops, total_compile_ms
                    except VerifierInfraError:
                        continue
                else:
                    nd = comp.diagnostic
                    new_line = nd.get("line", 0) if nd else 0
                    new_kind = nd.get("err", "") if nd else ""
                    # Accept intermediate step if it strictly advances past the failing line or resolves that error kind
                    if (new_line > cur_err_line) or (new_line == cur_err_line and new_kind != cur_err_kind):
                        cur_body = cand_norm
                        cur_diag = nd
                        applied_ops.append(op_desc)
                        progressed = True
                        break

            if not progressed:
                break

    return False, cur_body, None, applied_ops, total_compile_ms


def _run_two_stage_semantic_search(
    rigc_bin: Path,
    order: WorkOrder,
    original_source: str,
    base_body: str,
    fn_header: str,
    target_filename: str,
    baseline_fn_names: set[str],
    failing_oracle: OracleResult,
    compiler_revision: str,
    cfg: RigSolverConfig,
    t_start: float,
    deadline: float,
    *,
    prefix_ops: tuple[str, ...] = (),
    orig_body_for_record: str | None = None,
    orig_failure_kind: str | None = None,
    orig_diagnostic: dict[str, Any] | None = None,
) -> RigSolverOutcome:
    """Bounded 2-stage parallel SSA mutation search across up to `cfg.max_workers` CPU cores."""
    candidates = generate_semantic_mutations(
        base_body,
        fn_header,
        failure_kind=failing_oracle.failure_kind or "oracle_mismatch",
        expected=failing_oracle.expected,
        actual=failing_oracle.actual,
        max_candidates=cfg.max_candidates,
        summary=failing_oracle.summary,
    )
    if not candidates or time.perf_counter() >= deadline:
        return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)

    fn_name = order.scope.function_name
    check_name = order.acceptance.check_name
    s1_tested = 0
    s1_survivors = 0
    s2_tested = 0
    stage2_timeout = min(order.acceptance.timeout_s, cfg.stage2_timeout_s)

    def _eval_stage1(item: tuple[int, Path, SemanticCandidate]) -> tuple[SemanticCandidate, bool]:
        idx_c, root_dir, cand = item
        try:
            patched_src, _ = replace_function_body(original_source, fn_name, cand.body)
        except RigSourceError:
            return cand, False
        wdir = root_dir / f"c_{idx_c}"
        wdir.mkdir(exist_ok=True)
        p_file = wdir / target_filename
        p_file.write_text(patched_src, encoding="utf-8")
        ok = run_stage1_oracle(
            check_name,
            rigc_bin,
            p_file,
            target_filename,
            failing_oracle,
            timeout_s=cfg.stage1_timeout_s,
        )
        return cand, ok

    with tempfile.TemporaryDirectory(prefix="rigsolver_s1_") as tmp:
        root_dir = Path(tmp)
        n_workers = max(1, cfg.max_workers)
        cand_iter = iter(enumerate(candidates))
        in_flight: dict[concurrent.futures.Future[tuple[SemanticCandidate, bool]], int] = {}

        def _refill(pool: concurrent.futures.ThreadPoolExecutor) -> None:
            while len(in_flight) < n_workers and time.perf_counter() < deadline:
                nxt = next(cand_iter, None)
                if nxt is None:
                    break
                idx_c, cand_c = nxt
                fut = pool.submit(_eval_stage1, (idx_c, root_dir, cand_c))
                in_flight[fut] = idx_c

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            _refill(pool)
            while in_flight:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    for f in list(in_flight):
                        f.cancel()
                    break
                done, _ = concurrent.futures.wait(
                    in_flight.keys(),
                    timeout=min(remaining, 0.025),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if not done:
                    if time.perf_counter() >= deadline:
                        for f in list(in_flight):
                            f.cancel()
                        break
                    continue

                done_sorted = sorted(done, key=lambda f: in_flight[f])
                survivors: list[SemanticCandidate] = []
                for fut in done_sorted:
                    in_flight.pop(fut, None)
                    try:
                        cand, ok = fut.result()
                    except Exception:
                        continue
                    s1_tested += 1
                    if ok:
                        s1_survivors += 1
                        survivors.append(cand)

                # Immediately refill idle CPU cores so infinite-loop mutations never head-of-line block!
                _refill(pool)

                for cand in survivors:
                    s2_tested += 1
                    passed, norm_body, patched_src, c_ms, o_ms = _verify_stage2_full(
                        rigc_bin,
                        order,
                        original_source,
                        cand.body,
                        target_filename,
                        baseline_fn_names,
                        stage2_timeout,
                    )
                    if passed and norm_body is not None and patched_src is not None:
                        for f in list(in_flight):
                            f.cancel()
                        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                        rec_orig = orig_body_for_record if orig_body_for_record is not None else base_body
                        diff_txt, g_lines = _compute_body_diff_and_lines(rec_orig, norm_body)
                        all_ops = prefix_ops + (cand.op_desc,)
                        phase = "compile_then_semantic" if prefix_ops else "semantic_mutation"
                        record = RigSolverRepairRecord(
                            order_id=order.order_id,
                            function_name=fn_name,
                            compiler_revision=compiler_revision,
                            failure_kind=orig_failure_kind or (failing_oracle.failure_kind or "oracle_mismatch"),
                            repair_phase=phase,
                            mutation_ops=all_ops,
                            guilty_lines=g_lines or cand.guilty_lines,
                            original_body=rec_orig.strip("\n"),
                            verified_body=norm_body.strip("\n"),
                            minimal_patch_diff=diff_txt,
                            counterexample=failing_oracle.failing_input,
                            expected=failing_oracle.expected,
                            actual=failing_oracle.actual,
                            diagnostic=orig_diagnostic,
                            stage1_tested=s1_tested,
                            stage1_survivors=s1_survivors,
                            stage2_tested=s2_tested,
                            elapsed_ms=round(elapsed_ms, 3),
                        )
                        if cfg.harvest_path:
                            _append_harvest_record(cfg.harvest_path, record)
                        return RigSolverOutcome(
                            rescued=True,
                            verified_body=norm_body,
                            patched_source=patched_src,
                            compile_ms=c_ms,
                            oracle_ms=o_ms,
                            elapsed_ms=elapsed_ms,
                            stage1_tested=s1_tested,
                            stage1_survivors=s1_survivors,
                            stage2_tested=s2_tested,
                            repair_record=record,
                        )

    return RigSolverOutcome(
        rescued=False,
        elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
        stage1_tested=s1_tested,
        stage1_survivors=s1_survivors,
        stage2_tested=s2_tested,
    )


# ---------------------------------------------------------------------------
# Public Entry Points Called by Harness
# ---------------------------------------------------------------------------

def solve_scope_failure(
    *,
    rigc_bin: Path,
    order: WorkOrder,
    original_source: str,
    raw_candidate_body: str,
    fn_header: str,
    helper_sigs: tuple[str, ...],
    target_filename: str,
    baseline_fn_names: set[str],
    compiler_revision: str,
    cfg: RigSolverConfig,
) -> RigSolverOutcome:
    """Attempt deterministic scope/fence cleanup -> compile repair -> semantic repair."""
    t_start = time.perf_counter()
    if not cfg.enabled or not cfg.enable_scope_repair:
        return RigSolverOutcome(rescued=False, elapsed_ms=0.0)
    deadline = t_start + cfg.budget_ms / 1000.0

    cleaned = sanitize_candidate_body(raw_candidate_body, order.scope.function_name)
    if not cleaned:
        return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)

    op_desc, clean_body = cleaned[0]
    fn_name = order.scope.function_name
    try:
        patched_src, norm_body = replace_function_body(original_source, fn_name, clean_body)
    except RigSourceError:
        return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)

    # Compile cleaned body
    with tempfile.TemporaryDirectory(prefix="rigsolver_sc_") as tmp:
        tmp_dir = Path(tmp)
        p_copy = tmp_dir / target_filename
        p_copy.write_text(patched_src, encoding="utf-8")
        entry_path = ensure_entry_wrapper(tmp_dir, p_copy)
        out_bin = tmp_dir / "sc_bin"
        try:
            comp = compile_rig(rigc_bin, entry_path, out_bin, stack_guard=True, timeout_s=2.0)
        except VerifierInfraError:
            return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)

        if not comp.ok:
            if not cfg.enable_compile_repair:
                return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)
            return solve_compile_failure(
                rigc_bin=rigc_bin,
                order=order,
                original_source=original_source,
                failed_body=norm_body,
                diagnostic=comp.diagnostic,
                fn_header=fn_header,
                helper_sigs=helper_sigs,
                target_filename=target_filename,
                baseline_fn_names=baseline_fn_names,
                compiler_revision=compiler_revision,
                cfg=cfg,
                _t_start_override=t_start,
                _prefix_ops=(op_desc,),
                _orig_body_override=raw_candidate_body,
                _orig_failure_kind="scope_error",
            )

        try:
            pmap = inspect_map(rigc_bin, entry_path, timeout_s=2.0)
            if verify_map_scope(pmap, order.scope, baseline_fn_names) is not None:
                return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)
            ores = run_oracle(
                order.acceptance.check_name,
                rigc_bin,
                p_copy,
                target_filename,
                timeout_s=min(order.acceptance.timeout_s, cfg.stage2_timeout_s),
            )
        except VerifierInfraError:
            return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)

    if ores.passed:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        diff_txt, g_lines = _compute_body_diff_and_lines(raw_candidate_body, norm_body)
        record = RigSolverRepairRecord(
            order_id=order.order_id,
            function_name=fn_name,
            compiler_revision=compiler_revision,
            failure_kind="scope_error",
            repair_phase="scope_clean",
            mutation_ops=(op_desc,),
            guilty_lines=g_lines,
            original_body=raw_candidate_body.strip("\n"),
            verified_body=norm_body.strip("\n"),
            minimal_patch_diff=diff_txt,
            counterexample=None,
            expected=None,
            actual=None,
            diagnostic=None,
            stage1_tested=0,
            stage1_survivors=0,
            stage2_tested=1,
            elapsed_ms=round(elapsed_ms, 3),
        )
        if cfg.harvest_path:
            _append_harvest_record(cfg.harvest_path, record)
        return RigSolverOutcome(
            rescued=True,
            verified_body=norm_body,
            patched_source=patched_src,
            compile_ms=comp.elapsed_ms,
            oracle_ms=ores.elapsed_ms,
            elapsed_ms=elapsed_ms,
            stage2_tested=1,
            repair_record=record,
        )

    # Cleaned body compiled cleanly, failed oracle -> try Phase 2 within remaining budget!
    if cfg.enable_semantic_search and time.perf_counter() < deadline:
        return _run_two_stage_semantic_search(
            rigc_bin,
            order,
            original_source,
            norm_body,
            fn_header,
            target_filename,
            baseline_fn_names,
            ores,
            compiler_revision,
            cfg,
            t_start,
            deadline,
            prefix_ops=(op_desc,),
            orig_body_for_record=raw_candidate_body,
            orig_failure_kind="scope_error",
        )

    return RigSolverOutcome(rescued=False, elapsed_ms=(time.perf_counter() - t_start) * 1000.0)


def solve_compile_failure(
    *,
    rigc_bin: Path,
    order: WorkOrder,
    original_source: str,
    failed_body: str,
    diagnostic: dict[str, Any] | None,
    fn_header: str,
    helper_sigs: tuple[str, ...],
    target_filename: str,
    baseline_fn_names: set[str],
    compiler_revision: str,
    cfg: RigSolverConfig,
    _t_start_override: float | None = None,
    _prefix_ops: tuple[str, ...] = (),
    _orig_body_override: str | None = None,
    _orig_failure_kind: str = "compile_error",
) -> RigSolverOutcome:
    """Attempt deterministic compile-error repair (and Phase-2 semantic search if needed)."""
    t_start = _t_start_override if _t_start_override is not None else time.perf_counter()
    if not cfg.enabled or not cfg.enable_compile_repair:
        return RigSolverOutcome(rescued=False, elapsed_ms=0.0)
    deadline = t_start + cfg.budget_ms / 1000.0

    ok_comp, fixed_body, fixed_patched, applied_ops, c_ms = _solve_compile_loop(
        rigc_bin,
        order,
        original_source,
        failed_body,
        diagnostic,
        fn_header,
        helper_sigs,
        target_filename,
        baseline_fn_names,
        cfg,
        deadline,
    )
    if not ok_comp or fixed_patched is None:
        return RigSolverOutcome(
            rescued=False,
            compile_ms=c_ms,
            elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    # Run full multi-case oracle on the newly compiling body!
    with tempfile.TemporaryDirectory(prefix="rigsolver_co_") as tmp:
        tmp_dir = Path(tmp)
        p_copy = tmp_dir / target_filename
        p_copy.write_text(fixed_patched, encoding="utf-8")
        try:
            ores = run_oracle(
                order.acceptance.check_name,
                rigc_bin,
                p_copy,
                target_filename,
                timeout_s=min(order.acceptance.timeout_s, cfg.stage2_timeout_s),
            )
        except VerifierInfraError:
            return RigSolverOutcome(
                rescued=False,
                compile_ms=c_ms,
                elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
            )

    all_ops = _prefix_ops + tuple(applied_ops)
    rec_orig = _orig_body_override if _orig_body_override is not None else failed_body

    if ores.passed:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        diff_txt, g_lines = _compute_body_diff_and_lines(rec_orig, fixed_body)
        record = RigSolverRepairRecord(
            order_id=order.order_id,
            function_name=order.scope.function_name,
            compiler_revision=compiler_revision,
            failure_kind=_orig_failure_kind,
            repair_phase="compile_fix",
            mutation_ops=all_ops,
            guilty_lines=g_lines,
            original_body=rec_orig.strip("\n"),
            verified_body=fixed_body.strip("\n"),
            minimal_patch_diff=diff_txt,
            counterexample=None,
            expected=None,
            actual=None,
            diagnostic=diagnostic,
            stage1_tested=0,
            stage1_survivors=0,
            stage2_tested=1,
            elapsed_ms=round(elapsed_ms, 3),
        )
        if cfg.harvest_path:
            _append_harvest_record(cfg.harvest_path, record)
        return RigSolverOutcome(
            rescued=True,
            verified_body=fixed_body,
            patched_source=fixed_patched,
            compile_ms=c_ms,
            oracle_ms=ores.elapsed_ms,
            elapsed_ms=elapsed_ms,
            stage2_tested=1,
            repair_record=record,
        )

    # Compiled cleanly after Phase 1, failed oracle -> chain seamlessly into Phase 2!
    if cfg.enable_semantic_search and time.perf_counter() < deadline:
        return _run_two_stage_semantic_search(
            rigc_bin,
            order,
            original_source,
            fixed_body,
            fn_header,
            target_filename,
            baseline_fn_names,
            ores,
            compiler_revision,
            cfg,
            t_start,
            deadline,
            prefix_ops=all_ops,
            orig_body_for_record=rec_orig,
            orig_failure_kind=_orig_failure_kind,
            orig_diagnostic=diagnostic,
        )

    return RigSolverOutcome(
        rescued=False,
        compile_ms=c_ms,
        oracle_ms=ores.elapsed_ms,
        elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
    )


def solve_semantic_failure(
    *,
    rigc_bin: Path,
    order: WorkOrder,
    original_source: str,
    failed_body: str,
    fn_header: str,
    target_filename: str,
    baseline_fn_names: set[str],
    failing_oracle: OracleResult,
    compiler_revision: str,
    cfg: RigSolverConfig,
) -> RigSolverOutcome:
    """Attempt bounded 2-stage parallel SSA mutation repair on a compiled-but-wrong body."""
    t_start = time.perf_counter()
    if not cfg.enabled or not cfg.enable_semantic_search:
        return RigSolverOutcome(rescued=False, elapsed_ms=0.0)
    deadline = t_start + cfg.budget_ms / 1000.0
    return _run_two_stage_semantic_search(
        rigc_bin,
        order,
        original_source,
        failed_body,
        fn_header,
        target_filename,
        baseline_fn_names,
        failing_oracle,
        compiler_revision,
        cfg,
        t_start,
        deadline,
    )


@dataclass(frozen=True)
class EvaluatorRescue:
    rescued: bool
    verified_body: str | None
    op_desc: str | None
    tested: int
    generated: int
    elapsed_ms: float


def rescue_with_evaluator(
    body: str,
    fn_header: str,
    evaluate: Any,
    *,
    failure_kind: str = "oracle_mismatch",
    expected: Any = None,
    actual: Any = None,
    summary: str | None = None,
    diagnostic: dict[str, Any] | None = None,
    max_candidates: int = 160,
    max_workers: int = 2,
    budget_s: float = 5.0,
) -> EvaluatorRescue:
    """Priority-ordered semantic mutation search against an arbitrary full verifier.

    `evaluate(candidate_body) -> bool` must run the COMPLETE multi-case oracle (it is the only
    acceptance test). Candidates are evaluated in priority waves of `max_workers`; inside a wave the
    best-priority passing candidate wins, so the result is deterministic for a given verifier.
    """
    t0 = time.perf_counter()
    deadline = t0 + max(0.0, budget_s)
    cands = generate_semantic_mutations(
        body,
        fn_header,
        failure_kind=failure_kind,
        expected=expected,
        actual=actual,
        max_candidates=max_candidates,
        summary=summary,
        diagnostic=diagnostic,
    )
    tested = 0
    n_w = max(1, int(max_workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as pool:
        for w0 in range(0, len(cands), n_w):
            if time.perf_counter() >= deadline:
                break
            wave = cands[w0 : w0 + n_w]
            futs = [pool.submit(evaluate, c.body) for c in wave]
            oks: list[bool] = []
            for f in futs:
                try:
                    oks.append(bool(f.result()))
                except Exception:  # noqa: BLE001 - a crashing verifier call is a rejected candidate
                    oks.append(False)
            tested += len(wave)
            for c, ok in zip(wave, oks):
                if ok:
                    return EvaluatorRescue(
                        True, c.body.strip("\n"), c.op_desc, tested, len(cands),
                        (time.perf_counter() - t0) * 1000.0,
                    )
    return EvaluatorRescue(False, None, None, tested, len(cands), (time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# Minimal-Diff RLEF / EGCA Self-Teaching Exporter (Zero-Leakage Guarded)
# ---------------------------------------------------------------------------

def export_rlef_egca_records(
    harvest_paths: list[Path],
    out_path: Path,
    *,
    enforce_eval_guard: bool = True,
) -> dict[str, int]:
    """Convert harvested `RigSolverRepairRecord` JSONL files into Nano 3 RLEF/EGCA training rows.

    When `enforce_eval_guard=True` (default), strictly skips any record whose `function_name`
    or `order_id` collides with `FORBIDDEN_EVAL_NAMES_V3` so dev/holdout tasks can NEVER leak
    into training corpora.
    """
    from rigai.eval_guard import assert_no_eval_leakage
    from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT

    exported = 0
    blocked_eval = 0
    dedup_keys: set[tuple[str, str, str]] = set()
    out_rows: list[str] = []

    for hp in harvest_paths:
        if not hp.is_file():
            continue
        for raw in hp.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            rec = json.loads(raw)
            fn_name = str(rec.get("function_name", ""))
            order_id = str(rec.get("order_id", ""))
            if enforce_eval_guard:
                try:
                    assert_no_eval_leakage(fn_name)
                    assert_no_eval_leakage(order_id)
                except ValueError:
                    blocked_eval += 1
                    continue

            orig_body = str(rec.get("original_body", "")).strip("\n")
            ver_body = str(rec.get("verified_body", "")).strip("\n")
            key = (fn_name, orig_body, ver_body)
            if not orig_body or not ver_body or key in dedup_keys:
                continue
            dedup_keys.add(key)

            fb_lines = [f"Task: Repair the Rig body of `{fn_name}` ({rec.get('failure_kind', 'failure')})."]
            if rec.get("diagnostic"):
                fb_lines.append(f"Compiler diagnostic: {json.dumps(rec['diagnostic'], separators=(',', ':'))}")
            if rec.get("counterexample") is not None:
                fb_lines.append(
                    f"Failing case: input={json.dumps(rec['counterexample'], separators=(',', ':'))} | "
                    f"expected={rec.get('expected')} | actual={rec.get('actual')}"
                )
            fb_lines.append(f"Previous attempt body:\n```rig\n{orig_body}\n```")
            fb_lines.append("Fix the minimal guilty SSA line(s) and return ONLY the corrected replacement body in a ```rig block.")

            row = {
                "source": "rigsolver_self_teach",
                "fn_name": fn_name,
                "order_id": order_id,
                "repair_phase": rec.get("repair_phase"),
                "mutation_ops": rec.get("mutation_ops", []),
                "egca_guilty_lines": rec.get("guilty_lines", []),
                "minimal_patch_diff": rec.get("minimal_patch_diff", ""),
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
                    {"role": "user", "content": "\n".join(fb_lines)},
                    {"role": "assistant", "content": f"```rig\n{ver_body}\n```"},
                ],
            }
            out_rows.append(json.dumps(row, separators=(",", ":")))
            exported += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
    return {"exported": exported, "blocked_eval": blocked_eval}
