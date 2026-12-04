"""§8.6a RigTrace: Fast Concrete Rig SSA Runtime Value-Trace Capture (<0.2 ms).

Executes a failing scalar Rig SSA function body on its failing counterexample `x*`
with exact 2's-complement 64-bit / 32-bit integer and IEEE float semantics, capturing
a compact ~40-60 token concrete value trace (entry values + loop iterations 0, 1, last
+ termination/trap reason) strictly appended at Attempt-2's prompt tail (preserving
100% of Attempt-1's KV prefix cache).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any, Sequence

_PARAM_RE = re.compile(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)")
_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?:\s*$")
_ASSIGN_RE = re.compile(r"^\s*(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$")
_BR_COND_RE = re.compile(
    r"^\s*br\s+(%[A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*,\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$"
)
_BR_UNCOND_RE = re.compile(r"^\s*br\s+([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$")
_RET_RE = re.compile(r"^\s*ret(?:\s+(.+))?\s*$")

_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


def _s64(v: int) -> int:
    v &= _MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def _u64(v: int) -> int:
    return v & _MASK64


def _s32(v: int) -> int:
    v &= _MASK32
    return v - (1 << 32) if v >= (1 << 31) else v


def _u32(v: int) -> int:
    return v & _MASK32


def _c_div(a: int, b: int) -> int:
    """Truncating-toward-zero signed integer division matching x86-64 IDIV / Rig `div`."""
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _c_rem(a: int, b: int) -> int:
    return a - _c_div(a, b) * b


def _lzcnt(v: int, bits: int) -> int:
    u = v & ((1 << bits) - 1)
    if u == 0:
        return bits
    return bits - u.bit_length()


def _tzcnt(v: int, bits: int) -> int:
    u = v & ((1 << bits) - 1)
    if u == 0:
        return bits
    return (u & -u).bit_length() - 1


def _popcnt(v: int, bits: int) -> int:
    return (v & ((1 << bits) - 1)).bit_count()


def _bswap(v: int, bits: int) -> int:
    nbytes = bits // 8
    raw = (v & ((1 << bits) - 1)).to_bytes(nbytes, "big")
    u = int.from_bytes(raw[::-1], "big")
    return _s64(u) if bits == 64 else _s32(u)


@dataclass(frozen=True)
class TraceResult:
    ok: bool
    trace_text: str | None = None
    return_val: Any = None
    status: str = "ok"  # "ok" | "loop_limit" | "trap" | "unsupported"
    steps: int = 0
    elapsed_ms: float = 0.0


@dataclass
class _Block:
    name: str
    params: list[tuple[str, str]]
    instrs: list[str]


def _parse_blocks(body: str) -> dict[str, _Block] | None:
    blocks: dict[str, _Block] = {}
    cur: _Block | None = None
    for raw in body.strip("\n").splitlines():
        s = raw.strip()
        if not s:
            continue
        lm = _LABEL_RE.match(s)
        if lm:
            name = lm.group(1)
            params = [(m.group(1), m.group(2)) for m in _PARAM_RE.finditer(lm.group(2) or "")]
            cur = _Block(name=name, params=params, instrs=[])
            blocks[name] = cur
            continue
        if cur is None:
            return None
        cur.instrs.append(s)
    return blocks if "entry" in blocks else None


def _parse_header_params(fn_header: str) -> list[tuple[str, str]]:
    m = re.search(r"\(([^)]*)\)", fn_header)
    if not m:
        return []
    return [(pm.group(1), pm.group(2)) for pm in _PARAM_RE.finditer(m.group(1))]


def _eval_atom(tok: str, env: dict[str, Any]) -> tuple[bool, Any]:
    tok = tok.strip()
    if tok.startswith("%"):
        if tok in env:
            return True, env[tok]
        return False, None
    # Typed literal: `123:i64`, `0xFF:i64`, `1:bool`, `0.5:f32`, `-1.0:f64`
    m = re.match(r"^([^:]+):(i64|i32|bool|f32|f64)$", tok)
    if not m:
        return False, None
    val_s, ty = m.group(1).strip(), m.group(2)
    try:
        if ty == "i64":
            return True, _s64(int(val_s, 0))
        if ty == "i32":
            return True, _s32(int(val_s, 0))
        if ty == "bool":
            return True, bool(int(val_s, 0))
        return True, float(val_s)
    except ValueError:
        return False, None


def _eval_rhs(rhs: str, dest_ty: str, env: dict[str, Any]) -> tuple[str, Any]:
    """Evaluate a single scalar Rig SSA RHS. Returns `(status, value)` where status is 'ok'|'trap'|'unsupported'."""
    parts = rhs.split(None, 1)
    if len(parts) != 2:
        return "unsupported", None
    op_full, arg_str = parts[0], parts[1]
    raw_args = [a.strip() for a in arg_str.split(",")]
    vals: list[Any] = []
    for a in raw_args:
        ok, v = _eval_atom(a, env)
        if not ok:
            return "unsupported", None
        vals.append(v)

    if "." not in op_full:
        return "unsupported", None
    op, ty = op_full.split(".", 1)

    # Integer / bitwise / comparison ops
    if ty in ("i64", "i32"):
        bits = 64 if ty == "i64" else 32
        wrap_s = _s64 if bits == 64 else _s32
        wrap_u = _u64 if bits == 64 else _u32
        min_s = -(1 << (bits - 1))

        if len(vals) == 1:
            x = int(vals[0])
            if op == "lzcnt":
                return "ok", wrap_s(_lzcnt(x, bits))
            if op == "tzcnt":
                return "ok", wrap_s(_tzcnt(x, bits))
            if op == "popcnt":
                return "ok", wrap_s(_popcnt(x, bits))
            if op == "bswap":
                return "ok", _bswap(x, bits)
            if op == "abs":
                return "ok", wrap_s(-wrap_s(x) if wrap_s(x) < 0 else wrap_s(x))
            if op == "zext":
                u = (1 if vals[0] else 0) if isinstance(vals[0], bool) else _u32(x)
                return "ok", wrap_s(u)
            if op == "sext":
                s = (-1 if vals[0] else 0) if isinstance(vals[0], bool) else _s32(x)
                return "ok", wrap_s(s)
            if op == "trunc":
                return "ok", wrap_s(x)
            if op == "fptosi":
                try:
                    return "ok", wrap_s(int(math.trunc(float(vals[0]))))
                except (ValueError, OverflowError):
                    return "trap", None
            return "unsupported", None

        if len(vals) == 2:
            a, b = wrap_s(int(vals[0])), wrap_s(int(vals[1]))
            ua, ub = wrap_u(a), wrap_u(b)
            if op == "add":
                return "ok", wrap_s(a + b)
            if op == "sub":
                return "ok", wrap_s(a - b)
            if op == "mul":
                return "ok", wrap_s(a * b)
            if op == "div":
                if b == 0 or (a == min_s and b == -1):
                    return "trap", "DIV_BY_ZERO_OR_OVF"
                return "ok", wrap_s(_c_div(a, b))
            if op == "rem":
                if b == 0 or (a == min_s and b == -1):
                    return "trap", "REM_BY_ZERO_OR_OVF"
                return "ok", wrap_s(_c_rem(a, b))
            if op == "udiv":
                if ub == 0:
                    return "trap", "UDIV_BY_ZERO"
                return "ok", wrap_s(ua // ub)
            if op == "urem":
                if ub == 0:
                    return "trap", "UREM_BY_ZERO"
                return "ok", wrap_s(ua % ub)
            if op == "and":
                return "ok", wrap_s(ua & ub)
            if op == "or":
                return "ok", wrap_s(ua | ub)
            if op == "xor":
                return "ok", wrap_s(ua ^ ub)
            if op == "shl":
                return "ok", wrap_s(ua << (ub & (bits - 1)))
            if op == "shr":
                return "ok", wrap_s(ua >> (ub & (bits - 1)))
            if op == "sar":
                return "ok", wrap_s(a >> (ub & (bits - 1)))
            if op == "eq":
                return "ok", a == b
            if op == "ne":
                return "ok", a != b
            if op == "lt":
                return "ok", a < b
            if op == "le":
                return "ok", a <= b
            if op == "gt":
                return "ok", a > b
            if op == "ge":
                return "ok", a >= b
            if op == "ult":
                return "ok", ua < ub
            if op == "ule":
                return "ok", ua <= ub
            if op == "ugt":
                return "ok", ua > ub
            if op == "uge":
                return "ok", ua >= ub
            if op == "min":
                return "ok", wrap_s(a if a < b else b)
            if op == "max":
                return "ok", wrap_s(a if a > b else b)
            if op == "umin":
                return "ok", wrap_s(ua if ua < ub else ub)
            if op == "umax":
                return "ok", wrap_s(ua if ua > ub else ub)
            return "unsupported", None

        if len(vals) == 3:
            if op == "select":
                return "ok", wrap_s(int(vals[1] if bool(vals[0]) else vals[2]))
            if op == "clamp":
                x, lo, hi = wrap_s(int(vals[0])), wrap_s(int(vals[1])), wrap_s(int(vals[2]))
                return "ok", wrap_s(lo if x < lo else (hi if x > hi else x))
            if op == "uclamp":
                ux, ulo, uhi = wrap_u(int(vals[0])), wrap_u(int(vals[1])), wrap_u(int(vals[2]))
                return "ok", wrap_s(ulo if ux < ulo else (uhi if ux > uhi else ux))
        return "unsupported", None

    # Bool ops
    if ty == "bool":
        if len(vals) == 2:
            a, b = bool(vals[0]), bool(vals[1])
            if op == "and":
                return "ok", a and b
            if op == "or":
                return "ok", a or b
            if op == "xor":
                return "ok", a != b
            if op == "eq":
                return "ok", a == b
            if op == "ne":
                return "ok", a != b
        if len(vals) == 3 and op == "select":
            return "ok", bool(vals[1] if bool(vals[0]) else vals[2])
        return "unsupported", None

    # Float ops (`f32` / `f64`)
    if ty in ("f32", "f64"):
        if len(vals) == 1:
            x = float(vals[0])
            if op == "abs":
                return "ok", abs(x)
            if op == "sqrt":
                return ("ok", math.sqrt(x)) if x >= 0.0 else ("ok", float("nan"))
            if op == "sitofp":
                return "ok", float(int(vals[0]))
            if op in ("fpext", "fptrunc"):
                return "ok", x
            return "unsupported", None
        if len(vals) == 2:
            a, b = float(vals[0]), float(vals[1])
            if op == "add":
                return "ok", a + b
            if op == "sub":
                return "ok", a - b
            if op == "mul":
                return "ok", a * b
            if op == "div":
                return ("ok", a / b) if b != 0.0 else ("ok", float("inf"))
            if op == "min":
                return "ok", min(a, b)
            if op == "max":
                return "ok", max(a, b)
            if op == "eq":
                return "ok", a == b
            if op == "ne":
                return "ok", a != b
            if op == "lt":
                return "ok", a < b
            if op == "le":
                return "ok", a <= b
            if op == "gt":
                return "ok", a > b
            if op == "ge":
                return "ok", a >= b
            return "unsupported", None
        if len(vals) == 3:
            if op == "fma":
                return "ok", float(vals[0]) * float(vals[1]) + float(vals[2])
            if op == "select":
                return "ok", float(vals[1] if bool(vals[0]) else vals[2])
            if op == "clamp":
                x, lo, hi = float(vals[0]), float(vals[1]), float(vals[2])
                return "ok", min(max(x, lo), hi)
        return "unsupported", None

    return "unsupported", None


def _fmt_v(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.5g}"
    return str(v)


def _parse_br_target(expr: str) -> tuple[str, list[str]]:
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?$", expr.strip())
    if not m:
        return expr.strip(), []
    lbl = m.group(1)
    args = [a.strip() for a in m.group(2).split(",") if a.strip()] if m.group(2) else []
    return lbl, args


def capture_concrete_trace(
    fn_header: str,
    body: str,
    args: Sequence[Any],
    *,
    expected: Any = None,
    max_block_visits: int = 128,
) -> TraceResult:
    """Concretely execute a scalar Rig SSA body on `args` and emit a ~40-60 token trace table."""
    t0 = time.perf_counter()
    params = _parse_header_params(fn_header)
    scalar_tys = {"i64", "i32", "bool", "f32", "f64"}
    if not params or len(params) != len(args) or not all(t in scalar_tys for _, t in params):
        return TraceResult(ok=False, status="unsupported", elapsed_ms=0.0)

    blocks = _parse_blocks(body)
    if blocks is None:
        return TraceResult(ok=False, status="unsupported", elapsed_ms=0.0)

    env: dict[str, Any] = {}
    for (pname, pty), val in zip(params, args):
        if pty == "i64":
            env[pname] = _s64(int(val))
        elif pty == "i32":
            env[pname] = _s32(int(val))
        elif pty == "bool":
            env[pname] = bool(val)
        else:
            env[pname] = float(val)

    cur_lbl = "entry"
    visit_counts: dict[str, int] = {}
    # Keep structured records of block visits so loops compress to (iter 0, iter 1, ..., iter last)!
    block_logs: list[tuple[str, int, str]] = []
    steps = 0

    for _ in range(max_block_visits):
        blk = blocks.get(cur_lbl)
        if blk is None:
            return TraceResult(ok=False, status="unsupported", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        v_idx = visit_counts.get(cur_lbl, 0)
        visit_counts[cur_lbl] = v_idx + 1

        # Record block params snapshot if any
        param_snap = ",".join(f"{pn}={_fmt_v(env[pn])}" for pn, _ in blk.params if pn in env)
        hdr_tag = f"{cur_lbl}#{v_idx}({param_snap})" if (v_idx > 0 or param_snap) else cur_lbl

        assign_snaps: list[str] = []
        next_lbl: str | None = None
        next_args_vals: list[Any] = []
        ret_val: Any = None
        did_ret = False

        for ins in blk.instrs:
            steps += 1
            am = _ASSIGN_RE.match(ins)
            if am:
                dst, dty, rhs = am.group(1), am.group(2), am.group(3)
                st, val = _eval_rhs(rhs, dty, env)
                if st == "unsupported":
                    return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                if st == "trap":
                    assign_snaps.append(f"{dst}=TRAP({val})")
                    block_logs.append((cur_lbl, v_idx, f"  {hdr_tag}: {', '.join(assign_snaps)}"))
                    txt = _format_trace_lines(params, args, block_logs, f"TRAP({val})", expected)
                    return TraceResult(ok=True, trace_text=txt, status="trap", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                env[dst] = val
                assign_snaps.append(f"{dst}={_fmt_v(val)}")
                continue

            bm = _BR_COND_RE.match(ins)
            if bm:
                c_reg, t1, t2 = bm.group(1), bm.group(2), bm.group(3)
                if c_reg not in env:
                    return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                chosen = t1 if bool(env[c_reg]) else t2
                tlbl, targs = _parse_br_target(chosen)
                for ta in targs:
                    ok, av = _eval_atom(ta, env)
                    if not ok:
                        return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                    next_args_vals.append(av)
                next_lbl = tlbl
                break

            bu = _BR_UNCOND_RE.match(ins)
            if bu:
                tlbl, targs = _parse_br_target(bu.group(1))
                for ta in targs:
                    ok, av = _eval_atom(ta, env)
                    if not ok:
                        return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                    next_args_vals.append(av)
                next_lbl = tlbl
                break

            rm = _RET_RE.match(ins)
            if rm:
                did_ret = True
                if rm.group(1):
                    ok, rv = _eval_atom(rm.group(1), env)
                    if not ok:
                        return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                    ret_val = rv
                break

            return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        # Keep at most 6 register assignments per block line for compact ~40-60 tok trace budget
        shown = assign_snaps if len(assign_snaps) <= 6 else (assign_snaps[:2] + ["..."] + assign_snaps[-3:])
        tail_s = f" -> {next_lbl}" if next_lbl else ""
        block_logs.append((cur_lbl, v_idx, f"  {hdr_tag}: {', '.join(shown)}{tail_s}"))

        if did_ret:
            txt = _format_trace_lines(params, args, block_logs, f"ret {_fmt_v(ret_val)}", expected)
            return TraceResult(
                ok=True,
                trace_text=txt,
                return_val=ret_val,
                status="ok",
                steps=steps,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if next_lbl is None or next_lbl not in blocks:
            return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        nxt_blk = blocks[next_lbl]
        if len(nxt_blk.params) != len(next_args_vals):
            return TraceResult(ok=False, status="unsupported", steps=steps, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        # Simultaneous SSA phi assignment!
        for (pn, _), av in zip(nxt_blk.params, next_args_vals):
            env[pn] = av
        cur_lbl = next_lbl

    # Loop limit hit (infinite loop!)
    txt = _format_trace_lines(
        params, args, block_logs, f"LOOP_LIMIT_HIT(>{max_block_visits} blocks, possible infinite loop)", expected
    )
    return TraceResult(
        ok=True,
        trace_text=txt,
        status="loop_limit",
        steps=steps,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _format_trace_lines(
    params: list[tuple[str, str]],
    args: Sequence[Any],
    block_logs: list[tuple[str, int, str]],
    outcome_str: str,
    expected: Any,
) -> str:
    """Compress repeated loop blocks to (iter 0, iter 1, ..., last iter) for ~40-60 tok compactness."""
    in_s = ", ".join(f"{pn}={_fmt_v(av)}" for (pn, _), av in zip(params, args))
    # Count total visits per block name
    max_visit: dict[str, int] = {}
    for lbl, vi, _ in block_logs:
        max_visit[lbl] = max(max_visit.get(lbl, -1), vi)

    out_lines = [f"Concrete runtime trace on ({in_s}):"]
    omitted = False
    for lbl, vi, line_s in block_logs:
        mv = max_visit[lbl]
        # Always show first 2 iterations (0, 1) and the final iteration (mv)
        if mv <= 3 or vi in (0, 1, mv):
            omitted = False
            out_lines.append(line_s)
        elif not omitted:
            out_lines.append(f"  ... ({mv - 2} intermediate iterations omitted) ...")
            omitted = True

    exp_s = f" (expected {_fmt_v(expected)})" if expected is not None else ""
    out_lines.append(f"  => {outcome_str}{exp_s}")
    return "\n".join(out_lines)


def capture_buffer_oracle_trace(
    fn_header: str,
    body: str,
    *,
    failing_input: Any,
    expected: Any,
    actual: Any,
    summary: str = "",
) -> TraceResult:
    """Compact diagnostic trace for pointer/buffer & GPU kernel oracle failures (`<0.2 ms`)."""
    t0 = time.perf_counter()
    clues: list[str] = []

    # Quantitative diagnosis on scalar/float expected vs actual
    try:
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            ef, af = float(expected), float(actual)
            if math.isnan(af) or math.isinf(af):
                clues.append("actual is NaN/Inf -> check div-by-zero, exp overflow, or uninitialized accumulator")
            elif af == 0.0 and abs(ef) > 1e-6:
                clues.append("actual==0.0 while expected!=0 -> check loop entry condition, store offset, or zero-initialized acc never updated")
            elif abs(ef) > 1e-6:
                diff = af - ef
                ratio = af / ef
                clues.append(f"delta={diff:+.6g}, ratio={ratio:.4g}")
                if abs(ratio + 1.0) < 0.02:
                    clues.append("sign is inverted (actual ~= -expected)")
                elif any(abs(ratio - k) < 0.03 for k in (0.5, 2.0, 4.0, 0.25, 8.0, 0.125)):
                    clues.append("power-of-two factor mismatch -> check byte stride (`shl 1/2/3`), block count, or Q4 nibble shift")
    except Exception:
        pass

    low_sum = (summary or "").lower()
    if "sentinel" in low_sum or "oob" in low_sum or "clobber" in low_sum:
        clues.append("out-of-bounds memory write detected -> check upper loop bound and byte stride")
    if "timeout" in low_sum or "loop" in low_sum:
        clues.append("execution timed out -> check loop counter increment and exit branch condition")
    if "segfault" in low_sum or "signal" in low_sum:
        clues.append("memory fault (SIGSEGV/trap) -> check pointer base + byte offset (`ptradd.ptr`) and bounds check before load/store")

    # Summarize memory ops & loop headers actually present in the candidate body
    mem_ops = re.findall(r"\b(?:load|loadu|load8|load16|load32|store|storeu|store8|store16|store32|lds_load|lds_store)\.[a-z0-9_]+\b", body)
    uniq_mem = list(dict.fromkeys(mem_ops))[:8]
    blocks = _parse_blocks(body)
    blk_names = list(blocks.keys())[:8] if blocks else []

    lines = ["RigTrace buffer/kernel diagnostic:"]
    if failing_input is not None:
        lines.append(f"  failing_case={failing_input} | expected={expected} | actual={actual}")
    if clues:
        lines.append("  diagnosis: " + "; ".join(clues))
    if blk_names or uniq_mem:
        lines.append(f"  candidate_cfg={blk_names} | mem_ops={uniq_mem}")
    return TraceResult(
        ok=True,
        trace_text="\n".join(lines),
        status="ok",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def capture_compile_scope_trace(
    fn_header: str,
    body: str,
    diagnostic: dict[str, Any] | None,
) -> TraceResult:
    """Compact SSA scope + valid-opcode diagnostic trace for compile failures (`<0.2 ms`)."""
    t0 = time.perf_counter()
    if not diagnostic:
        return TraceResult(ok=False, status="unsupported", elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    from rigai.constrained_decode import RIGC_VALUE_OPS_BY_RET_TYPE, _analyze_completed_lines
    from rigai.rig_wire import parse_fn_header_sig

    try:
        sig = parse_fn_header_sig(fn_header)
    except Exception:
        return TraceResult(ok=False, status="unsupported", elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    body_lines = body.strip("\n").splitlines()
    # Best-effort locate error line inside body (either direct body-relative or matched via diagnostic token)
    err_kind = str(diagnostic.get("err", ""))
    got_tok = str(diagnostic.get("got") or "")
    target_idx = len(body_lines) - 1
    if got_tok:
        for idx, ln in enumerate(body_lines):
            if got_tok in ln:
                target_idx = idx
                break

    prefix_body = "\n".join(body_lines[: max(0, target_idx)])
    ctx = _analyze_completed_lines(prefix_body, dict(sig.params))
    scope_items = [f"{k}:{v}" for k, v in list(ctx.current_dom_vars.items())[:14]]
    lines = [f"RigTrace compile scope (block `{ctx.current_block}`):"]
    lines.append("  in-scope dominating SSA vars: " + ", ".join(scope_items))
    if 0 <= target_idx < len(body_lines):
        bad_ln = body_lines[target_idx].strip()
        lines.append(f"  offending line: {bad_ln}")
        am = _ASSIGN_RE.match(bad_ln)
        if am and err_kind in ("syntax", "bad_op_type", "unknown_op", "type_mismatch"):
            lhs_ty = am.group(2)
            ops = sorted(RIGC_VALUE_OPS_BY_RET_TYPE.get(lhs_ty, ()))
            if ops:
                lines.append(f"  valid `{lhs_ty}` ops include: {', '.join(ops[:18])}")
    return TraceResult(
        ok=True,
        trace_text="\n".join(lines),
        status="ok",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
