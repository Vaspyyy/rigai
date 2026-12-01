"""Composable independent native-ELF and SPIR-V/cpu_dispatch oracle runners for eval_dev_v3 and SEALED eval_holdout_v3."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Callable

from rigai.oracles import (
    ORACLE_REGISTRY,
    OracleFunc,
    OracleResult,
    _WRITE_BUF_BLOCKS,
    _make_i64_table_driver,
    _make_single_i64_exitcode_driver,
    _run_exitcode_driver,
    _run_raw_i64_driver,
)
from rigai.oracles_v2 import _run_raw_bytes_driver


def _to_i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _to_i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _fmt_f32(v: float) -> str:
    s = f"{float(v):.8g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _fmt_f64(v: float) -> str:
    s = f"{float(v):.15g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _close_float(actual: float, expected: float, tol: float) -> bool:
    if math.isnan(actual) or math.isinf(actual):
        return False
    return abs(actual - expected) <= tol * max(1.0, abs(expected))


# ---------------------------------------------------------------------------
# 1. Scalar i64 / bool oracle
# ---------------------------------------------------------------------------

def make_scalar_i64_oracle(
    check_name: str,
    fn_name: str,
    n_args: int,
    ret_type: str,  # "i64" | "bool"
    cases: list[tuple[int, ...]],
    ref_fn: Callable[..., int | bool],
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        if ret_type == "i64":
            driver = _make_i64_table_driver(fname, fn_name, n_args, cases)
        else:
            # bool return -> zext.i64
            n_cases = len(cases)
            out_bytes = n_cases * 8
            flat = ", ".join(str(_to_i64(v)) for row in cases for v in row)
            loads = []
            args = []
            for a in range(n_args):
                loads.append(f"  %p{a}: ptr = ptradd.ptr %row, {a * 8}:i64")
                loads.append(f"  %a{a}: i64 = load.i64 %p{a}")
                args.append(f"%a{a}")
            driver = f"""import "{fname}"

data CASES: i64 [ {flat} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data CASES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %roff: i64 = mul.i64 %i, {n_args * 8}:i64
  %row: ptr = ptradd.ptr %tbl, %roff
{chr(10).join(loads)}
  %rb: bool = call {fn_name}({", ".join(args)})
  %res: i64 = zext.i64 %rb
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n_cases}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        values, err, elapsed_ms = _run_raw_i64_driver(
            check_name, driver, len(cases), rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert values is not None
        for idx, row in enumerate(cases):
            exp = ref_fn(*row)
            if ret_type == "bool":
                exp_i = 1 if exp else 0
                got_i = 1 if values[idx] else 0
                if got_i != exp_i:
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, len(cases),
                        f"{fn_name}{row} returned {got_i}:bool, expected {exp_i}:bool",
                        "oracle_mismatch", {"args": list(row)}, exp_i, got_i,
                    )
            else:
                exp_i = _to_i64(int(exp))
                if values[idx] != exp_i:
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, len(cases),
                        f"{fn_name}{row} returned {values[idx]}, expected {exp_i}",
                        "oracle_mismatch", {"args": list(row)}, exp_i, values[idx],
                    )
        return OracleResult(check_name, True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        if failing.failure_kind == "oracle_mismatch" and 1 <= failing.cases_checked <= len(cases):
            row = cases[failing.cases_checked - 1]
            exp = ref_fn(*row)
            exp_i = (1 if exp else 0) if ret_type == "bool" else _to_i64(int(exp))
            drv = _make_single_i64_exitcode_driver(
                fname, fn_name, tuple(int(v) for v in row), exp_i, ret_bool=(ret_type == "bool")
            )
            return _run_exitcode_driver(drv, rigc_bin, patched, fname, timeout_s)
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 2. Scalar i32 / mixed int oracle
# ---------------------------------------------------------------------------

def make_scalar_i32_oracle(
    check_name: str,
    fn_name: str,
    param_types: tuple[str, ...],  # elements in ("i32", "i64")
    ret_type: str,  # "i32" | "i64" | "bool"
    cases: list[tuple[int, ...]],
    ref_fn: Callable[..., int | bool],
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        n_cases = len(cases)
        n_args = len(param_types)
        out_bytes = n_cases * 8
        flat = ", ".join(str(_to_i64(v)) for row in cases for v in row)
        loads = []
        args = []
        for a, pt in enumerate(param_types):
            loads.append(f"  %p{a}: ptr = ptradd.ptr %row, {a * 8}:i64")
            loads.append(f"  %raw{a}: i64 = load.i64 %p{a}")
            if pt == "i32":
                loads.append(f"  %a{a}: i32 = trunc.i32 %raw{a}")
            else:
                loads.append(f"  %a{a}: i64 = add.i64 %raw{a}, 0:i64")
            args.append(f"%a{a}")
        if ret_type == "i32":
            call_lines = f"  %r32: i32 = call {fn_name}({', '.join(args)})\n  %res: i64 = sext.i64 %r32"
        elif ret_type == "bool":
            call_lines = f"  %rb: bool = call {fn_name}({', '.join(args)})\n  %res: i64 = zext.i64 %rb"
        else:
            call_lines = f"  %res: i64 = call {fn_name}({', '.join(args)})"
        driver = f"""import "{fname}"

data CASES: i64 [ {flat} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data CASES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %roff: i64 = mul.i64 %i, {n_args * 8}:i64
  %row: ptr = ptradd.ptr %tbl, %roff
{chr(10).join(loads)}
{call_lines}
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n_cases}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        values, err, elapsed_ms = _run_raw_i64_driver(
            check_name, driver, n_cases, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert values is not None
        for idx, row in enumerate(cases):
            exp = ref_fn(*row)
            if ret_type == "i32":
                exp_i = _to_i32(int(exp))
            elif ret_type == "bool":
                exp_i = 1 if exp else 0
            else:
                exp_i = _to_i64(int(exp))
            if values[idx] != exp_i:
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, n_cases,
                    f"{fn_name}{row} returned {values[idx]}, expected {exp_i}",
                    "oracle_mismatch", {"args": list(row)}, exp_i, values[idx],
                )
        return OracleResult(check_name, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} matched")

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        if failing.failure_kind == "oracle_mismatch" and 1 <= failing.cases_checked <= len(cases):
            row = cases[failing.cases_checked - 1]
            arg_lits = [
                f"{_to_i32(int(v))}:i32" if pt == "i32" else f"{_to_i64(int(v))}:i64"
                for v, pt in zip(row, param_types)
            ]
            exp = ref_fn(*row)
            if ret_type == "i32":
                exp_i = _to_i32(int(exp))
                call_block = (
                    f"  %r32: i32 = call {fn_name}({', '.join(arg_lits)})\n"
                    f"  %res: i64 = sext.i64 %r32\n"
                    f"  %ok: bool = eq.i64 %res, {exp_i}:i64"
                )
            elif ret_type == "bool":
                exp_i = 1 if exp else 0
                call_block = (
                    f"  %rb: bool = call {fn_name}({', '.join(arg_lits)})\n"
                    f"  %res: i64 = zext.i64 %rb\n"
                    f"  %ok: bool = eq.i64 %res, {exp_i}:i64"
                )
            else:
                exp_i = _to_i64(int(exp))
                call_block = (
                    f"  %res: i64 = call {fn_name}({', '.join(arg_lits)})\n"
                    f"  %ok: bool = eq.i64 %res, {exp_i}:i64"
                )
            drv = f"""import "{fname}"

fn main() -> i64 {{
entry:
{call_block}
  br %ok, pass, fail
pass:
  ret 0:i64
fail:
  ret 1:i64
}}
"""
            return _run_exitcode_driver(drv, rigc_bin, patched, fname, timeout_s)
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 3. Scalar f32 / f64 oracle
# ---------------------------------------------------------------------------

def make_scalar_float_oracle(
    check_name: str,
    fn_name: str,
    param_types: tuple[str, ...],  # elements in ("f32", "f64", "i64", "i32")
    ret_type: str,  # "f32" | "f64" | "i64" | "bool"
    cases: list[tuple[Any, ...]],
    ref_fn: Callable[..., Any],
    tol: float = 1e-4,
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        n_cases = len(cases)
        ret_size = 4 if ret_type == "f32" else 8
        out_bytes = n_cases * ret_size
        call_lines = []
        for ci, row in enumerate(cases):
            arg_lits = []
            for v, pt in zip(row, param_types):
                if pt == "f32":
                    arg_lits.append(f"{_fmt_f32(v)}:f32")
                elif pt == "f64":
                    arg_lits.append(f"{_fmt_f64(v)}:f64")
                elif pt == "i32":
                    arg_lits.append(f"{_to_i32(int(v))}:i32")
                else:
                    arg_lits.append(f"{_to_i64(int(v))}:i64")
            off = ci * ret_size
            call_lines.append(f"  %p{ci}: ptr = ptradd.ptr %buf, {off}:i64")
            if ret_type == "f32":
                call_lines.append(f"  %r{ci}: f32 = call {fn_name}({', '.join(arg_lits)})")
                call_lines.append(f"  store.f32 %p{ci}, %r{ci}")
            elif ret_type == "f64":
                call_lines.append(f"  %r{ci}: f64 = call {fn_name}({', '.join(arg_lits)})")
                call_lines.append(f"  store.f64 %p{ci}, %r{ci}")
            elif ret_type == "bool":
                call_lines.append(f"  %rb{ci}: bool = call {fn_name}({', '.join(arg_lits)})")
                call_lines.append(f"  %r{ci}: i64 = zext.i64 %rb{ci}")
                call_lines.append(f"  store.i64 %p{ci}, %r{ci}")
            else:
                call_lines.append(f"  %r{ci}: i64 = call {fn_name}({', '.join(arg_lits)})")
                call_lines.append(f"  store.i64 %p{ci}, %r{ci}")
        driver = f"""import "{fname}"

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(call_lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        fmt = f"<{n_cases}f" if ret_type == "f32" else (f"<{n_cases}d" if ret_type == "f64" else f"<{n_cases}q")
        vals = struct.unpack(fmt, raw)
        for idx, row in enumerate(cases):
            exp = ref_fn(*row)
            if ret_type in ("f32", "f64"):
                if not _close_float(float(vals[idx]), float(exp), tol):
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, n_cases,
                        f"{fn_name}{row} returned {vals[idx]:.6g}, expected {float(exp):.6g}",
                        "oracle_mismatch", {"args": list(row)}, float(exp), float(vals[idx]),
                    )
            else:
                exp_i = (1 if exp else 0) if ret_type == "bool" else _to_i64(int(exp))
                if int(vals[idx]) != exp_i:
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, n_cases,
                        f"{fn_name}{row} returned {vals[idx]}, expected {exp_i}",
                        "oracle_mismatch", {"args": list(row)}, exp_i, int(vals[idx]),
                    )
        return OracleResult(check_name, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        if failing.failure_kind == "oracle_mismatch" and 1 <= failing.cases_checked <= len(cases):
            idx = failing.cases_checked - 1
            sub = _s1_cache.get(idx)
            if sub is None:
                sub = make_scalar_float_oracle(
                    f"{check_name}-s1-{idx}", fn_name, param_types, ret_type, [cases[idx]], ref_fn, tol=tol
                )
                _s1_cache[idx] = sub
            return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 4. f32x4 SIMD vector oracle
# ---------------------------------------------------------------------------

def make_f32x4_oracle(
    check_name: str,
    fn_name: str,
    param_types: tuple[str, ...],  # elements in ("f32x4", "f32")
    ret_type: str,  # "f32" | "f32x4"
    cases: list[tuple[Any, ...]],
    ref_fn: Callable[..., Any],
    tol: float = 1e-4,
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        n_cases = len(cases)
        ret_floats = 4 if ret_type == "f32x4" else 1
        out_bytes = n_cases * ret_floats * 4

        data_vals: list[float] = []
        body_lines: list[str] = []
        for ci, row in enumerate(cases):
            call_args = []
            for ai, (val, pt) in enumerate(zip(row, param_types)):
                if pt == "f32x4":
                    byte_off = len(data_vals) * 4
                    data_vals.extend(float(x) for x in val)
                    body_lines.append(f"  %vp{ci}_{ai}: ptr = ptradd.ptr %vtbl, {byte_off}:i64")
                    body_lines.append(f"  %va{ci}_{ai}: f32x4 = loadu.f32x4 %vp{ci}_{ai}")
                    call_args.append(f"%va{ci}_{ai}")
                else:
                    call_args.append(f"{_fmt_f32(val)}:f32")
            ooff = ci * ret_floats * 4
            body_lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ooff}:i64")
            if ret_type == "f32x4":
                body_lines.append(f"  %r{ci}: f32x4 = call {fn_name}({', '.join(call_args)})")
                body_lines.append(f"  storeu.f32x4 %op{ci}, %r{ci}")
            else:
                body_lines.append(f"  %r{ci}: f32 = call {fn_name}({', '.join(call_args)})")
                body_lines.append(f"  store.f32 %op{ci}, %r{ci}")

        flat = ", ".join(_fmt_f32(x) for x in (data_vals if data_vals else [0.0]))
        driver = f"""import "{fname}"

data VECS: f32 [ {flat} ]

fn main() -> i64 {{
entry:
  %vtbl: ptr = data VECS
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(body_lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{n_cases * ret_floats}f", raw)
        for idx, row in enumerate(cases):
            exp = ref_fn(*row)
            if ret_type == "f32x4":
                got = vals[idx * 4 : (idx + 1) * 4]
                for lane in range(4):
                    if not _close_float(got[lane], float(exp[lane]), tol):
                        return OracleResult(
                            check_name, False, elapsed_ms, idx + 1, n_cases,
                            f"{fn_name} case {idx} lane {lane}: got {got[lane]:.6g}, expected {float(exp[lane]):.6g}",
                            "oracle_mismatch", {"case": idx, "lane": lane}, list(exp), list(got),
                        )
            else:
                if not _close_float(vals[idx], float(exp), tol):
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, n_cases,
                        f"{fn_name} case {idx}: got {vals[idx]:.6g}, expected {float(exp):.6g}",
                        "oracle_mismatch", {"case": idx}, float(exp), float(vals[idx]),
                    )
        return OracleResult(check_name, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("case"), int):
            idx = inp["case"]
            if 0 <= idx < len(cases):
                sub = _s1_cache.get(idx)
                if sub is None:
                    sub = make_f32x4_oracle(
                        f"{check_name}-s1-{idx}", fn_name, param_types, ret_type, [cases[idx]], ref_fn, tol=tol
                    )
                    _s1_cache[idx] = sub
                return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 5. f32x8 / f32 buffer SIMD oracle
# ---------------------------------------------------------------------------

def make_f32_buf_oracle(
    check_name: str,
    fn_name: str,
    sig_kind: str,  # "inplace_f32" (ptr, i64, ...f32) | "dst_src_n" (ptr, ptr, i64, ...f32) | "reduce_f32" (ptr, i64) -> f32 | "dot_f32" (ptr, ptr, i64) -> f32
    test_cases: list[dict[str, Any]],
    ref_fn: Callable[[dict[str, Any]], Any],
    tol: float = 1e-4,
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        SENTINEL = -777.25
        if sig_kind in ("reduce_f32", "dot_f32"):
            n_cases = len(test_cases)
            out_bytes = n_cases * 4
            datas = []
            lines = []
            # Flank read-only input buffers with 8 leading & 8 trailing non-zero poison floats
            # (32 bytes = 32B aligned) so off-by-one under-reads (`i=-1`) and over-reads (`i<=n`)
            # immediately corrupt the scalar reduction/dot product (caught by §8.1 RigMutant).
            poison = [113.5, -227.25, 331.5, -443.25, 557.5, -661.25, 773.5, -887.25]
            for ci, tc in enumerate(test_cases):
                arr_a = tc["a"]
                n = tc.get("n", len(arr_a))
                padded_a = poison + (list(arr_a) if arr_a else [0.0]) + poison
                datas.append(f"data A{ci}: f32 [ {', '.join(_fmt_f32(x) for x in padded_a)} ]")
                lines.append(f"  %ra{ci}: ptr = data A{ci}")
                lines.append(f"  %pa{ci}: ptr = ptradd.ptr %ra{ci}, 32:i64")
                if sig_kind == "dot_f32":
                    arr_b = tc["b"]
                    padded_b = poison + (list(arr_b) if arr_b else [0.0]) + poison
                    datas.append(f"data B{ci}: f32 [ {', '.join(_fmt_f32(x) for x in padded_b)} ]")
                    lines.append(f"  %rb{ci}: ptr = data B{ci}")
                    lines.append(f"  %pb{ci}: ptr = ptradd.ptr %rb{ci}, 32:i64")
                    lines.append(f"  %r{ci}: f32 = call {fn_name}(%pa{ci}, %pb{ci}, {n}:i64)")
                else:
                    extra = [f"{_fmt_f32(x)}:f32" for x in tc.get("extra_f32", ())]
                    arg_s = ", ".join([f"%pa{ci}", f"{n}:i64"] + extra)
                    lines.append(f"  %r{ci}: f32 = call {fn_name}({arg_s})")
                lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ci * 4}:i64")
                lines.append(f"  store.f32 %op{ci}, %r{ci}")
            driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
            raw, err, elapsed_ms = _run_raw_bytes_driver(
                check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
            )
            if err is not None:
                return err
            assert raw is not None
            vals = struct.unpack(f"<{n_cases}f", raw)
            for idx, tc in enumerate(test_cases):
                exp = float(ref_fn(tc))
                if not _close_float(vals[idx], exp, tol):
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, n_cases,
                        f"{fn_name} case {idx}: got {vals[idx]:.6g}, expected {exp:.6g}",
                        "oracle_mismatch", {"case": idx, "n": tc.get("n")}, exp, float(vals[idx]),
                    )
            return OracleResult(check_name, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} matched")

        # Buffer-writing modes ("inplace_f32" | "dst_src_n" | "dst_a_b_n")
        total_out = sum(len(tc["a"]) + 16 for tc in test_cases)  # 8 sentinel floats before & after
        out_bytes = total_out * 4
        datas = []
        lines = []
        cursor = 0
        expected_all: list[float] = []
        for ci, tc in enumerate(test_cases):
            arr_a = tc["a"]
            n = tc.get("n", len(arr_a))
            m = len(arr_a)
            # Align working slice to 32 bytes (8 floats) so both aligned load.f32x8 and loadu.f32x8 work!
            # Slot layout in %buf: [8 sentinels][m elements][8 sentinels] -> m+16 floats
            # (alloca is 64B aligned; make m a multiple of 8 for SIMD buffers, or keep cursor 32B aligned)
            pad_after = (8 - (m % 8)) % 8
            slot_floats = 8 + m + pad_after + 8
            # Store 8 leading sentinels + elements + trailing sentinels
            datas.append(f"data IN{ci}: f32 [ {', '.join(_fmt_f32(x) for x in (arr_a or [0.0]))} ]")
            if sig_kind == "dst_a_b_n":
                arr_b = tc["b"]
                datas.append(f"data INB{ci}: f32 [ {', '.join(_fmt_f32(x) for x in (arr_b or [0.0]))} ]")
            expected_body = list(ref_fn(tc))
            expected_all.extend([SENTINEL] * 8 + expected_body + [SENTINEL] * (pad_after + 8))
            base_off = cursor * 4
            lines.append(f"  %base{ci}: ptr = ptradd.ptr %buf, {base_off}:i64")
            lines.append(f"  %work{ci}: ptr = ptradd.ptr %base{ci}, 32:i64")
            # Fill entire slot with SENTINEL
            for s in range(slot_floats):
                lines.append(f"  %sp{ci}_{s}: ptr = ptradd.ptr %base{ci}, {s * 4}:i64")
                lines.append(f"  store.f32 %sp{ci}_{s}, {_fmt_f32(SENTINEL)}:f32")
            extra = [f"{_fmt_f32(x)}:f32" for x in tc.get("extra_f32", ())]
            if sig_kind == "inplace_f32":
                lines.append(f"  %src{ci}: ptr = data IN{ci}")
                for j in range(m):
                    lines.append(f"  %cp{ci}_{j}: ptr = ptradd.ptr %src{ci}, {j * 4}:i64")
                    lines.append(f"  %cv{ci}_{j}: f32 = load.f32 %cp{ci}_{j}")
                    lines.append(f"  %dp{ci}_{j}: ptr = ptradd.ptr %work{ci}, {j * 4}:i64")
                    lines.append(f"  store.f32 %dp{ci}_{j}, %cv{ci}_{j}")
                args_s = ", ".join([f"%work{ci}", f"{n}:i64"] + extra)
                lines.append(f"  call {fn_name}({args_s})")
            elif sig_kind == "dst_src_n":
                lines.append(f"  %src{ci}: ptr = data IN{ci}")
                args_s = ", ".join([f"%work{ci}", f"%src{ci}", f"{n}:i64"] + extra)
                lines.append(f"  call {fn_name}({args_s})")
            elif sig_kind == "dst_a_b_n":
                lines.append(f"  %srca{ci}: ptr = data IN{ci}")
                lines.append(f"  %srcb{ci}: ptr = data INB{ci}")
                args_s = ", ".join([f"%work{ci}", f"%srca{ci}", f"%srcb{ci}", f"{n}:i64"] + extra)
                lines.append(f"  call {fn_name}({args_s})")
            cursor += slot_floats

        out_bytes = cursor * 4
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{cursor}f", raw)
        for idx, (got, exp) in enumerate(zip(vals, expected_all)):
            if not _close_float(got, exp, tol):
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"{fn_name} output slot {idx}: got {got:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(test_cases)} buffer cases + sentinels matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _slot_to_case(slot: int) -> int | None:
        cur = 0
        for ci, tc in enumerate(test_cases):
            m = len(tc["a"])
            pad_after = (8 - (m % 8)) % 8
            span = 8 + m + pad_after + 8
            if cur <= slot < cur + span:
                return ci
            cur += span
        return None

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict):
            ci: int | None = None
            if isinstance(inp.get("case"), int):
                ci = inp["case"]
            elif isinstance(inp.get("slot"), int):
                ci = _slot_to_case(inp["slot"])
            if ci is not None and 0 <= ci < len(test_cases):
                sub = _s1_cache.get(ci)
                if sub is None:
                    sub = make_f32_buf_oracle(
                        f"{check_name}-s1-{ci}", fn_name, sig_kind, [test_cases[ci]], ref_fn, tol=tol
                    )
                    _s1_cache[ci] = sub
                return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 6. i64 array scan / mutation / two-buffer oracles
# ---------------------------------------------------------------------------

def make_i64_arr_scan_oracle(
    check_name: str,
    fn_name: str,
    ret_type: str,  # "i64" | "bool"
    test_cases: list[dict[str, Any]],  # {"a": [...], "n": int, "extra": (...)}
    ref_fn: Callable[[dict[str, Any]], int | bool],
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        n_cases = len(test_cases)
        out_bytes = n_cases * 8
        datas = []
        lines = []
        for ci, tc in enumerate(test_cases):
            arr = tc["a"]
            n = tc.get("n", len(arr))
            datas.append(f"data A{ci}: i64 [ {', '.join(str(_to_i64(x)) for x in (arr or [0]))} ]")
            lines.append(f"  %pa{ci}: ptr = data A{ci}")
            extra_s = [f"{_to_i64(x)}:i64" for x in tc.get("extra", ())]
            args_s = ", ".join([f"%pa{ci}", f"{n}:i64"] + extra_s)
            if ret_type == "bool":
                lines.append(f"  %rb{ci}: bool = call {fn_name}({args_s})")
                lines.append(f"  %r{ci}: i64 = zext.i64 %rb{ci}")
            else:
                lines.append(f"  %r{ci}: i64 = call {fn_name}({args_s})")
            lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ci * 8}:i64")
            lines.append(f"  store.i64 %op{ci}, %r{ci}")
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        values, err, elapsed_ms = _run_raw_i64_driver(
            check_name, driver, n_cases, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert values is not None
        for idx, tc in enumerate(test_cases):
            exp = ref_fn(tc)
            exp_i = (1 if exp else 0) if ret_type == "bool" else _to_i64(int(exp))
            if values[idx] != exp_i:
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, n_cases,
                    f"{fn_name} case {idx} (a={tc['a'][:6]}, n={tc.get('n')}, extra={tc.get('extra', ())}) returned {values[idx]}, expected {exp_i}",
                    "oracle_mismatch", {"case": idx, "n": tc.get("n"), "extra": list(tc.get("extra", ()))}, exp_i, values[idx],
                )
        return OracleResult(check_name, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("case"), int):
            ci = inp["case"]
            if 0 <= ci < len(test_cases):
                sub = _s1_cache.get(ci)
                if sub is None:
                    sub = make_i64_arr_scan_oracle(
                        f"{check_name}-s1-{ci}", fn_name, ret_type, [test_cases[ci]], ref_fn
                    )
                    _s1_cache[ci] = sub
                return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def make_i64_arr_mut_oracle(
    check_name: str,
    fn_name: str,
    ret_type: str,  # "void" | "i64"
    test_cases: list[dict[str, Any]],  # {"a": [...], "n": int, "extra": (...)}
    ref_fn: Callable[[dict[str, Any]], tuple[int | None, list[int]]],
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        SENT = 987654321
        datas = []
        lines = []
        expected_all: list[int] = []
        cursor = 0
        for ci, tc in enumerate(test_cases):
            arr = tc["a"]
            n = tc.get("n", len(arr))
            m = len(arr)
            exp_ret, exp_arr = ref_fn(tc)
            # Layout in %buf: [ret_slot (if i64), SENT, m elems, SENT]
            has_ret = ret_type == "i64"
            datas.append(f"data IN{ci}: i64 [ {', '.join(str(_to_i64(x)) for x in (arr or [0]))} ]")
            if has_ret:
                ret_off = cursor * 8
                cursor += 1
                expected_all.append(_to_i64(int(exp_ret or 0)))
            sent0_off = cursor * 8
            work_off = (cursor + 1) * 8
            sent1_off = (cursor + 1 + m) * 8
            lines.append(f"  %s0_{ci}: ptr = ptradd.ptr %buf, {sent0_off}:i64")
            lines.append(f"  store.i64 %s0_{ci}, {SENT}:i64")
            lines.append(f"  %s1_{ci}: ptr = ptradd.ptr %buf, {sent1_off}:i64")
            lines.append(f"  store.i64 %s1_{ci}, {SENT}:i64")
            lines.append(f"  %w_{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %src_{ci}: ptr = data IN{ci}")
            for j in range(m):
                lines.append(f"  %sp_{ci}_{j}: ptr = ptradd.ptr %src_{ci}, {j * 8}:i64")
                lines.append(f"  %sv_{ci}_{j}: i64 = load.i64 %sp_{ci}_{j}")
                lines.append(f"  %dp_{ci}_{j}: ptr = ptradd.ptr %w_{ci}, {j * 8}:i64")
                lines.append(f"  store.i64 %dp_{ci}_{j}, %sv_{ci}_{j}")
            extra_s = [f"{_to_i64(x)}:i64" for x in tc.get("extra", ())]
            args_s = ", ".join([f"%w_{ci}", f"{n}:i64"] + extra_s)
            if has_ret:
                lines.append(f"  %ret_{ci}: i64 = call {fn_name}({args_s})")
                lines.append(f"  %rp_{ci}: ptr = ptradd.ptr %buf, {ret_off}:i64")
                lines.append(f"  store.i64 %rp_{ci}, %ret_{ci}")
            else:
                lines.append(f"  call {fn_name}({args_s})")
            expected_all.extend([SENT] + [_to_i64(x) for x in exp_arr] + [SENT])
            cursor += m + 2

        out_bytes = cursor * 8
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        values, err, elapsed_ms = _run_raw_i64_driver(
            check_name, driver, cursor, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert values is not None
        for idx, (got, exp) in enumerate(zip(values, expected_all)):
            if got != exp:
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"{fn_name} output slot {idx} was {got}, expected {exp}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(test_cases)} mutation cases + sentinels matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _slot_to_case(slot: int) -> int | None:
        cur = 0
        has_ret = ret_type == "i64"
        for ci, tc in enumerate(test_cases):
            span = (1 if has_ret else 0) + len(tc["a"]) + 2
            if cur <= slot < cur + span:
                return ci
            cur += span
        return None

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            ci = _slot_to_case(inp["slot"])
            if ci is not None and 0 <= ci < len(test_cases):
                sub = _s1_cache.get(ci)
                if sub is None:
                    sub = make_i64_arr_mut_oracle(
                        f"{check_name}-s1-{ci}", fn_name, ret_type, [test_cases[ci]], ref_fn
                    )
                    _s1_cache[ci] = sub
                return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def make_i64_2buf_oracle(
    check_name: str,
    fn_name: str,
    mode: str,  # "a_b_n_ret" | "dst_src_n_void" | "dst_src_n_ret" | "dst_a_b_n_void"
    ret_type: str,  # "i64" | "bool" | "void"
    test_cases: list[dict[str, Any]],
    ref_fn: Callable[[dict[str, Any]], Any],
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        SENT = 765432109
        datas = []
        lines = []
        expected_all: list[int] = []
        cursor = 0
        if mode == "a_b_n_ret":
            for ci, tc in enumerate(test_cases):
                a, b = tc["a"], tc["b"]
                n = tc.get("n", len(a))
                datas.append(f"data A{ci}: i64 [ {', '.join(str(_to_i64(x)) for x in (a or [0]))} ]")
                datas.append(f"data B{ci}: i64 [ {', '.join(str(_to_i64(x)) for x in (b or [0]))} ]")
                lines.append(f"  %pa{ci}: ptr = data A{ci}")
                lines.append(f"  %pb{ci}: ptr = data B{ci}")
                extra_s = [f"{_to_i64(x)}:i64" for x in tc.get("extra", ())]
                args_s = ", ".join([f"%pa{ci}", f"%pb{ci}", f"{n}:i64"] + extra_s)
                if ret_type == "bool":
                    lines.append(f"  %rb{ci}: bool = call {fn_name}({args_s})")
                    lines.append(f"  %r{ci}: i64 = zext.i64 %rb{ci}")
                else:
                    lines.append(f"  %r{ci}: i64 = call {fn_name}({args_s})")
                lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ci * 8}:i64")
                lines.append(f"  store.i64 %op{ci}, %r{ci}")
                exp = ref_fn(tc)
                expected_all.append((1 if exp else 0) if ret_type == "bool" else _to_i64(int(exp)))
            cursor = len(test_cases)
        else:
            for ci, tc in enumerate(test_cases):
                a = tc["a"]
                n = tc.get("n", len(a))
                dst_len = tc.get("dst_len", len(a))
                datas.append(f"data A{ci}: i64 [ {', '.join(str(_to_i64(x)) for x in (a or [0]))} ]")
                if mode == "dst_a_b_n_void":
                    b = tc["b"]
                    datas.append(f"data B{ci}: i64 [ {', '.join(str(_to_i64(x)) for x in (b or [0]))} ]")
                res = ref_fn(tc)
                if mode == "dst_src_n_ret":
                    exp_ret, exp_dst = res
                    ret_off = cursor * 8
                    cursor += 1
                    expected_all.append(_to_i64(int(exp_ret)))
                else:
                    exp_dst = res
                # [SENT, dst_len slots initialized to SENT, SENT]
                base_off = cursor * 8
                work_off = (cursor + 1) * 8
                for s in range(dst_len + 2):
                    lines.append(f"  %st{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s * 8}:i64")
                    lines.append(f"  store.i64 %st{ci}_{s}, {SENT}:i64")
                lines.append(f"  %d_{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
                lines.append(f"  %pa_{ci}: ptr = data A{ci}")
                extra_s = [f"{_to_i64(x)}:i64" for x in tc.get("extra", ())]
                if mode == "dst_a_b_n_void":
                    lines.append(f"  %pb_{ci}: ptr = data B{ci}")
                    args_s = ", ".join([f"%d_{ci}", f"%pa_{ci}", f"%pb_{ci}", f"{n}:i64"] + extra_s)
                    lines.append(f"  call {fn_name}({args_s})")
                elif mode == "dst_src_n_ret":
                    args_s = ", ".join([f"%d_{ci}", f"%pa_{ci}", f"{n}:i64"] + extra_s)
                    lines.append(f"  %r_{ci}: i64 = call {fn_name}({args_s})")
                    lines.append(f"  %rp_{ci}: ptr = ptradd.ptr %buf, {ret_off}:i64")
                    lines.append(f"  store.i64 %rp_{ci}, %r_{ci}")
                else:
                    args_s = ", ".join([f"%d_{ci}", f"%pa_{ci}", f"{n}:i64"] + extra_s)
                    lines.append(f"  call {fn_name}({args_s})")
                # Pad exp_dst with SENT up to dst_len
                padded = [_to_i64(x) for x in exp_dst] + [SENT] * (dst_len - len(exp_dst))
                expected_all.extend([SENT] + padded + [SENT])
                cursor += dst_len + 2

        out_bytes = cursor * 8
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        values, err, elapsed_ms = _run_raw_i64_driver(
            check_name, driver, cursor, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert values is not None
        for idx, (got, exp) in enumerate(zip(values, expected_all)):
            if got != exp:
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"{fn_name} slot {idx} was {got}, expected {exp}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(test_cases)} cases matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _slot_to_case(slot: int) -> int | None:
        if mode == "a_b_n_ret":
            return slot if 0 <= slot < len(test_cases) else None
        cur = 0
        has_ret = mode == "dst_src_n_ret"
        for ci, tc in enumerate(test_cases):
            dst_len = tc.get("dst_len", len(tc["a"]))
            span = (1 if has_ret else 0) + dst_len + 2
            if cur <= slot < cur + span:
                return ci
            cur += span
        return None

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            ci = _slot_to_case(inp["slot"])
            if ci is not None and 0 <= ci < len(test_cases):
                sub = _s1_cache.get(ci)
                if sub is None:
                    sub = make_i64_2buf_oracle(
                        f"{check_name}-s1-{ci}", fn_name, mode, ret_type, [test_cases[ci]], ref_fn
                    )
                    _s1_cache[ci] = sub
                return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 7. Byte / C-string oracle (for std/str.rig, std/mem.rig, byte loops)
# ---------------------------------------------------------------------------

def make_bytes_oracle(
    check_name: str,
    fn_name: str,
    mode: str,  # "cstr_ret" | "cstr_cstr_ret" | "slice_ret" | "slice2_ret" | "inplace_bytes"
    ret_type: str,  # "i64" | "bool" | "void"
    test_cases: list[dict[str, Any]],
    ref_fn: Callable[[dict[str, Any]], Any],
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas = []
        lines = []
        if mode == "inplace_bytes":
            SENT = 0xAA
            expected_bytes_list: list[int] = []
            cursor = 0
            for ci, tc in enumerate(test_cases):
                raw_in = tc["s"]
                if isinstance(raw_in, str):
                    raw_in = raw_in.encode("ascii")
                n = tc.get("n", len(raw_in))
                m = len(raw_in)
                datas.append(f"data BS{ci}: u8 [ {', '.join(str(b) for b in (list(raw_in) + [0]))} ]")
                base_off = cursor
                work_off = cursor + 1
                lines.append(f"  %sb0_{ci}: ptr = ptradd.ptr %buf, {base_off}:i64")
                lines.append(f"  store8.i64 %sb0_{ci}, {SENT}:i64")
                lines.append(f"  %sb1_{ci}: ptr = ptradd.ptr %buf, {base_off + m + 1}:i64")
                lines.append(f"  store8.i64 %sb1_{ci}, {SENT}:i64")
                lines.append(f"  %w_{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
                lines.append(f"  %src_{ci}: ptr = data BS{ci}")
                for j in range(m):
                    lines.append(f"  %sp_{ci}_{j}: ptr = ptradd.ptr %src_{ci}, {j}:i64")
                    lines.append(f"  %sv_{ci}_{j}: i64 = load8.i64 %sp_{ci}_{j}")
                    lines.append(f"  %dp_{ci}_{j}: ptr = ptradd.ptr %w_{ci}, {j}:i64")
                    lines.append(f"  store8.i64 %dp_{ci}_{j}, %sv_{ci}_{j}")
                extra_s = [f"{_to_i64(x)}:i64" for x in tc.get("extra", ())]
                args_s = ", ".join([f"%w_{ci}", f"{n}:i64"] + extra_s)
                lines.append(f"  call {fn_name}({args_s})")
                exp_b = ref_fn(tc)
                if isinstance(exp_b, str):
                    exp_b = exp_b.encode("ascii")
                expected_bytes_list.extend([SENT] + list(exp_b) + [SENT])
                cursor += m + 2
            out_bytes = cursor
            driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
            raw, err, elapsed_ms = _run_raw_bytes_driver(
                check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
            )
            if err is not None:
                return err
            assert raw is not None
            for idx, (got, exp) in enumerate(zip(raw, expected_bytes_list)):
                if got != exp:
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, out_bytes,
                        f"{fn_name} byte {idx}: got {got}, expected {exp}",
                        "oracle_mismatch", {"byte": idx}, exp, got,
                    )
            return OracleResult(check_name, True, elapsed_ms, out_bytes, out_bytes, f"All {len(test_cases)} byte mutation cases matched")

        # Scalar return (i64 / bool)
        n_cases = len(test_cases)
        out_bytes = n_cases * 8
        for ci, tc in enumerate(test_cases):
            s1 = tc["s"]
            b1 = s1.encode("ascii") if isinstance(s1, str) else bytes(s1)
            datas.append(f"data S1_{ci}: u8 [ {', '.join(str(x) for x in list(b1) + [0])} ]")
            lines.append(f"  %p1_{ci}: ptr = data S1_{ci}")
            extra_s = [f"{_to_i64(x)}:i64" for x in tc.get("extra", ())]
            if mode == "cstr_ret":
                args_s = ", ".join([f"%p1_{ci}"] + extra_s)
            elif mode == "cstr_cstr_ret":
                s2 = tc["s2"]
                b2 = s2.encode("ascii") if isinstance(s2, str) else bytes(s2)
                datas.append(f"data S2_{ci}: u8 [ {', '.join(str(x) for x in list(b2) + [0])} ]")
                lines.append(f"  %p2_{ci}: ptr = data S2_{ci}")
                args_s = ", ".join([f"%p1_{ci}", f"%p2_{ci}"] + extra_s)
            elif mode == "slice_ret":
                n1 = tc.get("n", len(b1))
                args_s = ", ".join([f"%p1_{ci}", f"{n1}:i64"] + extra_s)
            elif mode == "slice2_ret":
                s2 = tc["s2"]
                b2 = s2.encode("ascii") if isinstance(s2, str) else bytes(s2)
                n1 = tc.get("n1", len(b1))
                n2 = tc.get("n2", len(b2))
                datas.append(f"data S2_{ci}: u8 [ {', '.join(str(x) for x in list(b2) + [0])} ]")
                lines.append(f"  %p2_{ci}: ptr = data S2_{ci}")
                args_s = ", ".join([f"%p1_{ci}", f"{n1}:i64", f"%p2_{ci}", f"{n2}:i64"] + extra_s)
            else:
                raise ValueError(mode)
            if ret_type == "bool":
                lines.append(f"  %rb{ci}: bool = call {fn_name}({args_s})")
                lines.append(f"  %r{ci}: i64 = zext.i64 %rb{ci}")
            else:
                lines.append(f"  %r{ci}: i64 = call {fn_name}({args_s})")
            lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ci * 8}:i64")
            lines.append(f"  store.i64 %op{ci}, %r{ci}")

        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        values, err, elapsed_ms = _run_raw_i64_driver(
            check_name, driver, n_cases, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert values is not None
        for idx, tc in enumerate(test_cases):
            exp = ref_fn(tc)
            exp_i = (1 if exp else 0) if ret_type == "bool" else _to_i64(int(exp))
            if values[idx] != exp_i:
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, n_cases,
                    f"{fn_name} case {idx} ({tc}) returned {values[idx]}, expected {exp_i}",
                    "oracle_mismatch", {"case": idx}, exp_i, values[idx],
                )
        return OracleResult(check_name, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} matched")

    _s1_cache: dict[int, OracleFunc] = {}

    def _byte_to_case(bidx: int) -> int | None:
        cur = 0
        for ci, tc in enumerate(test_cases):
            raw_in = tc["s"]
            m = len(raw_in.encode("ascii")) if isinstance(raw_in, str) else len(raw_in)
            span = m + 2
            if cur <= bidx < cur + span:
                return ci
            cur += span
        return None

    def _stage1(
        rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float
    ) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict):
            ci: int | None = None
            if isinstance(inp.get("case"), int):
                ci = inp["case"]
            elif isinstance(inp.get("byte"), int):
                ci = _byte_to_case(inp["byte"])
            if ci is not None and 0 <= ci < len(test_cases):
                sub = _s1_cache.get(ci)
                if sub is None:
                    sub = make_bytes_oracle(
                        f"{check_name}-s1-{ci}", fn_name, mode, ret_type, [test_cases[ci]], ref_fn
                    )
                    _s1_cache[ci] = sub
                return sub(rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ---------------------------------------------------------------------------
# 8. SPIR-V GPU kernel fn oracle (verified via rigc SPIR-V emit + cpu_dispatch)
# ---------------------------------------------------------------------------

def make_kernel_oracle(
    check_name: str,
    kernel_name: str,
    elem_type: str,  # "f32" | "i32" | "i64"
    out_n: int,
    sentinel_tail: int,
    pc_args: list[tuple[str, Any]],  # [("out_buf", None), ("in_buf", [...]), ("f32", 2.5), ("i32", 7), ("i64", 100)]
    grid: tuple[int, int, int],  # (gx, gy, gz)
    ref_out: list[Any],  # expected output values of length out_n
    init_out: list[Any] | None = None,  # optional initial contents of out_buf (length out_n)
    tol: float = 1e-4,
) -> OracleFunc:
    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        elem_size = 8 if elem_type == "i64" else 4
        total_elems = out_n + sentinel_tail
        out_bytes = total_elems * elem_size
        sent_val = -999.5 if elem_type == "f32" else -999999

        datas = []
        setup_lines = []
        # Initialize output buffer (optional init_out + sentinel tail)
        init_full = (list(init_out) if init_out is not None else [0] * out_n) + [sent_val] * sentinel_tail
        if elem_type == "f32":
            datas.append(f"data OUTINIT: f32 [ {', '.join(_fmt_f32(x) for x in init_full)} ]")
            setup_lines.append("  %oinit: ptr = data OUTINIT")
            setup_lines.append(f"""  br copy_init(0:i64)
copy_init(%ci: i64):
  %co: i64 = mul.i64 %ci, 4:i64
  %cps: ptr = ptradd.ptr %oinit, %co
  %cpd: ptr = ptradd.ptr %buf, %co
  %cv: f32 = load.f32 %cps
  store.f32 %cpd, %cv
  %ci2: i64 = add.i64 %ci, 1:i64
  %cmore: bool = lt.i64 %ci2, {total_elems}:i64
  br %cmore, copy_init(%ci2), run_k
run_k:""")
        elif elem_type == "i32":
            datas.append(f"data OUTINIT: i32 [ {', '.join(str(_to_i32(int(x))) for x in init_full)} ]")
            setup_lines.append("  %oinit: ptr = data OUTINIT")
            setup_lines.append(f"""  br copy_init(0:i64)
copy_init(%ci: i64):
  %co: i64 = mul.i64 %ci, 4:i64
  %cps: ptr = ptradd.ptr %oinit, %co
  %cpd: ptr = ptradd.ptr %buf, %co
  %cv: i32 = load.i32 %cps
  store.i32 %cpd, %cv
  %ci2: i64 = add.i64 %ci, 1:i64
  %cmore: bool = lt.i64 %ci2, {total_elems}:i64
  br %cmore, copy_init(%ci2), run_k
run_k:""")
        else:
            datas.append(f"data OUTINIT: i64 [ {', '.join(str(_to_i64(int(x))) for x in init_full)} ]")
            setup_lines.append("  %oinit: ptr = data OUTINIT")
            setup_lines.append(f"""  br copy_init(0:i64)
copy_init(%ci: i64):
  %co: i64 = mul.i64 %ci, 8:i64
  %cps: ptr = ptradd.ptr %oinit, %co
  %cpd: ptr = ptradd.ptr %buf, %co
  %cv: i64 = load.i64 %cps
  store.i64 %cpd, %cv
  %ci2: i64 = add.i64 %ci, 1:i64
  %cmore: bool = lt.i64 %ci2, {total_elems}:i64
  br %cmore, copy_init(%ci2), run_k
run_k:""")

        pc_lines = ["  %pc: ptr = alloca 128:i64"]
        in_idx = 0
        for slot_idx, (kind, val) in enumerate(pc_args):
            off = slot_idx * 8
            pc_lines.append(f"  %pc{slot_idx}: ptr = ptradd.ptr %pc, {off}:i64")
            if kind == "out_buf":
                pc_lines.append(f"  store.ptr %pc{slot_idx}, %buf")
            elif kind == "in_f32":
                datas.append(f"data KIN{in_idx}: f32 [ {', '.join(_fmt_f32(x) for x in val)} ]")
                pc_lines.append(f"  %kin{in_idx}: ptr = data KIN{in_idx}")
                pc_lines.append(f"  store.ptr %pc{slot_idx}, %kin{in_idx}")
                in_idx += 1
            elif kind == "in_i32":
                datas.append(f"data KIN{in_idx}: i32 [ {', '.join(str(_to_i32(int(x))) for x in val)} ]")
                pc_lines.append(f"  %kin{in_idx}: ptr = data KIN{in_idx}")
                pc_lines.append(f"  store.ptr %pc{slot_idx}, %kin{in_idx}")
                in_idx += 1
            elif kind == "in_i64":
                datas.append(f"data KIN{in_idx}: i64 [ {', '.join(str(_to_i64(int(x))) for x in val)} ]")
                pc_lines.append(f"  %kin{in_idx}: ptr = data KIN{in_idx}")
                pc_lines.append(f"  store.ptr %pc{slot_idx}, %kin{in_idx}")
                in_idx += 1
            elif kind == "f32":
                pc_lines.append(f"  store.f32 %pc{slot_idx}, {_fmt_f32(val)}:f32")
            elif kind == "i32":
                pc_lines.append(f"  store.i32 %pc{slot_idx}, {_to_i32(int(val))}:i32")
            elif kind == "i64":
                pc_lines.append(f"  store.i64 %pc{slot_idx}, {_to_i64(int(val))}:i64")
            else:
                raise ValueError(f"Unknown pc kind: {kind}")

        gx, gy, gz = grid
        driver = f"""import "std/kcpu.rig"
import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(setup_lines)}
{chr(10).join(pc_lines)}
  %st: i64 = cpu_dispatch {kernel_name}, %pc, {gx}:i64, {gy}:i64, {gz}:i64
  %ok: bool = eq.i64 %st, 0:i64
  br %ok, write_out(0:i64), fail
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        fmt = f"<{total_elems}f" if elem_type == "f32" else (f"<{total_elems}i" if elem_type == "i32" else f"<{total_elems}q")
        vals = struct.unpack(fmt, raw)
        exp_full = list(ref_out) + [sent_val] * sentinel_tail
        for idx, (got, exp) in enumerate(zip(vals, exp_full)):
            if elem_type == "f32":
                if not _close_float(float(got), float(exp), tol):
                    tag = "sentinel" if idx >= out_n else f"elem {idx}"
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, total_elems,
                        f"{kernel_name}[{idx}] ({tag}): got {got:.6g}, expected {float(exp):.6g}",
                        "oracle_mismatch", {"index": idx}, float(exp), float(got),
                    )
            else:
                exp_i = _to_i32(int(exp)) if elem_type == "i32" else _to_i64(int(exp))
                if int(got) != exp_i:
                    tag = "sentinel" if idx >= out_n else f"elem {idx}"
                    return OracleResult(
                        check_name, False, elapsed_ms, idx + 1, total_elems,
                        f"{kernel_name}[{idx}] ({tag}): got {got}, expected {exp_i}",
                        "oracle_mismatch", {"index": idx}, exp_i, int(got),
                    )
        return OracleResult(check_name, True, elapsed_ms, total_elems, total_elems, f"All {out_n} kernel elems + {sentinel_tail} sentinels matched via SPIR-V + cpu_dispatch")

    return _check


def register_oracle_v3(name: str, fn: OracleFunc) -> None:
    ORACLE_REGISTRY[name] = fn
