"""Extended independent oracles for eval_dev_v2 (24 tasks) and sealed eval_holdout_v2 (16 tasks)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Callable

from rigai.oracles import (
    ORACLE_REGISTRY,
    OracleResult,
    _WRITE_BUF_BLOCKS,
    _make_i64_table_driver,
    _run_raw_i64_driver,
)


def _run_raw_bytes_driver(
    check_name: str,
    driver_source: str,
    expected_bytes: int,
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> tuple[bytes | None, OracleResult | None, float]:
    """Compile and run an isolated Rig driver emitting exact `expected_bytes` raw bytes."""
    import tempfile
    import time
    from rigai.compiler import VerifierInfraError, compile_rig, run_sandboxed_binary

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="rigai_oracle_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / target_filename).write_bytes(patched_target_path.read_bytes())
        driver_path = tmp_dir / f"_oracle_{check_name.replace('-', '_')}.rig"
        driver_path.write_text(driver_source, encoding="utf-8")
        bin_path = tmp_dir / "oracle_bin"
        comp = compile_rig(rigc_bin, driver_path, bin_path, stack_guard=True)
        if not comp.ok:
            raise VerifierInfraError(
                f"Oracle driver '{check_name}' failed to compile: {comp.stderr_raw.strip()}"
            )
        run_dir = tmp_dir / "run"
        run_dir.mkdir()
        run_res = run_sandboxed_binary(bin_path, run_dir, timeout_s=timeout_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if run_res.timed_out:
        return None, OracleResult(
            check_name=check_name,
            passed=False,
            elapsed_ms=elapsed_ms,
            cases_checked=0,
            total_cases=1,
            failure_kind="runtime_error",
            summary=f"Generated binary timed out after {timeout_s:.2f}s",
        ), elapsed_ms
    if not run_res.ok:
        err_text = run_res.stderr.decode("utf-8", errors="replace").strip()
        return None, OracleResult(
            check_name=check_name,
            passed=False,
            elapsed_ms=elapsed_ms,
            cases_checked=0,
            total_cases=1,
            failure_kind="runtime_error",
            summary=f"Generated binary exited with code {run_res.returncode}"
            + (f": {err_text}" if err_text else ""),
        ), elapsed_ms
    if len(run_res.stdout) != expected_bytes:
        return None, OracleResult(
            check_name=check_name,
            passed=False,
            elapsed_ms=elapsed_ms,
            cases_checked=0,
            total_cases=1,
            failure_kind="runtime_error",
            summary=f"Unexpected output length: expected {expected_bytes} bytes, got {len(run_res.stdout)}",
        ), elapsed_ms
    return run_res.stdout, None, elapsed_ms


# ---------------------------------------------------------------------------
# Dev v2 Oracles
# ---------------------------------------------------------------------------

def _check_popcount_i64(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        (0,), (1,), (2,), (3,), (7,), (15,), (16,), (255,), (256,), (1023,),
        (0x5555555555555555,), (0x123456789ABCDEF0,), (-1,), (-2,), (-128,),
        (-(1 << 63),), ((1 << 63) - 1,), (0x0F0F0F0F0F0F0F0F,),
    ] + [(k * 7919 + 13,) for k in range(32)]
    driver = _make_i64_table_driver(fname, "popcount_i64", 1, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "popcount-i64", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (x,) in enumerate(cases):
        expected = (x & 0xFFFFFFFFFFFFFFFF).bit_count()
        if values[idx] != expected:
            return OracleResult(
                "popcount-i64", False, elapsed_ms, idx + 1, len(cases),
                f"popcount_i64({x}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"x": x}, expected, values[idx],
            )
    return OracleResult("popcount-i64", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_gcd_i64(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        (0, 0), (0, 7), (7, 0), (1, 1), (1, 99), (12, 18), (18, 12),
        (48, 18), (1071, 462), (17, 31), (100, 25), (270, 192),
        (1000000, 750000), (999983, 999979), (144, 89),
    ]
    for a in (0, 6, 15, 24, 35):
        for b in (0, 4, 9, 20, 28):
            if (a, b) not in cases:
                cases.append((a, b))
    driver = _make_i64_table_driver(fname, "gcd_i64", 2, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "gcd-i64", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (a, b) in enumerate(cases):
        expected = math.gcd(a, b)
        if values[idx] != expected:
            return OracleResult(
                "gcd-i64", False, elapsed_ms, idx + 1, len(cases),
                f"gcd_i64({a}, {b}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"a": a, "b": b}, expected, values[idx],
            )
    return OracleResult("gcd-i64", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_array_max_i64(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    arr = [-50, -20, -99, -5, -100, 0, 7, 42, -3, 19, 100, 12, -1, 100, 5, -77]
    specs = [(0, 1), (0, 5), (2, 3), (5, 4), (0, 10), (0, 16), (8, 8), (14, 2)]
    out_bytes = len(specs) * 8
    driver = f"""import "{fname}"

data ARR: i64 [ {", ".join(str(x) for x in arr)} ]
data SPECS: i64 [ {", ".join(str(x) for row in specs for x in row)} ]

fn main() -> i64 {{
entry:
  %a: ptr = data ARR
  %sp: ptr = data SPECS
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %soff: i64 = mul.i64 %i, 16:i64
  %sb: ptr = ptradd.ptr %sp, %soff
  %off: i64 = load.i64 %sb
  %lp: ptr = ptradd.ptr %sb, 8:i64
  %len: i64 = load.i64 %lp
  %boff: i64 = mul.i64 %off, 8:i64
  %pa: ptr = ptradd.ptr %a, %boff
  %res: i64 = call array_max_i64(%pa, %len)
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {len(specs)}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "array-max-i64", driver, len(specs), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (off, length) in enumerate(specs):
        sub = arr[off : off + length]
        expected = max(sub)
        if values[idx] != expected:
            return OracleResult(
                "array-max-i64", False, elapsed_ms, idx + 1, len(specs),
                f"array_max_i64({sub}, {length}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"a": sub, "n": length}, expected, values[idx],
            )
    return OracleResult("array-max-i64", True, elapsed_ms, len(specs), len(specs), f"All {len(specs)} matched")


def _check_reverse_i64_inplace(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    # Run reverse on slices of length 0, 1, 2, 5, 8 inside a 16-slot buffer
    init = [10, 20, 30, 40, 50, 60, 70, 80, -1, -2, -3, -4, -5, 99, 100, 101]
    out_bytes = 16 * 8
    driver = f"""import "{fname}"

data INIT: i64 [ {", ".join(str(x) for x in init)} ]

fn main() -> i64 {{
entry:
  %src: ptr = data INIT
  %buf: ptr = alloca {out_bytes}:i64
  br copy(0:i64)
copy(%i: i64):
  %o: i64 = mul.i64 %i, 8:i64
  %ps: ptr = ptradd.ptr %src, %o
  %pd: ptr = ptradd.ptr %buf, %o
  %v: i64 = load.i64 %ps
  store.i64 %pd, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, 16:i64
  br %more, copy(%i2), run
run:
  call reverse_i64_inplace(%buf, 0:i64)
  call reverse_i64_inplace(%buf, 1:i64)
  %p1: ptr = ptradd.ptr %buf, 8:i64
  call reverse_i64_inplace(%p1, 2:i64)
  %p3: ptr = ptradd.ptr %buf, 24:i64
  call reverse_i64_inplace(%p3, 5:i64)
  %p8: ptr = ptradd.ptr %buf, 64:i64
  call reverse_i64_inplace(%p8, 8:i64)
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "reverse-i64-inplace", driver, 16, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    expected = list(init)
    expected[1:3] = list(reversed(expected[1:3]))
    expected[3:8] = list(reversed(expected[3:8]))
    expected[8:16] = list(reversed(expected[8:16]))
    for idx in range(16):
        if values[idx] != expected[idx]:
            return OracleResult(
                "reverse-i64-inplace", False, elapsed_ms, idx + 1, 16,
                f"Element {idx} after reverse was {values[idx]}, expected {expected[idx]} (full={values})",
                "oracle_mismatch", {"index": idx}, expected[idx], values[idx],
            )
    return OracleResult("reverse-i64-inplace", True, elapsed_ms, 16, 16, "All reverse slices matched")


def _check_prefix_sum_i64(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    init = [3, -1, 4, 1, 5, -9, 2, 6, 10, 20, -30, 5]
    out_bytes = len(init) * 8
    driver = f"""import "{fname}"

data INIT: i64 [ {", ".join(str(x) for x in init)} ]

fn main() -> i64 {{
entry:
  %src: ptr = data INIT
  %buf: ptr = alloca {out_bytes}:i64
  br copy(0:i64)
copy(%i: i64):
  %o: i64 = mul.i64 %i, 8:i64
  %ps: ptr = ptradd.ptr %src, %o
  %pd: ptr = ptradd.ptr %buf, %o
  %v: i64 = load.i64 %ps
  store.i64 %pd, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {len(init)}:i64
  br %more, copy(%i2), run
run:
  call prefix_sum_i64(%buf, 0:i64)
  call prefix_sum_i64(%buf, 1:i64)
  call prefix_sum_i64(%buf, 8:i64)
  %p8: ptr = ptradd.ptr %buf, 64:i64
  call prefix_sum_i64(%p8, 4:i64)
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "prefix-sum-i64", driver, len(init), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    expected = list(init)
    acc = 0
    for k in range(8):
        acc += expected[k]
        expected[k] = acc
    acc = 0
    for k in range(8, 12):
        acc += expected[k]
        expected[k] = acc
    for idx in range(len(init)):
        if values[idx] != expected[idx]:
            return OracleResult(
                "prefix-sum-i64", False, elapsed_ms, idx + 1, len(init),
                f"Element {idx} after prefix_sum was {values[idx]}, expected {expected[idx]}",
                "oracle_mismatch", {"index": idx}, expected[idx], values[idx],
            )
    return OracleResult("prefix-sum-i64", True, elapsed_ms, len(init), len(init), "All prefix_sum slices matched")


def _check_f32_lerp(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        (0.0, 10.0, 0.0), (0.0, 10.0, 1.0), (0.0, 10.0, 0.5), (0.0, 10.0, 0.25),
        (-4.0, 4.0, 0.5), (-10.0, -2.0, 0.75), (3.5, 3.5, 0.3), (1.0, 5.0, 1.5),
        (10.0, 2.0, 0.25), (-2.5, 7.5, 0.2),
    ]
    n = len(cases)
    out_bytes = n * 4
    flat = ", ".join(f"{x:.6f}" for row in cases for x in row)
    driver = f"""import "{fname}"

data CASES: f32 [ {flat} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data CASES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %boff: i64 = mul.i64 %i, 12:i64
  %base: ptr = ptradd.ptr %tbl, %boff
  %a: f32 = load.f32 %base
  %p1: ptr = ptradd.ptr %base, 4:i64
  %b: f32 = load.f32 %p1
  %p2: ptr = ptradd.ptr %base, 8:i64
  %t: f32 = load.f32 %p2
  %res: f32 = call f32_lerp(%a, %b, %t)
  %ooff: i64 = mul.i64 %i, 4:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.f32 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    raw, err, elapsed_ms = _run_raw_bytes_driver(
        "f32-lerp", driver, out_bytes, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert raw is not None
    vals = struct.unpack(f"<{n}f", raw)
    for idx, (a, b, t) in enumerate(cases):
        expected = a + (b - a) * t
        actual = vals[idx]
        if math.isnan(actual) or abs(actual - expected) > 1e-4:
            return OracleResult(
                "f32-lerp", False, elapsed_ms, idx + 1, n,
                f"f32_lerp({a}, {b}, {t}) returned {actual:.6f}, expected {expected:.6f}",
                "oracle_mismatch", {"a": a, "b": b, "t": t}, expected, actual,
            )
    return OracleResult("f32-lerp", True, elapsed_ms, n, n, f"All {n} f32_lerp cases matched")


def _check_umin_i64(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    vals = [0, 1, 5, 100, -1, -2, -100, (1 << 63) - 1, -(1 << 63)]
    cases = [(a, b) for a in vals for b in vals]
    driver = _make_i64_table_driver(fname, "umin_i64", 2, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "umin-i64", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    mask = 0xFFFFFFFFFFFFFFFF
    for idx, (a, b) in enumerate(cases):
        expected = a if (a & mask) < (b & mask) else b
        if values[idx] != expected:
            return OracleResult(
                "umin-i64", False, elapsed_ms, idx + 1, len(cases),
                f"umin_i64({a}, {b}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"a": a, "b": b}, expected, values[idx],
            )
    return OracleResult("umin-i64", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_sum_i64_stride(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    arr = [10, 20, -5, 30, 100, -50, 7, 8]
    specs = [(0, 0), (0, 1), (0, 4), (2, 5), (0, 8)]
    out_bytes = len(specs) * 8
    driver = f"""import "{fname}"

data ARR: i64 [ {", ".join(str(x) for x in arr)} ]
data SPECS: i64 [ {", ".join(str(x) for row in specs for x in row)} ]

fn main() -> i64 {{
entry:
  %a: ptr = data ARR
  %sp: ptr = data SPECS
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %soff: i64 = mul.i64 %i, 16:i64
  %sb: ptr = ptradd.ptr %sp, %soff
  %off: i64 = load.i64 %sb
  %lp: ptr = ptradd.ptr %sb, 8:i64
  %len: i64 = load.i64 %lp
  %boff: i64 = mul.i64 %off, 8:i64
  %pa: ptr = ptradd.ptr %a, %boff
  %res: i64 = call sum_i64_bad_stride(%pa, %len)
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {len(specs)}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "sum-i64-stride", driver, len(specs), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (off, length) in enumerate(specs):
        expected = sum(arr[off : off + length])
        if values[idx] != expected:
            return OracleResult(
                "sum-i64-stride", False, elapsed_ms, idx + 1, len(specs),
                f"sum_i64_bad_stride({arr[off:off+length]}, {length}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"a": arr[off : off + length], "n": length}, expected, values[idx],
            )
    return OracleResult("sum-i64-stride", True, elapsed_ms, len(specs), len(specs), f"All {len(specs)} matched")


def _check_str_count_byte(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        ("", ord("a"), 0),
        ("banana", ord("a"), 3),
        ("banana", ord("n"), 2),
        ("banana", ord("z"), 0),
        ("aaaa", ord("a"), 4),
        ("rigc/std/str.rig", ord("/"), 2),
    ]
    out_bytes = len(cases) * 8
    calls = []
    for idx, (s, ch, _) in enumerate(cases):
        esc = s.replace("\\", "\\\\").replace('"', '\\"')
        calls.append(
            f'  %s{idx}: ptr = str "{esc}\\0"\n'
            f"  %r{idx}: i64 = call str_count_byte(%s{idx}, {ch}:i64)\n"
            f"  %p{idx}: ptr = ptradd.ptr %buf, {idx * 8}:i64\n"
            f"  store.i64 %p{idx}, %r{idx}"
        )
    driver = f"""import "{fname}"

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(calls)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "str-count-byte", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (s, ch, expected) in enumerate(cases):
        if values[idx] != expected:
            return OracleResult(
                "str-count-byte", False, elapsed_ms, idx + 1, len(cases),
                f"str_count_byte({s!r}, {ch}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"s": s, "target": ch}, expected, values[idx],
            )
    return OracleResult("str-count-byte", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_mem_prefix_match(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        ("hello world", "hello", True),
        ("hello", "hello", True),
        ("hello", "", True),
        ("", "", True),
        ("", "a", False),
        ("hell", "hello", False),
        ("hello", "hx", False),
        ("rigc_v1", "rigc", True),
    ]
    out_bytes = len(cases) * 8
    calls = []
    for idx, (a, b, _) in enumerate(cases):
        calls.append(
            f'  %a{idx}: ptr = str "{a}\\0"\n'
            f'  %b{idx}: ptr = str "{b}\\0"\n'
            f"  %rb{idx}: bool = call mem_prefix_match(%a{idx}, {len(a)}:i64, %b{idx}, {len(b)}:i64)\n"
            f"  %ri{idx}: i64 = zext.i64 %rb{idx}\n"
            f"  %p{idx}: ptr = ptradd.ptr %buf, {idx * 8}:i64\n"
            f"  store.i64 %p{idx}, %ri{idx}"
        )
    driver = f"""import "{fname}"

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(calls)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "mem-prefix-match", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (a, b, expected_bool) in enumerate(cases):
        expected = int(expected_bool)
        if values[idx] != expected:
            return OracleResult(
                "mem-prefix-match", False, elapsed_ms, idx + 1, len(cases),
                f"mem_prefix_match({a!r}, {b!r}) returned {bool(values[idx])}, expected {expected_bool}",
                "oracle_mismatch", {"a": a, "b": b}, expected_bool, bool(values[idx]),
            )
    return OracleResult("mem-prefix-match", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


# ---------------------------------------------------------------------------
# Sealed Holdout v2 Oracles (distinct algorithm families + GPU kernels!)
# ---------------------------------------------------------------------------

def _morton2d_ref(x: int, y: int) -> int:
    out = 0
    for b in range(16):
        out |= ((x >> b) & 1) << (2 * b)
        out |= ((y >> b) & 1) << (2 * b + 1)
    return out


def _check_morton_2d(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    pts = [0, 1, 2, 3, 5, 15, 16, 85, 170, 255, 1024, 65535]
    cases = [(x, y) for x in pts[:8] for y in pts[:8]] + [(65535, 0), (0, 65535), (65535, 65535), (1024, 255)]
    driver = _make_i64_table_driver(fname, "morton_2d_encode", 2, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "morton-2d", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (x, y) in enumerate(cases):
        expected = _morton2d_ref(x, y)
        if values[idx] != expected:
            return OracleResult(
                "morton-2d", False, elapsed_ms, idx + 1, len(cases),
                f"morton_2d_encode({x}, {y}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"x": x, "y": y}, expected, values[idx],
            )
    return OracleResult("morton-2d", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_binary_search_i64(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    arr = [-50, -10, -3, 0, 1, 4, 7, 12, 19, 25, 42, 100]
    queries = [
        (0, -50), (1, -50), (1, 0),
        (12, -100), (12, -50), (12, -10), (12, 0), (12, 7), (12, 42), (12, 100),
        (12, 101), (12, 5), (12, 20), (5, 1), (5, 4),
    ]
    out_bytes = len(queries) * 8
    driver = f"""import "{fname}"

data ARR: i64 [ {", ".join(str(x) for x in arr)} ]
data QUERIES: i64 [ {", ".join(str(x) for row in queries for x in row)} ]

fn main() -> i64 {{
entry:
  %a: ptr = data ARR
  %q: ptr = data QUERIES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %qoff: i64 = mul.i64 %i, 16:i64
  %qb: ptr = ptradd.ptr %q, %qoff
  %n: i64 = load.i64 %qb
  %tp: ptr = ptradd.ptr %qb, 8:i64
  %tgt: i64 = load.i64 %tp
  %res: i64 = call binary_search_i64(%a, %n, %tgt)
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {len(queries)}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "binary-search-i64", driver, len(queries), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (n, tgt) in enumerate(queries):
        sub = arr[:n]
        expected = sub.index(tgt) if tgt in sub else -1
        if values[idx] != expected:
            return OracleResult(
                "binary-search-i64", False, elapsed_ms, idx + 1, len(queries),
                f"binary_search_i64({sub}, {n}, {tgt}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"a": sub, "n": n, "target": tgt}, expected, values[idx],
            )
    return OracleResult("binary-search-i64", True, elapsed_ms, len(queries), len(queries), f"All {len(queries)} matched")


def _check_is_power_of_two(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        -16, -8, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17,
        31, 32, 63, 64, 127, 128, 255, 256, 1024, 1025, 1 << 30, (1 << 30) + 1,
        1 << 62, (1 << 62) + 1, -(1 << 63),
    ]
    n = len(cases)
    out_bytes = n * 8
    driver = f"""import "{fname}"

data CASES: i64 [ {", ".join(str(x) for x in cases)} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data CASES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 8:i64
  %p: ptr = ptradd.ptr %tbl, %off
  %x: i64 = load.i64 %p
  %b: bool = call is_power_of_two(%x)
  %bi: i64 = zext.i64 %b
  %slot: ptr = ptradd.ptr %buf, %off
  store.i64 %slot, %bi
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "is-power-of-two", driver, n, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, x in enumerate(cases):
        expected = int(x > 0 and (x & (x - 1)) == 0)
        if values[idx] != expected:
            return OracleResult(
                "is-power-of-two", False, elapsed_ms, idx + 1, n,
                f"is_power_of_two({x}) returned {bool(values[idx])}, expected {bool(expected)}",
                "oracle_mismatch", {"x": x}, bool(expected), bool(values[idx]),
            )
    return OracleResult("is-power-of-two", True, elapsed_ms, n, n, f"All {n} matched")


def _check_rle_count_runs(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    arr = [5, 5, 5, 2, 2, 9, 9, 9, 9, 1, 2, 3, 3, -4, -4, 7]
    specs = [(0, 0), (0, 1), (0, 3), (0, 5), (0, 9), (9, 4), (0, 16)]
    out_bytes = len(specs) * 8
    driver = f"""import "{fname}"

data ARR: i64 [ {", ".join(str(x) for x in arr)} ]
data SPECS: i64 [ {", ".join(str(x) for row in specs for x in row)} ]

fn main() -> i64 {{
entry:
  %a: ptr = data ARR
  %sp: ptr = data SPECS
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %soff: i64 = mul.i64 %i, 16:i64
  %sb: ptr = ptradd.ptr %sp, %soff
  %off: i64 = load.i64 %sb
  %lp: ptr = ptradd.ptr %sb, 8:i64
  %len: i64 = load.i64 %lp
  %boff: i64 = mul.i64 %off, 8:i64
  %pa: ptr = ptradd.ptr %a, %boff
  %res: i64 = call rle_count_runs(%pa, %len)
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {len(specs)}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "rle-count-runs", driver, len(specs), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (off, length) in enumerate(specs):
        sub = arr[off : off + length]
        if not sub:
            expected = 0
        else:
            expected = 1 + sum(1 for k in range(1, len(sub)) if sub[k] != sub[k - 1])
        if values[idx] != expected:
            return OracleResult(
                "rle-count-runs", False, elapsed_ms, idx + 1, len(specs),
                f"rle_count_runs({sub}, {length}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"a": sub, "n": length}, expected, values[idx],
            )
    return OracleResult("rle-count-runs", True, elapsed_ms, len(specs), len(specs), f"All {len(specs)} matched")


def _check_sat_add_i32(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    imax = 2147483647
    imin = -2147483648
    cases = [
        (0, 0), (10, 20), (-10, -20), (100, -50),
        (imax, 0), (imax, 1), (imax, imax), (2000000000, 1000000000),
        (imin, 0), (imin, -1), (imin, imin), (-2000000000, -1000000000),
        (imax, imin), (imin, imax), (imax, -1), (imin, 1),
    ]
    n = len(cases)
    out_bytes = n * 4
    flat = ", ".join(str(x) for row in cases for x in row)
    driver = f"""import "{fname}"

data CASES: i32 [ {flat} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data CASES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %boff: i64 = mul.i64 %i, 8:i64
  %base: ptr = ptradd.ptr %tbl, %boff
  %a: i32 = load.i32 %base
  %p1: ptr = ptradd.ptr %base, 4:i64
  %b: i32 = load.i32 %p1
  %res: i32 = call sat_add_i32(%a, %b)
  %ooff: i64 = mul.i64 %i, 4:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i32 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    raw, err, elapsed_ms = _run_raw_bytes_driver(
        "sat-add-i32", driver, out_bytes, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert raw is not None
    vals = struct.unpack(f"<{n}i", raw)
    for idx, (a, b) in enumerate(cases):
        expected = max(imin, min(imax, a + b))
        if vals[idx] != expected:
            return OracleResult(
                "sat-add-i32", False, elapsed_ms, idx + 1, n,
                f"sat_add_i32({a}, {b}) returned {vals[idx]}, expected {expected}",
                "oracle_mismatch", {"a": a, "b": b}, expected, vals[idx],
            )
    return OracleResult("sat-add-i32", True, elapsed_ms, n, n, f"All {n} matched")


def _check_manhattan_3d(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        (0, 0, 0, 0, 0, 0),
        (1, 2, 3, 4, 6, 9),
        (4, 6, 9, 1, 2, 3),
        (-5, 3, -2, 5, -7, 8),
        (-100, -200, -300, -150, -50, -300),
        (1000, -500, 250, -1000, 500, -250),
        (7, 7, 7, 7, 7, -7),
    ]
    driver = _make_i64_table_driver(fname, "manhattan_3d", 6, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "manhattan-3d", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (x1, y1, z1, x2, y2, z2) in enumerate(cases):
        expected = abs(x1 - x2) + abs(y1 - y2) + abs(z1 - z2)
        if values[idx] != expected:
            return OracleResult(
                "manhattan-3d", False, elapsed_ms, idx + 1, len(cases),
                f"manhattan_3d({x1},{y1},{z1}, {x2},{y2},{z2}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch",
                {"x1": x1, "y1": y1, "z1": z1, "x2": x2, "y2": y2, "z2": z2},
                expected, values[idx],
            )
    return OracleResult("manhattan-3d", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_vec3_dot_f32(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        ((1.0, 0.0, 0.0, 99.0), (1.0, 0.0, 0.0, 77.0)),
        ((1.0, 2.0, 3.0, 50.0), (4.0, -5.0, 6.0, -20.0)),
        ((0.0, 0.0, 0.0, 10.0), (5.0, 5.0, 5.0, 10.0)),
        ((-1.5, 2.5, -3.5, 1.0), (2.0, 4.0, -2.0, 100.0)),
    ]
    n = len(cases)
    out_bytes = n * 4
    flat = ", ".join(f"{x:.6f}" for (a, b) in cases for x in (*a, *b))
    driver = f"""import "{fname}"

data VECS: f32 [ {flat} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data VECS
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %boff: i64 = mul.i64 %i, 32:i64
  %pa: ptr = ptradd.ptr %tbl, %boff
  %pb: ptr = ptradd.ptr %pa, 16:i64
  %va: f32x4 = loadu.f32x4 %pa
  %vb: f32x4 = loadu.f32x4 %pb
  %res: f32 = call vec3_dot_f32(%va, %vb)
  %ooff: i64 = mul.i64 %i, 4:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.f32 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    raw, err, elapsed_ms = _run_raw_bytes_driver(
        "vec3-dot-f32", driver, out_bytes, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert raw is not None
    vals = struct.unpack(f"<{n}f", raw)
    for idx, (a, b) in enumerate(cases):
        expected = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        if math.isnan(vals[idx]) or abs(vals[idx] - expected) > 1e-4:
            return OracleResult(
                "vec3-dot-f32", False, elapsed_ms, idx + 1, n,
                f"vec3_dot_f32({a}, {b}) returned {vals[idx]:.6f}, expected {expected:.6f}",
                "oracle_mismatch", {"a": a, "b": b}, expected, vals[idx],
            )
    return OracleResult("vec3-dot-f32", True, elapsed_ms, n, n, f"All {n} matched")


def _check_copy_i64_slice(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    src = [11, -22, 33, -44, 55, 66, -77, 88]
    out_bytes = 10 * 8  # 8 copied + 2 sentinel slots
    driver = f"""import "{fname}"

data SRC: i64 [ {", ".join(str(x) for x in src)} ]

fn main() -> i64 {{
entry:
  %s: ptr = data SRC
  %buf: ptr = alloca {out_bytes}:i64
  br init(0:i64)
init(%i: i64):
  %o: i64 = mul.i64 %i, 8:i64
  %p: ptr = ptradd.ptr %buf, %o
  store.i64 %p, 999:i64
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, 10:i64
  br %more, init(%i2), run
run:
  call copy_i64_slice(%buf, %s, 0:i64)
  %d1: ptr = ptradd.ptr %buf, 8:i64
  call copy_i64_slice(%d1, %s, 8:i64)
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "copy-i64-slice", driver, 10, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    expected = [999] + src + [999]
    for idx in range(10):
        if values[idx] != expected[idx]:
            return OracleResult(
                "copy-i64-slice", False, elapsed_ms, idx + 1, 10,
                f"Slot {idx} was {values[idx]}, expected {expected[idx]}",
                "oracle_mismatch", {"slot": idx}, expected[idx], values[idx],
            )
    return OracleResult("copy-i64-slice", True, elapsed_ms, 10, 10, "All copy slots + sentinels matched")


def _check_div_pow2_signed(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [
        (0, 0), (16, 2), (15, 2), (1024, 5),
        (-16, 2), (-1, 1), (-1, 5), (-100, 3), (-8, 1), (-7, 1), (-1024, 10),
    ]
    driver = _make_i64_table_driver(fname, "div_pow2_signed", 2, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "div-pow2-signed", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (x, k) in enumerate(cases):
        expected = x >> k  # arithmetic right shift (floor div by 2^k)
        if values[idx] != expected:
            return OracleResult(
                "div-pow2-signed", False, elapsed_ms, idx + 1, len(cases),
                f"div_pow2_signed({x}, {k}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"x": x, "k": k}, expected, values[idx],
            )
    return OracleResult("div-pow2-signed", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_double_add_one(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [(x,) for x in (-100, -1, 0, 1, 7, 42, 100000)]
    driver = _make_i64_table_driver(fname, "double_add_one", 1, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "double-add-one", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (x,) in enumerate(cases):
        expected = 2 * x + 1
        if values[idx] != expected:
            return OracleResult(
                "double-add-one", False, elapsed_ms, idx + 1, len(cases),
                f"double_add_one({x}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"x": x}, expected, values[idx],
            )
    return OracleResult("double-add-one", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_count_down_sum(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    cases = [(n,) for n in (-5, 0, 1, 2, 5, 10, 100)]
    driver = _make_i64_table_driver(fname, "count_down_sum", 1, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "count-down-sum", driver, len(cases), rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert values is not None
    for idx, (n,) in enumerate(cases):
        expected = n * (n + 1) // 2 if n > 0 else 0
        if values[idx] != expected:
            return OracleResult(
                "count-down-sum", False, elapsed_ms, idx + 1, len(cases),
                f"count_down_sum({n}) returned {values[idx]}, expected {expected}",
                "oracle_mismatch", {"n": n}, expected, values[idx],
            )
    return OracleResult("count-down-sum", True, elapsed_ms, len(cases), len(cases), f"All {len(cases)} matched")


def _check_kernel_saxpy_f32(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    n = 100
    x = [float(i) * 0.5 - 10.0 for i in range(n)]
    y = [float((i * 7) % 13) - 6.0 for i in range(n)]
    a = 2.5
    out_bytes = n * 4
    driver = f"""import "std/kcpu.rig"
import "{fname}"

data XIN: f32 [ {", ".join(f"{v:.4f}" for v in x)} ]
data YIN: f32 [ {", ".join(f"{v:.4f}" for v in y)} ]

fn main() -> i64 {{
entry:
  %sx: ptr = data XIN
  %sy: ptr = data YIN
  %buf: ptr = alloca {out_bytes}:i64
  br copy(0:i64)
copy(%i: i64):
  %o: i64 = mul.i64 %i, 4:i64
  %ps: ptr = ptradd.ptr %sy, %o
  %pd: ptr = ptradd.ptr %buf, %o
  %v: f32 = load.f32 %ps
  store.f32 %pd, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, copy(%i2), run
run:
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %sx
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %buf
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.f32 %p2, {a:.4f}:f32
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %p3, {n}:i64
  %st: i64 = cpu_dispatch saxpy_f32, %pc, 2:i64, 1:i64, 1:i64
  %ok: bool = eq.i64 %st, 0:i64
  br %ok, write_out(0:i64), fail
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    raw, err, elapsed_ms = _run_raw_bytes_driver(
        "kernel-saxpy-f32", driver, out_bytes, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert raw is not None
    vals = struct.unpack(f"<{n}f", raw)
    for idx in range(n):
        expected = a * x[idx] + y[idx]
        if math.isnan(vals[idx]) or abs(vals[idx] - expected) > 1e-4:
            return OracleResult(
                "kernel-saxpy-f32", False, elapsed_ms, idx + 1, n,
                f"saxpy_f32[{idx}] was {vals[idx]:.5f}, expected {expected:.5f}",
                "oracle_mismatch", {"i": idx, "x": x[idx], "y": y[idx], "a": a}, expected, vals[idx],
            )
    return OracleResult("kernel-saxpy-f32", True, elapsed_ms, n, n, f"All {n} kernel elements matched via cpu_dispatch")


def _check_kernel_relu_f32(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
    n = 80
    inp = [float(i - 40) * 0.25 for i in range(n)]
    out_bytes = n * 4
    driver = f"""import "std/kcpu.rig"
import "{fname}"

data INP: f32 [ {", ".join(f"{v:.4f}" for v in inp)} ]

fn main() -> i64 {{
entry:
  %src: ptr = data INP
  %buf: ptr = alloca {out_bytes}:i64
  br copy(0:i64)
copy(%i: i64):
  %o: i64 = mul.i64 %i, 4:i64
  %ps: ptr = ptradd.ptr %src, %o
  %pd: ptr = ptradd.ptr %buf, %o
  %v: f32 = load.f32 %ps
  store.f32 %pd, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, copy(%i2), run
run:
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %buf
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.i64 %p1, {n}:i64
  %st: i64 = cpu_dispatch relu_f32, %pc, 2:i64, 1:i64, 1:i64
  %ok: bool = eq.i64 %st, 0:i64
  br %ok, write_out(0:i64), fail
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    raw, err, elapsed_ms = _run_raw_bytes_driver(
        "kernel-relu-f32", driver, out_bytes, rigc_bin, patched, fname, timeout_s
    )
    if err is not None:
        return err
    assert raw is not None
    vals = struct.unpack(f"<{n}f", raw)
    for idx in range(n):
        expected = max(0.0, inp[idx])
        if math.isnan(vals[idx]) or abs(vals[idx] - expected) > 1e-5:
            return OracleResult(
                "kernel-relu-f32", False, elapsed_ms, idx + 1, n,
                f"relu_f32[{idx}] (in={inp[idx]}) was {vals[idx]:.5f}, expected {expected:.5f}",
                "oracle_mismatch", {"i": idx, "in": inp[idx]}, expected, vals[idx],
            )
    return OracleResult("kernel-relu-f32", True, elapsed_ms, n, n, f"All {n} kernel elements matched via cpu_dispatch")


def register_v2_oracles() -> None:
    new_oracles: dict[str, Callable[[Path, Path, str, float], OracleResult]] = {
        "popcount-i64": _check_popcount_i64,
        "gcd-i64": _check_gcd_i64,
        "array-max-i64": _check_array_max_i64,
        "reverse-i64-inplace": _check_reverse_i64_inplace,
        "prefix-sum-i64": _check_prefix_sum_i64,
        "f32-lerp": _check_f32_lerp,
        "umin-i64": _check_umin_i64,
        "sum-i64-stride": _check_sum_i64_stride,
        "str-count-byte": _check_str_count_byte,
        "mem-prefix-match": _check_mem_prefix_match,
        "morton-2d": _check_morton_2d,
        "binary-search-i64": _check_binary_search_i64,
        "is-power-of-two": _check_is_power_of_two,
        "rle-count-runs": _check_rle_count_runs,
        "sat-add-i32": _check_sat_add_i32,
        "manhattan-3d": _check_manhattan_3d,
        "vec3-dot-f32": _check_vec3_dot_f32,
        "copy-i64-slice": _check_copy_i64_slice,
        "div-pow2-signed": _check_div_pow2_signed,
        "double-add-one": _check_double_add_one,
        "count-down-sum": _check_count_down_sum,
        "kernel-saxpy-f32": _check_kernel_saxpy_f32,
        "kernel-relu-f32": _check_kernel_relu_f32,
    }
    ORACLE_REGISTRY.update(new_oracles)


register_v2_oracles()
