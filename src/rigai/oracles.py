"""Harness-owned acceptance checks (independent oracles isolated from worker patches)."""

from __future__ import annotations

import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rigai.compiler import (
    VerifierInfraError,
    compile_rig,
    run_sandboxed_binary,
)


@dataclass(frozen=True)
class OracleResult:
    check_name: str
    passed: bool
    elapsed_ms: float
    cases_checked: int
    total_cases: int
    summary: str
    failure_kind: str | None = None  # "oracle_mismatch" | "runtime_error"
    failing_input: dict[str, Any] | None = None
    expected: Any = None
    actual: Any = None


OracleFunc = Callable[[Path, Path, str, float], OracleResult]


def _run_raw_i64_driver(
    check_name: str,
    driver_source: str,
    expected_count: int,
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> tuple[list[int] | None, OracleResult | None, float]:
    """Compile and run an isolated Rig oracle driver emitting `expected_count` raw i64s."""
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
            total_cases=expected_count,
            failure_kind="runtime_error",
            summary=f"Generated binary timed out after {timeout_s:.2f}s (possible infinite loop)",
        ), elapsed_ms

    if not run_res.ok:
        err_text = run_res.stderr.decode("utf-8", errors="replace").strip()
        return None, OracleResult(
            check_name=check_name,
            passed=False,
            elapsed_ms=elapsed_ms,
            cases_checked=0,
            total_cases=expected_count,
            failure_kind="runtime_error",
            summary=(
                f"Generated binary exited with code {run_res.returncode}"
                + (f": {err_text}" if err_text else "")
            ),
        ), elapsed_ms

    expected_bytes = expected_count * 8
    if len(run_res.stdout) != expected_bytes:
        return None, OracleResult(
            check_name=check_name,
            passed=False,
            elapsed_ms=elapsed_ms,
            cases_checked=0,
            total_cases=expected_count,
            failure_kind="runtime_error",
            summary=(
                f"Unexpected oracle output length: expected {expected_bytes} bytes, "
                f"got {len(run_res.stdout)}"
            ),
        ), elapsed_ms

    values = list(struct.unpack(f"<{expected_count}q", run_res.stdout))
    return values, None, elapsed_ms


_WRITE_BUF_BLOCKS = """write_out(%written: i64):
  %wrem: i64 = sub.i64 {out_bytes}:i64, %written
  %wptr: ptr = ptradd.ptr %buf, %written
  %wn: i64 = syscall 1:i64, 1:i64, %wptr, %wrem
  %wbad: bool = le.i64 %wn, 0:i64
  br %wbad, fail, wrote(%wn)
wrote(%wgot: i64):
  %w2: i64 = add.i64 %written, %wgot
  %wmore: bool = lt.i64 %w2, {out_bytes}:i64
  br %wmore, write_out(%w2), done
done:
  ret 0:i64
fail:
  ret 1:i64"""


# ---------------------------------------------------------------------------
# 1. chunk-index-16: exhaustive 16x16x16 = 4,096 coordinates
# ---------------------------------------------------------------------------

_CHUNK_INDEX_16_DRIVER = f"""import "{{target_filename}}"

fn main() -> i64 {{{{
entry:
  %buf: ptr = alloca 32768:i64
  br zloop(0:i64, 0:i64)
zloop(%z: i64, %zoff: i64):
  br yloop(0:i64, %zoff)
yloop(%y: i64, %yoff: i64):
  br xloop(0:i64, %yoff)
xloop(%x: i64, %off: i64):
  %idx: i64 = call chunk_index(%x, %y, %z)
  %slot: ptr = ptradd.ptr %buf, %off
  store.i64 %slot, %idx
  %off2: i64 = add.i64 %off, 8:i64
  %x2: i64 = add.i64 %x, 1:i64
  %xmore: bool = lt.i64 %x2, 16:i64
  br %xmore, xloop(%x2, %off2), ynext(%off2)
ynext(%yoff2: i64):
  %y2: i64 = add.i64 %y, 1:i64
  %ymore: bool = lt.i64 %y2, 16:i64
  br %ymore, yloop(%y2, %yoff2), znext(%yoff2)
znext(%zoff2: i64):
  %z2: i64 = add.i64 %z, 1:i64
  %zmore: bool = lt.i64 %z2, 16:i64
  br %zmore, zloop(%z2, %zoff2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=32768)}
}}}}
"""


def _check_chunk_index_16(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    total = 4096
    values, err, elapsed_ms = _run_raw_i64_driver(
        "chunk-index-16",
        _CHUNK_INDEX_16_DRIVER.format(target_filename=target_filename),
        total,
        rigc_bin,
        patched_target_path,
        target_filename,
        timeout_s,
    )
    if err is not None:
        return err
    assert values is not None

    expected = 0
    for z in range(16):
        for y in range(16):
            for x in range(16):
                actual = values[expected]
                if actual != expected:
                    return OracleResult(
                        check_name="chunk-index-16",
                        passed=False,
                        elapsed_ms=elapsed_ms,
                        cases_checked=expected + 1,
                        total_cases=total,
                        failure_kind="oracle_mismatch",
                        summary=f"chunk_index({x}, {y}, {z}) returned {actual}, expected {expected}",
                        failing_input={"x": x, "y": y, "z": z},
                        expected=expected,
                        actual=actual,
                    )
                expected += 1

    return OracleResult(
        check_name="chunk-index-16",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=total,
        total_cases=total,
        summary=f"All {total}/{total} coordinates matched independent reference",
    )


# ---------------------------------------------------------------------------
# 2. voxel-face-mask: exhaustive 2^6 = 64 neighbor combinations
# ---------------------------------------------------------------------------

_VOXEL_FACE_MASK_DRIVER = f"""import "{{target_filename}}"

fn main() -> i64 {{{{
entry:
  %buf: ptr = alloca 512:i64
  br loop(0:i64)
loop(%m: i64):
  %b0i: i64 = and.i64 %m, 1:i64
  %px: bool = ne.i64 %b0i, 0:i64
  %s1: i64 = shr.i64 %m, 1:i64
  %b1i: i64 = and.i64 %s1, 1:i64
  %nx: bool = ne.i64 %b1i, 0:i64
  %s2: i64 = shr.i64 %m, 2:i64
  %b2i: i64 = and.i64 %s2, 1:i64
  %py: bool = ne.i64 %b2i, 0:i64
  %s3: i64 = shr.i64 %m, 3:i64
  %b3i: i64 = and.i64 %s3, 1:i64
  %ny: bool = ne.i64 %b3i, 0:i64
  %s4: i64 = shr.i64 %m, 4:i64
  %b4i: i64 = and.i64 %s4, 1:i64
  %pz: bool = ne.i64 %b4i, 0:i64
  %s5: i64 = shr.i64 %m, 5:i64
  %b5i: i64 = and.i64 %s5, 1:i64
  %nz: bool = ne.i64 %b5i, 0:i64
  %r: i64 = call voxel_face_mask(%px, %nx, %py, %ny, %pz, %nz)
  %off: i64 = mul.i64 %m, 8:i64
  %slot: ptr = ptradd.ptr %buf, %off
  store.i64 %slot, %r
  %m2: i64 = add.i64 %m, 1:i64
  %more: bool = lt.i64 %m2, 64:i64
  br %more, loop(%m2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=512)}
}}}}
"""


def _check_voxel_face_mask(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    total = 64
    values, err, elapsed_ms = _run_raw_i64_driver(
        "voxel-face-mask",
        _VOXEL_FACE_MASK_DRIVER.format(target_filename=target_filename),
        total,
        rigc_bin,
        patched_target_path,
        target_filename,
        timeout_s,
    )
    if err is not None:
        return err
    assert values is not None

    for m in range(64):
        # Solid bits are in `m`; exposed faces are the complement within 6 bits.
        expected = (~m) & 0x3F
        actual = values[m]
        if actual != expected:
            inp = {
                "px": bool(m & 1),
                "nx": bool(m & 2),
                "py": bool(m & 4),
                "ny": bool(m & 8),
                "pz": bool(m & 16),
                "nz": bool(m & 32),
            }
            return OracleResult(
                check_name="voxel-face-mask",
                passed=False,
                elapsed_ms=elapsed_ms,
                cases_checked=m + 1,
                total_cases=total,
                failure_kind="oracle_mismatch",
                summary=f"voxel_face_mask({inp}) returned {actual}, expected {expected}",
                failing_input=inp,
                expected=expected,
                actual=actual,
            )

    return OracleResult(
        check_name="voxel-face-mask",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=total,
        total_cases=total,
        summary=f"All {total}/{total} 6-neighbor face combinations matched reference",
    )


# ---------------------------------------------------------------------------
# Generic table-driven driver for 2-arg and 3-arg i64->i64 pure functions
# ---------------------------------------------------------------------------

def _make_i64_table_driver(
    target_filename: str,
    fn_name: str,
    arity: int,
    cases: list[tuple[int, ...]],
) -> str:
    n = len(cases)
    out_bytes = n * 8
    flat = ", ".join(str(x) for row in cases for x in row)
    stride = arity * 8

    loads: list[str] = []
    call_args: list[str] = []
    for k in range(arity):
        off_expr = (
            f"  %p{k}: ptr = ptradd.ptr %base, {k * 8}:i64\n"
            f"  %a{k}: i64 = load.i64 %p{k}"
        )
        loads.append(off_expr)
        call_args.append(f"%a{k}")

    loads_str = "\n".join(loads)
    args_str = ", ".join(call_args)

    return f"""import "{target_filename}"

data CASES: i64 [ {flat} ]

fn main() -> i64 {{
entry:
  %tbl: ptr = data CASES
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %boff: i64 = mul.i64 %i, {stride}:i64
  %base: ptr = ptradd.ptr %tbl, %boff
{loads_str}
  %res: i64 = call {fn_name}({args_str})
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""


# ---------------------------------------------------------------------------
# 3. clamp-i64
# ---------------------------------------------------------------------------

def _check_clamp_i64(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    bounds = [(-100, -100), (-100, -10), (-10, 10), (0, 0), (0, 15), (5, 20), (-1000000, 1000000)]
    probes = [-2000000, -101, -100, -50, -11, -10, -1, 0, 1, 5, 10, 15, 16, 20, 21, 2000000]
    cases = [(v, lo, hi) for (lo, hi) in bounds for v in probes]
    driver = _make_i64_table_driver(target_filename, "clamp_i64", 3, cases)

    values, err, elapsed_ms = _run_raw_i64_driver(
        "clamp-i64", driver, len(cases), rigc_bin, patched_target_path, target_filename, timeout_s
    )
    if err is not None:
        return err
    assert values is not None

    for idx, (v, lo, hi) in enumerate(cases):
        expected = max(lo, min(hi, v))
        actual = values[idx]
        if actual != expected:
            return OracleResult(
                check_name="clamp-i64",
                passed=False,
                elapsed_ms=elapsed_ms,
                cases_checked=idx + 1,
                total_cases=len(cases),
                failure_kind="oracle_mismatch",
                summary=f"clamp_i64({v}, {lo}, {hi}) returned {actual}, expected {expected}",
                failing_input={"v": v, "lo": lo, "hi": hi},
                expected=expected,
                actual=actual,
            )

    return OracleResult(
        check_name="clamp-i64",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=len(cases),
        total_cases=len(cases),
        summary=f"All {len(cases)}/{len(cases)} clamp cases matched reference",
    )


# ---------------------------------------------------------------------------
# 4. sum-range
# ---------------------------------------------------------------------------

def _check_sum_range(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    cases = [
        (5, 4), (0, -1), (-3, -5),
        (0, 0), (7, 7), (-4, -4),
        (1, 5), (1, 10), (1, 100), (0, 15),
        (-5, 5), (-10, -1), (-3, 7), (10, 20), (50, 100),
    ]
    for lo in range(-4, 6):
        for hi in range(-4, 8):
            if (lo, hi) not in cases:
                cases.append((lo, hi))

    driver = _make_i64_table_driver(target_filename, "sum_range", 2, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "sum-range", driver, len(cases), rigc_bin, patched_target_path, target_filename, timeout_s
    )
    if err is not None:
        return err
    assert values is not None

    for idx, (lo, hi) in enumerate(cases):
        expected = sum(range(lo, hi + 1)) if lo <= hi else 0
        actual = values[idx]
        if actual != expected:
            return OracleResult(
                check_name="sum-range",
                passed=False,
                elapsed_ms=elapsed_ms,
                cases_checked=idx + 1,
                total_cases=len(cases),
                failure_kind="oracle_mismatch",
                summary=f"sum_range({lo}, {hi}) returned {actual}, expected {expected}",
                failing_input={"lo": lo, "hi": hi},
                expected=expected,
                actual=actual,
            )

    return OracleResult(
        check_name="sum-range",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=len(cases),
        total_cases=len(cases),
        summary=f"All {len(cases)}/{len(cases)} sum_range cases matched reference",
    )


# ---------------------------------------------------------------------------
# 5. pack-rgb24
# ---------------------------------------------------------------------------

def _check_pack_rgb24(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    vals = [0, 1, 15, 128, 255, 256, 257, 511, -1]
    cases = [(r, g, b) for r in vals[:6] for g in vals[:6] for b in vals[:6]]
    # Add high-bit masking edge cases explicitly
    cases.extend([(256, 0, 0), (0, 256, 0), (0, 0, 256), (511, 257, -1), (0x1234, 0x5678, 0x9ABC)])

    driver = _make_i64_table_driver(target_filename, "pack_rgb24", 3, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "pack-rgb24", driver, len(cases), rigc_bin, patched_target_path, target_filename, timeout_s
    )
    if err is not None:
        return err
    assert values is not None

    for idx, (r, g, b) in enumerate(cases):
        expected = ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF)
        actual = values[idx]
        if actual != expected:
            return OracleResult(
                check_name="pack-rgb24",
                passed=False,
                elapsed_ms=elapsed_ms,
                cases_checked=idx + 1,
                total_cases=len(cases),
                failure_kind="oracle_mismatch",
                summary=f"pack_rgb24({r}, {g}, {b}) returned {actual}, expected {expected}",
                failing_input={"r": r, "g": g, "b": b},
                expected=expected,
                actual=actual,
            )

    return OracleResult(
        check_name="pack-rgb24",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=len(cases),
        total_cases=len(cases),
        summary=f"All {len(cases)}/{len(cases)} pack_rgb24 cases matched reference",
    )


# ---------------------------------------------------------------------------
# 6. dot-i64 (memory load + pointer stride loop)
# ---------------------------------------------------------------------------

def _check_dot_i64(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    vec_a = [3, -2, 7, 0, 11, -5, 4, 9, -1, 2, 6, -8, 13, 1, -4, 5]
    vec_b = [4, 5, -1, 99, 2, -3, 8, -2, 7, 6, -5, 3, 2, -9, 1, 10]
    cases = [
        (0, 0, 0),
        (0, 0, -3),
        (0, 0, 1),
        (3, 3, 1),
        (0, 0, 4),
        (2, 5, 4),
        (0, 0, 8),
        (4, 2, 8),
        (0, 0, 16),
    ]
    n = len(cases)
    out_bytes = n * 8
    a_str = ", ".join(str(x) for x in vec_a)
    b_str = ", ".join(str(x) for x in vec_b)
    c_str = ", ".join(str(x) for row in cases for x in row)

    driver = f"""import "{target_filename}"

data VECA: i64 [ {a_str} ]
data VECB: i64 [ {b_str} ]
data SPECS: i64 [ {c_str} ]

fn main() -> i64 {{
entry:
  %va: ptr = data VECA
  %vb: ptr = data VECB
  %sp: ptr = data SPECS
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%i: i64):
  %soff: i64 = mul.i64 %i, 24:i64
  %sb: ptr = ptradd.ptr %sp, %soff
  %oa: i64 = load.i64 %sb
  %p1: ptr = ptradd.ptr %sb, 8:i64
  %ob: i64 = load.i64 %p1
  %p2: ptr = ptradd.ptr %sb, 16:i64
  %len: i64 = load.i64 %p2
  %ba: i64 = mul.i64 %oa, 8:i64
  %bb: i64 = mul.i64 %ob, 8:i64
  %pa: ptr = ptradd.ptr %va, %ba
  %pb: ptr = ptradd.ptr %vb, %bb
  %res: i64 = call dot_i64(%pa, %pb, %len)
  %ooff: i64 = mul.i64 %i, 8:i64
  %slot: ptr = ptradd.ptr %buf, %ooff
  store.i64 %slot, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, {n}:i64
  br %more, loop(%i2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
    values, err, elapsed_ms = _run_raw_i64_driver(
        "dot-i64", driver, n, rigc_bin, patched_target_path, target_filename, timeout_s
    )
    if err is not None:
        return err
    assert values is not None

    for idx, (oa, ob, length) in enumerate(cases):
        if length <= 0:
            expected = 0
        else:
            expected = sum(vec_a[oa + k] * vec_b[ob + k] for k in range(length))
        actual = values[idx]
        if actual != expected:
            return OracleResult(
                check_name="dot-i64",
                passed=False,
                elapsed_ms=elapsed_ms,
                cases_checked=idx + 1,
                total_cases=n,
                failure_kind="oracle_mismatch",
                summary=(
                    f"dot_i64(a[{oa}:{oa+max(0,length)}], b[{ob}:{ob+max(0,length)}], {length}) "
                    f"returned {actual}, expected {expected}"
                ),
                failing_input={
                    "a": vec_a[oa : oa + max(0, length)],
                    "b": vec_b[ob : ob + max(0, length)],
                    "n": length,
                },
                expected=expected,
                actual=actual,
            )

    return OracleResult(
        check_name="dot-i64",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=n,
        total_cases=n,
        summary=f"All {n}/{n} dot_i64 cases matched reference",
    )


# ---------------------------------------------------------------------------
# 7. count-positive (bool -> i64 cast repair check)
# ---------------------------------------------------------------------------

def _check_count_positive(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> OracleResult:
    vals = [-10, -1, 0, 1, 42]
    cases = [(a, b, c) for a in vals for b in vals for c in vals]
    driver = _make_i64_table_driver(target_filename, "count_pos3", 3, cases)
    values, err, elapsed_ms = _run_raw_i64_driver(
        "count-positive", driver, len(cases), rigc_bin, patched_target_path, target_filename, timeout_s
    )
    if err is not None:
        return err
    assert values is not None

    for idx, (a, b, c) in enumerate(cases):
        expected = int(a > 0) + int(b > 0) + int(c > 0)
        actual = values[idx]
        if actual != expected:
            return OracleResult(
                check_name="count-positive",
                passed=False,
                elapsed_ms=elapsed_ms,
                cases_checked=idx + 1,
                total_cases=len(cases),
                failure_kind="oracle_mismatch",
                summary=f"count_pos3({a}, {b}, {c}) returned {actual}, expected {expected}",
                failing_input={"a": a, "b": b, "c": c},
                expected=expected,
                actual=actual,
            )

    return OracleResult(
        check_name="count-positive",
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=len(cases),
        total_cases=len(cases),
        summary=f"All {len(cases)}/{len(cases)} count_pos3 cases matched reference",
    )


def _run_exitcode_driver(
    driver_source: str,
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float,
) -> bool:
    """Compile and execute a minimal exit-code 0/1 Rig Stage-1 driver (zero stdout overhead)."""
    with tempfile.TemporaryDirectory(prefix="rigai_s1_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / target_filename).write_bytes(patched_target_path.read_bytes())
        driver_path = tmp_dir / "_s1_driver.rig"
        driver_path.write_text(driver_source, encoding="utf-8")
        bin_path = tmp_dir / "s1_bin"
        comp = compile_rig(
            rigc_bin,
            driver_path,
            bin_path,
            stack_guard=True,
            timeout_s=min(2.0, max(0.5, timeout_s * 5.0)),
        )
        if not comp.ok:
            return False
        run_dir = tmp_dir / "run"
        run_dir.mkdir()
        run_res = run_sandboxed_binary(bin_path, run_dir, timeout_s=timeout_s)
        return run_res.ok


def _make_single_i64_exitcode_driver(
    target_filename: str,
    fn_name: str,
    args: tuple[int, ...],
    expected: int,
    *,
    ret_bool: bool = False,
) -> str:
    def _i64_s(v: int) -> str:
        x = int(v) & 0xFFFFFFFFFFFFFFFF
        if x >= 0x8000000000000000:
            x -= 0x10000000000000000
        return f"{x}:i64"

    arg_s = ", ".join(_i64_s(v) for v in args)
    if ret_bool:
        exp_i = 1 if expected else 0
        call_block = (
            f"  %rb: bool = call {fn_name}({arg_s})\n"
            f"  %r: i64 = zext.i64 %rb\n"
            f"  %ok: bool = eq.i64 %r, {exp_i}:i64"
        )
    else:
        call_block = (
            f"  %r: i64 = call {fn_name}({arg_s})\n"
            f"  %ok: bool = eq.i64 %r, {_i64_s(expected)}"
        )
    return f"""import "{target_filename}"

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


def _stage1_chunk_index_16(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    failing: OracleResult,
    timeout_s: float,
) -> bool:
    inp = failing.failing_input
    if not isinstance(inp, dict) or not {"x", "y", "z"}.issubset(inp) or failing.expected is None:
        return _check_chunk_index_16(rigc_bin, patched_target_path, target_filename, timeout_s).passed
    drv = _make_single_i64_exitcode_driver(
        target_filename,
        "chunk_index",
        (int(inp["x"]), int(inp["y"]), int(inp["z"])),
        int(failing.expected),
    )
    return _run_exitcode_driver(drv, rigc_bin, patched_target_path, target_filename, timeout_s)


def _stage1_clamp_i64(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    failing: OracleResult,
    timeout_s: float,
) -> bool:
    inp = failing.failing_input
    if not isinstance(inp, dict) or not {"v", "lo", "hi"}.issubset(inp) or failing.expected is None:
        return _check_clamp_i64(rigc_bin, patched_target_path, target_filename, timeout_s).passed
    drv = _make_single_i64_exitcode_driver(
        target_filename,
        "clamp_i64",
        (int(inp["v"]), int(inp["lo"]), int(inp["hi"])),
        int(failing.expected),
    )
    return _run_exitcode_driver(drv, rigc_bin, patched_target_path, target_filename, timeout_s)


def _stage1_sum_range(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    failing: OracleResult,
    timeout_s: float,
) -> bool:
    inp = failing.failing_input
    if not isinstance(inp, dict) or not {"lo", "hi"}.issubset(inp) or failing.expected is None:
        return _check_sum_range(rigc_bin, patched_target_path, target_filename, timeout_s).passed
    drv = _make_single_i64_exitcode_driver(
        target_filename,
        "sum_range",
        (int(inp["lo"]), int(inp["hi"])),
        int(failing.expected),
    )
    return _run_exitcode_driver(drv, rigc_bin, patched_target_path, target_filename, timeout_s)


def _stage1_pack_rgb24(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    failing: OracleResult,
    timeout_s: float,
) -> bool:
    inp = failing.failing_input
    if not isinstance(inp, dict) or not {"r", "g", "b"}.issubset(inp) or failing.expected is None:
        return _check_pack_rgb24(rigc_bin, patched_target_path, target_filename, timeout_s).passed
    drv = _make_single_i64_exitcode_driver(
        target_filename,
        "pack_rgb24",
        (int(inp["r"]), int(inp["g"]), int(inp["b"])),
        int(failing.expected),
    )
    return _run_exitcode_driver(drv, rigc_bin, patched_target_path, target_filename, timeout_s)


def _stage1_count_positive(
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    failing: OracleResult,
    timeout_s: float,
) -> bool:
    inp = failing.failing_input
    if not isinstance(inp, dict) or not {"a", "b", "c"}.issubset(inp) or failing.expected is None:
        return _check_count_positive(rigc_bin, patched_target_path, target_filename, timeout_s).passed
    drv = _make_single_i64_exitcode_driver(
        target_filename,
        "count_pos3",
        (int(inp["a"]), int(inp["b"]), int(inp["c"])),
        int(failing.expected),
    )
    return _run_exitcode_driver(drv, rigc_bin, patched_target_path, target_filename, timeout_s)


_check_chunk_index_16.stage1_check = _stage1_chunk_index_16  # type: ignore[attr-defined]
_check_clamp_i64.stage1_check = _stage1_clamp_i64  # type: ignore[attr-defined]
_check_sum_range.stage1_check = _stage1_sum_range  # type: ignore[attr-defined]
_check_pack_rgb24.stage1_check = _stage1_pack_rgb24  # type: ignore[attr-defined]
_check_count_positive.stage1_check = _stage1_count_positive  # type: ignore[attr-defined]


ORACLE_REGISTRY: dict[str, OracleFunc] = {
    "chunk-index-16": _check_chunk_index_16,
    "voxel-face-mask": _check_voxel_face_mask,
    "clamp-i64": _check_clamp_i64,
    "sum-range": _check_sum_range,
    "pack-rgb24": _check_pack_rgb24,
    "dot-i64": _check_dot_i64,
    "count-positive": _check_count_positive,
}


def run_oracle(
    check_name: str,
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    timeout_s: float = 2.0,
) -> OracleResult:
    import rigai.oracles_v2  # noqa: F401  Ensure v2 oracles are registered.

    fn = ORACLE_REGISTRY.get(check_name)
    if fn is None:
        raise VerifierInfraError(
            f"Unknown acceptance check '{check_name}' "
            f"(available: {sorted(ORACLE_REGISTRY.keys())})"
        )
    return fn(rigc_bin, patched_target_path, target_filename, timeout_s)


def run_stage1_oracle(
    check_name: str,
    rigc_bin: Path,
    patched_target_path: Path,
    target_filename: str,
    failing_result: OracleResult,
    *,
    timeout_s: float = 0.06,
) -> bool:
    """Fast Stage-1 single-counterexample filter for RigSolver.

    Runs ONLY the single failing counterexample when supported by the oracle, with a
    tight timeout so infinite-loop mutations are rejected rapidly. Never grants final
    approval on its own: every survivor MUST pass full Stage-2 `run_oracle`.
    """
    import rigai.oracles_v2  # noqa: F401  Ensure v2 oracles are registered.

    fn = ORACLE_REGISTRY.get(check_name)
    if fn is None:
        return False
    s1 = getattr(fn, "stage1_check", None)
    try:
        if s1 is not None:
            return bool(s1(rigc_bin, patched_target_path, target_filename, failing_result, timeout_s))
        return bool(fn(rigc_bin, patched_target_path, target_filename, timeout_s).passed)
    except VerifierInfraError:
        return False
