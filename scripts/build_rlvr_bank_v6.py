#!/usr/bin/env python3
"""Build `data/rig_rlvr_bank_v6.jsonl`: a broad, hard, non-saturating executable problem bank
for Phase 4 Milestone 2 (§8.3 Solver-Bridged RLVR) targeting the exact hard strata where
1.5B and 7B still leave headroom:
  - Stateful/nested `cfg_loop` (base digits, integer roots, generalized Collatz/recurrences, divisors, GCD)
  - Hard `mem_ptr` (two-pointer dedup/filter/rotate/swap-halves, Kadane, binary search, sliding window, max adj gap)
  - Hard `int_bit` (variable-shift 64/32 rotates, bitfield pack/extract, saturating arith, next-pow2/log2)
  - Hard `float_simd` & `num_quant` (Horner+clamp, f32x4 vector math, arbitrary-n f32x8+tail, signed-i8 affine dequant/quant, 2-pass FP32 norm)
  - Multi-function helper DAGs & 1D/2D Wave-2 GPU kernels (`kernel fn`)

Every problem:
  1. Uses an independent self-contained multi-case Rig oracle (`oracle_kind == "custom_driver"`).
  2. Is compiled & verified with a reference body on unified Wave 2 `rigc @ 7af3215` (and its stub MUST fail!).
  3. Is strictly verified disjoint from `FORBIDDEN_EVAL_NAMES_V4`, `h4_*`, and `riginfer_*`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import compile_rig, default_rigc_bin, run_sandboxed_binary  # noqa: E402
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4  # noqa: E402
from rigai.rig_source import replace_function_body  # noqa: E402
from rigai.tasks_v3_common import default_stub_for  # noqa: E402


def _f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _f32_from_bits(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _s64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def _i64_scalar_driver(
    fn_name: str,
    fname: str,
    param_types: list[str],
    ret_ty: str,
    cases: list[tuple[list[int], int]],
    is_bool: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a Rig oracle driver that calls `fn_name` on each case and prints raw i64s."""
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (args, exp) in enumerate(cases):
        arg_lits = []
        for a, ty in zip(args, param_types):
            if ty == "bool":
                arg_lits.append(f"{1 if a else 0}:bool")
            elif ty == "i32":
                arg_lits.append(f"{_s32(a)}:i32")
            else:
                arg_lits.append(f"{_s64(a)}:i64")
        lines.append(f"  %r{ci}: {ret_ty} = call {fn_name}({', '.join(arg_lits)})")
        if ret_ty == "i64":
            vname = f"%r{ci}"
        elif ret_ty == "bool":
            lines.append(f"  %o{ci}: i64 = zext.i64 %r{ci}")
            vname = f"%o{ci}"
        elif ret_ty == "i32":
            lines.append(f"  %o{ci}: i64 = sext.i64 %r{ci}")
            vname = f"%o{ci}"
        else:
            raise ValueError(ret_ty)
        lines.append(f"  call _emit({vname})")
        out_cases.append({"args": args, "expected": int(exp)})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _f32_scalar_driver(
    fn_name: str,
    fname: str,
    param_types: list[str],
    cases: list[tuple[list[float], float]],
    tol: float = 1e-4,
) -> tuple[str, list[dict[str, Any]]]:
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (args, exp) in enumerate(cases):
        arg_lits = []
        for a, ty in zip(args, param_types):
            if ty == "f32":
                arg_lits.append(f"{float(a):.6f}:f32")
            elif ty == "i64":
                arg_lits.append(f"{int(a)}:i64")
            elif ty == "i32":
                arg_lits.append(f"{int(a)}:i32")
            else:
                raise ValueError(ty)
        lines.append(f"  %r{ci}: f32 = call {fn_name}({', '.join(arg_lits)})")
        lines.append(f"  %b{ci}: i32 = bitcast.i32 %r{ci}")
        lines.append(f"  %o{ci}: i64 = sext.i64 %b{ci}")
        lines.append(f"  call _emit(%o{ci})")
        out_cases.append({"args": args, "expected_f32": float(exp), "tol": tol})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _arr_i64_ret_driver(
    fn_name: str,
    fname: str,
    extra_params: list[tuple[str, str]],
    cases: list[tuple[list[int], list[int], int]],
) -> tuple[str, list[dict[str, Any]]]:
    """cases: (arr, extra_args, expected_i64)."""
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (arr, extras, exp) in enumerate(cases):
        n = len(arr)
        alloc_n = max(1, n) * 8
        lines.append(f"  %buf{ci}: ptr = alloca {alloc_n}:i64")
        for idx, val in enumerate(arr):
            lines.append(f"  %p{ci}_{idx}: ptr = elem_ptr.i64 %buf{ci}, {idx}:i64")
            lines.append(f"  store.i64 %p{ci}_{idx}, {_s64(val)}:i64")
        call_args = [f"%buf{ci}", f"{n}:i64"]
        for ev, (_, ety) in zip(extras, extra_params):
            call_args.append(f"{ev}:{ety}")
        lines.append(f"  %r{ci}: i64 = call {fn_name}({', '.join(call_args)})")
        lines.append(f"  call _emit(%r{ci})")
        out_cases.append({"arr": arr, "extras": extras, "expected": int(exp)})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _arr_i64_inplace_driver(
    fn_name: str,
    fname: str,
    extra_params: list[tuple[str, str]],
    cases: list[tuple[list[int], list[int], list[int]]],
    returns_i64: bool = False,
    exp_rets: list[int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (arr, extras, exp_arr) in enumerate(cases):
        n = len(arr)
        alloc_n = max(1, n) * 8
        lines.append(f"  %buf{ci}: ptr = alloca {alloc_n}:i64")
        for idx, val in enumerate(arr):
            lines.append(f"  %p{ci}_{idx}: ptr = elem_ptr.i64 %buf{ci}, {idx}:i64")
            lines.append(f"  store.i64 %p{ci}_{idx}, {_s64(val)}:i64")
        call_args = [f"%buf{ci}", f"{n}:i64"]
        for ev, (_, ety) in zip(extras, extra_params):
            call_args.append(f"{ev}:{ety}")
        if returns_i64:
            lines.append(f"  %rv{ci}: i64 = call {fn_name}({', '.join(call_args)})")
            lines.append(f"  call _emit(%rv{ci})")
            out_cases.append({"arr": arr, "extras": extras, "expected": int(exp_rets[ci]) if exp_rets else len(exp_arr)})
        else:
            lines.append(f"  call {fn_name}({', '.join(call_args)})")
        for idx, ev in enumerate(exp_arr):
            lines.append(f"  %q{ci}_{idx}: ptr = elem_ptr.i64 %buf{ci}, {idx}:i64")
            lines.append(f"  %v{ci}_{idx}: i64 = load.i64 %q{ci}_{idx}")
            lines.append(f"  call _emit(%v{ci}_{idx})")
            out_cases.append({"arr": arr, "idx": idx, "expected": int(ev)})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _arr_i64_dst_driver(
    fn_name: str,
    fname: str,
    extra_params: list[tuple[str, str]],
    cases: list[tuple[list[int], list[int], list[int]]],
) -> tuple[str, list[dict[str, Any]]]:
    """fn(dst: ptr, src: ptr, n: i64, extras...) -> i64 (written count)."""
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (arr, extras, exp_dst) in enumerate(cases):
        n = len(arr)
        alloc_n = max(1, n) * 8
        lines.append(f"  %src{ci}: ptr = alloca {alloc_n}:i64")
        lines.append(f"  %dst{ci}: ptr = alloca {alloc_n}:i64")
        for idx, val in enumerate(arr):
            lines.append(f"  %ps{ci}_{idx}: ptr = elem_ptr.i64 %src{ci}, {idx}:i64")
            lines.append(f"  store.i64 %ps{ci}_{idx}, {_s64(val)}:i64")
        call_args = [f"%dst{ci}", f"%src{ci}", f"{n}:i64"]
        for ev, (_, ety) in zip(extras, extra_params):
            call_args.append(f"{ev}:{ety}")
        lines.append(f"  %cnt{ci}: i64 = call {fn_name}({', '.join(call_args)})")
        lines.append(f"  call _emit(%cnt{ci})")
        out_cases.append({"arr": arr, "extras": extras, "expected": len(exp_dst)})
        for idx, ev in enumerate(exp_dst):
            lines.append(f"  %pd{ci}_{idx}: ptr = elem_ptr.i64 %dst{ci}, {idx}:i64")
            lines.append(f"  %vd{ci}_{idx}: i64 = load.i64 %pd{ci}_{idx}")
            lines.append(f"  call _emit(%vd{ci}_{idx})")
            out_cases.append({"arr": arr, "idx": idx, "expected": int(ev)})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _f32_arr_reduce_driver(
    fn_name: str,
    fname: str,
    n_arrays: int,
    cases: list[tuple[list[list[float]], float]],
    tol: float = 1e-3,
) -> tuple[str, list[dict[str, Any]]]:
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (arrs, exp) in enumerate(cases):
        n = len(arrs[0])
        alloc_n = max(1, n) * 4
        ptrs = []
        for ai in range(n_arrays):
            lines.append(f"  %b{ci}_{ai}: ptr = alloca {alloc_n}:i64")
            for idx, val in enumerate(arrs[ai]):
                lines.append(f"  %p{ci}_{ai}_{idx}: ptr = elem_ptr.f32 %b{ci}_{ai}, {idx}:i64")
                lines.append(f"  store.f32 %p{ci}_{ai}_{idx}, {float(val):.6f}:f32")
            ptrs.append(f"%b{ci}_{ai}")
        lines.append(f"  %r{ci}: f32 = call {fn_name}({', '.join(ptrs)}, {n}:i64)")
        lines.append(f"  %bi{ci}: i32 = bitcast.i32 %r{ci}")
        lines.append(f"  %o{ci}: i64 = sext.i64 %bi{ci}")
        lines.append(f"  call _emit(%o{ci})")
        out_cases.append({"n": n, "expected_f32": float(exp), "tol": tol})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _q8_dequant_driver(
    fn_name: str,
    fname: str,
    cases: list[tuple[list[int], float, float, list[float]]],
    with_zero: bool = False,
    tol: float = 1e-3,
) -> tuple[str, list[dict[str, Any]]]:
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (qbytes, scale, zp, exp_out) in enumerate(cases):
        n = len(qbytes)
        lines.append(f"  %src{ci}: ptr = alloca {max(1, n)}:i64")
        lines.append(f"  %dst{ci}: ptr = alloca {max(1, n) * 4}:i64")
        for idx, qb in enumerate(qbytes):
            lines.append(f"  %ps{ci}_{idx}: ptr = ptradd.ptr %src{ci}, {idx}:i64")
            lines.append(f"  store8.i64 %ps{ci}_{idx}, {qb & 0xFF}:i64")
        if with_zero:
            lines.append(f"  call {fn_name}(%dst{ci}, %src{ci}, {n}:i64, {scale:.6f}:f32, {zp:.6f}:f32)")
        else:
            lines.append(f"  call {fn_name}(%dst{ci}, %src{ci}, {n}:i64, {scale:.6f}:f32)")
        for idx, ev in enumerate(exp_out):
            lines.append(f"  %pd{ci}_{idx}: ptr = elem_ptr.f32 %dst{ci}, {idx}:i64")
            lines.append(f"  %vf{ci}_{idx}: f32 = load.f32 %pd{ci}_{idx}")
            lines.append(f"  %vi{ci}_{idx}: i32 = bitcast.i32 %vf{ci}_{idx}")
            lines.append(f"  %vo{ci}_{idx}: i64 = sext.i64 %vi{ci}_{idx}")
            lines.append(f"  call _emit(%vo{ci}_{idx})")
            out_cases.append({"n": n, "idx": idx, "expected_f32": float(ev), "tol": tol})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _f32_inplace_driver(
    fn_name: str,
    fname: str,
    cases: list[tuple[list[float], list[float]]],
    extra_f32: list[float] | None = None,
    tol: float = 1e-3,
) -> tuple[str, list[dict[str, Any]]]:
    lines = [
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (arr, exp_out) in enumerate(cases):
        n = len(arr)
        lines.append(f"  %buf{ci}: ptr = alloca {max(1, n) * 4}:i64")
        for idx, val in enumerate(arr):
            lines.append(f"  %p{ci}_{idx}: ptr = elem_ptr.f32 %buf{ci}, {idx}:i64")
            lines.append(f"  store.f32 %p{ci}_{idx}, {float(val):.6f}:f32")
        if extra_f32 is not None:
            lines.append(f"  call {fn_name}(%buf{ci}, {n}:i64, {extra_f32[ci]:.6f}:f32)")
        else:
            lines.append(f"  call {fn_name}(%buf{ci}, {n}:i64)")
        for idx, ev in enumerate(exp_out):
            lines.append(f"  %q{ci}_{idx}: ptr = elem_ptr.f32 %buf{ci}, {idx}:i64")
            lines.append(f"  %vf{ci}_{idx}: f32 = load.f32 %q{ci}_{idx}")
            lines.append(f"  %vi{ci}_{idx}: i32 = bitcast.i32 %vf{ci}_{idx}")
            lines.append(f"  %vo{ci}_{idx}: i64 = sext.i64 %vi{ci}_{idx}")
            lines.append(f"  call _emit(%vo{ci}_{idx})")
            out_cases.append({"n": n, "idx": idx, "expected_f32": float(ev), "tol": tol})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def _kern_1d_f32_driver(
    fn_name: str,
    fname: str,
    cases: list[tuple[list[float], list[float], float, list[float]]],
    tol: float = 1e-3,
) -> tuple[str, list[dict[str, Any]]]:
    lines = [
        'import "std/kcpu.rig"',
        f'import "{fname}"',
        'fn _emit(%v: i64) -> void {',
        'entry:',
        '  %p: ptr = alloca 8:i64',
        '  store.i64 %p, %v',
        '  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64',
        '  ret',
        '}',
        "fn main() -> i64 {",
        "entry:",
    ]
    out_cases: list[dict[str, Any]] = []
    for ci, (a, b, alpha, exp_out) in enumerate(cases):
        n = len(a)
        lines.append(f"  %out{ci}: ptr = alloca {max(1, n) * 4}:i64")
        lines.append(f"  %a{ci}: ptr = alloca {max(1, n) * 4}:i64")
        lines.append(f"  %b{ci}: ptr = alloca {max(1, n) * 4}:i64")
        for idx in range(n):
            lines.append(f"  %pa{ci}_{idx}: ptr = elem_ptr.f32 %a{ci}, {idx}:i64")
            lines.append(f"  store.f32 %pa{ci}_{idx}, {a[idx]:.6f}:f32")
            lines.append(f"  %pb{ci}_{idx}: ptr = elem_ptr.f32 %b{ci}, {idx}:i64")
            lines.append(f"  store.f32 %pb{ci}_{idx}, {b[idx]:.6f}:f32")
        gx = ((n + 63) // 64)
        lines.append(f"  %pc{ci}: ptr = alloca 128:i64")
        lines.append(f"  store.ptr %pc{ci}, %out{ci}")
        lines.append(f"  %pc{ci}_1: ptr = ptradd.ptr %pc{ci}, 8:i64")
        lines.append(f"  store.ptr %pc{ci}_1, %a{ci}")
        lines.append(f"  %pc{ci}_2: ptr = ptradd.ptr %pc{ci}, 16:i64")
        lines.append(f"  store.ptr %pc{ci}_2, %b{ci}")
        lines.append(f"  %pc{ci}_3: ptr = ptradd.ptr %pc{ci}, 24:i64")
        lines.append(f"  store.f32 %pc{ci}_3, {alpha:.6f}:f32")
        lines.append(f"  %pc{ci}_4: ptr = ptradd.ptr %pc{ci}, 32:i64")
        lines.append(f"  store.i64 %pc{ci}_4, {n}:i64")
        lines.append(f"  %st{ci}: i64 = cpu_dispatch {fn_name}, %pc{ci}, {gx}:i64, 1:i64, 1:i64")
        for idx, ev in enumerate(exp_out):
            lines.append(f"  %po{ci}_{idx}: ptr = elem_ptr.f32 %out{ci}, {idx}:i64")
            lines.append(f"  %vf{ci}_{idx}: f32 = load.f32 %po{ci}_{idx}")
            lines.append(f"  %vi{ci}_{idx}: i32 = bitcast.i32 %vf{ci}_{idx}")
            lines.append(f"  %vo{ci}_{idx}: i64 = sext.i64 %vi{ci}_{idx}")
            lines.append(f"  call _emit(%vo{ci}_{idx})")
            out_cases.append({"n": n, "idx": idx, "expected_f32": float(ev), "tol": tol})
    lines.append("  ret 0:i64")
    lines.append("}")
    return "\n".join(lines) + "\n", out_cases


def build_problems(seed: int = 202604) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    probs: list[dict[str, Any]] = []
    uid = 0

    def _next_id(prefix: str) -> tuple[str, str]:
        nonlocal uid
        uid += 1
        pid = f"v6rl_{prefix}_{uid:04d}"
        fn = f"v6rl_{prefix}_{uid:04d}"
        assert fn not in FORBIDDEN_EVAL_NAMES_V4
        return pid, fn

    # 1. Base-B digit sum / count / max digit (cfg_loop, 40 probs)
    for k in range(40):
        base = rng.choice([2, 3, 5, 7, 8, 10, 12, 16])
        mode = k % 3  # 0=sum, 1=count, 2=max_digit
        pid, fn = _next_id("digits")
        fname = f"{pid}.rig"
        xs = [0, 1, base - 1, base, base * base + 3, rng.randint(20, 50000), -rng.randint(10, 500)]
        cases = []
        for x in xs:
            if x <= 0:
                exp = 1 if (mode == 1 and x == 0) else 0
            else:
                t, s, c, mx = x, 0, 0, 0
                while t > 0:
                    d = t % base
                    s += d
                    c += 1
                    mx = max(mx, d)
                    t //= base
                exp = [s, c, mx][mode]
            cases.append(([x], exp))
        drv, oc = _i64_scalar_driver(fn, fname, ["i64"], "i64", cases)
        if mode == 0:
            contract = f"Return the sum of base-{base} digits of %n. Return 0 if %n <= 0."
            ref = f"""entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(%n, 0:i64)
loop(%x: i64, %acc: i64):
  %z: bool = le.i64 %x, 0:i64
  br %z, done(%acc), step(%x, %acc)
step(%x1: i64, %a1: i64):
  %d: i64 = rem.i64 %x1, {base}:i64
  %a2: i64 = add.i64 %a1, %d
  %x2: i64 = div.i64 %x1, {base}:i64
  br loop(%x2, %a2)
done(%out: i64):
  ret %out"""
        elif mode == 1:
            contract = f"Return the number of base-{base} digits of %n (return 1 if %n == 0, and 0 if %n < 0)."
            ref = f"""entry:
  %neg: bool = lt.i64 %n, 0:i64
  br %neg, done(0:i64), chk0
chk0:
  %isz: bool = eq.i64 %n, 0:i64
  br %isz, done(1:i64), loop(%n, 0:i64)
loop(%x: i64, %cnt: i64):
  %z: bool = le.i64 %x, 0:i64
  br %z, done(%cnt), step(%x, %cnt)
step(%x1: i64, %c1: i64):
  %x2: i64 = div.i64 %x1, {base}:i64
  %c2: i64 = add.i64 %c1, 1:i64
  br loop(%x2, %c2)
done(%out: i64):
  ret %out"""
        else:
            contract = f"Return the largest base-{base} digit of %n. Return 0 if %n <= 0."
            ref = f"""entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(%n, 0:i64)
loop(%x: i64, %mx: i64):
  %z: bool = le.i64 %x, 0:i64
  br %z, done(%mx), step(%x, %mx)
step(%x1: i64, %m1: i64):
  %d: i64 = rem.i64 %x1, {base}:i64
  %m2: i64 = max.i64 %m1, %d
  %x2: i64 = div.i64 %x1, {base}:i64
  br loop(%x2, %m2)
done(%out: i64):
  ret %out"""
        probs.append({
            "prob_id": pid, "family": "v6rl_cfg_digits", "fn_name": fn,
            "params": [["%n", "i64"]], "ret": "i64", "effects": ["pure", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": f"base-{base} digit loop",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 2. Integer floor sqrt / triangular inverse / divisor sum (cfg_loop, 40 probs)
    for k in range(40):
        mode = k % 3
        pid, fn = _next_id("numloop")
        fname = f"{pid}.rig"
        if mode == 0:
            c = rng.choice([1, 2, 3])
            xs = [-5, 0, 1, 2, 4, 8, 9, 15, 25, 100, rng.randint(200, 5000)]
            cases = []
            for x in xs:
                if x <= 0:
                    exp = 0
                else:
                    r = 0
                    while (r + 1) * (r + 1) * c <= x:
                        r += 1
                    exp = r
                cases.append(([x], exp))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64"], "i64", cases)
            contract = f"Return the largest non-negative integer r such that {c} * r * r <= %n (return 0 if %n <= 0)."
            ref = f"""entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(0:i64)
loop(%r: i64):
  %rn: i64 = add.i64 %r, 1:i64
  %sq: i64 = mul.i64 %rn, %rn
  %val: i64 = mul.i64 %sq, {c}:i64
  %ok: bool = le.i64 %val, %n
  br %ok, loop(%rn), done(%r)
done(%out: i64):
  ret %out"""
        elif mode == 1:
            xs = [-1, 0, 1, 2, 6, 12, 28, 36, rng.randint(40, 200)]
            cases = []
            for x in xs:
                exp = 0 if x <= 0 else sum(d for d in range(1, x + 1) if x % d == 0)
                cases.append(([x], exp))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64"], "i64", cases)
            contract = "Return the sum of all positive divisors of %n (including 1 and %n). Return 0 if %n <= 0."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(1:i64, 0:i64)
loop(%d: i64, %s: i64):
  %gt: bool = gt.i64 %d, %n
  br %gt, done(%s), step(%d, %s)
step(%d1: i64, %s1: i64):
  %rm: i64 = rem.i64 %n, %d1
  %z: bool = eq.i64 %rm, 0:i64
  %addv: i64 = select.i64 %z, %d1, 0:i64
  %s2: i64 = add.i64 %s1, %addv
  %d2: i64 = add.i64 %d1, 1:i64
  br loop(%d2, %s2)
done(%out: i64):
  ret %out"""
        else:
            a_coef = rng.choice([2, 3])
            b_coef = rng.choice([1, 2])
            mod_v = rng.choice([97, 1000, 10007])
            xs = [0, 1, 2, 5, 10, rng.randint(12, 25)]
            cases = []
            for x in xs:
                if x <= 0:
                    exp = 0
                elif x == 1:
                    exp = 1 % mod_v
                else:
                    p0, p1 = 0, 1
                    for _ in range(2, x + 1):
                        p0, p1 = p1, (a_coef * p1 + b_coef * p0) % mod_v
                    exp = p1
                cases.append(([x], exp))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64"], "i64", cases)
            contract = (
                f"Compute recurrence F(0)=0, F(1)=1, F(k)=({a_coef}*F(k-1) + {b_coef}*F(k-2)) mod {mod_v} "
                f"and return F(%n). Return 0 if %n <= 0."
            )
            ref = f"""entry:
  %le0: bool = le.i64 %n, 0:i64
  br %le0, done(0:i64), chk1
chk1:
  %is1: bool = eq.i64 %n, 1:i64
  br %is1, done(1:i64), loop(2:i64, 0:i64, 1:i64)
loop(%i: i64, %p0: i64, %p1: i64):
  %gt: bool = gt.i64 %i, %n
  br %gt, done(%p1), step(%i, %p0, %p1)
step(%i1: i64, %a0: i64, %a1: i64):
  %t1: i64 = mul.i64 %a1, {a_coef}:i64
  %t2: i64 = mul.i64 %a0, {b_coef}:i64
  %sm: i64 = add.i64 %t1, %t2
  %nx: i64 = rem.i64 %sm, {mod_v}:i64
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %a1, %nx)
done(%out: i64):
  ret %out"""
        probs.append({
            "prob_id": pid, "family": "v6rl_cfg_numloop", "fn_name": fn,
            "params": [["%n", "i64"]], "ret": "i64", "effects": ["pure", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "stateful integer loop",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 3. GCD + Euclidean steps / Collatz-like bounded loop (cfg_loop, 36 probs)
    for k in range(36):
        mode = k % 2
        pid, fn = _next_id("euclid")
        fname = f"{pid}.rig"
        if mode == 0:
            pairs = [(48, 18), (18, 48), (100, 25), (17, 13), (0, 7), (9, 0), (rng.randint(50, 400), rng.randint(10, 90))]
            cases = []
            for a, b in pairs:
                x, y, st = abs(a), abs(b), 0
                while y != 0:
                    x, y = y, x % y
                    st += 1
                cases.append(([a, b], st if k % 4 == 0 else x))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64", "i64"], "i64", cases)
            if k % 4 == 0:
                contract = "Return the number of Euclidean modulo iterations (`a, b = b, a % b`) until `b == 0` on `abs(%a), abs(%b)`."
                ref = """entry:
  %aa: i64 = abs.i64 %a
  %bb: i64 = abs.i64 %b
  br loop(%aa, %bb, 0:i64)
loop(%x: i64, %y: i64, %st: i64):
  %z: bool = eq.i64 %y, 0:i64
  br %z, done(%st), step(%x, %y, %st)
step(%x1: i64, %y1: i64, %s1: i64):
  %r: i64 = rem.i64 %x1, %y1
  %s2: i64 = add.i64 %s1, 1:i64
  br loop(%y1, %r, %s2)
done(%out: i64):
  ret %out"""
            else:
                contract = "Return the greatest common divisor of `abs(%a)` and `abs(%b)` (if one is 0 return the other)."
                ref = """entry:
  %aa: i64 = abs.i64 %a
  %bb: i64 = abs.i64 %b
  br loop(%aa, %bb)
loop(%x: i64, %y: i64):
  %z: bool = eq.i64 %y, 0:i64
  br %z, done(%x), step(%x, %y)
step(%x1: i64, %y1: i64):
  %r: i64 = rem.i64 %x1, %y1
  br loop(%y1, %r)
done(%out: i64):
  ret %out"""
            params = [["%a", "i64"], ["%b", "i64"]]
        else:
            # Collatz steps with max_steps cap
            xs = [0, 1, 2, 3, 6, 7, 15, 27]
            cases = []
            for x in xs:
                if x <= 1:
                    exp = 0
                else:
                    v, st = x, 0
                    while v > 1 and st < 200:
                        v = v // 2 if v % 2 == 0 else 3 * v + 1
                        st += 1
                    exp = st
                cases.append(([x], exp))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64"], "i64", cases)
            contract = "Return the number of Collatz steps (`n/2` if even else `3*n+1`) to reach 1, capped at 200 steps (return 0 if %n <= 1)."
            ref = """entry:
  %le1: bool = le.i64 %n, 1:i64
  br %le1, done(0:i64), loop(%n, 0:i64)
loop(%v: i64, %st: i64):
  %d1: bool = le.i64 %v, 1:i64
  %d2: bool = ge.i64 %st, 200:i64
  %stop: bool = or.bool %d1, %d2
  br %stop, done(%st), step(%v, %st)
step(%v1: i64, %s1: i64):
  %bit: i64 = and.i64 %v1, 1:i64
  %isev: bool = eq.i64 %bit, 0:i64
  %half: i64 = div.i64 %v1, 2:i64
  %t3: i64 = mul.i64 %v1, 3:i64
  %oddv: i64 = add.i64 %t3, 1:i64
  %vn: i64 = select.i64 %isev, %half, %oddv
  %s2: i64 = add.i64 %s1, 1:i64
  br loop(%vn, %s2)
done(%out: i64):
  ret %out"""
            params = [["%n", "i64"]]
        probs.append({
            "prob_id": pid, "family": "v6rl_cfg_euclid", "fn_name": fn,
            "params": params, "ret": "i64", "effects": ["pure", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "iterative convergence loop",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 4. Variable-shift 64-bit / 32-bit rotates & bitfield ops (int_bit, 45 probs)
    for k in range(45):
        mode = k % 3
        pid, fn = _next_id("bit")
        fname = f"{pid}.rig"
        if mode == 0:
            is_left = (k % 2 == 0)
            xs = [
                (0x123456789ABCDEF0, 0), (0x123456789ABCDEF0, 4), (0x123456789ABCDEF0, 63),
                (-1, 13), (1, 1), (-9223372036854775808, 1), (rng.randint(0, 1 << 60), rng.randint(1, 63)),
            ]
            cases = []
            for x, r in xs:
                u = x & ((1 << 64) - 1)
                s = r & 63
                res = ((u << s) | (u >> ((64 - s) & 63))) if is_left else ((u >> s) | (u << ((64 - s) & 63)))
                cases.append(([x, r], _s64(res)))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64", "i64"], "i64", cases)
            dstr = "left" if is_left else "right"
            contract = f"Rotate the 64 bits of %x {dstr} by (%r & 63) bit positions (unsigned bit rotation)."
            if is_left:
                ref = """entry:
  %s: i64 = and.i64 %r, 63:i64
  %ns: i64 = sub.i64 0:i64, %s
  %rs: i64 = and.i64 %ns, 63:i64
  %lo: i64 = shl.i64 %x, %s
  %hi: i64 = shr.i64 %x, %rs
  %res: i64 = or.i64 %lo, %hi
  ret %res"""
            else:
                ref = """entry:
  %s: i64 = and.i64 %r, 63:i64
  %ns: i64 = sub.i64 0:i64, %s
  %ls: i64 = and.i64 %ns, 63:i64
  %lo: i64 = shr.i64 %x, %s
  %hi: i64 = shl.i64 %x, %ls
  %res: i64 = or.i64 %lo, %hi
  ret %res"""
            params, ret_ty = [["%x", "i64"], ["%r", "i64"]], "i64"
        elif mode == 1:
            # Align up to power-of-two alignment %align (assume %align is power of 2 >= 1)
            xs = [(0, 16), (1, 16), (16, 16), (17, 16), (31, 8), (64, 64), (rng.randint(1, 1000), rng.choice([4, 8, 16, 32, 64]))]
            cases = [([x, a], (x + a - 1) & ~(a - 1)) for x, a in xs]
            drv, oc = _i64_scalar_driver(fn, fname, ["i64", "i64"], "i64", cases)
            contract = "Round %x up to the next multiple of power-of-two %align (assume %align is a power of 2 >= 1 and %x >= 0)."
            ref = """entry:
  %m1: i64 = sub.i64 %align, 1:i64
  %sum: i64 = add.i64 %x, %m1
  %nmask: i64 = xor.i64 %m1, -1:i64
  %res: i64 = and.i64 %sum, %nmask
  ret %res"""
            params, ret_ty = [["%x", "i64"], ["%align", "i64"]], "i64"
        else:
            # Unsigned clamp using Wave 2 uclamp.i64 or next power of 2
            lo = rng.choice([0, 4, 16, 100])
            hi = rng.choice([255, 1024, 65535])
            xs = [0, 1, lo - 1 if lo > 0 else 0, lo, (lo + hi) // 2, hi, hi + 1, -1, -100]
            cases = []
            for x in xs:
                u = x & ((1 << 64) - 1)
                c = max(lo, min(hi, u))
                cases.append(([x], _s64(c)))
            drv, oc = _i64_scalar_driver(fn, fname, ["i64"], "i64", cases)
            contract = f"Clamp %x treated as an unsigned 64-bit integer to the closed unsigned range [{lo}, {hi}]."
            ref = f"""entry:
  %res: i64 = uclamp.i64 %x, {lo}:i64, {hi}:i64
  ret %res"""
            params, ret_ty = [["%x", "i64"]], "i64"
        probs.append({
            "prob_id": pid, "family": "v6rl_int_bit", "fn_name": fn,
            "params": params, "ret": ret_ty, "effects": ["pure", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "bit/unsigned op",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 5. Hard mem_ptr: Kadane max subarray / max adj diff / binary search lower_bound (50 probs)
    for k in range(50):
        mode = k % 3
        pid, fn = _next_id("memrd")
        fname = f"{pid}.rig"
        if mode == 0:
            # Kadane max contiguous subarray sum (0 if empty or all negative)
            arrs = [
                [], [-5, -2, -9], [4], [-2, 1, -3, 4, -1, 2, 1, -5, 4],
                [rng.randint(-15, 15) for _ in range(rng.randint(6, 12))],
                [rng.randint(-10, 12) for _ in range(rng.randint(7, 14))],
            ]
            cases = []
            for a in arrs:
                best = cur = 0
                for v in a:
                    cur = max(0, cur + v)
                    best = max(best, cur)
                cases.append((a, [], best))
            drv, oc = _arr_i64_ret_driver(fn, fname, [], cases)
            contract = "Return the maximum sum of any contiguous subarray (including empty subarray = 0) of %n `i64` elements at %arr."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(0:i64, 0:i64, 0:i64)
loop(%i: i64, %cur: i64, %best: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%best), step(%i, %cur, %best)
step(%i1: i64, %c1: i64, %b1: i64):
  %p: ptr = elem_ptr.i64 %arr, %i1
  %v: i64 = load.i64 %p
  %s: i64 = add.i64 %c1, %v
  %c2: i64 = max.i64 %s, 0:i64
  %b2: i64 = max.i64 %b1, %c2
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %c2, %b2)
done(%out: i64):
  ret %out"""
            params = [["%arr", "ptr"], ["%n", "i64"]]
        elif mode == 1:
            # Max absolute adjacent difference |a[i+1] - a[i]| (0 if n < 2)
            arrs = [
                [], [42], [10, 3], [-5, 12, -4, 7, 7],
                [rng.randint(-50, 50) for _ in range(rng.randint(5, 11))],
            ]
            cases = []
            for a in arrs:
                exp = 0 if len(a) < 2 else max(abs(a[i + 1] - a[i]) for i in range(len(a) - 1))
                cases.append((a, [], exp))
            drv, oc = _arr_i64_ret_driver(fn, fname, [], cases)
            contract = "Return the maximum absolute difference `abs(arr[i+1] - arr[i])` across adjacent elements of %n `i64` elements at %arr (0 if %n < 2)."
            ref = """entry:
  %lt2: bool = lt.i64 %n, 2:i64
  br %lt2, done(0:i64), init
init:
  %prev0: i64 = load.i64 %arr
  br loop(1:i64, %prev0, 0:i64)
loop(%i: i64, %prev: i64, %best: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%best), step(%i, %prev, %best)
step(%i1: i64, %pr1: i64, %b1: i64):
  %p: ptr = elem_ptr.i64 %arr, %i1
  %cur: i64 = load.i64 %p
  %df: i64 = sub.i64 %cur, %pr1
  %ad: i64 = abs.i64 %df
  %b2: i64 = max.i64 %b1, %ad
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %cur, %b2)
done(%out: i64):
  ret %out"""
            params = [["%arr", "ptr"], ["%n", "i64"]]
        else:
            # Binary search lower_bound on sorted i64 array
            base_arr = sorted(rng.sample(range(-40, 60), rng.randint(6, 12)))
            cases = []
            for a, tgt in [
                ([], 5), ([10], 5), ([10], 10), ([10], 15),
                (base_arr, base_arr[0] - 1), (base_arr, base_arr[len(base_arr) // 2]), (base_arr, base_arr[-1] + 5),
            ]:
                lo, hi = 0, len(a)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if a[mid] < tgt:
                        lo = mid + 1
                    else:
                        hi = mid
                cases.append((a, [tgt], lo))
            drv, oc = _arr_i64_ret_driver(fn, fname, [("%target", "i64")], cases)
            contract = "Given sorted ascending `i64` array %arr of length %n, return the smallest index i in [0, %n] such that arr[i] >= %target (or %n if all elements < %target; 0 if %n <= 0)."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(0:i64, %n)
loop(%lo: i64, %hi: i64):
  %ge: bool = ge.i64 %lo, %hi
  br %ge, done(%lo), step(%lo, %hi)
step(%l1: i64, %h1: i64):
  %df: i64 = sub.i64 %h1, %l1
  %hf: i64 = shr.i64 %df, 1:i64
  %mid: i64 = add.i64 %l1, %hf
  %p: ptr = elem_ptr.i64 %arr, %mid
  %v: i64 = load.i64 %p
  %lt: bool = lt.i64 %v, %target
  %m1: i64 = add.i64 %mid, 1:i64
  %nl: i64 = select.i64 %lt, %m1, %l1
  %nh: i64 = select.i64 %lt, %h1, %mid
  br loop(%nl, %nh)
done(%out: i64):
  ret %out"""
            params = [["%arr", "ptr"], ["%n", "i64"], ["%target", "i64"]]
        probs.append({
            "prob_id": pid, "family": "v6rl_mem_read", "fn_name": fn,
            "params": params, "ret": "i64", "effects": ["no_syscall", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "hard array scan/search",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 6. Hard mem_ptr write/two-pointer: rotate-left-1, swap-halves, dedup-adj-copy, filter-range (56 probs)
    for k in range(56):
        mode = k % 4
        pid, fn = _next_id("memwr")
        fname = f"{pid}.rig"
        if mode == 0:
            # Rotate array left by 1 in-place
            arrs = [[], [7], [1, 2], [10, 20, 30, 40, 50], [rng.randint(-30, 30) for _ in range(rng.randint(5, 9))]]
            cases = [(a, [], (a[1:] + a[:1]) if len(a) >= 2 else list(a)) for a in arrs]
            drv, oc = _arr_i64_inplace_driver(fn, fname, [], cases)
            contract = "Rotate the %n `i64` elements at %arr left by 1 position in place (`arr[i] = arr[i+1]`, `arr[n-1] = old arr[0]`). Do nothing if %n < 2."
            ref = """entry:
  %lt2: bool = lt.i64 %n, 2:i64
  br %lt2, done, init
init:
  %first: i64 = load.i64 %arr
  %lim: i64 = sub.i64 %n, 1:i64
  br loop(0:i64, %first, %lim)
loop(%i: i64, %f0: i64, %lm: i64):
  %ge: bool = ge.i64 %i, %lm
  br %ge, finish(%f0, %lm), step(%i, %f0, %lm)
step(%i1: i64, %f1: i64, %lm1: i64):
  %nx: i64 = add.i64 %i1, 1:i64
  %ps: ptr = elem_ptr.i64 %arr, %nx
  %v: i64 = load.i64 %ps
  %pd: ptr = elem_ptr.i64 %arr, %i1
  store.i64 %pd, %v
  br loop(%nx, %f1, %lm1)
finish(%fv: i64, %last: i64):
  %pl: ptr = elem_ptr.i64 %arr, %last
  store.i64 %pl, %fv
  ret
done:
  ret"""
            params, ret_ty = [["%arr", "ptr"], ["%n", "i64"]], "void"
        elif mode == 1:
            # Swap first half and second half in-place (mid = n/2; swap arr[i] <-> arr[i + n - mid] or arr[i] <-> arr[i + mid] for i < n/2)
            arrs = [[], [9], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5], [rng.randint(-20, 20) for _ in range(rng.randint(6, 10))]]
            cases = []
            for a in arrs:
                out = list(a)
                h = len(out) // 2
                for i in range(h):
                    out[i], out[i + h] = out[i + h], out[i]
                cases.append((a, [], out))
            drv, oc = _arr_i64_inplace_driver(fn, fname, [], cases)
            contract = "Let half = %n / 2. For i = 0 .. half-1, swap `arr[i]` with `arr[i + half]` in place (leaving the last element untouched if %n is odd). Do nothing if %n < 2."
            ref = """entry:
  %lt2: bool = lt.i64 %n, 2:i64
  br %lt2, done, init
init:
  %half: i64 = div.i64 %n, 2:i64
  br loop(0:i64, %half)
loop(%i: i64, %h: i64):
  %ge: bool = ge.i64 %i, %h
  br %ge, done, step(%i, %h)
step(%i1: i64, %h1: i64):
  %j: i64 = add.i64 %i1, %h1
  %pa: ptr = elem_ptr.i64 %arr, %i1
  %pb: ptr = elem_ptr.i64 %arr, %j
  %va: i64 = load.i64 %pa
  %vb: i64 = load.i64 %pb
  store.i64 %pa, %vb
  store.i64 %pb, %va
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %h1)
done:
  ret"""
            params, ret_ty = [["%arr", "ptr"], ["%n", "i64"]], "void"
        elif mode == 2:
            # Copy deduplicated adjacent i64s into %dst, return written count
            arrs = [[], [5], [5, 5, 5], [1, 1, 2, 3, 3, 3, 2, 2, 4], [rng.choice([1, 2, 3]) for _ in range(10)]]
            cases = []
            for a in arrs:
                out = []
                for v in a:
                    if not out or out[-1] != v:
                        out.append(v)
                cases.append((a, [], out))
            drv, oc = _arr_i64_dst_driver(fn, fname, [], cases)
            contract = "Copy %n `i64` elements from %src into %dst removing consecutive duplicate values, and return the number of elements written (0 if %n <= 0)."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), init
init:
  %v0: i64 = load.i64 %src
  store.i64 %dst, %v0
  br loop(1:i64, 1:i64, %v0)
loop(%i: i64, %w: i64, %prev: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%w), step(%i, %w, %prev)
step(%i1: i64, %w1: i64, %p1: i64):
  %ps: ptr = elem_ptr.i64 %src, %i1
  %cur: i64 = load.i64 %ps
  %ne: bool = ne.i64 %cur, %p1
  br %ne, emit(%i1, %w1, %cur), skip(%i1, %w1, %p1)
emit(%i2: i64, %w2: i64, %c2: i64):
  %pd: ptr = elem_ptr.i64 %dst, %w2
  store.i64 %pd, %c2
  %wn: i64 = add.i64 %w2, 1:i64
  %in1: i64 = add.i64 %i2, 1:i64
  br loop(%in1, %wn, %c2)
skip(%i3: i64, %w3: i64, %p3: i64):
  %in2: i64 = add.i64 %i3, 1:i64
  br loop(%in2, %w3, %p3)
done(%out: i64):
  ret %out"""
            params, ret_ty = [["%dst", "ptr"], ["%src", "ptr"], ["%n", "i64"]], "i64"
        else:
            # Filter elements > %thresh from %src into %dst and return count
            arrs = [[], [1, 5, 2, 9, 5, 10], [-10, 0, 5, 6, -1, 8], [rng.randint(-10, 20) for _ in range(9)]]
            thresh = rng.randint(0, 8)
            cases = [(a, [thresh], [v for v in a if v > thresh]) for a in arrs]
            drv, oc = _arr_i64_dst_driver(fn, fname, [("%thresh", "i64")], cases)
            contract = "Copy all `i64` elements strictly greater than %thresh from %src (length %n) into %dst preserving order, and return the count written (0 if %n <= 0)."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %w: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%w), step(%i, %w)
step(%i1: i64, %w1: i64):
  %ps: ptr = elem_ptr.i64 %src, %i1
  %v: i64 = load.i64 %ps
  %gt: bool = gt.i64 %v, %thresh
  br %gt, emit(%i1, %w1, %v), skip(%i1, %w1)
emit(%i2: i64, %w2: i64, %v2: i64):
  %pd: ptr = elem_ptr.i64 %dst, %w2
  store.i64 %pd, %v2
  %wn: i64 = add.i64 %w2, 1:i64
  %in1: i64 = add.i64 %i2, 1:i64
  br loop(%in1, %wn)
skip(%i3: i64, %w3: i64):
  %in2: i64 = add.i64 %i3, 1:i64
  br loop(%in2, %w3)
done(%out: i64):
  ret %out"""
            params, ret_ty = [["%dst", "ptr"], ["%src", "ptr"], ["%n", "i64"], ["%thresh", "i64"]], "i64"
        probs.append({
            "prob_id": pid, "family": "v6rl_mem_write", "fn_name": fn,
            "params": params, "ret": ret_ty, "effects": ["no_syscall", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "two-pointer array transform",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 7. Hard float_simd + f32x8 arbitrary-n tail loops + Horner clamp (45 probs)
    for k in range(45):
        mode = k % 3
        pid, fn = _next_id("fltsimd")
        fname = f"{pid}.rig"
        if mode == 0:
            # Arbitrary-n FP32 dot product (works for n=0, 3, 8, 11, 19!)
            cases = []
            for n in (0, 1, 5, 8, 11, 19):
                a = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(n)]
                b = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(n)]
                exp = sum(x * y for x, y in zip(a, b))
                cases.append(([a, b], exp))
            drv, oc = _f32_arr_reduce_driver(fn, fname, 2, cases)
            contract = "Return the FP32 dot product of %n `f32` elements at %a and %b using FMA (return 0.0 if %n <= 0; works for any %n)."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0.0:f32), loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%acc), step(%i, %acc)
step(%i1: i64, %a1: f32):
  %pa: ptr = elem_ptr.f32 %a, %i1
  %pb: ptr = elem_ptr.f32 %b, %i1
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %a2: f32 = fma.f32 %va, %vb, %a1
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %a2)
done(%out: f32):
  ret %out"""
            params, ret_ty = [["%a", "ptr"], ["%b", "ptr"], ["%n", "i64"]], "f32"
        elif mode == 1:
            # Clamped Horner cubic polynomial with Wave 2 clamp.f32
            c3 = round(rng.uniform(-1.5, 1.5), 2)
            c2 = round(rng.uniform(-2.0, 2.0), 2)
            c1 = round(rng.uniform(-2.0, 2.0), 2)
            c0 = round(rng.uniform(-1.0, 1.0), 2)
            lo, hi = -2.0, 2.0
            xs = [-3.0, -1.0, -0.25, 0.0, 0.5, 1.25, 2.5]
            cases = []
            for x in xs:
                v = ((c3 * x + c2) * x + c1) * x + c0
                cases.append(([x], max(lo, min(hi, v))))
            drv, oc = _f32_scalar_driver(fn, fname, ["f32"], cases)
            contract = f"Evaluate `(({c3}*x + {c2})*x + {c1})*x + {c0}` in `f32` and clamp the result to [{lo}, {hi}]."
            ref = f"""entry:
  %t1: f32 = fma.f32 {c3:.6f}:f32, %x, {c2:.6f}:f32
  %t2: f32 = fma.f32 %t1, %x, {c1:.6f}:f32
  %t3: f32 = fma.f32 %t2, %x, {c0:.6f}:f32
  %res: f32 = clamp.f32 %t3, {lo:.6f}:f32, {hi:.6f}:f32
  ret %res"""
            params, ret_ty = [["%x", "f32"]], "f32"
        else:
            # Arbitrary-n L2 norm (sqrt of sum of squares)
            cases = []
            for n in (0, 1, 4, 9, 13):
                a = [round(rng.uniform(-3.0, 3.0), 2) for _ in range(n)]
                exp = math.sqrt(sum(x * x for x in a)) if n > 0 else 0.0
                cases.append(([a], exp))
            drv, oc = _f32_arr_reduce_driver(fn, fname, 1, cases)
            contract = "Return the Euclidean L2 norm `sqrt(sum(a[i]^2))` of %n `f32` elements at %a (0.0 if %n <= 0)."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0.0:f32), loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%acc), step(%i, %acc)
step(%i1: i64, %a1: f32):
  %pa: ptr = elem_ptr.f32 %a, %i1
  %va: f32 = load.f32 %pa
  %a2: f32 = fma.f32 %va, %va, %a1
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %a2)
done(%ss: f32):
  %res: f32 = sqrt.f32 %ss
  ret %res"""
            params, ret_ty = [["%a", "ptr"], ["%n", "i64"]], "f32"
        probs.append({
            "prob_id": pid, "family": "v6rl_float_simd", "fn_name": fn,
            "params": params, "ret": ret_ty, "effects": ["no_syscall", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "FP32/SIMD arithmetic",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "f32"},
            "reference_body": ref,
        })

    # 8. Hard num_quant & 2-pass FP32 normalization (disjoint from riginfer & holdout_v4! 45 probs)
    for k in range(45):
        mode = k % 3
        pid, fn = _next_id("quant")
        fname = f"{pid}.rig"
        if mode == 0:
            # Signed int8 affine dequantize: dst[i] = (f32(sext_i8(src[i])) - zp) * scale
            cases = []
            for n in (0, 3, 7, 11):
                qbytes = [rng.randint(-128, 127) for _ in range(n)]
                scale = round(rng.uniform(0.01, 0.25), 4)
                zp = round(rng.uniform(-4.0, 4.0), 2)
                exp = [(float(q) - zp) * scale for q in qbytes]
                cases.append((qbytes, scale, zp, exp))
            drv, oc = _q8_dequant_driver(fn, fname, cases, with_zero=True)
            contract = "Dequantize %n signed int8 bytes at %src into `f32` array %dst via `dst[i] = (float(sext_i8(src[i])) - %zp) * %scale`. Return immediately if %n <= 0."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done, loop(0:i64)
loop(%i: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done, step(%i)
step(%i1: i64):
  %ps: ptr = ptradd.ptr %src, %i1
  %ub: i64 = load8.i64 %ps
  %sh: i64 = shl.i64 %ub, 56:i64
  %sb: i64 = sar.i64 %sh, 56:i64
  %qf: f32 = sitofp.f32 %sb
  %df: f32 = sub.f32 %qf, %zp
  %out: f32 = mul.f32 %df, %scale
  %pd: ptr = elem_ptr.f32 %dst, %i1
  store.f32 %pd, %out
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2)
done:
  ret"""
            params, ret_ty = [["%dst", "ptr"], ["%src", "ptr"], ["%n", "i64"], ["%scale", "f32"], ["%zp", "f32"]], "void"
        elif mode == 1:
            # 2-pass FP32 center & normalize by RMS: x[i] = x[i] / sqrt(mean(x^2) + eps)
            cases = []
            eps_list = []
            for n in (1, 4, 7, 10):
                arr = [round(rng.uniform(-3.0, 3.0), 2) for _ in range(n)]
                eps = 1e-4
                ms = sum(v * v for v in arr) / float(n)
                inv = 1.0 / math.sqrt(ms + eps)
                cases.append((arr, [v * inv for v in arr]))
                eps_list.append(eps)
            drv, oc = _f32_inplace_driver(fn, fname, cases, extra_f32=eps_list)
            contract = "Normalize %n `f32` elements in-place at %x by RMS: `inv = 1.0 / sqrt(mean(x[i]^2) + %eps)`, then `x[i] *= inv`. Do nothing if %n <= 0."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done, sum_loop(0:i64, 0.0:f32)
sum_loop(%i: i64, %ss: f32):
  %ge: bool = ge.i64 %i, %n
  br %ge, prep(%ss), sum_step(%i, %ss)
sum_step(%i1: i64, %s1: f32):
  %p: ptr = elem_ptr.f32 %x, %i1
  %v: f32 = load.f32 %p
  %s2: f32 = fma.f32 %v, %v, %s1
  %i2: i64 = add.i64 %i1, 1:i64
  br sum_loop(%i2, %s2)
prep(%tot: f32):
  %nf: f32 = sitofp.f32 %n
  %ms: f32 = div.f32 %tot, %nf
  %mse: f32 = add.f32 %ms, %eps
  %rms: f32 = sqrt.f32 %mse
  %inv: f32 = div.f32 1.0:f32, %rms
  br scale_loop(0:i64, %inv)
scale_loop(%j: i64, %sc: f32):
  %ge2: bool = ge.i64 %j, %n
  br %ge2, done, scale_step(%j, %sc)
scale_step(%j1: i64, %sc1: f32):
  %q: ptr = elem_ptr.f32 %x, %j1
  %u: f32 = load.f32 %q
  %w: f32 = mul.f32 %u, %sc1
  store.f32 %q, %w
  %j2: i64 = add.i64 %j1, 1:i64
  br scale_loop(%j2, %sc1)
done:
  ret"""
            params, ret_ty = [["%x", "ptr"], ["%n", "i64"], ["%eps", "f32"]], "void"
        else:
            # 2-pass FP32 zero-mean centering: mu = sum(x)/n; x[i] = clamp(x[i] - mu, -2.0, 2.0)
            cases = []
            for n in (1, 3, 6, 9):
                arr = [round(rng.uniform(-4.0, 4.0), 2) for _ in range(n)]
                mu = sum(arr) / float(n)
                cases.append((arr, [max(-2.0, min(2.0, v - mu)) for v in arr]))
            drv, oc = _f32_inplace_driver(fn, fname, cases)
            contract = "Subtract the arithmetic mean of %n `f32` elements at %x from each element in-place and clamp each centered value to [-2.0, 2.0]. Do nothing if %n <= 0."
            ref = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done, sum_loop(0:i64, 0.0:f32)
sum_loop(%i: i64, %acc: f32):
  %ge: bool = ge.i64 %i, %n
  br %ge, prep(%acc), sum_step(%i, %acc)
sum_step(%i1: i64, %a1: f32):
  %p: ptr = elem_ptr.f32 %x, %i1
  %v: f32 = load.f32 %p
  %a2: f32 = add.f32 %a1, %v
  %i2: i64 = add.i64 %i1, 1:i64
  br sum_loop(%i2, %a2)
prep(%tot: f32):
  %nf: f32 = sitofp.f32 %n
  %mu: f32 = div.f32 %tot, %nf
  br sub_loop(0:i64, %mu)
sub_loop(%j: i64, %m: f32):
  %ge2: bool = ge.i64 %j, %n
  br %ge2, done, sub_step(%j, %m)
sub_step(%j1: i64, %m1: f32):
  %q: ptr = elem_ptr.f32 %x, %j1
  %u: f32 = load.f32 %q
  %d: f32 = sub.f32 %u, %m1
  %c: f32 = clamp.f32 %d, -2.0:f32, 2.0:f32
  store.f32 %q, %c
  %j2: i64 = add.i64 %j1, 1:i64
  br sub_loop(%j2, %m1)
done:
  ret"""
            params, ret_ty = [["%x", "ptr"], ["%n", "i64"]], "void"
        probs.append({
            "prob_id": pid, "family": "v6rl_num_quant", "fn_name": fn,
            "params": params, "ret": ret_ty, "effects": ["no_syscall", "no_alloc", "leaf"],
            "contract": contract, "acceptance_desc": "quantization / 2-pass FP32 kernel",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "f32"},
            "reference_body": ref,
        })

    # 9. Multi-function helper DAGs (multi_std, 36 probs)
    for k in range(36):
        pid, fn = _next_id("multidag")
        fname = f"{pid}.rig"
        hname = f"helper_score_{uid:04d}"
        w_mul = rng.choice([2, 3, 5])
        lo_c = rng.choice([-10, 0, -5])
        hi_c = rng.choice([20, 30, 50])
        neighbor = (
            f"fn {hname}(%x: i64) -> i64\n"
            f"  effects [pure, no_alloc, leaf]\n"
            f"{{\n"
            f"entry:\n"
            f"  %t: i64 = mul.i64 %x, {w_mul}:i64\n"
            f"  %c: i64 = clamp.i64 %t, {lo_c}:i64, {hi_c}:i64\n"
            f"  ret %c\n"
            f"}}\n"
        )
        arrs = [[], [0], [-10, 3, 15, 2], [rng.randint(-15, 25) for _ in range(rng.randint(5, 10))]]
        cases = []
        is_max = (k % 2 == 1)
        for a in arrs:
            vals = [max(lo_c, min(hi_c, v * w_mul)) for v in a]
            exp = (max(vals) if vals else 0) if is_max else sum(vals)
            cases.append((a, [], exp))
        drv, oc = _arr_i64_ret_driver(fn, fname, [], cases)
        if is_max:
            contract = f"For each of the %n `i64` elements at %arr, call `{hname}(arr[i])` and return the maximum scored value (return 0 if %n <= 0)."
            ref = f"""entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), init
init:
  %v0: i64 = load.i64 %arr
  %s0: i64 = call {hname}(%v0)
  br loop(1:i64, %s0)
loop(%i: i64, %mx: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%mx), step(%i, %mx)
step(%i1: i64, %m1: i64):
  %p: ptr = elem_ptr.i64 %arr, %i1
  %v: i64 = load.i64 %p
  %sc: i64 = call {hname}(%v)
  %m2: i64 = max.i64 %m1, %sc
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %m2)
done(%out: i64):
  ret %out"""
        else:
            contract = f"Return the sum of `{hname}(arr[i])` across all %n `i64` elements at %arr (return 0 if %n <= 0)."
            ref = f"""entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %acc: i64):
  %ge: bool = ge.i64 %i, %n
  br %ge, done(%acc), step(%i, %acc)
step(%i1: i64, %a1: i64):
  %p: ptr = elem_ptr.i64 %arr, %i1
  %v: i64 = load.i64 %p
  %sc: i64 = call {hname}(%v)
  %a2: i64 = add.i64 %a1, %sc
  %i2: i64 = add.i64 %i1, 1:i64
  br loop(%i2, %a2)
done(%out: i64):
  ret %out"""
        probs.append({
            "prob_id": pid, "family": "v6rl_multi_dag", "fn_name": fn,
            "params": [["%arr", "ptr"], ["%n", "i64"]], "ret": "i64", "effects": ["no_syscall", "no_alloc"],
            "contract": contract, "acceptance_desc": "multi-fn helper DAG",
            "neighbors_source": neighbor,
            "helper_signatures": [f"fn {hname}(%x: i64) -> i64"],
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "i64"},
            "reference_body": ref,
        })

    # 10. 1D GPU kernels with Wave 2 elem_ptr + fma + clamp (gpu_kernel, 30 probs)
    for k in range(30):
        pid, fn = _next_id("kern1d")
        fname = f"{pid}.rig"
        lo_c, hi_c = -1.5, 1.5
        cases = []
        for n in (5, 17, 65):
            a = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(n)]
            b = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(n)]
            alpha = round(rng.uniform(0.25, 1.5), 2)
            exp = [max(lo_c, min(hi_c, alpha * x + y)) for x, y in zip(a, b)]
            cases.append((a, b, alpha, exp))
        drv, oc = _kern_1d_f32_driver(fn, fname, cases)
        contract = f"GPU 1D kernel: for global thread id `i = global_id 0`, if `i < %n`, compute `clamp(%alpha * a[i] + b[i], {lo_c}, {hi_c})` and store into `out[i]`."
        ref = f"""entry:
  %i: i64 = global_id 0:i64
  %oob: bool = ge.i64 %i, %n
  br %oob, done, body(%i)
body(%idx: i64):
  %pa: ptr = elem_ptr.f32 %a, %idx
  %pb: ptr = elem_ptr.f32 %b, %idx
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %r: f32 = fma.f32 %alpha, %va, %vb
  %c: f32 = clamp.f32 %r, {lo_c:.6f}:f32, {hi_c:.6f}:f32
  %po: ptr = elem_ptr.f32 %out, %idx
  store.f32 %po, %c
  ret
done:
  ret"""
        probs.append({
            "prob_id": pid, "family": "v6rl_gpu_kernel", "fn_name": fn,
            "params": [["%out", "ptr"], ["%a", "ptr"], ["%b", "ptr"], ["%alpha", "f32"], ["%n", "i64"]],
            "ret": "void", "effects": [], "is_kernel": True, "workgroup": [64, 1, 1],
            "contract": contract, "acceptance_desc": "1D clamped AXPY GPU kernel",
            "oracle_kind": "custom_driver", "oracle_payload": {"driver": drv, "cases": oc, "mode": "f32"},
            "reference_body": ref,
        })

    return probs


def _render_file(p: dict[str, Any], body: str) -> str:
    p_str = ", ".join(f"{n}: {t}" for n, t in p["params"])
    lines: list[str] = []
    if p.get("neighbors_source"):
        lines.append(p["neighbors_source"].strip())
        lines.append("")
    if p.get("is_kernel"):
        wg = ", ".join(str(x) for x in p.get("workgroup", [64, 1, 1]))
        lines.append(f"kernel fn {p['fn_name']}({p_str}) -> void")
        lines.append(f"  workgroup [{wg}]")
        lines.append("{")
    else:
        lines.append(f"fn {p['fn_name']}({p_str}) -> {p['ret']}")
        if p.get("effects"):
            lines.append(f"  effects [{', '.join(p['effects'])}]")
        lines.append("{")
    lines.append(body.strip("\n"))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _verify_one(item: tuple[dict[str, Any], str]) -> tuple[bool, str, dict[str, Any]]:
    p, rigc_s = item
    rigc_bin = Path(rigc_s)
    fname = f"{p['prob_id']}.rig"
    payload = p["oracle_payload"]
    with tempfile.TemporaryDirectory(prefix="v6rl_ver_") as td:
        tdir = Path(td)
        (tdir / fname).write_text(_render_file(p, p["reference_body"]), encoding="utf-8")
        drv = tdir / "_driver.rig"
        drv.write_text(payload["driver"], encoding="utf-8")
        bin_p = tdir / "bin"
        comp = compile_rig(rigc_bin, drv, bin_p, stack_guard=True, timeout_s=5.0)
        if not comp.ok:
            return False, f"{p['prob_id']} ref compile failed: {comp.stderr_raw[:200]}", p
        rdir = tdir / "run"
        rdir.mkdir()
        rr = run_sandboxed_binary(bin_p, rdir, timeout_s=2.0)
        if not rr.ok:
            return False, f"{p['prob_id']} ref run failed: {rr.stderr[:120]}", p
        cases = payload["cases"]
        if len(rr.stdout) != len(cases) * 8:
            return False, f"{p['prob_id']} byte mismatch {len(rr.stdout)} != {len(cases)*8}", p
        vals = list(struct.unpack(f"<{len(cases)}q", rr.stdout))
        for got, c in zip(vals, cases):
            if payload["mode"] == "f32":
                gf = _f32_from_bits(got)
                ef = float(c["expected_f32"])
                if not math.isfinite(gf) or abs(gf - ef) > float(c.get("tol", 1e-3)):
                    return False, f"{p['prob_id']} f32 mismatch got={gf} exp={ef}", p
            else:
                if got != int(c["expected"]):
                    return False, f"{p['prob_id']} i64 mismatch got={got} exp={c['expected']}", p
    return True, "ok", p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rig_rlvr_bank_v6.jsonl")
    ap.add_argument("--rigc-bin", default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    probs = build_problems()
    print(f"[bank_v6] Built {len(probs)} candidate problems; verifying all on {rigc_bin} ...", flush=True)

    verified: list[dict[str, Any]] = []
    errs: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ok, msg, p in ex.map(_verify_one, [(p, str(rigc_bin)) for p in probs], chunksize=8):
            if ok:
                # Strip reference_body from RLVR bank record? Keep no leaks; RLVR doesn't use ref_body!
                rec = {k: v for k, v in p.items() if k != "reference_body"}
                verified.append(rec)
            else:
                errs.append(msg)

    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in verified:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    from collections import Counter
    fams = Counter(r["family"] for r in verified)
    print(
        f"[bank_v6 DONE] {len(verified)}/{len(probs)} verified in {time.perf_counter()-t0:.1f}s "
        f"| errs={len(errs)} | families={dict(fams)} -> {out_p}",
        flush=True,
    )
    if errs:
        for e in errs[:5]:
            print("  ERR:", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
