"""Strictly disjoint, AZR-calibrated executable Rig RLVR v2 task suite.

Covers the exact general Rig SSA skills where 3B/7B specialists sit in the
20-80% on-policy learnability sweet spot:
  1. effects(mem) array reads with conditional accumulation (`rlv2_mem_count_gt`)
  2. effects(mem) in-place array mutation (`rlv2_mem_scale_sum`)
  3. effects(mem) two-pointer src->dst transform (`rlv2_mem_copy_bias`)
  4. effects(mem) in-place pairwise element swap (`rlv2_mem_swap_adj`)
  5. effects(mem) stride/bound bug repair (`rlv2_repair_mem_stride`)
  6. pure multi-bool -> i64 bitmask packing (`rlv2_bool_pack4`)
  7. pure f32 arithmetic (`rlv2_f32_affine`)
  8. pure div.i64 / rem.i64 while-loop (`rlv2_div_steps`)
  9. pure SSA compile-error repair (`rlv2_repair_ssa_err`)
 10. pure multi-block modular exponentiation (`rlv2_modpow`)

ZERO overlap with eval_dev_v2 or eval_holdout_v2 (FORBIDDEN_EVAL_NAMES asserted).
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from typing import Callable

from rigai.oracles import _WRITE_BUF_BLOCKS, _make_i64_table_driver
from rigai.synth import FORBIDDEN_EVAL_NAMES, SynthSpec, _default_stub


@dataclass(frozen=True)
class RLTaskV2:
    spec: SynthSpec
    initial_body: str
    build_driver: Callable[[str], tuple[str, list[int]]]
    prev_error: str | None = None
    reference_body: str = ""  # Used ONLY for self-testing oracle drivers; NEVER shown to model!


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _make_mem_count_gt(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_cntgt_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    arr = [rng.randint(-40, 40) for _ in range(10)]
    thrs = [rng.randint(-30, 30) for _ in range(4)]
    lens = [0, 1, 5, 10]
    cases = [(n, t) for n, t in zip(lens, thrs)]
    spec = SynthSpec(
        "rlv2_mem_count_gt",
        fn,
        [("%arr", "ptr"), ("%n", "i64"), ("%thr", "i64")],
        "i64",
        ("no_syscall", "no_alloc", "leaf"),
        "Count how many of the first %n signed i64 elements at %arr are strictly greater than %thr. Return 0:i64 if %n <= 0.",
        "",
        _default_stub("i64"),
    )
    ref_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %cnt: i64):
  %off: i64 = mul.i64 %i, 8:i64
  %p: ptr = ptradd.ptr %arr, %off
  %v: i64 = load.i64 %p
  %gt: bool = gt.i64 %v, %thr
  %inc: i64 = zext.i64 %gt
  %cnt2: i64 = add.i64 %cnt, %inc
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %cnt2), done(%cnt2)
done(%res: i64):
  ret %res"""

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        a_str = ", ".join(str(x) for x in arr)
        out_bytes = len(cases) * 8
        calls = []
        expected = []
        for ci, (n, thr) in enumerate(cases):
            calls.append(f"  %r{ci}: i64 = call {fn}(%base, {n}:i64, {thr}:i64)")
            calls.append(f"  %s{ci}: ptr = ptradd.ptr %buf, {ci * 8}:i64")
            calls.append(f"  store.i64 %s{ci}, %r{ci}")
            expected.append(sum(1 for x in arr[:n] if x > thr))
        src = f"""import "{target_filename}"

data ARR: i64 [ {a_str} ]

fn main() -> i64 {{
entry:
  %base: ptr = data ARR
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(calls)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_mem_scale_sum(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_scalesum_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    k = rng.choice([2, 3, -2, 5])
    arr = [rng.randint(-15, 15) for _ in range(6)]
    spec = SynthSpec(
        "rlv2_mem_scale_sum",
        fn,
        [("%arr", "ptr"), ("%n", "i64"), ("%k", "i64")],
        "i64",
        ("no_syscall", "no_alloc", "leaf"),
        "Multiply each of the first %n signed i64 elements of %arr in-place by %k (storing back to %arr), and return the sum of the updated elements (0:i64 if %n <= 0).",
        "",
        _default_stub("i64"),
    )
    ref_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %acc: i64):
  %off: i64 = mul.i64 %i, 8:i64
  %p: ptr = ptradd.ptr %arr, %off
  %v: i64 = load.i64 %p
  %nv: i64 = mul.i64 %v, %k
  store.i64 %p, %nv
  %acc2: i64 = add.i64 %acc, %nv
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %acc2), done(%acc2)
done(%res: i64):
  ret %res"""

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        # Check return value AND all 6 elements in memory + empty call!
        out_count = 8  # [ret_empty, ret_full, arr[0..5]]
        out_bytes = out_count * 8
        init_lines = []
        for i, v in enumerate(arr):
            init_lines.append(f"  %ip{i}: ptr = ptradd.ptr %a, {i * 8}:i64")
            init_lines.append(f"  store.i64 %ip{i}, {v}:i64")
        read_lines = []
        for i in range(6):
            read_lines.append(f"  %rp{i}: ptr = ptradd.ptr %a, {i * 8}:i64")
            read_lines.append(f"  %rv{i}: i64 = load.i64 %rp{i}")
            read_lines.append(f"  %op{i}: ptr = ptradd.ptr %buf, {(i + 2) * 8}:i64")
            read_lines.append(f"  store.i64 %op{i}, %rv{i}")
        scaled = [x * k for x in arr]
        expected = [0, sum(scaled)] + scaled
        src = f"""import "{target_filename}"

fn main() -> i64 {{
entry:
  %a: ptr = alloca 48:i64
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(init_lines)}
  %r0: i64 = call {fn}(%a, 0:i64, {k}:i64)
  store.i64 %buf, %r0
  %r1: i64 = call {fn}(%a, 6:i64, {k}:i64)
  %o1: ptr = ptradd.ptr %buf, 8:i64
  store.i64 %o1, %r1
{chr(10).join(read_lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_mem_copy_bias(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_copybias_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    bias = rng.randint(-20, 25)
    arr = [rng.randint(-30, 30) for _ in range(6)]
    spec = SynthSpec(
        "rlv2_mem_copy_bias",
        fn,
        [("%src", "ptr"), ("%dst", "ptr"), ("%n", "i64"), ("%bias", "i64")],
        "i64",
        ("no_syscall", "no_alloc", "leaf"),
        "For %i in 0..%n-1, load signed i64 from %src[%i], add %bias, and store into %dst[%i]. Return %n if %n > 0 else 0:i64.",
        "",
        _default_stub("i64"),
    )
    ref_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0:i64), loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 8:i64
  %ps: ptr = ptradd.ptr %src, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %v: i64 = load.i64 %ps
  %nv: i64 = add.i64 %v, %bias
  store.i64 %pd, %nv
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done(%n)
done(%res: i64):
  ret %res"""

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        a_str = ", ".join(str(x) for x in arr)
        out_count = 7  # [ret, dst[0..5]]
        out_bytes = out_count * 8
        copy_out = []
        for i in range(6):
            copy_out.append(f"  %dp{i}: ptr = ptradd.ptr %dst, {i * 8}:i64")
            copy_out.append(f"  %dv{i}: i64 = load.i64 %dp{i}")
            copy_out.append(f"  %bp{i}: ptr = ptradd.ptr %buf, {(i + 1) * 8}:i64")
            copy_out.append(f"  store.i64 %bp{i}, %dv{i}")
        expected = [6] + [x + bias for x in arr]
        src = f"""import "{target_filename}"

data SRC: i64 [ {a_str} ]

fn main() -> i64 {{
entry:
  %src: ptr = data SRC
  %dst: ptr = alloca 48:i64
  %buf: ptr = alloca {out_bytes}:i64
  %r: i64 = call {fn}(%src, %dst, 6:i64, {bias}:i64)
  store.i64 %buf, %r
{chr(10).join(copy_out)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_mem_swap_adj(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_swapadj_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    arr = [rng.randint(-50, 50) for _ in range(7)]  # odd length tests trailing untouched element!
    spec = SynthSpec(
        "rlv2_mem_swap_adj",
        fn,
        [("%arr", "ptr"), ("%n", "i64")],
        "i64",
        ("no_syscall", "no_alloc", "leaf"),
        "Swap adjacent pairs of i64 elements in-place: (arr[0], arr[1]), (arr[2], arr[3]), ... while i + 1 < %n. Leave any final unpaired element untouched. Return the number of swaps performed.",
        "",
        _default_stub("i64"),
    )
    ref_body = """entry:
  %none: bool = lt.i64 %n, 2:i64
  br %none, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %swaps: i64):
  %i1: i64 = add.i64 %i, 1:i64
  %ok: bool = lt.i64 %i1, %n
  br %ok, do_swap, done(%swaps)
do_swap:
  %o0: i64 = mul.i64 %i, 8:i64
  %o1: i64 = mul.i64 %i1, 8:i64
  %p0: ptr = ptradd.ptr %arr, %o0
  %p1: ptr = ptradd.ptr %arr, %o1
  %v0: i64 = load.i64 %p0
  %v1: i64 = load.i64 %p1
  store.i64 %p0, %v1
  store.i64 %p1, %v0
  %inext: i64 = add.i64 %i, 2:i64
  %sw2: i64 = add.i64 %swaps, 1:i64
  br loop(%inext, %sw2)
done(%res: i64):
  ret %res"""

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        out_count = 8  # [swaps, arr[0..6]]
        out_bytes = out_count * 8
        init_lines = []
        for i, v in enumerate(arr):
            init_lines.append(f"  %ip{i}: ptr = ptradd.ptr %a, {i * 8}:i64")
            init_lines.append(f"  store.i64 %ip{i}, {v}:i64")
        read_lines = []
        for i in range(7):
            read_lines.append(f"  %rp{i}: ptr = ptradd.ptr %a, {i * 8}:i64")
            read_lines.append(f"  %rv{i}: i64 = load.i64 %rp{i}")
            read_lines.append(f"  %op{i}: ptr = ptradd.ptr %buf, {(i + 1) * 8}:i64")
            read_lines.append(f"  store.i64 %op{i}, %rv{i}")
        swapped = list(arr)
        for j in range(0, len(swapped) - 1, 2):
            swapped[j], swapped[j + 1] = swapped[j + 1], swapped[j]
        expected = [3] + swapped
        src = f"""import "{target_filename}"

fn main() -> i64 {{
entry:
  %a: ptr = alloca 56:i64
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(init_lines)}
  %r: i64 = call {fn}(%a, 7:i64)
  store.i64 %buf, %r
{chr(10).join(read_lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_repair_mem_stride(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_repstride_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    arr = [rng.randint(-30, 40) for _ in range(6)]
    spec = SynthSpec(
        "rlv2_repair_mem_stride",
        fn,
        [("%arr", "ptr"), ("%n", "i64")],
        "i64",
        ("no_syscall", "no_alloc", "leaf"),
        "Repair this function so it returns the sum of squares of the first %n signed i64 elements at %arr (0:i64 if %n <= 0). Currently it uses wrong byte stride (4 instead of 8).",
        "",
        _default_stub("i64"),
    )
    buggy_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %acc: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %p: ptr = ptradd.ptr %arr, %off
  %v: i64 = load.i64 %p
  %sq: i64 = mul.i64 %v, %v
  %acc2: i64 = add.i64 %acc, %sq
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %acc2), done(%acc2)
done(%res: i64):
  ret %res"""
    ref_body = buggy_body.replace("4:i64", "8:i64")

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        a_str = ", ".join(str(x) for x in arr)
        lens = [0, 1, 3, 6]
        out_bytes = len(lens) * 8
        calls = []
        expected = []
        for ci, n in enumerate(lens):
            calls.append(f"  %r{ci}: i64 = call {fn}(%base, {n}:i64)")
            calls.append(f"  %s{ci}: ptr = ptradd.ptr %buf, {ci * 8}:i64")
            calls.append(f"  store.i64 %s{ci}, %r{ci}")
            expected.append(sum(x * x for x in arr[:n]))
        src = f"""import "{target_filename}"

data ARR: i64 [ {a_str} ]

fn main() -> i64 {{
entry:
  %base: ptr = data ARR
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(calls)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(
        spec,
        buggy_body,
        _drv,
        prev_error=f"Oracle mismatch: {fn}(arr, 3) read misaligned 4-byte offsets instead of 8-byte i64 elements.",
        reference_body=ref_body,
    )


def _make_bool_pack4(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_bpack4_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    # Permute bit positions to avoid memorizing a single fixed order
    perm = [0, 1, 2, 3]
    rng.shuffle(perm)
    spec = SynthSpec(
        "rlv2_bool_pack4",
        fn,
        [("%a", "bool"), ("%b", "bool"), ("%c", "bool"), ("%d", "bool")],
        "i64",
        ("pure",),
        f"Pack 4 booleans into a 4-bit i64 mask: %a -> bit {perm[0]}, %b -> bit {perm[1]}, %c -> bit {perm[2]}, %d -> bit {perm[3]}. Use `zext.i64` on bools, `shl.i64`, and `or.i64`.",
        "",
        _default_stub("i64"),
    )
    ref_body = f"""entry:
  %ia: i64 = zext.i64 %a
  %ib: i64 = zext.i64 %b
  %ic: i64 = zext.i64 %c
  %id: i64 = zext.i64 %d
  %sa: i64 = shl.i64 %ia, {perm[0]}:i64
  %sb: i64 = shl.i64 %ib, {perm[1]}:i64
  %sc: i64 = shl.i64 %ic, {perm[2]}:i64
  %sd: i64 = shl.i64 %id, {perm[3]}:i64
  %m0: i64 = or.i64 %sa, %sb
  %m1: i64 = or.i64 %sc, %sd
  %res: i64 = or.i64 %m0, %m1
  ret %res"""

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        out_bytes = 16 * 8
        expected = []
        for m in range(16):
            ba = (m >> 0) & 1
            bb = (m >> 1) & 1
            bc = (m >> 2) & 1
            bd = (m >> 3) & 1
            expected.append((ba << perm[0]) | (bb << perm[1]) | (bc << perm[2]) | (bd << perm[3]))
        src = f"""import "{target_filename}"

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
  br loop(0:i64)
loop(%m: i64):
  %t0: i64 = and.i64 %m, 1:i64
  %ba: bool = ne.i64 %t0, 0:i64
  %s1: i64 = shr.i64 %m, 1:i64
  %t1: i64 = and.i64 %s1, 1:i64
  %bb: bool = ne.i64 %t1, 0:i64
  %s2: i64 = shr.i64 %m, 2:i64
  %t2: i64 = and.i64 %s2, 1:i64
  %bc: bool = ne.i64 %t2, 0:i64
  %s3: i64 = shr.i64 %m, 3:i64
  %t3: i64 = and.i64 %s3, 1:i64
  %bd: bool = ne.i64 %t3, 0:i64
  %r: i64 = call {fn}(%ba, %bb, %bc, %bd)
  %off: i64 = mul.i64 %m, 8:i64
  %slot: ptr = ptradd.ptr %buf, %off
  store.i64 %slot, %r
  %m2: i64 = add.i64 %m, 1:i64
  %more: bool = lt.i64 %m2, 16:i64
  br %more, loop(%m2), write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_f32_affine(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_f32aff_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    scale = rng.choice([0.5, 1.5, 2.0, -0.5, 2.5])
    bias = rng.choice([-1.0, 0.25, 1.0, 3.0])
    spec = SynthSpec(
        "rlv2_f32_affine",
        fn,
        [("%x", "f32"), ("%y", "f32")],
        "f32",
        ("pure",),
        f"Compute (%x - %y) * {scale}:f32 + {bias}:f32 in f32 using `sub.f32`, `mul.f32`, `add.f32`.",
        "",
        _default_stub("f32"),
    )
    ref_body = f"""entry:
  %d: f32 = sub.f32 %x, %y
  %p: f32 = mul.f32 %d, {scale}:f32
  %res: f32 = add.f32 %p, {bias}:f32
  ret %res"""

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        pairs = [(0.0, 0.0), (4.0, 2.0), (-2.0, 6.0), (1.5, -0.5), (10.0, 10.0), (-4.0, -8.0)]
        out_bytes = len(pairs) * 8
        calls = []
        expected = []
        for ci, (x, y) in enumerate(pairs):
            calls.append(f"  %f{ci}: f32 = call {fn}({x}:f32, {y}:f32)")
            calls.append(f"  store.i64 %tmp, 0:i64")
            calls.append(f"  store.f32 %tmp, %f{ci}")
            calls.append(f"  %z{ci}: i64 = load.i64 %tmp")
            calls.append(f"  %s{ci}: ptr = ptradd.ptr %buf, {ci * 8}:i64")
            calls.append(f"  store.i64 %s{ci}, %z{ci}")
            # Compute in f32 precision
            d = struct.unpack("<f", struct.pack("<f", x - y))[0]
            p = struct.unpack("<f", struct.pack("<f", d * scale))[0]
            r = struct.unpack("<f", struct.pack("<f", p + bias))[0]
            expected.append(_f32_bits(r))
        src = f"""import "{target_filename}"

fn main() -> i64 {{
entry:
  %tmp: ptr = alloca 8:i64
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(calls)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        return src, expected

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_div_steps(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_divsteps_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    spec = SynthSpec(
        "rlv2_div_steps",
        fn,
        [("%x", "i64"), ("%d", "i64")],
        "i64",
        ("pure",),
        "Return how many times %x can be integer-divided by %d (`div.i64`) while %x >= %d. Return 0:i64 if %d <= 1 or %x < %d.",
        "",
        _default_stub("i64"),
    )
    ref_body = """entry:
  %bad_d: bool = le.i64 %d, 1:i64
  br %bad_d, done(0:i64), loop(%x, 0:i64)
loop(%cur: i64, %steps: i64):
  %ok: bool = ge.i64 %cur, %d
  br %ok, step, done(%steps)
step:
  %nxt: i64 = div.i64 %cur, %d
  %s2: i64 = add.i64 %steps, 1:i64
  br loop(%nxt, %s2)
done(%res: i64):
  ret %res"""

    cases = [(0, 2), (1, 2), (8, 2), (15, 2), (100, 3), (1000, 10), (50, 1), (50, 0), (-5, 2)]

    def _ref(x: int, d: int) -> int:
        if d <= 1 or x < d:
            return 0
        c = 0
        while x >= d:
            x //= d
            c += 1
        return c

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        return _make_i64_table_driver(target_filename, fn, 2, cases), [_ref(x, d) for x, d in cases]

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_repair_ssa_err(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_repssa_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    k = rng.choice([3, 5, 7])
    spec = SynthSpec(
        "rlv2_repair_ssa_err",
        fn,
        [("%a", "i64"), ("%b", "i64")],
        "i64",
        ("pure",),
        f"Repair the SSA error so the function returns max(%a, %b) * {k} if %a != %b, else %a + {k}.",
        "",
        _default_stub("i64"),
    )
    buggy_body = f"""entry:
  %eq: bool = eq.i64 %a, %b
  br %eq, same, diff
same:
  %r: i64 = add.i64 %a, {k}:i64
  br exit
diff:
  %gt: bool = gt.i64 %a, %b
  %m: i64 = select.i64 %gt, %a, %b
  %r: i64 = mul.i64 %m, {k}:i64
  br exit
exit:
  ret %r"""
    ref_body = f"""entry:
  %eq: bool = eq.i64 %a, %b
  br %eq, same, diff
same:
  %r0: i64 = add.i64 %a, {k}:i64
  br exit(%r0)
diff:
  %gt: bool = gt.i64 %a, %b
  %m: i64 = select.i64 %gt, %a, %b
  %r1: i64 = mul.i64 %m, {k}:i64
  br exit(%r1)
exit(%res: i64):
  ret %res"""
    cases = [(0, 0), (4, 4), (-3, -3), (2, 9), (9, 2), (-5, -1), (-1, -5)]

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        exp = [a + k if a == b else max(a, b) * k for a, b in cases]
        return _make_i64_table_driver(target_filename, fn, 2, cases), exp

    return RLTaskV2(
        spec,
        buggy_body,
        _drv,
        prev_error='rigc rejected patch with "redefined_value": "%r" defined in both `same` and `diff` (use block arguments `exit(%res: i64)`).',
        reference_body=ref_body,
    )


def _make_modpow(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_modpow_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    spec = SynthSpec(
        "rlv2_modpow",
        fn,
        [("%b", "i64"), ("%e", "i64"), ("%m", "i64")],
        "i64",
        ("pure",),
        "Compute (%b ** %e) mod %m for %b >= 0, %e >= 0, %m > 0 via binary exponentiation (`rem.i64`, `and.i64`, `shr.i64`). Return 0:i64 if %m <= 1.",
        "",
        _default_stub("i64"),
    )
    ref_body = """entry:
  %triv: bool = le.i64 %m, 1:i64
  br %triv, done(0:i64), init
init:
  %b0: i64 = rem.i64 %b, %m
  br loop(1:i64, %b0, %e)
loop(%acc: i64, %base: i64, %exp: i64):
  %zero: bool = le.i64 %exp, 0:i64
  br %zero, done(%acc), step
step:
  %lsb: i64 = and.i64 %exp, 1:i64
  %odd: bool = ne.i64 %lsb, 0:i64
  %p: i64 = mul.i64 %acc, %base
  %pm: i64 = rem.i64 %p, %m
  %acc2: i64 = select.i64 %odd, %pm, %acc
  %sq: i64 = mul.i64 %base, %base
  %base2: i64 = rem.i64 %sq, %m
  %exp2: i64 = shr.i64 %exp, 1:i64
  br loop(%acc2, %base2, %exp2)
done(%res: i64):
  ret %res"""
    cases = [(2, 10, 1000), (3, 5, 13), (7, 0, 17), (5, 3, 1), (12, 7, 97), (2, 16, 257), (0, 5, 11)]

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        exp = [0 if m <= 1 else pow(b, e, m) for b, e, m in cases]
        return _make_i64_table_driver(target_filename, fn, 3, cases), exp

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


def _make_branch_clamp_diff(rng: random.Random, idx: int) -> RLTaskV2:
    fn = f"rlv2_clampdiff_{idx}"
    assert fn not in FORBIDDEN_EVAL_NAMES
    cap = rng.choice([10, 25, 64, 100])
    spec = SynthSpec(
        "rlv2_branch_clamp_diff",
        fn,
        [("%a", "i64"), ("%b", "i64")],
        "i64",
        ("pure",),
        f"Return |%a - %b| clamped to at most {cap}:i64 (i.e. min(abs(%a - %b), {cap})).",
        "",
        _default_stub("i64"),
    )
    ref_body = f"""entry:
  %d: i64 = sub.i64 %a, %b
  %neg: bool = lt.i64 %d, 0:i64
  %nd: i64 = sub.i64 0:i64, %d
  %ad: i64 = select.i64 %neg, %nd, %d
  %over: bool = gt.i64 %ad, {cap}:i64
  %res: i64 = select.i64 %over, {cap}:i64, %ad
  ret %res"""
    cases = [(0, 0), (5, 2), (2, 5), (-10, 20), (200, -50), (-100, -95), (cap, 0), (0, cap + 1)]

    def _drv(target_filename: str) -> tuple[str, list[int]]:
        exp = [min(abs(a - b), cap) for a, b in cases]
        return _make_i64_table_driver(target_filename, fn, 2, cases), exp

    return RLTaskV2(spec, spec.stub_body, _drv, reference_body=ref_body)


_V2_GENERATORS = [
    _make_mem_count_gt,
    _make_mem_scale_sum,
    _make_mem_copy_bias,
    _make_mem_swap_adj,
    _make_repair_mem_stride,
    _make_bool_pack4,
    _make_f32_affine,
    _make_div_steps,
    _make_repair_ssa_err,
    _make_modpow,
    _make_branch_clamp_diff,
]


def make_rl_pool_v2(seed: int = 2026, n: int = 220) -> list[RLTaskV2]:
    """Generate `n` strictly disjoint, AZR-difficulty-calibrated executable RLVR v2 tasks."""
    rng = random.Random(seed)
    tasks: list[RLTaskV2] = []
    for i in range(n):
        gen = _V2_GENERATORS[i % len(_V2_GENERATORS)]
        tasks.append(gen(rng, i))
    return tasks
