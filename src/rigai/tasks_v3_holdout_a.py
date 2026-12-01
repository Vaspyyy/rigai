"""SEALED eval_holdout_v3 Part A: Strata 1-4 (int_bit=24, cfg_loop=24, mem_ptr=24, float_simd=20 -> 92 tasks).

STRICT SEAL POLICY:
- Evaluated ONCE at the very end of Phase 2 on baseline anchors + final Rai Nano 2 Pareto champions.
- NEVER inspect failures to tune prompts/models/hyperparameters; NEVER include in training, n-gram caches,
  imatrix text, RLVR pools, or WSP probes.
"""

from __future__ import annotations

import math
from rigai.oracles_v3 import (
    make_bytes_oracle,
    make_f32_buf_oracle,
    make_f32x4_oracle,
    make_i64_2buf_oracle,
    make_i64_arr_mut_oracle,
    make_i64_arr_scan_oracle,
    make_scalar_float_oracle,
    make_scalar_i32_oracle,
    make_scalar_i64_oracle,
)
from rigai.tasks_v3_common import V3TaskDef, default_stub_for


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _s64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


# ===========================================================================
# Stratum 1: int_bit (24 SEALED tasks — distinct from dev_v3)
# ===========================================================================

def holdout_int_bit_defs() -> list[V3TaskDef]:
    return [
        V3TaskDef(
            task_id="h3_rotr64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_rotr64",
            params=(("%x", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Rotate the 64 bits of %x right by %k bits (%k in 1..63 inclusive; use logical `shr.i64` and `shl.i64`).",
            acceptance_desc="rotr64(1,1)->1<<63; rotr64(8,3)->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lo: i64 = shr.i64 %x, %k\n"
                "  %lk: i64 = sub.i64 64:i64, %k\n"
                "  %hi: i64 = shl.i64 %x, %lk\n"
                "  %r: i64 = or.i64 %lo, %hi\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(1, 1), (8, 3), (0x123456789ABCDEF0, 8), (0x123456789ABCDEF0, 32), (-1, 13), (0, 7)],
                lambda x, k: _s64(((_u64(x) >> k) | (_u64(x) << (64 - k)))),
            ),
        ),
        V3TaskDef(
            task_id="h3_rotl32",
            stratum="int_bit",
            category="implement",
            fn_name="h3_rotl32",
            params=(("%x", "i32"), ("%k", "i32")),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Rotate the 32 bits of %x left by %k bits (%k in 1..31 inclusive; use `shl.i32` and logical `shr.i32`).",
            acceptance_desc="rotl32(1,4)->16; rotl32(0x80000000,1)->1.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %hi: i32 = shl.i32 %x, %k\n"
                "  %rk: i32 = sub.i32 32:i32, %k\n"
                "  %lo: i32 = shr.i32 %x, %rk\n"
                "  %r: i32 = or.i32 %hi, %lo\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i32",
                [(1, 4), (-2147483648, 1), (0x12345678, 8), (0x12345678, 16), (-1, 5), (0, 9)],
                lambda x, k: _s32(((_u32(x) << k) | (_u32(x) >> (32 - k)))),
            ),
        ),
        V3TaskDef(
            task_id="h3_toggle_bit",
            stratum="int_bit",
            category="implement",
            fn_name="h3_toggle_bit",
            params=(("%x", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Flip (toggle) bit %k (0 <= %k <= 63) of %x: return %x ^ (1 << %k).",
            acceptance_desc="(0, 3)->8; (8, 3)->0; (5, 0)->4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %m: i64 = shl.i64 1:i64, %k\n"
                "  %r: i64 = xor.i64 %x, %m\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (0, 3), (8, 3), (5, 0), (-1, 63), (0, 62)],
                lambda x, k: _s64(_u64(x) ^ (1 << k)),
            ),
        ),
        V3TaskDef(
            task_id="h3_test_bit_bool",
            stratum="int_bit",
            category="implement",
            fn_name="h3_test_bit_bool",
            params=(("%x", "i64"), ("%k", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff bit %k (0 <= %k <= 63) of %x is 1, else 0:bool.",
            acceptance_desc="(8,3)->1:bool; (8,2)->0:bool; (-1,63)->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shr.i64 %x, %k\n"
                "  %b: i64 = and.i64 %s, 1:i64\n"
                "  %r: bool = ne.i64 %b, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "bool",
                [(0, 0), (1, 0), (8, 3), (8, 2), (-1, 63), (0x1234, 4), (0x1234, 3)],
                lambda x, k: ((_u64(x) >> k) & 1) != 0,
            ),
        ),
        V3TaskDef(
            task_id="h3_insert_bitfield",
            stratum="int_bit",
            category="implement",
            fn_name="h3_insert_bitfield",
            params=(("%x", "i64"), ("%val", "i64"), ("%pos", "i64"), ("%mask", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Insert field %val masked by unshifted %mask into %x starting at bit %pos (0..63): (%x & ~(%mask << %pos)) | ((%val & %mask) << %pos).",
            acceptance_desc="(0xFF00, 0xA, 4, 0xF)->0xFFA0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sm: i64 = shl.i64 %mask, %pos\n"
                "  %inv: i64 = xor.i64 %sm, -1:i64\n"
                "  %clr: i64 = and.i64 %x, %inv\n"
                "  %vm: i64 = and.i64 %val, %mask\n"
                "  %sv: i64 = shl.i64 %vm, %pos\n"
                "  %r: i64 = or.i64 %clr, %sv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(0xFF00, 0xA, 4, 0xF), (0xFFFF, 0x5, 8, 0xF), (0, 0x123, 16, 0xFF), (-1, 0, 8, 0xFF)],
                lambda x, v, p, m: _s64((_u64(x) & ~(_u64(m) << p)) | ((_u64(v) & _u64(m)) << p)),
            ),
        ),
        V3TaskDef(
            task_id="h3_same_sign_bool",
            stratum="int_bit",
            category="implement",
            fn_name="h3_same_sign_bool",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff signed i64 %a and %b have the same sign bit (i.e. (%a ^ %b) >= 0; 0 is non-negative).",
            acceptance_desc="(5,10)->1:bool; (-5,-1)->1:bool; (-1,0)->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %xo: i64 = xor.i64 %a, %b\n"
                "  %r: bool = ge.i64 %xo, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "bool",
                [(5, 10), (-5, -1), (-1, 0), (0, 0), (0, 1), (-(1 << 63), -1), (-(1 << 63), 1)],
                lambda a, b: (a ^ b) >= 0,
            ),
        ),
        V3TaskDef(
            task_id="h3_unsigned_diff",
            stratum="int_bit",
            category="implement",
            fn_name="h3_unsigned_diff",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the unsigned absolute difference |%a -u %b|: %a - %b if %a >u %b (`ugt.i64`), else %b - %a.",
            acceptance_desc="(10,3)->7; (-1,-5)->4; (0,-1)->-1 (2^64-1).",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %gt: bool = ugt.i64 %a, %b\n"
                "  %d1: i64 = sub.i64 %a, %b\n"
                "  %d2: i64 = sub.i64 %b, %a\n"
                "  %r: i64 = select.i64 %gt, %d1, %d2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(10, 3), (3, 10), (-1, -5), (-5, -1), (0, -1), (42, 42)],
                lambda a, b: _s64(abs(_u64(a) - _u64(b))),
            ),
        ),
        V3TaskDef(
            task_id="h3_wrap_mod_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_wrap_mod_i64",
            params=(("%a", "i64"), ("%m", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the non-negative Euclidean modulo of signed %a modulo positive %m (%m > 0), always in [0, %m - 1] (e.g. (-1, 5) -> 4, (-10, 5) -> 0).",
            acceptance_desc="(-1,5)->4; (-10,5)->0; (7,5)->2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %r0: i64 = rem.i64 %a, %m\n"
                "  %neg: bool = lt.i64 %r0, 0:i64\n"
                "  %fix: i64 = add.i64 %r0, %m\n"
                "  %r: i64 = select.i64 %neg, %fix, %r0\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 5), (7, 5), (-1, 5), (-5, 5), (-6, 5), (-100, 7), (100, 7)],
                lambda a, m: a % m,
            ),
        ),
        V3TaskDef(
            task_id="h3_floor_div_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_floor_div_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return mathematical floor division floor(%a / %b) for signed %a and positive %b > 0 (e.g. (-1, 4) -> -1, (-4, 4) -> -1, (-5, 4) -> -2).",
            acceptance_desc="(7,4)->1; (-1,4)->-1; (-4,4)->-1; (-5,4)->-2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %q: i64 = div.i64 %a, %b\n"
                "  %remv: i64 = rem.i64 %a, %b\n"
                "  %neg: bool = lt.i64 %remv, 0:i64\n"
                "  %qm1: i64 = sub.i64 %q, 1:i64\n"
                "  %r: i64 = select.i64 %neg, %qm1, %q\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 4), (7, 4), (8, 4), (-1, 4), (-4, 4), (-5, 4), (-9, 3), (-10, 3)],
                lambda a, b: a // b,
            ),
        ),
        V3TaskDef(
            task_id="h3_sat_mul_i32",
            stratum="int_bit",
            category="implement",
            fn_name="h3_sat_mul_i32",
            params=(("%a", "i32"), ("%b", "i32")),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Return signed saturating 32-bit product of %a and %b: compute `sext.i64 %a * sext.i64 %b`, clamp to [-2147483648, 2147483647], and `trunc.i32`.",
            acceptance_desc="(100000,100000)->2147483647; (-100000,100000)->-2147483648.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %a64: i64 = sext.i64 %a\n"
                "  %b64: i64 = sext.i64 %b\n"
                "  %p: i64 = mul.i64 %a64, %b64\n"
                "  %hi: bool = gt.i64 %p, 2147483647:i64\n"
                "  %c1: i64 = select.i64 %hi, 2147483647:i64, %p\n"
                "  %lo: bool = lt.i64 %c1, -2147483648:i64\n"
                "  %c2: i64 = select.i64 %lo, -2147483648:i64, %c1\n"
                "  %r: i32 = trunc.i32 %c2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i32",
                [(0, 999), (12, -30), (100000, 100000), (-100000, 100000), (-2147483648, -1), (50000, 40000)],
                lambda a, b: max(-2147483648, min(2147483647, _s32(a) * _s32(b))),
            ),
        ),
        V3TaskDef(
            task_id="h3_pack_rgb565",
            stratum="int_bit",
            category="implement",
            fn_name="h3_pack_rgb565",
            params=(("%r", "i64"), ("%g", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Pack RGB565 pixel into low 16 bits of i64: ((%r & 31) << 11) | ((%g & 63) << 5) | (%b & 31).",
            acceptance_desc="(31,63,31)->65535; (1,0,0)->2048; (0,1,0)->32.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %r0: i64 = and.i64 %r, 31:i64\n"
                "  %r1: i64 = shl.i64 %r0, 11:i64\n"
                "  %g0: i64 = and.i64 %g, 63:i64\n"
                "  %g1: i64 = shl.i64 %g0, 5:i64\n"
                "  %b0: i64 = and.i64 %b, 31:i64\n"
                "  %rg: i64 = or.i64 %r1, %g1\n"
                "  %out: i64 = or.i64 %rg, %b0\n"
                "  ret %out"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (31, 63, 31), (100, 200, 300)],
                lambda r, g, b: ((r & 31) << 11) | ((g & 63) << 5) | (b & 31),
            ),
        ),
        V3TaskDef(
            task_id="h3_unpack_rgba8_alpha",
            stratum="int_bit",
            category="implement",
            fn_name="h3_unpack_rgba8_alpha",
            params=(("%px", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Extract the alpha channel byte (bits 24..31, unsigned 0..255) from packed RGBA pixel %px: (%px >>u 24) & 255.",
            acceptance_desc="0x80112233->128; -1->255.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shr.i64 %px, 24:i64\n"
                "  %r: i64 = and.i64 %s, 255:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (0x80112233,), (0xFF000000,), (0x12AB345678,), (-1,)],
                lambda x: (_u64(x) >> 24) & 255,
            ),
        ),
        V3TaskDef(
            task_id="h3_is_even_popcnt",
            stratum="int_bit",
            category="implement",
            fn_name="h3_is_even_popcnt",
            params=(("%x", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %x has an EVEN number of 1-bits (using `popcnt.i64`).",
            acceptance_desc="0->1:bool, 1->0:bool, 3->1:bool, 7->0:bool, -1->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %pc: i64 = popcnt.i64 %x\n"
                "  %b: i64 = and.i64 %pc, 1:i64\n"
                "  %r: bool = eq.i64 %b, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(0,), (1,), (3,), (7,), (15,), (-1,), (-2,), (0x12345678,)],
                lambda x: (_u64(x).bit_count() % 2) == 0,
            ),
        ),
        V3TaskDef(
            task_id="h3_leading_ones",
            stratum="int_bit",
            category="implement",
            fn_name="h3_leading_ones",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count the number of consecutive leading 1-bits starting from bit 63 (MSB) of %x (0..64; invert with `xor.i64 %x, -1:i64` then `lzcnt.i64`).",
            acceptance_desc="0->0; -1->64; -(1<<63)->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %inv: i64 = xor.i64 %x, -1:i64\n"
                "  %r: i64 = lzcnt.i64 %inv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (-1,), (-(1 << 63),), (-(1 << 60),), (0x7FFFFFFFFFFFFFFF,)],
                lambda x: 64 if _u64(x) == 0xFFFFFFFFFFFFFFFF else (64 - (~_u64(x) & 0xFFFFFFFFFFFFFFFF).bit_length()),
            ),
        ),
        V3TaskDef(
            task_id="h3_bit_width_u64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_bit_width_u64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the minimum number of bits needed to represent unsigned 64-bit %x: 64 - lzcnt(%x) (0 -> 0, 1 -> 1, 2 -> 2, 7 -> 3, -1 -> 64).",
            acceptance_desc="0->0, 1->1, 7->3, 8->4, -1->64.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lz: i64 = lzcnt.i64 %x\n"
                "  %r: i64 = sub.i64 64:i64, %lz\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (7,), (8,), (255,), (256,), ((1 << 63) - 1,), (-(1 << 63),), (-1,)],
                lambda x: _u64(x).bit_length(),
            ),
        ),
        V3TaskDef(
            task_id="h3_next_pow2_u64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_next_pow2_u64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the smallest power of two >= %x for %x <= (1 << 62). Return 1:i64 if %x <= 1.",
            acceptance_desc="0->1, 1->1, 2->2, 3->4, 5->8, 16->16, 17->32.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %x, 1:i64\n"
                "  br %le1, one, calc\n"
                "one:\n"
                "  ret 1:i64\n"
                "calc:\n"
                "  %xm1: i64 = sub.i64 %x, 1:i64\n"
                "  %lz: i64 = lzcnt.i64 %xm1\n"
                "  %sh: i64 = sub.i64 64:i64, %lz\n"
                "  %r: i64 = shl.i64 1:i64, %sh\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (2,), (3,), (4,), (5,), (16,), (17,), (1000,), (1024,), (1 << 40,)],
                lambda x: 1 if x <= 1 else (1 << (x - 1).bit_length()),
            ),
        ),
        V3TaskDef(
            task_id="h3_chebyshev_2d",
            stratum="int_bit",
            category="implement",
            fn_name="h3_chebyshev_2d",
            params=(("%x1", "i64"), ("%y1", "i64"), ("%x2", "i64"), ("%y2", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the 2D Chebyshev (L-infinity) distance max(|%x1 - %x2|, |%y1 - %y2|) between two signed i64 points.",
            acceptance_desc="(1,2, 4,9)->7; (-3,5, 2,5)->5.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %dx: i64 = sub.i64 %x1, %x2\n"
                "  %nx: bool = lt.i64 %dx, 0:i64\n"
                "  %mdx: i64 = sub.i64 0:i64, %dx\n"
                "  %ax: i64 = select.i64 %nx, %mdx, %dx\n"
                "  %dy: i64 = sub.i64 %y1, %y2\n"
                "  %ny: bool = lt.i64 %dy, 0:i64\n"
                "  %mdy: i64 = sub.i64 0:i64, %dy\n"
                "  %ay: i64 = select.i64 %ny, %mdy, %dy\n"
                "  %gt: bool = gt.i64 %ax, %ay\n"
                "  %r: i64 = select.i64 %gt, %ax, %ay\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(0, 0, 0, 0), (1, 2, 4, 9), (-3, 5, 2, 5), (10, -20, -5, 3)],
                lambda x1, y1, x2, y2: max(abs(x1 - x2), abs(y1 - y2)),
            ),
        ),
        V3TaskDef(
            task_id="h3_interval_overlap",
            stratum="int_bit",
            category="implement",
            fn_name="h3_interval_overlap",
            params=(("%a0", "i64"), ("%a1", "i64"), ("%b0", "i64"), ("%b1", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Given intervals [%a0, %a1] and [%b0, %b1] (%a0 <= %a1, %b0 <= %b1), return their overlap length max(0, min(%a1, %b1) - max(%a0, %b0)).",
            acceptance_desc="(0,10, 5,15)->5; (0,5, 6,10)->0; (-10,10, -2,3)->5.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lo_gt: bool = gt.i64 %a0, %b0\n"
                "  %lo: i64 = select.i64 %lo_gt, %a0, %b0\n"
                "  %hi_lt: bool = lt.i64 %a1, %b1\n"
                "  %hi: i64 = select.i64 %hi_lt, %a1, %b1\n"
                "  %d: i64 = sub.i64 %hi, %lo\n"
                "  %pos: bool = gt.i64 %d, 0:i64\n"
                "  %r: i64 = select.i64 %pos, %d, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(0, 10, 5, 15), (0, 5, 6, 10), (0, 5, 5, 10), (-10, 10, -2, 3), (4, 8, 1, 10)],
                lambda a0, a1, b0, b1: max(0, min(a1, b1) - max(a0, b0)),
            ),
        ),
        V3TaskDef(
            task_id="h3_blend_fixed8",
            stratum="int_bit",
            category="implement",
            fn_name="h3_blend_fixed8",
            params=(("%a", "i64"), ("%b", "i64"), ("%t", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute 8-bit fixed-point linear blend (%a * (256 - %t) + %b * %t) >>s 8 using arithmetic `sar.i64` (%t in 0..256).",
            acceptance_desc="(100,200,0)->100; (100,200,128)->150; (100,200,256)->200.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %inv: i64 = sub.i64 256:i64, %t\n"
                "  %pa: i64 = mul.i64 %a, %inv\n"
                "  %pb: i64 = mul.i64 %b, %t\n"
                "  %s: i64 = add.i64 %pa, %pb\n"
                "  %r: i64 = sar.i64 %s, 8:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(100, 200, 0), (100, 200, 128), (100, 200, 256), (-100, 100, 64), (0, 255, 255)],
                lambda a, b, t: (a * (256 - t) + b * t) >> 8,
            ),
        ),
        V3TaskDef(
            task_id="h3_avg_ceil_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_avg_ceil_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return overflow-safe signed ceiling average ceil((%a + %b) / 2): (%a | %b) - ((%a ^ %b) >>s 1) using `sar.i64`.",
            acceptance_desc="(3,4)->4; (-5,-4)->-4; (INT64_MAX,INT64_MAX)->INT64_MAX.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %orv: i64 = or.i64 %a, %b\n"
                "  %xo: i64 = xor.i64 %a, %b\n"
                "  %h: i64 = sar.i64 %xo, 1:i64\n"
                "  %r: i64 = sub.i64 %orv, %h\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (3, 4), (4, 8), (-5, -4), (-5, -3), ((1 << 63) - 1, (1 << 63) - 1), (-(1 << 63), -(1 << 63))],
                lambda a, b: (a + b + 1) >> 1,
            ),
        ),
        V3TaskDef(
            task_id="h3_u32_add_carry",
            stratum="int_bit",
            category="implement",
            fn_name="h3_u32_add_carry",
            params=(("%a", "i32"), ("%b", "i32")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return 1:i64 if unsigned 32-bit addition of %a and %b overflows 2^32 - 1 (carry out = 1), else 0:i64.",
            acceptance_desc="(-1, 1)->1; (10, 20)->0; (0x80000000, 0x80000000)->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %a64: i64 = zext.i64 %a\n"
                "  %b64: i64 = zext.i64 %b\n"
                "  %s: i64 = add.i64 %a64, %b64\n"
                "  %r: i64 = shr.i64 %s, 32:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i64",
                [(0, 0), (10, 20), (-1, 0), (-1, 1), (-2147483648, -2147483648), (2147483647, 2147483647)],
                lambda a, b: 1 if (_u32(a) + _u32(b)) >= (1 << 32) else 0,
            ),
        ),
        V3TaskDef(
            task_id="h3_sign_extend_16bit",
            stratum="int_bit",
            category="implement",
            fn_name="h3_sign_extend_16bit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Sign-extend the low 16 bits of %x (bits 0..15) to signed i64 (`shl.i64 %x, 48:i64` then `sar.i64 ..., 48:i64`).",
            acceptance_desc="32767->32767; 32768->-32768; 0x1FFFF->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shl.i64 %x, 48:i64\n"
                "  %r: i64 = sar.i64 %s, 48:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (32767,), (32768,), (65535,), (0x1FFFF,), (0xABCD8001,)],
                lambda x: ((x & 0xFFFF) - 0x10000) if (x & 0x8000) else (x & 0xFFFF),
            ),
        ),
        V3TaskDef(
            task_id="h3_flag_select_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h3_flag_select_i64",
            params=(("%flags", "i64"), ("%mask", "i64"), ("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return %a if (%flags & %mask) != 0, else %b.",
            acceptance_desc="(0x6, 0x2, 10, 20)->10; (0x4, 0x2, 10, 20)->20.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %t: i64 = and.i64 %flags, %mask\n"
                "  %nz: bool = ne.i64 %t, 0:i64\n"
                "  %r: i64 = select.i64 %nz, %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(0x6, 0x2, 10, 20), (0x4, 0x2, 10, 20), (0, -1, 1, 2), (-1, 1, 99, -99)],
                lambda f, m, a, b: a if (f & m) != 0 else b,
            ),
        ),
        V3TaskDef(
            task_id="h3_tri_ineq_bool",
            stratum="int_bit",
            category="implement",
            fn_name="h3_tri_ineq_bool",
            params=(("%a", "i64"), ("%b", "i64"), ("%c", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %a, %b, %c are all strictly positive (> 0) and satisfy the strict triangle inequality (a+b>c, a+c>b, b+c>a).",
            acceptance_desc="(3,4,5)->1:bool; (1,2,3)->0:bool; (-1,4,4)->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %pa: bool = gt.i64 %a, 0:i64\n"
                "  %pb: bool = gt.i64 %b, 0:i64\n"
                "  %pc: bool = gt.i64 %c, 0:i64\n"
                "  %p1: bool = and.bool %pa, %pb\n"
                "  %pos: bool = and.bool %p1, %pc\n"
                "  %ab: i64 = add.i64 %a, %b\n"
                "  %ac: i64 = add.i64 %a, %c\n"
                "  %bc: i64 = add.i64 %b, %c\n"
                "  %t1: bool = gt.i64 %ab, %c\n"
                "  %t2: bool = gt.i64 %ac, %b\n"
                "  %t3: bool = gt.i64 %bc, %a\n"
                "  %t12: bool = and.bool %t1, %t2\n"
                "  %tri: bool = and.bool %t12, %t3\n"
                "  %r: bool = and.bool %pos, %tri\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "bool",
                [(3, 4, 5), (1, 2, 3), (2, 2, 3), (-1, 4, 4), (0, 5, 5), (10, 2, 3)],
                lambda a, b, c: a > 0 and b > 0 and c > 0 and a + b > c and a + c > b and b + c > a,
            ),
        ),
    ]


# ===========================================================================
# Stratum 2: cfg_loop (24 SEALED tasks — distinct from dev_v3)
# ===========================================================================

def holdout_cfg_loop_defs() -> list[V3TaskDef]:
    def _icbrt(n: int) -> int:
        if n <= 0:
            return 0
        k = 0
        while (k + 1) ** 3 <= n:
            k += 1
        return k

    def _lucas(n: int) -> int:
        if n <= 0:
            return 2
        if n == 1:
            return 1
        a, b = 2, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    def _trib(n: int) -> int:
        if n <= 1:
            return 0
        if n == 2:
            return 1
        a, b, c = 0, 0, 1
        for _ in range(3, n + 1):
            a, b, c = b, c, a + b + c
        return c

    def _phi(n: int) -> int:
        if n <= 0:
            return 0
        res = n
        p = 2
        m = n
        while p * p <= m:
            if m % p == 0:
                while m % p == 0:
                    m //= p
                res -= res // p
            p += 1
        if m > 1:
            res -= res // m
        return res

    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        d = 2
        while d * d <= n:
            if n % d == 0:
                return False
            d += 1
        return True

    def _josephus(n: int, k: int) -> int:
        if n <= 0 or k <= 0:
            return 0
        r = 0
        for i in range(2, n + 1):
            r = (r + k) % i
        return r + 1

    def _lpf(n: int) -> int:
        if n < 2:
            return 0
        best = 1
        m = n
        d = 2
        while d * d <= m:
            while m % d == 0:
                best = d
                m //= d
            d += 1
        if m > 1:
            best = m
        return best

    def _persist(n: int) -> int:
        if n < 10:
            return 0
        st = 0
        while n >= 10:
            p = 1
            x = n
            while x > 0:
                p *= x % 10
                x //= 10
            n = p
            st += 1
        return st

    return [
        V3TaskDef(
            task_id="h3_icbrt_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_icbrt_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return floor(cbrt(%n)) (largest integer k >= 0 with k*k*k <= %n) for 0 <= %n <= 10^9. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 7->1, 8->2, 26->2, 27->3, 1000->10.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 1001:i64)\n"
                "loop(%lo: i64, %hi: i64):\n"
                "  %diff: i64 = sub.i64 %hi, %lo\n"
                "  %end: bool = le.i64 %diff, 1:i64\n"
                "  br %end, done(%lo), step(%lo, %hi)\n"
                "step(%slo: i64, %shi: i64):\n"
                "  %d: i64 = sub.i64 %shi, %slo\n"
                "  %h: i64 = shr.i64 %d, 1:i64\n"
                "  %mid: i64 = add.i64 %slo, %h\n"
                "  %sq: i64 = mul.i64 %mid, %mid\n"
                "  %cb: i64 = mul.i64 %sq, %mid\n"
                "  %ok: bool = le.i64 %cb, %n\n"
                "  %nlo: i64 = select.i64 %ok, %mid, %slo\n"
                "  %nhi: i64 = select.i64 %ok, %shi, %mid\n"
                "  br loop(%nlo, %nhi)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (7,), (8,), (26,), (27,), (64,), (999,), (1000,), (1000000,)],
                _icbrt,
            ),
        ),
        V3TaskDef(
            task_id="h3_lucas_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_lucas_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the %n-th Lucas number: L(0)=2, L(1)=1, L(n)=L(n-1)+L(n-2). Return 2:i64 if %n <= 0.",
            acceptance_desc="0->2, 1->1, 2->3, 5->11, 10->123.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(2:i64), loop(0:i64, 2:i64, 1:i64)\n"
                "loop(%i: i64, %a: i64, %b: i64):\n"
                "  %hit: bool = eq.i64 %i, %n\n"
                "  br %hit, done(%a), step(%i, %a, %b)\n"
                "step(%si: i64, %sa: i64, %sb: i64):\n"
                "  %c: i64 = add.i64 %sa, %sb\n"
                "  %i2: i64 = add.i64 %si, 1:i64\n"
                "  br loop(%i2, %sb, %c)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (3,), (5,), (10,), (20,)],
                _lucas,
            ),
        ),
        V3TaskDef(
            task_id="h3_tribonacci_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_tribonacci_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the %n-th Tribonacci number: T(0)=0, T(1)=0, T(2)=1, T(n)=T(n-1)+T(n-2)+T(n-3). Return 0:i64 if %n <= 1.",
            acceptance_desc="0->0, 1->0, 2->1, 3->1, 4->2, 5->4, 10->81.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, done(0:i64), loop(2:i64, 0:i64, 0:i64, 1:i64)\n"
                "loop(%i: i64, %a: i64, %b: i64, %c: i64):\n"
                "  %hit: bool = eq.i64 %i, %n\n"
                "  br %hit, done(%c), step(%i, %a, %b, %c)\n"
                "step(%si: i64, %sa: i64, %sb: i64, %sc: i64):\n"
                "  %ab: i64 = add.i64 %sa, %sb\n"
                "  %d: i64 = add.i64 %ab, %sc\n"
                "  %i2: i64 = add.i64 %si, 1:i64\n"
                "  br loop(%i2, %sb, %sc, %d)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (3,), (4,), (5,), (10,), (20,)],
                _trib,
            ),
        ),
        V3TaskDef(
            task_id="h3_is_palindrome_b10",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_is_palindrome_b10",
            params=(("%n", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %n >= 0 and its base-10 representation reads the same forwards and backwards (0:bool if %n < 0).",
            acceptance_desc="0->1, 121->1, 1221->1, 123->0, -121->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.i64 %n, 0:i64\n"
                "  br %neg, ret_false, loop(%n, 0:i64)\n"
                "loop(%x: i64, %rev: i64):\n"
                "  %z: bool = eq.i64 %x, 0:i64\n"
                "  br %z, check(%rev), step(%x, %rev)\n"
                "step(%sx: i64, %srev: i64):\n"
                "  %d: i64 = rem.i64 %sx, 10:i64\n"
                "  %r10: i64 = mul.i64 %srev, 10:i64\n"
                "  %rev2: i64 = add.i64 %r10, %d\n"
                "  %x2: i64 = div.i64 %sx, 10:i64\n"
                "  br loop(%x2, %rev2)\n"
                "check(%rv: i64):\n"
                "  %eqv: bool = eq.i64 %rv, %n\n"
                "  ret %eqv\n"
                "ret_false:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(-121,), (0,), (7,), (10,), (11,), (121,), (1221,), (12321,), (12345,)],
                lambda n: n >= 0 and str(n) == str(n)[::-1],
            ),
        ),
        V3TaskDef(
            task_id="h3_max_digit_b10",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_max_digit_b10",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the largest base-10 digit (0..9) of non-negative %n. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 3827->8, 1005->5, 9->9.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(%n, 0:i64)\n"
                "loop(%x: i64, %best: i64):\n"
                "  %d: i64 = rem.i64 %x, 10:i64\n"
                "  %gt: bool = gt.i64 %d, %best\n"
                "  %nb: i64 = select.i64 %gt, %d, %best\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, loop(%x2, %nb), done(%nb)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (9,), (1005,), (3827,), (1111,), (90421,)],
                lambda n: 0 if n <= 0 else max(int(c) for c in str(n)),
            ),
        ),
        V3TaskDef(
            task_id="h3_prod_digits_b10",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_prod_digits_b10",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the product of all base-10 digits of positive %n. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 234->24, 105->0, 99->81.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(%n, 1:i64)\n"
                "loop(%x: i64, %acc: i64):\n"
                "  %d: i64 = rem.i64 %x, 10:i64\n"
                "  %acc2: i64 = mul.i64 %acc, %d\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, loop(%x2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (7,), (105,), (234,), (99,), (12345,)],
                lambda n: 0 if n <= 0 else eval("*".join(str(n))),
            ),
        ),
        V3TaskDef(
            task_id="h3_euler_totient",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_euler_totient",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return Euler's totient phi(%n) (count of integers 1 <= k <= %n with gcd(k, %n) == 1) for %n >= 1. Return 0:i64 if %n <= 0.",
            acceptance_desc="1->1, 2->1, 6->2, 9->6, 12->4, 13->12.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), outer(%n, %n, 2:i64)\n"
                "outer(%m: i64, %res: i64, %p: i64):\n"
                "  %sq: i64 = mul.i64 %p, %p\n"
                "  %past: bool = gt.i64 %sq, %m\n"
                "  br %past, tail(%m, %res), chk(%m, %res, %p)\n"
                "chk(%cm: i64, %cr: i64, %cp: i64):\n"
                "  %remv: i64 = rem.i64 %cm, %cp\n"
                "  %div0: bool = eq.i64 %remv, 0:i64\n"
                "  %p2: i64 = add.i64 %cp, 1:i64\n"
                "  br %div0, strip(%cm, %cr, %cp), outer(%cm, %cr, %p2)\n"
                "strip(%sm: i64, %sr: i64, %sp: i64):\n"
                "  %rm: i64 = rem.i64 %sm, %sp\n"
                "  %more: bool = eq.i64 %rm, 0:i64\n"
                "  br %more, strip_div(%sm, %sr, %sp), update(%sm, %sr, %sp)\n"
                "strip_div(%dm: i64, %dr: i64, %dp: i64):\n"
                "  %m2: i64 = div.i64 %dm, %dp\n"
                "  br strip(%m2, %dr, %dp)\n"
                "update(%um: i64, %ur: i64, %up: i64):\n"
                "  %q: i64 = div.i64 %ur, %up\n"
                "  %nr: i64 = sub.i64 %ur, %q\n"
                "  %np: i64 = add.i64 %up, 1:i64\n"
                "  br outer(%um, %nr, %np)\n"
                "tail(%tm: i64, %tr: i64):\n"
                "  %gt1: bool = gt.i64 %tm, 1:i64\n"
                "  br %gt1, tail_fix(%tm, %tr), done(%tr)\n"
                "tail_fix(%fm: i64, %fr: i64):\n"
                "  %fq: i64 = div.i64 %fr, %fm\n"
                "  %fnr: i64 = sub.i64 %fr, %fq\n"
                "  br done(%fnr)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (6,), (9,), (12,), (13,), (36,), (100,), (97,)],
                _phi,
            ),
        ),
        V3TaskDef(
            task_id="h3_sum_proper_divisors",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_sum_proper_divisors",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of all proper positive divisors 1 <= d < %n where %n % d == 0. Return 0:i64 if %n <= 1.",
            acceptance_desc="1->0, 6->6, 12->16, 28->28, 7->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%d: i64, %acc: i64):\n"
                "  %remv: i64 = rem.i64 %n, %d\n"
                "  %ok: bool = eq.i64 %remv, 0:i64\n"
                "  %addv: i64 = select.i64 %ok, %d, 0:i64\n"
                "  %acc2: i64 = add.i64 %acc, %addv\n"
                "  %d2: i64 = add.i64 %d, 1:i64\n"
                "  %more: bool = lt.i64 %d2, %n\n"
                "  br %more, loop(%d2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (6,), (7,), (12,), (28,), (30,)],
                lambda n: sum(d for d in range(1, n) if n % d == 0),
            ),
        ),
        V3TaskDef(
            task_id="h3_is_perfect_square",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_is_perfect_square",
            params=(("%n", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %n >= 0 is a perfect square (k*k == %n for some integer k; 0 <= %n <= 10^12), else 0:bool.",
            acceptance_desc="-4->0, 0->1, 1->1, 2->0, 16->1, 15->0, 10000->1.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.i64 %n, 0:i64\n"
                "  br %neg, ret_false, loop(0:i64, 1000001:i64)\n"
                "loop(%lo: i64, %hi: i64):\n"
                "  %diff: i64 = sub.i64 %hi, %lo\n"
                "  %end: bool = le.i64 %diff, 1:i64\n"
                "  br %end, chk(%lo), step(%lo, %hi)\n"
                "step(%slo: i64, %shi: i64):\n"
                "  %d: i64 = sub.i64 %shi, %slo\n"
                "  %h: i64 = shr.i64 %d, 1:i64\n"
                "  %mid: i64 = add.i64 %slo, %h\n"
                "  %sq: i64 = mul.i64 %mid, %mid\n"
                "  %ok: bool = le.i64 %sq, %n\n"
                "  %nlo: i64 = select.i64 %ok, %mid, %slo\n"
                "  %nhi: i64 = select.i64 %ok, %shi, %mid\n"
                "  br loop(%nlo, %nhi)\n"
                "chk(%k: i64):\n"
                "  %sq2: i64 = mul.i64 %k, %k\n"
                "  %eqv: bool = eq.i64 %sq2, %n\n"
                "  ret %eqv\n"
                "ret_false:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(-4,), (0,), (1,), (2,), (4,), (15,), (16,), (99,), (100,), (10000,), (10001,)],
                lambda n: n >= 0 and math.isqrt(n) ** 2 == n,
            ),
        ),
        V3TaskDef(
            task_id="h3_count_primes_upto",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_count_primes_upto",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count how many prime numbers p satisfy 2 <= p <= %n. Return 0:i64 if %n < 2.",
            acceptance_desc="1->0, 2->1, 10->4, 20->8, 100->25.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lt2: bool = lt.i64 %n, 2:i64\n"
                "  br %lt2, done(0:i64), outer(2:i64, 0:i64)\n"
                "outer(%k: i64, %cnt: i64):\n"
                "  %past: bool = gt.i64 %k, %n\n"
                "  br %past, done(%cnt), inner(%k, %cnt, 2:i64)\n"
                "inner(%ik: i64, %ic: i64, %d: i64):\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %is_p: bool = gt.i64 %sq, %ik\n"
                "  br %is_p, add_p(%ik, %ic), chk(%ik, %ic, %d)\n"
                "chk(%ck: i64, %cc: i64, %cd: i64):\n"
                "  %remv: i64 = rem.i64 %ck, %cd\n"
                "  %comp: bool = eq.i64 %remv, 0:i64\n"
                "  %k2: i64 = add.i64 %ck, 1:i64\n"
                "  %d2: i64 = add.i64 %cd, 1:i64\n"
                "  br %comp, outer(%k2, %cc), inner(%ck, %cc, %d2)\n"
                "add_p(%pk: i64, %pc: i64):\n"
                "  %pc2: i64 = add.i64 %pc, 1:i64\n"
                "  %pk2: i64 = add.i64 %pk, 1:i64\n"
                "  br outer(%pk2, %pc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (10,), (20,), (50,), (100,)],
                lambda n: sum(1 for k in range(2, n + 1) if _is_prime(k)),
            ),
        ),
        V3TaskDef(
            task_id="h3_harmonic_floor_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_harmonic_floor_sum",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return sum_{k=1..%n} (%n / k) using integer floor division (`div.i64`). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 4->8, 6->14.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %q: i64 = div.i64 %n, %k\n"
                "  %acc2: i64 = add.i64 %acc, %q\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  %more: bool = le.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (4,), (6,), (10,), (50,)],
                lambda n: 0 if n <= 0 else sum(n // k for k in range(1, n + 1)),
            ),
        ),
        V3TaskDef(
            task_id="h3_bit_reverse_32",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_bit_reverse_32",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Reverse the order of the low 32 bits of %x (bit i -> bit 31-i) and return as unsigned 32-bit value in i64 (upper 32 bits 0).",
            acceptance_desc="1->0x80000000; 0x12345678->0x1E6A2C48.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64, %x, 0:i64)\n"
                "loop(%i: i64, %v: i64, %acc: i64):\n"
                "  %bit: i64 = and.i64 %v, 1:i64\n"
                "  %a1: i64 = shl.i64 %acc, 1:i64\n"
                "  %acc2: i64 = or.i64 %a1, %bit\n"
                "  %v2: i64 = shr.i64 %v, 1:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, 32:i64\n"
                "  br %more, loop(%i2, %v2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (0x80000000,), (0x12345678,), (0xFFFFFFFF,), (0xAABBCCDD,)],
                lambda x: int(f"{x & 0xFFFFFFFF:032b}"[::-1], 2),
            ),
        ),
        V3TaskDef(
            task_id="h3_trailing_zeros_fact",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_trailing_zeros_fact",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the number of trailing decimal zeros in %n! (Legendre's formula: sum floor(%n / 5) + floor(%n / 25) + ...). Return 0:i64 if %n < 5.",
            acceptance_desc="4->0, 5->1, 25->6, 100->24, 1000->249.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lt5: bool = lt.i64 %n, 5:i64\n"
                "  br %lt5, done(0:i64), loop(%n, 0:i64)\n"
                "loop(%x: i64, %acc: i64):\n"
                "  %q: i64 = div.i64 %x, 5:i64\n"
                "  %acc2: i64 = add.i64 %acc, %q\n"
                "  %more: bool = ge.i64 %q, 5:i64\n"
                "  br %more, loop(%q, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (4,), (5,), (10,), (25,), (100,), (1000,)],
                lambda n: (lambda s, x: s if x < 5 else 0)(0, n) if n < 5 else sum(n // (5 ** k) for k in range(1, 25)),
            ),
        ),
        V3TaskDef(
            task_id="h3_josephus_step",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_josephus_step",
            params=(("%n", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the 1-based Josephus survivor for %n >= 1 people eliminating every %k-th person (%k >= 1): initialize r = 0, for i = 2..%n set r = (r + %k) % i, return r + 1 (0 if %n <= 0 or %k <= 0).",
            acceptance_desc="(5,2)->3; (7,3)->4; (1,5)->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %bn: bool = le.i64 %n, 0:i64\n"
                "  %bk: bool = le.i64 %k, 0:i64\n"
                "  %bad: bool = or.bool %bn, %bk\n"
                "  br %bad, done(0:i64), chk1\n"
                "chk1:\n"
                "  %is1: bool = eq.i64 %n, 1:i64\n"
                "  br %is1, done(1:i64), loop(2:i64, 0:i64)\n"
                "loop(%i: i64, %r: i64):\n"
                "  %s: i64 = add.i64 %r, %k\n"
                "  %r2: i64 = rem.i64 %s, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %n\n"
                "  br %more, loop(%i2, %r2), finish(%r2)\n"
                "finish(%rf: i64):\n"
                "  %ans: i64 = add.i64 %rf, 1:i64\n"
                "  br done(%ans)\n"
                "done(%out: i64):\n"
                "  ret %out"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 2), (1, 5), (5, 2), (7, 3), (10, 4), (14, 2)],
                _josephus,
            ),
        ),
        V3TaskDef(
            task_id="h3_mod_inv_prime",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_mod_inv_prime",
            params=(("%a", "i64"), ("%p", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Given prime %p >= 3 and 1 <= %a < %p, return the modular multiplicative inverse of %a mod %p via Fermat's little theorem: %a^(%p - 2) mod %p.",
            acceptance_desc="(3,11)->4; (2,7)->4; (5,13)->8.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %exp0: i64 = sub.i64 %p, 2:i64\n"
                "  %b0: i64 = rem.i64 %a, %p\n"
                "  br loop(%b0, %exp0, 1:i64)\n"
                "loop(%b: i64, %e: i64, %res: i64):\n"
                "  %z: bool = eq.i64 %e, 0:i64\n"
                "  br %z, done(%res), step(%b, %e, %res)\n"
                "step(%sb: i64, %se: i64, %sr: i64):\n"
                "  %lsb: i64 = and.i64 %se, 1:i64\n"
                "  %odd: bool = ne.i64 %lsb, 0:i64\n"
                "  %pr: i64 = mul.i64 %sr, %sb\n"
                "  %prm: i64 = rem.i64 %pr, %p\n"
                "  %nr: i64 = select.i64 %odd, %prm, %sr\n"
                "  %bsq: i64 = mul.i64 %sb, %sb\n"
                "  %nb: i64 = rem.i64 %bsq, %p\n"
                "  %ne: i64 = shr.i64 %se, 1:i64\n"
                "  br loop(%nb, %ne, %nr)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(1, 7), (2, 7), (3, 11), (5, 13), (17, 101), (123, 997)],
                lambda a, p: pow(a, p - 2, p),
            ),
        ),
        V3TaskDef(
            task_id="h3_sum_cubes_to_n",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_sum_cubes_to_n",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return sum_{k=1..%n} k*k*k. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 3->36, 5->225.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %sq: i64 = mul.i64 %k, %k\n"
                "  %cb: i64 = mul.i64 %sq, %k\n"
                "  %acc2: i64 = add.i64 %acc, %cb\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  %more: bool = le.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (3,), (5,), (10,), (20,)],
                lambda n: 0 if n <= 0 else (n * (n + 1) // 2) ** 2,
            ),
        ),
        V3TaskDef(
            task_id="h3_count_digit_occurrences",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_count_digit_occurrences",
            params=(("%n", "i64"), ("%d", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count how many times base-10 digit %d (0..9) appears in non-negative %n (for %n == 0, return 1 if %d == 0 else 0).",
            acceptance_desc="(0,0)->1; (102030,0)->3; (777,7)->3; (123,9)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(%n, 0:i64)\n"
                "loop(%x: i64, %cnt: i64):\n"
                "  %dig: i64 = rem.i64 %x, 10:i64\n"
                "  %hit: bool = eq.i64 %dig, %d\n"
                "  %inc: i64 = zext.i64 %hit\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, loop(%x2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (0, 5), (102030, 0), (777, 7), (123456, 9), (90909, 9)],
                lambda n, d: str(n).count(str(d)),
            ),
        ),
        V3TaskDef(
            task_id="h3_largest_prime_factor",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_largest_prime_factor",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the largest prime factor of %n for %n >= 2. Return 0:i64 if %n < 2.",
            acceptance_desc="1->0, 2->2, 12->3, 28->7, 13195->29, 97->97.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lt2: bool = lt.i64 %n, 2:i64\n"
                "  br %lt2, done(0:i64), outer(%n, 2:i64, 1:i64)\n"
                "outer(%m: i64, %d: i64, %best: i64):\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %past: bool = gt.i64 %sq, %m\n"
                "  br %past, tail(%m, %best), chk(%m, %d, %best)\n"
                "chk(%cm: i64, %cd: i64, %cb: i64):\n"
                "  %remv: i64 = rem.i64 %cm, %cd\n"
                "  %div0: bool = eq.i64 %remv, 0:i64\n"
                "  %d2: i64 = add.i64 %cd, 1:i64\n"
                "  br %div0, divstep(%cm, %cd), outer(%cm, %d2, %cb)\n"
                "divstep(%dm: i64, %dd: i64):\n"
                "  %m2: i64 = div.i64 %dm, %dd\n"
                "  br outer(%m2, %dd, %dd)\n"
                "tail(%tm: i64, %tb: i64):\n"
                "  %gt1: bool = gt.i64 %tm, 1:i64\n"
                "  %res: i64 = select.i64 %gt1, %tm, %tb\n"
                "  br done(%res)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(1,), (2,), (12,), (28,), (49,), (97,), (13195,), (1024,)],
                _lpf,
            ),
        ),
        V3TaskDef(
            task_id="h3_catalan_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_catalan_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the %n-th Catalan number C(n) for 0 <= %n <= 15 using recurrence C(0)=1, C(i) = C(i-1) * (4*i - 2) / (i + 1). Return 1:i64 if %n <= 0.",
            acceptance_desc="0->1, 1->1, 2->2, 3->5, 4->14, 5->42, 10->16796.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(1:i64), loop(1:i64, 1:i64)\n"
                "loop(%i: i64, %c: i64):\n"
                "  %i4: i64 = mul.i64 %i, 4:i64\n"
                "  %numf: i64 = sub.i64 %i4, 2:i64\n"
                "  %p: i64 = mul.i64 %c, %numf\n"
                "  %den: i64 = add.i64 %i, 1:i64\n"
                "  %c2: i64 = div.i64 %p, %den\n"
                "  %more: bool = le.i64 %den, %n\n"
                "  br %more, loop(%den, %c2), done(%c2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (4,), (5,), (10,), (15,)],
                lambda n: 1 if n <= 0 else math.comb(2 * n, n) // (n + 1),
            ),
        ),
        V3TaskDef(
            task_id="h3_persistence_mul",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_persistence_mul",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the multiplicative persistence of non-negative %n: number of steps replacing %n with the product of its base-10 digits until %n < 10.",
            acceptance_desc="5->0, 39->3, 999->4, 77->4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br outer(%n, 0:i64)\n"
                "outer(%cur: i64, %st: i64):\n"
                "  %done0: bool = lt.i64 %cur, 10:i64\n"
                "  br %done0, done(%st), inner(%cur, 1:i64, %st)\n"
                "inner(%x: i64, %p: i64, %sst: i64):\n"
                "  %d: i64 = rem.i64 %x, 10:i64\n"
                "  %p2: i64 = mul.i64 %p, %d\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, inner(%x2, %p2, %sst), next_step(%p2, %sst)\n"
                "next_step(%np: i64, %nst0: i64):\n"
                "  %nst: i64 = add.i64 %nst0, 1:i64\n"
                "  br outer(%np, %nst)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (5,), (10,), (39,), (77,), (999,), (277777788888899,)],
                _persist,
            ),
        ),
        V3TaskDef(
            task_id="h3_sum_coprime",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_sum_coprime",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of all integers k (1 <= k <= %n) such that gcd(k, %n) == 1. Return 0:i64 if %n <= 0.",
            acceptance_desc="1->1, 6->6, 10->20, 7->21.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), outer(1:i64, 0:i64)\n"
                "outer(%k: i64, %acc: i64):\n"
                "  %past: bool = gt.i64 %k, %n\n"
                "  br %past, done(%acc), gcdl(%k, %n, %k, %acc)\n"
                "gcdl(%gx: i64, %gy: i64, %ok: i64, %oacc: i64):\n"
                "  %z: bool = eq.i64 %gy, 0:i64\n"
                "  br %z, after_gcd(%gx, %ok, %oacc), gstep(%gx, %gy, %ok, %oacc)\n"
                "gstep(%sx: i64, %sy: i64, %sk: i64, %sacc: i64):\n"
                "  %rm: i64 = rem.i64 %sx, %sy\n"
                "  br gcdl(%sy, %rm, %sk, %sacc)\n"
                "after_gcd(%g: i64, %ak: i64, %aacc: i64):\n"
                "  %cop: bool = eq.i64 %g, 1:i64\n"
                "  %addv: i64 = select.i64 %cop, %ak, 0:i64\n"
                "  %acc2: i64 = add.i64 %aacc, %addv\n"
                "  %k2: i64 = add.i64 %ak, 1:i64\n"
                "  br outer(%k2, %acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (6,), (7,), (10,), (15,), (20,)],
                lambda n: sum(k for k in range(1, n + 1) if math.gcd(k, n) == 1),
            ),
        ),
        V3TaskDef(
            task_id="h3_int_log10",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_int_log10",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return floor(log10(%n)) for %n >= 1 (0 for 1..9, 1 for 10..99, 2 for 100..999, etc.). Return -1:i64 if %n <= 0.",
            acceptance_desc="0->-1, 1->0, 9->0, 10->1, 999->2, 1000->3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(-1:i64), loop(%n, 0:i64)\n"
                "loop(%x: i64, %e: i64):\n"
                "  %ge10: bool = ge.i64 %x, 10:i64\n"
                "  br %ge10, step(%x, %e), done(%e)\n"
                "step(%sx: i64, %se: i64):\n"
                "  %x2: i64 = div.i64 %sx, 10:i64\n"
                "  %e2: i64 = add.i64 %se, 1:i64\n"
                "  br loop(%x2, %e2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (9,), (10,), (99,), (100,), (999,), (1000,), (1000000000,)],
                lambda n: -1 if n <= 0 else len(str(n)) - 1,
            ),
        ),
        V3TaskDef(
            task_id="h3_weighted_index_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_weighted_index_sum",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return sum_{i=1..%n} i * (i + 1). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->2, 3->20, 5->70.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %ip1: i64 = add.i64 %i, 1:i64\n"
                "  %term: i64 = mul.i64 %i, %ip1\n"
                "  %acc2: i64 = add.i64 %acc, %term\n"
                "  %more: bool = le.i64 %ip1, %n\n"
                "  br %more, loop(%ip1, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (3,), (5,), (10,), (30,)],
                lambda n: 0 if n <= 0 else n * (n + 1) * (n + 2) // 3,
            ),
        ),
        V3TaskDef(
            task_id="h3_count_popcnt_match",
            stratum="cfg_loop",
            category="implement",
            fn_name="h3_count_popcnt_match",
            params=(("%lo", "i64"), ("%hi", "i64"), ("%target", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count how many integers k in [%lo, %hi] inclusive have popcount(k) == %target (using `popcnt.i64`). Return 0:i64 if %lo > %hi.",
            acceptance_desc="(0,7,2)->3 (3,5,6); (1,8,1)->4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %lo, %hi\n"
                "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
                "loop(%k: i64, %cnt: i64):\n"
                "  %pc: i64 = popcnt.i64 %k\n"
                "  %hit: bool = eq.i64 %pc, %target\n"
                "  %inc: i64 = zext.i64 %hit\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %last: bool = eq.i64 %k, %hi\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br %last, done(%cnt2), loop(%k2, %cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(5, 2, 1), (0, 7, 2), (1, 8, 1), (0, 15, 3), (0, 31, 0)],
                lambda lo, hi, t: 0 if lo > hi else sum(1 for k in range(lo, hi + 1) if _u64(k).bit_count() == t),
            ),
        ),
    ]


# ===========================================================================
# Stratum 3: mem_ptr (24 SEALED tasks — distinct from dev_v3)
# ===========================================================================

def holdout_mem_ptr_defs() -> list[V3TaskDef]:
    def _second_max(arr: list[int], n: int) -> int:
        s = sorted(arr[:n])
        return s[-2]

    def _longest_inc(arr: list[int], n: int) -> int:
        if n <= 0:
            return 0
        best = cur = 1
        for i in range(1, n):
            if arr[i] > arr[i - 1]:
                cur += 1
                best = max(best, cur)
            else:
                cur = 1
        return best

    def _compact_nz(arr: list[int], n: int) -> tuple[int, list[int]]:
        nz = [x for x in arr[:n] if x != 0]
        return len(nz), nz + [0] * (n - len(nz)) + arr[n:]

    def _lex_cmp(a: list[int], b: list[int], n: int) -> int:
        for i in range(n):
            if a[i] < b[i]:
                return -1
            if a[i] > b[i]:
                return 1
        return 0

    return [
        V3TaskDef(
            task_id="h3_arr_argmin_i64",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_argmin_i64",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the 0-based index of the FIRST occurrence of the minimum signed i64 element in %a of length %n. Return -1:i64 if %n <= 0.",
            acceptance_desc="[5,1,1,9]->1; [-2,-9,-3]->1; empty->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(-1:i64), nonempty\n"
                "nonempty:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  %one: bool = eq.i64 %n, 1:i64\n"
                "  br %one, done(0:i64), loop(1:i64, %v0, 0:i64)\n"
                "loop(%i: i64, %best: i64, %idx: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %lt, %v, %best\n"
                "  %ni: i64 = select.i64 %lt, %i, %idx\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb, %ni), done(%ni)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [9], "n": 1}, {"a": [5, 1, 1, 9], "n": 4}, {"a": [-2, -9, -3], "n": 3}],
                lambda tc: -1 if tc["n"] <= 0 else tc["a"][:tc["n"]].index(min(tc["a"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_range_span",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_range_span",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return max(a) - min(a) over the %n signed i64 elements of %a. Return 0:i64 if %n <= 1.",
            acceptance_desc="[-3, 10, 4, -8]->18; [5]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, done(0:i64), init\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br loop(1:i64, %v0, %v0)\n"
                "loop(%i: i64, %lo: i64, %hi: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %lo\n"
                "  %gt: bool = gt.i64 %v, %hi\n"
                "  %nlo: i64 = select.i64 %lt, %v, %lo\n"
                "  %nhi: i64 = select.i64 %gt, %v, %hi\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nlo, %nhi), finish(%nlo, %nhi)\n"
                "finish(%flo: i64, %fhi: i64):\n"
                "  %span: i64 = sub.i64 %fhi, %flo\n"
                "  br done(%span)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [5], "n": 0}, {"a": [5], "n": 1}, {"a": [-3, 10, 4, -8], "n": 4}, {"a": [7, 7, 7], "n": 3}],
                lambda tc: 0 if tc["n"] <= 1 else max(tc["a"][:tc["n"]]) - min(tc["a"][:tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_second_max",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_second_max",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Given signed i64 array %a of length %n >= 2, return the second-largest element (i.e. sorted[n-2], so duplicates of the maximum count as the second-largest too).",
            acceptance_desc="[3,9,5,1]->5; [7,7,2]->7; [-10,-2,-5]->-5.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  %p1: ptr = ptradd.ptr %a, 8:i64\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %ge: bool = ge.i64 %v0, %v1\n"
                "  %m1: i64 = select.i64 %ge, %v0, %v1\n"
                "  %m2: i64 = select.i64 %ge, %v1, %v0\n"
                "  %two: bool = le.i64 %n, 2:i64\n"
                "  br %two, done(%m2), loop(2:i64, %m1, %m2)\n"
                "loop(%i: i64, %b1: i64, %b2: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %gt1: bool = gt.i64 %v, %b1\n"
                "  %gt2: bool = gt.i64 %v, %b2\n"
                "  %cand2: i64 = select.i64 %gt2, %v, %b2\n"
                "  %nb1: i64 = select.i64 %gt1, %v, %b1\n"
                "  %nb2: i64 = select.i64 %gt1, %b1, %cand2\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb1, %nb2), done(%nb2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [4, 9], "n": 2}, {"a": [3, 9, 5, 1], "n": 4}, {"a": [7, 7, 2], "n": 3}, {"a": [-10, -2, -5, -1], "n": 4}],
                lambda tc: _second_max(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_is_strict_dec",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_is_strict_dec",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="bool",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return 1:bool iff %a (length %n) is strictly decreasing (a[i] > a[i+1] for all 0 <= i < %n - 1). Return 1:bool if %n <= 1.",
            acceptance_desc="[9,5,2,-1]->1:bool; [9,5,5,1]->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, ret_true, loop(1:i64)\n"
                "loop(%i: i64):\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %im1, 8:i64\n"
                "  %o1: i64 = mul.i64 %i, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %bad: bool = le.i64 %v0, %v1\n"
                "  br %bad, ret_false, next(%i)\n"
                "next(%ni: i64):\n"
                "  %i2: i64 = add.i64 %ni, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), ret_true\n"
                "ret_true:\n"
                "  ret 1:bool\n"
                "ret_false:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "bool",
                [{"a": [1], "n": 0}, {"a": [1], "n": 1}, {"a": [9, 5, 2, -1], "n": 4}, {"a": [9, 5, 5, 1], "n": 4}, {"a": [1, 2], "n": 2}],
                lambda tc: all(tc["a"][i] > tc["a"][i + 1] for i in range(max(0, tc["n"] - 1))),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_lower_bound",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_lower_bound",
            params=(("%a", "ptr"), ("%n", "i64"), ("%target", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Given non-decreasing signed i64 array %a of length %n, return the smallest index i in 0..%n such that a[i] >= %target (return %n if all elements are < %target, or 0 if %n <= 0).",
            acceptance_desc="([1,3,3,7],4,3)->1; ([1,3,7],3,9)->3; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, %n)\n"
                "loop(%lo: i64, %hi: i64):\n"
                "  %end: bool = ge.i64 %lo, %hi\n"
                "  br %end, done(%lo), step(%lo, %hi)\n"
                "step(%slo: i64, %shi: i64):\n"
                "  %d: i64 = sub.i64 %shi, %slo\n"
                "  %h: i64 = shr.i64 %d, 1:i64\n"
                "  %mid: i64 = add.i64 %slo, %h\n"
                "  %off: i64 = mul.i64 %mid, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %target\n"
                "  %mp1: i64 = add.i64 %mid, 1:i64\n"
                "  %nlo: i64 = select.i64 %lt, %mp1, %slo\n"
                "  %nhi: i64 = select.i64 %lt, %shi, %mid\n"
                "  br loop(%nlo, %nhi)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [1], "n": 0, "extra": (5,)},
                    {"a": [1, 3, 3, 7, 10], "n": 5, "extra": (3,)},
                    {"a": [1, 3, 3, 7, 10], "n": 5, "extra": (0,)},
                    {"a": [1, 3, 3, 7, 10], "n": 5, "extra": (11,)},
                    {"a": [1, 3, 3, 7, 10], "n": 5, "extra": (6,)},
                ],
                lambda tc: 0 if tc["n"] <= 0 else next((i for i, x in enumerate(tc["a"][:tc["n"]]) if x >= tc["extra"][0]), tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_count_in_range",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_count_in_range",
            params=(("%a", "ptr"), ("%n", "i64"), ("%lo", "i64"), ("%hi", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Count how many of the first %n elements of %a satisfy %lo <= a[i] <= %hi. Return 0:i64 if %n <= 0.",
            acceptance_desc="([-5,0,3,10,12], 5, 0, 10)->3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %ge: bool = ge.i64 %v, %lo\n"
                "  %le: bool = le.i64 %v, %hi\n"
                "  %in: bool = and.bool %ge, %le\n"
                "  %inc: i64 = zext.i64 %in\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0, "extra": (0, 5)}, {"a": [-5, 0, 3, 10, 12], "n": 5, "extra": (0, 10)}, {"a": [1, 2, 3], "n": 3, "extra": (5, 1)}],
                lambda tc: sum(1 for x in tc["a"][:tc["n"]] if tc["extra"][0] <= x <= tc["extra"][1]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_l1_dist",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_l1_dist",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return L1 distance sum_{i=0..%n-1} |a[i] - b[i]| between two i64 arrays. Return 0:i64 if %n <= 0.",
            acceptance_desc="([1,5,-2],[4,1,3],3)->12.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %d: i64 = sub.i64 %va, %vb\n"
                "  %neg: bool = lt.i64 %d, 0:i64\n"
                "  %md: i64 = sub.i64 0:i64, %d\n"
                "  %ad: i64 = select.i64 %neg, %md, %d\n"
                "  %acc2: i64 = add.i64 %acc, %ad\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "i64",
                [{"a": [1], "b": [9], "n": 0}, {"a": [1, 5, -2], "b": [4, 1, 3], "n": 3}, {"a": [7, 7], "b": [7, 7], "n": 2}],
                lambda tc: sum(abs(x - y) for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_l2_sq_dist",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_l2_sq_dist",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return squared L2 distance sum_{i=0..%n-1} (a[i] - b[i])^2 between two i64 arrays. Return 0:i64 if %n <= 0.",
            acceptance_desc="([1,2,3],[4,2,-1],3)->25.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %d: i64 = sub.i64 %va, %vb\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %acc2: i64 = add.i64 %acc, %sq\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "i64",
                [{"a": [1], "b": [9], "n": 0}, {"a": [1, 2, 3], "b": [4, 2, -1], "n": 3}],
                lambda tc: sum((x - y) ** 2 for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_count_mismatches",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_count_mismatches",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Count how many positions 0 <= i < %n have a[i] != b[i]. Return 0:i64 if %n <= 0.",
            acceptance_desc="([1,2,3,4],[1,9,3,8],4)->2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %ne: bool = ne.i64 %va, %vb\n"
                "  %inc: i64 = zext.i64 %ne\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "i64",
                [{"a": [1], "b": [2], "n": 0}, {"a": [1, 2, 3, 4], "b": [1, 9, 3, 8], "n": 4}, {"a": [5, 5], "b": [5, 5], "n": 2}],
                lambda tc: sum(1 for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]]) if x != y),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_is_palindrome",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_is_palindrome",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="bool",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return 1:bool iff i64 array %a (length %n) is palindromic: a[i] == a[n - 1 - i] for all i. Return 1:bool if %n <= 1.",
            acceptance_desc="[1,2,3,2,1]->1:bool; [1,2,3,1]->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  br %small, ret_true, loop(0:i64, %last)\n"
                "loop(%l: i64, %r: i64):\n"
                "  %ol: i64 = mul.i64 %l, 8:i64\n"
                "  %or: i64 = mul.i64 %r, 8:i64\n"
                "  %pl: ptr = ptradd.ptr %a, %ol\n"
                "  %pr: ptr = ptradd.ptr %a, %or\n"
                "  %vl: i64 = load.i64 %pl\n"
                "  %vr: i64 = load.i64 %pr\n"
                "  %neq: bool = ne.i64 %vl, %vr\n"
                "  br %neq, ret_false, next(%l, %r)\n"
                "next(%nl: i64, %nr: i64):\n"
                "  %l2: i64 = add.i64 %nl, 1:i64\n"
                "  %r2: i64 = sub.i64 %nr, 1:i64\n"
                "  %more: bool = lt.i64 %l2, %r2\n"
                "  br %more, loop(%l2, %r2), ret_true\n"
                "ret_true:\n"
                "  ret 1:bool\n"
                "ret_false:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "bool",
                [{"a": [1], "n": 0}, {"a": [5], "n": 1}, {"a": [1, 2, 3, 2, 1], "n": 5}, {"a": [1, 2, 2, 1], "n": 4}, {"a": [1, 2, 3, 1], "n": 4}],
                lambda tc: tc["a"][:tc["n"]] == list(reversed(tc["a"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_count_peaks",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_count_peaks",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Count strict interior local peaks: indices 1 <= i <= %n - 2 where a[i] > a[i-1] AND a[i] > a[i+1]. Return 0:i64 if %n < 3.",
            acceptance_desc="[1,5,2,6,3,3,1]->2; [1,2]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %small: bool = lt.i64 %n, 3:i64\n"
                "  %lim: i64 = sub.i64 %n, 1:i64\n"
                "  br %small, done(0:i64), loop(1:i64, 0:i64, %lim)\n"
                "loop(%i: i64, %cnt: i64, %lm: i64):\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %ip1: i64 = add.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %im1, 8:i64\n"
                "  %o1: i64 = mul.i64 %i, 8:i64\n"
                "  %o2: i64 = mul.i64 %ip1, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %p2: ptr = ptradd.ptr %a, %o2\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %v2: i64 = load.i64 %p2\n"
                "  %g0: bool = gt.i64 %v1, %v0\n"
                "  %g2: bool = gt.i64 %v1, %v2\n"
                "  %pk: bool = and.bool %g0, %g2\n"
                "  %inc: i64 = zext.i64 %pk\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %more: bool = lt.i64 %ip1, %lm\n"
                "  br %more, loop(%ip1, %cnt2, %lm), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1, 2], "n": 2}, {"a": [1, 5, 2, 6, 3, 3, 1], "n": 7}, {"a": [1, 2, 3, 4], "n": 4}],
                lambda tc: sum(1 for i in range(1, tc["n"] - 1) if tc["a"][i] > tc["a"][i - 1] and tc["a"][i] > tc["a"][i + 1]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_longest_inc_run",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_longest_inc_run",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the length of the longest contiguous strictly increasing run (a[i] > a[i-1]) in %a (length %n). Return 0:i64 if %n <= 0, 1:i64 if %n == 1.",
            acceptance_desc="[1,3,5,4,7,8,9,2]->4; [5,4,3]->1; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), nonempty\n"
                "nonempty:\n"
                "  %one: bool = eq.i64 %n, 1:i64\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br %one, done(1:i64), loop(1:i64, %v0, 1:i64, 1:i64)\n"
                "loop(%i: i64, %prev: i64, %cur: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %inc: bool = gt.i64 %v, %prev\n"
                "  %cp1: i64 = add.i64 %cur, 1:i64\n"
                "  %cur2: i64 = select.i64 %inc, %cp1, 1:i64\n"
                "  %gt: bool = gt.i64 %cur2, %best\n"
                "  %best2: i64 = select.i64 %gt, %cur2, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %v, %cur2, %best2), done(%best2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [5], "n": 1}, {"a": [1, 3, 5, 4, 7, 8, 9, 2], "n": 8}, {"a": [5, 4, 3], "n": 3}],
                lambda tc: _longest_inc(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_abs_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_abs_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Replace each of the first %n signed i64 elements of %a in place with |a[i]|. Do nothing if %n <= 0.",
            acceptance_desc="[-3,0,5,-9]->[3,0,5,9].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %neg: bool = lt.i64 %v, 0:i64\n"
                "  %nv: i64 = sub.i64 0:i64, %v\n"
                "  %av: i64 = select.i64 %neg, %nv, %v\n"
                "  store.i64 %p, %av\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [-2], "n": 0}, {"a": [-3, 0, 5, -9], "n": 4}],
                lambda tc: (None, [abs(x) for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_rotate_right1",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_rotate_right1",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Cyclically rotate %n i64 elements of %a right by 1 position (a[n-1] moves to a[0], a[i] becomes old a[i-1]). Do nothing if %n <= 1.",
            acceptance_desc="[10,20,30,40]->[40,10,20,30].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, done, init\n"
                "init:\n"
                "  %lasti: i64 = sub.i64 %n, 1:i64\n"
                "  %lo: i64 = mul.i64 %lasti, 8:i64\n"
                "  %lp: ptr = ptradd.ptr %a, %lo\n"
                "  %lastv: i64 = load.i64 %lp\n"
                "  br loop(%lasti, %lastv)\n"
                "loop(%i: i64, %lv: i64):\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %im1, 8:i64\n"
                "  %o1: i64 = mul.i64 %i, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v: i64 = load.i64 %p0\n"
                "  store.i64 %p1, %v\n"
                "  %more: bool = gt.i64 %im1, 0:i64\n"
                "  br %more, loop(%im1, %lv), head(%lv)\n"
                "head(%hv: i64):\n"
                "  store.i64 %a, %hv\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [7], "n": 1}, {"a": [1, 2], "n": 2}, {"a": [10, 20, 30, 40, 50], "n": 5}],
                lambda tc: (None, ([tc["a"][tc["n"] - 1]] + tc["a"][:tc["n"] - 1]) if tc["n"] > 1 else tc["a"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_replace_val_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_replace_val_inplace",
            params=(("%a", "ptr"), ("%n", "i64"), ("%oldv", "i64"), ("%newv", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Replace every occurrence of %oldv in %a (length %n) with %newv in place, and return the count of replaced elements (0:i64 if %n <= 0).",
            acceptance_desc="([1,2,1,3],4,1,9)->[9,2,9,3], ret=2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %hit: bool = eq.i64 %v, %oldv\n"
                "  %nv: i64 = select.i64 %hit, %newv, %v\n"
                "  store.i64 %p, %nv\n"
                "  %inc: i64 = zext.i64 %hit\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "i64",
                [{"a": [1, 2], "n": 0, "extra": (1, 9)}, {"a": [1, 2, 1, 3, 1], "n": 5, "extra": (1, 9)}],
                lambda tc: (sum(1 for x in tc["a"][:tc["n"]] if x == tc["extra"][0]), [tc["extra"][1] if x == tc["extra"][0] else x for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_adj_diff_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_adj_diff_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute inverse prefix sum (adjacent differences) in place: leave a[0] unchanged, and for i = 1..%n-1 set a[i] = old a[i] - old a[i-1] (iterate backwards!). No-op if %n <= 1.",
            acceptance_desc="[3,5,9,10]->[3,2,4,1].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  br %small, done, loop(%last)\n"
                "loop(%i: i64):\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %im1, 8:i64\n"
                "  %o1: i64 = mul.i64 %i, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %d: i64 = sub.i64 %v1, %v0\n"
                "  store.i64 %p1, %d\n"
                "  %more: bool = gt.i64 %im1, 0:i64\n"
                "  br %more, loop(%im1), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [7], "n": 1}, {"a": [3, 5, 9, 10], "n": 4}, {"a": [10, 4, 4, -2], "n": 4}],
                lambda tc: (None, ([tc["a"][0]] + [tc["a"][i] - tc["a"][i - 1] for i in range(1, tc["n"])]) if tc["n"] > 1 else tc["a"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_compact_nonzero",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_compact_nonzero",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Move all non-zero i64 elements of %a (length %n) to the front in place preserving their relative order, zero-fill the remaining tail slots, and return the count of non-zero elements (0 if %n <= 0).",
            acceptance_desc="[0,5,0,-2,3,0]->[5,-2,3,0,0,0], ret=3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), scan(0:i64, 0:i64)\n"
                "scan(%i: i64, %w: i64):\n"
                "  %io: i64 = mul.i64 %i, 8:i64\n"
                "  %pi: ptr = ptradd.ptr %a, %io\n"
                "  %v: i64 = load.i64 %pi\n"
                "  %nz: bool = ne.i64 %v, 0:i64\n"
                "  br %nz, put(%i, %w, %v), adv(%i, %w)\n"
                "put(%pi2: i64, %pw: i64, %pv: i64):\n"
                "  %wo: i64 = mul.i64 %pw, 8:i64\n"
                "  %pwp: ptr = ptradd.ptr %a, %wo\n"
                "  store.i64 %pwp, %pv\n"
                "  %pw2: i64 = add.i64 %pw, 1:i64\n"
                "  br adv(%pi2, %pw2)\n"
                "adv(%ai: i64, %aw: i64):\n"
                "  %i2: i64 = add.i64 %ai, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, scan(%i2, %aw), zero_check(%aw, %aw)\n"
                "zero_check(%z: i64, %cnt: i64):\n"
                "  %zmore: bool = lt.i64 %z, %n\n"
                "  br %zmore, zero_step(%z, %cnt), done(%cnt)\n"
                "zero_step(%zi: i64, %zc: i64):\n"
                "  %zo: i64 = mul.i64 %zi, 8:i64\n"
                "  %zp: ptr = ptradd.ptr %a, %zo\n"
                "  store.i64 %zp, 0:i64\n"
                "  %zi2: i64 = add.i64 %zi, 1:i64\n"
                "  br zero_check(%zi2, %zc)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [0, 5, 0, -2, 3, 0], "n": 6}, {"a": [0, 0, 0], "n": 3}, {"a": [1, 2, 3], "n": 3}],
                lambda tc: _compact_nz(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_fill_iota",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_fill_iota",
            params=(("%a", "ptr"), ("%n", "i64"), ("%start", "i64"), ("%step", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Fill %a[i] = %start + i * %step for i = 0..%n-1. Do nothing if %n <= 0.",
            acceptance_desc="(n=4, start=10, step=-3)->[10,7,4,1].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64, %start)\n"
                "loop(%i: i64, %cur: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  store.i64 %p, %cur\n"
                "  %cur2: i64 = add.i64 %cur, %step\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cur2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [0, 0], "n": 0, "extra": (1, 2)}, {"a": [0, 0, 0, 0], "n": 4, "extra": (10, -3)}],
                lambda tc: (None, [tc["extra"][0] + i * tc["extra"][1] for i in range(tc["n"])] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_zip_max",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_zip_max",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute dst[i] = max(a[i], b[i]) (signed) for i = 0..%n-1. Do nothing if %n <= 0.",
            acceptance_desc="([1,8,-3],[4,2,-9])->[4,8,-3].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %gt: bool = gt.i64 %va, %vb\n"
                "  %m: i64 = select.i64 %gt, %va, %vb\n"
                "  store.i64 %pd, %m\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_a_b_n_void", "void",
                [{"a": [1, 2], "b": [3, 4], "n": 0, "dst_len": 2}, {"a": [1, 8, -3, 0], "b": [4, 2, -9, 0], "n": 4}],
                lambda tc: [max(x, y) for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])],
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_running_max_copy",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_running_max_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Write running prefix maximum into %dst: dst[i] = max(src[0..i]) for 0 <= i < %n. Do nothing if %n <= 0.",
            acceptance_desc="[-5,-2,-8,3,1]->[-5,-2,-2,3,3].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, init\n"
                "init:\n"
                "  %v0: i64 = load.i64 %src\n"
                "  store.i64 %dst, %v0\n"
                "  %one: bool = eq.i64 %n, 1:i64\n"
                "  br %one, done, loop(1:i64, %v0)\n"
                "loop(%i: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %gt: bool = gt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %gt, %v, %best\n"
                "  store.i64 %pd, %nb\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_void", "void",
                [{"a": [1], "n": 0, "dst_len": 1}, {"a": [-5, -2, -8, 3, 1], "n": 5}],
                lambda tc: [max(tc["a"][:i + 1]) for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_filter_even",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_filter_even",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Copy all even i64 elements ((v & 1) == 0) from %src (length %n) into %dst preserving order, and return the count written (0:i64 if %n <= 0).",
            acceptance_desc="[1,4,-2,7,0,9]->[4,-2,0], ret=3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %w: i64):\n"
                "  %so: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %so\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %b: i64 = and.i64 %v, 1:i64\n"
                "  %even: bool = eq.i64 %b, 0:i64\n"
                "  br %even, write(%i, %w, %v), adv(%i, %w)\n"
                "write(%wi: i64, %ww: i64, %wv: i64):\n"
                "  %do: i64 = mul.i64 %ww, 8:i64\n"
                "  %pd: ptr = ptradd.ptr %dst, %do\n"
                "  store.i64 %pd, %wv\n"
                "  %ww2: i64 = add.i64 %ww, 1:i64\n"
                "  br adv(%wi, %ww2)\n"
                "adv(%ai: i64, %aw: i64):\n"
                "  %i2: i64 = add.i64 %ai, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %aw), done(%aw)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_ret", "i64",
                [{"a": [2], "n": 0, "dst_len": 1}, {"a": [1, 4, -2, 7, 0, 9], "n": 6, "dst_len": 6}, {"a": [1, 3, 5], "n": 3, "dst_len": 3}],
                lambda tc: (lambda ev: (len(ev), ev))([x for x in tc["a"][:tc["n"]] if (x & 1) == 0]),
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_stride2_gather",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_stride2_gather",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Gather every second i64 element: for i = 0..%n-1 write dst[i] = src[2 * i] (%src has at least 2*%n elements). Do nothing if %n <= 0.",
            acceptance_desc="src=[10,11,20,21,30,31], n=3 -> dst=[10,20,30].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %so: i64 = mul.i64 %i, 16:i64\n"
                "  %do: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %so\n"
                "  %pd: ptr = ptradd.ptr %dst, %do\n"
                "  %v: i64 = load.i64 %ps\n"
                "  store.i64 %pd, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_void", "void",
                [{"a": [1, 2], "n": 0, "dst_len": 1}, {"a": [10, 11, 20, 21, 30, 31, 40, 41], "n": 4, "dst_len": 4}],
                lambda tc: [tc["a"][2 * i] for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h3_arr_lex_cmp",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_arr_lex_cmp",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Lexicographically compare two signed i64 arrays %a and %b of length %n: return -1:i64 at the first index where a[i] < b[i], 1:i64 where a[i] > b[i], or 0:i64 if all %n elements match (or %n <= 0).",
            acceptance_desc="([1,2,3],[1,2,5],3)->-1; ([1,9],[1,2],2)->1; equal->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %lt: bool = lt.i64 %va, %vb\n"
                "  br %lt, done(-1:i64), chk_gt(%i, %va, %vb)\n"
                "chk_gt(%gi: i64, %ga: i64, %gb: i64):\n"
                "  %gt: bool = gt.i64 %ga, %gb\n"
                "  br %gt, done(1:i64), next(%gi)\n"
                "next(%ni: i64):\n"
                "  %i2: i64 = add.i64 %ni, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done(0:i64)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "i64",
                [{"a": [1], "b": [9], "n": 0}, {"a": [1, 2, 3], "b": [1, 2, 5], "n": 3}, {"a": [1, 9], "b": [1, 2], "n": 2}, {"a": [-5, 0], "b": [-5, 0], "n": 2}],
                lambda tc: _lex_cmp(tc["a"], tc["b"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_bytes_to_upper_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h3_bytes_to_upper_inplace",
            params=(("%p", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Convert ASCII lowercase bytes ('a'=97 .. 'z'=122) in the %n-byte buffer at %p to uppercase (subtract 32) in place using `load8.i64`/`store8.i64`; leave all other bytes unchanged. Do nothing if %n <= 0.",
            acceptance_desc="'Rig-v3! az'->'RIG-V3! AZ'.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %b: i64 = load8.i64 %bp\n"
                "  %ge: bool = ge.i64 %b, 97:i64\n"
                "  %le: bool = le.i64 %b, 122:i64\n"
                "  %lo: bool = and.bool %ge, %le\n"
                "  %up: i64 = sub.i64 %b, 32:i64\n"
                "  %nb: i64 = select.i64 %lo, %up, %b\n"
                "  store8.i64 %bp, %nb\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "inplace_bytes", "void",
                [{"s": "abc", "n": 0}, {"s": "Rig-v3! az", "n": 10}, {"s": "123XYZ", "n": 6}],
                lambda tc: tc["s"][:tc["n"]].upper() + tc["s"][tc["n"]:],
            ),
        ),
    ]


# ===========================================================================
# Stratum 4: float_simd (20 SEALED tasks — distinct from dev_v3)
# ===========================================================================

def holdout_float_simd_defs() -> list[V3TaskDef]:
    def _proj3(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
        s = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
        return (b[0] * s, b[1] * s, b[2] * s, 0.0)

    return [
        V3TaskDef(
            task_id="h3_f32_abs_diff",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_abs_diff",
            params=(("%a", "f32"), ("%b", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return |%a - %b| in f32 using `sub.f32` and `abs.f32`.",
            acceptance_desc="(3.5, 8.0)->4.5; (-2.0, -5.5)->3.5.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %d: f32 = sub.f32 %a, %b\n"
                "  %r: f32 = abs.f32 %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(3.5, 8.0), (-2.0, -5.5), (4.0, 4.0), (-1.25, 2.75)],
                lambda a, b: abs(a - b),
            ),
        ),
        V3TaskDef(
            task_id="h3_f32_inv_lerp",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_inv_lerp",
            params=(("%a", "f32"), ("%b", "f32"), ("%x", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Compute unclamped inverse lerp (%x - %a) / (%b - %a) in f32 (%a != %b).",
            acceptance_desc="(10,20,15)->0.5; (0,4,1)->0.25.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %num: f32 = sub.f32 %x, %a\n"
                "  %den: f32 = sub.f32 %b, %a\n"
                "  %r: f32 = div.f32 %num, %den\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(10.0, 20.0, 15.0), (0.0, 4.0, 1.0), (-4.0, 4.0, 0.0), (2.0, 6.0, 10.0)],
                lambda a, b, x: (x - a) / (b - a),
            ),
        ),
        V3TaskDef(
            task_id="h3_f32_discriminant",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_discriminant",
            params=(("%a", "f32"), ("%b", "f32"), ("%c", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the quadratic discriminant %b*%b - 4.0*%a*%c in f32.",
            acceptance_desc="(1,-5,6)->1.0; (2,4,2)->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %bb: f32 = mul.f32 %b, %b\n"
                "  %ac: f32 = mul.f32 %a, %c\n"
                "  %f4: f32 = mul.f32 4.0:f32, %ac\n"
                "  %r: f32 = sub.f32 %bb, %f4\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(1.0, -5.0, 6.0), (2.0, 4.0, 2.0), (1.0, 1.0, 1.0), (-1.5, 3.0, 2.0)],
                lambda a, b, c: b * b - 4.0 * a * c,
            ),
        ),
        V3TaskDef(
            task_id="h3_f32_step",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_step",
            params=(("%edge", "f32"), ("%x", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return GLSL-style step(%edge, %x) in f32: 0.0:f32 if %x < %edge, else 1.0:f32.",
            acceptance_desc="(0.5, 0.2)->0.0; (0.5, 0.5)->1.0; (0.5, 0.8)->1.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %lt: bool = lt.f32 %x, %edge\n"
                "  %r: f32 = select.f32 %lt, 0.0:f32, 1.0:f32\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(0.5, 0.2), (0.5, 0.5), (0.5, 0.8), (-1.0, -2.0), (-1.0, 0.0)],
                lambda e, x: 0.0 if x < e else 1.0,
            ),
        ),
        V3TaskDef(
            task_id="h3_f32_ceil_to_i64",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_ceil_to_i64",
            params=(("%x", "f32"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute ceil(%x) using `ceil.f32` and convert to signed i64 via `fptosi.i64`.",
            acceptance_desc="2.1->3, 2.0->2, -2.1->-2, -0.5->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %c: f32 = ceil.f32 %x\n"
                "  %r: i64 = fptosi.i64 %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "i64",
                [(0.0,), (2.0,), (2.1,), (-2.1,), (-0.5,), (99.01,)],
                lambda x: math.ceil(x),
            ),
        ),
        V3TaskDef(
            task_id="h3_f32_snap_grid",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_snap_grid",
            params=(("%x", "f32"), ("%step", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Snap %x to the nearest multiple of positive %step: round.f32(%x / %step) * %step.",
            acceptance_desc="(1.3, 0.5)->1.5; (1.2, 0.5)->1.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %q: f32 = div.f32 %x, %step\n"
                "  %rq: f32 = round.f32 %q\n"
                "  %r: f32 = mul.f32 %rq, %step\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(1.3, 0.5), (1.2, 0.5), (-1.3, 0.5), (7.4, 2.0), (0.0, 0.25)],
                lambda x, s: round(x / s) * s,
            ),
        ),
        V3TaskDef(
            task_id="h3_f32_rms2",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32_rms2",
            params=(("%a", "f32"), ("%b", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return root-mean-square sqrt(0.5 * (%a*%a + %b*%b)) in f32.",
            acceptance_desc="(3,3)->3.0; (0,4)->sqrt(8).",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %aa: f32 = mul.f32 %a, %a\n"
                "  %s: f32 = fma.f32 %b, %b, %aa\n"
                "  %h: f32 = mul.f32 %s, 0.5:f32\n"
                "  %r: f32 = sqrt.f32 %h\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(0.0, 0.0), (3.0, 3.0), (0.0, 4.0), (-6.0, 8.0)],
                lambda a, b: math.sqrt(0.5 * (a * a + b * b)),
            ),
        ),
        V3TaskDef(
            task_id="h3_f64_lerp",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f64_lerp",
            params=(("%a", "f64"), ("%b", "f64"), ("%t", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Compute unclamped linear interpolation %a + (%b - %a) * %t in f64 double precision.",
            acceptance_desc="Tested with tol 1e-9.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %d: f64 = sub.f64 %b, %a\n"
                "  %r: f64 = fma.f64 %d, %t, %a\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64", "f64"), "f64",
                [(0.0, 10.0, 0.25), (-5.5, 4.5, 0.5), (1.23456789, 9.87654321, 0.1)],
                lambda a, b, t: a + (b - a) * t,
                tol=1e-9,
            ),
        ),
        V3TaskDef(
            task_id="h3_f64_abs_max",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f64_abs_max",
            params=(("%a", "f64"), ("%b", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Return max(|%a|, |%b|) in f64 using `abs.f64` and `max.f64`.",
            acceptance_desc="(-7.5, 3.2)->7.5.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %aa: f64 = abs.f64 %a\n"
                "  %ab: f64 = abs.f64 %b\n"
                "  %r: f64 = max.f64 %aa, %ab\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64"), "f64",
                [(-7.5, 3.2), (1.0, -9.25), (0.0, 0.0), (4.5, 4.5)],
                lambda a, b: max(abs(a), abs(b)),
                tol=1e-9,
            ),
        ),
        V3TaskDef(
            task_id="h3_f64_int_to_ratio",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f64_int_to_ratio",
            params=(("%num", "i64"), ("%den", "i64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Convert signed i64 %num and non-zero %den to f64 via `sitofp.f64` and return %num / %den as f64.",
            acceptance_desc="(3,4)->0.75; (-5,2)->-2.5.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %fn: f64 = sitofp.f64 %num\n"
                "  %fd: f64 = sitofp.f64 %den\n"
                "  %r: f64 = div.f64 %fn, %fd\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("i64", "i64"), "f64",
                [(0, 5), (3, 4), (-5, 2), (1, 8), (100, 3)],
                lambda n, d: float(n) / float(d),
                tol=1e-9,
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_sum_lanes",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_sum_lanes",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the sum of all 4 lanes (x + y + z + w) of `f32x4` %v as `f32`.",
            acceptance_desc="(1.5,-2.5,3.0,4.0)->6.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %ones: f32x4 = splat.f32x4 1.0:f32\n"
                "  %r: f32 = dot4.f32 %v, %ones\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((1.5, -2.5, 3.0, 4.0),), ((0.0, 0.0, 0.0, 0.0),), ((-1.0, -2.0, -3.0, -4.0),)],
                lambda v: sum(v),
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_project3",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_project3",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Return the 3D orthogonal projection of %a onto non-zero vector %b: (dot3(a,b) / dot3(b,b)) * b, with lane 3 set to 0.0:f32.",
            acceptance_desc="proj((3,4,5,99), (2,0,0,7)) -> (3,0,0,0).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %ab: f32 = dot3.f32 %a, %b\n"
                "  %bb: f32 = dot3.f32 %b, %b\n"
                "  %s: f32 = div.f32 %ab, %bb\n"
                "  %sv: f32x4 = splat.f32x4 %s\n"
                "  %p: f32x4 = mul.f32x4 %b, %sv\n"
                "  %r: f32x4 = insert.f32x4 %p, 0.0:f32, 3:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32x4",
                [((3.0, 4.0, 5.0, 99.0), (2.0, 0.0, 0.0, 7.0)), ((1.0, 2.0, 3.0, 5.0), (1.0, 1.0, 0.0, 4.0))],
                _proj3,
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_hadamard_fma",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_hadamard_fma",
            params=(("%a", "f32x4"), ("%b", "f32x4"), ("%c", "f32x4")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Compute lane-wise fused multiply-add %a * %b + %c on three `f32x4` vectors using `fma.f32x4`.",
            acceptance_desc="Elementwise a[i]*b[i]+c[i].",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %r: f32x4 = fma.f32x4 %a, %b, %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4", "f32x4"), "f32x4",
                [((1.0, 2.0, 3.0, 4.0), (2.0, -1.0, 0.5, 3.0), (10.0, 5.0, -1.5, 0.0))],
                lambda a, b, c: tuple(a[i] * b[i] + c[i] for i in range(4)),
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_abs_sum3",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_abs_sum3",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the 3D L1 norm |x| + |y| + |z| of `f32x4` %v (ignoring lane 3) using `abs.f32x4` and `extract.f32` (or `dot3.f32` with splat 1.0).",
            acceptance_desc="(-1.5, 2.0, -3.5, 100.0)->7.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %av: f32x4 = abs.f32x4 %v\n"
                "  %ones: f32x4 = splat.f32x4 1.0:f32\n"
                "  %r: f32 = dot3.f32 %av, %ones\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((-1.5, 2.0, -3.5, 100.0),), ((0.0, -4.0, 0.5, -50.0),)],
                lambda v: abs(v[0]) + abs(v[1]) + abs(v[2]),
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_set_w_one",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_set_w_one",
            params=(("%v", "f32x4"),),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Return `f32x4` %v with lane 3 (w) replaced by 1.0:f32 (`insert.f32x4 %v, 1.0:f32, 3:i64`).",
            acceptance_desc="(2,3,4,99)->(2,3,4,1).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %r: f32x4 = insert.f32x4 %v, 1.0:f32, 3:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32x4",
                [((2.0, 3.0, 4.0, 99.0),), ((-1.5, 0.0, 7.25, -5.0),)],
                lambda v: (v[0], v[1], v[2], 1.0),
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_min_elem",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_min_elem",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the minimum across all 4 lanes min(x, y, z, w) of `f32x4` %v using `extract.f32` and `min.f32`.",
            acceptance_desc="(3,-1,5,-4)->-4.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %x: f32 = extract.f32 %v, 0:i64\n"
                "  %y: f32 = extract.f32 %v, 1:i64\n"
                "  %z: f32 = extract.f32 %v, 2:i64\n"
                "  %w: f32 = extract.f32 %v, 3:i64\n"
                "  %m1: f32 = min.f32 %x, %y\n"
                "  %m2: f32 = min.f32 %z, %w\n"
                "  %r: f32 = min.f32 %m1, %m2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((3.0, -1.0, 5.0, -4.0),), ((10.0, 2.0, 8.0, 9.0),)],
                lambda v: min(v),
            ),
        ),
        V3TaskDef(
            task_id="h3_vec4_build_sumw",
            stratum="float_simd",
            category="implement",
            fn_name="h3_vec4_build_sumw",
            params=(("%x", "f32"), ("%y", "f32"), ("%z", "f32")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Construct an `f32x4` with lanes (%x, %y, %z, %x + %y + %z) using `vec4.f32x4`.",
            acceptance_desc="(1,2,3)->(1,2,3,6).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %xy: f32 = add.f32 %x, %y\n"
                "  %w: f32 = add.f32 %xy, %z\n"
                "  %r: f32x4 = vec4.f32x4 %x, %y, %z, %w\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32x4",
                [(1.0, 2.0, 3.0), (-2.5, 4.0, 1.5)],
                lambda x, y, z: (x, y, z, x + y + z),
            ),
        ),
        V3TaskDef(
            task_id="h3_f32x8_fma_copy",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32x8_fma_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%s", "f32"), ("%b", "f32")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute dst[i] = src[i] * %s + %b for %n contiguous f32 elements (%n is a non-negative multiple of 8; use `loadu.f32x8`, `splat.f32x8`, `fma.f32x8`, `storeu.f32x8`; no-op if %n <= 0).",
            acceptance_desc="16-element f32x8 affine transform with sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %sv: f32x8 = splat.f32x8 %s\n"
                "  %bv: f32x8 = splat.f32x8 %b\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %v: f32x8 = loadu.f32x8 %ps\n"
                "  %r: f32x8 = fma.f32x8 %v, %sv, %bv\n"
                "  storeu.f32x8 %pd, %r\n"
                "  %i2: i64 = add.i64 %i, 8:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [{"a": [float(i - 6) * 0.5 for i in range(16)], "n": 16, "extra_f32": (2.5, -1.0)}],
                lambda tc: [x * tc["extra_f32"][0] + tc["extra_f32"][1] for x in tc["a"]],
            ),
        ),
        V3TaskDef(
            task_id="h3_f32x8_sub_abs_copy",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32x8_sub_abs_copy",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute dst[i] = |a[i] - b[i]| for %n contiguous f32 elements (%n is a non-negative multiple of 8; use `loadu.f32x8`, `sub.f32x8`, `abs.f32x8`, `storeu.f32x8`; no-op if %n <= 0).",
            acceptance_desc="16-element abs diff with sentinels.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %va: f32x8 = loadu.f32x8 %pa\n"
                "  %vb: f32x8 = loadu.f32x8 %pb\n"
                "  %d: f32x8 = sub.f32x8 %va, %vb\n"
                "  %r: f32x8 = abs.f32x8 %d\n"
                "  storeu.f32x8 %pd, %r\n"
                "  %i2: i64 = add.i64 %i, 8:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_a_b_n",
                [{"a": [float(i) for i in range(16)], "b": [float(15 - i) * 0.5 for i in range(16)], "n": 16}],
                lambda tc: [abs(x - y) for x, y in zip(tc["a"], tc["b"])],
            ),
        ),
        V3TaskDef(
            task_id="h3_f32x8_sum_reduce",
            stratum="float_simd",
            category="implement",
            fn_name="h3_f32x8_sum_reduce",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("no_syscall", "leaf"),
            contract="Return the sum of %n contiguous f32 elements at %a (%n is a non-negative multiple of 8; return 0.0:f32 if %n <= 0; you may accumulate in `f32x8` and spill to `alloca 32:i64` for horizontal sum, or loop scalar `load.f32`).",
            acceptance_desc="Tested on lengths 0, 8, and 16.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %z8: f32x8 = splat.f32x8 0.0:f32\n"
                "  br %empty, done(0.0:f32), vloop(0:i64, %z8)\n"
                "vloop(%i: i64, %acc: f32x8):\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32x8 = loadu.f32x8 %p\n"
                "  %acc2: f32x8 = add.f32x8 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 8:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, vloop(%i2, %acc2), hsum(%acc2)\n"
                "hsum(%fv: f32x8):\n"
                "  %tmp: ptr = alloca 32:i64\n"
                "  store.f32x8 %tmp, %fv\n"
                "  br sloop(0:i64, 0.0:f32, %tmp)\n"
                "sloop(%j: i64, %s: f32, %tp: ptr):\n"
                "  %jo: i64 = mul.i64 %j, 4:i64\n"
                "  %jp: ptr = ptradd.ptr %tp, %jo\n"
                "  %lv: f32 = load.f32 %jp\n"
                "  %s2: f32 = add.f32 %s, %lv\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  %smore: bool = lt.i64 %j2, 8:i64\n"
                "  br %smore, sloop(%j2, %s2, %tp), done(%s2)\n"
                "done(%r: f32):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [1.0] * 8, "n": 0},
                    {"a": [float(i + 1) * 0.5 for i in range(8)], "n": 8},
                    {"a": [float(i - 5) * 0.25 for i in range(16)], "n": 16},
                ],
                lambda tc: sum(tc["a"][:tc["n"]]),
            ),
        ),
    ]
