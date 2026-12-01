"""eval_dev_v3 Part A: Strata 1-4 (int_bit=24, cfg_loop=24, mem_ptr=24, float_simd=20 -> 92 tasks)."""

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
# Stratum 1: int_bit (24 tasks)
# ===========================================================================

def dev_int_bit_defs() -> list[V3TaskDef]:
    return [
        V3TaskDef(
            task_id="d3_align_up_pow2",
            stratum="int_bit",
            category="implement",
            fn_name="d3_align_up_pow2",
            params=(("%x", "i64"), ("%align", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Round non-negative %x up to the next multiple of power-of-two %align (>= 1): (%x + (%align - 1)) & ~(%align - 1).",
            acceptance_desc="(0,16)->0, (1,16)->16, (16,16)->16, (17,16)->32.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %m: i64 = sub.i64 %align, 1:i64\n"
                "  %s: i64 = add.i64 %x, %m\n"
                "  %inv: i64 = xor.i64 %m, -1:i64\n"
                "  %r: i64 = and.i64 %s, %inv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 1), (0, 16), (1, 16), (15, 16), (16, 16), (17, 16), (63, 64), (65, 64), (1000, 256), (4096, 4096)],
                lambda x, a: (x + (a - 1)) & ~(a - 1),
            ),
        ),
        V3TaskDef(
            task_id="d3_align_down_pow2",
            stratum="int_bit",
            category="implement",
            fn_name="d3_align_down_pow2",
            params=(("%x", "i64"), ("%align", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Round %x down to the nearest multiple of power-of-two %align (>= 1): %x & ~(%align - 1).",
            acceptance_desc="(17,16)->16, (16,16)->16, (15,16)->0, (100,64)->64.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %m: i64 = sub.i64 %align, 1:i64\n"
                "  %inv: i64 = xor.i64 %m, -1:i64\n"
                "  %r: i64 = and.i64 %x, %inv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 16), (1, 16), (15, 16), (16, 16), (31, 16), (100, 64), (4097, 4096), (7, 1)],
                lambda x, a: x & ~(a - 1),
            ),
        ),
        V3TaskDef(
            task_id="d3_is_aligned_pow2",
            stratum="int_bit",
            category="implement",
            fn_name="d3_is_aligned_pow2",
            params=(("%x", "i64"), ("%align", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %x is a multiple of power-of-two %align (>= 1), i.e., (%x & (%align - 1)) == 0.",
            acceptance_desc="(32,16)->1:bool, (33,16)->0:bool, (0,64)->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %m: i64 = sub.i64 %align, 1:i64\n"
                "  %remv: i64 = and.i64 %x, %m\n"
                "  %r: bool = eq.i64 %remv, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "bool",
                [(0, 64), (64, 64), (63, 64), (65, 64), (128, 16), (129, 16), (7, 1), (4096, 4096), (4092, 4096)],
                lambda x, a: (x & (a - 1)) == 0,
            ),
        ),
        V3TaskDef(
            task_id="d3_clear_lowest_bit",
            stratum="int_bit",
            category="implement",
            fn_name="d3_clear_lowest_bit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Clear the lowest set 1-bit of %x: return %x & (%x - 1) (0 -> 0).",
            acceptance_desc="0->0, 1->0, 6->4, 12->8, -1->-2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %m1: i64 = sub.i64 %x, 1:i64\n"
                "  %r: i64 = and.i64 %x, %m1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (6,), (12,), (0xF0,), (-1,), (-2,), (1 << 40,)],
                lambda x: _s64(_u64(x) & _u64(x - 1)),
            ),
        ),
        V3TaskDef(
            task_id="d3_isolate_lowest_bit",
            stratum="int_bit",
            category="implement",
            fn_name="d3_isolate_lowest_bit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Isolate the lowest set 1-bit of %x: return %x & (0 - %x) (0 -> 0).",
            acceptance_desc="0->0, 6->2, 12->4, 8->8, -1->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %neg: i64 = sub.i64 0:i64, %x\n"
                "  %r: i64 = and.i64 %x, %neg\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (6,), (12,), (8,), (0x180,), (-1,), (-8,), (1 << 62,)],
                lambda x: _s64(_u64(x) & _u64(-x)),
            ),
        ),
        V3TaskDef(
            task_id="d3_rotl64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_rotl64",
            params=(("%x", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Rotate the 64 bits of %x left by %k bits (%k is in 1..63 inclusive; use logical `shr.i64` for the wrapped bits).",
            acceptance_desc="rotl64(1, 3)->8, rotl64(1<<63, 1)->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %hi: i64 = shl.i64 %x, %k\n"
                "  %rk: i64 = sub.i64 64:i64, %k\n"
                "  %lo: i64 = shr.i64 %x, %rk\n"
                "  %r: i64 = or.i64 %hi, %lo\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(1, 3), (-(1 << 63), 1), (0x123456789ABCDEF0, 8), (0x123456789ABCDEF0, 32), (-1, 17), (0, 5), (5, 63)],
                lambda x, k: _s64(((_u64(x) << k) | (_u64(x) >> (64 - k)))),
            ),
        ),
        V3TaskDef(
            task_id="d3_rotr32",
            stratum="int_bit",
            category="implement",
            fn_name="d3_rotr32",
            params=(("%x", "i32"), ("%k", "i32")),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Rotate the 32 bits of %x right by %k bits (%k is in 1..31 inclusive; use logical `shr.i32` and `shl.i32`).",
            acceptance_desc="rotr32(1, 1)->-2147483648, rotr32(0x12345678, 8)->0x78123456.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %lo: i32 = shr.i32 %x, %k\n"
                "  %lk: i32 = sub.i32 32:i32, %k\n"
                "  %hi: i32 = shl.i32 %x, %lk\n"
                "  %r: i32 = or.i32 %lo, %hi\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i32",
                [(1, 1), (8, 3), (0x12345678, 8), (0x12345678, 16), (-1, 7), (0, 12), (0x80000001, 1)],
                lambda x, k: _s32(((_u32(x) >> k) | (_u32(x) << (32 - k)))),
            ),
        ),
        V3TaskDef(
            task_id="d3_u32_pack_pair",
            stratum="int_bit",
            category="implement",
            fn_name="d3_u32_pack_pair",
            params=(("%lo", "i32"), ("%hi", "i32")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Pack two 32-bit values into one i64: zero-extend %lo into bits 0..31 and %hi into bits 32..63 (use `zext.i64`).",
            acceptance_desc="(1, 2)->(2<<32)|1; (-1, 0)->0xffffffff.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %a: i64 = zext.i64 %lo\n"
                "  %b: i64 = zext.i64 %hi\n"
                "  %bs: i64 = shl.i64 %b, 32:i64\n"
                "  %r: i64 = or.i64 %a, %bs\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i64",
                [(0, 0), (1, 2), (-1, 0), (0, -1), (-1, -1), (0x12345678, 0x76543210)],
                lambda lo, hi: _s64(_u32(lo) | (_u32(hi) << 32)),
            ),
        ),
        V3TaskDef(
            task_id="d3_u32_hi_lane",
            stratum="int_bit",
            category="implement",
            fn_name="d3_u32_hi_lane",
            params=(("%x", "i64"),),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Extract bits 32..63 of %x as an `i32` (`shr.i64 %x, 32:i64` then `trunc.i32`).",
            acceptance_desc="(5<<32 | 99)->5, -1->-1.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %hi: i64 = shr.i64 %x, 32:i64\n"
                "  %r: i32 = trunc.i32 %hi\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i64",), "i32",
                [(0,), (12345,), (5 << 32 | 99,), (-1,), (0x7FFFFFFF << 32,), (-(1 << 63),)],
                lambda x: _s32(_u64(x) >> 32),
            ),
        ),
        V3TaskDef(
            task_id="d3_gray_encode",
            stratum="int_bit",
            category="implement",
            fn_name="d3_gray_encode",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the 64-bit binary-reflected Gray code of %x: %x ^ (%x >>u 1) using logical `shr.i64`.",
            acceptance_desc="0->0, 1->1, 2->3, 3->2, 4->6, 7->4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shr.i64 %x, 1:i64\n"
                "  %r: i64 = xor.i64 %x, %s\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (4,), (7,), (15,), (255,), (-1,), (-(1 << 63),)],
                lambda x: _s64(_u64(x) ^ (_u64(x) >> 1)),
            ),
        ),
        V3TaskDef(
            task_id="d3_signed_midpoint",
            stratum="int_bit",
            category="implement",
            fn_name="d3_signed_midpoint",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the overflow-safe floor average of signed i64 %a and %b: (%a & %b) + ((%a ^ %b) >>s 1) using arithmetic `sar.i64`.",
            acceptance_desc="(4,8)->6, (-5,-3)->-4, (INT64_MAX,INT64_MAX)->INT64_MAX.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lo: i64 = and.i64 %a, %b\n"
                "  %xo: i64 = xor.i64 %a, %b\n"
                "  %half: i64 = sar.i64 %xo, 1:i64\n"
                "  %r: i64 = add.i64 %lo, %half\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (4, 8), (3, 4), (-5, -3), (-4, 3), ((1 << 63) - 1, (1 << 63) - 1), (-(1 << 63), -(1 << 63)), (-(1 << 63), (1 << 63) - 1)],
                lambda a, b: (a + b) >> 1,
            ),
        ),
        V3TaskDef(
            task_id="d3_umax_i64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_umax_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the unsigned 64-bit maximum of %a and %b (use `ugt.i64` and `select.i64`).",
            acceptance_desc="(0,-1)->-1, (5,100)->100, (-2,-1)->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %gt: bool = ugt.i64 %a, %b\n"
                "  %r: i64 = select.i64 %gt, %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (0, -1), (-1, 0), (5, 100), (-2, -1), (-(1 << 63), (1 << 63) - 1)],
                lambda a, b: a if _u64(a) > _u64(b) else b,
            ),
        ),
        V3TaskDef(
            task_id="d3_uclamp_i64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_uclamp_i64",
            params=(("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Clamp %x into unsigned 64-bit range [%lo, %hi] (%lo <=u %hi is guaranteed by caller). Use `ult.i64` and `ugt.i64`.",
            acceptance_desc="(5,10,20)->10, (-1,0,100)->100, (-2,-5,-1)->-2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lt: bool = ult.i64 %x, %lo\n"
                "  %t: i64 = select.i64 %lt, %lo, %x\n"
                "  %gt: bool = ugt.i64 %t, %hi\n"
                "  %r: i64 = select.i64 %gt, %hi, %t\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(5, 10, 20), (15, 10, 20), (25, 10, 20), (-1, 0, 100), (0, 5, -1), (-2, -5, -1), (-10, -5, -1)],
                lambda x, lo, hi: lo if _u64(x) < _u64(lo) else (hi if _u64(x) > _u64(hi) else x),
            ),
        ),
        V3TaskDef(
            task_id="d3_ceil_udiv_i64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_ceil_udiv_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return unsigned ceiling division ceil(%a /u %b) for %b != 0 (return 0:i64 if %a == 0; avoid overflow via `((%a - 1) /u %b) + 1` using `udiv.i64`).",
            acceptance_desc="(0,5)->0, (1,5)->1, (5,5)->1, (6,5)->2, (-1,2)->2^63.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %a, 0:i64\n"
                "  br %z, zero, pos\n"
                "zero:\n"
                "  ret 0:i64\n"
                "pos:\n"
                "  %am1: i64 = sub.i64 %a, 1:i64\n"
                "  %q: i64 = udiv.i64 %am1, %b\n"
                "  %r: i64 = add.i64 %q, 1:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 5), (1, 5), (5, 5), (6, 5), (100, 10), (101, 10), (-1, 2), (-1, 1), (-1, -1)],
                lambda a, b: 0 if a == 0 else _s64(((_u64(a) - 1) // _u64(b)) + 1),
            ),
        ),
        V3TaskDef(
            task_id="d3_next_multiple_i64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_next_multiple_i64",
            params=(("%x", "i64"), ("%m", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Given %x >= 0 and %m > 0, return the smallest multiple of %m that is >= %x.",
            acceptance_desc="(0,7)->0, (1,7)->7, (7,7)->7, (8,7)->14, (20,5)->20.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %remv: i64 = rem.i64 %x, %m\n"
                "  %z: bool = eq.i64 %remv, 0:i64\n"
                "  %diff: i64 = sub.i64 %m, %remv\n"
                "  %up: i64 = add.i64 %x, %diff\n"
                "  %r: i64 = select.i64 %z, %x, %up\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 7), (1, 7), (7, 7), (8, 7), (14, 7), (15, 7), (20, 5), (99, 10), (100, 1)],
                lambda x, m: x if x % m == 0 else x + (m - (x % m)),
            ),
        ),
        V3TaskDef(
            task_id="d3_median3_i64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_median3_i64",
            params=(("%a", "i64"), ("%b", "i64"), ("%c", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the signed median (middle value) of three i64 integers %a, %b, %c.",
            acceptance_desc="(1,2,3)->2, (9,-5,4)->4, (7,7,2)->7.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %ab: bool = lt.i64 %a, %b\n"
                "  %lo1: i64 = select.i64 %ab, %a, %b\n"
                "  %hi1: i64 = select.i64 %ab, %b, %a\n"
                "  %hc: bool = lt.i64 %hi1, %c\n"
                "  %mid1: i64 = select.i64 %hc, %hi1, %c\n"
                "  %lm: bool = gt.i64 %lo1, %mid1\n"
                "  %r: i64 = select.i64 %lm, %lo1, %mid1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(1, 2, 3), (3, 2, 1), (2, 3, 1), (9, -5, 4), (-10, -20, -15), (7, 7, 2), (7, 2, 2), (5, 5, 5)],
                lambda a, b, c: sorted([a, b, c])[1],
            ),
        ),
        V3TaskDef(
            task_id="d3_abs_i32_to_i64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_abs_i32_to_i64",
            params=(("%x", "i32"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the exact non-negative absolute value of signed `i32` %x as `i64` (sign-extend via `sext.i64` first so INT32_MIN=-2147483648 returns +2147483648).",
            acceptance_desc="0->0, -5->5, 42->42, -2147483648->2147483648.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %x64: i64 = sext.i64 %x\n"
                "  %neg: bool = lt.i64 %x64, 0:i64\n"
                "  %nx: i64 = sub.i64 0:i64, %x64\n"
                "  %r: i64 = select.i64 %neg, %nx, %x64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32",), "i64",
                [(0,), (1,), (-1,), (42,), (-42,), (2147483647,), (-2147483648,)],
                lambda x: abs(_s32(x)),
            ),
        ),
        V3TaskDef(
            task_id="d3_sat_sub_i32",
            stratum="int_bit",
            category="implement",
            fn_name="d3_sat_sub_i32",
            params=(("%a", "i32"), ("%b", "i32")),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Return signed saturating 32-bit difference (%a - %b) clamped to [-2147483648, 2147483647] as `i32`.",
            acceptance_desc="(-2147483648, 1)->-2147483648; (2147483647, -1)->2147483647; (10, 3)->7.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %a64: i64 = sext.i64 %a\n"
                "  %b64: i64 = sext.i64 %b\n"
                "  %d: i64 = sub.i64 %a64, %b64\n"
                "  %hi: bool = gt.i64 %d, 2147483647:i64\n"
                "  %c1: i64 = select.i64 %hi, 2147483647:i64, %d\n"
                "  %lo: bool = lt.i64 %c1, -2147483648:i64\n"
                "  %c2: i64 = select.i64 %lo, -2147483648:i64, %c1\n"
                "  %r: i32 = trunc.i32 %c2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i32",
                [(10, 3), (-10, 5), (-2147483648, 1), (-2147483648, 100), (2147483647, -1), (2147483647, -2147483648), (0, -2147483648)],
                lambda a, b: max(-2147483648, min(2147483647, _s32(a) - _s32(b))),
            ),
        ),
        V3TaskDef(
            task_id="d3_sign_extend_12bit",
            stratum="int_bit",
            category="implement",
            fn_name="d3_sign_extend_12bit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Sign-extend the low 12 bits of %x (bits 0..11, ignoring upper bits) to signed i64 (`shl.i64 %x, 52:i64` then `sar.i64 ..., 52:i64`).",
            acceptance_desc="0->0, 2047->2047, 2048->-2048, 4095->-1, 0x1FFF->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shl.i64 %x, 52:i64\n"
                "  %r: i64 = sar.i64 %s, 52:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2047,), (2048,), (4095,), (0x1FFF,), (0x1005,), (-1,), (0xABCDE801,)],
                lambda x: ((x & 0xFFF) - 0x1000) if (x & 0x800) else (x & 0xFFF),
            ),
        ),
        V3TaskDef(
            task_id="d3_mask_n_bits",
            stratum="int_bit",
            category="implement",
            fn_name="d3_mask_n_bits",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return a 64-bit mask with the lowest %n bits set to 1: return 0:i64 if %n <= 0, -1:i64 if %n >= 64, else (1 << %n) - 1.",
            acceptance_desc="0->0, -3->0, 1->1, 4->15, 64->-1, 100->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, zero, chk_hi\n"
                "zero:\n"
                "  ret 0:i64\n"
                "chk_hi:\n"
                "  %ge64: bool = ge.i64 %n, 64:i64\n"
                "  br %ge64, all1, mid\n"
                "all1:\n"
                "  ret -1:i64\n"
                "mid:\n"
                "  %s: i64 = shl.i64 1:i64, %n\n"
                "  %r: i64 = sub.i64 %s, 1:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (4,), (8,), (32,), (63,), (64,), (100,)],
                lambda n: 0 if n <= 0 else (-1 if n >= 64 else (1 << n) - 1),
            ),
        ),
        V3TaskDef(
            task_id="d3_bswap_i32_low",
            stratum="int_bit",
            category="implement",
            fn_name="d3_bswap_i32_low",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Byte-swap the low 32 bits of %x and zero the upper 32 bits (e.g. `0x12345678` -> `0x78563412`; using `bswap.i64` then `shr.i64 32:i64`).",
            acceptance_desc="0x12345678->0x78563412; 0xFF000000->0xFF.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sw: i64 = bswap.i64 %x\n"
                "  %r: i64 = shr.i64 %sw, 32:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (0x12345678,), (0xFF000000,), (0xAABBCCDD,), (0x1122334455667788,), (-1,)],
                lambda x: (((x & 0xFF) << 24) | (((x >> 8) & 0xFF) << 16) | (((x >> 16) & 0xFF) << 8) | ((x >> 24) & 0xFF)),
            ),
        ),
        V3TaskDef(
            task_id="d3_log2_floor_u64",
            stratum="int_bit",
            category="implement",
            fn_name="d3_log2_floor_u64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return floor(log2(unsigned %x)) for %x != 0 (0..63, using `lzcnt.i64`), or -1:i64 if %x == 0.",
            acceptance_desc="0->-1, 1->0, 2->1, 7->2, 8->3, -1->63.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %x, 0:i64\n"
                "  br %z, zero, nz\n"
                "zero:\n"
                "  ret -1:i64\n"
                "nz:\n"
                "  %lz: i64 = lzcnt.i64 %x\n"
                "  %r: i64 = sub.i64 63:i64, %lz\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (7,), (8,), (1023,), (1024,), ((1 << 63) - 1,), (-(1 << 63),), (-1,)],
                lambda x: -1 if x == 0 else _u64(x).bit_length() - 1,
            ),
        ),
        V3TaskDef(
            task_id="d3_trailing_ones",
            stratum="int_bit",
            category="implement",
            fn_name="d3_trailing_ones",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count the number of consecutive trailing 1-bits starting from bit 0 of %x (0..64; invert with `xor.i64 %x, -1:i64` then `tzcnt.i64`).",
            acceptance_desc="0->0, 1->1, 7->3, 6->0, -1->64.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %inv: i64 = xor.i64 %x, -1:i64\n"
                "  %r: i64 = tzcnt.i64 %inv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (3,), (6,), (7,), (15,), (0x10FF,), (-1,), (-2,), ((1 << 63) - 1,)],
                lambda x: 64 if _u64(x) == 0xFFFFFFFFFFFFFFFF else ((~_u64(x)) & (-(~_u64(x)))).bit_length() - 1,
            ),
        ),
        V3TaskDef(
            task_id="d3_in_open_interval",
            stratum="int_bit",
            category="implement",
            fn_name="d3_in_open_interval",
            params=(("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %lo < %x AND %x < %hi (strict signed open interval), else 0:bool.",
            acceptance_desc="(5, 1, 10)->1:bool; (1, 1, 10)->0:bool; (10, 1, 10)->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %c1: bool = gt.i64 %x, %lo\n"
                "  %c2: bool = lt.i64 %x, %hi\n"
                "  %r: bool = and.bool %c1, %c2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "bool",
                [(5, 1, 10), (1, 1, 10), (10, 1, 10), (-5, -10, 0), (0, -10, 0), (5, 10, 1), (0, -1, 1)],
                lambda x, lo, hi: lo < x < hi,
            ),
        ),
    ]


# ===========================================================================
# Stratum 2: cfg_loop (24 tasks)
# ===========================================================================

def dev_cfg_loop_defs() -> list[V3TaskDef]:
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        d = 2
        while d * d <= n:
            if n % d == 0:
                return False
            d += 1
        return True

    def _collatz(n: int) -> int:
        if n <= 1:
            return 0
        s = 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            s += 1
        return s

    def _gray_dec(g: int) -> int:
        x = _u64(g)
        r = 0
        while x:
            r ^= x
            x >>= 1
        return _s64(r)

    def _spf(n: int) -> int:
        if n < 2:
            return 0
        d = 2
        while d * d <= n:
            if n % d == 0:
                return d
            d += 1
        return n

    def _droot(n: int) -> int:
        while n >= 10:
            s = 0
            while n > 0:
                s += n % 10
                n //= 10
            n = s
        return n

    def _gcd_steps(a: int, b: int) -> int:
        st = 0
        while b != 0:
            a, b = b, a % b
            st += 1
        return st

    def _next_prime(n: int) -> int:
        x = max(2, n)
        while not _is_prime(x):
            x += 1
        return x

    return [
        V3TaskDef(
            task_id="d3_isqrt_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_isqrt_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return floor(sqrt(%n)) for non-negative %n (0 <= %n <= 10^12). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 8->2, 9->3, 15->3, 16->4, 1000000->1000.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 1000001:i64)\n"
                "loop(%lo: i64, %hi: i64):\n"
                "  %diff: i64 = sub.i64 %hi, %lo\n"
                "  %end: bool = le.i64 %diff, 1:i64\n"
                "  br %end, done(%lo), step(%lo, %hi)\n"
                "step(%slo: i64, %shi: i64):\n"
                "  %d: i64 = sub.i64 %shi, %slo\n"
                "  %h: i64 = shr.i64 %d, 1:i64\n"
                "  %mid: i64 = add.i64 %slo, %h\n"
                "  %sq: i64 = mul.i64 %mid, %mid\n"
                "  %ok: bool = le.i64 %sq, %n\n"
                "  %nlo: i64 = select.i64 %ok, %mid, %slo\n"
                "  %nhi: i64 = select.i64 %ok, %shi, %mid\n"
                "  br loop(%nlo, %nhi)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (2,), (3,), (4,), (8,), (9,), (15,), (16,), (99,), (100,), (1000000,), (999999999999,)],
                lambda n: 0 if n <= 0 else math.isqrt(n),
            ),
        ),
        V3TaskDef(
            task_id="d3_ipow_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_ipow_i64",
            params=(("%base", "i64"), ("%exp", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute integer power %base ** %exp for %exp >= 0 (with 0**0 = 1). Return 1:i64 if %exp <= 0.",
            acceptance_desc="(2,10)->1024, (3,5)->243, (0,0)->1, (-2,3)->-8.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %exp, 0:i64\n"
                "  br %le0, done(1:i64), loop(%base, %exp, 1:i64)\n"
                "loop(%b: i64, %e: i64, %acc: i64):\n"
                "  %z: bool = eq.i64 %e, 0:i64\n"
                "  br %z, done(%acc), step(%b, %e, %acc)\n"
                "step(%sb: i64, %se: i64, %sacc: i64):\n"
                "  %lsb: i64 = and.i64 %se, 1:i64\n"
                "  %odd: bool = ne.i64 %lsb, 0:i64\n"
                "  %p: i64 = mul.i64 %sacc, %sb\n"
                "  %nacc: i64 = select.i64 %odd, %p, %sacc\n"
                "  %nb: i64 = mul.i64 %sb, %sb\n"
                "  %ne: i64 = shr.i64 %se, 1:i64\n"
                "  br loop(%nb, %ne, %nacc)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (5, 0), (0, 5), (2, 10), (3, 5), (-2, 3), (-2, 4), (7, 6), (1, 100), (10, 9)],
                lambda b, e: 1 if e <= 0 else b ** e,
            ),
        ),
        V3TaskDef(
            task_id="d3_fib_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_fib_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the %n-th Fibonacci number: fib(0)=0, fib(1)=1, fib(n)=fib(n-1)+fib(n-2). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->1, 10->55, 20->6765.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 0:i64, 1:i64)\n"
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
                [(-3,), (0,), (1,), (2,), (3,), (5,), (10,), (20,), (40,)],
                lambda n: 0 if n <= 0 else (lambda f: [f.append(f[-1] + f[-2]) for _ in range(n - 1)] and f[n] or f[n])([0, 1]),
            ),
        ),
        V3TaskDef(
            task_id="d3_collatz_steps",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_collatz_steps",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the number of Collatz steps to reach 1 from %n >= 1 (even -> n/2, odd -> 3*n + 1). Return 0:i64 if %n <= 1.",
            acceptance_desc="1->0, 2->1, 3->7, 6->8, 27->111.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, done(0:i64), loop(%n, 0:i64)\n"
                "loop(%x: i64, %st: i64):\n"
                "  %is1: bool = eq.i64 %x, 1:i64\n"
                "  br %is1, done(%st), step(%x, %st)\n"
                "step(%sx: i64, %sst: i64):\n"
                "  %b0: i64 = and.i64 %sx, 1:i64\n"
                "  %even: bool = eq.i64 %b0, 0:i64\n"
                "  %half: i64 = shr.i64 %sx, 1:i64\n"
                "  %t3: i64 = mul.i64 %sx, 3:i64\n"
                "  %oddn: i64 = add.i64 %t3, 1:i64\n"
                "  %nx: i64 = select.i64 %even, %half, %oddn\n"
                "  %nst: i64 = add.i64 %sst, 1:i64\n"
                "  br loop(%nx, %nst)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (3,), (6,), (7,), (19,), (27,)],
                _collatz,
            ),
        ),
        V3TaskDef(
            task_id="d3_is_prime_bool",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_is_prime_bool",
            params=(("%n", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff signed i64 %n is a prime number (%n >= 2 with no divisor d in 2..floor(sqrt(%n))).",
            acceptance_desc="1->0, 2->1, 3->1, 4->0, 29->1, 49->0, 997->1.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %lt2: bool = lt.i64 %n, 2:i64\n"
                "  br %lt2, ret_false, loop(2:i64)\n"
                "loop(%d: i64):\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %past: bool = gt.i64 %sq, %n\n"
                "  br %past, ret_true, chk(%d)\n"
                "chk(%cd: i64):\n"
                "  %remv: i64 = rem.i64 %n, %cd\n"
                "  %div0: bool = eq.i64 %remv, 0:i64\n"
                "  %d2: i64 = add.i64 %cd, 1:i64\n"
                "  br %div0, ret_false, loop(%d2)\n"
                "ret_true:\n"
                "  ret 1:bool\n"
                "ret_false:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(-7,), (0,), (1,), (2,), (3,), (4,), (5,), (9,), (15,), (17,), (25,), (29,), (49,), (97,), (121,), (997,), (1001,)],
                _is_prime,
            ),
        ),
        V3TaskDef(
            task_id="d3_reverse_digits_b10",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_reverse_digits_b10",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Reverse the base-10 digits of non-negative %n (e.g. 1234 -> 4321, 1200 -> 21, 0 -> 0). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 7->7, 1234->4321, 1200->21.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(%n, 0:i64)\n"
                "loop(%x: i64, %acc: i64):\n"
                "  %d: i64 = rem.i64 %x, 10:i64\n"
                "  %a10: i64 = mul.i64 %acc, 10:i64\n"
                "  %acc2: i64 = add.i64 %a10, %d\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, loop(%x2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (7,), (10,), (1200,), (1234,), (987654,), (100001,)],
                lambda n: 0 if n <= 0 else int(str(n)[::-1]),
            ),
        ),
        V3TaskDef(
            task_id="d3_count_digits_b10",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_count_digits_b10",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count the number of base-10 digits in non-negative %n (0 has 1 digit; return 1:i64 for %n == 0).",
            acceptance_desc="0->1, 9->1, 10->2, 999->3, 1000000->7.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(%n, 0:i64)\n"
                "loop(%x: i64, %cnt: i64):\n"
                "  %c2: i64 = add.i64 %cnt, 1:i64\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, loop(%x2, %c2), done(%c2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (9,), (10,), (99,), (100,), (999,), (1000000,), (123456789012,)],
                lambda n: len(str(max(0, n))),
            ),
        ),
        V3TaskDef(
            task_id="d3_lcm_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_lcm_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the least common multiple of positive %a and %b: (%a / gcd(%a, %b)) * %b. Return 0:i64 if %a <= 0 or %b <= 0.",
            acceptance_desc="(4,6)->12, (7,5)->35, (0,5)->0, (12,18)->36.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %ba: bool = le.i64 %a, 0:i64\n"
                "  %bb: bool = le.i64 %b, 0:i64\n"
                "  %bad: bool = or.bool %ba, %bb\n"
                "  br %bad, done(0:i64), loop(%a, %b)\n"
                "loop(%x: i64, %y: i64):\n"
                "  %z: bool = eq.i64 %y, 0:i64\n"
                "  br %z, finish(%x), step(%x, %y)\n"
                "step(%sx: i64, %sy: i64):\n"
                "  %remv: i64 = rem.i64 %sx, %sy\n"
                "  br loop(%sy, %remv)\n"
                "finish(%g: i64):\n"
                "  %q: i64 = div.i64 %a, %g\n"
                "  %res: i64 = mul.i64 %q, %b\n"
                "  br done(%res)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 5), (5, 0), (-3, 6), (1, 1), (4, 6), (7, 5), (12, 18), (21, 6), (100, 75)],
                lambda a, b: 0 if a <= 0 or b <= 0 else math.lcm(a, b),
            ),
        ),
        V3TaskDef(
            task_id="d3_sum_squares_to_n",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_sum_squares_to_n",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return sum_{k=1..%n} k*k. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 3->14, 5->55, 10->385.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %sq: i64 = mul.i64 %k, %k\n"
                "  %acc2: i64 = add.i64 %acc, %sq\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  %more: bool = le.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (3,), (5,), (10,), (100,)],
                lambda n: 0 if n <= 0 else n * (n + 1) * (2 * n + 1) // 6,
            ),
        ),
        V3TaskDef(
            task_id="d3_tri_number_inv",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_tri_number_inv",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the largest integer k >= 0 such that k*(k+1)/2 <= %n. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->1, 3->2, 5->2, 6->3, 15->5.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%k: i64, %s: i64):\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  %s2: i64 = add.i64 %s, %k2\n"
                "  %ok: bool = le.i64 %s2, %n\n"
                "  br %ok, loop(%k2, %s2), done(%k)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (2,), (3,), (5,), (6,), (10,), (14,), (15,), (100,), (5050,)],
                lambda n: 0 if n <= 0 else (math.isqrt(8 * n + 1) - 1) // 2,
            ),
        ),
        V3TaskDef(
            task_id="d3_bit_reverse_16",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_bit_reverse_16",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Reverse the order of the low 16 bits of %x (bit i moves to bit 15-i), returning a 16-bit value in i64 (upper 48 bits 0).",
            acceptance_desc="0->0, 1->32768, 0x8000->1, 0x1234->0x2C48.",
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
                "  %more: bool = lt.i64 %i2, 16:i64\n"
                "  br %more, loop(%i2, %v2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (0x8000,), (0x00FF,), (0x1234,), (0xABCD,), (0xFFFF,), (0x123456,)],
                lambda x: int(f"{x & 0xFFFF:016b}"[::-1], 2),
            ),
        ),
        V3TaskDef(
            task_id="d3_gray_decode",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_gray_decode",
            params=(("%g", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Decode a 64-bit Gray code %g back to standard unsigned binary (repeatedly XOR into accumulator while logical-shifting %g right by 1 until 0).",
            acceptance_desc="0->0, 1->1, 3->2, 2->3, 6->4, 4->7.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(%g, 0:i64)\n"
                "loop(%v: i64, %acc: i64):\n"
                "  %z: bool = eq.i64 %v, 0:i64\n"
                "  br %z, done(%acc), step(%v, %acc)\n"
                "step(%sv: i64, %sacc: i64):\n"
                "  %acc2: i64 = xor.i64 %sacc, %sv\n"
                "  %v2: i64 = shr.i64 %sv, 1:i64\n"
                "  br loop(%v2, %acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (3,), (2,), (6,), (4,), (0x12345678,), (-(1 << 63),), (-1,)],
                _gray_dec,
            ),
        ),
        V3TaskDef(
            task_id="d3_count_set_bits_range",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_count_set_bits_range",
            params=(("%lo", "i64"), ("%hi", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of popcount(k) over all integers k from %lo to %hi inclusive. Return 0:i64 if %lo > %hi.",
            acceptance_desc="(0,3)->4, (1,5)->7, (5,2)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %lo, %hi\n"
                "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %pc: i64 = popcnt.i64 %k\n"
                "  %acc2: i64 = add.i64 %acc, %pc\n"
                "  %last: bool = eq.i64 %k, %hi\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br %last, done(%acc2), loop(%k2, %acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(5, 2), (0, 0), (0, 3), (1, 5), (0, 15), (10, 20), (-2, 1)],
                lambda lo, hi: 0 if lo > hi else sum(_u64(k).bit_count() for k in range(lo, hi + 1)),
            ),
        ),
        V3TaskDef(
            task_id="d3_sum_multiples_3_5",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_sum_multiples_3_5",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of all integers k with 1 <= k < %n that are divisible by 3 or 5 (each counted once). Return 0:i64 if %n <= 1.",
            acceptance_desc="10->23, 16->60, 1->0, 100->2318.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %r3: i64 = rem.i64 %k, 3:i64\n"
                "  %r5: i64 = rem.i64 %k, 5:i64\n"
                "  %d3: bool = eq.i64 %r3, 0:i64\n"
                "  %d5: bool = eq.i64 %r5, 0:i64\n"
                "  %hit: bool = or.bool %d3, %d5\n"
                "  %addv: i64 = select.i64 %hit, %k, 0:i64\n"
                "  %acc2: i64 = add.i64 %acc, %addv\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  %more: bool = lt.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (3,), (4,), (10,), (16,), (100,)],
                lambda n: sum(k for k in range(1, n) if k % 3 == 0 or k % 5 == 0),
            ),
        ),
        V3TaskDef(
            task_id="d3_smallest_prime_factor",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_smallest_prime_factor",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the smallest prime factor of %n for %n >= 2 (%n itself if prime). Return 0:i64 if %n < 2.",
            acceptance_desc="1->0, 2->2, 15->3, 49->7, 97->97.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lt2: bool = lt.i64 %n, 2:i64\n"
                "  br %lt2, done(0:i64), loop(2:i64)\n"
                "loop(%d: i64):\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %past: bool = gt.i64 %sq, %n\n"
                "  br %past, done(%n), chk(%d)\n"
                "chk(%cd: i64):\n"
                "  %remv: i64 = rem.i64 %n, %cd\n"
                "  %hit: bool = eq.i64 %remv, 0:i64\n"
                "  %d2: i64 = add.i64 %cd, 1:i64\n"
                "  br %hit, done(%cd), loop(%d2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (4,), (9,), (15,), (35,), (49,), (97,), (143,), (997,)],
                _spf,
            ),
        ),
        V3TaskDef(
            task_id="d3_digital_root",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_digital_root",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the base-10 digital root of non-negative %n (repeatedly sum decimal digits until a single digit 0..9 remains; return 0 if %n <= 0).",
            acceptance_desc="0->0, 9->9, 10->1, 38->2, 999->9.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), outer(%n)\n"
                "outer(%cur: i64):\n"
                "  %single: bool = lt.i64 %cur, 10:i64\n"
                "  br %single, done(%cur), inner(%cur, 0:i64)\n"
                "inner(%x: i64, %s: i64):\n"
                "  %d: i64 = rem.i64 %x, 10:i64\n"
                "  %s2: i64 = add.i64 %s, %d\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  %more: bool = gt.i64 %x2, 0:i64\n"
                "  br %more, inner(%x2, %s2), outer(%s2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (5,), (9,), (10,), (38,), (999,), (123456,), (987654321,)],
                lambda n: 0 if n <= 0 else _droot(n),
            ),
        ),
        V3TaskDef(
            task_id="d3_binom_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_binom_i64",
            params=(("%n", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return binomial coefficient C(%n, %k) for 0 <= %k <= %n <= 20 (compute iteratively: res = res * (n - i + 1) / i for i=1..min(k, n-k)). Return 0:i64 if %k < 0 or %k > %n.",
            acceptance_desc="(5,2)->10, (10,3)->120, (20,10)->184756, (5,6)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %lt0: bool = lt.i64 %k, 0:i64\n"
                "  %gt: bool = gt.i64 %k, %n\n"
                "  %bad: bool = or.bool %lt0, %gt\n"
                "  br %bad, done(0:i64), prep\n"
                "prep:\n"
                "  %nmk: i64 = sub.i64 %n, %k\n"
                "  %use_alt: bool = lt.i64 %nmk, %k\n"
                "  %kk: i64 = select.i64 %use_alt, %nmk, %k\n"
                "  %z: bool = eq.i64 %kk, 0:i64\n"
                "  br %z, done(1:i64), loop(1:i64, 1:i64, %kk)\n"
                "loop(%i: i64, %acc: i64, %lim: i64):\n"
                "  %nmi: i64 = sub.i64 %n, %i\n"
                "  %num: i64 = add.i64 %nmi, 1:i64\n"
                "  %p: i64 = mul.i64 %acc, %num\n"
                "  %acc2: i64 = div.i64 %p, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %lim\n"
                "  br %more, loop(%i2, %acc2, %lim), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(5, -1), (5, 6), (0, 0), (5, 0), (5, 5), (5, 2), (10, 3), (10, 7), (20, 10)],
                lambda n, k: 0 if k < 0 or k > n else math.comb(n, k),
            ),
        ),
        V3TaskDef(
            task_id="d3_log_base_k",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_log_base_k",
            params=(("%n", "i64"), ("%base", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the largest integer e >= 0 such that %base^e <= %n (given %base >= 2 and %n >= 1; repeatedly divide %n by %base while >= %base). Return 0:i64 if %n < %base.",
            acceptance_desc="(8,2)->3, (7,2)->2, (27,3)->3, (26,3)->2, (1,5)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(%n, 0:i64)\n"
                "loop(%x: i64, %e: i64):\n"
                "  %cont: bool = ge.i64 %x, %base\n"
                "  br %cont, step(%x, %e), done(%e)\n"
                "step(%sx: i64, %se: i64):\n"
                "  %x2: i64 = div.i64 %sx, %base\n"
                "  %e2: i64 = add.i64 %se, 1:i64\n"
                "  br loop(%x2, %e2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(1, 2), (2, 2), (7, 2), (8, 2), (26, 3), (27, 3), (81, 3), (1000, 10), (999, 10), (100000, 7)],
                lambda n, b: 0 if n < b else int(math.floor(math.log(n, b) + 1e-12)),
            ),
        ),
        V3TaskDef(
            task_id="d3_sum_odd_to_n",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_sum_odd_to_n",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of all positive odd integers 1, 3, 5, ... <= %n. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->1, 5->9, 10->25.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %k\n"
                "  %k2: i64 = add.i64 %k, 2:i64\n"
                "  %more: bool = le.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (1,), (2,), (5,), (6,), (10,), (99,)],
                lambda n: 0 if n <= 0 else ((n + 1) // 2) ** 2,
            ),
        ),
        V3TaskDef(
            task_id="d3_gcd_steps",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_gcd_steps",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count how many Euclidean remainder steps `(a, b) -> (b, a % b)` occur before `b == 0` for %a >= 0, %b >= 0.",
            acceptance_desc="(10,0)->0, (10,5)->1, (48,18)->3, (21,13)->6.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(%a, %b, 0:i64)\n"
                "loop(%x: i64, %y: i64, %st: i64):\n"
                "  %z: bool = eq.i64 %y, 0:i64\n"
                "  br %z, done(%st), step(%x, %y, %st)\n"
                "step(%sx: i64, %sy: i64, %sst: i64):\n"
                "  %remv: i64 = rem.i64 %sx, %sy\n"
                "  %st2: i64 = add.i64 %sst, 1:i64\n"
                "  br loop(%sy, %remv, %st2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(10, 0), (0, 5), (10, 5), (48, 18), (21, 13), (89, 55), (100, 100)],
                _gcd_steps,
            ),
        ),
        V3TaskDef(
            task_id="d3_horner_bits",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_horner_bits",
            params=(("%x", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="For bit positions i = 0..%k-1 (%k in 0..63), compute the alternating bit sum: add bit_i if i is even, subtract bit_i if i is odd. Return 0:i64 if %k <= 0.",
            acceptance_desc="(0b0101, 4)->2; (0b1010, 4)->-2; (0b1111, 4)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %k, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %sh: i64 = shr.i64 %x, %i\n"
                "  %bit: i64 = and.i64 %sh, 1:i64\n"
                "  %odd_i: i64 = and.i64 %i, 1:i64\n"
                "  %is_odd: bool = ne.i64 %odd_i, 0:i64\n"
                "  %p: i64 = add.i64 %acc, %bit\n"
                "  %m: i64 = sub.i64 %acc, %bit\n"
                "  %acc2: i64 = select.i64 %is_odd, %m, %p\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %k\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0x5, 4), (0xA, 4), (0xF, 4), (0x5555, 16), (0xAAAA, 16), (0xFF, 0), (0x12345, 20)],
                lambda x, k: 0 if k <= 0 else sum((((_u64(x) >> i) & 1) * (-1 if i & 1 else 1)) for i in range(k)),
            ),
        ),
        V3TaskDef(
            task_id="d3_next_prime",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_next_prime",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the smallest prime number >= %n (return 2:i64 if %n <= 2).",
            acceptance_desc="0->2, 2->2, 4->5, 14->17, 90->97.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le2: bool = le.i64 %n, 2:i64\n"
                "  %start: i64 = select.i64 %le2, 2:i64, %n\n"
                "  br cand(%start)\n"
                "cand(%c: i64):\n"
                "  br divloop(%c, 2:i64)\n"
                "divloop(%x: i64, %d: i64):\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %past: bool = gt.i64 %sq, %x\n"
                "  br %past, done(%x), chk(%x, %d)\n"
                "chk(%cx: i64, %cd: i64):\n"
                "  %remv: i64 = rem.i64 %cx, %cd\n"
                "  %comp: bool = eq.i64 %remv, 0:i64\n"
                "  %nx: i64 = add.i64 %cx, 1:i64\n"
                "  %d2: i64 = add.i64 %cd, 1:i64\n"
                "  br %comp, cand(%nx), divloop(%cx, %d2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (2,), (3,), (4,), (14,), (24,), (90,), (100,), (500,)],
                _next_prime,
            ),
        ),
        V3TaskDef(
            task_id="d3_pow2_div_count",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_pow2_div_count",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the largest exponent k >= 0 such that 2^k divides positive %n (i.e. 2-adic valuation). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->0, 2->1, 12->2, 40->3, 64->6.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), nz\n"
                "nz:\n"
                "  %tz: i64 = tzcnt.i64 %n\n"
                "  br done(%tz)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-8,), (0,), (1,), (2,), (3,), (12,), (40,), (64,), (96,), (1 << 30,)],
                lambda n: 0 if n <= 0 else (n & -n).bit_length() - 1,
            ),
        ),
        V3TaskDef(
            task_id="d3_alternating_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="d3_alternating_sum",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute 1 - 2 + 3 - 4 + ... + (-1)^(n+1) * n for %n >= 1. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->-1, 3->2, 4->-2, 5->3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %b: i64 = and.i64 %k, 1:i64\n"
                "  %odd: bool = ne.i64 %b, 0:i64\n"
                "  %p: i64 = add.i64 %acc, %k\n"
                "  %m: i64 = sub.i64 %acc, %k\n"
                "  %acc2: i64 = select.i64 %odd, %p, %m\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  %more: bool = le.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-4,), (0,), (1,), (2,), (3,), (4,), (5,), (10,), (99,)],
                lambda n: 0 if n <= 0 else sum(k if k % 2 == 1 else -k for k in range(1, n + 1)),
            ),
        ),
    ]


# ===========================================================================
# Stratum 3: mem_ptr (24 tasks)
# ===========================================================================

def dev_mem_ptr_defs() -> list[V3TaskDef]:
    def _kadane(arr: list[int], n: int) -> int:
        best = 0
        cur = 0
        for x in arr[:n]:
            cur = max(0, cur + x)
            best = max(best, cur)
        return best

    return [
        V3TaskDef(
            task_id="d3_arr_min_i64",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_min_i64",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the minimum signed i64 element in array %a of length %n (%n > 0 is guaranteed by caller; values may all be positive).",
            acceptance_desc="[50,20,99,5]->5; [-3]->-3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %first: i64 = load.i64 %a\n"
                "  %one: bool = le.i64 %n, 1:i64\n"
                "  br %one, done(%first), loop(1:i64, %first)\n"
                "loop(%i: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %lt, %v, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb), done(%nb)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [42], "n": 1}, {"a": [50, 20, 99, 5, 100], "n": 5}, {"a": [-3, -10, -1, -7], "n": 4}, {"a": [10, 20, 30, 5], "n": 4}],
                lambda tc: min(tc["a"][:tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_argmax_i64",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_argmax_i64",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the 0-based index of the FIRST occurrence of the maximum signed i64 element in %a of length %n. Return -1:i64 if %n <= 0.",
            acceptance_desc="[3,9,9,2]->1; [-5,-2,-8]->1; empty->-1.",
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
                "  %gt: bool = gt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %gt, %v, %best\n"
                "  %ni: i64 = select.i64 %gt, %i, %idx\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb, %ni), done(%ni)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [-9], "n": 1}, {"a": [3, 9, 9, 2], "n": 4}, {"a": [-5, -2, -8], "n": 3}, {"a": [1, 2, 3, 4], "n": 4}],
                lambda tc: -1 if tc["n"] <= 0 else tc["a"][:tc["n"]].index(max(tc["a"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_count_eq",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_count_eq",
            params=(("%a", "ptr"), ("%n", "i64"), ("%val", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Count how many of the first %n signed i64 elements at %a equal %val. Return 0:i64 if %n <= 0.",
            acceptance_desc="([1,2,1,3,1], 5, 1)->3; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %eqv: bool = eq.i64 %v, %val\n"
                "  %inc: i64 = zext.i64 %eqv\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1, 2], "n": 0, "extra": (1,)}, {"a": [1, 2, 1, 3, 1], "n": 5, "extra": (1,)}, {"a": [-5, -5, 0], "n": 3, "extra": (-5,)}, {"a": [4, 5, 6], "n": 3, "extra": (9,)}],
                lambda tc: sum(1 for x in tc["a"][:tc["n"]] if x == tc["extra"][0]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_find_first",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_find_first",
            params=(("%a", "ptr"), ("%n", "i64"), ("%val", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the smallest 0-based index i (0 <= i < %n) where a[i] == %val, or -1:i64 if not found (or %n <= 0).",
            acceptance_desc="([4,7,2,7], 4, 7)->1; missing->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(-1:i64), loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %hit: bool = eq.i64 %v, %val\n"
                "  br %hit, done(%i), next(%i)\n"
                "next(%ni: i64):\n"
                "  %i2: i64 = add.i64 %ni, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done(-1:i64)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0, "extra": (1,)}, {"a": [4, 7, 2, 7], "n": 4, "extra": (7,)}, {"a": [4, 7, 2, 7], "n": 4, "extra": (4,)}, {"a": [4, 7, 2, 9], "n": 4, "extra": (9,)}, {"a": [4, 7, 2], "n": 3, "extra": (8,)}],
                lambda tc: next((i for i, x in enumerate(tc["a"][:tc["n"]]) if x == tc["extra"][0]), -1),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_find_last",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_find_last",
            params=(("%a", "ptr"), ("%n", "i64"), ("%val", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the largest 0-based index i (0 <= i < %n) where a[i] == %val, or -1:i64 if not found (or %n <= 0).",
            acceptance_desc="([4,7,2,7], 4, 7)->3; missing->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  br %empty, done(-1:i64), loop(%last)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %hit: bool = eq.i64 %v, %val\n"
                "  br %hit, done(%i), next(%i)\n"
                "next(%ni: i64):\n"
                "  %i2: i64 = sub.i64 %ni, 1:i64\n"
                "  %more: bool = ge.i64 %i2, 0:i64\n"
                "  br %more, loop(%i2), done(-1:i64)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0, "extra": (1,)}, {"a": [4, 7, 2, 7], "n": 4, "extra": (7,)}, {"a": [4, 7, 2, 7], "n": 4, "extra": (4,)}, {"a": [4, 7, 2], "n": 3, "extra": (8,)}],
                lambda tc: max((i for i, x in enumerate(tc["a"][:tc["n"]]) if x == tc["extra"][0]), default=-1),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_is_sorted_asc",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_is_sorted_asc",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="bool",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return 1:bool iff the %n signed i64 elements at %a are non-decreasing (a[i] <= a[i+1] for all 0 <= i < %n - 1). Return 1:bool if %n <= 1.",
            acceptance_desc="[1,2,2,5]->1:bool; [1,3,2]->0:bool; empty->1:bool.",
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
                "  %bad: bool = gt.i64 %v0, %v1\n"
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
                [{"a": [1], "n": 0}, {"a": [9], "n": 1}, {"a": [-5, 0, 0, 7], "n": 4}, {"a": [1, 3, 2], "n": 3}, {"a": [5, 4], "n": 2}],
                lambda tc: all(tc["a"][i] <= tc["a"][i + 1] for i in range(max(0, tc["n"] - 1))),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_sum_sq",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_sum_sq",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return sum_{i=0..%n-1} a[i] * a[i] for i64 array %a. Return 0:i64 if %n <= 0.",
            acceptance_desc="[3,-4,2]->29; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %sq: i64 = mul.i64 %v, %v\n"
                "  %acc2: i64 = add.i64 %acc, %sq\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [5], "n": 0}, {"a": [-7], "n": 1}, {"a": [3, -4, 2], "n": 3}, {"a": [0, 1, -2, 3, -4], "n": 5}],
                lambda tc: sum(x * x for x in tc["a"][:tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_dot_i64",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_dot_i64",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the dot product sum_{i=0..%n-1} a[i] * b[i] of two i64 arrays. Return 0:i64 if %n <= 0.",
            acceptance_desc="([1,2,3],[4,-5,6],3)->12; empty->0.",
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
                "  %prod: i64 = mul.i64 %va, %vb\n"
                "  %acc2: i64 = add.i64 %acc, %prod\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "i64",
                [{"a": [1], "b": [2], "n": 0}, {"a": [1, 2, 3], "b": [4, -5, 6], "n": 3}, {"a": [-3, 7, 0, 2], "b": [2, 3, 99, -1], "n": 4}],
                lambda tc: sum(x * y for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_max_adj_diff",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_max_adj_diff",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the maximum absolute difference |a[i+1] - a[i]| over adjacent elements (0 <= i < %n - 1). Return 0:i64 if %n <= 1.",
            acceptance_desc="[2,9,4,15]->11; [5]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, done(0:i64), init\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br loop(1:i64, %v0, 0:i64)\n"
                "loop(%i: i64, %prev: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %d: i64 = sub.i64 %v, %prev\n"
                "  %neg: bool = lt.i64 %d, 0:i64\n"
                "  %md: i64 = sub.i64 0:i64, %d\n"
                "  %ad: i64 = select.i64 %neg, %md, %d\n"
                "  %gt: bool = gt.i64 %ad, %best\n"
                "  %nb: i64 = select.i64 %gt, %ad, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %v, %nb), done(%nb)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [5], "n": 0}, {"a": [5], "n": 1}, {"a": [2, 9, 4, 15], "n": 4}, {"a": [-10, 10, 5, -20], "n": 4}],
                lambda tc: max((abs(tc["a"][i + 1] - tc["a"][i]) for i in range(tc["n"] - 1)), default=0),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_count_inversions_adj",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_count_inversions_adj",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Count adjacent inversions: indices 0 <= i < %n - 1 where a[i] > a[i+1]. Return 0:i64 if %n <= 1.",
            acceptance_desc="[5,3,4,1,2]->2; [1,2,3]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, done(0:i64), init\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br loop(1:i64, %v0, 0:i64)\n"
                "loop(%i: i64, %prev: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %inv: bool = gt.i64 %prev, %v\n"
                "  %inc: i64 = zext.i64 %inv\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %v, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [1], "n": 1}, {"a": [5, 3, 4, 1, 2], "n": 5}, {"a": [1, 2, 3, 4], "n": 4}, {"a": [9, 7, 5, 3], "n": 4}],
                lambda tc: sum(1 for i in range(max(0, tc["n"] - 1)) if tc["a"][i] > tc["a"][i + 1]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_kadane_max_sub",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_kadane_max_sub",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return the maximum contiguous subarray sum of %a (length %n), allowing an empty subarray of sum 0 (so result is always >= 0:i64).",
            acceptance_desc="[-2,1,-3,4,-1,2,1,-5,4]->6; [-5,-2]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64, 0:i64)\n"
                "loop(%i: i64, %cur: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %s: i64 = add.i64 %cur, %v\n"
                "  %pos: bool = gt.i64 %s, 0:i64\n"
                "  %cur2: i64 = select.i64 %pos, %s, 0:i64\n"
                "  %gt: bool = gt.i64 %cur2, %best\n"
                "  %best2: i64 = select.i64 %gt, %cur2, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cur2, %best2), done(%best2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [-5, -2, -9], "n": 3}, {"a": [-2, 1, -3, 4, -1, 2, 1, -5, 4], "n": 9}, {"a": [3, 4, 5], "n": 3}],
                lambda tc: _kadane(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_fill_i64",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_fill_i64",
            params=(("%a", "ptr"), ("%n", "i64"), ("%val", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Fill the first %n i64 elements of %a with %val. Do nothing if %n <= 0.",
            acceptance_desc="Checked with sentinel slots before/after buffer.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  store.i64 %p, %val\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [1, 2, 3], "n": 0, "extra": (99,)}, {"a": [1, 2, 3, 4], "n": 4, "extra": (-7,)}, {"a": [10, 20, 30], "n": 2, "extra": (5,)}],
                lambda tc: (None, [tc["extra"][0]] * tc["n"] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_add_const_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_add_const_inplace",
            params=(("%a", "ptr"), ("%n", "i64"), ("%delta", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Add %delta to each of the first %n signed i64 elements of %a in place. Do nothing if %n <= 0.",
            acceptance_desc="[1,-2,3] + 10 -> [11,8,13].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %nv: i64 = add.i64 %v, %delta\n"
                "  store.i64 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [1, 2], "n": 0, "extra": (5,)}, {"a": [1, -2, 3, 0], "n": 4, "extra": (10,)}, {"a": [5, 10], "n": 2, "extra": (-7,)}],
                lambda tc: (None, [x + tc["extra"][0] for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_clamp_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_clamp_inplace",
            params=(("%a", "ptr"), ("%n", "i64"), ("%lo", "i64"), ("%hi", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Clamp each of the first %n signed i64 elements of %a in place to [%lo, %hi] (%lo <= %hi). Do nothing if %n <= 0.",
            acceptance_desc="[-10,0,5,20] clamped to [-2,10] -> [-2,0,5,10].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %lo\n"
                "  %t: i64 = select.i64 %lt, %lo, %v\n"
                "  %gt: bool = gt.i64 %t, %hi\n"
                "  %c: i64 = select.i64 %gt, %hi, %t\n"
                "  store.i64 %p, %c\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [1, 2], "n": 0, "extra": (0, 1)}, {"a": [-10, 0, 5, 20, -2, 10], "n": 6, "extra": (-2, 10)}],
                lambda tc: (None, [max(tc["extra"][0], min(tc["extra"][1], x)) for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_negate_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_negate_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Negate each of the first %n signed i64 elements of %a in place (a[i] = 0 - a[i]). Do nothing if %n <= 0.",
            acceptance_desc="[3,-5,0,7]->[-3,5,0,-7].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %nv: i64 = sub.i64 0:i64, %v\n"
                "  store.i64 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [4], "n": 0}, {"a": [3, -5, 0, 7], "n": 4}],
                lambda tc: (None, [-x for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_suffix_sum_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_suffix_sum_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute the inclusive suffix sum of %a (length %n) in place: after return, a[i] = sum(old a[i..n-1]). Do nothing if %n <= 0.",
            acceptance_desc="[1,2,3,4]->[10,9,7,4].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  br %empty, done, loop(%last, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = add.i64 %acc, %v\n"
                "  store.i64 %p, %acc2\n"
                "  %i2: i64 = sub.i64 %i, 1:i64\n"
                "  %more: bool = ge.i64 %i2, 0:i64\n"
                "  br %more, loop(%i2, %acc2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [5], "n": 0}, {"a": [7], "n": 1}, {"a": [1, 2, 3, 4], "n": 4}, {"a": [5, -2, 8, -1], "n": 4}],
                lambda tc: (None, [sum(tc["a"][i:tc["n"]]) for i in range(tc["n"])] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_rotate_left1",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_rotate_left1",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Cyclically rotate %n i64 elements of %a left by 1 position (a[0] moves to a[n-1], a[i] becomes old a[i+1]). Do nothing if %n <= 1.",
            acceptance_desc="[10,20,30,40]->[20,30,40,10].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, done, init\n"
                "init:\n"
                "  %first: i64 = load.i64 %a\n"
                "  %lim: i64 = sub.i64 %n, 1:i64\n"
                "  br loop(0:i64, %first, %lim)\n"
                "loop(%i: i64, %f: i64, %lim2: i64):\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %i, 8:i64\n"
                "  %o1: i64 = mul.i64 %i2, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v: i64 = load.i64 %p1\n"
                "  store.i64 %p0, %v\n"
                "  %more: bool = lt.i64 %i2, %lim2\n"
                "  br %more, loop(%i2, %f, %lim2), tail(%f, %lim2)\n"
                "tail(%fv: i64, %lasti: i64):\n"
                "  %lo: i64 = mul.i64 %lasti, 8:i64\n"
                "  %lp: ptr = ptradd.ptr %a, %lo\n"
                "  store.i64 %lp, %fv\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [9], "n": 1}, {"a": [1, 2], "n": 2}, {"a": [10, 20, 30, 40, 50], "n": 5}],
                lambda tc: (None, (tc["a"][1:tc["n"]] + tc["a"][:1]) if tc["n"] > 1 else tc["a"]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_swap_halves",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_swap_halves",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Swap the first half and second half of %a: for i = 0..(n/2 - 1), swap a[i] with a[i + n/2] (for odd %n, the final element a[n-1] stays untouched; no-op if %n <= 1).",
            acceptance_desc="[1,2,3,4]->[3,4,1,2]; [1,2,3,4,5]->[3,4,1,2,5].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %half: i64 = div.i64 %n, 2:i64\n"
                "  %small: bool = le.i64 %half, 0:i64\n"
                "  br %small, done, loop(0:i64, %half)\n"
                "loop(%i: i64, %h: i64):\n"
                "  %j: i64 = add.i64 %i, %h\n"
                "  %oi: i64 = mul.i64 %i, 8:i64\n"
                "  %oj: i64 = mul.i64 %j, 8:i64\n"
                "  %pi: ptr = ptradd.ptr %a, %oi\n"
                "  %pj: ptr = ptradd.ptr %a, %oj\n"
                "  %vi: i64 = load.i64 %pi\n"
                "  %vj: i64 = load.i64 %pj\n"
                "  store.i64 %pi, %vj\n"
                "  store.i64 %pj, %vi\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %h\n"
                "  br %more, loop(%i2, %h), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [9], "n": 1}, {"a": [1, 2, 3, 4], "n": 4}, {"a": [1, 2, 3, 4, 5], "n": 5}, {"a": [10, 20, 30, 40, 50, 60], "n": 6}],
                lambda tc: (None, (lambda arr, n: [arr[i + n // 2] if i < n // 2 else (arr[i - n // 2] if i < 2 * (n // 2) else arr[i]) for i in range(n)])(tc["a"], tc["n"])),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_zip_add",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_zip_add",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute dst[i] = a[i] + b[i] for i = 0..%n-1 on non-overlapping i64 buffers. Do nothing if %n <= 0.",
            acceptance_desc="([1,2,3],[10,-2,5])->[11,0,8].",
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
                "  %s: i64 = add.i64 %va, %vb\n"
                "  store.i64 %pd, %s\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_a_b_n_void", "void",
                [{"a": [1, 2], "b": [3, 4], "n": 0, "dst_len": 2}, {"a": [1, 2, 3, -5], "b": [10, -2, 5, 5], "n": 4}],
                lambda tc: [x + y for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])],
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_copy_rev",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_copy_rev",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Copy %n i64 elements from %src into %dst in reversed order: dst[i] = src[n - 1 - i]. Do nothing if %n <= 0.",
            acceptance_desc="[10,20,30]->[30,20,10].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %ri: i64 = sub.i64 %n, 1:i64\n"
                "  %si: i64 = sub.i64 %ri, %i\n"
                "  %so: i64 = mul.i64 %si, 8:i64\n"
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
                [{"a": [1, 2], "n": 0, "dst_len": 2}, {"a": [10, 20, 30, 40, 50], "n": 5}],
                lambda tc: list(reversed(tc["a"][:tc["n"]])),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_filter_gt",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_filter_gt",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%thr", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Copy all elements from %src (length %n) strictly greater than %thr into %dst preserving order, and return the count of written elements (0:i64 if none or %n <= 0).",
            acceptance_desc="([1,5,2,8,3], 5, 3) -> dst=[5,8], ret=2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %w: i64):\n"
                "  %so: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %so\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %keep: bool = gt.i64 %v, %thr\n"
                "  br %keep, write(%i, %w, %v), adv(%i, %w)\n"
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
                [{"a": [1, 2], "n": 0, "dst_len": 2, "extra": (0,)}, {"a": [1, 5, 2, 8, 3, 4], "n": 6, "dst_len": 6, "extra": (3,)}, {"a": [-5, -1, -9], "n": 3, "dst_len": 3, "extra": (0,)}],
                lambda tc: (lambda kept: (len(kept), kept))([x for x in tc["a"][:tc["n"]] if x > tc["extra"][0]]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_dedup_adj_copy",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_dedup_adj_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Copy %src (length %n) into %dst collapsing consecutive equal elements into one, and return the number of written elements (0:i64 if %n <= 0).",
            acceptance_desc="[5,5,2,2,2,9,5]->[5,2,9,5], ret=4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), nonempty\n"
                "nonempty:\n"
                "  %v0: i64 = load.i64 %src\n"
                "  store.i64 %dst, %v0\n"
                "  %one: bool = eq.i64 %n, 1:i64\n"
                "  br %one, done(1:i64), loop(1:i64, 1:i64, %v0)\n"
                "loop(%i: i64, %w: i64, %prev: i64):\n"
                "  %so: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %so\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %diff: bool = ne.i64 %v, %prev\n"
                "  br %diff, write(%i, %w, %v), adv(%i, %w, %prev)\n"
                "write(%wi: i64, %ww: i64, %wv: i64):\n"
                "  %do: i64 = mul.i64 %ww, 8:i64\n"
                "  %pd: ptr = ptradd.ptr %dst, %do\n"
                "  store.i64 %pd, %wv\n"
                "  %ww2: i64 = add.i64 %ww, 1:i64\n"
                "  br adv(%wi, %ww2, %wv)\n"
                "adv(%ai: i64, %aw: i64, %ap: i64):\n"
                "  %i2: i64 = add.i64 %ai, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %aw, %ap), done(%aw)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_ret", "i64",
                [{"a": [1], "n": 0, "dst_len": 2}, {"a": [7], "n": 1, "dst_len": 2}, {"a": [5, 5, 2, 2, 2, 9, 5], "n": 7, "dst_len": 7}, {"a": [3, 3, 3], "n": 3, "dst_len": 3}],
                lambda tc: (lambda out: (len(out), out))([x for idx, x in enumerate(tc["a"][:tc["n"]]) if idx == 0 or x != tc["a"][idx - 1]]),
            ),
        ),
        V3TaskDef(
            task_id="d3_arr_eq_bool",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_arr_eq_bool",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="bool",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Return 1:bool iff all %n signed i64 elements of %a and %b are equal. Return 1:bool if %n <= 0.",
            acceptance_desc="([1,2,3],[1,2,3],3)->1:bool; ([1,2,3],[1,9,3],3)->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, ret_true, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %neq: bool = ne.i64 %va, %vb\n"
                "  br %neq, ret_false, next(%i)\n"
                "next(%ni: i64):\n"
                "  %i2: i64 = add.i64 %ni, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), ret_true\n"
                "ret_true:\n"
                "  ret 1:bool\n"
                "ret_false:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "bool",
                [{"a": [1], "b": [9], "n": 0}, {"a": [1, 2, 3], "b": [1, 2, 3], "n": 3}, {"a": [1, 2, 3], "b": [1, 9, 3], "n": 3}, {"a": [1, 2, 3], "b": [1, 2, 4], "n": 3}],
                lambda tc: tc["a"][:tc["n"]] == tc["b"][:tc["n"]],
            ),
        ),
        V3TaskDef(
            task_id="d3_bytes_xor_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="d3_bytes_xor_inplace",
            params=(("%p", "ptr"), ("%n", "i64"), ("%key", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="XOR each of the first %n bytes at %p in place with the low byte of %key using `load8.i64` and `store8.i64`. Do nothing if %n <= 0.",
            acceptance_desc="XORing bytes with 0x5A twice restores original; sentinels untouched.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %v: i64 = load8.i64 %bp\n"
                "  %nv: i64 = xor.i64 %v, %key\n"
                "  store8.i64 %bp, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "inplace_bytes", "void",
                [{"s": "hello", "n": 0, "extra": (0x5A,)}, {"s": "hello!", "n": 6, "extra": (0x5A,)}, {"s": bytes([0, 255, 17, 128]), "n": 4, "extra": (0xFF,)}],
                lambda tc: bytes(((b ^ tc["extra"][0]) & 0xFF) if i < tc["n"] else b for i, b in enumerate(tc["s"].encode("ascii") if isinstance(tc["s"], str) else tc["s"])),
            ),
        ),
    ]


# ===========================================================================
# Stratum 4: float_simd (20 tasks)
# ===========================================================================

def dev_float_simd_defs() -> list[V3TaskDef]:
    def _smoothstep01(x: float) -> float:
        t = max(0.0, min(1.0, x))
        return t * t * (3.0 - 2.0 * t)

    def _round_even(x: float) -> int:
        return round(x)

    def _cross3(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
            0.0,
        )

    def _norm3(v: tuple[float, ...]) -> tuple[float, ...]:
        l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if not (l > 0.0):
            return (0.0, 0.0, 0.0, 0.0)
        return (v[0] / l, v[1] / l, v[2] / l, 0.0)

    return [
        V3TaskDef(
            task_id="d3_f32_clamp",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_clamp",
            params=(("%x", "f32"), ("%lo", "f32"), ("%hi", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Clamp finite f32 %x to [%lo, %hi] (%lo <= %hi) using `max.f32` and `min.f32`.",
            acceptance_desc="(-2.0, 0.0, 1.0)->0.0; (0.5, 0.0, 1.0)->0.5; (3.0, 0.0, 1.0)->1.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %a: f32 = max.f32 %x, %lo\n"
                "  %r: f32 = min.f32 %a, %hi\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(-2.0, 0.0, 1.0), (0.5, 0.0, 1.0), (3.0, 0.0, 1.0), (-5.0, -3.5, -1.0), (-2.25, -3.5, -1.0)],
                lambda x, lo, hi: max(lo, min(hi, x)),
            ),
        ),
        V3TaskDef(
            task_id="d3_f32_smoothstep_unit",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_smoothstep_unit",
            params=(("%x", "f32"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Compute unit Hermite smoothstep in f32: clamp %x to [0.0, 1.0] to get t, then return t * t * (3.0 - 2.0 * t).",
            acceptance_desc="-0.5->0.0, 0.0->0.0, 0.5->0.5, 0.25->0.15625, 1.5->1.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %t0: f32 = max.f32 %x, 0.0:f32\n"
                "  %t: f32 = min.f32 %t0, 1.0:f32\n"
                "  %t2: f32 = mul.f32 %t, %t\n"
                "  %two_t: f32 = mul.f32 2.0:f32, %t\n"
                "  %s: f32 = sub.f32 3.0:f32, %two_t\n"
                "  %r: f32 = mul.f32 %t2, %s\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "f32",
                [(-0.5,), (0.0,), (0.25,), (0.5,), (0.75,), (1.0,), (2.0,)],
                _smoothstep01,
            ),
        ),
        V3TaskDef(
            task_id="d3_f32_hypot2",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_hypot2",
            params=(("%x", "f32"), ("%y", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return Euclidean length sqrt(%x*%x + %y*%y) in f32 using `sqrt.f32`.",
            acceptance_desc="(3,4)->5, (-5,12)->13, (0,0)->0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %xx: f32 = mul.f32 %x, %x\n"
                "  %s: f32 = fma.f32 %y, %y, %xx\n"
                "  %r: f32 = sqrt.f32 %s\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(0.0, 0.0), (3.0, 4.0), (-5.0, 12.0), (1.0, 1.0), (-2.5, -6.0)],
                lambda x, y: math.hypot(x, y),
            ),
        ),
        V3TaskDef(
            task_id="d3_f32_quad_eval",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_quad_eval",
            params=(("%a", "f32"), ("%b", "f32"), ("%c", "f32"), ("%x", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Evaluate quadratic polynomial %a * %x^2 + %b * %x + %c in f32 (using Horner's form with `fma.f32`).",
            acceptance_desc="(2,-3,5,4)->25.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %t: f32 = fma.f32 %a, %x, %b\n"
                "  %r: f32 = fma.f32 %t, %x, %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32", "f32"), "f32",
                [(2.0, -3.0, 5.0, 4.0), (1.0, 0.0, -1.0, 3.0), (-0.5, 2.0, 1.5, -2.0), (0.0, 4.0, 1.0, 5.0)],
                lambda a, b, c, x: a * x * x + b * x + c,
            ),
        ),
        V3TaskDef(
            task_id="d3_f32_dist_point_seg_1d",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_dist_point_seg_1d",
            params=(("%x", "f32"), ("%lo", "f32"), ("%hi", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the shortest distance from point %x to closed interval [%lo, %hi] (%lo <= %hi): 0.0 if inside, else distance to nearest endpoint.",
            acceptance_desc="(5, 2, 8)->0; (0, 2, 8)->2; (11, 2, 8)->3.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %c0: f32 = max.f32 %x, %lo\n"
                "  %c: f32 = min.f32 %c0, %hi\n"
                "  %d: f32 = sub.f32 %x, %c\n"
                "  %r: f32 = abs.f32 %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(5.0, 2.0, 8.0), (2.0, 2.0, 8.0), (0.0, 2.0, 8.0), (11.5, 2.0, 8.0), (-7.0, -5.0, -1.0)],
                lambda x, lo, hi: abs(x - max(lo, min(hi, x))),
            ),
        ),
        V3TaskDef(
            task_id="d3_f32_fract",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_fract",
            params=(("%x", "f32"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the fractional part of f32 %x: %x - floor.f32 %x (in [0.0, 1.0)).",
            acceptance_desc="3.25->0.25, -0.25->0.75, 4.0->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %f: f32 = floor.f32 %x\n"
                "  %r: f32 = sub.f32 %x, %f\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "f32",
                [(0.0,), (3.25,), (-0.25,), (-2.75,), (4.0,), (0.875,)],
                lambda x: x - math.floor(x),
            ),
        ),
        V3TaskDef(
            task_id="d3_f32_round_to_i64",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32_round_to_i64",
            params=(("%x", "f32"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Round finite f32 %x to the nearest integer (ties to even using `round.f32`) and convert to signed i64 via `fptosi.i64`.",
            acceptance_desc="2.5->2, 3.5->4, -1.6->-2, 0.4->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %rf: f32 = round.f32 %x\n"
                "  %r: i64 = fptosi.i64 %rf\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "i64",
                [(0.0,), (0.4,), (2.5,), (3.5,), (-1.6,), (-2.5,), (100.75,)],
                _round_even,
            ),
        ),
        V3TaskDef(
            task_id="d3_f64_fma_poly",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f64_fma_poly",
            params=(("%a", "f64"), ("%b", "f64"), ("%c", "f64"), ("%x", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Evaluate %a * %x * %x + %b * %x + %c in f64 double precision.",
            acceptance_desc="Tested with tol 1e-9.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %t: f64 = fma.f64 %a, %x, %b\n"
                "  %r: f64 = fma.f64 %t, %x, %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64", "f64", "f64"), "f64",
                [(1.5, -2.25, 0.75, 3.5), (0.1, 0.2, 0.3, -10.0), (3.1415926535, 1.0, 2.0, 0.5)],
                lambda a, b, c, x: a * x * x + b * x + c,
                tol=1e-9,
            ),
        ),
        V3TaskDef(
            task_id="d3_f64_geom_mean",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f64_geom_mean",
            params=(("%a", "f64"), ("%b", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Return the geometric mean sqrt(%a * %b) in f64 for non-negative finite %a, %b.",
            acceptance_desc="(4,9)->6, (2,8)->4, (0,5)->0.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %p: f64 = mul.f64 %a, %b\n"
                "  %r: f64 = sqrt.f64 %p\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64"), "f64",
                [(0.0, 5.0), (4.0, 9.0), (2.0, 8.0), (1.5, 6.0), (100.0, 0.25)],
                lambda a, b: math.sqrt(a * b),
                tol=1e-9,
            ),
        ),
        V3TaskDef(
            task_id="d3_f64_weighted_avg",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f64_weighted_avg",
            params=(("%a", "f64"), ("%wa", "f64"), ("%b", "f64"), ("%wb", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Return the weighted average (%a * %wa + %b * %wb) / (%wa + %wb) in f64 (%wa + %wb > 0).",
            acceptance_desc="(10,1,20,3)->17.5.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %pa: f64 = mul.f64 %a, %wa\n"
                "  %num: f64 = fma.f64 %b, %wb, %pa\n"
                "  %den: f64 = add.f64 %wa, %wb\n"
                "  %r: f64 = div.f64 %num, %den\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64", "f64", "f64"), "f64",
                [(10.0, 1.0, 20.0, 3.0), (-5.0, 2.0, 5.0, 2.0), (100.0, 0.25, 0.0, 0.75)],
                lambda a, wa, b, wb: (a * wa + b * wb) / (wa + wb),
                tol=1e-9,
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_dot4",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_dot4",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the 4D dot product (x*x + y*y + z*z + w*w) of two `f32x4` vectors using `dot4.f32`.",
            acceptance_desc="((1,2,3,4),(5,6,7,8))->70.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %r: f32 = dot4.f32 %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32",
                [((1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)), ((-1.0, 0.5, 2.0, -3.0), (2.0, 4.0, -1.0, 2.0))],
                lambda a, b: sum(x * y for x, y in zip(a, b)),
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_cross3",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_cross3",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Return the 3D cross product of `f32x4` vectors %a and %b (lane 3 = 0.0) using `cross3.f32x4`.",
            acceptance_desc="(1,0,0,9) x (0,1,0,5) -> (0,0,1,0).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %r: f32x4 = cross3.f32x4 %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32x4",
                [((1.0, 0.0, 0.0, 9.0), (0.0, 1.0, 0.0, 5.0)), ((2.0, 3.0, 4.0, 1.0), (5.0, 6.0, 7.0, 1.0))],
                _cross3,
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_length3",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_length3",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the 3D Euclidean length sqrt(x^2+y^2+z^2) of `f32x4` %v (ignoring lane 3) using `length3.f32`.",
            acceptance_desc="(3,4,0,99)->5.0; (2,3,6,10)->7.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %r: f32 = length3.f32 %v\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((3.0, 4.0, 0.0, 99.0),), ((2.0, 3.0, 6.0, 10.0),), ((0.0, 0.0, 0.0, 5.0),)],
                lambda v: math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2),
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_normalize3",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_normalize3",
            params=(("%v", "f32x4"),),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Return the 3D unit vector of %v (with lane 3 = 0.0, and zero vector if length is 0) using `normalize3.f32x4`.",
            acceptance_desc="(3,4,0,9)->(0.6,0.8,0,0); (0,0,0,5)->(0,0,0,0).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %r: f32x4 = normalize3.f32x4 %v\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32x4",
                [((3.0, 4.0, 0.0, 9.0),), ((0.0, 0.0, 0.0, 5.0),), ((-2.0, 3.0, 6.0, 1.0),)],
                _norm3,
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_scale_add",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_scale_add",
            params=(("%a", "f32x4"), ("%s", "f32"), ("%b", "f32x4")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Compute lane-wise %a * %s + %b on `f32x4` using `splat.f32x4` and `fma.f32x4`.",
            acceptance_desc="((1,2,3,4), 2.0, (10,20,30,40)) -> (12,24,36,48).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %sv: f32x4 = splat.f32x4 %s\n"
                "  %r: f32x4 = fma.f32x4 %a, %sv, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32", "f32x4"), "f32x4",
                [((1.0, 2.0, 3.0, 4.0), 2.0, (10.0, 20.0, 30.0, 40.0)), ((-1.5, 0.5, 2.0, -3.0), -2.0, (1.0, 1.0, 1.0, 1.0))],
                lambda a, s, b: tuple(a[i] * s + b[i] for i in range(4)),
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_swizzle_zyxw",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_swizzle_zyxw",
            params=(("%v", "f32x4"),),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Return `f32x4` %v with its x and z lanes swapped (`swizzle.f32x4 %v, zyxw`).",
            acceptance_desc="(1,2,3,4)->(3,2,1,4).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %r: f32x4 = swizzle.f32x4 %v, zyxw\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32x4",
                [((1.0, 2.0, 3.0, 4.0),), ((-5.5, 0.0, 9.25, -1.0),)],
                lambda v: (v[2], v[1], v[0], v[3]),
            ),
        ),
        V3TaskDef(
            task_id="d3_vec4_dist3",
            stratum="float_simd",
            category="implement",
            fn_name="d3_vec4_dist3",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the 3D Euclidean distance between points %a and %b (ignoring lane 3): `length3.f32 (sub.f32x4 %a, %b)`.",
            acceptance_desc="((1,2,3,99),(4,6,3,0))->5.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %d: f32x4 = sub.f32x4 %a, %b\n"
                "  %r: f32 = length3.f32 %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32",
                [((1.0, 2.0, 3.0, 99.0), (4.0, 6.0, 3.0, 0.0)), ((0.0, 0.0, 0.0, 1.0), (2.0, 3.0, 6.0, 7.0))],
                lambda a, b: math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2),
            ),
        ),
        V3TaskDef(
            task_id="d3_f32x8_scale_inplace",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32x8_scale_inplace",
            params=(("%a", "ptr"), ("%n", "i64"), ("%s", "f32")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Multiply %n contiguous f32 elements at %a in place by %s (%n is a non-negative multiple of 8; process 8 floats per iteration with `loadu.f32x8`, `splat.f32x8`, `mul.f32x8`, `storeu.f32x8`; no-op if %n <= 0).",
            acceptance_desc="Tested on lengths 0, 8, and 16 with sentinels.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %sv: f32x8 = splat.f32x8 %s\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32x8 = loadu.f32x8 %p\n"
                "  %nv: f32x8 = mul.f32x8 %v, %sv\n"
                "  storeu.f32x8 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 8:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "inplace_f32",
                [
                    {"a": [1.0] * 8, "n": 0, "extra_f32": (3.0,)},
                    {"a": [float(i - 4) * 0.5 for i in range(16)], "n": 16, "extra_f32": (-2.5,)},
                ],
                lambda tc: [x * tc["extra_f32"][0] if i < tc["n"] else x for i, x in enumerate(tc["a"])],
            ),
        ),
        V3TaskDef(
            task_id="d3_f32x8_add_arrays",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32x8_add_arrays",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute dst[i] = a[i] + b[i] for %n contiguous f32 elements (%n is a non-negative multiple of 8; use `loadu.f32x8`, `add.f32x8`, `storeu.f32x8`; no-op if %n <= 0).",
            acceptance_desc="Tested on lengths 0 and 16 with sentinels.",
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
                "  %s: f32x8 = add.f32x8 %va, %vb\n"
                "  storeu.f32x8 %pd, %s\n"
                "  %i2: i64 = add.i64 %i, 8:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_a_b_n",
                [
                    {"a": [float(i) for i in range(16)], "b": [float(10 - i) * 0.5 for i in range(16)], "n": 16},
                ],
                lambda tc: [x + y for x, y in zip(tc["a"], tc["b"])],
            ),
        ),
        V3TaskDef(
            task_id="d3_f32x8_clamp_zero_copy",
            stratum="float_simd",
            category="implement",
            fn_name="d3_f32x8_clamp_zero_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute dst[i] = max(src[i], 0.0) for %n contiguous f32 elements (%n is a non-negative multiple of 8; use `loadu.f32x8`, `splat.f32x8 0.0:f32`, `max.f32x8`, `storeu.f32x8`; no-op if %n <= 0).",
            acceptance_desc="Negative elements become 0.0; positive elements preserved.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %zv: f32x8 = splat.f32x8 0.0:f32\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %v: f32x8 = loadu.f32x8 %ps\n"
                "  %r: f32x8 = max.f32x8 %v, %zv\n"
                "  storeu.f32x8 %pd, %r\n"
                "  %i2: i64 = add.i64 %i, 8:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [
                    {"a": [float(i - 8) * 0.75 for i in range(16)], "n": 16},
                ],
                lambda tc: [max(0.0, x) for x in tc["a"]],
            ),
        ),
    ]
