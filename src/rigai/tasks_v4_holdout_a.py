"""SEALED eval_holdout_v4 Part A: Strata 1-2 (int_bit=24, cfg_loop=24 -> 48 tasks).

STRICT INTEGRITY POLICY:
- Strictly disjoint in algorithm families and identifiers from dev_v3, holdout_v3,
  riginfer_block.rig, and ALL training corpora (v1-v6, RLVR pools, n-gram caches, WSP probes).
- Audited with §8.1 RigMutant during construction, then SEALED for ONE-SHOT final evaluation.
"""

from __future__ import annotations

from rigai.oracles_v3 import make_scalar_i32_oracle, make_scalar_i64_oracle
from rigai.tasks_v3_common import V3TaskDef, default_stub_for


def _s64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


# ===========================================================================
# Stratum 1: int_bit (24 SEALED v4 tasks)
# ===========================================================================

def holdout_v4_int_bit_defs() -> list[V3TaskDef]:
    def _parity_u32(x: int) -> int:
        return bin(_u32(x)).count("1") & 1

    def _nibble_swap_u32(x: int) -> int:
        u = _u32(x)
        return _s32(((u & 0x0F0F0F0F) << 4) | ((u >> 4) & 0x0F0F0F0F))

    def _bswap_u64_pair(x: int) -> int:
        u = _u64(x)
        return _s64(((u << 32) & 0xFFFFFFFF00000000) | (u >> 32))

    def _extract_s10_at6(x: int) -> int:
        raw = (_u64(x) >> 6) & 0x3FF
        return raw - 1024 if raw >= 512 else raw

    def _div_round_away(a: int, b: int) -> int:
        if b <= 0 or a == 0:
            return 0
        if a > 0:
            return (a + b - 1) // b
        return -(((-a) + b - 1) // b)

    def _mod_euclid(a: int, m: int) -> int:
        if m <= 0:
            return 0
        r = a - int(a / m) * m if a != 0 else 0
        return r + m if r < 0 else r

    def _morton_even8(x: int) -> int:
        u = _u64(x)
        out = 0
        for i in range(8):
            if (u >> (2 * i)) & 1:
                out |= 1 << i
        return out

    return [
        V3TaskDef(
            task_id="h4_bit_parity_u32",
            stratum="int_bit",
            category="implement",
            fn_name="h4_bit_parity_u32",
            params=(("%x", "i32"),),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Compute the 1-bit parity (0:i32 if even number of 1-bits, 1:i32 if odd) of 32-bit unsigned %x by XOR-folding shifts 16, 8, 4, 2, 1 (`shr.i32`) and masking with 1:i32.",
            acceptance_desc="0->0, 1->1, 3->0, 0x80000001->0, 0x7FFFFFFF->1.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %s16: i32 = shr.i32 %x, 16:i32\n"
                "  %a: i32 = xor.i32 %x, %s16\n"
                "  %s8: i32 = shr.i32 %a, 8:i32\n"
                "  %b: i32 = xor.i32 %a, %s8\n"
                "  %s4: i32 = shr.i32 %b, 4:i32\n"
                "  %c: i32 = xor.i32 %b, %s4\n"
                "  %s2: i32 = shr.i32 %c, 2:i32\n"
                "  %d: i32 = xor.i32 %c, %s2\n"
                "  %s1: i32 = shr.i32 %d, 1:i32\n"
                "  %e: i32 = xor.i32 %d, %s1\n"
                "  %r: i32 = and.i32 %e, 1:i32\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32",), "i32",
                [(0,), (1,), (2,), (3,), (7,), (0x10,), (0x80000000,), (0x80000001,), (0x7FFFFFFF,), (0x12345678,), (-1,), (0x00010000,), (0x00000100,)],
                _parity_u32,
            ),
        ),
        V3TaskDef(
            task_id="h4_nibble_swap_u32",
            stratum="int_bit",
            category="implement",
            fn_name="h4_nibble_swap_u32",
            params=(("%x", "i32"),),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Swap adjacent 4-bit nibbles within every byte of 32-bit %x: `((%x & 0x0F0F0F0F) << 4) | ((%x >>> 4) & 0x0F0F0F0F)` using logical shift `shr.i32`.",
            acceptance_desc="0x12345678->0x21436587; 0xF0000001->0x0F000010.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %lo: i32 = and.i32 %x, 252645135:i32\n"
                "  %lo_s: i32 = shl.i32 %lo, 4:i32\n"
                "  %hi_s: i32 = shr.i32 %x, 4:i32\n"
                "  %hi: i32 = and.i32 %hi_s, 252645135:i32\n"
                "  %r: i32 = or.i32 %lo_s, %hi\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32",), "i32",
                [(0,), (0x12345678,), (-268435455,), (0x0F0F0F0F,), (-252645136,), (0xABCDEF01,), (-1,)],
                _nibble_swap_u32,
            ),
        ),
        V3TaskDef(
            task_id="h4_bswap_u64_pair",
            stratum="int_bit",
            category="implement",
            fn_name="h4_bswap_u64_pair",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Swap the upper 32 bits and lower 32 bits of 64-bit %x: `(%x << 32) | (%x >>> 32)` using logical right shift `shr.i64`.",
            acceptance_desc="0x1122334455667788 -> 0x5566778811223344; handles negative %x with sign bit set.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %hi: i64 = shl.i64 %x, 32:i64\n"
                "  %lo: i64 = shr.i64 %x, 32:i64\n"
                "  %r: i64 = or.i64 %hi, %lo\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (-1,), (0x1122334455667788,), (-0x7000000000000000,), (0x00000000FFFFFFFF,), (-4294967296,)],
                _bswap_u64_pair,
            ),
        ),
        V3TaskDef(
            task_id="h4_extract_signed_bitfield",
            stratum="int_bit",
            category="implement",
            fn_name="h4_extract_signed_bitfield",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Extract the signed 10-bit field at bits [15..6] of %x (sign-extended to i64 in [-512, 511]) via `(%x << 48) >> 54` using arithmetic right shift `sar.i64`.",
            acceptance_desc="bits[15..6]=0x3FF -> -1; bits[15..6]=0x200 -> -512; bits[15..6]=0x1FF -> 511.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sh: i64 = shl.i64 %x, 48:i64\n"
                "  %r: i64 = sar.i64 %sh, 54:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (0x3F,), (1 << 6,), (0x1FF << 6,), (0x200 << 6,), (0x3FF << 6,), (-1,), (0x123456789ABCDEF0,), (0xFFFF0000 | (42 << 6) | 0x2A,)],
                _extract_s10_at6,
            ),
        ),
        V3TaskDef(
            task_id="h4_set_lowest_zero_bit",
            stratum="int_bit",
            category="implement",
            fn_name="h4_set_lowest_zero_bit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Set the lowest 0-bit of %x to 1: return `%x | (%x + 1)` (returns -1 when %x == -1).",
            acceptance_desc="0->1, 1->3, 5->7, 0b1011->0b1111, -1->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %p1: i64 = add.i64 %x, 1:i64\n"
                "  %r: i64 = or.i64 %x, %p1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (5,), (11,), (255,), (-1,), (-2,), (-16,), (0x1234567F,)],
                lambda x: _s64(_u64(x) | _u64(x + 1)),
            ),
        ),
        V3TaskDef(
            task_id="h4_clear_trailing_ones",
            stratum="int_bit",
            category="implement",
            fn_name="h4_clear_trailing_ones",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Clear all trailing 1-bits of %x: return `%x & (%x + 1)` (0 when %x == -1).",
            acceptance_desc="0b10111->0b10000, 0b1010->0b1010, -1->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %p1: i64 = add.i64 %x, 1:i64\n"
                "  %r: i64 = and.i64 %x, %p1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (3,), (7,), (10,), (23,), (255,), (-1,), (-2,), (-9,), (0x123400FF,)],
                lambda x: _s64(_u64(x) & _u64(x + 1)),
            ),
        ),
        V3TaskDef(
            task_id="h4_isolate_lowest_zero",
            stratum="int_bit",
            category="implement",
            fn_name="h4_isolate_lowest_zero",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return a single-bit mask isolating the lowest 0-bit of %x: `(~%x) & (%x + 1)` (where `~%x` is `xor.i64 %x, -1:i64`; returns 0 when %x == -1).",
            acceptance_desc="0->1, 1->2, 3->4, 0b1011->4, -1->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %inv: i64 = xor.i64 %x, -1:i64\n"
                "  %p1: i64 = add.i64 %x, 1:i64\n"
                "  %r: i64 = and.i64 %inv, %p1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (7,), (11,), (255,), (-1,), (-2,), (-17,), (0x0000FFFF,)],
                lambda x: _s64((~_u64(x)) & _u64(x + 1)),
            ),
        ),
        V3TaskDef(
            task_id="h4_abs_diff_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h4_abs_diff_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the non-negative distance |%a - %b| for signed i64 inputs (%a - %b if %a >= %b else %b - %a).",
            acceptance_desc="(10,3)->7; (3,10)->7; (-5,4)->9; (-9,-2)->7; (5,5)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %ge: bool = ge.i64 %a, %b\n"
                "  %d1: i64 = sub.i64 %a, %b\n"
                "  %d2: i64 = sub.i64 %b, %a\n"
                "  %r: i64 = select.i64 %ge, %d1, %d2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (10, 3), (3, 10), (-5, 4), (4, -5), (-9, -2), (-2, -9), (1000000, -1000000), (-1, 0), (0, -1)],
                lambda a, b: abs(a - b),
            ),
        ),
        V3TaskDef(
            task_id="h4_signum_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h4_signum_i64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the mathematical sign of signed i64 %x: -1:i64 if %x < 0, 0:i64 if %x == 0, +1:i64 if %x > 0.",
            acceptance_desc="-99->-1, -1->-1, 0->0, 1->1, 123456->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %pos: bool = gt.i64 %x, 0:i64\n"
                "  %neg: bool = lt.i64 %x, 0:i64\n"
                "  %p: i64 = zext.i64 %pos\n"
                "  %n: i64 = zext.i64 %neg\n"
                "  %r: i64 = sub.i64 %p, %n\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1000000,), (-2,), (-1,), (0,), (1,), (2,), (999999,), (-9223372036854775807,), (9223372036854775807,)],
                lambda x: -1 if x < 0 else (1 if x > 0 else 0),
            ),
        ),
        V3TaskDef(
            task_id="h4_round_to_nearest_mult",
            stratum="int_bit",
            category="implement",
            fn_name="h4_round_to_nearest_mult",
            params=(("%x", "i64"), ("%m", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Round non-negative %x to the nearest multiple of positive %m (halfway rounds up): `((%x + (%m / 2)) / %m) * %m`. Return 0:i64 if %m <= 0 or %x <= 0.",
            acceptance_desc="(13,5)->15; (12,5)->10; (15,10)->20; (0,5)->0; (10,0)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %bm: bool = le.i64 %m, 0:i64\n"
                "  %bx: bool = le.i64 %x, 0:i64\n"
                "  %bad: bool = or.bool %bm, %bx\n"
                "  br %bad, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %half: i64 = div.i64 %m, 2:i64\n"
                "  %num: i64 = add.i64 %x, %half\n"
                "  %q: i64 = div.i64 %num, %m\n"
                "  %r: i64 = mul.i64 %q, %m\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 5), (-10, 5), (-10, -5), (10, 0), (10, -3), (1, 1), (12, 5), (13, 5), (14, 5), (15, 10), (14, 10), (16, 10), (25, 8), (20, 8), (3, 7), (4, 7)],
                lambda x, m: 0 if (m <= 0 or x <= 0) else ((x + (m // 2)) // m) * m,
            ),
        ),
        V3TaskDef(
            task_id="h4_div_round_away_zero",
            stratum="int_bit",
            category="implement",
            fn_name="h4_div_round_away_zero",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Divide signed %a by positive %b, rounding AWAY from zero (e.g. 5/2->3, -5/2->-3, 6/2->3, -6/2->-3). Return 0:i64 if %b <= 0 or %a == 0.",
            acceptance_desc="(5,2)->3; (-5,2)->-3; (6,2)->3; (-6,2)->-3; (1,7)->1; (-1,7)->-1; (5,0)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %bb: bool = le.i64 %b, 0:i64\n"
                "  %az: bool = eq.i64 %a, 0:i64\n"
                "  %z: bool = or.bool %bb, %az\n"
                "  br %z, ret0, chk\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "chk:\n"
                "  %neg: bool = lt.i64 %a, 0:i64\n"
                "  %bm1: i64 = sub.i64 %b, 1:i64\n"
                "  br %neg, do_neg, do_pos\n"
                "do_pos:\n"
                "  %nump: i64 = add.i64 %a, %bm1\n"
                "  %qp: i64 = div.i64 %nump, %b\n"
                "  ret %qp\n"
                "do_neg:\n"
                "  %numn: i64 = sub.i64 %a, %bm1\n"
                "  %qn: i64 = div.i64 %numn, %b\n"
                "  ret %qn"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 3), (5, 0), (5, -2), (1, 1), (-1, 1), (5, 2), (-5, 2), (6, 2), (-6, 2), (1, 7), (-1, 7), (14, 7), (-14, 7), (15, 7), (-15, 7)],
                _div_round_away,
            ),
        ),
        V3TaskDef(
            task_id="h4_mod_euclidean_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h4_mod_euclidean_i64",
            params=(("%a", "i64"), ("%m", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the canonical non-negative Euclidean remainder of %a modulo positive %m in [0, %m - 1] (even for negative %a, e.g. (-1, 5)->4, (-10, 5)->0). Return 0:i64 if %m <= 0.",
            acceptance_desc="(-1,5)->4; (-10,5)->0; (7,5)->2; (0,5)->0; (7,0)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %bad: bool = le.i64 %m, 0:i64\n"
                "  br %bad, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %r: i64 = rem.i64 %a, %m\n"
                "  %neg: bool = lt.i64 %r, 0:i64\n"
                "  %adj: i64 = add.i64 %r, %m\n"
                "  %out: i64 = select.i64 %neg, %adj, %r\n"
                "  ret %out"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(7, 0), (7, -3), (0, 5), (7, 5), (10, 5), (-1, 5), (-5, 5), (-6, 5), (-10, 5), (-13, 4), (13, 4), (-1, 1)],
                _mod_euclid,
            ),
        ),
        V3TaskDef(
            task_id="h4_sat_add_u32",
            stratum="int_bit",
            category="implement",
            fn_name="h4_sat_add_u32",
            params=(("%a", "i32"), ("%b", "i32")),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Perform unsigned 32-bit saturating addition of %a and %b: widen both with `zext.i64`, add in i64, clamp to 4294967295:i64 (0xFFFFFFFF) if sum > 4294967295, and return `trunc.i32`.",
            acceptance_desc="(10,20)->30; (0xFFFFFFFF,1)->0xFFFFFFFF (-1:i32); (0x80000000,0x80000000)->-1:i32.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %wa: i64 = zext.i64 %a\n"
                "  %wb: i64 = zext.i64 %b\n"
                "  %s: i64 = add.i64 %wa, %wb\n"
                "  %ov: bool = gt.i64 %s, 4294967295:i64\n"
                "  %c: i64 = select.i64 %ov, 4294967295:i64, %s\n"
                "  %r: i32 = trunc.i32 %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i32",
                [(0, 0), (10, 20), (0x7FFFFFFF, 1), (0x7FFFFFFF, 0x7FFFFFFF), (-1, 0), (-1, 1), (-2, 1), (-2, 2), (-2147483648, -2147483648), (-2147483648, 2147483647)],
                lambda a, b: _s32(min(0xFFFFFFFF, _u32(a) + _u32(b))),
            ),
        ),
        V3TaskDef(
            task_id="h4_sat_sub_u32",
            stratum="int_bit",
            category="implement",
            fn_name="h4_sat_sub_u32",
            params=(("%a", "i32"), ("%b", "i32")),
            ret="i32",
            effects=("pure", "leaf"),
            contract="Perform unsigned 32-bit saturating subtraction max(0, u32(%a) - u32(%b)): return 0:i32 if `ult.i32 %a, %b`, else `sub.i32 %a, %b`.",
            acceptance_desc="(10,3)->7; (3,10)->0; (0x80000000,1)->0x7FFFFFFF; (0,0xFFFFFFFF)->0.",
            stub_body=default_stub_for("i32"),
            reference_body=(
                "entry:\n"
                "  %uf: bool = ult.i32 %a, %b\n"
                "  %d: i32 = sub.i32 %a, %b\n"
                "  %r: i32 = select.i32 %uf, 0:i32, %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i32", "i32"), "i32",
                [(0, 0), (10, 3), (3, 10), (5, 5), (-2147483648, 1), (1, -2147483648), (-1, 1), (-1, -2), (-2, -1), (0, -1)],
                lambda a, b: _s32(max(0, _u32(a) - _u32(b))),
            ),
        ),
        V3TaskDef(
            task_id="h4_pack_rgba4444",
            stratum="int_bit",
            category="implement",
            fn_name="h4_pack_rgba4444",
            params=(("%r", "i64"), ("%g", "i64"), ("%b", "i64"), ("%a", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Pack four 4-bit channels (each masked with `& 15`) into a 16-bit RGBA4444 word: `((%r & 15) << 12) | ((%g & 15) << 8) | ((%b & 15) << 4) | (%a & 15)`.",
            acceptance_desc="(15,0,10,5)->0xF0A5; (0x12,0x23,0x34,0x45)->0x2345.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %rm: i64 = and.i64 %r, 15:i64\n"
                "  %rs: i64 = shl.i64 %rm, 12:i64\n"
                "  %gm: i64 = and.i64 %g, 15:i64\n"
                "  %gs: i64 = shl.i64 %gm, 8:i64\n"
                "  %bm: i64 = and.i64 %b, 15:i64\n"
                "  %bs: i64 = shl.i64 %bm, 4:i64\n"
                "  %am: i64 = and.i64 %a, 15:i64\n"
                "  %t1: i64 = or.i64 %rs, %gs\n"
                "  %t2: i64 = or.i64 %bs, %am\n"
                "  %out: i64 = or.i64 %t1, %t2\n"
                "  ret %out"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(0, 0, 0, 0), (15, 0, 10, 5), (0x12, 0x23, 0x34, 0x45), (1, 2, 3, 4), (-1, -2, -3, -4), (8, 4, 2, 1)],
                lambda r, g, b, a: ((r & 15) << 12) | ((g & 15) << 8) | ((b & 15) << 4) | (a & 15),
            ),
        ),
        V3TaskDef(
            task_id="h4_unpack_rgb565_green",
            stratum="int_bit",
            category="implement",
            fn_name="h4_unpack_rgb565_green",
            params=(("%px", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Extract the 6-bit green channel (bits [10..5]) from a packed RGB565 pixel %px: `(%px >>> 5) & 63`.",
            acceptance_desc="0x07E0->63; 0xF81F->0; 0x0420->33.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shr.i64 %px, 5:i64\n"
                "  %r: i64 = and.i64 %s, 63:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (0x07E0,), (0xF81F,), (0x0420,), (0xFFFF,), (-1,), (1 << 5,), (1 << 10,), (1 << 11,), (31,)],
                lambda x: (_u64(x) >> 5) & 63,
            ),
        ),
        V3TaskDef(
            task_id="h4_is_single_or_zero_bit",
            stratum="int_bit",
            category="implement",
            fn_name="h4_is_single_or_zero_bit",
            params=(("%x", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff 64-bit unsigned %x has AT MOST ONE bit set (i.e. %x == 0 or %x is a single power-of-two bit, including the MSB 0x8000000000000000): `(%x & (%x - 1)) == 0`.",
            acceptance_desc="0->1, 1->1, 64->1, -9223372036854775808->1, 3->0, -1->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %m1: i64 = sub.i64 %x, 1:i64\n"
                "  %a: i64 = and.i64 %x, %m1\n"
                "  %r: bool = eq.i64 %a, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(0,), (1,), (2,), (3,), (4,), (6,), (64,), (65,), (-9223372036854775808,), (-9223372036854775807,), (-1,), (1 << 40,)],
                lambda x: (_u64(x) & _u64(x - 1)) == 0,
            ),
        ),
        V3TaskDef(
            task_id="h4_hamming_dist_u64",
            stratum="int_bit",
            category="implement",
            fn_name="h4_hamming_dist_u64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the Hamming distance (number of differing bit positions) between 64-bit values %a and %b using `xor.i64` and `popcnt.i64`.",
            acceptance_desc="(0,0)->0; (0,-1)->64; (0b1010,0b0110)->2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %d: i64 = xor.i64 %a, %b\n"
                "  %r: i64 = popcnt.i64 %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (0, -1), (-1, -1), (0b1010, 0b0110), (0xFF00FF00, 0x00FF00FF), (1, 1 << 62), (-9223372036854775808, 0)],
                lambda a, b: bin(_u64(a) ^ _u64(b)).count("1"),
            ),
        ),
        V3TaskDef(
            task_id="h4_octant_code_3d",
            stratum="int_bit",
            category="implement",
            fn_name="h4_octant_code_3d",
            params=(("%x", "i64"), ("%y", "i64"), ("%z", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Encode the 3D sign octant of (%x, %y, %z) into a 3-bit integer in [0..7]: bit 0 is 1 iff %x < 0, bit 1 is 1 iff %y < 0, bit 2 is 1 iff %z < 0.",
            acceptance_desc="(1,2,3)->0; (-1,0,0)->1; (0,-1,0)->2; (0,0,-1)->4; (-1,-1,-1)->7.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %nx: bool = lt.i64 %x, 0:i64\n"
                "  %ny: bool = lt.i64 %y, 0:i64\n"
                "  %nz: bool = lt.i64 %z, 0:i64\n"
                "  %b0: i64 = zext.i64 %nx\n"
                "  %b1r: i64 = zext.i64 %ny\n"
                "  %b1: i64 = shl.i64 %b1r, 1:i64\n"
                "  %b2r: i64 = zext.i64 %nz\n"
                "  %b2: i64 = shl.i64 %b2r, 2:i64\n"
                "  %t: i64 = or.i64 %b0, %b1\n"
                "  %r: i64 = or.i64 %t, %b2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(0, 0, 0), (5, 6, 7), (-1, 0, 0), (0, -1, 0), (0, 0, -1), (-3, -4, 0), (-3, 0, -5), (0, -2, -9), (-1, -1, -1)],
                lambda x, y, z: (1 if x < 0 else 0) | (2 if y < 0 else 0) | (4 if z < 0 else 0),
            ),
        ),
        V3TaskDef(
            task_id="h4_manhattan_2d_clamped",
            stratum="int_bit",
            category="implement",
            fn_name="h4_manhattan_2d_clamped",
            params=(("%x1", "i64"), ("%y1", "i64"), ("%x2", "i64"), ("%y2", "i64"), ("%lim", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute the 2D Manhattan distance |%x1 - %x2| + |%y1 - %y2| clamped above by %lim (return min(dist, %lim); if %lim <= 0 return 0:i64).",
            acceptance_desc="(0,0,3,4,10)->7; (0,0,3,4,5)->5; (-2,5,4,-1,100)->12; (1,1,5,5,0)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %zl: bool = le.i64 %lim, 0:i64\n"
                "  br %zl, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %dx: i64 = sub.i64 %x1, %x2\n"
                "  %dxn: bool = lt.i64 %dx, 0:i64\n"
                "  %ndx: i64 = sub.i64 0:i64, %dx\n"
                "  %adx: i64 = select.i64 %dxn, %ndx, %dx\n"
                "  %dy: i64 = sub.i64 %y1, %y2\n"
                "  %dyn: bool = lt.i64 %dy, 0:i64\n"
                "  %ndy: i64 = sub.i64 0:i64, %dy\n"
                "  %ady: i64 = select.i64 %dyn, %ndy, %dy\n"
                "  %dist: i64 = add.i64 %adx, %ady\n"
                "  %ov: bool = gt.i64 %dist, %lim\n"
                "  %r: i64 = select.i64 %ov, %lim, %dist\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 5, "i64",
                [(0, 0, 3, 4, 10), (0, 0, 3, 4, 5), (0, 0, 1, 2, 1), (0, 0, 1, 0, 5), (0, 0, 0, 1, 5), (3, 4, 0, 0, 7), (-2, 5, 4, -1, 100), (-2, 5, 4, -1, 8), (5, 5, 5, 5, 3), (1, 2, 9, 9, 0), (1, 2, 9, 9, -5)],
                lambda x1, y1, x2, y2, lim: 0 if lim <= 0 else min(abs(x1 - x2) + abs(y1 - y2), lim),
            ),
        ),
        V3TaskDef(
            task_id="h4_interval_gap",
            stratum="int_bit",
            category="implement",
            fn_name="h4_interval_gap",
            params=(("%a0", "i64"), ("%a1", "i64"), ("%b0", "i64"), ("%b1", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Given two valid closed 1D intervals [%a0, %a1] and [%b0, %b1] (%a0 <= %a1, %b0 <= %b1), return the separation distance between them: max(0, max(%a0, %b0) - min(%a1, %b1)).",
            acceptance_desc="[0,5]&[8,10]->3; [8,10]&[0,5]->3; [0,5]&[5,10]->0; [-10,-4]&[-1,2]->3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %c_lo: bool = gt.i64 %a0, %b0\n"
                "  %hi_start: i64 = select.i64 %c_lo, %a0, %b0\n"
                "  %c_hi: bool = lt.i64 %a1, %b1\n"
                "  %lo_end: i64 = select.i64 %c_hi, %a1, %b1\n"
                "  %diff: i64 = sub.i64 %hi_start, %lo_end\n"
                "  %pos: bool = gt.i64 %diff, 0:i64\n"
                "  %r: i64 = select.i64 %pos, %diff, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(0, 5, 8, 10), (8, 10, 0, 5), (1, 5, 6, 9), (-5, -2, 3, 7), (3, 7, -5, -2), (0, 5, 5, 10), (0, 10, 3, 7), (-10, -4, -1, 2), (-1, 2, -10, -4), (-5, 0, -2, 3), (4, 4, 9, 9)],
                lambda a0, a1, b0, b1: max(0, max(a0, b0) - min(a1, b1)),
            ),
        ),
        V3TaskDef(
            task_id="h4_zigzag_encode_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h4_zigzag_encode_i64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Encode signed i64 %x using Protobuf ZigZag mapping (0->0, -1->1, 1->2, -2->3, 2->4): `(%x << 1) ^ (%x >> 63)` using arithmetic right shift `sar.i64`.",
            acceptance_desc="0->0, -1->1, 1->2, -2->3, 2->4, -100->199.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s1: i64 = shl.i64 %x, 1:i64\n"
                "  %sgn: i64 = sar.i64 %x, 63:i64\n"
                "  %r: i64 = xor.i64 %s1, %sgn\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (-1,), (1,), (-2,), (2,), (-100,), (100,), (2147483647,), (-2147483648,), (-9223372036854775808,), (4611686018427387903,)],
                lambda x: _s64((_u64(x) << 1) ^ (_u64(-1) if x < 0 else 0)),
            ),
        ),
        V3TaskDef(
            task_id="h4_zigzag_decode_i64",
            stratum="int_bit",
            category="implement",
            fn_name="h4_zigzag_decode_i64",
            params=(("%u", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Decode unsigned ZigZag-encoded 64-bit %u back to signed i64 (0->0, 1->-1, 2->1, 3->-2, 4->2): `(%u >>> 1) ^ -(%u & 1)` using logical right shift `shr.i64`.",
            acceptance_desc="0->0, 1->-1, 2->1, 3->-2, 4->2, -1->-9223372036854775808.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %half: i64 = shr.i64 %u, 1:i64\n"
                "  %lsb: i64 = and.i64 %u, 1:i64\n"
                "  %mask: i64 = sub.i64 0:i64, %lsb\n"
                "  %r: i64 = xor.i64 %half, %mask\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (4,), (199,), (200,), (4294967294,), (4294967295,), (-1,), (-2,)],
                lambda u: _s64((_u64(u) >> 1) ^ _u64(-(_u64(u) & 1))),
            ),
        ),
        V3TaskDef(
            task_id="h4_morton_uninterleave_even",
            stratum="int_bit",
            category="implement",
            fn_name="h4_morton_uninterleave_even",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compact the 8 even-positioned bits (bits 0, 2, 4, 6, 8, 10, 12, 14) of %x into the low 8 bits [7..0] (2D Morton uninterleave): mask `0x5555`, fold `(t | (t >>> 1)) & 0x3333`, `(t | (t >>> 2)) & 0x0F0F`, `(t | (t >>> 4)) & 0x00FF`.",
            acceptance_desc="0x5555->0xFF; 0xAAAA->0; 0x0005->0x03; 0x4104->0x92.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %t0: i64 = and.i64 %x, 21845:i64\n"
                "  %s1: i64 = shr.i64 %t0, 1:i64\n"
                "  %o1: i64 = or.i64 %t0, %s1\n"
                "  %t1: i64 = and.i64 %o1, 13107:i64\n"
                "  %s2: i64 = shr.i64 %t1, 2:i64\n"
                "  %o2: i64 = or.i64 %t1, %s2\n"
                "  %t2: i64 = and.i64 %o2, 3855:i64\n"
                "  %s4: i64 = shr.i64 %t2, 4:i64\n"
                "  %o4: i64 = or.i64 %t2, %s4\n"
                "  %r: i64 = and.i64 %o4, 255:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (4,), (5,), (0x5555,), (0xAAAA,), (0xFFFF,), (0x4104,), (0x12345678,), (-1,)],
                _morton_even8,
            ),
        ),
    ]


# ===========================================================================
# Stratum 2: cfg_loop (24 SEALED v4 tasks — all distinct from v3 & v5_hard)
# ===========================================================================

def holdout_v4_cfg_loop_defs() -> list[V3TaskDef]:
    def _pell(n: int) -> int:
        if n <= 0:
            return 0
        if n == 1:
            return 1
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, 2 * b + a
        return b

    def _jacobsthal(n: int) -> int:
        if n <= 0:
            return 0
        if n == 1:
            return 1
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, b + 2 * a
        return b

    def _derangement(n: int) -> int:
        if n < 0:
            return 0
        if n == 0:
            return 1
        if n == 1:
            return 0
        a, b = 1, 0
        for k in range(2, n + 1):
            a, b = b, (k - 1) * (a + b)
        return b

    def _double_fact(n: int) -> int:
        if n <= 0:
            return 1
        acc = 1
        k = n
        while k > 1:
            acc *= k
            k -= 2
        return acc

    def _stern_diatomic(n: int) -> int:
        if n <= 0:
            return 0
        a, b = 1, 0
        k = n
        while k > 0:
            if k & 1:
                b += a
            else:
                a += b
            k >>= 1
        return b

    def _thue_morse_prefix(n: int) -> int:
        if n <= 0:
            return 0
        return sum(bin(i).count("1") & 1 for i in range(n))

    def _binary_carry_count(a: int, b: int) -> int:
        ua, ub = _u64(a), _u64(b)
        carry = 0
        cnt = 0
        for _ in range(64):
            s = (ua & 1) + (ub & 1) + carry
            carry = 1 if s >= 2 else 0
            cnt += carry
            ua >>= 1
            ub >>= 1
        return cnt

    def _count_bit_runs(x: int) -> int:
        u = _u64(x)
        runs = 0
        prev = 0
        for _ in range(64):
            cur = u & 1
            if cur == 1 and prev == 0:
                runs += 1
            prev = cur
            u >>= 1
        return runs

    def _longest_zero_gap(x: int) -> int:
        u = _u64(x)
        seen = False
        cur = 0
        best = 0
        for _ in range(64):
            bit = u & 1
            if bit == 1:
                if seen and cur > best:
                    best = cur
                seen = True
                cur = 0
            elif seen:
                cur += 1
            u >>= 1
        return best

    def _next_sparse(n: int) -> int:
        if n <= 0:
            return 0
        x = n
        while (x & (x >> 1)) != 0:
            x += 1
        return x

    def _factoradic_sum(n: int) -> int:
        if n <= 0:
            return 0
        s = 0
        k = 2
        x = n
        while x > 0:
            s += x % k
            x //= k
            k += 1
        return s

    def _digit_sq_sum(n: int) -> int:
        x = -n if n < 0 else n
        s = 0
        while x > 0:
            d = x % 10
            s += d * d
            x //= 10
        return s

    def _is_happy_32(n: int) -> bool:
        if n <= 0:
            return False
        x = n
        for _ in range(32):
            if x == 1:
                return True
            x = _digit_sq_sum(x)
        return x == 1

    def _balanced_ternary_sum(n: int) -> int:
        if n <= 0:
            return 0
        x = n
        s = 0
        while x > 0:
            r = x % 3
            x //= 3
            if r == 2:
                s -= 1
                x += 1
            elif r == 1:
                s += 1
        return s

    def _zeckendorf_count(n: int) -> int:
        if n <= 0:
            return 0
        rem = n
        cnt = 0
        while rem > 0:
            a, b = 1, 2
            while b <= rem:
                a, b = b, a + b
            rem -= a
            cnt += 1
        return cnt

    def _base2_pal(n: int) -> bool:
        if n < 0:
            return False
        if n == 0:
            return True
        b = bin(n)[2:]
        return b == b[::-1]

    def _sum_even_fib(lim: int) -> int:
        if lim < 2:
            return 0
        a, b = 1, 2
        s = 0
        while b <= lim:
            if (b & 1) == 0:
                s += b
            a, b = b, a + b
        return s

    def _min_steps_div3(n: int) -> int:
        if n <= 1:
            return 0
        steps = 0
        x = n
        while x > 1:
            if x % 3 == 0:
                x //= 3
            else:
                x -= 1
            steps += 1
        return steps

    def _sum_floor_sqrt(n: int) -> int:
        if n <= 0:
            return 0
        s = 0
        r = 1
        for k in range(1, n + 1):
            if (r + 1) * (r + 1) <= k:
                r += 1
            s += r
        return s

    def _dirichlet_div_sum(n: int) -> int:
        if n <= 0:
            return 0
        return sum(n // k for k in range(1, n + 1))

    def _sum_odd_divisors(n: int) -> int:
        if n <= 0:
            return 0
        return sum(d for d in range(1, n + 1, 2) if n % d == 0)

    def _alt_bit_sum(n: int) -> int:
        u = _u64(n)
        s = 0
        for i in range(64):
            bit = (u >> i) & 1
            s += bit if (i & 1) == 0 else -bit
        return s

    def _xor_range(lo: int, hi: int) -> int:
        if lo > hi:
            return 0
        acc = 0
        for k in range(lo, hi + 1):
            acc ^= k
        return acc

    def _add_persistence(n: int) -> int:
        if n < 10:
            return 0
        steps = 0
        x = n
        while x >= 10:
            s = 0
            t = x
            while t > 0:
                s += t % 10
                t //= 10
            x = s
            steps += 1
        return steps

    return [
        V3TaskDef(
            task_id="h4_pell_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_pell_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the %n-th Pell number: P(0)=0, P(1)=1, P(k)=2*P(k-1)+P(k-2) for k>=2. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->2, 3->5, 4->12, 5->29, 7->169.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, chk1\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "chk1:\n"
                "  %is1: bool = eq.i64 %n, 1:i64\n"
                "  br %is1, ret1, init\n"
                "ret1:\n"
                "  ret 1:i64\n"
                "init:\n"
                "  br loop(2:i64, 0:i64, 1:i64)\n"
                "loop(%i: i64, %a: i64, %b: i64):\n"
                "  %t: i64 = mul.i64 %b, 2:i64\n"
                "  %nxt: i64 = add.i64 %t, %a\n"
                "  %done: bool = ge.i64 %i, %n\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %done, exit(%nxt), loop(%i2, %b, %nxt)\n"
                "exit(%res: i64):\n"
                "  ret %res"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (1,), (2,), (3,), (4,), (5,), (7,), (10,), (15,)],
                _pell,
            ),
        ),
        V3TaskDef(
            task_id="h4_jacobsthal_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_jacobsthal_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the %n-th Jacobsthal number: J(0)=0, J(1)=1, J(k)=J(k-1)+2*J(k-2) for k>=2. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->1, 3->3, 4->5, 5->11, 6->21, 9->171.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, chk1\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "chk1:\n"
                "  %is1: bool = eq.i64 %n, 1:i64\n"
                "  br %is1, ret1, init\n"
                "ret1:\n"
                "  ret 1:i64\n"
                "init:\n"
                "  br loop(2:i64, 0:i64, 1:i64)\n"
                "loop(%i: i64, %a: i64, %b: i64):\n"
                "  %a2: i64 = mul.i64 %a, 2:i64\n"
                "  %nxt: i64 = add.i64 %b, %a2\n"
                "  %done: bool = ge.i64 %i, %n\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %done, exit(%nxt), loop(%i2, %b, %nxt)\n"
                "exit(%res: i64):\n"
                "  ret %res"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (3,), (4,), (5,), (6,), (9,), (16,)],
                _jacobsthal,
            ),
        ),
        V3TaskDef(
            task_id="h4_derangement_i64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_derangement_i64",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the number of derangements !%n: D(0)=1, D(1)=0, D(k)=(k-1)*(D(k-1)+D(k-2)) for k>=2. Return 0:i64 if %n < 0.",
            acceptance_desc="-1->0, 0->1, 1->0, 2->1, 3->2, 4->9, 5->44, 7->1854.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.i64 %n, 0:i64\n"
                "  br %neg, ret0, chk0\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "chk0:\n"
                "  %z: bool = eq.i64 %n, 0:i64\n"
                "  br %z, ret1, chk1\n"
                "ret1:\n"
                "  ret 1:i64\n"
                "chk1:\n"
                "  %o: bool = eq.i64 %n, 1:i64\n"
                "  br %o, ret0, init\n"
                "init:\n"
                "  br loop(2:i64, 1:i64, 0:i64)\n"
                "loop(%k: i64, %a: i64, %b: i64):\n"
                "  %sum: i64 = add.i64 %a, %b\n"
                "  %km1: i64 = sub.i64 %k, 1:i64\n"
                "  %nxt: i64 = mul.i64 %km1, %sum\n"
                "  %done: bool = ge.i64 %k, %n\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br %done, exit(%nxt), loop(%k2, %b, %nxt)\n"
                "exit(%res: i64):\n"
                "  ret %res"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (-1,), (0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (10,)],
                _derangement,
            ),
        ),
        V3TaskDef(
            task_id="h4_double_factorial",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_double_factorial",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the double factorial %n!! = %n * (%n - 2) * (%n - 4) * ... down to 2 (even) or 1 (odd). Return 1:i64 if %n <= 0.",
            acceptance_desc="0->1, 1->1, 2->2, 5->15, 6->48, 7->105, -3->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(%n, 1:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %go: bool = gt.i64 %k, 1:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %acc2: i64 = mul.i64 %acc, %k\n"
                "  %k2: i64 = sub.i64 %k, 2:i64\n"
                "  br loop(%k2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,), (11,)],
                _double_fact,
            ),
        ),
        V3TaskDef(
            task_id="h4_stern_diatomic",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_stern_diatomic",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute Stern's diatomic sequence fusc(%n): starting with (a=1, b=0, k=%n), while k > 0 if k is odd set b=b+a else set a=a+b, then k=k>>>1; return b (0 if %n <= 0).",
            acceptance_desc="0->0, 1->1, 2->1, 3->2, 4->1, 5->3, 6->2, 7->3, 9->4, 13->5.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  br loop(%n, 1:i64, 0:i64)\n"
                "loop(%k: i64, %a: i64, %b: i64):\n"
                "  %go: bool = gt.i64 %k, 0:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %bit: i64 = and.i64 %k, 1:i64\n"
                "  %odd: bool = ne.i64 %bit, 0:i64\n"
                "  %sum: i64 = add.i64 %a, %b\n"
                "  %a2: i64 = select.i64 %odd, %a, %sum\n"
                "  %b2: i64 = select.i64 %odd, %sum, %b\n"
                "  %k2: i64 = shr.i64 %k, 1:i64\n"
                "  br loop(%k2, %a2, %b2)\n"
                "done:\n"
                "  ret %b"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (9,), (11,), (13,), (21,), (37,)],
                _stern_diatomic,
            ),
        ),
        V3TaskDef(
            task_id="h4_thue_morse_prefix_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_thue_morse_prefix_sum",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the number of 1s in the first %n terms T(0)..T(%n-1) of the Thue-Morse sequence, where T(i) = popcnt(i) & 1. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->0, 2->1, 3->2, 4->2, 5->3, 7->4, 11->6.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  br loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %pc: i64 = popcnt.i64 %i\n"
                "  %bit: i64 = and.i64 %pc, 1:i64\n"
                "  %acc2: i64 = add.i64 %acc, %bit\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (3,), (4,), (5,), (7,), (11,), (16,), (25,)],
                _thue_morse_prefix,
            ),
        ),
        V3TaskDef(
            task_id="h4_binary_carry_count",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_binary_carry_count",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count how many bit positions (0..63) generate a carry out when adding unsigned 64-bit %a + %b.",
            acceptance_desc="(0,0)->0; (1,1)->1; (7,1)->3; (0xFFFFFFFFFFFFFFFF,1)->64; (5,10)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64, %a, %b, 0:i64, 0:i64)\n"
                "loop(%i: i64, %ua: i64, %ub: i64, %c: i64, %cnt: i64):\n"
                "  %go: bool = lt.i64 %i, 64:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %ba: i64 = and.i64 %ua, 1:i64\n"
                "  %bb: i64 = and.i64 %ub, 1:i64\n"
                "  %t: i64 = add.i64 %ba, %bb\n"
                "  %s: i64 = add.i64 %t, %c\n"
                "  %c2: i64 = shr.i64 %s, 1:i64\n"
                "  %cnt2: i64 = add.i64 %cnt, %c2\n"
                "  %ua2: i64 = shr.i64 %ua, 1:i64\n"
                "  %ub2: i64 = shr.i64 %ub, 1:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %ua2, %ub2, %c2, %cnt2)\n"
                "done:\n"
                "  ret %cnt"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (1, 1), (5, 10), (7, 1), (15, 15), (-1, 1), (-1, -1), (0x55555555, 0xAAAAAAAA), (0x55555555, 0x55555555), (-9223372036854775808, -9223372036854775808)],
                _binary_carry_count,
            ),
        ),
        V3TaskDef(
            task_id="h4_count_runs_bits_u64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_count_runs_bits_u64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count the number of maximal contiguous runs of 1-bits in 64-bit %x (e.g. 0->0, 0b1101011->3, -1->1).",
            acceptance_desc="0->0, 1->1, 0b1101011->3, -1->1, 0x5555->8, MSB-only->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64, %x, 0:i64, 0:i64)\n"
                "loop(%i: i64, %u: i64, %prev: i64, %runs: i64):\n"
                "  %go: bool = lt.i64 %i, 64:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %cur: i64 = and.i64 %u, 1:i64\n"
                "  %is1: bool = eq.i64 %cur, 1:i64\n"
                "  %was0: bool = eq.i64 %prev, 0:i64\n"
                "  %start: bool = and.bool %is1, %was0\n"
                "  %inc: i64 = zext.i64 %start\n"
                "  %runs2: i64 = add.i64 %runs, %inc\n"
                "  %u2: i64 = shr.i64 %u, 1:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %u2, %cur, %runs2)\n"
                "done:\n"
                "  ret %runs"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (3,), (5,), (0b1101011,), (0x5555,), (-1,), (-9223372036854775808,), (-9223372036854775807,), (0x0F0F00F0,)],
                _count_bit_runs,
            ),
        ),
        V3TaskDef(
            task_id="h4_longest_zero_gap_u64",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_longest_zero_gap_u64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the length of the longest run of consecutive 0-bits strictly bounded on BOTH sides by 1-bits in 64-bit %x (0 if fewer than two 1-bits).",
            acceptance_desc="0->0, 1->0, 0b1001->2, 0b1000101->3, 0b10000->0, (1<<63)|1->62.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64, %x, 0:i64, 0:i64, 0:i64)\n"
                "loop(%i: i64, %u: i64, %seen: i64, %cur: i64, %best: i64):\n"
                "  %go: bool = lt.i64 %i, 64:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %bit: i64 = and.i64 %u, 1:i64\n"
                "  %is1: bool = eq.i64 %bit, 1:i64\n"
                "  %u2: i64 = shr.i64 %u, 1:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %is1, hit1, hit0\n"
                "hit1:\n"
                "  %has: bool = ne.i64 %seen, 0:i64\n"
                "  %gtb: bool = gt.i64 %cur, %best\n"
                "  %upd: bool = and.bool %has, %gtb\n"
                "  %best2: i64 = select.i64 %upd, %cur, %best\n"
                "  br loop(%i2, %u2, 1:i64, 0:i64, %best2)\n"
                "hit0:\n"
                "  %has0: bool = ne.i64 %seen, 0:i64\n"
                "  %curp: i64 = add.i64 %cur, 1:i64\n"
                "  %cur2: i64 = select.i64 %has0, %curp, 0:i64\n"
                "  br loop(%i2, %u2, %seen, %cur2, %best)\n"
                "done:\n"
                "  ret %best"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (16,), (0b1001,), (0b1000101,), (0b1010001,), (-1,), (-9223372036854775808,), (-9223372036854775807,), (0b111100001,)],
                _longest_zero_gap,
            ),
        ),
        V3TaskDef(
            task_id="h4_next_sparse_bits",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_next_sparse_bits",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the smallest integer >= %n whose binary representation contains no two adjacent 1-bits (`(x & (x >>> 1)) == 0`). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 4->4, 6->8, 12->16, 38->40, 44->64.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  br loop(%n)\n"
                "loop(%x: i64):\n"
                "  %xs: i64 = shr.i64 %x, 1:i64\n"
                "  %adj: i64 = and.i64 %x, %xs\n"
                "  %ok: bool = eq.i64 %adj, 0:i64\n"
                "  %x2: i64 = add.i64 %x, 1:i64\n"
                "  br %ok, done, loop(%x2)\n"
                "done:\n"
                "  ret %x"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (1,), (2,), (3,), (4,), (5,), (6,), (12,), (21,), (38,), (44,), (100,)],
                _next_sparse,
            ),
        ),
        V3TaskDef(
            task_id="h4_factoradic_digit_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_factoradic_digit_sum",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of digits of non-negative %n in the factorial number system: repeatedly take `d = x % k`, `x = x / k` for `k = 2, 3, 4, ...` while `x > 0` and sum all `d`. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->1, 5->3 (2*2!+1*1!), 23->6, 463->11.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  br loop(%n, 2:i64, 0:i64)\n"
                "loop(%x: i64, %k: i64, %acc: i64):\n"
                "  %go: bool = gt.i64 %x, 0:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %d: i64 = rem.i64 %x, %k\n"
                "  %x2: i64 = div.i64 %x, %k\n"
                "  %acc2: i64 = add.i64 %acc, %d\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%x2, %k2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (1,), (2,), (3,), (5,), (6,), (23,), (24,), (463,), (1000,)],
                _factoradic_sum,
            ),
        ),
        V3TaskDef(
            task_id="h4_digit_sq_sum_b10",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_digit_sq_sum_b10",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of squares of the base-10 digits of |%n| (e.g. 19 -> 1^2 + 9^2 = 82; -23 -> 13; 0 -> 0).",
            acceptance_desc="0->0, 7->49, 19->82, -23->13, 1005->26.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.i64 %n, 0:i64\n"
                "  %nn: i64 = sub.i64 0:i64, %n\n"
                "  %x0: i64 = select.i64 %neg, %nn, %n\n"
                "  br loop(%x0, 0:i64)\n"
                "loop(%x: i64, %acc: i64):\n"
                "  %go: bool = gt.i64 %x, 0:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %d: i64 = rem.i64 %x, 10:i64\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %acc2: i64 = add.i64 %acc, %sq\n"
                "  %x2: i64 = div.i64 %x, 10:i64\n"
                "  br loop(%x2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (7,), (19,), (-23,), (-9,), (1005,), (9876,), (-12345,)],
                _digit_sq_sum,
            ),
        ),
        V3TaskDef(
            task_id="h4_is_happy_bounded",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_is_happy_bounded",
            params=(("%n", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff positive %n is a happy number (repeatedly replacing x with the sum of squares of its base-10 digits reaches 1 within 32 steps). Return 0:bool if %n <= 0.",
            acceptance_desc="1->1, 7->1, 19->1, 2->0, 4->0, 20->0, 0->0, -7->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret_f, outer(%n, 0:i64)\n"
                "ret_f:\n"
                "  ret 0:bool\n"
                "ret_t:\n"
                "  ret 1:bool\n"
                "outer(%cur: i64, %step: i64):\n"
                "  %is1: bool = eq.i64 %cur, 1:i64\n"
                "  br %is1, ret_t, chk_lim\n"
                "chk_lim:\n"
                "  %more: bool = lt.i64 %step, 32:i64\n"
                "  br %more, inner(%cur, 0:i64, %step), ret_f\n"
                "inner(%t: i64, %acc: i64, %st: i64):\n"
                "  %go: bool = gt.i64 %t, 0:i64\n"
                "  br %go, dig, next_iter\n"
                "dig:\n"
                "  %d: i64 = rem.i64 %t, 10:i64\n"
                "  %sq: i64 = mul.i64 %d, %d\n"
                "  %acc2: i64 = add.i64 %acc, %sq\n"
                "  %t2: i64 = div.i64 %t, 10:i64\n"
                "  br inner(%t2, %acc2, %st)\n"
                "next_iter:\n"
                "  %st2: i64 = add.i64 %st, 1:i64\n"
                "  br outer(%acc, %st2)"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(-7,), (0,), (1,), (2,), (4,), (7,), (10,), (19,), (20,), (23,), (28,), (100,), (116,)],
                _is_happy_32,
            ),
        ),
        V3TaskDef(
            task_id="h4_balanced_ternary_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_balanced_ternary_sum",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of signed digits in {-1, 0, +1} of the balanced ternary representation of non-negative %n: while x > 0, r=x%3, x=x/3; if r==2 then acc-=1 and x+=1, else if r==1 then acc+=1. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->0 (+1,-1), 3->1, 4->2, 5->-1 (+1,-1,-1), 8->0, 13->3.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(%n, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%x: i64, %acc: i64):\n"
                "  %go: bool = gt.i64 %x, 0:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %r: i64 = rem.i64 %x, 3:i64\n"
                "  %q: i64 = div.i64 %x, 3:i64\n"
                "  %is2: bool = eq.i64 %r, 2:i64\n"
                "  br %is2, case2, case01\n"
                "case2:\n"
                "  %am: i64 = sub.i64 %acc, 1:i64\n"
                "  %qp: i64 = add.i64 %q, 1:i64\n"
                "  br loop(%qp, %am)\n"
                "case01:\n"
                "  %ap: i64 = add.i64 %acc, %r\n"
                "  br loop(%q, %ap)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-4,), (0,), (1,), (2,), (3,), (4,), (5,), (7,), (8,), (13,), (20,), (40,)],
                _balanced_ternary_sum,
            ),
        ),
        V3TaskDef(
            task_id="h4_zeckendorf_count",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_zeckendorf_count",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the number of terms in the Zeckendorf representation of %n >= 0 (greedy sum of largest Fibonacci number <= remaining, using 1, 2, 3, 5, 8, 13, ...). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->1, 4->2 (3+1), 12->3 (8+3+1), 100->3 (89+8+3).",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, outer(%n, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "outer(%rem: i64, %cnt: i64):\n"
                "  %go: bool = gt.i64 %rem, 0:i64\n"
                "  br %go, find_f(1:i64, 2:i64, %rem, %cnt), done\n"
                "find_f(%a: i64, %b: i64, %r: i64, %c: i64):\n"
                "  %ok: bool = le.i64 %b, %r\n"
                "  br %ok, adv_f, sub_f\n"
                "adv_f:\n"
                "  %ab: i64 = add.i64 %a, %b\n"
                "  br find_f(%b, %ab, %r, %c)\n"
                "sub_f:\n"
                "  %r2: i64 = sub.i64 %r, %a\n"
                "  %c2: i64 = add.i64 %c, 1:i64\n"
                "  br outer(%r2, %c2)\n"
                "done:\n"
                "  ret %cnt"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (3,), (4,), (7,), (12,), (20,), (54,), (100,), (143,)],
                _zeckendorf_count,
            ),
        ),
        V3TaskDef(
            task_id="h4_base2_palindrome_bool",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_base2_palindrome_bool",
            params=(("%n", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Return 1:bool iff %n >= 0 is a binary palindrome when written without leading zeros (0->1:bool, 5 (101)->1:bool, 9 (1001)->1:bool, 6 (110)->0:bool, negative->0:bool).",
            acceptance_desc="-1->0, 0->1, 1->1, 5->1, 6->0, 9->1, 21->1, 22->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.i64 %n, 0:i64\n"
                "  br %neg, ret_f, loop(%n, 0:i64)\n"
                "ret_f:\n"
                "  ret 0:bool\n"
                "loop(%t: i64, %rev: i64):\n"
                "  %go: bool = gt.i64 %t, 0:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %b: i64 = and.i64 %t, 1:i64\n"
                "  %rs: i64 = shl.i64 %rev, 1:i64\n"
                "  %rev2: i64 = or.i64 %rs, %b\n"
                "  %t2: i64 = shr.i64 %t, 1:i64\n"
                "  br loop(%t2, %rev2)\n"
                "done:\n"
                "  %eq: bool = eq.i64 %rev, %n\n"
                "  ret %eq"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(-5,), (-1,), (0,), (1,), (2,), (3,), (5,), (6,), (7,), (9,), (10,), (21,), (22,), (27,), (33,)],
                _base2_pal,
            ),
        ),
        V3TaskDef(
            task_id="h4_sum_even_fib_upto",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_sum_even_fib_upto",
            params=(("%lim", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of all even Fibonacci numbers (from 1, 2, 3, 5, 8, 13, 21, 34, ...) that are <= %lim. Return 0:i64 if %lim < 2.",
            acceptance_desc="1->0, 2->2, 8->10, 33->10, 34->44, 100->44, 4000000->4613732.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sm: bool = lt.i64 %lim, 2:i64\n"
                "  br %sm, ret0, loop(1:i64, 2:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%a: i64, %b: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %b, %lim\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %odd: i64 = and.i64 %b, 1:i64\n"
                "  %isev: bool = eq.i64 %odd, 0:i64\n"
                "  %addv: i64 = select.i64 %isev, %b, 0:i64\n"
                "  %acc2: i64 = add.i64 %acc, %addv\n"
                "  %nxt: i64 = add.i64 %a, %b\n"
                "  br loop(%b, %nxt, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (7,), (8,), (33,), (34,), (100,), (1000,), (4000000,)],
                _sum_even_fib,
            ),
        ),
        V3TaskDef(
            task_id="h4_min_steps_to_one_div3",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_min_steps_to_one_div3",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Count steps to reduce %n to 1 under the greedy rule: while x > 1, if x % 3 == 0 set x = x / 3 else set x = x - 1. Return 0:i64 if %n <= 1.",
            acceptance_desc="1->0, 2->1, 3->1, 4->2, 9->2, 10->3, 14->5.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, ret0, loop(%n, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%x: i64, %st: i64):\n"
                "  %go: bool = gt.i64 %x, 1:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %r: i64 = rem.i64 %x, 3:i64\n"
                "  %d3: bool = eq.i64 %r, 0:i64\n"
                "  %q: i64 = div.i64 %x, 3:i64\n"
                "  %m: i64 = sub.i64 %x, 1:i64\n"
                "  %x2: i64 = select.i64 %d3, %q, %m\n"
                "  %st2: i64 = add.i64 %st, 1:i64\n"
                "  br loop(%x2, %st2)\n"
                "done:\n"
                "  ret %st"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (3,), (4,), (5,), (9,), (10,), (14,), (27,), (82,)],
                _min_steps_div3,
            ),
        ),
        V3TaskDef(
            task_id="h4_sum_floor_sqrt_upto",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_sum_floor_sqrt_upto",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute sum_{k=1..%n} floor(sqrt(k)) iteratively (increment integer root r whenever (r+1)*(r+1) <= k). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 3->3, 4->5, 8->13, 9->16, 15->34.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %r: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %k, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %rp1: i64 = add.i64 %r, 1:i64\n"
                "  %sq: i64 = mul.i64 %rp1, %rp1\n"
                "  %bump: bool = le.i64 %sq, %k\n"
                "  %r2: i64 = select.i64 %bump, %rp1, %r\n"
                "  %acc2: i64 = add.i64 %acc, %r2\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%k2, %r2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (1,), (2,), (3,), (4,), (8,), (9,), (15,), (16,), (30,)],
                _sum_floor_sqrt,
            ),
        ),
        V3TaskDef(
            task_id="h4_sum_floor_div_hyperbola",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_sum_floor_div_hyperbola",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute the Dirichlet divisor summatory function D(%n) = sum_{k=1..%n} (%n / k) using integer division. Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 2->3, 3->5, 4->8, 6->14, 10->27.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %k, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %q: i64 = div.i64 %n, %k\n"
                "  %acc2: i64 = add.i64 %acc, %q\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%k2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (3,), (4,), (6,), (10,), (25,)],
                _dirichlet_div_sum,
            ),
        ),
        V3TaskDef(
            task_id="h4_sum_odd_divisors",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_sum_odd_divisors",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the sum of all ODD positive divisors of %n (e.g. 12 -> 1+3 = 4; 15 -> 1+3+5+15 = 24; 8 -> 1). Return 0:i64 if %n <= 0.",
            acceptance_desc="0->0, 1->1, 8->1, 12->4, 15->24, 18->13.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%d: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %d, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %r: i64 = rem.i64 %n, %d\n"
                "  %div: bool = eq.i64 %r, 0:i64\n"
                "  %addv: i64 = select.i64 %div, %d, 0:i64\n"
                "  %acc2: i64 = add.i64 %acc, %addv\n"
                "  %d2: i64 = add.i64 %d, 2:i64\n"
                "  br loop(%d2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-4,), (0,), (1,), (2,), (8,), (9,), (12,), (15,), (18,), (45,)],
                _sum_odd_divisors,
            ),
        ),
        V3TaskDef(
            task_id="h4_alternating_bit_sum",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_alternating_bit_sum",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Compute the alternating bit sum over all 64 bits of %x: sum_{i=0..63} (+1 if i is even else -1) * ((%x >>> i) & 1).",
            acceptance_desc="0->0, 1->1, 2->-1, 3->0, 5->2, 0xA->-2, -1->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64, %x, 0:i64)\n"
                "loop(%i: i64, %u: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, 64:i64\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %bit: i64 = and.i64 %u, 1:i64\n"
                "  %ip: i64 = and.i64 %i, 1:i64\n"
                "  %even: bool = eq.i64 %ip, 0:i64\n"
                "  %ap: i64 = add.i64 %acc, %bit\n"
                "  %am: i64 = sub.i64 %acc, %bit\n"
                "  %acc2: i64 = select.i64 %even, %ap, %am\n"
                "  %u2: i64 = shr.i64 %u, 1:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %u2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (2,), (3,), (5,), (10,), (0x5555,), (0xAAAA,), (-1,), (-9223372036854775808,), (0b1010101,)],
                _alt_bit_sum,
            ),
        ),
        V3TaskDef(
            task_id="h4_xor_range_loop",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_xor_range_loop",
            params=(("%lo", "i64"), ("%hi", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the bitwise XOR of all integers k in [%lo, %hi] inclusive. Return 0:i64 if %lo > %hi.",
            acceptance_desc="(5,3)->0; (4,4)->4; (1,4)->4; (3,7)->7; (-2,2)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %emp: bool = gt.i64 %lo, %hi\n"
                "  br %emp, ret0, loop(%lo, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %acc2: i64 = xor.i64 %acc, %k\n"
                "  %done: bool = ge.i64 %k, %hi\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br %done, exit(%acc2), loop(%k2, %acc2)\n"
                "exit(%res: i64):\n"
                "  ret %res"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(5, 3), (4, 4), (0, 0), (1, 4), (3, 7), (2, 11), (-2, 2), (-5, -1), (10, 15)],
                _xor_range,
            ),
        ),
        V3TaskDef(
            task_id="h4_digital_persistence_add",
            stratum="cfg_loop",
            category="implement",
            fn_name="h4_digital_persistence_add",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Return the additive persistence of non-negative %n: the number of times %n must be replaced by the sum of its base-10 digits until a single digit (< 10) is reached. Return 0:i64 if %n < 10.",
            acceptance_desc="0->0, 9->0, 10->1, 19->2 (19->10->1), 99->2, 199->3 (199->19->10->1).",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  br outer(%n, 0:i64)\n"
                "outer(%x: i64, %steps: i64):\n"
                "  %more: bool = ge.i64 %x, 10:i64\n"
                "  br %more, inner(%x, 0:i64, %steps), done\n"
                "inner(%t: i64, %s: i64, %st: i64):\n"
                "  %go: bool = gt.i64 %t, 0:i64\n"
                "  br %go, dig, next_o\n"
                "dig:\n"
                "  %d: i64 = rem.i64 %t, 10:i64\n"
                "  %s2: i64 = add.i64 %s, %d\n"
                "  %t2: i64 = div.i64 %t, 10:i64\n"
                "  br inner(%t2, %s2, %st)\n"
                "next_o:\n"
                "  %st2: i64 = add.i64 %st, 1:i64\n"
                "  br outer(%s, %st2)\n"
                "done:\n"
                "  ret %steps"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (9,), (10,), (18,), (19,), (99,), (199,), (99999999999,), (1999999999999999999,)],
                _add_persistence,
            ),
        ),
    ]
