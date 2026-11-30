#!/usr/bin/env python3
"""Build Corpus v4 (data/rig_sft_v4_complete.jsonl): complete Rig ISA, stdlib, casts, loops,
SIMD, GPU kernels, compiler repairs (incl. type_mismatch & bad_op_type), semantic repairs,
and calibrated clarify examples. 100% compiled by `rigc --stack-guard`, strictly disjoint
from eval_dev_v2 and eval_holdout_v2.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper  # noqa: E402
from rigai.protocol import RepairFeedback  # noqa: E402
from rigai.synth import (  # noqa: E402
    FORBIDDEN_EVAL_NAMES,
    SynthSpec,
    _build_file_text,
    _corrupt_for_compiler_repair,
    _default_stub,
    _make_worker_context,
    generate_verified_corpus,
)
from rigai.workers import PromptVersion, build_worker_messages  # noqa: E402
from build_corpus_v2 import (  # noqa: E402
    _gen_random_i64_dag,
    _gen_random_loop_acc,
    _gen_random_select_piecewise,
    _gen_simd_and_kernel,
    _mine_rigc_repair_examples,
)


def _gen_div_rem_and_bit_ops(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "digit_sum",
        "count_divisors",
        "mod_pow",
        "unsigned_divmod",
        "highest_bit_idx",
        "odd_part_tzcnt",
        "hamming_dist",
        "bit_parity",
        "endian_bswap",
        "pack_u16x4",
        "flag_register",
    ])
    if kind == "digit_sum":
        base = rng.choice([8, 10, 16])
        fn = f"sum_digits_b{base}_{idx}"
        contract = f"Return the sum of base-{base} digits of non-negative i64 %n (return 0:i64 if %n <= 0)."
        body = (
            f"entry:\n"
            f"  %nonpos: bool = le.i64 %n, 0:i64\n"
            f"  br %nonpos, done(0:i64), loop(%n, 0:i64)\n"
            f"loop(%x: i64, %acc: i64):\n"
            f"  %d: i64 = rem.i64 %x, {base}:i64\n"
            f"  %acc2: i64 = add.i64 %acc, %d\n"
            f"  %x2: i64 = div.i64 %x, {base}:i64\n"
            f"  %more: bool = gt.i64 %x2, 0:i64\n"
            f"  br %more, loop(%x2, %acc2), done(%acc2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("v4_divrem", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "count_divisors":
        fn = f"count_divisors_{idx}"
        contract = "Count positive divisors d (1 <= d <= %n) where %n % d == 0. Return 0:i64 if %n <= 0."
        body = (
            "entry:\n"
            "  %nonpos: bool = le.i64 %n, 0:i64\n"
            "  br %nonpos, done(0:i64), loop(1:i64, 0:i64)\n"
            "loop(%d: i64, %cnt: i64):\n"
            "  %r: i64 = rem.i64 %n, %d\n"
            "  %divides: bool = eq.i64 %r, 0:i64\n"
            "  %inc: i64 = zext.i64 %divides\n"
            "  %cnt2: i64 = add.i64 %cnt, %inc\n"
            "  %d2: i64 = add.i64 %d, 1:i64\n"
            "  %more: bool = le.i64 %d2, %n\n"
            "  br %more, loop(%d2, %cnt2), done(%cnt2)\n"
            "done(%out: i64):\n"
            "  ret %out"
        )
        return SynthSpec("v4_divrem", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "mod_pow":
        fn = f"mod_pow_{idx}"
        contract = (
            "Compute (%base ** %exp) mod %mod for %exp >= 0 and %mod > 0 via binary exponentiation. "
            "Return 0:i64 if %mod <= 1."
        )
        body = (
            "entry:\n"
            "  %triv: bool = le.i64 %mod, 1:i64\n"
            "  br %triv, done(0:i64), init\n"
            "init:\n"
            "  %b0: i64 = rem.i64 %base, %mod\n"
            "  br loop(%b0, %exp, 1:i64)\n"
            "loop(%b: i64, %e: i64, %res: i64):\n"
            "  %z: bool = le.i64 %e, 0:i64\n"
            "  br %z, done(%res), step\n"
            "step:\n"
            "  %lsb: i64 = and.i64 %e, 1:i64\n"
            "  %odd: bool = ne.i64 %lsb, 0:i64\n"
            "  %prod: i64 = mul.i64 %res, %b\n"
            "  %prodm: i64 = rem.i64 %prod, %mod\n"
            "  %res2: i64 = select.i64 %odd, %prodm, %res\n"
            "  %bsq: i64 = mul.i64 %b, %b\n"
            "  %b2: i64 = rem.i64 %bsq, %mod\n"
            "  %e2: i64 = shr.i64 %e, 1:i64\n"
            "  br loop(%b2, %e2, %res2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("v4_divrem", fn, [("%base", "i64"), ("%exp", "i64"), ("%mod", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "unsigned_divmod":
        k = rng.choice([7, 13, 31, 60, 100, 255])
        fn = f"udiv_plus_urem_{idx}"
        contract = f"Using unsigned 64-bit division (`udiv.i64` and `urem.i64`), return (%x /u {k}) + (%x %u {k})."
        body = (
            f"entry:\n"
            f"  %q: i64 = udiv.i64 %x, {k}:i64\n"
            f"  %r: i64 = urem.i64 %x, {k}:i64\n"
            f"  %s: i64 = add.i64 %q, %r\n"
            f"  ret %s"
        )
        return SynthSpec("v4_divrem", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "highest_bit_idx":
        fn = f"msb_index_{idx}"
        contract = "Return the 0-based index of the highest set bit of %x using `lzcnt.i64` (63 - lzcnt), or -1:i64 if %x == 0."
        body = (
            "entry:\n"
            "  %z: bool = eq.i64 %x, 0:i64\n"
            "  br %z, zero, nonzero\n"
            "zero:\n"
            "  ret -1:i64\n"
            "nonzero:\n"
            "  %lz: i64 = lzcnt.i64 %x\n"
            "  %idx: i64 = sub.i64 63:i64, %lz\n"
            "  ret %idx"
        )
        return SynthSpec("v4_bitisa", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "odd_part_tzcnt":
        fn = f"strip_trailing_zeros_{idx}"
        contract = "Remove all trailing zero bits of %x using `tzcnt.i64` and logical `shr.i64`. Return 0:i64 if %x == 0."
        body = (
            "entry:\n"
            "  %z: bool = eq.i64 %x, 0:i64\n"
            "  br %z, zero, shift\n"
            "zero:\n"
            "  ret 0:i64\n"
            "shift:\n"
            "  %tz: i64 = tzcnt.i64 %x\n"
            "  %r: i64 = shr.i64 %x, %tz\n"
            "  ret %r"
        )
        return SynthSpec("v4_bitisa", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "hamming_dist":
        fn = f"hamming_dist_{idx}"
        contract = "Return the Hamming distance (number of differing bit positions) between 64-bit integers %a and %b."
        use_loop = rng.random() < 0.35
        if use_loop:
            body = (
                "entry:\n"
                "  %diff: i64 = xor.i64 %a, %b\n"
                "  br loop(%diff, 0:i64)\n"
                "loop(%v: i64, %cnt: i64):\n"
                "  %done_c: bool = eq.i64 %v, 0:i64\n"
                "  br %done_c, done(%cnt), step\n"
                "step:\n"
                "  %vm1: i64 = sub.i64 %v, 1:i64\n"
                "  %v2: i64 = and.i64 %v, %vm1\n"
                "  %cnt2: i64 = add.i64 %cnt, 1:i64\n"
                "  br loop(%v2, %cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            )
        else:
            body = (
                "entry:\n"
                "  %diff: i64 = xor.i64 %a, %b\n"
                "  %r: i64 = popcnt.i64 %diff\n"
                "  ret %r"
            )
        return SynthSpec("v4_bitisa", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "bit_parity":
        fn = f"odd_parity_{idx}"
        contract = "Return 1:i64 if %x has an odd number of set bits, else 0:i64 (using `popcnt.i64` and `and.i64`)."
        body = (
            "entry:\n"
            "  %pc: i64 = popcnt.i64 %x\n"
            "  %r: i64 = and.i64 %pc, 1:i64\n"
            "  ret %r"
        )
        return SynthSpec("v4_bitisa", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "endian_bswap":
        fn = f"swap_u64_endian_{idx}"
        contract = "Reverse the 8 byte order of 64-bit integer %x using `bswap.i64`."
        body = "entry:\n  %r: i64 = bswap.i64 %x\n  ret %r"
        return SynthSpec("v4_bitisa", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "pack_u16x4":
        fn = f"pack_u16x4_{idx}"
        contract = (
            "Pack four 16-bit unsigned lanes (%a bits 0..15, %b bits 16..31, %c bits 32..47, %d bits 48..63) "
            "into one i64, masking each lane with `and.i64 ..., 65535:i64` first."
        )
        body = (
            "entry:\n"
            "  %a0: i64 = and.i64 %a, 65535:i64\n"
            "  %b0: i64 = and.i64 %b, 65535:i64\n"
            "  %b1: i64 = shl.i64 %b0, 16:i64\n"
            "  %c0: i64 = and.i64 %c, 65535:i64\n"
            "  %c1: i64 = shl.i64 %c0, 32:i64\n"
            "  %d0: i64 = and.i64 %d, 65535:i64\n"
            "  %d1: i64 = shl.i64 %d0, 48:i64\n"
            "  %ab: i64 = or.i64 %a0, %b1\n"
            "  %cd: i64 = or.i64 %c1, %d1\n"
            "  %r: i64 = or.i64 %ab, %cd\n"
            "  ret %r"
        )
        return SynthSpec(
            "v4_bitisa", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64"), ("%d", "i64")],
            "i64", ("pure",), contract, body, _default_stub("i64"),
        )

    t0, t1, t2, t3 = rng.randint(-10, 0), rng.randint(1, 20), rng.randint(21, 50), rng.randint(51, 100)
    fn = f"status_flags_{idx}"
    contract = (
        f"Build a 4-bit status bitmask from %x: bit 0 set iff %x < {t0}, bit 1 set iff %x > {t1}, "
        f"bit 2 set iff %x == {t2}, bit 3 set iff %x >= {t3}. Use `zext.i64`, `shl.i64`, and `or.i64`."
    )
    body = (
        f"entry:\n"
        f"  %c0: bool = lt.i64 %x, {t0}:i64\n"
        f"  %c1: bool = gt.i64 %x, {t1}:i64\n"
        f"  %c2: bool = eq.i64 %x, {t2}:i64\n"
        f"  %c3: bool = ge.i64 %x, {t3}:i64\n"
        f"  %b0: i64 = zext.i64 %c0\n"
        f"  %z1: i64 = zext.i64 %c1\n"
        f"  %b1: i64 = shl.i64 %z1, 1:i64\n"
        f"  %z2: i64 = zext.i64 %c2\n"
        f"  %b2: i64 = shl.i64 %z2, 2:i64\n"
        f"  %z3: i64 = zext.i64 %c3\n"
        f"  %b3: i64 = shl.i64 %z3, 3:i64\n"
        f"  %m01: i64 = or.i64 %b0, %b1\n"
        f"  %m23: i64 = or.i64 %b2, %b3\n"
        f"  %r: i64 = or.i64 %m01, %m23\n"
        f"  ret %r"
    )
    return SynthSpec("v4_bitisa", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))


def _gen_two_ptr_and_dst_arrays(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["palindrome_i64", "swap_pairs_i64", "running_xor", "running_min", "vec_axpy_i64", "array_min_i64"])
    eff_rw = ("no_syscall", "no_alloc", "leaf")
    eff_ro = ("pure", "no_alloc", "leaf")

    if kind == "palindrome_i64":
        fn = f"is_palindrome_i64_{idx}"
        contract = (
            "Return 1:bool if i64 array %a of length %n reads the same forwards and backwards "
            "(two-pointer loop from %lo=0 and %hi=%n-1), else 0:bool. Arrays with %n <= 1 are palindromes."
        )
        body = (
            "entry:\n"
            "  %triv: bool = le.i64 %n, 1:i64\n"
            "  br %triv, yes, init\n"
            "init:\n"
            "  %hi0: i64 = sub.i64 %n, 1:i64\n"
            "  br loop(0:i64, %hi0)\n"
            "loop(%lo: i64, %hi: i64):\n"
            "  %done: bool = ge.i64 %lo, %hi\n"
            "  br %done, yes, chk\n"
            "chk:\n"
            "  %olo: i64 = mul.i64 %lo, 8:i64\n"
            "  %ohi: i64 = mul.i64 %hi, 8:i64\n"
            "  %plo: ptr = ptradd.ptr %a, %olo\n"
            "  %phi: ptr = ptradd.ptr %a, %ohi\n"
            "  %vlo: i64 = load.i64 %plo\n"
            "  %vhi: i64 = load.i64 %phi\n"
            "  %same: bool = eq.i64 %vlo, %vhi\n"
            "  %lo2: i64 = add.i64 %lo, 1:i64\n"
            "  %hi2: i64 = sub.i64 %hi, 1:i64\n"
            "  br %same, loop(%lo2, %hi2), no\n"
            "yes:\n"
            "  ret 1:bool\n"
            "no:\n"
            "  ret 0:bool"
        )
        return SynthSpec("v4_twoptr", fn, [("%a", "ptr"), ("%n", "i64")], "bool", eff_ro, contract, body, _default_stub("bool"))

    if kind == "swap_pairs_i64":
        fn = f"swap_adj_pairs_{idx}"
        contract = (
            "In-place swap every adjacent pair (a[0], a[1]), (a[2], a[3]), ... in i64 array %a of length %n "
            "(leaving the last element untouched if %n is odd). Do nothing when %n < 2."
        )
        body = (
            "entry:\n"
            "  %lim: i64 = sub.i64 %n, 1:i64\n"
            "  %skip: bool = le.i64 %lim, 0:i64\n"
            "  br %skip, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %j: i64 = add.i64 %i, 1:i64\n"
            "  %oi: i64 = mul.i64 %i, 8:i64\n"
            "  %oj: i64 = mul.i64 %j, 8:i64\n"
            "  %pi: ptr = ptradd.ptr %a, %oi\n"
            "  %pj: ptr = ptradd.ptr %a, %oj\n"
            "  %vi: i64 = load.i64 %pi\n"
            "  %vj: i64 = load.i64 %pj\n"
            "  store.i64 %pi, %vj\n"
            "  store.i64 %pj, %vi\n"
            "  %i2: i64 = add.i64 %i, 2:i64\n"
            "  %more: bool = lt.i64 %i2, %lim\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("v4_twoptr", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff_rw, contract, body, _default_stub("void"))

    if kind == "running_xor":
        fn = f"running_xor_i64_{idx}"
        contract = (
            "Compute inclusive running XOR of %n i64 elements from %src into %dst: "
            "dst[0] = src[0], dst[i] = dst[i-1] ^ src[i]. Do nothing if %n <= 0."
        )
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %ps: ptr = ptradd.ptr %src, %off\n"
            "  %pd: ptr = ptradd.ptr %dst, %off\n"
            "  %v: i64 = load.i64 %ps\n"
            "  %acc2: i64 = xor.i64 %acc, %v\n"
            "  store.i64 %pd, %acc2\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %acc2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("v4_dstarr", fn, [("%src", "ptr"), ("%dst", "ptr"), ("%n", "i64")], "void", eff_rw, contract, body, _default_stub("void"))

    if kind == "running_min":
        fn = f"running_min_i64_{idx}"
        contract = (
            "Write the running signed minimum of %n i64 values from %src into %dst: "
            "dst[0] = src[0], dst[i] = min(dst[i-1], src[i]). Do nothing if %n <= 0."
        )
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, first\n"
            "first:\n"
            "  %v0: i64 = load.i64 %src\n"
            "  store.i64 %dst, %v0\n"
            "  %one: bool = le.i64 %n, 1:i64\n"
            "  br %one, done, loop(1:i64, %v0)\n"
            "loop(%i: i64, %cur: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %ps: ptr = ptradd.ptr %src, %off\n"
            "  %pd: ptr = ptradd.ptr %dst, %off\n"
            "  %v: i64 = load.i64 %ps\n"
            "  %lt: bool = lt.i64 %v, %cur\n"
            "  %best: i64 = select.i64 %lt, %v, %cur\n"
            "  store.i64 %pd, %best\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %best), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("v4_dstarr", fn, [("%src", "ptr"), ("%dst", "ptr"), ("%n", "i64")], "void", eff_rw, contract, body, _default_stub("void"))

    if kind == "vec_axpy_i64":
        fn = f"axpy_i64_{idx}"
        contract = "For 0 <= i < %n, store %k * x[i] + y[i] into out[i] (all 8-byte i64 arrays). No-op if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %px: ptr = ptradd.ptr %x, %off\n"
            "  %py: ptr = ptradd.ptr %y, %off\n"
            "  %po: ptr = ptradd.ptr %out, %off\n"
            "  %vx: i64 = load.i64 %px\n"
            "  %vy: i64 = load.i64 %py\n"
            "  %kx: i64 = mul.i64 %k, %vx\n"
            "  %res: i64 = add.i64 %kx, %vy\n"
            "  store.i64 %po, %res\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("v4_dstarr", fn, [("%k", "i64"), ("%x", "ptr"), ("%y", "ptr"), ("%out", "ptr"), ("%n", "i64")], "void", eff_rw, contract, body, _default_stub("void"))

    fn = f"array_min_i64_{idx}"
    contract = "Return the signed minimum element of i64 array %a of length %n (return 0:i64 if %n <= 0)."
    body = (
        "entry:\n"
        "  %empty: bool = le.i64 %n, 0:i64\n"
        "  br %empty, ret_zero, start\n"
        "ret_zero:\n"
        "  ret 0:i64\n"
        "start:\n"
        "  %v0: i64 = load.i64 %a\n"
        "  %one: bool = le.i64 %n, 1:i64\n"
        "  br %one, done(%v0), loop(1:i64, %v0)\n"
        "loop(%i: i64, %best: i64):\n"
        "  %off: i64 = mul.i64 %i, 8:i64\n"
        "  %p: ptr = ptradd.ptr %a, %off\n"
        "  %v: i64 = load.i64 %p\n"
        "  %smaller: bool = lt.i64 %v, %best\n"
        "  %best2: i64 = select.i64 %smaller, %v, %best\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %n\n"
        "  br %more, loop(%i2, %best2), done(%best2)\n"
        "done(%r: i64):\n"
        "  ret %r"
    )
    return SynthSpec("v4_dstarr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff_ro, contract, body, _default_stub("i64"))


def _gen_stdlib_caller(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "str_has_byte",
        "str_byte_span",
        "cstr_has_prefix",
        "cstr_lt",
        "str_slices_eq_nonempty",
        "mem_differs",
        "mem_clear_and_copy",
        "mem_count_two_halves",
    ])
    if kind == "str_has_byte":
        fn = f"slice_contains_byte_{idx}"
        contract = "Using `std/str.rig` (`str_find_byte(%p, %n, %byte)`), return 1:bool if %byte occurs in %p[0..%n), else 0:bool."
        body = (
            "entry:\n"
            "  %pos: i64 = call str_find_byte(%p, %n, %byte)\n"
            "  %found: bool = ge.i64 %pos, 0:i64\n"
            "  ret %found"
        )
        return SynthSpec("v4_stdlib", fn, [("%p", "ptr"), ("%n", "i64"), ("%byte", "i64")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"), imports=("std/str.rig",))

    if kind == "str_byte_span":
        fn = f"byte_span_len_{idx}"
        contract = (
            "Using `std/str.rig` (`str_find_byte` and `str_rfind_byte`), return (last_index - first_index) "
            "for %byte in %p[0..%n), or -1:i64 if %byte does not appear."
        )
        body = (
            "entry:\n"
            "  %first: i64 = call str_find_byte(%p, %n, %byte)\n"
            "  %miss: bool = lt.i64 %first, 0:i64\n"
            "  br %miss, none, hit\n"
            "hit:\n"
            "  %last: i64 = call str_rfind_byte(%p, %n, %byte)\n"
            "  %span: i64 = sub.i64 %last, %first\n"
            "  ret %span\n"
            "none:\n"
            "  ret -1:i64"
        )
        return SynthSpec("v4_stdlib", fn, [("%p", "ptr"), ("%n", "i64"), ("%byte", "i64")], "i64", ("pure", "no_alloc"), contract, body, _default_stub("i64"), imports=("std/str.rig",))

    if kind == "cstr_has_prefix":
        fn = f"cstr_has_prefix_{idx}"
        contract = (
            "Using `std/str.rig` (`str_len(%s)` and `str_starts_with(%s, %sn, %pre, %pn)`), "
            "return 1:bool if NUL-terminated string %s begins with the %pn bytes at %pre."
        )
        body = (
            "entry:\n"
            "  %sn: i64 = call str_len(%s)\n"
            "  %ok: bool = call str_starts_with(%s, %sn, %pre, %pn)\n"
            "  ret %ok"
        )
        return SynthSpec("v4_stdlib", fn, [("%s", "ptr"), ("%pre", "ptr"), ("%pn", "i64")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"), imports=("std/str.rig",))

    if kind == "cstr_lt":
        fn = f"cstr_is_less_{idx}"
        contract = "Using `std/str.rig` (`cstr_cmp(%a, %b)`), return 1:bool if C-string %a < %b lexicographically, else 0:bool."
        body = (
            "entry:\n"
            "  %d: i64 = call cstr_cmp(%a, %b)\n"
            "  %r: bool = lt.i64 %d, 0:i64\n"
            "  ret %r"
        )
        return SynthSpec("v4_stdlib", fn, [("%a", "ptr"), ("%b", "ptr")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"), imports=("std/str.rig",))

    if kind == "str_slices_eq_nonempty":
        fn = f"nonempty_str_eq_{idx}"
        contract = "Using `std/str.rig` (`str_eq`), return 1:bool if %an > 0 and slice (%a, %an) equals (%b, %bn), else 0:bool."
        body = (
            "entry:\n"
            "  %pos: bool = gt.i64 %an, 0:i64\n"
            "  br %pos, chk, no\n"
            "chk:\n"
            "  %eq: bool = call str_eq(%a, %an, %b, %bn)\n"
            "  ret %eq\n"
            "no:\n"
            "  ret 0:bool"
        )
        return SynthSpec("v4_stdlib", fn, [("%a", "ptr"), ("%an", "i64"), ("%b", "ptr"), ("%bn", "i64")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"), imports=("std/str.rig",))

    if kind == "mem_differs":
        fn = f"buf_differs_{idx}"
        contract = "Using `std/mem.rig` (`mem_eq(%a, %b, %n)`), return 1:bool if the %n bytes at %a and %b differ, else 0:bool."
        body = (
            "entry:\n"
            "  %same: bool = call mem_eq(%a, %b, %n)\n"
            "  %diff: bool = xor.bool %same, 1:bool\n"
            "  ret %diff"
        )
        return SynthSpec("v4_stdlib", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"), imports=("std/mem.rig",))

    if kind == "mem_clear_and_copy":
        fn = f"copy_padded_{idx}"
        contract = (
            "Using `std/mem.rig` (`mem_set` and `mem_copy`), fill %dst[0..%cap) with 0:i64 bytes, "
            "then copy min(%n, %cap) bytes from %src to %dst (skip copy if min <= 0)."
        )
        body = (
            "entry:\n"
            "  call mem_set(%dst, 0:i64, %cap)\n"
            "  %small: bool = lt.i64 %n, %cap\n"
            "  %m: i64 = select.i64 %small, %n, %cap\n"
            "  %pos: bool = gt.i64 %m, 0:i64\n"
            "  br %pos, docopy, done\n"
            "docopy:\n"
            "  call mem_copy(%dst, %src, %m)\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("v4_stdlib", fn, [("%dst", "ptr"), ("%cap", "i64"), ("%src", "ptr"), ("%n", "i64")], "void", ("no_syscall", "no_alloc"), contract, body, _default_stub("void"), imports=("std/mem.rig",))

    fn = f"count_byte_both_{idx}"
    contract = "Using `std/mem.rig` (`mem_count_byte`), return the total count of %byte across buffer (%a, %an) and buffer (%b, %bn)."
    body = (
        "entry:\n"
        "  %c1: i64 = call mem_count_byte(%a, %an, %byte)\n"
        "  %c2: i64 = call mem_count_byte(%b, %bn, %byte)\n"
        "  %tot: i64 = add.i64 %c1, %c2\n"
        "  ret %tot"
    )
    return SynthSpec("v4_stdlib", fn, [("%a", "ptr"), ("%an", "i64"), ("%b", "ptr"), ("%bn", "i64"), ("%byte", "i64")], "i64", ("pure", "no_alloc"), contract, body, _default_stub("i64"), imports=("std/mem.rig",))


def _gen_casts_and_f32(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["bool_sum3", "i32_widen_sum", "i64_to_i32_xor", "f32_smooth_clamp", "f32_dist2d", "f32_weighted_avg"])
    if kind == "bool_sum3":
        fn = f"count_true3_{idx}"
        contract = "Count how many of bool flags %a, %b, %c are true (0..3) as i64 using `zext.i64`."
        body = (
            "entry:\n"
            "  %ia: i64 = zext.i64 %a\n"
            "  %ib: i64 = zext.i64 %b\n"
            "  %ic: i64 = zext.i64 %c\n"
            "  %s1: i64 = add.i64 %ia, %ib\n"
            "  %s2: i64 = add.i64 %s1, %ic\n"
            "  ret %s2"
        )
        return SynthSpec("v4_cast", fn, [("%a", "bool"), ("%b", "bool"), ("%c", "bool")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "i32_widen_sum":
        fn = f"widen_add_i32_{idx}"
        contract = "Sign-extend i32 %a and %b to i64 using `sext.i64` and return their 64-bit sum."
        body = (
            "entry:\n"
            "  %sa: i64 = sext.i64 %a\n"
            "  %sb: i64 = sext.i64 %b\n"
            "  %r: i64 = add.i64 %sa, %sb\n"
            "  ret %r"
        )
        return SynthSpec("v4_cast", fn, [("%a", "i32"), ("%b", "i32")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "i64_to_i32_xor":
        fn = f"fold64_to_i32_{idx}"
        contract = "XOR the upper 32 bits and lower 32 bits of i64 %x into an i32 using `shr.i64` and `trunc.i32`."
        body = (
            "entry:\n"
            "  %hi: i64 = shr.i64 %x, 32:i64\n"
            "  %lo32: i32 = trunc.i32 %x\n"
            "  %hi32: i32 = trunc.i32 %hi\n"
            "  %r: i32 = xor.i32 %lo32, %hi32\n"
            "  ret %r"
        )
        return SynthSpec("v4_cast", fn, [("%x", "i64")], "i32", ("pure",), contract, body, _default_stub("i32"))

    if kind == "f32_smooth_clamp":
        fn = f"f32_clamp_sq_{idx}"
        contract = "Clamp f32 %x to [%lo, %hi] using `max.f32`/`min.f32` and return clamped * clamped."
        body = (
            "entry:\n"
            "  %a: f32 = max.f32 %x, %lo\n"
            "  %c: f32 = min.f32 %a, %hi\n"
            "  %r: f32 = mul.f32 %c, %c\n"
            "  ret %r"
        )
        return SynthSpec("v4_f32", fn, [("%x", "f32"), ("%lo", "f32"), ("%hi", "f32")], "f32", ("pure",), contract, body, _default_stub("f32"))

    if kind == "f32_dist2d":
        fn = f"hypot2d_f32_{idx}"
        contract = "Return sqrt((%x1 - %x0)^2 + (%y1 - %y0)^2) in f32 using `sub.f32`, `mul.f32`, `fma.f32`, and `sqrt.f32`."
        body = (
            "entry:\n"
            "  %dx: f32 = sub.f32 %x1, %x0\n"
            "  %dy: f32 = sub.f32 %y1, %y0\n"
            "  %dx2: f32 = mul.f32 %dx, %dx\n"
            "  %d2: f32 = fma.f32 %dy, %dy, %dx2\n"
            "  %r: f32 = sqrt.f32 %d2\n"
            "  ret %r"
        )
        return SynthSpec("v4_f32", fn, [("%x0", "f32"), ("%y0", "f32"), ("%x1", "f32"), ("%y1", "f32")], "f32", ("pure",), contract, body, _default_stub("f32"))

    fn = f"weighted_avg_f32_{idx}"
    contract = "Return (%a * %wa + %b * %wb) / (%wa + %wb) in f32 (caller guarantees %wa + %wb > 0)."
    body = (
        "entry:\n"
        "  %pa: f32 = mul.f32 %a, %wa\n"
        "  %num: f32 = fma.f32 %b, %wb, %pa\n"
        "  %den: f32 = add.f32 %wa, %wb\n"
        "  %r: f32 = div.f32 %num, %den\n"
        "  ret %r"
    )
    return SynthSpec("v4_f32", fn, [("%a", "f32"), ("%wa", "f32"), ("%b", "f32"), ("%wb", "f32")], "f32", ("pure",), contract, body, _default_stub("f32"))


def _corrupt_type_or_op(spec: SynthSpec, rng: random.Random) -> str | None:
    """Create authentic `type_mismatch`, `bad_op_type`, or missing-`%` compiler errors."""
    lines = spec.body.strip("\n").splitlines()
    mode = rng.choice(["drop_zext", "bad_min_i64", "drop_pct", "wrong_type_op"])
    if mode == "drop_zext":
        for i, ln in enumerate(lines):
            if " = zext.i64 %" in ln:
                # Replace `%inc: i64 = zext.i64 %ok` with broken `%inc: i64 = add.i64 %ok, 0:i64`
                lhs, rhs = ln.split(" = ", 1)
                src_v = rhs.split("zext.i64 ", 1)[1].strip()
                cp = list(lines)
                cp[i] = f"{lhs} = add.i64 {src_v}, 0:i64"
                return "\n".join(cp)
    elif mode == "bad_min_i64":
        for i, ln in enumerate(lines):
            if " = select.i64 " in ln and i > 0 and "lt.i64" in lines[i - 1]:
                # Corrupt valid `lt.i64 + select.i64` into invalid `min.i64`!
                parts = ln.split("select.i64 ", 1)[1].split(",")
                if len(parts) == 3:
                    lhs = ln.split(" = ", 1)[0]
                    cp = list(lines)
                    cp[i] = f"{lhs} = min.i64 {parts[1].strip()}, {parts[2].strip()}"
                    return "\n".join(cp)
    elif mode == "drop_pct":
        for i, ln in enumerate(lines):
            if ln.startswith("  %") and " = " in ln:
                cp = list(lines)
                cp[i] = "  " + ln.lstrip()[1:]
                return "\n".join(cp)
    elif mode == "wrong_type_op":
        for i, ln in enumerate(lines):
            if " = add.i64 " in ln:
                cp = list(lines)
                cp[i] = ln.replace("add.i64", "add.i32", 1)
                return "\n".join(cp)
            if " = add.f32 " in ln:
                cp = list(lines)
                cp[i] = ln.replace("add.f32", "add.i64", 1)
                return "\n".join(cp)
    return _corrupt_for_compiler_repair(spec, rng)


def main() -> int:
    rng = random.Random(4040)
    rigc_bin = default_rigc_bin()
    rigc_repo = rigc_bin.resolve().parent.parent
    prompt_version: PromptVersion = "nano"
    out_path = ROOT / "data" / "rig_sft_v4_complete.jsonl"

    base_path = ROOT / "data" / "_tmp_base_v4.jsonl"
    m_base = generate_verified_corpus(
        num_implement=1400,
        num_repair=450,
        num_semantic_repair=350,
        num_clarify=240,
        seed=202,
        prompt_version=prompt_version,
        out_path=base_path,
    )
    records = [json.loads(ln) for ln in base_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_path.unlink()

    extra_specs: list[SynthSpec] = []
    for i in range(450):
        spec, _ = _gen_random_i64_dag(rng, i)
        extra_specs.append(spec)
    for i in range(250):
        extra_specs.append(_gen_random_select_piecewise(rng, i))
    for i in range(550):
        extra_specs.append(_gen_random_loop_acc(rng, i))
    for i in range(250):
        extra_specs.append(_gen_simd_and_kernel(rng, i))
    for i in range(600):
        extra_specs.append(_gen_div_rem_and_bit_ops(rng, i))
    for i in range(500):
        extra_specs.append(_gen_two_ptr_and_dst_arrays(rng, i))
    for i in range(450):
        extra_specs.append(_gen_stdlib_caller(rng, i))
    for i in range(350):
        extra_specs.append(_gen_casts_and_f32(rng, i))

    verified_extra: list[SynthSpec] = []
    skipped = 0
    rep_extra = 0
    with tempfile.TemporaryDirectory(prefix="rigai_v4_") as tmp:
        tmp_dir = Path(tmp)
        bin_path = tmp_dir / "b"
        for idx, spec in enumerate(extra_specs):
            assert spec.fn_name not in FORBIDDEN_EVAL_NAMES, f"Leak: {spec.fn_name}"
            p = tmp_dir / f"{spec.fn_name}.rig"
            p.write_text(_build_file_text(spec, spec.body), encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, p)
            comp = compile_rig(rigc_bin, entry, bin_path, stack_guard=True)
            if not comp.ok:
                skipped += 1
                continue
            verified_extra.append(spec)
            ctx = _make_worker_context(spec, spec.stub_body, attempt=1)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            records.append(
                {
                    "id": f"v4_impl_{idx}",
                    "kind": "implement",
                    "family": spec.family,
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": f"```rig\n{spec.body.strip()}\n```"}],
                }
            )

        # Generate diverse compiler repairs including type_mismatch, bad_op_type, missing %
        for r_idx in range(1400):
            if rep_extra >= 750 or not verified_extra:
                break
            spec = rng.choice(verified_extra)
            broken = _corrupt_type_or_op(spec, rng) if (r_idx % 2 == 0) else _corrupt_for_compiler_repair(spec, rng)
            if not broken or broken == spec.body:
                continue
            p = tmp_dir / f"v4rep_{r_idx}.rig"
            p.write_text(_build_file_text(spec, broken), encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, p)
            comp = compile_rig(rigc_bin, entry, bin_path, stack_guard=True)
            if comp.ok or not comp.diagnostic:
                continue
            diag = comp.diagnostic
            fb = RepairFeedback(
                kind="compile_error",
                summary=f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}",
                diagnostic=diag,
                source_excerpt=comp.source_excerpt,
            )
            ctx = _make_worker_context(spec, broken, attempt=2, feedback=fb)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            records.append(
                {
                    "id": f"v4_rep_{rep_extra}",
                    "kind": "repair",
                    "family": f"v4_rep_{diag.get('err', 'err')}",
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": f"```rig\n{spec.body.strip()}\n```"}],
                }
            )
            rep_extra += 1

    mined = _mine_rigc_repair_examples(rigc_repo, rigc_bin, rng, prompt_version, max_examples=350)
    records.extend(mined)

    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    manifest = {
        "base_manifest": m_base,
        "extra_verified": len(verified_extra),
        "extra_skipped": skipped,
        "extra_repairs": rep_extra,
        "mined_rigc_repairs": len(mined),
        "total_records": len(records),
        "out_path": str(out_path),
    }
    (out_path.parent / "rig_sft_v4_complete_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
