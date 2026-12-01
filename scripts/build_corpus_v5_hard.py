#!/usr/bin/env python3
"""Corpus v5.2 Hard-Algorithm Combinatorial Synthesizer (`data/rig_sft_v5_hard.jsonl`).

Targets the 3 highest-leverage remaining intelligence frontiers revealed by Stage-1
Rai2-7B-v5 failure analysis (`cfg_loop`, `int_bit`, `mem_ptr` + `multi_std` + Upgrade-1
compile/semantic repairs), with:
  - 100% real `rigc --stack-guard` verification on every clean spec AND every compile-repair bug
  - Exact Upgrade-1 prefix-preserving SSA backward-slice repair formatting
  - Randomized block labels, SSA register names, and natural-language contract phrasings
  - Strict `FORBIDDEN_EVAL_NAMES_V3` anti-leakage assertion (0% overlap with dev_v3 or holdout_v3)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_corpus_v5_proc import (  # noqa: E402
    PROMPT_VERSION,
    _inject_compile_bug,
    _inject_semantic_bug,
    _make_ctx,
    _rec,
    _render_spec_file,
)
from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper  # noqa: E402
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, assert_no_eval_leakage  # noqa: E402
from rigai.protocol import RepairFeedback  # noqa: E402
from rigai.repair_slice import extract_ssa_backward_slice, file_line_to_body_line  # noqa: E402
from rigai.synth import SynthSpec, _default_stub  # noqa: E402

_LABEL_SETS = [
    ("hdr", "body", "exit", "alt"),
    ("loop", "step", "done", "skip"),
    ("chk", "iter", "fin", "else_b"),
    ("top", "work", "ret_b", "keep"),
]

_EFF_PURE = ("pure",)
_EFF_MEM = ("no_syscall", "no_alloc", "leaf")


def _L(rng: random.Random) -> tuple[str, str, str, str]:
    return rng.choice(_LABEL_SETS)


# ===========================================================================
# H1: Hard Bitwise, Width-Cast (i32/i64), Saturating & Order-Stat Algebra
# ===========================================================================

def _gen_h1_int_bit(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "rot_i32_mask", "rot_i64_mask", "sat_affine_i32", "sat_addsub_i32",
        "safe_avg_i64", "bit_extract_insert", "order3_stat", "pow2_round_check",
        "pack_unpack_u32", "bit_clear_set_toggle", "unsigned_div_ceil", "clz_ctz_width",
    ])
    fn = f"h5_ib_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    a, b, c = rng.choice([("%x", "%y", "%z"), ("%a", "%b", "%c"), ("%u", "%v", "%w")])

    if kind == "rot_i32_mask":
        dir_left = rng.choice([True, False])
        mask_amt = rng.choice([True, False])
        if dir_left:
            contract = (
                f"Rotate 32-bit integer {a} left by ({b} & 31) bits (treating {a} as unsigned 32-bit; "
                f"handle shift 0 cleanly using logical right shift `shr.i32` after masking)."
            )
            body = (
                f"entry:\n"
                f"  %k: i32 = and.i32 {b}, 31:i32\n"
                f"  %is0: bool = eq.i32 %k, 0:i32\n"
                f"  %rk: i32 = sub.i32 32:i32, %k\n"
                f"  %rk_m: i32 = and.i32 %rk, 31:i32\n"
                f"  %lo: i32 = shl.i32 {a}, %k\n"
                f"  %hi: i32 = shr.i32 {a}, %rk_m\n"
                f"  %rot: i32 = or.i32 %lo, %hi\n"
                f"  %res: i32 = select.i32 %is0, {a}, %rot\n"
                f"  ret %res"
            )
        else:
            contract = (
                f"Rotate 32-bit integer {a} right by ({b} & 31) bits (unsigned 32-bit rotation; "
                f"return {a} unchanged when ({b} & 31) == 0)."
            )
            body = (
                f"entry:\n"
                f"  %k: i32 = and.i32 {b}, 31:i32\n"
                f"  %is0: bool = eq.i32 %k, 0:i32\n"
                f"  %lk: i32 = sub.i32 32:i32, %k\n"
                f"  %lk_m: i32 = and.i32 %lk, 31:i32\n"
                f"  %lo: i32 = shr.i32 {a}, %k\n"
                f"  %hi: i32 = shl.i32 {a}, %lk_m\n"
                f"  %rot: i32 = or.i32 %lo, %hi\n"
                f"  %res: i32 = select.i32 %is0, {a}, %rot\n"
                f"  ret %res"
            )
        return SynthSpec("h5_int_bit", fn, [(a, "i32"), (b, "i32")], "i32", _EFF_PURE, contract, body, _default_stub("i32"))

    if kind == "rot_i64_mask":
        dir_left = rng.choice([True, False])
        sh1, sh2 = ("shl.i64", "shr.i64") if dir_left else ("shr.i64", "shl.i64")
        word = "left" if dir_left else "right"
        contract = (
            f"Rotate 64-bit value {a} {word} by ({b} & 63) bits using logical shift `shr.i64`, "
            f"returning {a} unchanged when ({b} & 63) == 0."
        )
        body = (
            f"entry:\n"
            f"  %k: i64 = and.i64 {b}, 63:i64\n"
            f"  %z: bool = eq.i64 %k, 0:i64\n"
            f"  %inv: i64 = sub.i64 64:i64, %k\n"
            f"  %inv_m: i64 = and.i64 %inv, 63:i64\n"
            f"  %p1: i64 = {sh1} {a}, %k\n"
            f"  %p2: i64 = {sh2} {a}, %inv_m\n"
            f"  %r: i64 = or.i64 %p1, %p2\n"
            f"  %out: i64 = select.i64 %z, {a}, %r\n"
            f"  ret %out"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "sat_affine_i32":
        scale = rng.choice([2, 3, 5, -2, -3, 7])
        bias = rng.choice([-100, -1, 0, 17, 1024])
        lo = rng.choice([-2147483648, -32768, -100000, 0])
        hi = rng.choice([2147483647, 32767, 100000, 65535])
        contract = (
            f"Compute {scale} * {a} + ({bias}) in widened 64-bit signed arithmetic and saturate "
            f"(clamp) to [{lo}, {hi}] before truncating back to `i32`."
        )
        body = (
            f"entry:\n"
            f"  %w: i64 = sext.i64 {a}\n"
            f"  %m: i64 = mul.i64 %w, {scale}:i64\n"
            f"  %s: i64 = add.i64 %m, {bias}:i64\n"
            f"  %lo_ok: bool = lt.i64 %s, {lo}:i64\n"
            f"  %c1: i64 = select.i64 %lo_ok, {lo}:i64, %s\n"
            f"  %hi_ok: bool = gt.i64 %c1, {hi}:i64\n"
            f"  %c2: i64 = select.i64 %hi_ok, {hi}:i64, %c1\n"
            f"  %out: i32 = trunc.i32 %c2\n"
            f"  ret %out"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i32")], "i32", _EFF_PURE, contract, body, _default_stub("i32"))

    if kind == "sat_addsub_i32":
        is_sub = rng.choice([True, False])
        op = "sub.i64" if is_sub else "add.i64"
        sym = "-" if is_sub else "+"
        contract = (
            f"Compute saturating signed 32-bit `{a} {sym} {b}`: widen both operands with `sext.i64`, "
            f"perform `{op}`, clamp to [-2147483648, 2147483647], and return `trunc.i32`."
        )
        body = (
            f"entry:\n"
            f"  %wa: i64 = sext.i64 {a}\n"
            f"  %wb: i64 = sext.i64 {b}\n"
            f"  %d: i64 = {op} %wa, %wb\n"
            f"  %too_lo: bool = lt.i64 %d, -2147483648:i64\n"
            f"  %t1: i64 = select.i64 %too_lo, -2147483648:i64, %d\n"
            f"  %too_hi: bool = gt.i64 %t1, 2147483647:i64\n"
            f"  %t2: i64 = select.i64 %too_hi, 2147483647:i64, %t1\n"
            f"  %out: i32 = trunc.i32 %t2\n"
            f"  ret %out"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i32"), (b, "i32")], "i32", _EFF_PURE, contract, body, _default_stub("i32"))

    if kind == "safe_avg_i64":
        ceil_mode = rng.choice([True, False])
        if not ceil_mode:
            contract = (
                f"Compute the overflow-free floor midpoint floor(({a} + {b}) / 2) for arbitrary signed `i64` values "
                f"using the bitwise identity `({a} & {b}) + (({a} ^ {b}) >> 1)` (arithmetic shift `sar.i64`)."
            )
            body = (
                f"entry:\n"
                f"  %both: i64 = and.i64 {a}, {b}\n"
                f"  %diff: i64 = xor.i64 {a}, {b}\n"
                f"  %half: i64 = sar.i64 %diff, 1:i64\n"
                f"  %out: i64 = add.i64 %both, %half\n"
                f"  ret %out"
            )
        else:
            contract = (
                f"Compute the overflow-free ceiling midpoint ceil(({a} + {b}) / 2) for arbitrary signed `i64` values "
                f"using `({a} | {b}) - (({a} ^ {b}) >> 1)` with arithmetic right shift `sar.i64`."
            )
            body = (
                f"entry:\n"
                f"  %any: i64 = or.i64 {a}, {b}\n"
                f"  %diff: i64 = xor.i64 {a}, {b}\n"
                f"  %half: i64 = sar.i64 %diff, 1:i64\n"
                f"  %out: i64 = sub.i64 %any, %half\n"
                f"  ret %out"
            )
        return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "bit_extract_insert":
        pos = rng.choice([4, 8, 12, 16, 20, 24, 32])
        width = rng.choice([4, 6, 8, 10, 12, 16])
        mask = (1 << width) - 1
        shifted_mask = mask << pos
        inv_mask = (~shifted_mask) & ((1 << 64) - 1)
        # Keep inv_mask as signed i64 literal
        inv_signed = inv_mask - (1 << 64) if inv_mask >= (1 << 63) else inv_mask
        contract = (
            f"Replace the {width}-bit field starting at bit {pos} inside {a} with the low {width} bits of {b}, "
            f"preserving all other bits of {a}."
        )
        body = (
            f"entry:\n"
            f"  %cleared: i64 = and.i64 {a}, {inv_signed}:i64\n"
            f"  %field: i64 = and.i64 {b}, {mask}:i64\n"
            f"  %placed: i64 = shl.i64 %field, {pos}:i64\n"
            f"  %out: i64 = or.i64 %cleared, %placed\n"
            f"  ret %out"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "order3_stat":
        stat = rng.choice(["middle", "min3", "max3", "range3"])
        if stat == "middle":
            contract = f"Return the middle (second-smallest / median) value of three signed `i64` inputs {a}, {b}, {c} using a branchless 3-element sorting network."
            body = (
                f"entry:\n"
                f"  %c1: bool = lt.i64 {a}, {b}\n"
                f"  %lo1: i64 = select.i64 %c1, {a}, {b}\n"
                f"  %hi1: i64 = select.i64 %c1, {b}, {a}\n"
                f"  %c2: bool = lt.i64 %hi1, {c}\n"
                f"  %hi2: i64 = select.i64 %c2, %hi1, {c}\n"
                f"  %c3: bool = gt.i64 %lo1, %hi2\n"
                f"  %mid: i64 = select.i64 %c3, %lo1, %hi2\n"
                f"  ret %mid"
            )
        elif stat == "min3":
            contract = f"Return the minimum of three signed `i64` values {a}, {b}, {c}."
            body = (
                f"entry:\n"
                f"  %c1: bool = lt.i64 {a}, {b}\n"
                f"  %m1: i64 = select.i64 %c1, {a}, {b}\n"
                f"  %c2: bool = lt.i64 %m1, {c}\n"
                f"  %m2: i64 = select.i64 %c2, %m1, {c}\n"
                f"  ret %m2"
            )
        elif stat == "max3":
            contract = f"Return the maximum of three signed `i64` values {a}, {b}, {c}."
            body = (
                f"entry:\n"
                f"  %c1: bool = gt.i64 {a}, {b}\n"
                f"  %m1: i64 = select.i64 %c1, {a}, {b}\n"
                f"  %c2: bool = gt.i64 %m1, {c}\n"
                f"  %m2: i64 = select.i64 %c2, %m1, {c}\n"
                f"  ret %m2"
            )
        else:
            contract = f"Return max({a}, {b}, {c}) - min({a}, {b}, {c}) for signed `i64` values."
            body = (
                f"entry:\n"
                f"  %lt1: bool = lt.i64 {a}, {b}\n"
                f"  %mn1: i64 = select.i64 %lt1, {a}, {b}\n"
                f"  %mx1: i64 = select.i64 %lt1, {b}, {a}\n"
                f"  %lt2: bool = lt.i64 %mn1, {c}\n"
                f"  %mn: i64 = select.i64 %lt2, %mn1, {c}\n"
                f"  %gt2: bool = gt.i64 %mx1, {c}\n"
                f"  %mx: i64 = select.i64 %gt2, %mx1, {c}\n"
                f"  %out: i64 = sub.i64 %mx, %mn\n"
                f"  ret %out"
            )
        return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64"), (c, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "pow2_round_check":
        sub = rng.choice(["is_mult_pow2", "ceil_mult_k", "floor_mult_k"])
        if sub == "is_mult_pow2":
            contract = f"Return true iff {a} is a multiple of power-of-two alignment {b} (assuming {b} > 0 is a power of two; check `({a} & ({b} - 1)) == 0`)."
            body = (
                f"entry:\n"
                f"  %m: i64 = sub.i64 {b}, 1:i64\n"
                f"  %r: i64 = and.i64 {a}, %m\n"
                f"  %ok: bool = eq.i64 %r, 0:i64\n"
                f"  ret %ok"
            )
            return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "bool", _EFF_PURE, contract, body, _default_stub("bool"))
        if sub == "ceil_mult_k":
            contract = f"Round non-negative {a} up to the nearest multiple of positive {b} (`(({a} + {b} - 1) / {b}) * {b}`; return 0 if {a} <= 0 or {b} <= 0)."
            body = (
                f"entry:\n"
                f"  %bad_a: bool = le.i64 {a}, 0:i64\n"
                f"  %bad_b: bool = le.i64 {b}, 0:i64\n"
                f"  %bad: bool = or.bool %bad_a, %bad_b\n"
                f"  br %bad, zero, calc\n"
                f"zero:\n"
                f"  ret 0:i64\n"
                f"calc:\n"
                f"  %bm1: i64 = sub.i64 {b}, 1:i64\n"
                f"  %num: i64 = add.i64 {a}, %bm1\n"
                f"  %q: i64 = div.i64 %num, {b}\n"
                f"  %out: i64 = mul.i64 %q, {b}\n"
                f"  ret %out"
            )
            return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))
        contract = f"Round non-negative {a} down to a multiple of positive {b} (`({a} / {b}) * {b}`; return 0 if {a} <= 0 or {b} <= 0)."
        body = (
            f"entry:\n"
            f"  %bad_a: bool = le.i64 {a}, 0:i64\n"
            f"  %bad_b: bool = le.i64 {b}, 0:i64\n"
            f"  %bad: bool = or.bool %bad_a, %bad_b\n"
            f"  br %bad, zero, calc\n"
            f"zero:\n"
            f"  ret 0:i64\n"
            f"calc:\n"
            f"  %q: i64 = div.i64 {a}, {b}\n"
            f"  %out: i64 = mul.i64 %q, {b}\n"
            f"  ret %out"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "pack_unpack_u32":
        sub = rng.choice(["pack", "hi_u32", "lo_u32", "swap_halves"])
        if sub == "pack":
            contract = f"Pack two 32-bit integers ({a} in upper 32 bits, {b} in lower 32 bits) into one `i64` using zero-extension `zext.i64` so sign bits in {b} never corrupt the high half."
            body = (
                f"entry:\n"
                f"  %hi64: i64 = zext.i64 {a}\n"
                f"  %lo64: i64 = zext.i64 {b}\n"
                f"  %sh: i64 = shl.i64 %hi64, 32:i64\n"
                f"  %out: i64 = or.i64 %sh, %lo64\n"
                f"  ret %out"
            )
            return SynthSpec("h5_int_bit", fn, [(a, "i32"), (b, "i32")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))
        if sub == "swap_halves":
            contract = f"Swap the upper 32 bits and lower 32 bits of 64-bit integer {a} using logical shift `shr.i64`."
            body = (
                f"entry:\n"
                f"  %hi: i64 = shr.i64 {a}, 32:i64\n"
                f"  %lo: i64 = shl.i64 {a}, 32:i64\n"
                f"  %out: i64 = or.i64 %hi, %lo\n"
                f"  ret %out"
            )
            return SynthSpec("h5_int_bit", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))
        contract = f"Extract the {'upper' if sub == 'hi_u32' else 'lower'} 32 bits of {a} as a zero-extended non-negative `i64`."
        body = (
            f"entry:\n  %out: i64 = shr.i64 {a}, 32:i64\n  ret %out"
            if sub == "hi_u32" else
            f"entry:\n  %out: i64 = and.i64 {a}, 4294967295:i64\n  ret %out"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "bit_clear_set_toggle":
        sub = rng.choice(["lowest_set", "clear_lowest", "trailing_mask", "is_single_bit"])
        if sub == "lowest_set":
            contract = f"Isolate the lowest set 1-bit of {a} (`{a} & -{a}`; returns 0 if {a} == 0)."
            body = f"entry:\n  %neg: i64 = sub.i64 0:i64, {a}\n  %out: i64 = and.i64 {a}, %neg\n  ret %out"
            return SynthSpec("h5_int_bit", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))
        if sub == "clear_lowest":
            contract = f"Clear the lowest set 1-bit of {a} (`{a} & ({a} - 1)`)."
            body = f"entry:\n  %m: i64 = sub.i64 {a}, 1:i64\n  %out: i64 = and.i64 {a}, %m\n  ret %out"
            return SynthSpec("h5_int_bit", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))
        if sub == "trailing_mask":
            contract = f"Create a mask of all trailing 0-bits of {a} (`(~{a}) & ({a} - 1)`; use `xor.i64 {a}, -1:i64` for bitwise NOT; for 0 returns -1)."
            body = (
                f"entry:\n  %inv: i64 = xor.i64 {a}, -1:i64\n  %m: i64 = sub.i64 {a}, 1:i64\n"
                f"  %out: i64 = and.i64 %inv, %m\n  ret %out"
            )
            return SynthSpec("h5_int_bit", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))
        contract = f"Return true iff {a} has exactly one bit set (`{a} != 0 && ({a} & ({a} - 1)) == 0`)."
        body = (
            f"entry:\n  %nz: bool = ne.i64 {a}, 0:i64\n  %m: i64 = sub.i64 {a}, 1:i64\n"
            f"  %cl: i64 = and.i64 {a}, %m\n  %z: bool = eq.i64 %cl, 0:i64\n  %ok: bool = and.bool %nz, %z\n  ret %ok"
        )
        return SynthSpec("h5_int_bit", fn, [(a, "i64")], "bool", _EFF_PURE, contract, body, _default_stub("bool"))

    if kind == "unsigned_div_ceil":
        contract = f"Return the unsigned maximum of two 64-bit bit-patterns {a} and {b} using unsigned comparison `ugt.i64`."
        body = f"entry:\n  %gt: bool = ugt.i64 {a}, {b}\n  %out: i64 = select.i64 %gt, {a}, {b}\n  ret %out"
        return SynthSpec("h5_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    # lzcnt/tzcnt/bswap: Rig's exact bit-count and byte-swap opcodes!
    sub = rng.choice(["bit_width", "highest_bit_idx", "trailing_ones_cnt", "bswap64_val"])
    if sub == "bit_width":
        contract = f"Return the number of bits needed to represent unsigned 64-bit value {a} (`0` if {a} == 0, else `64 - lzcnt.i64({a})`)."
        body = (
            f"entry:\n  %z: bool = eq.i64 {a}, 0:i64\n  %lz: i64 = lzcnt.i64 {a}\n"
            f"  %w: i64 = sub.i64 64:i64, %lz\n  %out: i64 = select.i64 %z, 0:i64, %w\n  ret %out"
        )
    elif sub == "highest_bit_idx":
        contract = f"Return the 0-based index of the most significant set bit of unsigned 64-bit value {a} (`63 - lzcnt.i64({a})`, or `-1` if {a} == 0)."
        body = (
            f"entry:\n  %z: bool = eq.i64 {a}, 0:i64\n  %lz: i64 = lzcnt.i64 {a}\n"
            f"  %idx: i64 = sub.i64 63:i64, %lz\n  %out: i64 = select.i64 %z, -1:i64, %idx\n  ret %out"
        )
    elif sub == "bswap64_val":
        contract = f"Reverse all 8 bytes of 64-bit integer {a} using `bswap.i64`."
        body = f"entry:\n  %out: i64 = bswap.i64 {a}\n  ret %out"
    else:
        contract = f"Return the count of trailing 1-bits in 64-bit integer {a} (`tzcnt.i64({a} ^ -1)`, returning 64 when {a} == -1)."
        body = (
            f"entry:\n  %inv: i64 = xor.i64 {a}, -1:i64\n  %all1: bool = eq.i64 %inv, 0:i64\n"
            f"  %tz: i64 = tzcnt.i64 %inv\n  %out: i64 = select.i64 %all1, 64:i64, %tz\n  ret %out"
        )
    return SynthSpec("h5_int_bit", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))


# ===========================================================================
# H2: Hard Multi-Block CFG Loops (Exact 0/1 Edge Guards, Base-B, Search, Mod)
# ===========================================================================

def _gen_h2_cfg_loop(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "base_b_digits", "base_b_reverse", "base_b_max_digit", "monotone_inv_search",
        "int_log_base_k", "iterative_pow_mod", "iterative_mul_mod", "divisor_count",
        "recurrence_3var", "bit_iter_gray_like", "collatz_like_steps", "smallest_factor_from",
    ])
    fn = f"h5_cfg_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    H, B, E, A = _L(rng)

    if kind == "base_b_digits":
        base = rng.choice([2, 3, 5, 7, 8, 10, 12, 16])
        mode = rng.choice(["count", "sum", "wsum"])
        if mode == "count":
            contract = f"Return the number of base-{base} digits of non-negative `i64` %n (for %n <= 0 return 1:i64; e.g. n=0->1, n=1->1, n={base}->2)."
            body = (
                f"entry:\n  %small: bool = lt.i64 %n, {base}:i64\n  br %small, {E}(1:i64), {H}(%n, 0:i64)\n"
                f"{H}(%v: i64, %c: i64):\n  %z: bool = le.i64 %v, 0:i64\n  br %z, {E}(%c), {B}(%v, %c)\n"
                f"{B}(%v2: i64, %c2: i64):\n  %q: i64 = div.i64 %v2, {base}:i64\n  %cn: i64 = add.i64 %c2, 1:i64\n  br {H}(%q, %cn)\n"
                f"{E}(%r: i64):\n  ret %r"
            )
        elif mode == "sum":
            contract = f"Return the sum of base-{base} digits of non-negative %n (return 0 if %n <= 0)."
            body = (
                f"entry:\n  %bad: bool = le.i64 %n, 0:i64\n  br %bad, {E}(0:i64), {H}(%n, 0:i64)\n"
                f"{H}(%v: i64, %s: i64):\n  %done: bool = le.i64 %v, 0:i64\n  br %done, {E}(%s), {B}(%v, %s)\n"
                f"{B}(%v2: i64, %s2: i64):\n  %d: i64 = rem.i64 %v2, {base}:i64\n  %q: i64 = div.i64 %v2, {base}:i64\n"
                f"  %sn: i64 = add.i64 %s2, %d\n  br {H}(%q, %sn)\n"
                f"{E}(%r: i64):\n  ret %r"
            )
        else:
            contract = f"Return the sum of squares of base-{base} digits of non-negative %n (return 0 if %n <= 0)."
            body = (
                f"entry:\n  %bad: bool = le.i64 %n, 0:i64\n  br %bad, {E}(0:i64), {H}(%n, 0:i64)\n"
                f"{H}(%v: i64, %s: i64):\n  %done: bool = le.i64 %v, 0:i64\n  br %done, {E}(%s), {B}(%v, %s)\n"
                f"{B}(%v2: i64, %s2: i64):\n  %d: i64 = rem.i64 %v2, {base}:i64\n  %q: i64 = div.i64 %v2, {base}:i64\n"
                f"  %d2: i64 = mul.i64 %d, %d\n  %sn: i64 = add.i64 %s2, %d2\n  br {H}(%q, %sn)\n"
                f"{E}(%r: i64):\n  ret %r"
            )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "base_b_reverse":
        base = rng.choice([2, 4, 8, 10, 16])
        contract = f"Reverse the base-{base} digits of non-negative %n (return 0 if %n <= 0)."
        body = (
            f"entry:\n  %bad: bool = le.i64 %n, 0:i64\n  br %bad, {E}(0:i64), {H}(%n, 0:i64)\n"
            f"{H}(%v: i64, %acc: i64):\n  %z: bool = le.i64 %v, 0:i64\n  br %z, {E}(%acc), {B}(%v, %acc)\n"
            f"{B}(%v2: i64, %a2: i64):\n  %d: i64 = rem.i64 %v2, {base}:i64\n  %q: i64 = div.i64 %v2, {base}:i64\n"
            f"  %m: i64 = mul.i64 %a2, {base}:i64\n  %an: i64 = add.i64 %m, %d\n  br {H}(%q, %an)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "base_b_max_digit":
        base = rng.choice([8, 10, 16])
        contract = f"Return the largest base-{base} digit of non-negative %n (return 0 if %n <= 0)."
        body = (
            f"entry:\n  %bad: bool = le.i64 %n, 0:i64\n  br %bad, {E}(0:i64), {H}(%n, 0:i64)\n"
            f"{H}(%v: i64, %mx: i64):\n  %z: bool = le.i64 %v, 0:i64\n  br %z, {E}(%mx), {B}(%v, %mx)\n"
            f"{B}(%v2: i64, %m2: i64):\n  %d: i64 = rem.i64 %v2, {base}:i64\n  %q: i64 = div.i64 %v2, {base}:i64\n"
            f"  %gt: bool = gt.i64 %d, %m2\n  %mn: i64 = select.i64 %gt, %d, %m2\n  br {H}(%q, %mn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "monotone_inv_search":
        c2 = rng.choice([1, 2, 3])
        c1 = rng.choice([0, 1, 2])
        contract = (
            f"Find the largest integer k >= 0 such that {c2}*k*k + {c1}*k <= %n "
            f"(return 0 if %n <= 0; check next candidate k+1 before advancing so edge cases n=0,1,2 are exact)."
        )
        body = (
            f"entry:\n  %bad: bool = le.i64 %n, 0:i64\n  br %bad, {E}(0:i64), {H}(0:i64)\n"
            f"{H}(%k: i64):\n  %kn: i64 = add.i64 %k, 1:i64\n  %k2: i64 = mul.i64 %kn, %kn\n"
            f"  %t2: i64 = mul.i64 %k2, {c2}:i64\n  %t1: i64 = mul.i64 %kn, {c1}:i64\n"
            f"  %val: i64 = add.i64 %t2, %t1\n  %ok: bool = le.i64 %val, %n\n  br %ok, {H}(%kn), {E}(%k)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "int_log_base_k":
        contract = (
            "Compute floor(log_%k(%n)) for %n >= 1 and %k >= 2 by dividing %n by %k while %n >= %k. "
            "Return 0 if %n < %k or %k < 2."
        )
        body = (
            f"entry:\n  %bad_k: bool = lt.i64 %k, 2:i64\n  %bad_n: bool = lt.i64 %n, %k\n"
            f"  %stop: bool = or.bool %bad_k, %bad_n\n  br %stop, {E}(0:i64), {H}(%n, 0:i64)\n"
            f"{H}(%v: i64, %e: i64):\n  %more: bool = ge.i64 %v, %k\n  br %more, {B}(%v, %e), {E}(%e)\n"
            f"{B}(%v2: i64, %e2: i64):\n  %q: i64 = div.i64 %v2, %k\n  %en: i64 = add.i64 %e2, 1:i64\n  br {H}(%q, %en)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64"), ("%k", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "iterative_pow_mod":
        contract = "Compute (%base ^ %exp) mod %mod using binary exponentiation for %exp >= 0 and %mod > 0 (return 0 if %mod <= 1)."
        body = (
            f"entry:\n  %triv: bool = le.i64 %mod, 1:i64\n  br %triv, {E}(0:i64), init\n"
            f"init:\n  %b0: i64 = rem.i64 %base, %mod\n  %neg: bool = lt.i64 %b0, 0:i64\n"
            f"  %b0_fix: i64 = add.i64 %b0, %mod\n  %b1: i64 = select.i64 %neg, %b0_fix, %b0\n"
            f"  br {H}(%b1, %exp, 1:i64)\n"
            f"{H}(%b: i64, %e: i64, %acc: i64):\n  %done: bool = le.i64 %e, 0:i64\n  br %done, {E}(%acc), {B}(%b, %e, %acc)\n"
            f"{B}(%b2: i64, %e2: i64, %a2: i64):\n  %odd_b: i64 = and.i64 %e2, 1:i64\n  %is_odd: bool = ne.i64 %odd_b, 0:i64\n"
            f"  %prod: i64 = mul.i64 %a2, %b2\n  %prod_m: i64 = rem.i64 %prod, %mod\n"
            f"  %an: i64 = select.i64 %is_odd, %prod_m, %a2\n"
            f"  %sq: i64 = mul.i64 %b2, %b2\n  %bn: i64 = rem.i64 %sq, %mod\n"
            f"  %en: i64 = shr.i64 %e2, 1:i64\n  br {H}(%bn, %en, %an)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%base", "i64"), ("%exp", "i64"), ("%mod", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "iterative_mul_mod":
        contract = "Compute (%a * %b) mod %m via Russian peasant doubling loop for %a >= 0, %b >= 0, %m > 1 (return 0 if %m <= 1)."
        body = (
            f"entry:\n  %triv: bool = le.i64 %m, 1:i64\n  br %triv, {E}(0:i64), {H}(%a, %b, 0:i64)\n"
            f"{H}(%x: i64, %y: i64, %acc: i64):\n  %done: bool = le.i64 %y, 0:i64\n  br %done, {E}(%acc), {B}(%x, %y, %acc)\n"
            f"{B}(%x2: i64, %y2: i64, %a2: i64):\n  %xm: i64 = rem.i64 %x2, %m\n"
            f"  %bit: i64 = and.i64 %y2, 1:i64\n  %odd: bool = ne.i64 %bit, 0:i64\n"
            f"  %s: i64 = add.i64 %a2, %xm\n  %sm: i64 = rem.i64 %s, %m\n"
            f"  %an: i64 = select.i64 %odd, %sm, %a2\n"
            f"  %x2m: i64 = add.i64 %xm, %xm\n  %xn: i64 = rem.i64 %x2m, %m\n"
            f"  %yn: i64 = shr.i64 %y2, 1:i64\n  br {H}(%xn, %yn, %an)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%a", "i64"), ("%b", "i64"), ("%m", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "divisor_count":
        want_sum = rng.choice([True, False])
        contract = (
            f"Return the {'sum' if want_sum else 'count'} of all positive divisors of %n (return 0 if %n <= 0)."
        )
        inc_line = "  %an: i64 = select.i64 %divides, %add_d, %a2\n" if want_sum else "  %an: i64 = select.i64 %divides, %inc_c, %a2\n"
        aux_line = "  %add_d: i64 = add.i64 %a2, %d2\n" if want_sum else "  %inc_c: i64 = add.i64 %a2, 1:i64\n"
        body = (
            f"entry:\n  %bad: bool = le.i64 %n, 0:i64\n  br %bad, {E}(0:i64), {H}(1:i64, 0:i64)\n"
            f"{H}(%d: i64, %acc: i64):\n  %done: bool = gt.i64 %d, %n\n  br %done, {E}(%acc), {B}(%d, %acc)\n"
            f"{B}(%d2: i64, %a2: i64):\n  %r: i64 = rem.i64 %n, %d2\n  %divides: bool = eq.i64 %r, 0:i64\n"
            f"{aux_line}{inc_line}  %dn: i64 = add.i64 %d2, 1:i64\n  br {H}(%dn, %an)\n"
            f"{E}(%res: i64):\n  ret %res"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "recurrence_3var":
        c1, c2 = rng.choice([(1, 1), (2, 1), (1, 2), (2, -1)])
        v0, v1 = rng.choice([(0, 1), (2, 1), (1, 3)])
        contract = (
            f"Compute the %n-th term of the linear recurrence a(0)={v0}, a(1)={v1}, "
            f"a(k) = {c1}*a(k-1) + ({c2})*a(k-2) for %n >= 0 (return {v0} if %n <= 0, {v1} if %n == 1)."
        )
        body = (
            f"entry:\n  %le0: bool = le.i64 %n, 0:i64\n  br %le0, {E}({v0}:i64), chk1\n"
            f"chk1:\n  %eq1: bool = eq.i64 %n, 1:i64\n  br %eq1, {E}({v1}:i64), {H}(2:i64, {v0}:i64, {v1}:i64)\n"
            f"{H}(%k: i64, %p2: i64, %p1: i64):\n  %t1: i64 = mul.i64 %p1, {c1}:i64\n"
            f"  %t2: i64 = mul.i64 %p2, {c2}:i64\n  %cur: i64 = add.i64 %t1, %t2\n"
            f"  %done: bool = ge.i64 %k, %n\n  %kn: i64 = add.i64 %k, 1:i64\n"
            f"  br %done, {E}(%cur), {H}(%kn, %p1, %cur)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "bit_iter_gray_like":
        contract = (
            "Compute the inverse prefix-XOR of 64-bit unsigned integer %g by iterating "
            "`acc ^= cur; cur >>= 1` (logical `shr.i64`) until `cur == 0`, returning `acc`."
        )
        body = (
            f"entry:\n  br {H}(%g, 0:i64)\n"
            f"{H}(%cur: i64, %acc: i64):\n  %z: bool = eq.i64 %cur, 0:i64\n  br %z, {E}(%acc), {B}(%cur, %acc)\n"
            f"{B}(%c2: i64, %a2: i64):\n  %an: i64 = xor.i64 %a2, %c2\n  %cn: i64 = shr.i64 %c2, 1:i64\n"
            f"  br {H}(%cn, %an)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%g", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    if kind == "collatz_like_steps":
        contract = (
            "Count steps to reduce positive %n to 1 where even %n -> %n / 2 and odd %n -> 3*%n + 1 "
            "(stop at %max_steps if reached; return 0 if %n <= 1 or %max_steps <= 0)."
        )
        body = (
            f"entry:\n  %b1: bool = le.i64 %n, 1:i64\n  %b2: bool = le.i64 %max_steps, 0:i64\n"
            f"  %bad: bool = or.bool %b1, %b2\n  br %bad, {E}(0:i64), {H}(%n, 0:i64)\n"
            f"{H}(%v: i64, %s: i64):\n  %ok1: bool = le.i64 %v, 1:i64\n  %ok2: bool = ge.i64 %s, %max_steps\n"
            f"  %stop: bool = or.bool %ok1, %ok2\n  br %stop, {E}(%s), {B}(%v, %s)\n"
            f"{B}(%v2: i64, %s2: i64):\n  %lsb: i64 = and.i64 %v2, 1:i64\n  %even: bool = eq.i64 %lsb, 0:i64\n"
            f"  %half: i64 = div.i64 %v2, 2:i64\n  %t3: i64 = mul.i64 %v2, 3:i64\n  %odd_v: i64 = add.i64 %t3, 1:i64\n"
            f"  %vn: i64 = select.i64 %even, %half, %odd_v\n  %sn: i64 = add.i64 %s2, 1:i64\n  br {H}(%vn, %sn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_cfg_loop", fn, [("%n", "i64"), ("%max_steps", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))

    # smallest_factor_from
    contract = "Return the smallest divisor d >= 2 of %n (testing d*d <= %n; return %n if prime, or 0 if %n < 2)."
    body = (
        f"entry:\n  %small: bool = lt.i64 %n, 2:i64\n  br %small, {E}(0:i64), {H}(2:i64)\n"
        f"{H}(%d: i64):\n  %d2: i64 = mul.i64 %d, %d\n  %over: bool = gt.i64 %d2, %n\n  br %over, {E}(%n), {B}(%d)\n"
        f"{B}(%dc: i64):\n  %remv: i64 = rem.i64 %n, %dc\n  %hit: bool = eq.i64 %remv, 0:i64\n"
        f"  %dn: i64 = add.i64 %dc, 1:i64\n  br %hit, {E}(%dc), {H}(%dn)\n"
        f"{E}(%r: i64):\n  ret %r"
    )
    return SynthSpec("h5_cfg_loop", fn, [("%n", "i64")], "i64", _EFF_PURE, contract, body, _default_stub("i64"))


# ===========================================================================
# H3: Hard Pointer / Multi-Buffer / Running-State / In-Place Memory Algorithms
# ===========================================================================

def _gen_h3_mem_ptr(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "running_max_sub", "adj_max_diff", "count_local_peaks", "filter_copy_gt",
        "two_ptr_palindrome", "inplace_swap_blocks", "longest_inc_run", "zip_dot_i32",
        "adj_sign_changes", "dedup_adj_i64",
    ])
    fn = f"h5_mem_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    H, B, E, A = _L(rng)

    if kind == "running_max_sub":
        contract = (
            "Compute the maximum contiguous subarray sum of %n `i64` elements at %a (Kadane's algorithm; "
            "return 0 if %n <= 0, and allow negative max if all elements are negative)."
        )
        body = (
            f"entry:\n  %empty: bool = le.i64 %n, 0:i64\n  br %empty, {E}(0:i64), init\n"
            f"init:\n  %v0: i64 = load.i64 %a\n  br {H}(1:i64, %v0, %v0)\n"
            f"{H}(%i: i64, %cur: i64, %best: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%best), {B}(%i, %cur, %best)\n"
            f"{B}(%ic: i64, %cc: i64, %bc: i64):\n  %off: i64 = mul.i64 %ic, 8:i64\n  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n  %ext: i64 = add.i64 %cc, %v\n  %gt_v: bool = gt.i64 %ext, %v\n"
            f"  %cn: i64 = select.i64 %gt_v, %ext, %v\n  %gt_b: bool = gt.i64 %cn, %bc\n"
            f"  %bn: i64 = select.i64 %gt_b, %cn, %bc\n  %in: i64 = add.i64 %ic, 1:i64\n  br {H}(%in, %cn, %bn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    if kind == "adj_max_diff":
        contract = "Return the maximum absolute difference max_{0<=i<n-1} |a[i+1] - a[i]| for %n `i64` elements at %a (return 0 if %n < 2)."
        body = (
            f"entry:\n  %small: bool = lt.i64 %n, 2:i64\n  br %small, {E}(0:i64), init\n"
            f"init:\n  %p0: i64 = load.i64 %a\n  br {H}(1:i64, %p0, 0:i64)\n"
            f"{H}(%i: i64, %prev: i64, %mx: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%mx), {B}(%i, %prev, %mx)\n"
            f"{B}(%ic: i64, %pv: i64, %mc: i64):\n  %off: i64 = mul.i64 %ic, 8:i64\n  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n  %d: i64 = sub.i64 %v, %pv\n  %neg: bool = lt.i64 %d, 0:i64\n"
            f"  %nd: i64 = sub.i64 0:i64, %d\n  %ad: i64 = select.i64 %neg, %nd, %d\n"
            f"  %gt: bool = gt.i64 %ad, %mc\n  %mn: i64 = select.i64 %gt, %ad, %mc\n"
            f"  %in: i64 = add.i64 %ic, 1:i64\n  br {H}(%in, %v, %mn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    if kind == "count_local_peaks":
        contract = "Count strict interior local peaks (1 <= i <= %n - 2 where a[i] > a[i-1] and a[i] > a[i+1]) in `i64` array %a (return 0 if %n < 3)."
        body = (
            f"entry:\n  %small: bool = lt.i64 %n, 3:i64\n  br %small, {E}(0:i64), init\n"
            f"init:\n  %lim: i64 = sub.i64 %n, 1:i64\n  br {H}(1:i64, 0:i64)\n"
            f"{H}(%i: i64, %c: i64):\n  %done: bool = ge.i64 %i, %lim\n  br %done, {E}(%c), {B}(%i, %c)\n"
            f"{B}(%ic: i64, %cc: i64):\n  %im1: i64 = sub.i64 %ic, 1:i64\n  %ip1: i64 = add.i64 %ic, 1:i64\n"
            f"  %o0: i64 = mul.i64 %im1, 8:i64\n  %o1: i64 = mul.i64 %ic, 8:i64\n  %o2: i64 = mul.i64 %ip1, 8:i64\n"
            f"  %p0: ptr = ptradd.ptr %a, %o0\n  %p1: ptr = ptradd.ptr %a, %o1\n  %p2: ptr = ptradd.ptr %a, %o2\n"
            f"  %v0: i64 = load.i64 %p0\n  %v1: i64 = load.i64 %p1\n  %v2: i64 = load.i64 %p2\n"
            f"  %g1: bool = gt.i64 %v1, %v0\n  %g2: bool = gt.i64 %v1, %v2\n  %pk: bool = and.bool %g1, %g2\n"
            f"  %inc: i64 = zext.i64 %pk\n  %cn: i64 = add.i64 %cc, %inc\n  br {H}(%ip1, %cn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    if kind == "filter_copy_gt":
        contract = "Copy every `i64` element in %src[0..%n) strictly greater than %thr into %dst in order and return the number of copied elements."
        body = (
            f"entry:\n  %empty: bool = le.i64 %n, 0:i64\n  br %empty, {E}(0:i64), {H}(0:i64, 0:i64)\n"
            f"{H}(%i: i64, %out_n: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%out_n), {B}(%i, %out_n)\n"
            f"{B}(%ic: i64, %on: i64):\n  %off: i64 = mul.i64 %ic, 8:i64\n  %ps: ptr = ptradd.ptr %src, %off\n"
            f"  %v: i64 = load.i64 %ps\n  %keep: bool = gt.i64 %v, %thr\n  %in: i64 = add.i64 %ic, 1:i64\n"
            f"  br %keep, write_b(%in, %on, %v), {H}(%in, %on)\n"
            f"write_b(%in2: i64, %on2: i64, %val: i64):\n  %doff: i64 = mul.i64 %on2, 8:i64\n  %pd: ptr = ptradd.ptr %dst, %doff\n"
            f"  store.i64 %pd, %val\n  %on3: i64 = add.i64 %on2, 1:i64\n  br {H}(%in2, %on3)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%src", "ptr"), ("%dst", "ptr"), ("%n", "i64"), ("%thr", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    if kind == "two_ptr_palindrome":
        contract = "Return true iff the %n `i64` elements at %a read the same forward and backward (empty or length-1 arrays are palindromes)."
        body = (
            f"entry:\n  %r0: i64 = sub.i64 %n, 1:i64\n  br {H}(0:i64, %r0)\n"
            f"{H}(%lo: i64, %hi: i64):\n  %done: bool = ge.i64 %lo, %hi\n  br %done, {E}(1:bool), {B}(%lo, %hi)\n"
            f"{B}(%l2: i64, %h2: i64):\n  %ol: i64 = mul.i64 %l2, 8:i64\n  %oh: i64 = mul.i64 %h2, 8:i64\n"
            f"  %pl: ptr = ptradd.ptr %a, %ol\n  %ph: ptr = ptradd.ptr %a, %oh\n"
            f"  %vl: i64 = load.i64 %pl\n  %vh: i64 = load.i64 %ph\n  %eq: bool = eq.i64 %vl, %vh\n"
            f"  %ln: i64 = add.i64 %l2, 1:i64\n  %hn: i64 = sub.i64 %h2, 1:i64\n"
            f"  br %eq, {H}(%ln, %hn), {E}(0:bool)\n"
            f"{E}(%res: bool):\n  ret %res"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "bool", _EFF_MEM, contract, body, _default_stub("bool"))

    if kind == "inplace_swap_blocks":
        contract = "Swap elements a[i] and a[i + half] for 0 <= i < (%n / 2) in place on `i64` array %a (no-op if %n < 2)."
        body = (
            f"entry:\n  %half: i64 = div.i64 %n, 2:i64\n  %bad: bool = le.i64 %half, 0:i64\n  br %bad, {E}, {H}(0:i64)\n"
            f"{H}(%i: i64):\n  %done: bool = ge.i64 %i, %half\n  br %done, {E}, {B}(%i)\n"
            f"{B}(%ic: i64):\n  %j: i64 = add.i64 %ic, %half\n"
            f"  %oi: i64 = mul.i64 %ic, 8:i64\n  %oj: i64 = mul.i64 %j, 8:i64\n"
            f"  %pi: ptr = ptradd.ptr %a, %oi\n  %pj: ptr = ptradd.ptr %a, %oj\n"
            f"  %vi: i64 = load.i64 %pi\n  %vj: i64 = load.i64 %pj\n"
            f"  store.i64 %pi, %vj\n  store.i64 %pj, %vi\n"
            f"  %in: i64 = add.i64 %ic, 1:i64\n  br {H}(%in)\n"
            f"{E}:\n  ret"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "void", _EFF_MEM, contract, body, _default_stub("void"))

    if kind == "longest_inc_run":
        contract = "Return the length of the longest strictly increasing contiguous subarray in %n `i64` elements at %a (0 if %n <= 0, 1 if %n == 1)."
        body = (
            f"entry:\n  %empty: bool = le.i64 %n, 0:i64\n  br %empty, {E}(0:i64), init\n"
            f"init:\n  %v0: i64 = load.i64 %a\n  br {H}(1:i64, %v0, 1:i64, 1:i64)\n"
            f"{H}(%i: i64, %prev: i64, %run: i64, %best: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%best), {B}(%i, %prev, %run, %best)\n"
            f"{B}(%ic: i64, %pv: i64, %rc: i64, %bc: i64):\n  %off: i64 = mul.i64 %ic, 8:i64\n  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n  %inc: bool = gt.i64 %v, %pv\n  %r1: i64 = add.i64 %rc, 1:i64\n"
            f"  %rn: i64 = select.i64 %inc, %r1, 1:i64\n  %gt: bool = gt.i64 %rn, %bc\n"
            f"  %bn: i64 = select.i64 %gt, %rn, %bc\n  %in: i64 = add.i64 %ic, 1:i64\n  br {H}(%in, %v, %rn, %bn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    if kind == "zip_dot_i32":
        contract = "Compute the widened 64-bit dot product sum_{i=0..%n-1} sext(a[i]) * sext(b[i]) of two `i32` arrays (4-byte stride; 0 if %n <= 0)."
        body = (
            f"entry:\n  %empty: bool = le.i64 %n, 0:i64\n  br %empty, {E}(0:i64), {H}(0:i64, 0:i64)\n"
            f"{H}(%i: i64, %acc: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%acc), {B}(%i, %acc)\n"
            f"{B}(%ic: i64, %ac: i64):\n  %off: i64 = mul.i64 %ic, 4:i64\n"
            f"  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n"
            f"  %va: i32 = load.i32 %pa\n  %vb: i32 = load.i32 %pb\n"
            f"  %wa: i64 = sext.i64 %va\n  %wb: i64 = sext.i64 %vb\n"
            f"  %pr: i64 = mul.i64 %wa, %wb\n  %an: i64 = add.i64 %ac, %pr\n"
            f"  %in: i64 = add.i64 %ic, 1:i64\n  br {H}(%in, %an)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    if kind == "adj_sign_changes":
        contract = "Count adjacent pairs (a[i-1], a[i]) in `i64` array %a (length %n) with opposite strict signs (one > 0 and one < 0; 0 if %n < 2)."
        body = (
            f"entry:\n  %small: bool = lt.i64 %n, 2:i64\n  br %small, {E}(0:i64), init\n"
            f"init:\n  %v0: i64 = load.i64 %a\n  br {H}(1:i64, %v0, 0:i64)\n"
            f"{H}(%i: i64, %prev: i64, %c: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%c), {B}(%i, %prev, %c)\n"
            f"{B}(%ic: i64, %pv: i64, %cc: i64):\n  %off: i64 = mul.i64 %ic, 8:i64\n  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n  %p_pos: bool = gt.i64 %pv, 0:i64\n  %p_neg: bool = lt.i64 %pv, 0:i64\n"
            f"  %v_pos: bool = gt.i64 %v, 0:i64\n  %v_neg: bool = lt.i64 %v, 0:i64\n"
            f"  %c1: bool = and.bool %p_pos, %v_neg\n  %c2: bool = and.bool %p_neg, %v_pos\n"
            f"  %chg: bool = or.bool %c1, %c2\n  %inc: i64 = zext.i64 %chg\n"
            f"  %cn: i64 = add.i64 %cc, %inc\n  %in: i64 = add.i64 %ic, 1:i64\n  br {H}(%in, %v, %cn)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec("h5_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))

    # dedup_adj_i64
    contract = "Copy %src[0..%n) into %dst collapsing consecutive duplicate `i64` values, and return the output length (0 if %n <= 0)."
    body = (
        f"entry:\n  %empty: bool = le.i64 %n, 0:i64\n  br %empty, {E}(0:i64), init\n"
        f"init:\n  %v0: i64 = load.i64 %src\n  store.i64 %dst, %v0\n  br {H}(1:i64, 1:i64, %v0)\n"
        f"{H}(%i: i64, %w: i64, %last: i64):\n  %done: bool = ge.i64 %i, %n\n  br %done, {E}(%w), {B}(%i, %w, %last)\n"
        f"{B}(%ic: i64, %wc: i64, %lc: i64):\n  %off: i64 = mul.i64 %ic, 8:i64\n  %ps: ptr = ptradd.ptr %src, %off\n"
        f"  %v: i64 = load.i64 %ps\n  %diff: bool = ne.i64 %v, %lc\n  %in: i64 = add.i64 %ic, 1:i64\n"
        f"  br %diff, emit(%in, %wc, %v), {H}(%in, %wc, %lc)\n"
        f"emit(%in2: i64, %w2: i64, %val: i64):\n  %doff: i64 = mul.i64 %w2, 8:i64\n  %pd: ptr = ptradd.ptr %dst, %doff\n"
        f"  store.i64 %pd, %val\n  %w3: i64 = add.i64 %w2, 1:i64\n  br {H}(%in2, %w3, %val)\n"
        f"{E}(%r: i64):\n  ret %r"
    )
    return SynthSpec("h5_mem_ptr", fn, [("%src", "ptr"), ("%dst", "ptr"), ("%n", "i64")], "i64", _EFF_MEM, contract, body, _default_stub("i64"))


# ===========================================================================
# H4: Hard Float Piecewise Math & Multi-Function / std/ Compositions
# ===========================================================================

def _gen_h4_float_std(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["smoothstep_f32", "seg_dist_f32", "remap_clamp_f32", "std_suffix_match", "std_hex_byte", "helper_loop_call"])
    fn = f"h5_fs_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    H, B, E, A = _L(rng)

    if kind == "smoothstep_f32":
        quintic = rng.choice([True, False])
        if not quintic:
            contract = "Compute cubic smoothstep on clamped t = clamp(%x, 0.0, 1.0): `t * t * (3.0 - 2.0 * t)` in `f32`."
            body = (
                "entry:\n"
                "  %c0: f32 = max.f32 %x, 0.0:f32\n"
                "  %t: f32 = min.f32 %c0, 1.0:f32\n"
                "  %t2: f32 = mul.f32 %t, %t\n"
                "  %m2: f32 = mul.f32 2.0:f32, %t\n"
                "  %s: f32 = sub.f32 3.0:f32, %m2\n"
                "  %out: f32 = mul.f32 %t2, %s\n"
                "  ret %out"
            )
        else:
            contract = "Compute quintic smootherstep on clamped t = clamp(%x, 0.0, 1.0): `t^3 * (t * (6*t - 15) + 10)` in `f32`."
            body = (
                "entry:\n"
                "  %c0: f32 = max.f32 %x, 0.0:f32\n"
                "  %t: f32 = min.f32 %c0, 1.0:f32\n"
                "  %t2: f32 = mul.f32 %t, %t\n"
                "  %t3: f32 = mul.f32 %t2, %t\n"
                "  %p1: f32 = fma.f32 6.0:f32, %t, -15.0:f32\n"
                "  %p2: f32 = fma.f32 %t, %p1, 10.0:f32\n"
                "  %out: f32 = mul.f32 %t3, %p2\n"
                "  ret %out"
            )
        return SynthSpec("h5_float_std", fn, [("%x", "f32")], "f32", _EFF_PURE, contract, body, _default_stub("f32"))

    if kind == "seg_dist_f32":
        contract = "Return the distance from scalar `f32` point %x to the closed interval [%a, %b] (assuming %a <= %b; 0.0 if inside, else distance to nearest endpoint)."
        body = (
            "entry:\n"
            "  %c0: f32 = max.f32 %x, %a\n"
            "  %cl: f32 = min.f32 %c0, %b\n"
            "  %d: f32 = sub.f32 %x, %cl\n"
            "  %out: f32 = abs.f32 %d\n"
            "  ret %out"
        )
        return SynthSpec("h5_float_std", fn, [("%x", "f32"), ("%a", "f32"), ("%b", "f32")], "f32", _EFF_PURE, contract, body, _default_stub("f32"))

    if kind == "remap_clamp_f32":
        contract = "Linearly remap %x from [%in_lo, %in_hi] into [%out_lo, %out_hi] with clamping to [0,1] on t (return %out_lo if %in_hi <= %in_lo)."
        body = (
            f"entry:\n  %span: f32 = sub.f32 %in_hi, %in_lo\n  %bad: bool = le.f32 %span, 0.0:f32\n"
            f"  br %bad, {E}(%out_lo), calc\n"
            f"calc:\n  %num: f32 = sub.f32 %x, %in_lo\n  %raw: f32 = div.f32 %num, %span\n"
            f"  %t0: f32 = max.f32 %raw, 0.0:f32\n  %t: f32 = min.f32 %t0, 1.0:f32\n"
            f"  %ospan: f32 = sub.f32 %out_hi, %out_lo\n  %res: f32 = fma.f32 %t, %ospan, %out_lo\n  br {E}(%res)\n"
            f"{E}(%r: f32):\n  ret %r"
        )
        return SynthSpec(
            "h5_float_std", fn,
            [("%x", "f32"), ("%in_lo", "f32"), ("%in_hi", "f32"), ("%out_lo", "f32"), ("%out_hi", "f32")],
            "f32", _EFF_PURE, contract, body, _default_stub("f32"),
        )

    if kind == "std_suffix_match":
        contract = (
            "Return true iff byte slice (%s, %slen) ends with byte slice (%suf, %suflen). "
            "Use `ptradd.ptr` + `mem_eq` from `std/mem.rig` (return false if %suflen > %slen or negative lengths)."
        )
        body = (
            f"entry:\n  %neg_s: bool = lt.i64 %slen, 0:i64\n  %neg_p: bool = lt.i64 %suflen, 0:i64\n"
            f"  %too_big: bool = gt.i64 %suflen, %slen\n  %b1: bool = or.bool %neg_s, %neg_p\n"
            f"  %bad: bool = or.bool %b1, %too_big\n  br %bad, {E}(0:bool), check\n"
            f"check:\n  %off: i64 = sub.i64 %slen, %suflen\n  %tail: ptr = ptradd.ptr %s, %off\n"
            f"  %ok: bool = call mem_eq(%tail, %suf, %suflen)\n  br {E}(%ok)\n"
            f"{E}(%r: bool):\n  ret %r"
        )
        return SynthSpec(
            "h5_float_std", fn,
            [("%s", "ptr"), ("%slen", "i64"), ("%suf", "ptr"), ("%suflen", "i64")],
            "bool", ("no_syscall", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/mem.rig",),
            helper_signatures=("fn mem_eq(%a: ptr, %b: ptr, %n: i64) -> bool",),
        )

    if kind == "std_hex_byte":
        contract = (
            "Parse two ASCII hex bytes at %p[0] and %p[1] into a value in [0..255] using local helper "
            "`hex_nibble(%b: i64) -> i64` (returns -1 if either nibble is invalid)."
        )
        helper_src = (
            "fn hex_nibble(%b: i64) -> i64\n  effects [pure]\n{\n"
            "entry:\n  %d0: bool = ge.i64 %b, 48:i64\n  %d1: bool = le.i64 %b, 57:i64\n  %is_d: bool = and.bool %d0, %d1\n"
            "  br %is_d, dig, chk_lo\n"
            "dig:\n  %vd: i64 = sub.i64 %b, 48:i64\n  ret %vd\n"
            "chk_lo:\n  %l0: bool = ge.i64 %b, 97:i64\n  %l1: bool = le.i64 %b, 102:i64\n  %is_l: bool = and.bool %l0, %l1\n"
            "  br %is_l, lo_b, chk_hi\n"
            "lo_b:\n  %vl: i64 = sub.i64 %b, 87:i64\n  ret %vl\n"
            "chk_hi:\n  %h0: bool = ge.i64 %b, 65:i64\n  %h1: bool = le.i64 %b, 70:i64\n  %is_h: bool = and.bool %h0, %h1\n"
            "  br %is_h, hi_b, inv\n"
            "hi_b:\n  %vh: i64 = sub.i64 %b, 55:i64\n  ret %vh\n"
            "inv:\n  ret -1:i64\n}\n"
        )
        body = (
            f"entry:\n  %b0: i64 = load8.i64 %p\n  %p1: ptr = ptradd.ptr %p, 1:i64\n  %b1: i64 = load8.i64 %p1\n"
            f"  %hi: i64 = call hex_nibble(%b0)\n  %lo: i64 = call hex_nibble(%b1)\n"
            f"  %bad1: bool = lt.i64 %hi, 0:i64\n  %bad2: bool = lt.i64 %lo, 0:i64\n"
            f"  %bad: bool = or.bool %bad1, %bad2\n  br %bad, {E}(-1:i64), ok_b\n"
            f"ok_b:\n  %hi16: i64 = shl.i64 %hi, 4:i64\n  %v: i64 = or.i64 %hi16, %lo\n  br {E}(%v)\n"
            f"{E}(%r: i64):\n  ret %r"
        )
        return SynthSpec(
            "h5_float_std", fn, [("%p", "ptr")], "i64", ("no_syscall", "no_alloc"), contract, body, _default_stub("i64"),
            neighbor_source=helper_src,
            helper_signatures=("fn hex_nibble(%b: i64) -> i64",),
        )

    # helper_loop_call: call local helper gcd inside lcm or array-map!
    helper_src = (
        "fn helper_gcd(%a: i64, %b: i64) -> i64\n  effects [pure]\n{\n"
        "entry:\n  %na: bool = lt.i64 %a, 0:i64\n  %a1: i64 = sub.i64 0:i64, %a\n  %ax: i64 = select.i64 %na, %a1, %a\n"
        "  %nb: bool = lt.i64 %b, 0:i64\n  %b1: i64 = sub.i64 0:i64, %b\n  %bx: i64 = select.i64 %nb, %b1, %b\n"
        "  br loop(%ax, %bx)\n"
        "loop(%x: i64, %y: i64):\n  %z: bool = eq.i64 %y, 0:i64\n  br %z, done(%x), step(%x, %y)\n"
        "step(%x2: i64, %y2: i64):\n  %r: i64 = rem.i64 %x2, %y2\n  br loop(%y2, %r)\n"
        "done(%res: i64):\n  ret %res\n}\n"
    )
    contract = "Compute lcm(%a, %b) >= 0 using local helper `helper_gcd(%a, %b)` via `(|%a| / gcd) * |%b|` (return 0 if %a == 0 or %b == 0)."
    body = (
        f"entry:\n  %za: bool = eq.i64 %a, 0:i64\n  %zb: bool = eq.i64 %b, 0:i64\n"
        f"  %z: bool = or.bool %za, %zb\n  br %z, {E}(0:i64), calc\n"
        f"calc:\n  %na: bool = lt.i64 %a, 0:i64\n  %ma: i64 = sub.i64 0:i64, %a\n  %aa: i64 = select.i64 %na, %ma, %a\n"
        f"  %nb: bool = lt.i64 %b, 0:i64\n  %mb: i64 = sub.i64 0:i64, %b\n  %bb: i64 = select.i64 %nb, %mb, %b\n"
        f"  %g: i64 = call helper_gcd(%aa, %bb)\n  %q: i64 = div.i64 %aa, %g\n  %out: i64 = mul.i64 %q, %bb\n  br {E}(%out)\n"
        f"{E}(%r: i64):\n  ret %r"
    )
    return SynthSpec(
        "h5_float_std", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"),
        neighbor_source=helper_src,
        helper_signatures=("fn helper_gcd(%a: i64, %b: i64) -> i64",),
    )


def _verify_and_emit_chunk(specs: list[SynthSpec], rigc_bin_str: str, seed: int) -> list[dict[str, Any]]:
    rigc_bin = Path(rigc_bin_str)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rigai_h5_") as tmp:
        tmp_dir = Path(tmp)
        for sp in specs:
            # 1. Verify clean spec with real rigc --stack-guard!
            full_src = _render_spec_file(sp, sp.body)
            fpath = tmp_dir / f"{sp.fn_name}.rig"
            fpath.write_text(full_src, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, fpath)
            comp = compile_rig(rigc_bin, entry, tmp_dir / f"{sp.fn_name}.bin", stack_guard=True, timeout_s=5.0)
            if not comp.ok:
                print(f"[SKIP_COMPILE_FAIL] {sp.fn_name}: {comp.diagnostic or comp.stderr[:120]}", flush=True)
                continue
            # Emit clean Attempt-1 implementation record
            ctx1 = _make_ctx(sp, sp.stub_body, attempt=1)
            out.append(_rec(sp, ctx1, f"```rig\n{sp.body}\n```", "implement"))

            # 2. Emit Upgrade-1 compile-error repair (50% of specs!)
            if rng.random() < 0.50:
                cb = _inject_compile_bug(sp.body, sp, rng)
                if cb and cb[0] != sp.body:
                    buggy = cb[0]
                    bsrc = _render_spec_file(sp, buggy)
                    bfpath = tmp_dir / f"{sp.fn_name}_b.rig"
                    bfpath.write_text(bsrc, encoding="utf-8")
                    bentry = ensure_entry_wrapper(tmp_dir, bfpath)
                    bcomp = compile_rig(rigc_bin, bentry, tmp_dir / f"{sp.fn_name}_b.bin", stack_guard=True, timeout_s=5.0)
                    if not bcomp.ok and bcomp.diagnostic:
                        bl = file_line_to_body_line(bsrc, sp.fn_name, bcomp.diagnostic.get("line"))
                        eslice = extract_ssa_backward_slice(buggy, bl)
                        fb = RepairFeedback(
                            kind="compile_error",
                            summary=f"rigc rejected patch with '{bcomp.diagnostic.get('err', 'error')}'",
                            diagnostic=bcomp.diagnostic,
                            failed_body=buggy,
                            error_slice=eslice,
                        )
                        ctx2 = _make_ctx(sp, sp.stub_body, attempt=2, feedback=fb)
                        out.append(_rec(sp, ctx2, f"```rig\n{sp.body}\n```", "repair_compile"))

            # 3. Emit Upgrade-1 semantic-bug repair (25% of specs!)
            if rng.random() < 0.25:
                sb = _inject_semantic_bug(sp.body, sp, rng)
                if sb and sb[0] != sp.body:
                    sbug, exp_s, act_s = sb
                    fb = RepairFeedback(
                        kind="oracle_mismatch",
                        summary="Oracle mismatch on edge/boundary test case",
                        failing_input="edge input (e.g. 0, 1, negative, or boundary length)",
                        expected=exp_s,
                        actual=act_s,
                        failed_body=sbug,
                    )
                    ctx2 = _make_ctx(sp, sp.stub_body, attempt=2, feedback=fb)
                    out.append(_rec(sp, ctx2, f"```rig\n{sp.body}\n```", "repair_semantic"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rig_sft_v5_hard.jsonl")
    ap.add_argument("--count", type=int, default=6000, help="Number of base hard specs to generate (~1.75x total records with repairs)")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 8))
    args = ap.parse_args()

    t0 = time.perf_counter()
    rigc_bin = default_rigc_bin()
    rng = random.Random(args.seed)

    gens = [_gen_h1_int_bit, _gen_h2_cfg_loop, _gen_h3_mem_ptr, _gen_h4_float_std]
    weights = [0.32, 0.34, 0.22, 0.12]
    specs: list[SynthSpec] = []
    for i in range(args.count):
        g = rng.choices(gens, weights=weights, k=1)[0]
        specs.append(g(rng, i))

    chunks = [specs[i : i + 64] for i in range(0, len(specs), 64)]
    records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_verify_and_emit_chunk, ch, str(rigc_bin), args.seed + ci) for ci, ch in enumerate(chunks)]
        for fut in concurrent.futures.as_completed(futs):
            records.extend(fut.result())

    rng.shuffle(records)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in records:
            assert r["fn_name"] not in FORBIDDEN_EVAL_NAMES_V3
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    fams = Counter(r["family"] for r in records)
    subs = Counter(r["subkind"] for r in records)
    print(
        f"[v5_hard DONE] {len(records)} verified records from {len(specs)} specs in {time.perf_counter()-t0:.1f}s -> {out_p}\n"
        f"  families={dict(fams)}\n  subkinds={dict(subs)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
