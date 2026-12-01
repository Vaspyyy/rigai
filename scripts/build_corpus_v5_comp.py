#!/usr/bin/env python3
"""Corpus v5 Combinatorial Algorithmic Synthesizer (`data/rig_sft_v5_comp.jsonl`).

Breaks out of narrow fixed templates by combinatorially composing hundreds of distinct
algorithms across all 6 coding domains with randomized SSA register naming, randomized
block labels, randomized phrasing styles, and real `rigc --stack-guard` verification:
  1. Combinatorial Memory Scans & Reductions (10 reductions x 10 predicates x 4 element types: i64/i32/u8/f32)
  2. Combinatorial In-Place, Two-Pointer, Two-Buffer & Byte/C-String Memory Transforms
  3. Combinatorial Multi-Block CFG Loops (binary searches, number theory, recurrences, nested, bit-loops)
  4. Combinatorial Float (`f32`/`f64`) Random DAGs + `f32x4` Vector Algebra + `f32x8` SIMD Loops
  5. Full `std/str.rig`, `std/mem.rig`, `std/vec.rig` + Local Multi-Function Helper Compositions
  6. Combinatorial 1D & 2D SPIR-V GPU `kernel fn`s (`f32`, `i32`, `i64`, `f32x4`)
  7. Authentic `rigc --stack-guard` compile-error & semantic-bug repair turns (40% of specs)

Strictly asserts `FORBIDDEN_EVAL_NAMES_V3` (0% eval overlap).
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


# Randomize block label & register naming styles to eliminate syntactic memorization!
_LOOP_LABELS = [
    ("loop", "done", "next"),
    ("hdr", "exit", "cont"),
    ("scan", "fin", "adv"),
    ("iter", "ret_blk", "step"),
]


def _pick_labels(rng: random.Random) -> tuple[str, str, str]:
    return rng.choice(_LOOP_LABELS)


# ===========================================================================
# 1. Combinatorial Memory Scans & Reductions (i64 / i32 / u8 / f32)
# ===========================================================================

def _gen_comp_mem_scan(rng: random.Random, idx: int) -> SynthSpec:
    elem = rng.choice(["i64", "i64", "i32", "u8", "f32"])
    L, D, N = _pick_labels(rng)
    eff = ("no_syscall", "no_alloc", "leaf")
    arr_p = rng.choice(["%a", "%arr", "%buf", "%xs"])
    len_p = rng.choice(["%n", "%len", "%cnt"])

    if elem == "f32":
        red = rng.choice(["sum", "sum_sq", "count_gt", "max_val", "min_val", "sum_abs"])
        fn = f"cm5_f32_{red}_{idx}"
        assert_no_eval_leakage(fn)
        if red == "sum":
            contract = f"Sum all {len_p} contiguous `f32` elements at {arr_p} (4-byte stride). Return 0.0:f32 if {len_p} <= 0."
            body = (
                f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0.0:f32), {L}(0:i64, 0.0:f32)\n"
                f"{L}(%i: i64, %acc: f32):\n  %off: i64 = mul.i64 %i, 4:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n"
                f"  %v: f32 = load.f32 %p\n  %acc2: f32 = add.f32 %acc, %v\n  %i2: i64 = add.i64 %i, 1:i64\n"
                f"  %m: bool = lt.i64 %i2, {len_p}\n  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: f32):\n  ret %r"
            )
            return SynthSpec("cm5_mem", fn, [(arr_p, "ptr"), (len_p, "i64")], "f32", eff, contract, body, _default_stub("f32"))
        if red == "sum_sq":
            contract = f"Return the sum of squares sum(a[i]^2) of {len_p} `f32` elements at {arr_p} using `fma.f32` (0.0:f32 if {len_p} <= 0)."
            body = (
                f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0.0:f32), {L}(0:i64, 0.0:f32)\n"
                f"{L}(%i: i64, %acc: f32):\n  %off: i64 = mul.i64 %i, 4:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n"
                f"  %v: f32 = load.f32 %p\n  %acc2: f32 = fma.f32 %v, %v, %acc\n  %i2: i64 = add.i64 %i, 1:i64\n"
                f"  %m: bool = lt.i64 %i2, {len_p}\n  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: f32):\n  ret %r"
            )
            return SynthSpec("cm5_mem", fn, [(arr_p, "ptr"), (len_p, "i64")], "f32", eff, contract, body, _default_stub("f32"))
        if red == "sum_abs":
            contract = f"Return the L1 norm sum(|a[i]|) of {len_p} `f32` elements at {arr_p} (0.0:f32 if {len_p} <= 0)."
            body = (
                f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0.0:f32), {L}(0:i64, 0.0:f32)\n"
                f"{L}(%i: i64, %acc: f32):\n  %off: i64 = mul.i64 %i, 4:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n"
                f"  %v: f32 = load.f32 %p\n  %av: f32 = abs.f32 %v\n  %acc2: f32 = add.f32 %acc, %av\n"
                f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
                f"  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: f32):\n  ret %r"
            )
            return SynthSpec("cm5_mem", fn, [(arr_p, "ptr"), (len_p, "i64")], "f32", eff, contract, body, _default_stub("f32"))
        if red == "count_gt":
            contract = f"Count `f32` elements at {arr_p} (length {len_p}) strictly greater than %thr. Return 0:i64 if {len_p} <= 0."
            body = (
                f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
                f"{L}(%i: i64, %c: i64):\n  %off: i64 = mul.i64 %i, 4:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n"
                f"  %v: f32 = load.f32 %p\n  %ok: bool = gt.f32 %v, %thr\n  %inc: i64 = zext.i64 %ok\n"
                f"  %c2: i64 = add.i64 %c, %inc\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
                f"  br %m, {L}(%i2, %c2), {D}(%c2)\n{D}(%r: i64):\n  ret %r"
            )
            return SynthSpec("cm5_mem", fn, [(arr_p, "ptr"), (len_p, "i64"), ("%thr", "f32")], "i64", eff, contract, body, _default_stub("i64"))
        op = "max.f32" if red == "max_val" else "min.f32"
        word = "maximum" if red == "max_val" else "minimum"
        contract = f"Return the {word} of {len_p} finite `f32` elements at {arr_p} (0.0:f32 if {len_p} <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0.0:f32), init\n"
            f"init:\n  %v0: f32 = load.f32 {arr_p}\n  %one: bool = eq.i64 {len_p}, 1:i64\n  br %one, {D}(%v0), {L}(1:i64, %v0)\n"
            f"{L}(%i: i64, %best: f32):\n  %off: i64 = mul.i64 %i, 4:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n"
            f"  %v: f32 = load.f32 %p\n  %b2: f32 = {op} %best, %v\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, {len_p}\n  br %m, {L}(%i2, %b2), {D}(%b2)\n{D}(%r: f32):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, [(arr_p, "ptr"), (len_p, "i64")], "f32", eff, contract, body, _default_stub("f32"))

    # Integer element types: i64 (8B), i32 (4B + sext.i64), u8 (1B + load8.i64)
    if elem == "i64":
        load_code = f"  %off: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n  %v: i64 = load.i64 %p\n"
        load0 = f"  %v0: i64 = load.i64 {arr_p}\n"
        elem_desc = "signed `i64` elements (8-byte stride)"
    elif elem == "i32":
        load_code = f"  %off: i64 = mul.i64 %i, 4:i64\n  %p: ptr = ptradd.ptr {arr_p}, %off\n  %v32: i32 = load.i32 %p\n  %v: i64 = sext.i64 %v32\n"
        load0 = f"  %v032: i32 = load.i32 {arr_p}\n  %v0: i64 = sext.i64 %v032\n"
        elem_desc = "signed `i32` elements (4-byte stride, sign-extended to `i64`)"
    else:
        load_code = f"  %p: ptr = ptradd.ptr {arr_p}, %i\n  %v: i64 = load8.i64 %p\n"
        load0 = f"  %v0: i64 = load8.i64 {arr_p}\n"
        elem_desc = "unsigned bytes (`load8.i64`, 1-byte stride)"

    # Combinatorial predicates
    pred_kind = rng.choice([
        "gt_thr", "ge_thr", "lt_thr", "le_thr", "eq_thr", "ne_thr",
        "even", "odd", "mod_k", "in_range", "all_elems",
    ])
    extra_params: list[tuple[str, str]] = []
    if pred_kind in ("gt_thr", "ge_thr", "lt_thr", "le_thr", "eq_thr", "ne_thr"):
        extra_params.append(("%thr", "i64"))
        op_map = {
            "gt_thr": ("gt.i64", "> %thr"), "ge_thr": ("ge.i64", ">= %thr"),
            "lt_thr": ("lt.i64", "< %thr"), "le_thr": ("le.i64", "<= %thr"),
            "eq_thr": ("eq.i64", "== %thr"), "ne_thr": ("ne.i64", "!= %thr"),
        }
        pop, ptxt = op_map[pred_kind]
        pred_code = f"  %ok: bool = {pop} %v, %thr\n"
        pred_desc = f"a[i] {ptxt}"
    elif pred_kind == "even":
        pred_code = "  %b0: i64 = and.i64 %v, 1:i64\n  %ok: bool = eq.i64 %b0, 0:i64\n"
        pred_desc = "a[i] is even ((a[i] & 1) == 0)"
    elif pred_kind == "odd":
        pred_code = "  %b0: i64 = and.i64 %v, 1:i64\n  %ok: bool = ne.i64 %b0, 0:i64\n"
        pred_desc = "a[i] is odd ((a[i] & 1) != 0)"
    elif pred_kind == "mod_k":
        k = rng.choice([3, 5, 7, 10])
        pred_code = f"  %rm: i64 = rem.i64 %v, {k}:i64\n  %ok: bool = eq.i64 %rm, 0:i64\n"
        pred_desc = f"a[i] % {k} == 0"
    elif pred_kind == "in_range":
        extra_params.extend([("%lo", "i64"), ("%hi", "i64")])
        pred_code = "  %c1: bool = ge.i64 %v, %lo\n  %c2: bool = le.i64 %v, %hi\n  %ok: bool = and.bool %c1, %c2\n"
        pred_desc = "%lo <= a[i] <= %hi"
    else:
        pred_code = ""
        pred_desc = "all elements"

    red_choices = ["sum", "count", "xor", "first_idx", "last_idx", "any_bool", "all_bool"]
    if pred_kind == "all_elems":
        red_choices = ["sum", "xor", "sum_sq", "min_val", "max_val", "argmin_idx", "argmax_idx", "adj_strict_inc", "adj_max_diff"]
    red = rng.choice(red_choices)
    fn = f"cm5_{elem}_{pred_kind}_{red}_{idx}"
    assert_no_eval_leakage(fn)
    params = [(arr_p, "ptr"), (len_p, "i64")] + extra_params

    if red == "count":
        contract = f"Count {elem_desc} in {arr_p} (length {len_p}) satisfying {pred_desc}. Return 0:i64 if {len_p} <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
            f"{L}(%i: i64, %acc: i64):\n{load_code}{pred_code}"
            f"  %inc: i64 = zext.i64 %ok\n  %acc2: i64 = add.i64 %acc, %inc\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red in ("sum", "xor"):
        op = "add.i64" if red == "sum" else "xor.i64"
        word = "sum" if red == "sum" else "bitwise XOR"
        if pred_kind == "all_elems":
            contract = f"Return the {word} of all {len_p} {elem_desc} in {arr_p} (0:i64 if {len_p} <= 0)."
            upd = f"  %acc2: i64 = {op} %acc, %v\n"
        else:
            contract = f"Return the {word} of {elem_desc} in {arr_p} (length {len_p}) satisfying {pred_desc} (0:i64 if none or {len_p} <= 0)."
            upd = f"{pred_code}  %term: i64 = select.i64 %ok, %v, 0:i64\n  %acc2: i64 = {op} %acc, %term\n"
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
            f"{L}(%i: i64, %acc: i64):\n{load_code}{upd}"
            f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red == "first_idx":
        contract = f"Return the first 0-based index i (0 <= i < {len_p}) in {arr_p} ({elem_desc}) where {pred_desc}, or -1:i64 if none or {len_p} <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(-1:i64), {L}(0:i64)\n"
            f"{L}(%i: i64):\n{load_code}{pred_code}"
            f"  br %ok, {D}(%i), {N}(%i)\n"
            f"{N}(%ni: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2), {D}(-1:i64)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red == "last_idx":
        contract = f"Return the last 0-based index i (0 <= i < {len_p}) in {arr_p} ({elem_desc}) where {pred_desc}, or -1:i64 if none or {len_p} <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(-1:i64), {L}(0:i64, -1:i64)\n"
            f"{L}(%i: i64, %best: i64):\n{load_code}{pred_code}"
            f"  %b2: i64 = select.i64 %ok, %i, %best\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, {len_p}\n  br %m, {L}(%i2, %b2), {D}(%b2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red == "any_bool":
        contract = f"Return 1:bool iff AT LEAST ONE of the {len_p} {elem_desc} in {arr_p} satisfies {pred_desc} (0:bool if {len_p} <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, ret_f, {L}(0:i64)\n"
            f"{L}(%i: i64):\n{load_code}{pred_code}"
            f"  br %ok, ret_t, {N}(%i)\n"
            f"{N}(%ni: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2), ret_f\nret_t:\n  ret 1:bool\nret_f:\n  ret 0:bool"
        )
        return SynthSpec("cm5_mem", fn, params, "bool", eff, contract, body, _default_stub("bool"))

    if red == "all_bool":
        contract = f"Return 1:bool iff EVERY ONE of the {len_p} {elem_desc} in {arr_p} satisfies {pred_desc} (1:bool if {len_p} <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, ret_t, {L}(0:i64)\n"
            f"{L}(%i: i64):\n{load_code}{pred_code}"
            f"  br %ok, {N}(%i), ret_f\n"
            f"{N}(%ni: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2), ret_t\nret_t:\n  ret 1:bool\nret_f:\n  ret 0:bool"
        )
        return SynthSpec("cm5_mem", fn, params, "bool", eff, contract, body, _default_stub("bool"))

    if red == "sum_sq":
        contract = f"Return the sum of squares sum(a[i]*a[i]) over {len_p} {elem_desc} in {arr_p} (0:i64 if {len_p} <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
            f"{L}(%i: i64, %acc: i64):\n{load_code}  %sq: i64 = mul.i64 %v, %v\n"
            f"  %acc2: i64 = add.i64 %acc, %sq\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, {len_p}\n  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red in ("min_val", "max_val"):
        cmp_op = "lt.i64" if red == "min_val" else "gt.i64"
        word = "minimum" if red == "min_val" else "maximum"
        contract = f"Return the {word} value among {len_p} {elem_desc} in {arr_p} (0:i64 if {len_p} <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(0:i64), init\n"
            f"init:\n{load0}  %one: bool = eq.i64 {len_p}, 1:i64\n  br %one, {D}(%v0), {L}(1:i64, %v0)\n"
            f"{L}(%i: i64, %best: i64):\n{load_code}  %bet: bool = {cmp_op} %v, %best\n"
            f"  %b2: i64 = select.i64 %bet, %v, %best\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, {len_p}\n  br %m, {L}(%i2, %b2), {D}(%b2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red in ("argmin_idx", "argmax_idx"):
        cmp_op = "lt.i64" if red == "argmin_idx" else "gt.i64"
        word = "minimum" if red == "argmin_idx" else "maximum"
        contract = f"Return the first 0-based index of the {word} element among {len_p} {elem_desc} in {arr_p} (-1:i64 if {len_p} <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 {len_p}, 0:i64\n  br %e, {D}(-1:i64), init\n"
            f"init:\n{load0}  %one: bool = eq.i64 {len_p}, 1:i64\n  br %one, {D}(0:i64), {L}(1:i64, 0:i64, %v0)\n"
            f"{L}(%i: i64, %bi: i64, %bv: i64):\n{load_code}  %bet: bool = {cmp_op} %v, %bv\n"
            f"  %bi2: i64 = select.i64 %bet, %i, %bi\n  %bv2: i64 = select.i64 %bet, %v, %bv\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2, %bi2, %bv2), {D}(%bi2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))

    if red == "adj_strict_inc":
        contract = f"Return 1:bool iff {len_p} {elem_desc} in {arr_p} are strictly increasing (a[i-1] < a[i] for all 1 <= i < {len_p}; 1:bool if {len_p} <= 1)."
        body = (
            f"entry:\n  %s: bool = le.i64 {len_p}, 1:i64\n  br %s, ret_t, init\n"
            f"init:\n{load0}  br {L}(1:i64, %v0)\n"
            f"{L}(%i: i64, %prev: i64):\n{load_code}  %ok: bool = lt.i64 %prev, %v\n"
            f"  br %ok, {N}(%i, %v), ret_f\n"
            f"{N}(%ni: i64, %nv: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
            f"  br %m, {L}(%i2, %nv), ret_t\nret_t:\n  ret 1:bool\nret_f:\n  ret 0:bool"
        )
        return SynthSpec("cm5_mem", fn, params, "bool", eff, contract, body, _default_stub("bool"))

    # adj_max_diff
    contract = f"Return max_{{1 <= i < {len_p}}} |a[i] - a[i-1]| over {elem_desc} in {arr_p} (0:i64 if {len_p} <= 1)."
    body = (
        f"entry:\n  %s: bool = le.i64 {len_p}, 1:i64\n  br %s, {D}(0:i64), init\n"
        f"init:\n{load0}  br {L}(1:i64, %v0, 0:i64)\n"
        f"{L}(%i: i64, %prev: i64, %best: i64):\n{load_code}  %d: i64 = sub.i64 %v, %prev\n"
        f"  %neg: bool = lt.i64 %d, 0:i64\n  %nd: i64 = sub.i64 0:i64, %d\n  %ad: i64 = select.i64 %neg, %nd, %d\n"
        f"  %gt: bool = gt.i64 %ad, %best\n  %b2: i64 = select.i64 %gt, %ad, %best\n"
        f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, {len_p}\n"
        f"  br %m, {L}(%i2, %v, %b2), {D}(%b2)\n{D}(%r: i64):\n  ret %r"
    )
    return SynthSpec("cm5_mem", fn, params, "i64", eff, contract, body, _default_stub("i64"))


# ===========================================================================
# 2. Combinatorial In-Place, Two-Pointer, Multi-Buffer & Byte Algorithms
# ===========================================================================

def _gen_comp_mem_mut(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "reverse_i64", "palindrome_i64", "rotate_right1", "prefix_sum_inplace",
        "suffix_max_inplace", "copy_rev_i64", "arr_dot_i64", "arr_l1_dist",
        "arr_cmp_eq", "bytes_to_lower", "bytes_to_upper", "bytes_reverse",
        "cstr_count_ch", "bsearch_sorted_arr", "two_ptr_partition_neg",
    ])
    fn = f"cm5_mut_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    eff = ("no_syscall", "no_alloc", "leaf")
    L, D, N = _pick_labels(rng)

    if kind == "reverse_i64":
        contract = "Reverse the %n i64 elements of %a in place using two pointers. Do nothing if %n <= 1."
        body = (
            f"entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, {D}, init\n"
            f"init:\n  %r0: i64 = sub.i64 %n, 1:i64\n  br {L}(0:i64, %r0)\n"
            f"{L}(%l: i64, %r: i64):\n  %lo: i64 = mul.i64 %l, 8:i64\n  %ro: i64 = mul.i64 %r, 8:i64\n"
            f"  %pl: ptr = ptradd.ptr %a, %lo\n  %pr: ptr = ptradd.ptr %a, %ro\n"
            f"  %vl: i64 = load.i64 %pl\n  %vr: i64 = load.i64 %pr\n"
            f"  store.i64 %pl, %vr\n  store.i64 %pr, %vl\n"
            f"  %l2: i64 = add.i64 %l, 1:i64\n  %r2: i64 = sub.i64 %r, 1:i64\n"
            f"  %m: bool = lt.i64 %l2, %r2\n  br %m, {L}(%l2, %r2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "palindrome_i64":
        contract = "Return 1:bool iff i64 array %a (length %n) is a palindrome (a[i] == a[n-1-i]; 1:bool if %n <= 1)."
        body = (
            f"entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, ok, init\n"
            f"init:\n  %r0: i64 = sub.i64 %n, 1:i64\n  br {L}(0:i64, %r0)\n"
            f"{L}(%l: i64, %r: i64):\n  %lo: i64 = mul.i64 %l, 8:i64\n  %ro: i64 = mul.i64 %r, 8:i64\n"
            f"  %pl: ptr = ptradd.ptr %a, %lo\n  %pr: ptr = ptradd.ptr %a, %ro\n"
            f"  %vl: i64 = load.i64 %pl\n  %vr: i64 = load.i64 %pr\n"
            f"  %eqv: bool = eq.i64 %vl, %vr\n  br %eqv, {N}(%l, %r), no\n"
            f"{N}(%nl: i64, %nr: i64):\n  %l2: i64 = add.i64 %nl, 1:i64\n  %r2: i64 = sub.i64 %nr, 1:i64\n"
            f"  %m: bool = lt.i64 %l2, %r2\n  br %m, {L}(%l2, %r2), ok\nok:\n  ret 1:bool\nno:\n  ret 0:bool"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64")], "bool", eff, contract, body, _default_stub("bool"))

    if kind == "rotate_right1":
        contract = "Rotate i64 array %a (length %n) right by 1 position in place (a[n-1] moves to a[0]). No-op if %n <= 1."
        body = (
            f"entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, {D}, init\n"
            f"init:\n  %last_i: i64 = sub.i64 %n, 1:i64\n  %lo: i64 = mul.i64 %last_i, 8:i64\n"
            f"  %pl: ptr = ptradd.ptr %a, %lo\n  %saved: i64 = load.i64 %pl\n  br {L}(%last_i)\n"
            f"{L}(%i: i64):\n  %pi: i64 = sub.i64 %i, 1:i64\n  %po: i64 = mul.i64 %pi, 8:i64\n"
            f"  %co: i64 = mul.i64 %i, 8:i64\n  %pp: ptr = ptradd.ptr %a, %po\n  %pc: ptr = ptradd.ptr %a, %co\n"
            f"  %v: i64 = load.i64 %pp\n  store.i64 %pc, %v\n"
            f"  %m: bool = gt.i64 %pi, 0:i64\n  br %m, {L}(%pi), fin\n"
            f"fin:\n  store.i64 %a, %saved\n  br {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "prefix_sum_inplace":
        contract = "Replace %a in place with its inclusive prefix sum (a[i] = sum_{k=0..i} orig[k]). No-op if %n <= 1."
        body = (
            f"entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, {D}, init\n"
            f"init:\n  %v0: i64 = load.i64 %a\n  br {L}(1:i64, %v0)\n"
            f"{L}(%i: i64, %acc: i64):\n  %off: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n  %acc2: i64 = add.i64 %acc, %v\n  store.i64 %p, %acc2\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2, %acc2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "suffix_max_inplace":
        contract = "Replace %a in place with its inclusive suffix maximum (a[i] = max_{k=i..n-1} orig[k]). No-op if %n <= 1."
        body = (
            f"entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, {D}, init\n"
            f"init:\n  %last: i64 = sub.i64 %n, 1:i64\n  %lo: i64 = mul.i64 %last, 8:i64\n"
            f"  %pl: ptr = ptradd.ptr %a, %lo\n  %vl: i64 = load.i64 %pl\n  %i0: i64 = sub.i64 %last, 1:i64\n"
            f"  br {L}(%i0, %vl)\n"
            f"{L}(%i: i64, %mx: i64):\n  %off: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n  %gt: bool = gt.i64 %v, %mx\n  %mx2: i64 = select.i64 %gt, %v, %mx\n"
            f"  store.i64 %p, %mx2\n  %i2: i64 = sub.i64 %i, 1:i64\n  %m: bool = ge.i64 %i2, 0:i64\n"
            f"  br %m, {L}(%i2, %mx2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "copy_rev_i64":
        contract = "Copy %n i64 elements from %src into %dst in reverse order (dst[i] = src[n-1-i]). No-op if %n <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}, {L}(0:i64)\n"
            f"{L}(%i: i64):\n  %n1: i64 = sub.i64 %n, 1:i64\n  %si: i64 = sub.i64 %n1, %i\n"
            f"  %so: i64 = mul.i64 %si, 8:i64\n  %do: i64 = mul.i64 %i, 8:i64\n"
            f"  %ps: ptr = ptradd.ptr %src, %so\n  %pd: ptr = ptradd.ptr %dst, %do\n"
            f"  %v: i64 = load.i64 %ps\n  store.i64 %pd, %v\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "arr_dot_i64":
        contract = "Return the signed i64 dot product sum_{i=0..%n-1} a[i] * b[i] (0:i64 if %n <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
            f"{L}(%i: i64, %acc: i64):\n  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n"
            f"  %va: i64 = load.i64 %pa\n  %vb: i64 = load.i64 %pb\n  %pr: i64 = mul.i64 %va, %vb\n"
            f"  %acc2: i64 = add.i64 %acc, %pr\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "arr_l1_dist":
        contract = "Return Manhattan L1 distance sum_{i=0..%n-1} |a[i] - b[i]| between two i64 arrays (0:i64 if %n <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
            f"{L}(%i: i64, %acc: i64):\n  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n"
            f"  %va: i64 = load.i64 %pa\n  %vb: i64 = load.i64 %pb\n  %d: i64 = sub.i64 %va, %vb\n"
            f"  %neg: bool = lt.i64 %d, 0:i64\n  %nd: i64 = sub.i64 0:i64, %d\n  %ad: i64 = select.i64 %neg, %nd, %d\n"
            f"  %acc2: i64 = add.i64 %acc, %ad\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "arr_cmp_eq":
        contract = "Return 1:bool iff i64 arrays %a and %b are elementwise equal across all %n elements (1:bool if %n <= 0)."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, ok, {L}(0:i64)\n"
            f"{L}(%i: i64):\n  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n"
            f"  %va: i64 = load.i64 %pa\n  %vb: i64 = load.i64 %pb\n  %eqv: bool = eq.i64 %va, %vb\n"
            f"  br %eqv, {N}(%i), no\n"
            f"{N}(%ni: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, %n\n"
            f"  br %m, {L}(%i2), ok\nok:\n  ret 1:bool\nno:\n  ret 0:bool"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "bool", eff, contract, body, _default_stub("bool"))

    if kind in ("bytes_to_lower", "bytes_to_upper"):
        lo, hi, delta, desc = (65, 90, 32, "uppercase A..Z to lowercase a..z") if kind == "bytes_to_lower" else (97, 122, -32, "lowercase a..z to uppercase A..Z")
        contract = f"Convert ASCII {desc} in byte slice (%p, %n) in place using `load8.i64`/`store8.i64`. No-op if %n <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}, {L}(0:i64)\n"
            f"{L}(%i: i64):\n  %bp: ptr = ptradd.ptr %p, %i\n  %b: i64 = load8.i64 %bp\n"
            f"  %c1: bool = ge.i64 %b, {lo}:i64\n  %c2: bool = le.i64 %b, {hi}:i64\n  %ok: bool = and.bool %c1, %c2\n"
            f"  %sh: i64 = add.i64 %b, {delta}:i64\n  %nb: i64 = select.i64 %ok, %sh, %b\n"
            f"  store8.i64 %bp, %nb\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n"
            f"  br %m, {L}(%i2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%p", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "bytes_reverse":
        contract = "Reverse %n bytes at %p in place using `load8.i64`/`store8.i64`. No-op if %n <= 1."
        body = (
            f"entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, {D}, init\n"
            f"init:\n  %r0: i64 = sub.i64 %n, 1:i64\n  br {L}(0:i64, %r0)\n"
            f"{L}(%l: i64, %r: i64):\n  %pl: ptr = ptradd.ptr %p, %l\n  %pr: ptr = ptradd.ptr %p, %r\n"
            f"  %vl: i64 = load8.i64 %pl\n  %vr: i64 = load8.i64 %pr\n"
            f"  store8.i64 %pl, %vr\n  store8.i64 %pr, %vl\n"
            f"  %l2: i64 = add.i64 %l, 1:i64\n  %r2: i64 = sub.i64 %r, 1:i64\n"
            f"  %m: bool = lt.i64 %l2, %r2\n  br %m, {L}(%l2, %r2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_mut", fn, [("%p", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "cstr_count_ch":
        contract = "Count occurrences of byte %ch (%ch != 0) in NUL-terminated C string %s using `load8.i64`."
        body = (
            f"entry:\n  br {L}(0:i64, 0:i64)\n"
            f"{L}(%i: i64, %c: i64):\n  %p: ptr = ptradd.ptr %s, %i\n  %b: i64 = load8.i64 %p\n"
            f"  %nul: bool = eq.i64 %b, 0:i64\n  br %nul, {D}(%c), {N}(%i, %c, %b)\n"
            f"{N}(%ni: i64, %nc: i64, %nb: i64):\n  %hit: bool = eq.i64 %nb, %ch\n"
            f"  %inc: i64 = zext.i64 %hit\n  %c2: i64 = add.i64 %nc, %inc\n"
            f"  %i2: i64 = add.i64 %ni, 1:i64\n  br {L}(%i2, %c2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mut", fn, [("%s", "ptr"), ("%ch", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "bsearch_sorted_arr":
        contract = "Binary search sorted ascending i64 array %a (length %n) for %target; return its index or -1:i64 if absent or %n <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}(-1:i64), init\n"
            f"init:\n  %hi0: i64 = sub.i64 %n, 1:i64\n  br {L}(0:i64, %hi0)\n"
            f"{L}(%lo: i64, %hi: i64):\n  %end: bool = gt.i64 %lo, %hi\n  br %end, {D}(-1:i64), probe(%lo, %hi)\n"
            f"probe(%plo: i64, %phi: i64):\n  %d: i64 = sub.i64 %phi, %plo\n  %hf: i64 = shr.i64 %d, 1:i64\n"
            f"  %mid: i64 = add.i64 %plo, %hf\n  %mo: i64 = mul.i64 %mid, 8:i64\n  %pm: ptr = ptradd.ptr %a, %mo\n"
            f"  %v: i64 = load.i64 %pm\n  %eqv: bool = eq.i64 %v, %target\n  br %eqv, {D}(%mid), {N}(%plo, %phi, %mid, %v)\n"
            f"{N}(%nlo: i64, %nhi: i64, %nmid: i64, %nv: i64):\n  %ltv: bool = lt.i64 %nv, %target\n"
            f"  %m1: i64 = add.i64 %nmid, 1:i64\n  %m0: i64 = sub.i64 %nmid, 1:i64\n"
            f"  %lo2: i64 = select.i64 %ltv, %m1, %nlo\n  %hi2: i64 = select.i64 %ltv, %nhi, %m0\n"
            f"  br {L}(%lo2, %hi2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64"), ("%target", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    # two_ptr_partition_neg
    contract = "Compact all non-negative elements (a[i] >= 0) of %a (length %n) to the front in place preserving order, returning the new count (0 if %n <= 0)."
    body = (
        f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}(0:i64), {L}(0:i64, 0:i64)\n"
        f"{L}(%i: i64, %w: i64):\n  %io: i64 = mul.i64 %i, 8:i64\n  %pi: ptr = ptradd.ptr %a, %io\n"
        f"  %v: i64 = load.i64 %pi\n  %ok: bool = ge.i64 %v, 0:i64\n  br %ok, wr(%i, %w, %v), {N}(%i, %w)\n"
        f"wr(%wi: i64, %ww: i64, %wv: i64):\n  %wo: i64 = mul.i64 %ww, 8:i64\n  %pw: ptr = ptradd.ptr %a, %wo\n"
        f"  store.i64 %pw, %wv\n  %ww2: i64 = add.i64 %ww, 1:i64\n  br {N}(%wi, %ww2)\n"
        f"{N}(%ai: i64, %aw: i64):\n  %i2: i64 = add.i64 %ai, 1:i64\n  %m: bool = lt.i64 %i2, %n\n"
        f"  br %m, {L}(%i2, %aw), {D}(%aw)\n{D}(%r: i64):\n  ret %r"
    )
    return SynthSpec("cm5_mut", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))


# ===========================================================================
# 3. Combinatorial Multi-Block CFG Loops (Number Theory, Bit-Loops, Recurrences)
# ===========================================================================

def _gen_comp_cfg(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "euclid_gcd", "count_divisors", "sum_divisors", "is_prime_trial",
        "digit_reverse_base", "max_digit_base", "iter_mod_pow", "bit_reverse_k",
        "recur3_gen", "alt_weighted_sum", "floor_log_base", "two_var_sub_steps",
    ])
    fn = f"cm5_cfg_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    L, D, N = _pick_labels(rng)

    if kind == "euclid_gcd":
        contract = "Compute gcd(%a, %b) for non-negative %a, %b >= 0 using Euclidean remainder loop (`rem.i64`). Return %a if %b == 0."
        body = (
            f"entry:\n  br {L}(%a, %b)\n"
            f"{L}(%x: i64, %y: i64):\n  %z: bool = eq.i64 %y, 0:i64\n  br %z, {D}(%x), {N}(%x, %y)\n"
            f"{N}(%nx: i64, %ny: i64):\n  %r: i64 = rem.i64 %nx, %ny\n  br {L}(%ny, %r)\n"
            f"{D}(%ans: i64):\n  ret %ans"
        )
        return SynthSpec("cm5_cfg", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind in ("count_divisors", "sum_divisors"):
        is_sum = kind == "sum_divisors"
        desc = "sum of all positive divisors" if is_sum else "count of all positive divisors"
        contract = f"Return the {desc} of %n (0:i64 if %n <= 0)."
        add_term = "%d" if is_sum else "1:i64"
        body = (
            f"entry:\n  %le0: bool = le.i64 %n, 0:i64\n  br %le0, {D}(0:i64), {L}(1:i64, 0:i64)\n"
            f"{L}(%d: i64, %acc: i64):\n  %r: i64 = rem.i64 %n, %d\n  %ok: bool = eq.i64 %r, 0:i64\n"
            f"  %inc: i64 = select.i64 %ok, {add_term}, 0:i64\n  %acc2: i64 = add.i64 %acc, %inc\n"
            f"  %d2: i64 = add.i64 %d, 1:i64\n  %m: bool = le.i64 %d2, %n\n  br %m, {L}(%d2, %acc2), {D}(%acc2)\n"
            f"{D}(%ans: i64):\n  ret %ans"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "is_prime_trial":
        contract = "Return 1:bool iff %n is a prime integer (%n >= 2 with no divisor d where 2 <= d*d <= %n), else 0:bool."
        body = (
            f"entry:\n  %lt2: bool = lt.i64 %n, 2:i64\n  br %lt2, no, {L}(2:i64)\n"
            f"{L}(%d: i64):\n  %dd: i64 = mul.i64 %d, %d\n  %gt: bool = gt.i64 %dd, %n\n  br %gt, yes, chk(%d)\n"
            f"chk(%cd: i64):\n  %rm: i64 = rem.i64 %n, %cd\n  %z: bool = eq.i64 %rm, 0:i64\n  br %z, no, {N}(%cd)\n"
            f"{N}(%nd: i64):\n  %d2: i64 = add.i64 %nd, 1:i64\n  br {L}(%d2)\nyes:\n  ret 1:bool\nno:\n  ret 0:bool"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64")], "bool", ("pure", "leaf"), contract, body, _default_stub("bool"))

    if kind == "digit_reverse_base":
        b = rng.choice([2, 8, 10, 16])
        contract = f"Reverse the base-{b} digits of positive %n (return 0:i64 if %n <= 0)."
        body = (
            f"entry:\n  %le0: bool = le.i64 %n, 0:i64\n  br %le0, {D}(0:i64), {L}(%n, 0:i64)\n"
            f"{L}(%x: i64, %rev: i64):\n  %d: i64 = rem.i64 %x, {b}:i64\n  %rb: i64 = mul.i64 %rev, {b}:i64\n"
            f"  %rev2: i64 = add.i64 %rb, %d\n  %x2: i64 = div.i64 %x, {b}:i64\n"
            f"  %m: bool = gt.i64 %x2, 0:i64\n  br %m, {L}(%x2, %rev2), {D}(%rev2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "max_digit_base":
        b = rng.choice([8, 10, 16])
        contract = f"Return the largest base-{b} digit in positive %n (0:i64 if %n <= 0)."
        body = (
            f"entry:\n  %le0: bool = le.i64 %n, 0:i64\n  br %le0, {D}(0:i64), {L}(%n, 0:i64)\n"
            f"{L}(%x: i64, %mx: i64):\n  %d: i64 = rem.i64 %x, {b}:i64\n  %gt: bool = gt.i64 %d, %mx\n"
            f"  %mx2: i64 = select.i64 %gt, %d, %mx\n  %x2: i64 = div.i64 %x, {b}:i64\n"
            f"  %m: bool = gt.i64 %x2, 0:i64\n  br %m, {L}(%x2, %mx2), {D}(%mx2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "iter_mod_pow":
        contract = "Compute (%base ** %exp) mod %mod via binary exponentiation (%base >= 0, %exp >= 0, %mod > 0; return 0:i64 if %mod <= 1)."
        body = (
            f"entry:\n  %le1: bool = le.i64 %mod, 1:i64\n  br %le1, {D}(0:i64), init\n"
            f"init:\n  %b0: i64 = rem.i64 %base, %mod\n  br {L}(%b0, %exp, 1:i64)\n"
            f"{L}(%b: i64, %e: i64, %acc: i64):\n  %end: bool = le.i64 %e, 0:i64\n  br %end, {D}(%acc), {N}(%b, %e, %acc)\n"
            f"{N}(%nb: i64, %ne: i64, %na: i64):\n  %odd_b: i64 = and.i64 %ne, 1:i64\n  %odd: bool = ne.i64 %odd_b, 0:i64\n"
            f"  %ab: i64 = mul.i64 %na, %nb\n  %abm: i64 = rem.i64 %ab, %mod\n  %a2: i64 = select.i64 %odd, %abm, %na\n"
            f"  %bb: i64 = mul.i64 %nb, %nb\n  %b2: i64 = rem.i64 %bb, %mod\n  %e2: i64 = shr.i64 %ne, 1:i64\n"
            f"  br {L}(%b2, %e2, %a2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%base", "i64"), ("%exp", "i64"), ("%mod", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "bit_reverse_k":
        k = rng.choice([8, 12, 16, 24, 32])
        contract = f"Reverse the lowest {k} bits of %x and zero-extend the upper bits into `i64`."
        body = (
            f"entry:\n  br {L}(0:i64, %x, 0:i64)\n"
            f"{L}(%i: i64, %src: i64, %acc: i64):\n  %bit: i64 = and.i64 %src, 1:i64\n"
            f"  %sh: i64 = shl.i64 %acc, 1:i64\n  %acc2: i64 = or.i64 %sh, %bit\n"
            f"  %src2: i64 = shr.i64 %src, 1:i64\n  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %m: bool = lt.i64 %i2, {k}:i64\n  br %m, {L}(%i2, %src2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "recur3_gen":
        contract = "Compute 3-term recurrence T(0)=0, T(1)=1, T(2)=1, T(k) = T(k-1) + T(k-2) + T(k-3). Return 0:i64 if %n <= 0."
        body = (
            f"entry:\n  %le0: bool = le.i64 %n, 0:i64\n  br %le0, {D}(0:i64), {L}(0:i64, 0:i64, 1:i64, 1:i64)\n"
            f"{L}(%i: i64, %a: i64, %b: i64, %c: i64):\n  %hit: bool = eq.i64 %i, %n\n  br %hit, {D}(%a), {N}(%i, %a, %b, %c)\n"
            f"{N}(%ni: i64, %na: i64, %nb: i64, %nc: i64):\n  %ab: i64 = add.i64 %na, %nb\n  %nxt: i64 = add.i64 %ab, %nc\n"
            f"  %i2: i64 = add.i64 %ni, 1:i64\n  br {L}(%i2, %nb, %nc, %nxt)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "alt_weighted_sum":
        contract = "Compute alternating sum sum_{k=1..%n} (-1)^(k-1) * k * k (1 - 4 + 9 - 16 + ...). Return 0:i64 if %n <= 0."
        body = (
            f"entry:\n  %le0: bool = le.i64 %n, 0:i64\n  br %le0, {D}(0:i64), {L}(1:i64, 1:i64, 0:i64)\n"
            f"{L}(%k: i64, %sgn: i64, %acc: i64):\n  %sq: i64 = mul.i64 %k, %k\n  %term: i64 = mul.i64 %sq, %sgn\n"
            f"  %acc2: i64 = add.i64 %acc, %term\n  %sgn2: i64 = sub.i64 0:i64, %sgn\n"
            f"  %k2: i64 = add.i64 %k, 1:i64\n  %m: bool = le.i64 %k2, %n\n"
            f"  br %m, {L}(%k2, %sgn2, %acc2), {D}(%acc2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "floor_log_base":
        contract = "Compute floor(log_%b(%n)) for %b >= 2: count how many times %n can be integer-divided by %b while >= %b (0:i64 if %n < %b or %b < 2)."
        body = (
            f"entry:\n  %badb: bool = lt.i64 %b, 2:i64\n  br %badb, {D}(0:i64), {L}(%n, 0:i64)\n"
            f"{L}(%x: i64, %cnt: i64):\n  %ltb: bool = lt.i64 %x, %b\n  br %ltb, {D}(%cnt), {N}(%x, %cnt)\n"
            f"{N}(%nx: i64, %nc: i64):\n  %x2: i64 = div.i64 %nx, %b\n  %c2: i64 = add.i64 %nc, 1:i64\n"
            f"  br {L}(%x2, %c2)\n{D}(%r: i64):\n  ret %r"
        )
        return SynthSpec("cm5_cfg", fn, [("%n", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    # two_var_sub_steps
    contract = "Given positive %a, %b > 0, repeatedly replace the larger with (larger - smaller) until %a == %b, returning the step count (0:i64 if %a <= 0 or %b <= 0)."
    body = (
        f"entry:\n  %ba: bool = le.i64 %a, 0:i64\n  %bb: bool = le.i64 %b, 0:i64\n  %bad: bool = or.bool %ba, %bb\n"
        f"  br %bad, {D}(0:i64), {L}(%a, %b, 0:i64)\n"
        f"{L}(%x: i64, %y: i64, %st: i64):\n  %eqv: bool = eq.i64 %x, %y\n  br %eqv, {D}(%st), {N}(%x, %y, %st)\n"
        f"{N}(%nx: i64, %ny: i64, %ns: i64):\n  %gt: bool = gt.i64 %nx, %ny\n"
        f"  %d1: i64 = sub.i64 %nx, %ny\n  %d2: i64 = sub.i64 %ny, %nx\n"
        f"  %x2: i64 = select.i64 %gt, %d1, %nx\n  %y2: i64 = select.i64 %gt, %ny, %d2\n"
        f"  %s2: i64 = add.i64 %ns, 1:i64\n  br {L}(%x2, %y2, %s2)\n{D}(%r: i64):\n  ret %r"
    )
    return SynthSpec("cm5_cfg", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))


# ===========================================================================
# 4. Combinatorial Float (`f32`/`f64`) Random DAGs + `f32x4` + `f32x8`
# ===========================================================================

def _gen_comp_fp_simd(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["f32_dag", "f64_dag", "vec4_build_lanes", "vec4_reduce4", "vec4_geom", "f32x8_comb"])
    fn = f"cm5_fp_{kind}_{idx}"
    assert_no_eval_leakage(fn)

    if kind in ("f32_dag", "f64_dag"):
        ty = "f32" if kind == "f32_dag" else "f64"
        arity = rng.randint(2, 4)
        pnames = ["%a", "%b", "%c", "%d"][:arity]
        params = [(p, ty) for p in pnames]
        vals = list(pnames)
        exprs = {p: p for p in pnames}
        lines = ["entry:"]
        for s in range(rng.randint(3, 6)):
            dst = f"%t{s}"
            op_kind = rng.choice(["bin", "fma", "unary", "const"])
            if op_kind == "bin":
                op, sym = rng.choice([(f"add.{ty}", "+"), (f"sub.{ty}", "-"), (f"mul.{ty}", "*"), (f"min.{ty}", "min"), (f"max.{ty}", "max")])
                x, y = rng.choice(vals), rng.choice(vals)
                lines.append(f"  {dst}: {ty} = {op} {x}, {y}")
                exprs[dst] = f"{sym}({exprs[x]}, {exprs[y]})" if sym in ("min", "max") else f"({exprs[x]} {sym} {exprs[y]})"
            elif op_kind == "fma":
                x, y, z = rng.choice(vals), rng.choice(vals), rng.choice(vals)
                lines.append(f"  {dst}: {ty} = fma.{ty} {x}, {y}, {z}")
                exprs[dst] = f"({exprs[x]} * {exprs[y]} + {exprs[z]})"
            elif op_kind == "unary":
                op, sym = rng.choice([(f"abs.{ty}", "abs"), (f"floor.{ty}", "floor"), (f"ceil.{ty}", "ceil"), (f"round.{ty}", "round")])
                x = rng.choice(vals)
                lines.append(f"  {dst}: {ty} = {op} {x}")
                exprs[dst] = f"{sym}({exprs[x]})"
            else:
                op, sym = rng.choice([(f"add.{ty}", "+"), (f"mul.{ty}", "*")])
                x = rng.choice(vals)
                c = rng.choice(["0.5", "1.5", "2.0", "-1.0", "0.25", "3.0"])
                lines.append(f"  {dst}: {ty} = {op} {x}, {c}:{ty}")
                exprs[dst] = f"({exprs[x]} {sym} {c})"
            vals.append(dst)
        lines.append(f"  ret {vals[-1]}")
        contract = f"Compute the `{ty}` expression `{exprs[vals[-1]]}`."
        return SynthSpec("cm5_fp", fn, params, ty, ("pure", "leaf"), contract, "\n".join(lines), _default_stub(ty))

    if kind == "vec4_build_lanes":
        contract = "Construct an `f32x4` vector from four scalar `f32` values (%x, %y, %z, %w) into lanes 0, 1, 2, 3 using `splat.f32x4` + `insert.f32x4`."
        body = (
            "entry:\n  %v0: f32x4 = splat.f32x4 %x\n  %v1: f32x4 = insert.f32x4 %v0, %y, 1:i64\n"
            "  %v2: f32x4 = insert.f32x4 %v1, %z, 2:i64\n  %v3: f32x4 = insert.f32x4 %v2, %w, 3:i64\n  ret %v3"
        )
        return SynthSpec("cm5_simd", fn, [("%x", "f32"), ("%y", "f32"), ("%z", "f32"), ("%w", "f32")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))

    if kind == "vec4_reduce4":
        op, word = rng.choice([("add.f32", "sum"), ("max.f32", "maximum"), ("min.f32", "minimum")])
        contract = f"Extract all four lanes (0..3) of `f32x4` %v (`extract.f32`) and return their {word}."
        body = (
            f"entry:\n  %x: f32 = extract.f32 %v, 0:i64\n  %y: f32 = extract.f32 %v, 1:i64\n"
            f"  %z: f32 = extract.f32 %v, 2:i64\n  %w: f32 = extract.f32 %v, 3:i64\n"
            f"  %a: f32 = {op} %x, %y\n  %b: f32 = {op} %z, %w\n  %r: f32 = {op} %a, %b\n  ret %r"
        )
        return SynthSpec("cm5_simd", fn, [("%v", "f32x4")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))

    if kind == "vec4_geom":
        sub = rng.choice(["dist3", "proj3", "hadamard_fma"])
        if sub == "dist3":
            contract = "Return the 3D Euclidean distance between `f32x4` points %a and %b: `length3.f32(sub.f32x4 %a, %b)`."
            body = "entry:\n  %d: f32x4 = sub.f32x4 %a, %b\n  %r: f32 = length3.f32 %d\n  ret %r"
            return SynthSpec("cm5_simd", fn, [("%a", "f32x4"), ("%b", "f32x4")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        if sub == "proj3":
            contract = "Project 3D vector %a onto unit 3D vector %u: `mul.f32x4 %u, splat.f32x4(dot3.f32 %a, %u)`."
            body = (
                "entry:\n  %dp: f32 = dot3.f32 %a, %u\n  %sp: f32x4 = splat.f32x4 %dp\n"
                "  %r: f32x4 = mul.f32x4 %u, %sp\n  ret %r"
            )
            return SynthSpec("cm5_simd", fn, [("%a", "f32x4"), ("%u", "f32x4")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))
        contract = "Compute elementwise %a * %b + %c on `f32x4` vectors using `fma.f32x4`."
        body = "entry:\n  %r: f32x4 = fma.f32x4 %a, %b, %c\n  ret %r"
        return SynthSpec("cm5_simd", fn, [("%a", "f32x4"), ("%b", "f32x4"), ("%c", "f32x4")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))

    # f32x8_comb
    L, D, _ = _pick_labels(rng)
    eff = ("no_syscall", "no_alloc", "leaf")
    sub = rng.choice(["relu_copy", "abs_inplace", "clamp_copy", "lerp_copy"])
    if sub == "relu_copy":
        contract = "Compute dst[i] = max(a[i], 0.0:f32) for %n f32 elements (%n multiple of 8; use `f32x8`). No-op if %n <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  %z: f32x8 = splat.f32x8 0.0:f32\n  br %e, {D}, {L}(0:i64)\n"
            f"{L}(%i: i64):\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pd: ptr = ptradd.ptr %dst, %off\n"
            f"  %v: f32x8 = loadu.f32x8 %pa\n  %r: f32x8 = max.f32x8 %v, %z\n  storeu.f32x8 %pd, %r\n"
            f"  %i2: i64 = add.i64 %i, 8:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_simd", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))
    if sub == "abs_inplace":
        contract = "Replace a[i] = |a[i]| in place for %n f32 elements (%n multiple of 8; use `abs.f32x8`). No-op if %n <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, {D}, {L}(0:i64)\n"
            f"{L}(%i: i64):\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n"
            f"  %v: f32x8 = loadu.f32x8 %pa\n  %r: f32x8 = abs.f32x8 %v\n  storeu.f32x8 %pa, %r\n"
            f"  %i2: i64 = add.i64 %i, 8:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_simd", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))
    if sub == "clamp_copy":
        contract = "Compute dst[i] = clamp(a[i], %lo, %hi) for %n f32 elements (%n multiple of 8; use `f32x8`). No-op if %n <= 0."
        body = (
            f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  %lov: f32x8 = splat.f32x8 %lo\n  %hiv: f32x8 = splat.f32x8 %hi\n  br %e, {D}, {L}(0:i64)\n"
            f"{L}(%i: i64):\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pd: ptr = ptradd.ptr %dst, %off\n"
            f"  %v: f32x8 = loadu.f32x8 %pa\n  %c1: f32x8 = max.f32x8 %v, %lov\n  %r: f32x8 = min.f32x8 %c1, %hiv\n"
            f"  storeu.f32x8 %pd, %r\n  %i2: i64 = add.i64 %i, 8:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2), {D}\n{D}:\n  ret"
        )
        return SynthSpec("cm5_simd", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%n", "i64"), ("%lo", "f32"), ("%hi", "f32")], "void", eff, contract, body, _default_stub("void"))
    contract = "Compute dst[i] = a[i] + (b[i] - a[i]) * %t for %n f32 elements (%n multiple of 8; use `f32x8`). No-op if %n <= 0."
    body = (
        f"entry:\n  %e: bool = le.i64 %n, 0:i64\n  %tv: f32x8 = splat.f32x8 %t\n  br %e, {D}, {L}(0:i64)\n"
        f"{L}(%i: i64):\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n  %pd: ptr = ptradd.ptr %dst, %off\n"
        f"  %va: f32x8 = loadu.f32x8 %pa\n  %vb: f32x8 = loadu.f32x8 %pb\n  %df: f32x8 = sub.f32x8 %vb, %va\n"
        f"  %r: f32x8 = fma.f32x8 %df, %tv, %va\n  storeu.f32x8 %pd, %r\n"
        f"  %i2: i64 = add.i64 %i, 8:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, {L}(%i2), {D}\n{D}:\n  ret"
    )
    return SynthSpec("cm5_simd", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64"), ("%t", "f32")], "void", eff, contract, body, _default_stub("void"))


# ===========================================================================
# 5. Full `std/str.rig`, `std/mem.rig`, `std/vec.rig` Compositions
# ===========================================================================

def _gen_comp_std(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "cstr_starts_with", "cstr_contains_sub", "cstr_find_first_byte", "cstr_find_last_byte",
        "cstr_le_cmp", "cstr_hex_count", "slice_eq_exact", "slice_mem_copy_fill",
        "vec_reflect_scale", "vec_smoothstep_scalar", "vec_fract_sum4", "vec_box3_inside",
    ])
    fn = f"cm5_std_{kind}_{idx}"
    assert_no_eval_leakage(fn)

    if kind == "cstr_starts_with":
        contract = "Return 1:bool iff NUL-terminated C string %s starts with C string prefix %pre using `str_len` and `str_starts_with` from `std/str.rig`."
        body = (
            "entry:\n  %sn: i64 = call str_len(%s)\n  %pn: i64 = call str_len(%pre)\n"
            "  %r: bool = call str_starts_with(%s, %sn, %pre, %pn)\n  ret %r"
        )
        return SynthSpec(
            "cm5_std", fn, [("%s", "ptr"), ("%pre", "ptr")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_starts_with(%p: ptr, %n: i64, %pre: ptr, %pn: i64) -> bool effects [pure, no_alloc]",
            ),
        )
    if kind == "cstr_contains_sub":
        contract = "Return 1:bool iff NUL-terminated C string %hay contains C string %needle (`str_len`, `str_find` from `std/str.rig`)."
        body = (
            "entry:\n  %hn: i64 = call str_len(%hay)\n  %nn: i64 = call str_len(%needle)\n"
            "  %pos: i64 = call str_find(%hay, %hn, %needle, %nn)\n  %r: bool = ge.i64 %pos, 0:i64\n  ret %r"
        )
        return SynthSpec(
            "cm5_std", fn, [("%hay", "ptr"), ("%needle", "ptr")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_find(%hay: ptr, %hn: i64, %needle: ptr, %nn: i64) -> i64 effects [pure, no_alloc]",
            ),
        )
    if kind in ("cstr_find_first_byte", "cstr_find_last_byte"):
        helper = "str_find_byte" if kind == "cstr_find_first_byte" else "str_rfind_byte"
        word = "first" if kind == "cstr_find_first_byte" else "last"
        contract = f"Return the {word} 0-based index of byte %ch in C string %s, or -1:i64 if absent (use `str_len` and `{helper}` from `std/str.rig`)."
        body = f"entry:\n  %n: i64 = call str_len(%s)\n  %r: i64 = call {helper}(%s, %n, %ch)\n  ret %r"
        return SynthSpec(
            "cm5_std", fn, [("%s", "ptr"), ("%ch", "i64")], "i64", ("pure", "no_alloc"), contract, body, _default_stub("i64"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                f"fn {helper}(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
        )
    if kind == "cstr_le_cmp":
        op, desc = rng.choice([("le.i64", "<="), ("lt.i64", "<"), ("ge.i64", ">="), ("gt.i64", ">")])
        contract = f"Return 1:bool iff C string %a is lexicographically {desc} %b using `cstr_cmp` from `std/str.rig`."
        body = f"entry:\n  %c: i64 = call cstr_cmp(%a, %b)\n  %r: bool = {op} %c, 0:i64\n  ret %r"
        return SynthSpec(
            "cm5_std", fn, [("%a", "ptr"), ("%b", "ptr")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/str.rig",),
            helper_signatures=("fn cstr_cmp(%a: ptr, %b: ptr) -> i64 effects [pure, no_alloc, leaf]",),
        )
    if kind == "cstr_hex_count":
        contract = "Count how many bytes in C string %s are valid hexadecimal digits (`str_hex_digit(b) >= 0`) using `str_len` and `str_hex_digit` from `std/str.rig`."
        body = (
            "entry:\n  %n: i64 = call str_len(%s)\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %cnt: i64):\n  %p: ptr = ptradd.ptr %s, %i\n  %b: i64 = load8.i64 %p\n"
            "  %h: i64 = call str_hex_digit(%b)\n  %ok: bool = ge.i64 %h, 0:i64\n  %inc: i64 = zext.i64 %ok\n"
            "  %cnt2: i64 = add.i64 %cnt, %inc\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n"
            "  br %m, loop(%i2, %cnt2), done(%cnt2)\ndone(%r: i64):\n  ret %r"
        )
        return SynthSpec(
            "cm5_std", fn, [("%s", "ptr")], "i64", ("pure", "no_alloc"), contract, body, _default_stub("i64"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_hex_digit(%c: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
        )
    if kind == "slice_eq_exact":
        contract = "Return 1:bool iff byte slices (%a, %an) and (%b, %bn) have identical length and contents using `str_eq` from `std/str.rig`."
        body = "entry:\n  %r: bool = call str_eq(%a, %an, %b, %bn)\n  ret %r"
        return SynthSpec(
            "cm5_std", fn, [("%a", "ptr"), ("%an", "i64"), ("%b", "ptr"), ("%bn", "i64")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_eq(%a: ptr, %an: i64, %b: ptr, %bn: i64) -> bool effects [pure, no_alloc]",),
        )
    if kind == "slice_mem_copy_fill":
        contract = "Copy %n bytes from %src to %dst using `mem_copy`, then fill %pad trailing bytes at %dst + %n with %fill using `mem_set` (`std/mem.rig`)."
        body = (
            "entry:\n  call mem_copy(%dst, %src, %n)\n  %tail: ptr = ptradd.ptr %dst, %n\n"
            "  call mem_set(%tail, %fill, %pad)\n  ret"
        )
        return SynthSpec(
            "cm5_std", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%fill", "i64"), ("%pad", "i64")], "void", ("no_syscall", "no_alloc"), contract, body, _default_stub("void"),
            imports=("std/mem.rig",),
            helper_signatures=(
                "fn mem_copy(%dst: ptr, %src: ptr, %n: i64) -> void effects [no_syscall, no_alloc, leaf]",
                "fn mem_set(%dst: ptr, %byte: i64, %n: i64) -> void effects [no_syscall, no_alloc, leaf]",
            ),
        )
    if kind == "vec_reflect_scale":
        contract = "Reflect `f32x4` incident vector %d across normal %n using `vec_reflect` (`std/vec.rig`) and negate via `vec_neg`."
        body = "entry:\n  %rf: f32x4 = call vec_reflect(%d, %n)\n  %r: f32x4 = call vec_neg(%rf)\n  ret %r"
        return SynthSpec(
            "cm5_std", fn, [("%d", "f32x4"), ("%n", "f32x4")], "f32x4", ("pure",), contract, body, _default_stub("f32x4"),
            imports=("std/vec.rig",),
            helper_signatures=(
                "fn vec_reflect(%d: f32x4, %n: f32x4) -> f32x4 effects [pure, leaf]",
                "fn vec_neg(%v: f32x4) -> f32x4 effects [pure, leaf]",
            ),
        )
    if kind == "vec_smoothstep_scalar":
        contract = "Evaluate smoothstep(%e0, %e1, %x) across all lanes of `f32x4` %x by splatting scalar bounds %e0, %e1 and calling `vec_smoothstep` (`std/vec.rig`)."
        body = (
            "entry:\n  %v0: f32x4 = splat.f32x4 %e0\n  %v1: f32x4 = splat.f32x4 %e1\n"
            "  %r: f32x4 = call vec_smoothstep(%v0, %v1, %x)\n  ret %r"
        )
        return SynthSpec(
            "cm5_std", fn, [("%e0", "f32"), ("%e1", "f32"), ("%x", "f32x4")], "f32x4", ("pure",), contract, body, _default_stub("f32x4"),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_smoothstep(%e0: f32x4, %e1: f32x4, %x: f32x4) -> f32x4 effects [pure, leaf]",),
        )
    if kind == "vec_fract_sum4":
        contract = "Apply `vec_fract` (`std/vec.rig`) to %v and return the sum of all 4 lanes."
        body = (
            "entry:\n  %f: f32x4 = call vec_fract(%v)\n  %x: f32 = extract.f32 %f, 0:i64\n  %y: f32 = extract.f32 %f, 1:i64\n"
            "  %z: f32 = extract.f32 %f, 2:i64\n  %w: f32 = extract.f32 %f, 3:i64\n"
            "  %s1: f32 = add.f32 %x, %y\n  %s2: f32 = add.f32 %z, %w\n  %r: f32 = add.f32 %s1, %s2\n  ret %r"
        )
        return SynthSpec(
            "cm5_std", fn, [("%v", "f32x4")], "f32", ("pure",), contract, body, _default_stub("f32"),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_fract(%x: f32x4) -> f32x4 effects [pure, leaf]",),
        )
    # vec_box3_inside
    contract = "Return 1:bool iff 3D point %p is inside or on axis-aligned box with half-extents %b (`vec_box3(%p, %b) <= 0.0:f32`, `std/vec.rig`)."
    body = "entry:\n  %d: f32 = call vec_box3(%p, %b)\n  %r: bool = le.f32 %d, 0.0:f32\n  ret %r"
    return SynthSpec(
        "cm5_std", fn, [("%p", "f32x4"), ("%b", "f32x4")], "bool", ("pure",), contract, body, _default_stub("bool"),
        imports=("std/vec.rig",),
        helper_signatures=("fn vec_box3(%p: f32x4, %b: f32x4) -> f32 effects [pure]",),
    )


# ===========================================================================
# 6. Combinatorial 1D & 2D SPIR-V GPU `kernel fn`s
# ===========================================================================

def _gen_comp_gpu_kern(rng: random.Random, idx: int) -> tuple[SynthSpec, tuple[int, int, int]]:
    kind = rng.choice([
        "k1d_f32_clamp", "k1d_f32_lerp", "k1d_f32_fma3", "k1d_f32_leaky_relu",
        "k1d_i32_clamp", "k1d_i32_bitop", "k1d_i64_scale_add", "k1d_vec4_fma",
        "k2d_f32_scale_clamp", "k2d_f32_transpose", "k2d_i32_coord_fill",
    ])
    fn = f"cm5_kern_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    wg = rng.choice([(32, 1, 1), (64, 1, 1), (128, 1, 1)]) if "2d" not in kind else rng.choice([(8, 8, 1), (16, 16, 1)])

    if kind == "k1d_f32_clamp":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, store out[i] = clamp(inp[i], %lo, %hi) (`max.f32`/`min.f32`, 4-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 4:i64\n  %pi: ptr = ptradd.ptr %inp, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %v: f32 = load.f32 %pi\n  %c1: f32 = max.f32 %v, %lo\n  %r: f32 = min.f32 %c1, %hi\n"
            "  store.f32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%lo", "f32"), ("%hi", "f32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_f32_lerp":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] + (b[i] - a[i]) * %t (`fma.f32`, 4-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %va: f32 = load.f32 %pa\n  %vb: f32 = load.f32 %pb\n  %d: f32 = sub.f32 %vb, %va\n"
            "  %r: f32 = fma.f32 %d, %t, %va\n  store.f32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%t", "f32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_f32_fma3":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] * b[i] + c[i] (`fma.f32`, 4-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n"
            "  %pc: ptr = ptradd.ptr %c, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %va: f32 = load.f32 %pa\n  %vb: f32 = load.f32 %pb\n  %vc: f32 = load.f32 %pc\n"
            "  %r: f32 = fma.f32 %va, %vb, %vc\n  store.f32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%c", "ptr"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_f32_leaky_relu":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, store out[i] = inp[i] if inp[i] >= 0.0 else inp[i] * %alpha (`select.f32`, 4-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 4:i64\n  %pi: ptr = ptradd.ptr %inp, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %v: f32 = load.f32 %pi\n  %pos: bool = ge.f32 %v, 0.0:f32\n  %neg: f32 = mul.f32 %v, %alpha\n"
            "  %r: f32 = select.f32 %pos, %v, %neg\n  store.f32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%alpha", "f32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_i32_clamp":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, clamp signed `i32` inp[i] to [%lo, %hi] and store in out[i] (4-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 4:i64\n  %pi: ptr = ptradd.ptr %inp, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %v: i32 = load.i32 %pi\n  %lt: bool = lt.i32 %v, %lo\n  %c1: i32 = select.i32 %lt, %lo, %v\n"
            "  %gt: bool = gt.i32 %c1, %hi\n  %r: i32 = select.i32 %gt, %hi, %c1\n"
            "  store.i32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%lo", "i32"), ("%hi", "i32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_i32_bitop":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = (a[i] ^ b[i]) & %mask on `i32` buffers (4-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 4:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %va: i32 = load.i32 %pa\n  %vb: i32 = load.i32 %pb\n  %x: i32 = xor.i32 %va, %vb\n"
            "  %r: i32 = and.i32 %x, %mask\n  store.i32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%mask", "i32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_i64_scale_add":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, update buf[i] = buf[i] * %k + %i in place on `i64` buffer (8-byte stride). Return if %i >= %n."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %n\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr %buf, %off\n"
            "  %v: i64 = load.i64 %p\n  %vk: i64 = mul.i64 %v, %k\n  %r: i64 = add.i64 %vk, %i\n"
            "  store.i64 %p, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%buf", "ptr"), ("%k", "i64"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_vec4_fma":
        contract = "GPU kernel: for %i = global_id 0:i64 < %nvec, compute out[i] = a[i] * splat(%s) + b[i] on `f32x4` buffers (16-byte stride, `loadu.f32x4`/`storeu.f32x4`). Return if %i >= %nvec."
        body = (
            "entry:\n  %i: i64 = global_id 0:i64\n  %oob: bool = ge.i64 %i, %nvec\n  br %oob, done, work\n"
            "work:\n  %off: i64 = mul.i64 %i, 16:i64\n  %pa: ptr = ptradd.ptr %a, %off\n  %pb: ptr = ptradd.ptr %b, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %va: f32x4 = loadu.f32x4 %pa\n  %vb: f32x4 = loadu.f32x4 %pb\n  %sv: f32x4 = splat.f32x4 %s\n"
            "  %r: f32x4 = fma.f32x4 %va, %sv, %vb\n  storeu.f32x4 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%s", "f32"), ("%nvec", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k2d_f32_scale_clamp":
        contract = "2D GPU kernel: let %x = global_id 0:i64, %y = global_id 1:i64. If %x >= %w or %y >= %h return; else idx = %y * %w + %x and write max(inp[idx] * %gain, 0.0:f32) to out[idx] (f32, 4-byte stride)."
        body = (
            "entry:\n  %x: i64 = global_id 0:i64\n  %y: i64 = global_id 1:i64\n"
            "  %ox: bool = ge.i64 %x, %w\n  %oy: bool = ge.i64 %y, %h\n  %oob: bool = or.bool %ox, %oy\n  br %oob, done, work\n"
            "work:\n  %yw: i64 = mul.i64 %y, %w\n  %idx: i64 = add.i64 %yw, %x\n  %off: i64 = mul.i64 %idx, 4:i64\n"
            "  %pi: ptr = ptradd.ptr %inp, %off\n  %po: ptr = ptradd.ptr %out, %off\n"
            "  %v: f32 = load.f32 %pi\n  %vg: f32 = mul.f32 %v, %gain\n  %r: f32 = max.f32 %vg, 0.0:f32\n"
            "  store.f32 %po, %r\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%gain", "f32"), ("%w", "i64"), ("%h", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k2d_f32_transpose":
        contract = "2D GPU kernel: transpose %h x %w f32 matrix %inp into %w x %h matrix %out. Let %x = global_id 0:i64, %y = global_id 1:i64; if %x >= %w or %y >= %h return; else out[%x * %h + %y] = inp[%y * %w + %x] (4-byte stride)."
        body = (
            "entry:\n  %x: i64 = global_id 0:i64\n  %y: i64 = global_id 1:i64\n"
            "  %ox: bool = ge.i64 %x, %w\n  %oy: bool = ge.i64 %y, %h\n  %oob: bool = or.bool %ox, %oy\n  br %oob, done, work\n"
            "work:\n  %si0: i64 = mul.i64 %y, %w\n  %si: i64 = add.i64 %si0, %x\n  %so: i64 = mul.i64 %si, 4:i64\n"
            "  %di0: i64 = mul.i64 %x, %h\n  %di: i64 = add.i64 %di0, %y\n  %do: i64 = mul.i64 %di, 4:i64\n"
            "  %pi: ptr = ptradd.ptr %inp, %so\n  %po: ptr = ptradd.ptr %out, %do\n"
            "  %v: f32 = load.f32 %pi\n  store.f32 %po, %v\n  br done\ndone:\n  ret"
        )
        return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%w", "i64"), ("%h", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    # k2d_i32_coord_fill
    contract = "2D GPU kernel: let %x = global_id 0:i64, %y = global_id 1:i64. If %x >= %w or %y >= %h return; else idx = %y * %w + %x and write trunc.i32(%x + %y * %k) to `i32` buffer %out (4-byte stride)."
    body = (
        "entry:\n  %x: i64 = global_id 0:i64\n  %y: i64 = global_id 1:i64\n"
        "  %ox: bool = ge.i64 %x, %w\n  %oy: bool = ge.i64 %y, %h\n  %oob: bool = or.bool %ox, %oy\n  br %oob, done, work\n"
        "work:\n  %yw: i64 = mul.i64 %y, %w\n  %idx: i64 = add.i64 %yw, %x\n  %off: i64 = mul.i64 %idx, 4:i64\n"
        "  %po: ptr = ptradd.ptr %out, %off\n  %yk: i64 = mul.i64 %y, %k\n  %val64: i64 = add.i64 %x, %yk\n"
        "  %val32: i32 = trunc.i32 %val64\n  store.i32 %po, %val32\n  br done\ndone:\n  ret"
    )
    return SynthSpec("cm5_kern", fn, [("%out", "ptr"), ("%k", "i64"), ("%w", "i64"), ("%h", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg


def _verify_chunk(
    items: list[tuple[SynthSpec, tuple[int, int, int] | None, bool, int]],
    rigc_bin_str: str,
) -> tuple[list[dict[str, Any]], int, int]:
    rigc_bin = Path(rigc_bin_str)
    recs: list[dict[str, Any]] = []
    ok_c = 0
    fail_c = 0
    with tempfile.TemporaryDirectory(prefix="rigai_cm5_") as tmp:
        td = Path(tmp)
        for i, (spec, wg, do_rep, seed) in enumerate(items):
            rng = random.Random(seed)
            src = _render_spec_file(spec, spec.body, workgroup=wg)
            f = td / f"c_{i}.rig"
            f.write_text(src, encoding="utf-8")
            entry = ensure_entry_wrapper(td, f)
            comp = compile_rig(rigc_bin, entry, td / f"b_{i}", stack_guard=True)
            if not comp.ok:
                fail_c += 1
                continue
            ok_c += 1
            ctx1 = _make_ctx(spec, spec.stub_body, attempt=1, workgroup=wg)
            ans = f"```rig\n{spec.body.strip()}\n```"
            recs.append(_rec(spec, ctx1, ans, "implement"))

            if do_rep:
                if rng.random() < 0.60:
                    cor = _inject_compile_bug(spec.body, spec, rng)
                    if cor is not None:
                        bad_b, tag = cor
                        bad_src = _render_spec_file(spec, bad_b, workgroup=wg)
                        bf = td / f"bad_{i}.rig"
                        bf.write_text(bad_src, encoding="utf-8")
                        bc = compile_rig(rigc_bin, ensure_entry_wrapper(td, bf), td / f"bb_{i}", stack_guard=True)
                        if not bc.ok and bc.diagnostic:
                            d = bc.diagnostic
                            es = None
                            if isinstance(d.get("line"), int):
                                bl = file_line_to_body_line(bad_src, spec.fn_name, d["line"])
                                es = extract_ssa_backward_slice(bad_b, bl, hops=2)
                            fb = RepairFeedback(
                                kind="compile_error",
                                summary=f"rigc rejected patch with '{d.get('err')}' at line {d.get('line')}",
                                diagnostic=d,
                                source_excerpt=bc.source_excerpt,
                                failed_body=bad_b,
                                error_slice=es,
                            )
                            # Upgrade 1: keep Attempt 1's immutable original stub as current_function_source!
                            recs.append(_rec(spec, _make_ctx(spec, spec.stub_body, attempt=2, feedback=fb, workgroup=wg), ans, f"repair_compile_{tag}"))
                else:
                    sem = _inject_semantic_bug(spec.body, spec, rng)
                    if sem is not None:
                        bad_b, tag, fbs = sem
                        bf = td / f"sem_{i}.rig"
                        bf.write_text(_render_spec_file(spec, bad_b, workgroup=wg), encoding="utf-8")
                        bc = compile_rig(rigc_bin, ensure_entry_wrapper(td, bf), td / f"bs_{i}", stack_guard=True)
                        if bc.ok:
                            fb = RepairFeedback(kind="oracle_mismatch", summary=fbs, failed_body=bad_b)
                            recs.append(_rec(spec, _make_ctx(spec, spec.stub_body, attempt=2, feedback=fb, workgroup=wg), ans, f"repair_semantic_{tag}"))
    return recs, ok_c, fail_c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rig_sft_v5_comp.jsonl")
    ap.add_argument("--seed", type=int, default=202699)
    ap.add_argument("--n-scan", type=int, default=4500)
    ap.add_argument("--n-mut", type=int, default=3500)
    ap.add_argument("--n-cfg", type=int, default=3500)
    ap.add_argument("--n-fp", type=int, default=3000)
    ap.add_argument("--n-std", type=int, default=2500)
    ap.add_argument("--n-kern", type=int, default=2500)
    ap.add_argument("--repair-frac", type=float, default=0.40)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--rigc-bin", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()

    work: list[tuple[SynthSpec, tuple[int, int, int] | None, bool, int]] = []
    idx = 0
    for _ in range(args.n_scan):
        idx += 1
        work.append((_gen_comp_mem_scan(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_mut):
        idx += 1
        work.append((_gen_comp_mem_mut(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_cfg):
        idx += 1
        work.append((_gen_comp_cfg(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_fp):
        idx += 1
        work.append((_gen_comp_fp_simd(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_std):
        idx += 1
        work.append((_gen_comp_std(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_kern):
        idx += 1
        sp, wg = _gen_comp_gpu_kern(rng, idx)
        work.append((sp, wg, rng.random() < args.repair_frac, rng.randint(1, 10**9)))

    chunks = [work[i : i + 250] for i in range(0, len(work), 250)]
    all_recs: list[dict[str, Any]] = []
    tot_ok = 0
    tot_fail = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_verify_chunk, ch, str(rigc_bin)) for ch in chunks]
        for fut in concurrent.futures.as_completed(futs):
            recs, oc, fc = fut.result()
            all_recs.extend(recs)
            tot_ok += oc
            tot_fail += fc

    for r in all_recs:
        assert r["fn_name"] not in FORBIDDEN_EVAL_NAMES_V3

    rng.shuffle(all_recs)
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in all_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    fam_c: dict[str, int] = {}
    sub_c: dict[str, int] = {}
    for r in all_recs:
        fam_c[r["family"]] = fam_c.get(r["family"], 0) + 1
        sk = "repair_compile" if r["subkind"].startswith("repair_compile") else ("repair_semantic" if r["subkind"].startswith("repair_semantic") else r["subkind"])
        sub_c[sk] = sub_c.get(sk, 0) + 1

    man = {
        "out": str(out_p),
        "total_records": len(all_recs),
        "verified_specs_ok": tot_ok,
        "verified_specs_failed": tot_fail,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "family_counts": fam_c,
        "subkind_counts": sub_c,
    }
    out_p.with_name(out_p.stem + "_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
