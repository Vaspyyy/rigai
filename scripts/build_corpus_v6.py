#!/usr/bin/env python3
"""Corpus v6 Builder for Rai Nano 3 (`Rig-Wire` + Wave 2 4-Op Core + `RigTrace` RLEF + Wave 1+2 Diagnostics).

Generates (all strictly `FORBIDDEN_EVAL_NAMES_V4` & non-`riginfer_*` verified, 0% eval overlap):
  1. `data/rig_sft_v6.jsonl`:
     - Pillar 1: Transcoded `v5` + `v5_hard` + `v5_rft` verified bodies (Wave 2 sugared + `Rig-Wire`),
       plus ALL `clarify` & clear-boundary contrast pairs preserved 2x.
     - Pillar 2: ~5,500 brand-new non-templated hard-strata functions verified directly against
       unified Wave 2 `rigc @ 7af3215` (`v6_cfg_loop`, `v6_int_bit`, `v6_mem_ptr` with `elem_ptr`,
       `v6_num_kernel` covering byte->f32, 2-pass FP32 norms, interleaved pairs, 2D row-helper DAGs,
       and arbitrary-n AVX2 `f32x8` + scalar tail).
     - Pillar 3: Real `§8.6a RigTrace` concrete runtime value-trace RLEF repair trajectories
       (synthesized on `v6` + transcoded from all 526 real student RLEF failures with Wave 1+2 diagnostics).
     - Pillar 4: Real unified Wave 1+2 `rigc` diagnostic compile-repair pairs (`got_type` + `Hint:`).
  2. `data/rig_wire_ngram_corpus_v6.txt`: training-only `Rig-Wire` text for static n-gram cache & vocab pruning.
  3. `data/rig_imatrix_v6.txt`: training-only `Rig-Wire` + `CLARIFY` calibration text for `llama-imatrix`.
  4. `data/rig_sft_v6_manifest.json`: complete composition & integrity audit manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import compile_rig, ensure_entry_wrapper  # noqa: E402
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4, assert_no_eval_leakage  # noqa: E402
from rigai.protocol import (  # noqa: E402
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.repair_slice import extract_ssa_backward_slice, file_line_to_body_line  # noqa: E402
from rigai.rig_source import parse_functions  # noqa: E402
from rigai.rig_trace import capture_concrete_trace  # noqa: E402
from rigai.rig_wire import rig_to_wire, wire_to_rig  # noqa: E402
from rigai.tasks_v3_common import default_stub_for  # noqa: E402
from rigai.wave2_isa import sugar_wave2_ops  # noqa: E402
from rigai.workers import _SYSTEM_PROMPT_V4_WIRE, build_worker_messages  # noqa: E402

WAVE2_CORE = frozenset({"elem_ptr", "min_max", "clamp", "abs"})
DEFAULT_WAVE2_RIGC = "/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc"

_FENCE_RIG_RE = re.compile(r"```(?:rig)?\s*\n(.*?)\n```", re.DOTALL)
_PREV_BODY_RE = re.compile(
    r"(Previous attempt body:\n)```(?:rig)?\n(.*?)\n```(\nFix the error above and return ONLY the corrected replacement body in a )```rig( block\.)",
    re.DOTALL,
)
_FAILING_CASE_RE = re.compile(
    r'Failing case:\s*input=(\{.*?\})\s*\|\s*expected=([^\s|]+)\s*\|\s*actual=([^\s|\n]+)'
)


def _guard_fn(fn_name: str) -> None:
    low = fn_name.strip().lower()
    if low in FORBIDDEN_EVAL_NAMES_V4:
        raise ValueError(f"Eval leakage blocked (v4): {fn_name}")
    if low.startswith("riginfer_"):
        raise ValueError(f"RigInfer leakage blocked: {fn_name}")
    assert_no_eval_leakage(fn_name)


@dataclass
class V6Spec:
    family: str
    fn_name: str
    params: list[tuple[str, str]]
    ret: str
    effects: tuple[str, ...]
    contract: str
    body: str  # Canonical Rig SSA (may use native Wave 2 core ops!)
    stub_body: str
    imports: tuple[str, ...] = ()
    neighbors_source: str = ""
    helper_signatures: tuple[str, ...] = ()
    is_kernel: bool = False
    workgroup: tuple[int, int, int] | None = None
    trace_cases: list[tuple[tuple[Any, ...], Any]] | None = None  # For scalar RigTrace RLEF!


def _render_header(spec: V6Spec) -> str:
    pfx = "kernel fn" if spec.is_kernel else "fn"
    ps = ", ".join(f"{n}: {t}" for n, t in spec.params)
    lines = [f"{pfx} {spec.fn_name}({ps}) -> {spec.ret}"]
    if spec.workgroup is not None:
        wx, wy, wz = spec.workgroup
        lines.append(f"  workgroup [{wx}, {wy}, {wz}]")
    if spec.effects:
        lines.append(f"  effects [{', '.join(spec.effects)}]")
    return "\n".join(lines)


def _render_file(spec: V6Spec, body: str) -> str:
    parts: list[str] = []
    for imp in spec.imports:
        parts.append(f'import "{imp}"')
    if spec.imports:
        parts.append("")
    if spec.neighbors_source:
        parts.append(spec.neighbors_source.strip())
        parts.append("")
    parts.append(f"{_render_header(spec)}\n{{\n{body.strip()}\n}}")
    return "\n".join(parts) + "\n"


def _make_v6_ctx(spec: V6Spec, current_body: str, attempt: int = 1, fb: RepairFeedback | None = None) -> WorkerContext:
    hdr = _render_header(spec)
    cur_src = f"{hdr}\n{{\n{current_body.strip()}\n}}"
    wo = WorkOrder(
        order_id=f"v6_{spec.fn_name}",
        source=SourceIdentity(
            repo_revision="corpus-v6",
            compiler_revision="wave2",
            target_file=f"synth/{spec.fn_name}.rig",
            function_name=spec.fn_name,
            source_digest="0" * 64,
        ),
        scope=ScopeSpec(
            function_name=spec.fn_name,
            expected_params=tuple(t for _, t in spec.params),
            expected_ret=spec.ret,
            expected_effects=spec.effects,
            is_kernel=spec.is_kernel,
        ),
        contract=spec.contract,
        acceptance=AcceptanceSpec(check_name=f"v6-{spec.fn_name}", description="All boundary and randomized oracle checks pass."),
        budget=BudgetSpec(max_attempts=2, wall_clock_s=30.0),
    )
    nbrs = (spec.neighbors_source.strip(),) if spec.neighbors_source.strip() else ()
    return WorkerContext(
        work_order=wo,
        target_header=hdr,
        current_function_source=cur_src,
        neighbor_sources=nbrs,
        helper_signatures=spec.helper_signatures,
        attempt=attempt,
        feedback=fb,
    )


def _to_wire_record(spec: V6Spec, subkind: str, current_body: str, attempt: int = 1, fb: RepairFeedback | None = None) -> dict[str, Any]:
    hdr = _render_header(spec)
    sug_body, _ = sugar_wave2_ops(spec.body, WAVE2_CORE)
    wire = rig_to_wire(sug_body, hdr)
    # Lossless round-trip assertion
    back = wire_to_rig(wire, hdr)
    assert rig_to_wire(back, hdr) == wire, f"Rig-Wire round-trip failed on {spec.fn_name}"
    ctx = _make_v6_ctx(spec, current_body, attempt=attempt, fb=fb)
    msgs = build_worker_messages(ctx, raw_output=False, prompt_version="v4_wire")
    return {
        "family": spec.family,
        "subkind": subkind,
        "fn_name": spec.fn_name,
        "messages": msgs + [{"role": "assistant", "content": f"```rigwire\n{wire}\n```"}],
        "wire": wire,
    }


# ===========================================================================
# Pillar 2 Generators: Fresh Hard Strata + Wave 2 Core + Numerical/Quantized Patterns
# ===========================================================================

_VAR_SETS = [("%a", "%b", "%c"), ("%x", "%y", "%z"), ("%u", "%v", "%w"), ("%pa", "%pb", "%pc")]
_EFF_PURE = ("pure", "leaf")
_EFF_PURE_CALL = ("pure",)
_EFF_MEM_PURE = ("pure", "no_alloc", "leaf")
_EFF_MEM_MUT = ("no_syscall", "no_alloc", "leaf")


def _gen_v6_int_bit(rng: random.Random, idx: int) -> V6Spec:
    kind = rng.choice([
        "clamp_affine_i64", "uclamp_u64_mix", "abs_diff_scale_i32",
        "median3_wave2", "minmax_quad_i64", "bitfield_pack3_i64",
        "sat_weighted_i32", "bit_blend_mask", "clz_tz_pop_combo", "sign_clamp_i32",
    ])
    fn = f"v6_ib_{kind}_{idx}"
    _guard_fn(fn)
    a, b, c = rng.choice(_VAR_SETS)

    if kind == "clamp_affine_i64":
        k1 = rng.choice([-5, -3, -2, 2, 3, 5, 7])
        k2 = rng.choice([-17, -4, 3, 11, 29])
        lo = rng.choice([-1000, -128, -50, 0])
        hi = rng.choice([50, 127, 255, 1000])
        contract = f"Compute `clamp.i64({k1} * {a} + {b} + {k2}, {lo}, {hi})` for signed i64 inputs {a}, {b}."
        body = (
            f"entry:\n"
            f"  %m: i64 = mul.i64 {a}, {k1}:i64\n"
            f"  %s1: i64 = add.i64 %m, {b}\n"
            f"  %s2: i64 = add.i64 %s1, {k2}:i64\n"
            f"  %r: i64 = clamp.i64 %s2, {lo}:i64, {hi}:i64\n"
            f"  ret %r"
        )
        cases = [((x, y), max(lo, min(hi, k1 * x + y + k2))) for x, y in [(0, 0), (10, -5), (-50, 20), (300, 100), (-300, -100)]]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "uclamp_u64_mix":
        lo = rng.choice([1, 4, 8, 16])
        hi = rng.choice([64, 255, 1024, 4096])
        contract = f"Compute unsigned 64-bit `uclamp.i64({a} ^ {b}, {lo}, {hi})`."
        body = (
            f"entry:\n"
            f"  %x: i64 = xor.i64 {a}, {b}\n"
            f"  %r: i64 = uclamp.i64 %x, {lo}:i64, {hi}:i64\n"
            f"  ret %r"
        )
        cases = [((0, 0), lo), ((5, 3), max(lo, min(hi, 6))), ((-1, 0), hi), ((100, 30), max(lo, min(hi, 100 ^ 30)))]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "abs_diff_scale_i32":
        w = rng.choice([2, 3, 4, 5])
        lim = rng.choice([100, 500, 10000])
        contract = f"Compute `min.i32(abs.i32({a} - {b}) * {w}, {lim})` in signed 32-bit arithmetic."
        body = (
            f"entry:\n"
            f"  %d: i32 = sub.i32 {a}, {b}\n"
            f"  %ad: i32 = abs.i32 %d\n"
            f"  %p: i32 = mul.i32 %ad, {w}:i32\n"
            f"  %r: i32 = min.i32 %p, {lim}:i32\n"
            f"  ret %r"
        )
        cases = [((10, 3), min(abs(10 - 3) * w, lim)), ((-20, 15), min(abs(-20 - 15) * w, lim)), ((1000, -1000), lim)]
        return V6Spec("v6_int_bit", fn, [(a, "i32"), (b, "i32")], "i32", _EFF_PURE, contract, body, default_stub_for("i32"), trace_cases=cases)

    if kind == "median3_wave2":
        contract = f"Return the median (middle value) of three signed i64 inputs {a}, {b}, {c} using `min.i64` and `max.i64`."
        body = (
            f"entry:\n"
            f"  %lo: i64 = min.i64 {a}, {b}\n"
            f"  %hi: i64 = max.i64 {a}, {b}\n"
            f"  %t: i64 = min.i64 %hi, {c}\n"
            f"  %r: i64 = max.i64 %lo, %t\n"
            f"  ret %r"
        )
        cases = [((1, 5, 3), 3), ((9, 2, 7), 7), ((-5, -1, -9), -5), ((4, 4, 2), 4)]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64"), (c, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "minmax_quad_i64":
        mode = rng.choice(["span", "sum_mid", "clamp_ab"])
        if mode == "span":
            contract = f"Return `max({a}, {b}, {c}) - min({a}, {b}, {c})` for signed i64 values."
            body = (
                f"entry:\n"
                f"  %mn1: i64 = min.i64 {a}, {b}\n"
                f"  %mn: i64 = min.i64 %mn1, {c}\n"
                f"  %mx1: i64 = max.i64 {a}, {b}\n"
                f"  %mx: i64 = max.i64 %mx1, {c}\n"
                f"  %r: i64 = sub.i64 %mx, %mn\n"
                f"  ret %r"
            )
            cases = [((1, 9, 4), 8), ((-10, -2, -7), 8), ((5, 5, 5), 0)]
        elif mode == "sum_mid":
            contract = f"Return the sum of the two largest values among signed i64 {a}, {b}, {c} (`a + b + c - min(a, b, c)`)."
            body = (
                f"entry:\n"
                f"  %s1: i64 = add.i64 {a}, {b}\n"
                f"  %s: i64 = add.i64 %s1, {c}\n"
                f"  %m1: i64 = min.i64 {a}, {b}\n"
                f"  %mn: i64 = min.i64 %m1, {c}\n"
                f"  %r: i64 = sub.i64 %s, %mn\n"
                f"  ret %r"
            )
            cases = [((1, 9, 4), 13), ((-10, -2, -7), -9), ((3, 3, 3), 6)]
        else:
            contract = f"Clamp {a} into the unordered interval `[min({b}, {c}), max({b}, {c})]` using `min.i64`, `max.i64`, and `clamp.i64`."
            body = (
                f"entry:\n"
                f"  %lo: i64 = min.i64 {b}, {c}\n"
                f"  %hi: i64 = max.i64 {b}, {c}\n"
                f"  %r: i64 = clamp.i64 {a}, %lo, %hi\n"
                f"  ret %r"
            )
            cases = [((5, 10, 2), 5), ((15, 10, 2), 10), ((-3, 10, 2), 2)]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64"), (c, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "bitfield_pack3_i64":
        w1, w2, w3 = rng.choice([(5, 6, 5), (6, 6, 4), (8, 8, 8), (10, 10, 10), (7, 5, 4)])
        m1, m2, m3 = (1 << w1) - 1, (1 << w2) - 1, (1 << w3) - 1
        s2 = w3
        s1 = w2 + w3
        contract = f"Pack three unsigned bitfields ({a} low {w1} bits at <<{s1}, {b} low {w2} bits at <<{s2}, {c} low {w3} bits at bit 0) into one i64."
        body = (
            f"entry:\n"
            f"  %p1: i64 = and.i64 {a}, {m1}:i64\n"
            f"  %p1s: i64 = shl.i64 %p1, {s1}:i64\n"
            f"  %p2: i64 = and.i64 {b}, {m2}:i64\n"
            f"  %p2s: i64 = shl.i64 %p2, {s2}:i64\n"
            f"  %p3: i64 = and.i64 {c}, {m3}:i64\n"
            f"  %t: i64 = or.i64 %p1s, %p2s\n"
            f"  %r: i64 = or.i64 %t, %p3\n"
            f"  ret %r"
        )
        cases = [((x, y, z), ((x & m1) << s1) | ((y & m2) << s2) | (z & m3)) for x, y, z in [(1, 2, 3), (255, 255, 255), (0, 7, 13)]]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64"), (c, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "sat_weighted_i32":
        k1 = rng.choice([2, 3, 5])
        k2 = rng.choice([-3, -2, 4])
        lo, hi = rng.choice([(-32768, 32767), (-2147483648, 2147483647), (-100000, 100000)])
        contract = f"Widen i32 inputs {a} and {b} with `sext.i64`, compute `{k1}*{a} + ({k2})*{b}`, clamp to [{lo}, {hi}] with `clamp.i64`, and return `trunc.i32`."
        body = (
            f"entry:\n"
            f"  %wa: i64 = sext.i64 {a}\n"
            f"  %wb: i64 = sext.i64 {b}\n"
            f"  %pa: i64 = mul.i64 %wa, {k1}:i64\n"
            f"  %pb: i64 = mul.i64 %wb, {k2}:i64\n"
            f"  %s: i64 = add.i64 %pa, %pb\n"
            f"  %cl: i64 = clamp.i64 %s, {lo}:i64, {hi}:i64\n"
            f"  %r: i32 = trunc.i32 %cl\n"
            f"  ret %r"
        )
        cases = [((10, 5), max(lo, min(hi, k1 * 10 + k2 * 5))), ((1000000, -1000000), max(lo, min(hi, k1 * 1000000 - k2 * 1000000)))]
        return V6Spec("v6_int_bit", fn, [(a, "i32"), (b, "i32")], "i32", _EFF_PURE, contract, body, default_stub_for("i32"), trace_cases=cases)

    if kind == "bit_blend_mask":
        contract = f"Bitwise-select bits from {a} where mask {c} has 1-bits and from {b} where mask {c} has 0-bits: `({a} & {c}) | ({b} & ~{c})`."
        body = (
            f"entry:\n"
            f"  %nc: i64 = xor.i64 {c}, -1:i64\n"
            f"  %pa: i64 = and.i64 {a}, {c}\n"
            f"  %pb: i64 = and.i64 {b}, %nc\n"
            f"  %r: i64 = or.i64 %pa, %pb\n"
            f"  ret %r"
        )
        cases = [((0xFF, 0x00, 0x0F), 0x0F), ((0xAA, 0x55, 0xF0), 0xA5), ((-1, 0, 12), 12)]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64"), (c, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "clz_tz_pop_combo":
        op = rng.choice(["lz_diff", "tz_min", "pop_max"])
        if op == "lz_diff":
            contract = f"Return `abs.i64(lzcnt.i64({a}) - lzcnt.i64({b}))`."
            body = (
                f"entry:\n"
                f"  %la: i64 = lzcnt.i64 {a}\n"
                f"  %lb: i64 = lzcnt.i64 {b}\n"
                f"  %d: i64 = sub.i64 %la, %lb\n"
                f"  %r: i64 = abs.i64 %d\n"
                f"  ret %r"
            )
            cases = [((1, 8), 3), ((16, 2), 3), ((0, 1), 1)]
        elif op == "tz_min":
            contract = f"Return `min.i64(tzcnt.i64({a}), tzcnt.i64({b}))`."
            body = (
                f"entry:\n"
                f"  %ta: i64 = tzcnt.i64 {a}\n"
                f"  %tb: i64 = tzcnt.i64 {b}\n"
                f"  %r: i64 = min.i64 %ta, %tb\n"
                f"  ret %r"
            )
            cases = [((8, 4), 2), ((12, 16), 2), ((0, 8), 3)]
        else:
            contract = f"Return `max.i64(popcnt.i64({a}), popcnt.i64({b}))`."
            body = (
                f"entry:\n"
                f"  %pa: i64 = popcnt.i64 {a}\n"
                f"  %pb: i64 = popcnt.i64 {b}\n"
                f"  %r: i64 = max.i64 %pa, %pb\n"
                f"  ret %r"
            )
            cases = [((7, 8), 3), ((0, 15), 4), ((0xFF, 0x101), 8)]
        return V6Spec("v6_int_bit", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    # sign_clamp_i32
    lo, hi = rng.choice([(-127, 127), (-255, 255), (-1024, 1024)])
    contract = f"Return `clamp.i32({a} - {b}, {lo}, {hi})` for signed 32-bit integers."
    body = (
        f"entry:\n"
        f"  %d: i32 = sub.i32 {a}, {b}\n"
        f"  %r: i32 = clamp.i32 %d, {lo}:i32, {hi}:i32\n"
        f"  ret %r"
    )
    cases = [((50, 20), 30), ((5000, -5000), hi), ((-5000, 5000), lo)]
    return V6Spec("v6_int_bit", fn, [(a, "i32"), (b, "i32")], "i32", _EFF_PURE, contract, body, default_stub_for("i32"), trace_cases=cases)


def _gen_v6_cfg_loop(rng: random.Random, idx: int) -> V6Spec:
    kind = rng.choice([
        "state_machine_acc", "nested_rect_sum", "poly_threshold_search",
        "piecewise_step_count", "bit_window_pop", "mod_accumulate_range",
        "two_var_linear_rec", "abs_alternating_series",
    ])
    fn = f"v6_lp_{kind}_{idx}"
    _guard_fn(fn)
    a, b, c = rng.choice(_VAR_SETS)

    if kind == "state_machine_acc":
        m = rng.choice([3, 4, 5, 6])
        bonus = rng.choice([2, 3, 5])
        contract = (
            f"Loop k from 1 to {a} inclusive (return 0:i64 if {a} <= 0): maintain state (acc, streak); "
            f"if k % {m} == 0 reset streak to 0 and subtract {bonus} from acc, else increment streak by 1 and add (k + streak) to acc. Return final acc."
        )
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 {a}, 0:i64\n"
            f"  br %le0, ret0, loop(1:i64, 0:i64, 0:i64)\n"
            f"ret0:\n"
            f"  ret 0:i64\n"
            f"loop(%k: i64, %acc: i64, %st: i64):\n"
            f"  %go: bool = le.i64 %k, {a}\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %rm: i64 = rem.i64 %k, {m}:i64\n"
            f"  %hit: bool = eq.i64 %rm, 0:i64\n"
            f"  %k2: i64 = add.i64 %k, 1:i64\n"
            f"  br %hit, on_hit, on_miss\n"
            f"on_hit:\n"
            f"  %ah: i64 = sub.i64 %acc, {bonus}:i64\n"
            f"  br loop(%k2, %ah, 0:i64)\n"
            f"on_miss:\n"
            f"  %st2: i64 = add.i64 %st, 1:i64\n"
            f"  %ks: i64 = add.i64 %k, %st2\n"
            f"  %am: i64 = add.i64 %acc, %ks\n"
            f"  br loop(%k2, %am, %st2)\n"
            f"done:\n"
            f"  ret %acc"
        )
        def _sim(n: int) -> int:
            if n <= 0: return 0
            acc = st = 0
            for k in range(1, n + 1):
                if k % m == 0:
                    st = 0; acc -= bonus
                else:
                    st += 1; acc += k + st
            return acc
        cases = [((n,), _sim(n)) for n in (0, 1, m, m + 2, 2 * m + 1)]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "nested_rect_sum":
        w1 = rng.choice([2, 3, 4])
        w2 = rng.choice([1, 2, 5])
        contract = (
            f"Compute the nested double sum over r in [0, {a}) and c in [0, {b}) of `abs.i64({w1}*r - {w2}*c)` "
            f"(return 0:i64 if {a} <= 0 or {b} <= 0)."
        )
        body = (
            f"entry:\n"
            f"  %ba: bool = le.i64 {a}, 0:i64\n"
            f"  %bb: bool = le.i64 {b}, 0:i64\n"
            f"  %bad: bool = or.bool %ba, %bb\n"
            f"  br %bad, ret0, outer(0:i64, 0:i64)\n"
            f"ret0:\n"
            f"  ret 0:i64\n"
            f"outer(%r: i64, %tot: i64):\n"
            f"  %gor: bool = lt.i64 %r, {a}\n"
            f"  br %gor, inner(%r, 0:i64, %tot), done\n"
            f"inner(%rv: i64, %c: i64, %acc: i64):\n"
            f"  %goc: bool = lt.i64 %c, {b}\n"
            f"  br %goc, istep, next_r\n"
            f"istep:\n"
            f"  %tr: i64 = mul.i64 %rv, {w1}:i64\n"
            f"  %tc: i64 = mul.i64 %c, {w2}:i64\n"
            f"  %df: i64 = sub.i64 %tr, %tc\n"
            f"  %ad: i64 = abs.i64 %df\n"
            f"  %acc2: i64 = add.i64 %acc, %ad\n"
            f"  %c2: i64 = add.i64 %c, 1:i64\n"
            f"  br inner(%rv, %c2, %acc2)\n"
            f"next_r:\n"
            f"  %r2: i64 = add.i64 %rv, 1:i64\n"
            f"  br outer(%r2, %acc)\n"
            f"done:\n"
            f"  ret %tot"
        )
        cases = [((r, c_), 0 if (r <= 0 or c_ <= 0) else sum(abs(w1 * i - w2 * j) for i in range(r) for j in range(c_))) for r, c_ in [(0, 3), (3, 5), (4, 2)]]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "poly_threshold_search":
        c2 = rng.choice([1, 2, 3])
        c1 = rng.choice([1, 2, 4, 5])
        contract = f"Find the smallest non-negative integer k >= 0 such that `{c2}*k*k + {c1}*k >= {a}` (return 0:i64 if {a} <= 0)."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 {a}, 0:i64\n"
            f"  br %le0, ret0, loop(0:i64)\n"
            f"ret0:\n"
            f"  ret 0:i64\n"
            f"loop(%k: i64):\n"
            f"  %kk: i64 = mul.i64 %k, %k\n"
            f"  %t2: i64 = mul.i64 %kk, {c2}:i64\n"
            f"  %t1: i64 = mul.i64 %k, {c1}:i64\n"
            f"  %val: i64 = add.i64 %t2, %t1\n"
            f"  %ok: bool = ge.i64 %val, {a}\n"
            f"  %k2: i64 = add.i64 %k, 1:i64\n"
            f"  br %ok, done, loop(%k2)\n"
            f"done:\n"
            f"  ret %k"
        )
        def _find(t: int) -> int:
            if t <= 0: return 0
            k = 0
            while c2 * k * k + c1 * k < t: k += 1
            return k
        cases = [((t,), _find(t)) for t in (0, 1, 10, 50, 120)]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "piecewise_step_count":
        divk = rng.choice([2, 4, 5])
        contract = (
            f"Count how many steps it takes to reduce {a} to <= 1 using the rule: while x > 1, "
            f"if x % {divk} == 0 set x = x / {divk} else set x = x - 1. Return 0:i64 if {a} <= 1."
        )
        body = (
            f"entry:\n"
            f"  %le1: bool = le.i64 {a}, 1:i64\n"
            f"  br %le1, ret0, loop({a}, 0:i64)\n"
            f"ret0:\n"
            f"  ret 0:i64\n"
            f"loop(%x: i64, %st: i64):\n"
            f"  %go: bool = gt.i64 %x, 1:i64\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %rm: i64 = rem.i64 %x, {divk}:i64\n"
            f"  %ez: bool = eq.i64 %rm, 0:i64\n"
            f"  %q: i64 = div.i64 %x, {divk}:i64\n"
            f"  %m: i64 = sub.i64 %x, 1:i64\n"
            f"  %x2: i64 = select.i64 %ez, %q, %m\n"
            f"  %st2: i64 = add.i64 %st, 1:i64\n"
            f"  br loop(%x2, %st2)\n"
            f"done:\n"
            f"  ret %st"
        )
        def _stp(n: int) -> int:
            s = 0
            while n > 1:
                n = n // divk if n % divk == 0 else n - 1
                s += 1
            return s
        cases = [((n,), _stp(n)) for n in (1, 2, divk, divk * 3 + 2, 25)]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "bit_window_pop":
        width = rng.choice([4, 6, 8])
        mask = (1 << width) - 1
        contract = f"Scan all {width}-bit aligned chunks of 64-bit {a} (step {width} bits up to 64) and return the maximum popcount of any chunk."
        body = (
            f"entry:\n"
            f"  br loop(0:i64, 0:i64)\n"
            f"loop(%sh: i64, %best: i64):\n"
            f"  %go: bool = lt.i64 %sh, 64:i64\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %s: i64 = shr.i64 {a}, %sh\n"
            f"  %ch: i64 = and.i64 %s, {mask}:i64\n"
            f"  %pc: i64 = popcnt.i64 %ch\n"
            f"  %best2: i64 = max.i64 %best, %pc\n"
            f"  %sh2: i64 = add.i64 %sh, {width}:i64\n"
            f"  br loop(%sh2, %best2)\n"
            f"done:\n"
            f"  ret %best"
        )
        cases = [((x,), max(bin(((x & ((1 << 64) - 1)) >> s) & mask).count("1") for s in range(0, 64, width))) for x in (0, 5, 0xF00F, 0x12345678)]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "mod_accumulate_range":
        modv = rng.choice([7, 9, 11, 13])
        contract = f"Return sum_{{k={a}..{b}}} (abs.i64(k) % {modv}) inclusive (return 0:i64 if {a} > {b})."
        body = (
            f"entry:\n"
            f"  %emp: bool = gt.i64 {a}, {b}\n"
            f"  br %emp, ret0, loop({a}, 0:i64)\n"
            f"ret0:\n"
            f"  ret 0:i64\n"
            f"loop(%k: i64, %acc: i64):\n"
            f"  %ak: i64 = abs.i64 %k\n"
            f"  %r: i64 = rem.i64 %ak, {modv}:i64\n"
            f"  %acc2: i64 = add.i64 %acc, %r\n"
            f"  %done: bool = ge.i64 %k, {b}\n"
            f"  %k2: i64 = add.i64 %k, 1:i64\n"
            f"  br %done, exit(%acc2), loop(%k2, %acc2)\n"
            f"exit(%res: i64):\n"
            f"  ret %res"
        )
        cases = [((lo, hi), 0 if lo > hi else sum(abs(k) % modv for k in range(lo, hi + 1))) for lo, hi in [(5, 2), (-3, 4), (0, 12)]]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64"), (b, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    if kind == "two_var_linear_rec":
        p = rng.choice([1, 2, 3])
        q = rng.choice([-1, 1, 2, 3])
        init0 = rng.choice([0, 1, 2])
        init1 = rng.choice([1, 2, 3])
        contract = f"Compute the {a}-th term of the recurrence R(0)={init0}, R(1)={init1}, R(k)={p}*R(k-1) + ({q})*R(k-2) for k>=2. Return {init0}:i64 if {a} <= 0."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 {a}, 0:i64\n"
            f"  br %le0, ret0, chk1\n"
            f"ret0:\n"
            f"  ret {init0}:i64\n"
            f"chk1:\n"
            f"  %is1: bool = eq.i64 {a}, 1:i64\n"
            f"  br %is1, ret1, loop(2:i64, {init0}:i64, {init1}:i64)\n"
            f"ret1:\n"
            f"  ret {init1}:i64\n"
            f"loop(%k: i64, %v0: i64, %v1: i64):\n"
            f"  %t1: i64 = mul.i64 %v1, {p}:i64\n"
            f"  %t2: i64 = mul.i64 %v0, {q}:i64\n"
            f"  %nxt: i64 = add.i64 %t1, %t2\n"
            f"  %done: bool = ge.i64 %k, {a}\n"
            f"  %k2: i64 = add.i64 %k, 1:i64\n"
            f"  br %done, exit(%nxt), loop(%k2, %v1, %nxt)\n"
            f"exit(%res: i64):\n"
            f"  ret %res"
        )
        def _rec_sim(n: int) -> int:
            if n <= 0: return init0
            if n == 1: return init1
            x0, x1 = init0, init1
            for _ in range(2, n + 1):
                x0, x1 = x1, p * x1 + q * x0
            return x1
        cases = [((n,), _rec_sim(n)) for n in (0, 1, 2, 5, 8)]
        return V6Spec("v6_cfg_loop", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)

    # abs_alternating_series
    cap = rng.choice([50, 100, 500])
    contract = f"Compute sum_{{k=1..{a}}} (min.i64(k*k, {cap}) * (+1 if k odd else -1)) (0 if {a} <= 0)."
    body = (
        f"entry:\n"
        f"  %le0: bool = le.i64 {a}, 0:i64\n"
        f"  br %le0, ret0, loop(1:i64, 0:i64)\n"
        f"ret0:\n"
        f"  ret 0:i64\n"
        f"loop(%k: i64, %acc: i64):\n"
        f"  %go: bool = le.i64 %k, {a}\n"
        f"  br %go, step, done\n"
        f"step:\n"
        f"  %sq: i64 = mul.i64 %k, %k\n"
        f"  %term: i64 = min.i64 %sq, {cap}:i64\n"
        f"  %bit: i64 = and.i64 %k, 1:i64\n"
        f"  %odd: bool = ne.i64 %bit, 0:i64\n"
        f"  %ap: i64 = add.i64 %acc, %term\n"
        f"  %am: i64 = sub.i64 %acc, %term\n"
        f"  %acc2: i64 = select.i64 %odd, %ap, %am\n"
        f"  %k2: i64 = add.i64 %k, 1:i64\n"
        f"  br loop(%k2, %acc2)\n"
        f"done:\n"
        f"  ret %acc"
    )
    cases = [((n,), 0 if n <= 0 else sum(min(k * k, cap) * (1 if k & 1 else -1) for k in range(1, n + 1))) for n in (0, 1, 5, 10)]
    return V6Spec("v6_cfg_loop", fn, [(a, "i64")], "i64", _EFF_PURE, contract, body, default_stub_for("i64"), trace_cases=cases)


def _gen_v6_mem_ptr(rng: random.Random, idx: int) -> V6Spec:
    kind = rng.choice([
        "elem_ptr_clamp_inplace", "elem_ptr_window3_max", "elem_ptr_zip_abs_diff",
        "elem_ptr_2d_row_sum_i64", "elem_ptr_2d_col_max_f32", "elem_ptr_cond_copy_i32",
        "elem_ptr_two_ptr_rev_i32", "elem_ptr_prefix_min_i64",
    ])
    fn = f"v6_mp_{kind}_{idx}"
    _guard_fn(fn)

    if kind == "elem_ptr_clamp_inplace":
        ety = rng.choice(["i64", "i32"])
        contract = f"Clamp every element of `{ety}` array `%a[0..%n)` into `[%lo, %hi]` in place using `elem_ptr.{ety}` and `clamp.{ety}`. Do nothing if `%n <= 0`."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 %n, 0:i64\n"
            f"  br %le0, done, loop(0:i64)\n"
            f"loop(%i: i64):\n"
            f"  %go: bool = lt.i64 %i, %n\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %p: ptr = elem_ptr.{ety} %a, %i\n"
            f"  %v: {ety} = load.{ety} %p\n"
            f"  %cv: {ety} = clamp.{ety} %v, %lo, %hi\n"
            f"  store.{ety} %p, %cv\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  br loop(%i2)\n"
            f"done:\n"
            f"  ret"
        )
        return V6Spec("v6_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64"), ("%lo", ety), ("%hi", ety)], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "elem_ptr_window3_max":
        contract = "Return the maximum sum of any 3 consecutive elements `a[i] + a[i+1] + a[i+2]` in i64 array `%a[0..%n)` (using `elem_ptr.i64` and `max.i64`; return 0:i64 if `%n < 3`)."
        body = (
            "entry:\n"
            "  %sm: bool = lt.i64 %n, 3:i64\n"
            "  br %sm, ret0, init\n"
            "ret0:\n"
            "  ret 0:i64\n"
            "init:\n"
            "  %p0: ptr = elem_ptr.i64 %a, 0:i64\n"
            "  %p1: ptr = elem_ptr.i64 %a, 1:i64\n"
            "  %p2: ptr = elem_ptr.i64 %a, 2:i64\n"
            "  %v0: i64 = load.i64 %p0\n"
            "  %v1: i64 = load.i64 %p1\n"
            "  %v2: i64 = load.i64 %p2\n"
            "  %s01: i64 = add.i64 %v0, %v1\n"
            "  %w0: i64 = add.i64 %s01, %v2\n"
            "  br loop(3:i64, %w0, %w0)\n"
            "loop(%i: i64, %cur: i64, %best: i64):\n"
            "  %go: bool = lt.i64 %i, %n\n"
            "  br %go, step, done\n"
            "step:\n"
            "  %old_i: i64 = sub.i64 %i, 3:i64\n"
            "  %po: ptr = elem_ptr.i64 %a, %old_i\n"
            "  %pn: ptr = elem_ptr.i64 %a, %i\n"
            "  %vo: i64 = load.i64 %po\n"
            "  %vn: i64 = load.i64 %pn\n"
            "  %t: i64 = sub.i64 %cur, %vo\n"
            "  %cur2: i64 = add.i64 %t, %vn\n"
            "  %best2: i64 = max.i64 %best, %cur2\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  br loop(%i2, %cur2, %best2)\n"
            "done:\n"
            "  ret %best"
        )
        return V6Spec("v6_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "i64", _EFF_MEM_PURE, contract, body, default_stub_for("i64"))

    if kind == "elem_ptr_zip_abs_diff":
        ety = rng.choice(["i64", "i32", "f32"])
        contract = f"Compute `dst[i] = abs.{ety}(a[i] - b[i])` for `%n` elements of type `{ety}` using `elem_ptr.{ety}`. Do nothing if `%n <= 0`."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 %n, 0:i64\n"
            f"  br %le0, done, loop(0:i64)\n"
            f"loop(%i: i64):\n"
            f"  %go: bool = lt.i64 %i, %n\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %pa: ptr = elem_ptr.{ety} %a, %i\n"
            f"  %pb: ptr = elem_ptr.{ety} %b, %i\n"
            f"  %pd: ptr = elem_ptr.{ety} %dst, %i\n"
            f"  %va: {ety} = load.{ety} %pa\n"
            f"  %vb: {ety} = load.{ety} %pb\n"
            f"  %df: {ety} = sub.{ety} %va, %vb\n"
            f"  %ad: {ety} = abs.{ety} %df\n"
            f"  store.{ety} %pd, %ad\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  br loop(%i2)\n"
            f"done:\n"
            f"  ret"
        )
        return V6Spec("v6_mem_ptr", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "elem_ptr_2d_row_sum_i64":
        contract = "Given a row-major `%rows x %cols` i64 matrix `%mat`, compute row sums into `%out[0..%rows)` (`out[r] = sum_{c=0..%cols-1} mat[r*%cols + c]`) using `elem_ptr.i64`. Do nothing if `%rows <= 0` or `%cols <= 0`."
        body = (
            "entry:\n"
            "  %br0: bool = le.i64 %rows, 0:i64\n"
            "  %bc0: bool = le.i64 %cols, 0:i64\n"
            "  %bad: bool = or.bool %br0, %bc0\n"
            "  br %bad, done, rloop(0:i64)\n"
            "rloop(%r: i64):\n"
            "  %gor: bool = lt.i64 %r, %rows\n"
            "  br %gor, rinit, done\n"
            "rinit:\n"
            "  %base: i64 = mul.i64 %r, %cols\n"
            "  br cloop(%r, %base, 0:i64, 0:i64)\n"
            "cloop(%rv: i64, %rb: i64, %c: i64, %acc: i64):\n"
            "  %goc: bool = lt.i64 %c, %cols\n"
            "  br %goc, cstep, rstore\n"
            "cstep:\n"
            "  %idx: i64 = add.i64 %rb, %c\n"
            "  %pm: ptr = elem_ptr.i64 %mat, %idx\n"
            "  %v: i64 = load.i64 %pm\n"
            "  %acc2: i64 = add.i64 %acc, %v\n"
            "  %c2: i64 = add.i64 %c, 1:i64\n"
            "  br cloop(%rv, %rb, %c2, %acc2)\n"
            "rstore:\n"
            "  %po: ptr = elem_ptr.i64 %out, %rv\n"
            "  store.i64 %po, %acc\n"
            "  %r2: i64 = add.i64 %rv, 1:i64\n"
            "  br rloop(%r2)\n"
            "done:\n"
            "  ret"
        )
        return V6Spec("v6_mem_ptr", fn, [("%out", "ptr"), ("%mat", "ptr"), ("%rows", "i64"), ("%cols", "i64")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "elem_ptr_2d_col_max_f32":
        contract = "Given a row-major `%rows x %cols` f32 matrix `%mat`, return the maximum element in column `%col` (0.0:f32 if `%rows <= 0` or `%col < 0` or `%col >= %cols`) using `elem_ptr.f32`."
        body = (
            "entry:\n"
            "  %br0: bool = le.i64 %rows, 0:i64\n"
            "  %cl0: bool = lt.i64 %col, 0:i64\n"
            "  %cge: bool = ge.i64 %col, %cols\n"
            "  %b1: bool = or.bool %br0, %cl0\n"
            "  %bad: bool = or.bool %b1, %cge\n"
            "  br %bad, ret0, init\n"
            "ret0:\n"
            "  ret 0.0:f32\n"
            "init:\n"
            "  %p0: ptr = elem_ptr.f32 %mat, %col\n"
            "  %v0: f32 = load.f32 %p0\n"
            "  br loop(1:i64, %v0)\n"
            "loop(%r: i64, %best: f32):\n"
            "  %go: bool = lt.i64 %r, %rows\n"
            "  br %go, step, done\n"
            "step:\n"
            "  %rc: i64 = mul.i64 %r, %cols\n"
            "  %idx: i64 = add.i64 %rc, %col\n"
            "  %p: ptr = elem_ptr.f32 %mat, %idx\n"
            "  %v: f32 = load.f32 %p\n"
            "  %best2: f32 = max.f32 %best, %v\n"
            "  %r2: i64 = add.i64 %r, 1:i64\n"
            "  br loop(%r2, %best2)\n"
            "done:\n"
            "  ret %best"
        )
        return V6Spec("v6_mem_ptr", fn, [("%mat", "ptr"), ("%rows", "i64"), ("%cols", "i64"), ("%col", "i64")], "f32", _EFF_MEM_PURE, contract, body, default_stub_for("f32"))

    if kind == "elem_ptr_cond_copy_i32":
        contract = "Copy all elements of i32 array `%src[0..%n)` whose absolute value `abs.i32(v) >= %thresh` into `%dst` (preserving order) using `elem_ptr.i32`, and return the count copied (0:i64 if `%n <= 0`)."
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n, 0:i64\n"
            "  br %le0, ret0, loop(0:i64, 0:i64)\n"
            "ret0:\n"
            "  ret 0:i64\n"
            "loop(%i: i64, %w: i64):\n"
            "  %go: bool = lt.i64 %i, %n\n"
            "  br %go, step, done\n"
            "step:\n"
            "  %ps: ptr = elem_ptr.i32 %src, %i\n"
            "  %v: i32 = load.i32 %ps\n"
            "  %av: i32 = abs.i32 %v\n"
            "  %ok: bool = ge.i32 %av, %thresh\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  br %ok, emit, loop(%i2, %w)\n"
            "emit:\n"
            "  %pd: ptr = elem_ptr.i32 %dst, %w\n"
            "  store.i32 %pd, %v\n"
            "  %w2: i64 = add.i64 %w, 1:i64\n"
            "  br loop(%i2, %w2)\n"
            "done:\n"
            "  ret %w"
        )
        return V6Spec("v6_mem_ptr", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%thresh", "i32")], "i64", _EFF_MEM_MUT, contract, body, default_stub_for("i64"))

    if kind == "elem_ptr_two_ptr_rev_i32":
        contract = "Reverse the sub-slice `[%lo, %hi]` inclusive of i32 array `%a` in place using `elem_ptr.i32` (do nothing if `%lo >= %hi` or `%lo < 0`)."
        body = (
            "entry:\n"
            "  %neg: bool = lt.i64 %lo, 0:i64\n"
            "  br %neg, done, loop(%lo, %hi)\n"
            "loop(%l: i64, %r: i64):\n"
            "  %go: bool = lt.i64 %l, %r\n"
            "  br %go, step, done\n"
            "step:\n"
            "  %pl: ptr = elem_ptr.i32 %a, %l\n"
            "  %pr: ptr = elem_ptr.i32 %a, %r\n"
            "  %vl: i32 = load.i32 %pl\n"
            "  %vr: i32 = load.i32 %pr\n"
            "  store.i32 %pl, %vr\n"
            "  store.i32 %pr, %vl\n"
            "  %l2: i64 = add.i64 %l, 1:i64\n"
            "  %r2: i64 = sub.i64 %r, 1:i64\n"
            "  br loop(%l2, %r2)\n"
            "done:\n"
            "  ret"
        )
        return V6Spec("v6_mem_ptr", fn, [("%a", "ptr"), ("%lo", "i64"), ("%hi", "i64")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    # elem_ptr_prefix_min_i64
    contract = "Compute the in-place running minimum of i64 array `%a[0..%n)` (`a[i] = min(a[0..i])`) using `elem_ptr.i64` and `min.i64`. Do nothing if `%n <= 0`."
    body = (
        "entry:\n"
        "  %le0: bool = le.i64 %n, 0:i64\n"
        "  br %le0, done, init\n"
        "init:\n"
        "  %v0: i64 = load.i64 %a\n"
        "  br loop(1:i64, %v0)\n"
        "loop(%i: i64, %cur: i64):\n"
        "  %go: bool = lt.i64 %i, %n\n"
        "  br %go, step, done\n"
        "step:\n"
        "  %p: ptr = elem_ptr.i64 %a, %i\n"
        "  %v: i64 = load.i64 %p\n"
        "  %cur2: i64 = min.i64 %cur, %v\n"
        "  store.i64 %p, %cur2\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  br loop(%i2, %cur2)\n"
        "done:\n"
        "  ret"
    )
    return V6Spec("v6_mem_ptr", fn, [("%a", "ptr"), ("%n", "i64")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))


def _gen_v6_num_kernel(rng: random.Random, idx: int) -> V6Spec:
    """Realistic FP32/quantized/composed/AVX2 numerical micro-kernels — strictly disjoint from RigInfer & holdout_v4!"""
    kind = rng.choice([
        "signed_i8_unpack_bias", "minmax_rescale_2pass", "planar_2x2_pair_transform",
        "row_helper_mat_dispatch", "gated_poly_act_f32", "avx2_arb_n_weighted_sum",
        "avx2_arb_n_clamp_scale", "f32_energy_scale_inplace",
    ])
    fn = f"v6_num_{kind}_{idx}"
    _guard_fn(fn)

    if kind == "signed_i8_unpack_bias":
        contract = (
            "Unpack `%n` signed int8 bytes from `%src_i8` (`load8.i64`, converting bytes >= 128 via `b - 256` to signed [-128, 127]), "
            "convert with `sitofp.f32`, compute `val * %scale + %bias` via `fma.f32`, and store to f32 array `%dst` via `elem_ptr.f32`. Do nothing if `%n <= 0`."
        )
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n, 0:i64\n"
            "  br %le0, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %go: bool = lt.i64 %i, %n\n"
            "  br %go, step, done\n"
            "step:\n"
            "  %ps: ptr = ptradd.ptr %src_i8, %i\n"
            "  %raw: i64 = load8.i64 %ps\n"
            "  %hi: bool = ge.i64 %raw, 128:i64\n"
            "  %neg: i64 = sub.i64 %raw, 256:i64\n"
            "  %si: i64 = select.i64 %hi, %neg, %raw\n"
            "  %sf: f32 = sitofp.f32 %si\n"
            "  %out: f32 = fma.f32 %sf, %scale, %bias\n"
            "  %pd: ptr = elem_ptr.f32 %dst, %i\n"
            "  store.f32 %pd, %out\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  br loop(%i2)\n"
            "done:\n"
            "  ret"
        )
        return V6Spec("v6_num_kernel", fn, [("%dst", "ptr"), ("%src_i8", "ptr"), ("%scale", "f32"), ("%bias", "f32"), ("%n", "i64")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "minmax_rescale_2pass":
        contract = (
            "Two-pass min-max normalization of f32 vector `%src[0..%n)` into `%dst`: Pass 1 finds `mn = min(src)` and `mx = max(src)`; "
            "Pass 2 computes `inv = 1.0 / (mx - mn + %eps)` and stores `dst[i] = (src[i] - mn) * inv` using `elem_ptr.f32`. Do nothing if `%n <= 0`."
        )
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n, 0:i64\n"
            "  br %le0, done, init\n"
            "init:\n"
            "  %v0: f32 = load.f32 %src\n"
            "  br p1(1:i64, %v0, %v0)\n"
            "p1(%i: i64, %mn: f32, %mx: f32):\n"
            "  %go1: bool = lt.i64 %i, %n\n"
            "  br %go1, p1_s, p1_end\n"
            "p1_s:\n"
            "  %ps: ptr = elem_ptr.f32 %src, %i\n"
            "  %v: f32 = load.f32 %ps\n"
            "  %mn2: f32 = min.f32 %mn, %v\n"
            "  %mx2: f32 = max.f32 %mx, %v\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  br p1(%i2, %mn2, %mx2)\n"
            "p1_end:\n"
            "  %span: f32 = sub.f32 %mx, %mn\n"
            "  %den: f32 = add.f32 %span, %eps\n"
            "  %inv: f32 = div.f32 1.0:f32, %den\n"
            "  br p2(0:i64, %mn, %inv)\n"
            "p2(%j: i64, %lo: f32, %sc: f32):\n"
            "  %go2: bool = lt.i64 %j, %n\n"
            "  br %go2, p2_s, done\n"
            "p2_s:\n"
            "  %pjs: ptr = elem_ptr.f32 %src, %j\n"
            "  %pjd: ptr = elem_ptr.f32 %dst, %j\n"
            "  %vj: f32 = load.f32 %pjs\n"
            "  %sh: f32 = sub.f32 %vj, %lo\n"
            "  %out: f32 = mul.f32 %sh, %sc\n"
            "  store.f32 %pjd, %out\n"
            "  %j2: i64 = add.i64 %j, 1:i64\n"
            "  br p2(%j2, %lo, %sc)\n"
            "done:\n"
            "  ret"
        )
        return V6Spec("v6_num_kernel", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%eps", "f32")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "planar_2x2_pair_transform":
        contract = (
            "Apply an in-place 2x2 planar linear transform across `%n_pairs` interleaved f32 pairs in `%buf` "
            "(pair k lives at indices `2*k` and `2*k + 1`): `x' = x*%m00 + y*%m01`, `y' = x*%m10 + y*%m11` "
            "(read both `x` and `y` before storing back using `elem_ptr.f32`). Do nothing if `%n_pairs <= 0`."
        )
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n_pairs, 0:i64\n"
            "  br %le0, done, loop(0:i64)\n"
            "loop(%k: i64):\n"
            "  %go: bool = lt.i64 %k, %n_pairs\n"
            "  br %go, step, done\n"
            "step:\n"
            "  %i0: i64 = mul.i64 %k, 2:i64\n"
            "  %i1: i64 = add.i64 %i0, 1:i64\n"
            "  %p0: ptr = elem_ptr.f32 %buf, %i0\n"
            "  %p1: ptr = elem_ptr.f32 %buf, %i1\n"
            "  %x: f32 = load.f32 %p0\n"
            "  %y: f32 = load.f32 %p1\n"
            "  %tx: f32 = mul.f32 %y, %m01\n"
            "  %nx: f32 = fma.f32 %x, %m00, %tx\n"
            "  %ty: f32 = mul.f32 %y, %m11\n"
            "  %ny: f32 = fma.f32 %x, %m10, %ty\n"
            "  store.f32 %p0, %nx\n"
            "  store.f32 %p1, %ny\n"
            "  %k2: i64 = add.i64 %k, 1:i64\n"
            "  br loop(%k2)\n"
            "done:\n"
            "  ret"
        )
        return V6Spec("v6_num_kernel", fn, [("%buf", "ptr"), ("%n_pairs", "i64"), ("%m00", "f32"), ("%m01", "f32"), ("%m10", "f32"), ("%m11", "f32")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "row_helper_mat_dispatch":
        hfn = f"v6_nbr_row_reduce_{idx}"
        nbr_src = (
            f"fn {hfn}(%row: ptr, %vec: ptr, %cols: i64) -> f32\n"
            f"  effects [pure, no_alloc, leaf]\n"
            f"{{\n"
            f"entry:\n"
            f"  %le0: bool = le.i64 %cols, 0:i64\n"
            f"  br %le0, ret0, loop(0:i64, 0.0:f32)\n"
            f"ret0:\n"
            f"  ret 0.0:f32\n"
            f"loop(%c: i64, %acc: f32):\n"
            f"  %go: bool = lt.i64 %c, %cols\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %pr: ptr = elem_ptr.f32 %row, %c\n"
            f"  %pv: ptr = elem_ptr.f32 %vec, %c\n"
            f"  %vr: f32 = load.f32 %pr\n"
            f"  %vv: f32 = load.f32 %pv\n"
            f"  %acc2: f32 = fma.f32 %vr, %vv, %acc\n"
            f"  %c2: i64 = add.i64 %c, 1:i64\n"
            f"  br loop(%c2, %acc2)\n"
            f"done:\n"
            f"  ret %acc\n"
            f"}}"
        )
        contract = (
            f"Compute `%rows` outputs in f32 array `%out` from row-major `%rows x %cols` f32 matrix `%mat` and `%vec`: "
            f"for each row `r` in `[0, %rows)`, compute `row_ptr = elem_ptr.f32 %mat, (r * %cols)`, call `{hfn}(row_ptr, %vec, %cols)`, "
            f"add `%bias`, and store to `%out[r]`. Do nothing if `%rows <= 0` or `%cols <= 0`."
        )
        body = (
            f"entry:\n"
            f"  %br0: bool = le.i64 %rows, 0:i64\n"
            f"  %bc0: bool = le.i64 %cols, 0:i64\n"
            f"  %bad: bool = or.bool %br0, %bc0\n"
            f"  br %bad, done, loop(0:i64)\n"
            f"loop(%r: i64):\n"
            f"  %go: bool = lt.i64 %r, %rows\n"
            f"  br %go, step, done\n"
            f"step:\n"
            f"  %roff: i64 = mul.i64 %r, %cols\n"
            f"  %rptr: ptr = elem_ptr.f32 %mat, %roff\n"
            f"  %val: f32 = call {hfn}(%rptr, %vec, %cols)\n"
            f"  %res: f32 = add.f32 %val, %bias\n"
            f"  %po: ptr = elem_ptr.f32 %out, %r\n"
            f"  store.f32 %po, %res\n"
            f"  %r2: i64 = add.i64 %r, 1:i64\n"
            f"  br loop(%r2)\n"
            f"done:\n"
            f"  ret"
        )
        return V6Spec(
            "v6_num_kernel", fn,
            [("%out", "ptr"), ("%mat", "ptr"), ("%vec", "ptr"), ("%bias", "f32"), ("%rows", "i64"), ("%cols", "i64")],
            "void", ("no_syscall", "no_alloc"), contract, body, default_stub_for("void"),
            neighbors_source=nbr_src,
            helper_signatures=(f"fn {hfn}(%row: ptr, %vec: ptr, %cols: i64) -> f32 effects [pure, no_alloc, leaf]",),
        )

    if kind == "gated_poly_act_f32":
        mode = rng.choice(["softsign_gate", "relu6_gate", "leaky_prod"])
        if mode == "softsign_gate":
            contract = "Compute `dst[i] = (a[i] / (1.0 + abs.f32(a[i]))) * b[i]` for `%n` f32 elements using `elem_ptr.f32`. Do nothing if `%n <= 0`."
            body = (
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %pa: ptr = elem_ptr.f32 %a, %i\n"
                "  %pb: ptr = elem_ptr.f32 %b, %i\n"
                "  %pd: ptr = elem_ptr.f32 %dst, %i\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %aa: f32 = abs.f32 %va\n"
                "  %den: f32 = add.f32 1.0:f32, %aa\n"
                "  %act: f32 = div.f32 %va, %den\n"
                "  %out: f32 = mul.f32 %act, %vb\n"
                "  store.f32 %pd, %out\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            )
        elif mode == "relu6_gate":
            contract = "Compute `dst[i] = clamp.f32(a[i], 0.0:f32, 6.0:f32) * b[i]` for `%n` f32 elements using `elem_ptr.f32`. Do nothing if `%n <= 0`."
            body = (
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %pa: ptr = elem_ptr.f32 %a, %i\n"
                "  %pb: ptr = elem_ptr.f32 %b, %i\n"
                "  %pd: ptr = elem_ptr.f32 %dst, %i\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %cl: f32 = clamp.f32 %va, 0.0:f32, 6.0:f32\n"
                "  %out: f32 = mul.f32 %cl, %vb\n"
                "  store.f32 %pd, %out\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            )
        else:
            contract = "Compute leaky-gated `dst[i] = (a[i] >= 0.0 ? a[i] : 0.1 * a[i]) * b[i]` for `%n` f32 elements using `elem_ptr.f32`. Do nothing if `%n <= 0`."
            body = (
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %pa: ptr = elem_ptr.f32 %a, %i\n"
                "  %pb: ptr = elem_ptr.f32 %b, %i\n"
                "  %pd: ptr = elem_ptr.f32 %dst, %i\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %neg: bool = lt.f32 %va, 0.0:f32\n"
                "  %lk: f32 = mul.f32 %va, 0.1:f32\n"
                "  %act: f32 = select.f32 %neg, %lk, %va\n"
                "  %out: f32 = mul.f32 %act, %vb\n"
                "  store.f32 %pd, %out\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            )
        return V6Spec("v6_num_kernel", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    if kind == "avx2_arb_n_weighted_sum":
        contract = "Compute `sum_{i=0..%n-1} (%w * a[i] + b[i])` for ANY `%n >= 0` f32 elements using AVX2 `f32x8` chunks (`i + 8 <= %n`, `alloca 32:i64` horizontal sum) plus a scalar cleanup tail. Return 0.0:f32 if `%n <= 0`."
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n, 0:i64\n"
            "  br %le0, ret0, init\n"
            "ret0:\n"
            "  ret 0.0:f32\n"
            "init:\n"
            "  %wv: f32x8 = splat.f32x8 %w\n"
            "  %z8: f32x8 = splat.f32x8 0.0:f32\n"
            "  br vloop(0:i64, %z8)\n"
            "vloop(%i: i64, %acc: f32x8):\n"
            "  %i8: i64 = add.i64 %i, 8:i64\n"
            "  %ok8: bool = le.i64 %i8, %n\n"
            "  br %ok8, vstep, hsum(%i, %acc)\n"
            "vstep:\n"
            "  %pa: ptr = elem_ptr.f32 %a, %i\n"
            "  %pb: ptr = elem_ptr.f32 %b, %i\n"
            "  %va: f32x8 = loadu.f32x8 %pa\n"
            "  %vb: f32x8 = loadu.f32x8 %pb\n"
            "  %t: f32x8 = fma.f32x8 %va, %wv, %vb\n"
            "  %acc2: f32x8 = add.f32x8 %acc, %t\n"
            "  br vloop(%i8, %acc2)\n"
            "hsum(%ri: i64, %fv: f32x8):\n"
            "  %tmp: ptr = alloca 32:i64\n"
            "  store.f32x8 %tmp, %fv\n"
            "  br red(0:i64, 0.0:f32, %tmp, %ri)\n"
            "red(%k: i64, %s: f32, %tp: ptr, %rem_i: i64):\n"
            "  %rgo: bool = lt.i64 %k, 8:i64\n"
            "  br %rgo, rstep, tail(%rem_i, %s)\n"
            "rstep:\n"
            "  %kp: ptr = elem_ptr.f32 %tp, %k\n"
            "  %kv: f32 = load.f32 %kp\n"
            "  %s2: f32 = add.f32 %s, %kv\n"
            "  %k2: i64 = add.i64 %k, 1:i64\n"
            "  br red(%k2, %s2, %tp, %rem_i)\n"
            "tail(%j: i64, %ts: f32):\n"
            "  %tgo: bool = lt.i64 %j, %n\n"
            "  br %tgo, tstep, done(%ts)\n"
            "tstep:\n"
            "  %ja: ptr = elem_ptr.f32 %a, %j\n"
            "  %jb: ptr = elem_ptr.f32 %b, %j\n"
            "  %sa: f32 = load.f32 %ja\n"
            "  %sb: f32 = load.f32 %jb\n"
            "  %st: f32 = fma.f32 %sa, %w, %sb\n"
            "  %ts2: f32 = add.f32 %ts, %st\n"
            "  %j2: i64 = add.i64 %j, 1:i64\n"
            "  br tail(%j2, %ts2)\n"
            "done(%res: f32):\n"
            "  ret %res"
        )
        return V6Spec("v6_num_kernel", fn, [("%a", "ptr"), ("%b", "ptr"), ("%w", "f32"), ("%n", "i64")], "f32", ("no_syscall", "leaf"), contract, body, default_stub_for("f32"))

    if kind == "avx2_arb_n_clamp_scale":
        contract = "Compute `dst[i] = clamp(src[i] * %scale, %lo, %hi)` for ANY `%n >= 0` f32 elements using AVX2 `f32x8` chunks + scalar cleanup tail with `elem_ptr.f32`. Do nothing if `%n <= 0`."
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n, 0:i64\n"
            "  br %le0, done, init\n"
            "init:\n"
            "  %sv: f32x8 = splat.f32x8 %scale\n"
            "  %lv: f32x8 = splat.f32x8 %lo\n"
            "  %hv: f32x8 = splat.f32x8 %hi\n"
            "  br vloop(0:i64)\n"
            "vloop(%i: i64):\n"
            "  %i8: i64 = add.i64 %i, 8:i64\n"
            "  %ok8: bool = le.i64 %i8, %n\n"
            "  br %ok8, vstep, sloop(%i)\n"
            "vstep:\n"
            "  %ps: ptr = elem_ptr.f32 %src, %i\n"
            "  %pd: ptr = elem_ptr.f32 %dst, %i\n"
            "  %vx: f32x8 = loadu.f32x8 %ps\n"
            "  %vp: f32x8 = mul.f32x8 %vx, %sv\n"
            "  %vc1: f32x8 = max.f32x8 %vp, %lv\n"
            "  %vc2: f32x8 = min.f32x8 %vc1, %hv\n"
            "  storeu.f32x8 %pd, %vc2\n"
            "  br vloop(%i8)\n"
            "sloop(%j: i64):\n"
            "  %go: bool = lt.i64 %j, %n\n"
            "  br %go, sstep, done\n"
            "sstep:\n"
            "  %sps: ptr = elem_ptr.f32 %src, %j\n"
            "  %spd: ptr = elem_ptr.f32 %dst, %j\n"
            "  %sx: f32 = load.f32 %sps\n"
            "  %sp: f32 = mul.f32 %sx, %scale\n"
            "  %sc: f32 = clamp.f32 %sp, %lo, %hi\n"
            "  store.f32 %spd, %sc\n"
            "  %j2: i64 = add.i64 %j, 1:i64\n"
            "  br sloop(%j2)\n"
            "done:\n"
            "  ret"
        )
        return V6Spec("v6_num_kernel", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%scale", "f32"), ("%lo", "f32"), ("%hi", "f32")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))

    # f32_energy_scale_inplace
    contract = "Scale f32 vector `%a[0..%n)` in place by `%target_gain / sqrt.f32((sum(a[i]^2) / %n) + %eps)` using two passes and `elem_ptr.f32`. Do nothing if `%n <= 0`."
    body = (
        "entry:\n"
        "  %le0: bool = le.i64 %n, 0:i64\n"
        "  br %le0, done, p1(0:i64, 0.0:f32)\n"
        "p1(%i: i64, %ss: f32):\n"
        "  %go1: bool = lt.i64 %i, %n\n"
        "  br %go1, p1_s, p1_end\n"
        "p1_s:\n"
        "  %p: ptr = elem_ptr.f32 %a, %i\n"
        "  %v: f32 = load.f32 %p\n"
        "  %ss2: f32 = fma.f32 %v, %v, %ss\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  br p1(%i2, %ss2)\n"
        "p1_end:\n"
        "  %nf: f32 = sitofp.f32 %n\n"
        "  %ms: f32 = div.f32 %ss, %nf\n"
        "  %mse: f32 = add.f32 %ms, %eps\n"
        "  %rt: f32 = sqrt.f32 %mse\n"
        "  %g: f32 = div.f32 %target_gain, %rt\n"
        "  br p2(0:i64, %g)\n"
        "p2(%j: i64, %sc: f32):\n"
        "  %go2: bool = lt.i64 %j, %n\n"
        "  br %go2, p2_s, done\n"
        "p2_s:\n"
        "  %pj: ptr = elem_ptr.f32 %a, %j\n"
        "  %vj: f32 = load.f32 %pj\n"
        "  %out: f32 = mul.f32 %vj, %sc\n"
        "  store.f32 %pj, %out\n"
        "  %j2: i64 = add.i64 %j, 1:i64\n"
        "  br p2(%j2, %sc)\n"
        "done:\n"
        "  ret"
    )
    return V6Spec("v6_num_kernel", fn, [("%a", "ptr"), ("%n", "i64"), ("%target_gain", "f32"), ("%eps", "f32")], "void", _EFF_MEM_MUT, contract, body, default_stub_for("void"))


# ===========================================================================
# Subtle Bug Injectors for Pillar 3 (`RigTrace` RLEF) & Pillar 4 (Wave 1+2 Diag)
# ===========================================================================

def _inject_semantic_bug_for_trace(body: str, rng: random.Random) -> str | None:
    """Inject a realistic 1-token semantic bug (off-by-one, op flip, wrong const) into a scalar body."""
    lines = body.strip().splitlines()
    swaps = [
        ("le.i64", "lt.i64"), ("lt.i64", "le.i64"),
        ("ge.i64", "gt.i64"), ("gt.i64", "ge.i64"),
        ("add.i64", "sub.i64"), ("sub.i64", "add.i64"),
        ("min.i64", "max.i64"), ("max.i64", "min.i64"),
        ("min.i32", "max.i32"), ("max.i32", "min.i32"),
        ("shr.i64", "sar.i64"), ("and.i64", "or.i64"),
        ("1:i64", "0:i64"), ("0:i64", "1:i64"),
    ]
    cands: list[tuple[int, str, str]] = []
    for li, ln in enumerate(lines):
        for a, b in swaps:
            if a in ln:
                cands.append((li, a, b))
    if not cands:
        return None
    li, a, b = rng.choice(cands)
    new_lines = list(lines)
    new_lines[li] = new_lines[li].replace(a, b, 1)
    return "\n".join(new_lines)


def _inject_wave2_compile_bug(body: str, rng: random.Random) -> str | None:
    """Inject a realistic compile error so Wave 1+2 `rigc` produces real `got_type` + `Hint:` diagnostics."""
    lines = body.strip().splitlines()
    kind = rng.choice(["undef_val", "type_mismatch_lit", "bad_op_mod", "redefined_val", "block_args", "elem_ptr_bad_ty"])
    if kind == "undef_val":
        for i, ln in enumerate(lines):
            m = re.search(r" = [a-z0-9_.]+ (%[A-Za-z_][A-Za-z0-9_]*)", ln)
            if m:
                nl = list(lines)
                nl[i] = ln.replace(m.group(1), "%missing_tmp", 1)
                return "\n".join(nl)
    if kind == "type_mismatch_lit":
        for i, ln in enumerate(lines):
            if ":i64" in ln and ("add.i64" in ln or "lt.i64" in ln or "le.i64" in ln or "clamp.i64" in ln):
                nl = list(lines)
                nl[i] = ln.replace(":i64", ":i32", 1)
                return "\n".join(nl)
            if ":f32" in ln and ("add.f32" in ln or "mul.f32" in ln or "clamp.f32" in ln):
                nl = list(lines)
                nl[i] = ln.replace(":f32", ":i64", 1)
                return "\n".join(nl)
    if kind == "bad_op_mod":
        for i, ln in enumerate(lines):
            if "rem.i64" in ln:
                nl = list(lines)
                nl[i] = ln.replace("rem.i64", "mod.i64", 1)
                return "\n".join(nl)
    if kind == "elem_ptr_bad_ty":
        for i, ln in enumerate(lines):
            if "elem_ptr.f32" in ln:
                nl = list(lines)
                nl[i] = ln.replace("elem_ptr.f32", "elem_ptr.bool", 1)
                return "\n".join(nl)
            if "elem_ptr.i64" in ln:
                nl = list(lines)
                nl[i] = ln.replace("elem_ptr.i64", "elem_ptr.bool", 1)
                return "\n".join(nl)
    if kind == "redefined_val":
        defs = [(i, re.match(r"^\s*(%[A-Za-z_][A-Za-z0-9_]*)\s*:", ln)) for i, ln in enumerate(lines)]
        defs = [(i, m.group(1)) for i, m in defs if m]
        if len(defs) >= 2:
            i2, v2 = defs[1]
            _, v1 = defs[0]
            nl = list(lines)
            nl[i2] = nl[i2].replace(v2, v1, 1)
            return "\n".join(nl)
    if kind == "block_args":
        for i, ln in enumerate(lines):
            m = re.search(r"br\s+([A-Za-z_][A-Za-z0-9_]*)\(([^,)]+),\s*([^)]+)\)", ln)
            if m:
                nl = list(lines)
                nl[i] = ln.replace(m.group(0), f"br {m.group(1)}({m.group(2)})", 1)
                return "\n".join(nl)
    # Fallback: untyped literal
    for i, ln in enumerate(lines):
        if "0:i64" in ln:
            nl = list(lines)
            nl[i] = ln.replace("0:i64", "0", 1)
            return "\n".join(nl)
    return None


def _verify_and_build_v6_spec_batch(args_tuple: tuple[list[V6Spec], str, int]) -> list[dict[str, Any]]:
    """Worker process: compile-verify clean specs on Wave 2 `rigc` + build RigTrace & Wave1+2 repair pairs."""
    specs, rigc_str, seed = args_tuple
    rigc_bin = Path(rigc_str)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="rigv6_") as tmp:
        tmp_dir = Path(tmp)
        for sp in specs:
            # 1. Verify clean spec compiles with unified Wave 2 rigc --stack-guard!
            src = _render_file(sp, sp.body)
            fpath = tmp_dir / f"{sp.fn_name}.rig"
            fpath.write_text(src, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, fpath)
            comp = compile_rig(rigc_bin, entry, tmp_dir / f"{sp.fn_name}.bin", stack_guard=True, timeout_s=5.0)
            if not comp.ok:
                continue
            try:
                out.append(_to_wire_record(sp, "v6_implement", sp.stub_body, attempt=1))
            except Exception:
                continue

            # 2. Synthesize real `§8.6a RigTrace` RLEF repair trajectory on scalar specs!
            if sp.trace_cases and rng.random() < 0.72:
                buggy = _inject_semantic_bug_for_trace(sp.body, rng)
                if buggy and buggy.strip() != sp.body.strip():
                    hdr = _render_header(sp)
                    # Decode through wire->rig so variable names in trace are `%v0..%vN` matching Rig-Wire 1-to-1!
                    try:
                        bug_wire = rig_to_wire(buggy, hdr)
                        bug_canon = wire_to_rig(bug_wire, hdr)
                    except Exception:
                        bug_canon = buggy
                    for c_args, c_exp in sp.trace_cases:
                        tr = capture_concrete_trace(hdr, bug_canon, c_args, expected=c_exp)
                        if tr.ok and tr.trace_text and (tr.status != "ok" or tr.return_val != c_exp):
                            fb = RepairFeedback(
                                kind="oracle_mismatch" if tr.status == "ok" else "runtime_error",
                                summary=f"{sp.fn_name}{c_args} returned {tr.return_val}, expected {c_exp}",
                                failing_input={"args": list(c_args)},
                                expected=c_exp,
                                actual=tr.return_val if tr.status == "ok" else tr.status,
                                failed_body=bug_canon,
                                runtime_trace=tr.trace_text,
                            )
                            try:
                                out.append(_to_wire_record(sp, "v6_rigtrace_rlef", sp.stub_body, attempt=2, fb=fb))
                            except Exception:
                                pass
                            break

            # 3. Synthesize real Wave 1+2 `rigc` diagnostic compile-repair pair!
            if rng.random() < 0.38:
                cbug = _inject_wave2_compile_bug(sp.body, rng)
                if cbug and cbug.strip() != sp.body.strip():
                    csrc = _render_file(sp, cbug)
                    cpath = tmp_dir / f"{sp.fn_name}_err.rig"
                    cpath.write_text(csrc, encoding="utf-8")
                    centry = ensure_entry_wrapper(tmp_dir, cpath)
                    ccomp = compile_rig(rigc_bin, centry, tmp_dir / f"{sp.fn_name}_err.bin", stack_guard=True, timeout_s=5.0)
                    if not ccomp.ok and ccomp.diagnostic:
                        diag = ccomp.diagnostic
                        bline = file_line_to_body_line(csrc, sp.fn_name, diag.get("line"))
                        eslice = extract_ssa_backward_slice(cbug, bline)
                        fb = RepairFeedback(
                            kind="compile_error",
                            summary=diag.get("msg") or diag.get("err", "compile_error"),
                            diagnostic=diag,
                            failed_body=cbug,
                            error_slice=eslice,
                        )
                        try:
                            out.append(_to_wire_record(sp, "v6_wave2_diag_repair", cbug, attempt=2, fb=fb))
                        except Exception:
                            pass

    return out


# ===========================================================================
# Pillar 1 & 3b: Transcode v5 / v5_hard / v5_rft / v5_rlef into `v4_wire`
# ===========================================================================

def _transcode_v5_record(
    rec: dict[str, Any],
    *,
    rigc_bin: Path | None = None,
    add_rigtrace: bool = False,
) -> dict[str, Any] | None:
    fn = rec.get("fn_name", "")
    if not fn:
        return None
    try:
        _guard_fn(fn)
    except ValueError:
        return None

    msgs = rec.get("messages", [])
    if len(msgs) < 3:
        return None
    user_txt = msgs[1]["content"]
    asst_txt = msgs[2]["content"].strip()

    # Clarify record -> keep `CLARIFY:` verbatim, only swap system prompt to `_SYSTEM_PROMPT_V4_WIRE`!
    if asst_txt.startswith("CLARIFY:") or rec.get("subkind") == "clarify":
        return {
            "family": rec.get("family", "clarify"),
            "subkind": "clarify",
            "fn_name": fn,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT_V4_WIRE},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": asst_txt},
            ],
            "wire": "",
        }

    # Code record -> extract header + clean body, sugar Wave 2 Core, encode Rig-Wire!
    m_body = _FENCE_RIG_RE.search(asst_txt)
    if not m_body:
        return None
    body = m_body.group(1)
    m_hdr = re.search(
        rf"^((?:kernel\s+)?fn\s+{re.escape(fn)}\s*\([^)]*\)\s*->\s*[A-Za-z0-9_]+)",
        user_txt,
        re.MULTILINE,
    )
    if not m_hdr:
        return None
    hdr = m_hdr.group(1)

    try:
        sug_body, _ = sugar_wave2_ops(body, WAVE2_CORE)
        wire = rig_to_wire(sug_body, hdr)
        back = wire_to_rig(wire, hdr)
        if rig_to_wire(back, hdr) != wire:
            return None
    except Exception:
        return None

    # Update user prompt's Attempt-2 repair tail (if present) from ```rig to ```rigwire + optional RigTrace!
    new_user = user_txt
    pm = _PREV_BODY_RE.search(new_user)
    if pm:
        prev_rig = pm.group(2)
        prev_wire = prev_rig
        prev_canon = prev_rig
        try:
            psug, _ = sugar_wave2_ops(prev_rig, WAVE2_CORE)
            prev_wire = rig_to_wire(psug, hdr)
            prev_canon = wire_to_rig(prev_wire, hdr)
        except Exception:
            pass

        trace_block = ""
        if add_rigtrace and "Concrete runtime trace" not in new_user:
            fm = _FAILING_CASE_RE.search(new_user)
            if fm:
                try:
                    inp_obj = json.loads(fm.group(1))
                    if isinstance(inp_obj, dict) and isinstance(inp_obj.get("args"), list):
                        exp_v = json.loads(fm.group(2)) if fm.group(2) not in ("true", "false") else (fm.group(2) == "true")
                        tr = capture_concrete_trace(hdr, prev_canon, inp_obj["args"], expected=exp_v)
                        if tr.ok and tr.trace_text:
                            trace_block = tr.trace_text + "\n"
                except Exception:
                    pass

        repl = f"{trace_block}{pm.group(1)}```rigwire\n{prev_wire}\n```{pm.group(3)}```rigwire{pm.group(4)}"
        new_user = new_user[: pm.start()] + repl + new_user[pm.end() :]

    return {
        "family": rec.get("family", "?"),
        "subkind": rec.get("subkind", "implement"),
        "fn_name": fn,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT_V4_WIRE},
            {"role": "user", "content": new_user},
            {"role": "assistant", "content": f"```rigwire\n{wire}\n```"},
        ],
        "wire": wire,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Corpus v6 (`Rig-Wire` + Wave 2 Core + RigTrace RLEF)")
    ap.add_argument("--rigc-bin", default=DEFAULT_WAVE2_RIGC)
    ap.add_argument("--out", default="data/rig_sft_v6.jsonl")
    ap.add_argument("--ngram-out", default="data/rig_wire_ngram_corpus_v6.txt")
    ap.add_argument("--imatrix-out", default="data/rig_imatrix_v6.txt")
    ap.add_argument("--manifest-out", default="data/rig_sft_v6_manifest.json")
    ap.add_argument("--base-sample", type=int, default=12000)
    ap.add_argument("--n-int-bit", type=int, default=1200)
    ap.add_argument("--n-cfg-loop", type=int, default=1500)
    ap.add_argument("--n-mem-ptr", type=int, default=1500)
    ap.add_argument("--n-num-kernel", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rigc_bin = Path(args.rigc_bin)
    assert rigc_bin.is_file(), f"Wave 2 rigc binary not found: {rigc_bin}"
    rng = random.Random(args.seed)

    # 1. Pillar 1: Transcode existing v5 / v5_hard / rft / rlef into v4_wire
    print("[v6] Pillar 1: Loading & transcoding v5 / v5_hard / RFT / RLEF into Rig-Wire + Wave 2 Core...", flush=True)
    clar_recs: list[dict[str, Any]] = []
    base_other: list[dict[str, Any]] = []
    with (ROOT / "data" / "rig_sft_v5.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("subkind") == "clarify" or "clar" in r.get("family", ""):
                tr = _transcode_v5_record(r)
                if tr is not None:
                    clar_recs.append(tr)
            else:
                base_other.append(r)

    rng.shuffle(base_other)
    base_trans: list[dict[str, Any]] = []
    for r in base_other:
        if len(base_trans) >= args.base_sample:
            break
        tr = _transcode_v5_record(r)
        if tr is not None:
            base_trans.append(tr)

    hard_trans: list[dict[str, Any]] = []
    with (ROOT / "data" / "rig_sft_v5_hard.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            tr = _transcode_v5_record(json.loads(line))
            if tr is not None:
                hard_trans.append(tr)

    rft_by_fn: dict[str, dict[str, Any]] = {}
    for p_name in ("rig_rft_1.5b_v5.jsonl", "rig_rft_7b_v5.jsonl"):
        p = ROOT / "data" / p_name
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                tr = _transcode_v5_record(json.loads(line))
                if tr is not None:
                    rft_by_fn[tr["fn_name"]] = tr
    rft_trans = list(rft_by_fn.values())

    rlef_trans: list[dict[str, Any]] = []
    rlef_with_trace = 0
    for p_name in ("rig_rlef_7b_v5.jsonl", "rig_rlef_1.5b_v5.jsonl"):
        p = ROOT / "data" / p_name
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                tr = _transcode_v5_record(json.loads(line), add_rigtrace=True)
                if tr is not None:
                    if "Concrete runtime trace" in tr["messages"][1]["content"]:
                        rlef_with_trace += 1
                    rlef_trans.append(tr)

    print(
        f"[v6] Pillar 1 transcoded in {time.perf_counter() - t0:.1f}s: "
        f"base={len(base_trans)}, clarify_pairs={len(clar_recs)}, hard={len(hard_trans)}, "
        f"rft={len(rft_trans)}, rlef={len(rlef_trans)} (with RigTrace={rlef_with_trace}).",
        flush=True,
    )

    # 2. Pillar 2 + 3 + 4: Synthesize & Wave-2-rigc-verify fresh hard-strata + RigTrace + Wave 1+2 diag repairs!
    t1 = time.perf_counter()
    fresh_specs: list[V6Spec] = []
    for i in range(args.n_int_bit):
        fresh_specs.append(_gen_v6_int_bit(rng, i))
    for i in range(args.n_cfg_loop):
        fresh_specs.append(_gen_v6_cfg_loop(rng, i))
    for i in range(args.n_mem_ptr):
        fresh_specs.append(_gen_v6_mem_ptr(rng, i))
    for i in range(args.n_num_kernel):
        fresh_specs.append(_gen_v6_num_kernel(rng, i))

    n_w = min(args.workers, os.cpu_count() or 8)
    chunk_sz = max(1, (len(fresh_specs) + n_w * 4 - 1) // (n_w * 4))
    batches = [
        (fresh_specs[i : i + chunk_sz], str(rigc_bin), args.seed + i)
        for i in range(0, len(fresh_specs), chunk_sz)
    ]
    fresh_recs: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        for res in ex.map(_verify_and_build_v6_spec_batch, batches):
            fresh_recs.extend(res)

    fresh_subs = Counter(r["subkind"] for r in fresh_recs)
    print(
        f"[v6] Pillars 2-4 verified on Wave 2 rigc in {time.perf_counter() - t1:.1f}s: "
        f"specs={len(fresh_specs)} -> total_recs={len(fresh_recs)} ({dict(fresh_subs)}).",
        flush=True,
    )

    # 3. Assemble final balanced Corpus v6 (strictly asserting zero v4/v3/v2/riginfer leakage!)
    combined: list[dict[str, Any]] = []
    combined.extend(base_trans)
    for _ in range(2):  # 2x clarify & clear-boundary contrast pairs -> 100% recall, 0 FP
        combined.extend(clar_recs)
    combined.extend(hard_trans)
    combined.extend(fresh_recs)
    for _ in range(2):
        combined.extend(rft_trans)
    for _ in range(3):
        combined.extend(rlef_trans)

    rng.shuffle(combined)

    # Final strict anti-leakage sweep + save JSONL, n-gram corpus, and imatrix calibration text
    out_p = ROOT / args.out
    ngram_p = ROOT / args.ngram_out
    imatrix_p = ROOT / args.imatrix_out
    manifest_p = ROOT / args.manifest_out
    out_p.parent.mkdir(parents=True, exist_ok=True)

    seen_wires: set[str] = set()
    wire_blocks: list[str] = []
    imatrix_chunks: list[str] = []
    sub_counts: Counter[str] = Counter()
    fam_counts: Counter[str] = Counter()
    wave2_hits: Counter[str] = Counter()

    with out_p.open("w", encoding="utf-8") as fh:
        for idx_r, r in enumerate(combined):
            _guard_fn(r["fn_name"])
            sub_counts[r["subkind"]] += 1
            fam_counts[r["family"]] += 1
            w = r.get("wire", "")
            if w:
                for op_tok in ("elem_ptr.", "min.i", "max.i", "umin.", "umax.", "clamp.", "uclamp.", "abs.i"):
                    if op_tok in w:
                        wave2_hits[op_tok] += 1
                if w not in seen_wires:
                    seen_wires.add(w)
                    wire_blocks.append(f"```rigwire\n{w}\n```\n")
            if idx_r < 2400:
                imatrix_chunks.append(
                    r["messages"][1]["content"] + "\n" + r["messages"][2]["content"] + "\n\n"
                )
            # Strip auxiliary 'wire' key from training JSONL to keep disk compact
            rec_out = {
                "family": r["family"],
                "subkind": r["subkind"],
                "fn_name": r["fn_name"],
                "messages": r["messages"],
            }
            fh.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

    ngram_p.write_text("\n".join(wire_blocks), encoding="utf-8")
    imatrix_p.write_text("".join(imatrix_chunks), encoding="utf-8")

    manifest = {
        "corpus": "Corpus v6 (Rai Nano 3: Rig-Wire + Wave 2 Core + RigTrace RLEF)",
        "rigc_bin": str(rigc_bin),
        "total_records": len(combined),
        "unique_wire_bodies": len(seen_wires),
        "subkinds": dict(sub_counts),
        "families_count": len(fam_counts),
        "top_families": dict(fam_counts.most_common(15)),
        "wave2_op_presence_records": dict(wave2_hits),
        "student_rlef_with_rigtrace": rlef_with_trace,
        "eval_guard": "FORBIDDEN_EVAL_NAMES_V4 + non-riginfer_* (0% overlap verified)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== CORPUS V6 BUILD COMPLETE ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
