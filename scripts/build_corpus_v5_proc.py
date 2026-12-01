#!/usr/bin/env python3
"""Build Corpus v5 Procedural + Compositional Core (`data/rig_sft_v5_proc.jsonl`).

Generates ~25,000+ genuinely diverse, compositional, multi-style Rig typed-SSA training
examples formatted with the train-inference aligned `v3_compact` prompt:
  1. Compositional random-DAG pure int/bit/unsigned/i32/cast/select programs
  2. Compositional multi-block CFG loops (recurrences, div/rem, halving, binary-search, nested, bit-loops)
  3. Compositional pointer/memory algorithms (i64/i32/f32/u8 scans, in-place muts, two-buffer ops)
  4. Compositional f32/f64 scalar & f32x4/f32x8 SIMD vector algorithms
  5. Multi-function neighbor helpers + std/str.rig, std/mem.rig, std/vec.rig compositions
  6. SPIR-V GPU 1D & 2D `kernel fn`s (f32/i32/i64/f32x4 buffers)
  7. Authentic `rigc --stack-guard` compiler-error repairs (14 error codes, attempt-1 & attempt-2 feedback)
  8. Realistic semantic-bug repairs (14 logic bug classes with failing counterexamples)
  9. Calibrated CLARIFY vs clear-with-explicit-preconditions boundary contrasts

100% compiled by real `rigc --stack-guard` (zero invalid Rig code enters training).
Strictly asserts `assert_no_eval_leakage` against `FORBIDDEN_EVAL_NAMES_V3` (0% overlap with
v2, eval_dev_v3, and SEALED eval_holdout_v3).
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

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper  # noqa: E402
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, assert_no_eval_leakage  # noqa: E402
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
from rigai.rig_source import parse_functions, sha256_text  # noqa: E402
from rigai.synth import SynthSpec, _default_stub  # noqa: E402
from rigai.workers import build_worker_messages  # noqa: E402

PROMPT_VERSION = "v3_compact"


def _render_spec_file(spec: SynthSpec, body: str, workgroup: tuple[int, int, int] | None = None) -> str:
    parts: list[str] = []
    for imp in spec.imports:
        parts.append(f'import "{imp}"')
    if spec.imports:
        parts.append("")
    if spec.neighbor_source:
        parts.append(spec.neighbor_source.strip())
        parts.append("")
    prefix = "kernel fn" if spec.is_kernel else "fn"
    p_str = ", ".join(f"{n}: {t}" for n, t in spec.params)
    lines = [f"{prefix} {spec.fn_name}({p_str}) -> {spec.ret}"]
    if workgroup is not None:
        lines.append(f"  workgroup [{workgroup[0]}, {workgroup[1]}, {workgroup[2]}]")
    if spec.effects:
        lines.append(f"  effects [{', '.join(spec.effects)}]")
    if spec.require_clause:
        lines.append(spec.require_clause.rstrip())
    lines.append("{")
    lines.append(body.strip("\n"))
    lines.append("}")
    parts.append("\n".join(lines))
    return "\n".join(parts) + "\n"


def _make_ctx(
    spec: SynthSpec,
    current_body: str,
    *,
    attempt: int = 1,
    feedback: RepairFeedback | None = None,
    workgroup: tuple[int, int, int] | None = None,
) -> WorkerContext:
    src = _render_spec_file(spec, current_body, workgroup=workgroup)
    fns = parse_functions(src)
    target = fns[spec.fn_name]
    neighbors = tuple(fn.full_text for k, fn in fns.items() if k != spec.fn_name)
    helpers = spec.helper_signatures or tuple(
        fn.signature_summary for k, fn in fns.items() if k != spec.fn_name
    )
    wo = WorkOrder(
        order_id=f"c5_{spec.fn_name}",
        source=SourceIdentity(
            repo_revision="corpus-v5-proc",
            compiler_revision="f51bb95",
            target_file=f"synth/{spec.fn_name}.rig",
            function_name=spec.fn_name,
            source_digest=sha256_text(src),
        ),
        scope=ScopeSpec(
            function_name=spec.fn_name,
            expected_params=tuple(t for _, t in spec.params),
            expected_ret=spec.ret,
            expected_effects=spec.effects,
            is_kernel=spec.is_kernel,
        ),
        contract=spec.contract,
        acceptance=AcceptanceSpec(
            check_name=f"c5-{spec.family}",
            description=spec.acceptance_desc,
        ),
        budget=BudgetSpec(max_attempts=2, wall_clock_s=30.0),
        neighbor_functions=tuple(k for k in fns if k != spec.fn_name),
        helper_signatures=helpers,
    )
    return WorkerContext(
        work_order=wo,
        target_header=target.header,
        current_function_source=target.full_text,
        neighbor_sources=neighbors,
        helper_signatures=helpers,
        attempt=attempt,
        feedback=feedback,
    )


def _rec(spec: SynthSpec, ctx: WorkerContext, assistant_text: str, subkind: str) -> dict[str, Any]:
    msgs = build_worker_messages(ctx, raw_output=False, prompt_version=PROMPT_VERSION)
    msgs.append({"role": "assistant", "content": assistant_text})
    return {
        "family": spec.family,
        "subkind": subkind,
        "fn_name": spec.fn_name,
        "messages": msgs,
        "body": spec.body,
    }


# ===========================================================================
# 1. Compositional Random-DAG Pure Int / Bit / i32 / Unsigned / Cast / Select
# ===========================================================================

_VAR_POOLS = [
    ["%a", "%b", "%c", "%d", "%e", "%f"],
    ["%x", "%y", "%z", "%w", "%u", "%v"],
    ["%p", "%q", "%r", "%s", "%t", "%k"],
    ["%v0", "%v1", "%v2", "%v3", "%v4", "%v5"],
]


def _gen_int_dag(rng: random.Random, idx: int) -> SynthSpec:
    mode = rng.choice(["i64_dag", "i64_dag", "i32_cast_dag", "unsigned_dag", "bit_isa_dag", "bool_pred_dag", "piecewise_dag"])
    vpool = rng.choice(_VAR_POOLS)

    if mode == "i64_dag":
        arity = rng.randint(2, 5)
        params = [(vpool[i], "i64") for i in range(arity)]
        fn = f"c5_idag_{idx}"
        assert_no_eval_leakage(fn)
        n_steps = rng.randint(3, 9)
        vals = [p[0] for p in params]
        exprs = {p[0]: p[0] for p in params}
        lines = ["entry:"]
        ops = [
            ("add.i64", "+"),
            ("sub.i64", "-"),
            ("mul.i64", "*"),
            ("and.i64", "&"),
            ("or.i64", "|"),
            ("xor.i64", "^"),
        ]
        for s in range(n_steps):
            dst = f"%t{s}"
            kind = rng.choice(["bin", "bin", "const_op", "shift", "select"])
            if kind == "bin":
                op, sym = rng.choice(ops)
                lhs = rng.choice(vals)
                rhs = rng.choice(vals)
                lines.append(f"  {dst}: i64 = {op} {lhs}, {rhs}")
                exprs[dst] = f"({exprs[lhs]} {sym} {exprs[rhs]})"
            elif kind == "const_op":
                op, sym = rng.choice(ops)
                lhs = rng.choice(vals)
                c = rng.choice([-17, -7, -3, -1, 1, 3, 5, 7, 13, 15, 31, 63, 255])
                lines.append(f"  {dst}: i64 = {op} {lhs}, {c}:i64")
                exprs[dst] = f"({exprs[lhs]} {sym} {c})"
            elif kind == "shift":
                op, sym = rng.choice([("shl.i64", "<<"), ("shr.i64", ">>u"), ("sar.i64", ">>s")])
                lhs = rng.choice(vals)
                sh = rng.choice([1, 2, 3, 4, 5, 8, 12, 16])
                lines.append(f"  {dst}: i64 = {op} {lhs}, {sh}:i64")
                exprs[dst] = f"({exprs[lhs]} {sym} {sh})"
            else:
                cmp_op, csym = rng.choice([("lt.i64", "<"), ("le.i64", "<="), ("gt.i64", ">"), ("ge.i64", ">="), ("eq.i64", "=="), ("ne.i64", "!=")])
                a, b, vt, vf = rng.choice(vals), rng.choice(vals), rng.choice(vals), rng.choice(vals)
                cname = f"%c{s}"
                lines.append(f"  {cname}: bool = {cmp_op} {a}, {b}")
                lines.append(f"  {dst}: i64 = select.i64 {cname}, {vt}, {vf}")
                exprs[dst] = f"({exprs[vt]} if {exprs[a]} {csym} {exprs[b]} else {exprs[vf]})"
            vals.append(dst)
        last = vals[-1]
        lines.append(f"  ret {last}")
        # Keep contract clean & readable by showing exact step-by-step specification
        spec_desc = []
        for ln in lines[1:-1]:
            spec_desc.append(ln.strip())
        style = rng.randint(0, 2)
        if style == 0:
            contract = f"Evaluate the signed i64 expression `{exprs[last]}` (where `>>u` is logical `shr.i64` and `>>s` is arithmetic `sar.i64`)."
        elif style == 1:
            contract = f"Compute and return in signed i64: {exprs[last]} (`>>u` = logical shift right, `>>s` = arithmetic shift right)."
        else:
            contract = f"Return the 64-bit integer result of `{exprs[last]}` (use `shr.i64` for `>>u`, `sar.i64` for `>>s`, and `select.i64` for conditionals)."
        return SynthSpec("c5_idag", fn, params, "i64", ("pure", "leaf"), contract, "\n".join(lines), _default_stub("i64"))

    if mode == "i32_cast_dag":
        sub = rng.choice(["widen_add_clamp", "pack_two_i32_xor", "i32_arith_ret32", "i32_cmp_bool", "trunc_mask_i32"])
        fn = f"c5_i32_{sub}_{idx}"
        assert_no_eval_leakage(fn)
        if sub == "widen_add_clamp":
            lo = rng.choice([-1000, -32768, -100000, -2147483648])
            hi = rng.choice([1000, 32767, 100000, 2147483647])
            k = rng.choice([2, 3, 5, 7])
            contract = f"Sign-extend `i32` %a and %b to `i64` (`sext.i64`), compute {k} * %a + %b, clamp to [{lo}, {hi}], and truncate back to `i32` (`trunc.i32`)."
            body = (
                f"entry:\n"
                f"  %a64: i64 = sext.i64 %a\n"
                f"  %b64: i64 = sext.i64 %b\n"
                f"  %ka: i64 = mul.i64 %a64, {k}:i64\n"
                f"  %s: i64 = add.i64 %ka, %b64\n"
                f"  %gt: bool = gt.i64 %s, {hi}:i64\n"
                f"  %c1: i64 = select.i64 %gt, {hi}:i64, %s\n"
                f"  %lt: bool = lt.i64 %c1, {lo}:i64\n"
                f"  %c2: i64 = select.i64 %lt, {lo}:i64, %c1\n"
                f"  %r: i32 = trunc.i32 %c2\n"
                f"  ret %r"
            )
            return SynthSpec("c5_i32", fn, [("%a", "i32"), ("%b", "i32")], "i32", ("pure", "leaf"), contract, body, _default_stub("i32"))
        if sub == "pack_two_i32_xor":
            k = rng.choice([1, 3, 7, 15, 255])
            contract = f"Zero-extend `i32` %x and %y to `i64` (`zext.i64`), return ((zext(%x) << 16) ^ zext(%y)) + {k}."
            body = (
                f"entry:\n"
                f"  %x64: i64 = zext.i64 %x\n"
                f"  %y64: i64 = zext.i64 %y\n"
                f"  %xs: i64 = shl.i64 %x64, 16:i64\n"
                f"  %xo: i64 = xor.i64 %xs, %y64\n"
                f"  %r: i64 = add.i64 %xo, {k}:i64\n"
                f"  ret %r"
            )
            return SynthSpec("c5_i32", fn, [("%x", "i32"), ("%y", "i32")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "i32_arith_ret32":
            sh = rng.choice([1, 2, 3, 4, 8])
            c = rng.choice([-11, -5, 3, 9, 17, 42])
            contract = f"Compute ((%a * %b) + ({c})) >>s {sh} in signed 32-bit `i32` wrapping arithmetic (`mul.i32`, `add.i32`, `sar.i32`)."
            body = (
                f"entry:\n"
                f"  %p: i32 = mul.i32 %a, %b\n"
                f"  %s: i32 = add.i32 %p, {c}:i32\n"
                f"  %r: i32 = sar.i32 %s, {sh}:i32\n"
                f"  ret %r"
            )
            return SynthSpec("c5_i32", fn, [("%a", "i32"), ("%b", "i32")], "i32", ("pure", "leaf"), contract, body, _default_stub("i32"))
        if sub == "i32_cmp_bool":
            op, desc = rng.choice([
                ("ult.i32", "unsigned 32-bit %a <u %b"),
                ("uge.i32", "unsigned 32-bit %a >=u %b"),
                ("lt.i32", "signed 32-bit %a < %b"),
                ("ge.i32", "signed 32-bit %a >= %b"),
            ])
            contract = f"Return 1:bool iff {desc} (using `{op}`)."
            body = f"entry:\n  %r: bool = {op} %a, %b\n  ret %r"
            return SynthSpec("c5_i32", fn, [("%a", "i32"), ("%b", "i32")], "bool", ("pure", "leaf"), contract, body, _default_stub("bool"))
        sh = rng.choice([8, 16, 24, 32])
        mask = rng.choice([0xFF, 0xFFFF, 0xFFF, 0x7FFF])
        contract = f"Logical-shift `i64` %x right by {sh}, mask with {mask}, and truncate to `i32` (`trunc.i32`)."
        body = (
            f"entry:\n"
            f"  %s: i64 = shr.i64 %x, {sh}:i64\n"
            f"  %m: i64 = and.i64 %s, {mask}:i64\n"
            f"  %r: i32 = trunc.i32 %m\n"
            f"  ret %r"
        )
        return SynthSpec("c5_i32", fn, [("%x", "i64")], "i32", ("pure", "leaf"), contract, body, _default_stub("i32"))

    if mode == "unsigned_dag":
        sub = rng.choice(["udiv_urem_mix", "uclamp_diff", "ucompare_sel", "u32_divrem"])
        fn = f"c5_uns_{sub}_{idx}"
        assert_no_eval_leakage(fn)
        if sub == "udiv_urem_mix":
            k = rng.choice([3, 5, 7, 10, 12, 16, 60, 100, 255])
            w = rng.choice([2, 3, 5, 10])
            contract = f"Using unsigned 64-bit `udiv.i64` and `urem.i64`, return (%x /u {k}) * {w} + (%x %u {k})."
            body = (
                f"entry:\n"
                f"  %q: i64 = udiv.i64 %x, {k}:i64\n"
                f"  %remv: i64 = urem.i64 %x, {k}:i64\n"
                f"  %qw: i64 = mul.i64 %q, {w}:i64\n"
                f"  %r: i64 = add.i64 %qw, %remv\n"
                f"  ret %r"
            )
            return SynthSpec("c5_uns", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "uclamp_diff":
            contract = "Return unsigned 64-bit saturating subtraction max(0, %a -u %b): %a - %b if %a >u %b (`ugt.i64`), else 0:i64."
            body = (
                "entry:\n"
                "  %gt: bool = ugt.i64 %a, %b\n"
                "  %d: i64 = sub.i64 %a, %b\n"
                "  %r: i64 = select.i64 %gt, %d, 0:i64\n"
                "  ret %r"
            )
            return SynthSpec("c5_uns", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "ucompare_sel":
            contract = "Return the unsigned 64-bit minimum of %a, %b, %c using `ult.i64` and `select.i64`."
            body = (
                "entry:\n"
                "  %c1: bool = ult.i64 %a, %b\n"
                "  %m1: i64 = select.i64 %c1, %a, %b\n"
                "  %c2: bool = ult.i64 %m1, %c\n"
                "  %r: i64 = select.i64 %c2, %m1, %c\n"
                "  ret %r"
            )
            return SynthSpec("c5_uns", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        k = rng.choice([7, 10, 13, 25, 64])
        contract = f"Using unsigned 32-bit `udiv.i32` and `urem.i32`, return (%x /u {k}) + (%x %u {k}) as `i32`."
        body = (
            f"entry:\n"
            f"  %q: i32 = udiv.i32 %x, {k}:i32\n"
            f"  %m: i32 = urem.i32 %x, {k}:i32\n"
            f"  %r: i32 = add.i32 %q, %m\n"
            f"  ret %r"
        )
        return SynthSpec("c5_uns", fn, [("%x", "i32")], "i32", ("pure", "leaf"), contract, body, _default_stub("i32"))

    if mode == "bit_isa_dag":
        sub = rng.choice(["popcnt_diff", "tzcnt_mask", "lzcnt_shift", "bswap_hi", "bit_merge", "nibble_swap"])
        fn = f"c5_bit_{sub}_{idx}"
        assert_no_eval_leakage(fn)
        if sub == "popcnt_diff":
            contract = "Return popcount(%a & %b) + popcount(%a ^ %b) using `popcnt.i64`."
            body = (
                "entry:\n"
                "  %an: i64 = and.i64 %a, %b\n"
                "  %xo: i64 = xor.i64 %a, %b\n"
                "  %p1: i64 = popcnt.i64 %an\n"
                "  %p2: i64 = popcnt.i64 %xo\n"
                "  %r: i64 = add.i64 %p1, %p2\n"
                "  ret %r"
            )
            return SynthSpec("c5_bit", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "tzcnt_mask":
            contract = "Return `tzcnt.i64 %x` + `lzcnt.i64 %x` (total leading + trailing zero bits; 128 if %x == 0)."
            body = (
                "entry:\n"
                "  %tz: i64 = tzcnt.i64 %x\n"
                "  %lz: i64 = lzcnt.i64 %x\n"
                "  %r: i64 = add.i64 %tz, %lz\n"
                "  ret %r"
            )
            return SynthSpec("c5_bit", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "lzcnt_shift":
            contract = "Normalize non-zero %x by shifting it left by `lzcnt.i64 %x` so its highest set bit moves to bit 63 (return 0:i64 if %x == 0)."
            body = (
                "entry:\n"
                "  %z: bool = eq.i64 %x, 0:i64\n"
                "  br %z, zero, nz\n"
                "zero:\n"
                "  ret 0:i64\n"
                "nz:\n"
                "  %lz: i64 = lzcnt.i64 %x\n"
                "  %r: i64 = shl.i64 %x, %lz\n"
                "  ret %r"
            )
            return SynthSpec("c5_bit", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "bswap_hi":
            contract = "Byte-swap %x using `bswap.i64` and XOR the result with %y."
            body = (
                "entry:\n"
                "  %sw: i64 = bswap.i64 %x\n"
                "  %r: i64 = xor.i64 %sw, %y\n"
                "  ret %r"
            )
            return SynthSpec("c5_bit", fn, [("%x", "i64"), ("%y", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "bit_merge":
            contract = "Bitwise mux: for each bit position choose bit from %a where %mask is 1, else from %b: (%a & %mask) | (%b & ~%mask)."
            body = (
                "entry:\n"
                "  %nm: i64 = xor.i64 %mask, -1:i64\n"
                "  %p1: i64 = and.i64 %a, %mask\n"
                "  %p2: i64 = and.i64 %b, %nm\n"
                "  %r: i64 = or.i64 %p1, %p2\n"
                "  ret %r"
            )
            return SynthSpec("c5_bit", fn, [("%a", "i64"), ("%b", "i64"), ("%mask", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        contract = "Swap the two 4-bit nibbles of the low byte of %x and zero upper bits: ((%x & 15) << 4) | ((%x >>u 4) & 15)."
        body = (
            "entry:\n"
            "  %lo: i64 = and.i64 %x, 15:i64\n"
            "  %lo4: i64 = shl.i64 %lo, 4:i64\n"
            "  %hi0: i64 = shr.i64 %x, 4:i64\n"
            "  %hi: i64 = and.i64 %hi0, 15:i64\n"
            "  %r: i64 = or.i64 %lo4, %hi\n"
            "  ret %r"
        )
        return SynthSpec("c5_bit", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if mode == "bool_pred_dag":
        fn = f"c5_bool_{idx}"
        assert_no_eval_leakage(fn)
        t1, t2 = rng.randint(-20, 10), rng.randint(15, 60)
        sub = rng.choice(["range_or_eq", "xor_cond", "not_in_range", "majority3"])
        if sub == "range_or_eq":
            contract = f"Return 1:bool iff ({t1} <= %x <= {t2}) OR (%y == 0), else 0:bool."
            body = (
                f"entry:\n"
                f"  %c1: bool = ge.i64 %x, {t1}:i64\n"
                f"  %c2: bool = le.i64 %x, {t2}:i64\n"
                f"  %in: bool = and.bool %c1, %c2\n"
                f"  %yz: bool = eq.i64 %y, 0:i64\n"
                f"  %r: bool = or.bool %in, %yz\n"
                f"  ret %r"
            )
            return SynthSpec("c5_bool", fn, [("%x", "i64"), ("%y", "i64")], "bool", ("pure", "leaf"), contract, body, _default_stub("bool"))
        if sub == "xor_cond":
            contract = f"Return 1:bool iff exactly one of (%x > {t1}) or (%y > {t2}) holds (using `xor.bool`)."
            body = (
                f"entry:\n"
                f"  %a: bool = gt.i64 %x, {t1}:i64\n"
                f"  %b: bool = gt.i64 %y, {t2}:i64\n"
                f"  %r: bool = xor.bool %a, %b\n"
                f"  ret %r"
            )
            return SynthSpec("c5_bool", fn, [("%x", "i64"), ("%y", "i64")], "bool", ("pure", "leaf"), contract, body, _default_stub("bool"))
        if sub == "not_in_range":
            contract = f"Return 1:bool iff %x is strictly OUTSIDE [{t1}, {t2}] (i.e. NOT ({t1} <= %x <= {t2}), using `xor.bool ..., 1:bool`)."
            body = (
                f"entry:\n"
                f"  %c1: bool = ge.i64 %x, {t1}:i64\n"
                f"  %c2: bool = le.i64 %x, {t2}:i64\n"
                f"  %in: bool = and.bool %c1, %c2\n"
                f"  %r: bool = xor.bool %in, 1:bool\n"
                f"  ret %r"
            )
            return SynthSpec("c5_bool", fn, [("%x", "i64")], "bool", ("pure", "leaf"), contract, body, _default_stub("bool"))
        contract = "Return 1:bool iff at least two of the three booleans %a, %b, %c are 1:bool."
        body = (
            "entry:\n"
            "  %ab: bool = and.bool %a, %b\n"
            "  %ac: bool = and.bool %a, %c\n"
            "  %bc: bool = and.bool %b, %c\n"
            "  %t: bool = or.bool %ab, %ac\n"
            "  %r: bool = or.bool %t, %bc\n"
            "  ret %r"
        )
        return SynthSpec("c5_bool", fn, [("%a", "bool"), ("%b", "bool"), ("%c", "bool")], "bool", ("pure", "leaf"), contract, body, _default_stub("bool"))

    # piecewise_dag
    fn = f"c5_pw_{idx}"
    assert_no_eval_leakage(fn)
    b1, b2 = rng.randint(-15, 0), rng.randint(5, 30)
    k1, k2, k3 = rng.randint(2, 6), rng.randint(-5, 5), rng.randint(10, 50)
    contract = f"Piecewise i64 function: if %x < {b1} return %x * {k1}; else if %x <= {b2} return %x + ({k2}); else return {k3} - %x."
    body = (
        f"entry:\n"
        f"  %c1: bool = lt.i64 %x, {b1}:i64\n"
        f"  br %c1, br1, chk2\n"
        f"br1:\n"
        f"  %r1: i64 = mul.i64 %x, {k1}:i64\n"
        f"  ret %r1\n"
        f"chk2:\n"
        f"  %c2: bool = le.i64 %x, {b2}:i64\n"
        f"  br %c2, br2, br3\n"
        f"br2:\n"
        f"  %r2: i64 = add.i64 %x, {k2}:i64\n"
        f"  ret %r2\n"
        f"br3:\n"
        f"  %r3: i64 = sub.i64 {k3}:i64, %x\n"
        f"  ret %r3"
    )
    return SynthSpec("c5_pw", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))


# ===========================================================================
# 2. Compositional Multi-Block CFG Loops
# ===========================================================================

def _gen_cfg_loop(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "step_acc", "div_while", "recurrence2", "cond_filter_loop",
        "bit_scan_loop", "bsearch_fn", "nested_pair_count", "countdown_mul",
    ])
    fn = f"c5_loop_{kind}_{idx}"
    assert_no_eval_leakage(fn)

    if kind == "step_acc":
        step = rng.choice([1, 2, 3, 4, 5])
        op, oname, init = rng.choice([
            ("add.i64", "sum", 0),
            ("xor.i64", "bitwise XOR", 0),
        ])
        mult = rng.choice([1, 2, 3])
        contract = (
            f"Starting at %lo and incrementing by {step} while <= %hi, compute the {oname} of "
            f"{'(k * ' + str(mult) + ')' if mult > 1 else 'k'}. Return {init}:i64 if %lo > %hi."
        )
        term_line = f"  %term: i64 = mul.i64 %k, {mult}:i64\n" if mult > 1 else ""
        op_arg = "%term" if mult > 1 else "%k"
        body = (
            f"entry:\n"
            f"  %empty: bool = gt.i64 %lo, %hi\n"
            f"  br %empty, done({init}:i64), loop(%lo, {init}:i64)\n"
            f"loop(%k: i64, %acc: i64):\n"
            f"{term_line}"
            f"  %acc2: i64 = {op} %acc, {op_arg}\n"
            f"  %k2: i64 = add.i64 %k, {step}:i64\n"
            f"  %more: bool = le.i64 %k2, %hi\n"
            f"  br %more, loop(%k2, %acc2), done(%acc2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_loop", fn, [("%lo", "i64"), ("%hi", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "div_while":
        base = rng.choice([2, 3, 4, 5, 8, 10, 16])
        metric = rng.choice(["count_nonzero_digits", "sum_sq_digits", "weighted_digits"])
        if metric == "count_nonzero_digits":
            contract = f"Count how many non-zero base-{base} digits appear in positive %n. Return 0:i64 if %n <= 0."
            body = (
                f"entry:\n"
                f"  %le0: bool = le.i64 %n, 0:i64\n"
                f"  br %le0, done(0:i64), loop(%n, 0:i64)\n"
                f"loop(%x: i64, %cnt: i64):\n"
                f"  %d: i64 = rem.i64 %x, {base}:i64\n"
                f"  %nz: bool = ne.i64 %d, 0:i64\n"
                f"  %inc: i64 = zext.i64 %nz\n"
                f"  %cnt2: i64 = add.i64 %cnt, %inc\n"
                f"  %x2: i64 = div.i64 %x, {base}:i64\n"
                f"  %more: bool = gt.i64 %x2, 0:i64\n"
                f"  br %more, loop(%x2, %cnt2), done(%cnt2)\n"
                f"done(%r: i64):\n"
                f"  ret %r"
            )
        elif metric == "sum_sq_digits":
            contract = f"Return the sum of squares of the base-{base} digits of %n (0:i64 if %n <= 0)."
            body = (
                f"entry:\n"
                f"  %le0: bool = le.i64 %n, 0:i64\n"
                f"  br %le0, done(0:i64), loop(%n, 0:i64)\n"
                f"loop(%x: i64, %acc: i64):\n"
                f"  %d: i64 = rem.i64 %x, {base}:i64\n"
                f"  %sq: i64 = mul.i64 %d, %d\n"
                f"  %acc2: i64 = add.i64 %acc, %sq\n"
                f"  %x2: i64 = div.i64 %x, {base}:i64\n"
                f"  %more: bool = gt.i64 %x2, 0:i64\n"
                f"  br %more, loop(%x2, %acc2), done(%acc2)\n"
                f"done(%r: i64):\n"
                f"  ret %r"
            )
        else:
            contract = f"Compute weighted sum of base-{base} digits of %n where digit at position p (0=LSB) has weight (p + 1). Return 0:i64 if %n <= 0."
            body = (
                f"entry:\n"
                f"  %le0: bool = le.i64 %n, 0:i64\n"
                f"  br %le0, done(0:i64), loop(%n, 1:i64, 0:i64)\n"
                f"loop(%x: i64, %w: i64, %acc: i64):\n"
                f"  %d: i64 = rem.i64 %x, {base}:i64\n"
                f"  %wd: i64 = mul.i64 %d, %w\n"
                f"  %acc2: i64 = add.i64 %acc, %wd\n"
                f"  %x2: i64 = div.i64 %x, {base}:i64\n"
                f"  %w2: i64 = add.i64 %w, 1:i64\n"
                f"  %more: bool = gt.i64 %x2, 0:i64\n"
                f"  br %more, loop(%x2, %w2, %acc2), done(%acc2)\n"
                f"done(%r: i64):\n"
                f"  ret %r"
            )
        return SynthSpec("c5_loop", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "recurrence2":
        a0, a1 = rng.randint(0, 3), rng.randint(1, 4)
        c1, c2 = rng.choice([1, 2, 3]), rng.choice([1, 2, -1])
        contract = f"Compute the %n-th term of recurrence f(0)={a0}, f(1)={a1}, f(k) = {c1}*f(k-1) + ({c2})*f(k-2). Return {a0}:i64 if %n <= 0."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 %n, 0:i64\n"
            f"  br %le0, done({a0}:i64), loop(0:i64, {a0}:i64, {a1}:i64)\n"
            f"loop(%i: i64, %p: i64, %q: i64):\n"
            f"  %hit: bool = eq.i64 %i, %n\n"
            f"  br %hit, done(%p), step(%i, %p, %q)\n"
            f"step(%si: i64, %sp: i64, %sq: i64):\n"
            f"  %t1: i64 = mul.i64 %sq, {c1}:i64\n"
            f"  %t2: i64 = mul.i64 %sp, {c2}:i64\n"
            f"  %nxt: i64 = add.i64 %t1, %t2\n"
            f"  %i2: i64 = add.i64 %si, 1:i64\n"
            f"  br loop(%i2, %sq, %nxt)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_loop", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "cond_filter_loop":
        m1 = rng.choice([2, 3, 4, 6, 7])
        m2 = rng.choice([5, 7, 9, 11])
        if m1 == m2:
            m2 = 11
        contract = f"Count integers k in 1..%n inclusive that are divisible by {m1} and NOT divisible by {m2}. Return 0:i64 if %n <= 0."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 %n, 0:i64\n"
            f"  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
            f"loop(%k: i64, %cnt: i64):\n"
            f"  %r1: i64 = rem.i64 %k, {m1}:i64\n"
            f"  %r2: i64 = rem.i64 %k, {m2}:i64\n"
            f"  %ok1: bool = eq.i64 %r1, 0:i64\n"
            f"  %ok2: bool = ne.i64 %r2, 0:i64\n"
            f"  %ok: bool = and.bool %ok1, %ok2\n"
            f"  %inc: i64 = zext.i64 %ok\n"
            f"  %cnt2: i64 = add.i64 %cnt, %inc\n"
            f"  %k2: i64 = add.i64 %k, 1:i64\n"
            f"  %more: bool = le.i64 %k2, %n\n"
            f"  br %more, loop(%k2, %cnt2), done(%cnt2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_loop", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "bit_scan_loop":
        width = rng.choice([8, 12, 24, 40])
        contract = f"Sum the bit positions i (0 <= i < {width}) where bit i of %x is 1."
        body = (
            f"entry:\n"
            f"  br loop(0:i64, 0:i64)\n"
            f"loop(%i: i64, %acc: i64):\n"
            f"  %sh: i64 = shr.i64 %x, %i\n"
            f"  %bit: i64 = and.i64 %sh, 1:i64\n"
            f"  %set: bool = ne.i64 %bit, 0:i64\n"
            f"  %addv: i64 = select.i64 %set, %i, 0:i64\n"
            f"  %acc2: i64 = add.i64 %acc, %addv\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, {width}:i64\n"
            f"  br %more, loop(%i2, %acc2), done(%acc2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_loop", fn, [("%x", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "bsearch_fn":
        c = rng.choice([2, 3, 5])
        contract = f"Find the largest integer k >= 0 such that k*(k + {c}) <= %n (0 <= %n <= 10^12) via binary search. Return 0:i64 if %n <= 0."
        body = (
            f"entry:\n"
            f"  %le0: bool = le.i64 %n, 0:i64\n"
            f"  br %le0, done(0:i64), loop(0:i64, 1000001:i64)\n"
            f"loop(%lo: i64, %hi: i64):\n"
            f"  %d: i64 = sub.i64 %hi, %lo\n"
            f"  %end: bool = le.i64 %d, 1:i64\n"
            f"  br %end, done(%lo), step(%lo, %hi)\n"
            f"step(%slo: i64, %shi: i64):\n"
            f"  %df: i64 = sub.i64 %shi, %slo\n"
            f"  %hf: i64 = shr.i64 %df, 1:i64\n"
            f"  %mid: i64 = add.i64 %slo, %hf\n"
            f"  %mc: i64 = add.i64 %mid, {c}:i64\n"
            f"  %val: i64 = mul.i64 %mid, %mc\n"
            f"  %ok: bool = le.i64 %val, %n\n"
            f"  %nlo: i64 = select.i64 %ok, %mid, %slo\n"
            f"  %nhi: i64 = select.i64 %ok, %shi, %mid\n"
            f"  br loop(%nlo, %nhi)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_loop", fn, [("%n", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    if kind == "nested_pair_count":
        contract = "Count pairs (i, j) with 1 <= i < j <= %n whose sum i + j is divisible by %m (%m > 0). Return 0:i64 if %n < 2."
        body = (
            "entry:\n"
            "  %lt2: bool = lt.i64 %n, 2:i64\n"
            "  br %lt2, done(0:i64), outer(1:i64, 0:i64)\n"
            "outer(%i: i64, %cnt: i64):\n"
            "  %j0: i64 = add.i64 %i, 1:i64\n"
            "  %hasj: bool = le.i64 %j0, %n\n"
            "  br %hasj, inner(%i, %j0, %cnt), done(%cnt)\n"
            "inner(%ii: i64, %j: i64, %ic: i64):\n"
            "  %s: i64 = add.i64 %ii, %j\n"
            "  %rm: i64 = rem.i64 %s, %m\n"
            "  %hit: bool = eq.i64 %rm, 0:i64\n"
            "  %inc: i64 = zext.i64 %hit\n"
            "  %ic2: i64 = add.i64 %ic, %inc\n"
            "  %j2: i64 = add.i64 %j, 1:i64\n"
            "  %jmore: bool = le.i64 %j2, %n\n"
            "  %i2: i64 = add.i64 %ii, 1:i64\n"
            "  br %jmore, inner(%ii, %j2, %ic2), outer(%i2, %ic2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("c5_loop", fn, [("%n", "i64"), ("%m", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))

    # countdown_mul
    contract = "Return the rising factorial product %a * (%a + 1) * ... * (%a + %k - 1). Return 1:i64 if %k <= 0."
    body = (
        "entry:\n"
        "  %le0: bool = le.i64 %k, 0:i64\n"
        "  br %le0, done(1:i64), loop(0:i64, 1:i64)\n"
        "loop(%i: i64, %acc: i64):\n"
        "  %term: i64 = add.i64 %a, %i\n"
        "  %acc2: i64 = mul.i64 %acc, %term\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %k\n"
        "  br %more, loop(%i2, %acc2), done(%acc2)\n"
        "done(%r: i64):\n"
        "  ret %r"
    )
    return SynthSpec("c5_loop", fn, [("%a", "i64"), ("%k", "i64")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))


# ===========================================================================
# 3. Compositional Pointer & Memory Algorithms
# ===========================================================================

def _gen_mem_ptr(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "scan_cond_sum", "scan_xor_i64", "scan_i32_sum", "scan_all_gt",
        "inplace_affine_i64", "inplace_zero_neg", "inplace_shift_i32",
        "two_buf_sub", "two_buf_filter_lt", "two_buf_scale_copy",
        "bytes_count_range", "bytes_copy_xor",
    ])
    fn = f"c5_mem_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    eff = ("no_syscall", "no_alloc", "leaf")

    if kind == "scan_cond_sum":
        cmp_op, cdesc = rng.choice([("gt.i64", ">"), ("ge.i64", ">="), ("lt.i64", "<"), ("ne.i64", "!=")])
        contract = f"Return the sum of elements in i64 array %a (length %n) satisfying a[i] {cdesc} %thr. Return 0:i64 if %n <= 0."
        body = (
            f"entry:\n"
            f"  %empty: bool = le.i64 %n, 0:i64\n"
            f"  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            f"loop(%i: i64, %acc: i64):\n"
            f"  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n"
            f"  %ok: bool = {cmp_op} %v, %thr\n"
            f"  %addv: i64 = select.i64 %ok, %v, 0:i64\n"
            f"  %acc2: i64 = add.i64 %acc, %addv\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, %n\n"
            f"  br %more, loop(%i2, %acc2), done(%acc2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64"), ("%thr", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "scan_xor_i64":
        contract = "Return the bitwise XOR of all %n i64 elements in %a (0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %acc2: i64 = xor.i64 %acc, %v\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %acc2), done(%acc2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "scan_i32_sum":
        contract = "Sum %n contiguous signed `i32` elements at %a (4-byte stride, sign-extending each via `sext.i64`) and return the `i64` sum (0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %off: i64 = mul.i64 %i, 4:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v32: i32 = load.i32 %p\n"
            "  %v: i64 = sext.i64 %v32\n"
            "  %acc2: i64 = add.i64 %acc, %v\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %acc2), done(%acc2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "scan_all_gt":
        contract = "Return 1:bool iff every one of the %n signed i64 elements in %a is strictly greater than %thr (1:bool if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, ret_true, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %bad: bool = le.i64 %v, %thr\n"
            "  br %bad, ret_false, next(%i)\n"
            "next(%ni: i64):\n"
            "  %i2: i64 = add.i64 %ni, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), ret_true\n"
            "ret_true:\n"
            "  ret 1:bool\n"
            "ret_false:\n"
            "  ret 0:bool"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64"), ("%thr", "i64")], "bool", eff, contract, body, _default_stub("bool"))

    if kind == "inplace_affine_i64":
        contract = "Update %a[i] = %a[i] * %scale + %bias in place for i = 0..%n-1. Do nothing if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %sv: i64 = mul.i64 %v, %scale\n"
            "  %nv: i64 = add.i64 %sv, %bias\n"
            "  store.i64 %p, %nv\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64"), ("%scale", "i64"), ("%bias", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "inplace_zero_neg":
        contract = "Replace every negative element (a[i] < 0) in %a (length %n) with 0:i64 in place and return how many elements were zeroed (0 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %cnt: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %neg: bool = lt.i64 %v, 0:i64\n"
            "  %nv: i64 = select.i64 %neg, 0:i64, %v\n"
            "  store.i64 %p, %nv\n"
            "  %inc: i64 = zext.i64 %neg\n"
            "  %cnt2: i64 = add.i64 %cnt, %inc\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "inplace_shift_i32":
        contract = "Add %delta to each of %n contiguous `i32` elements at %a (4-byte stride) in place. Do nothing if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 4:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i32 = load.i32 %p\n"
            "  %nv: i32 = add.i32 %v, %delta\n"
            "  store.i32 %p, %nv\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_mem", fn, [("%a", "ptr"), ("%n", "i64"), ("%delta", "i32")], "void", eff, contract, body, _default_stub("void"))

    if kind == "two_buf_sub":
        op, sym = rng.choice([("sub.i64", "-"), ("mul.i64", "*"), ("xor.i64", "^")])
        contract = f"Compute dst[i] = a[i] {sym} b[i] for i = 0..%n-1 on non-overlapping i64 buffers. Do nothing if %n <= 0."
        body = (
            f"entry:\n"
            f"  %empty: bool = le.i64 %n, 0:i64\n"
            f"  br %empty, done, loop(0:i64)\n"
            f"loop(%i: i64):\n"
            f"  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %pa: ptr = ptradd.ptr %a, %off\n"
            f"  %pb: ptr = ptradd.ptr %b, %off\n"
            f"  %pd: ptr = ptradd.ptr %dst, %off\n"
            f"  %va: i64 = load.i64 %pa\n"
            f"  %vb: i64 = load.i64 %pb\n"
            f"  %r: i64 = {op} %va, %vb\n"
            f"  store.i64 %pd, %r\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, %n\n"
            f"  br %more, loop(%i2), done\n"
            f"done:\n"
            f"  ret"
        )
        return SynthSpec("c5_mem", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "two_buf_filter_lt":
        contract = "Copy all elements of %src (length %n) strictly less than %bound into %dst in order, returning the number of copied elements (0 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %w: i64):\n"
            "  %so: i64 = mul.i64 %i, 8:i64\n"
            "  %ps: ptr = ptradd.ptr %src, %so\n"
            "  %v: i64 = load.i64 %ps\n"
            "  %keep: bool = lt.i64 %v, %bound\n"
            "  br %keep, wr(%i, %w, %v), adv(%i, %w)\n"
            "wr(%wi: i64, %ww: i64, %wv: i64):\n"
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
        )
        return SynthSpec("c5_mem", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%bound", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "two_buf_scale_copy":
        contract = "Copy %n i64 elements from %src to %dst multiplying each by %k: dst[i] = src[i] * %k. Do nothing if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %ps: ptr = ptradd.ptr %src, %off\n"
            "  %pd: ptr = ptradd.ptr %dst, %off\n"
            "  %v: i64 = load.i64 %ps\n"
            "  %nv: i64 = mul.i64 %v, %k\n"
            "  store.i64 %pd, %nv\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_mem", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%k", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "bytes_count_range":
        lo, hi = rng.choice([(48, 57), (65, 90), (97, 122), (32, 126)])
        contract = f"Count bytes in (%p, %n) with value in [{lo}, {hi}] inclusive using `load8.i64`. Return 0:i64 if %n <= 0."
        body = (
            f"entry:\n"
            f"  %empty: bool = le.i64 %n, 0:i64\n"
            f"  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            f"loop(%i: i64, %cnt: i64):\n"
            f"  %bp: ptr = ptradd.ptr %p, %i\n"
            f"  %b: i64 = load8.i64 %bp\n"
            f"  %c1: bool = ge.i64 %b, {lo}:i64\n"
            f"  %c2: bool = le.i64 %b, {hi}:i64\n"
            f"  %ok: bool = and.bool %c1, %c2\n"
            f"  %inc: i64 = zext.i64 %ok\n"
            f"  %cnt2: i64 = add.i64 %cnt, %inc\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, %n\n"
            f"  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("c5_mem", fn, [("%p", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    # bytes_copy_xor
    contract = "Copy %n bytes from %src to %dst XORing each byte with %mask using `load8.i64`/`store8.i64`. Do nothing if %n <= 0."
    body = (
        "entry:\n"
        "  %empty: bool = le.i64 %n, 0:i64\n"
        "  br %empty, done, loop(0:i64)\n"
        "loop(%i: i64):\n"
        "  %ps: ptr = ptradd.ptr %src, %i\n"
        "  %pd: ptr = ptradd.ptr %dst, %i\n"
        "  %b: i64 = load8.i64 %ps\n"
        "  %nb: i64 = xor.i64 %b, %mask\n"
        "  store8.i64 %pd, %nb\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %n\n"
        "  br %more, loop(%i2), done\n"
        "done:\n"
        "  ret"
    )
    return SynthSpec("c5_mem", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%mask", "i64")], "void", eff, contract, body, _default_stub("void"))


# ===========================================================================
# 4. Compositional Float & SIMD (`f32`, `f64`, `f32x4`, `f32x8`)
# ===========================================================================

def _gen_float_simd(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice([
        "f32_expr", "f32_cast", "f64_expr", "vec4_ops", "vec4_swiz", "vec4_lane_math", "f32x8_loop",
    ])
    fn = f"c5_fp_{kind}_{idx}"
    assert_no_eval_leakage(fn)

    if kind == "f32_expr":
        sub = rng.choice(["fma_clamped", "sqrt_diff", "trunc_sub", "branchless_sel"])
        if sub == "fma_clamped":
            lo, hi = rng.choice([(0.0, 1.0), (-1.0, 1.0), (0.0, 100.0)])
            contract = f"Compute %a * %b + %c in `f32` (`fma.f32`) and clamp to [{lo}, {hi}] using `max.f32`/`min.f32`."
            body = (
                f"entry:\n"
                f"  %t: f32 = fma.f32 %a, %b, %c\n"
                f"  %c0: f32 = max.f32 %t, {lo}:f32\n"
                f"  %r: f32 = min.f32 %c0, {hi}:f32\n"
                f"  ret %r"
            )
            return SynthSpec("c5_fp", fn, [("%a", "f32"), ("%b", "f32"), ("%c", "f32")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        if sub == "sqrt_diff":
            contract = "Return sqrt.f32(|%a - %b|) in `f32`."
            body = (
                "entry:\n"
                "  %d: f32 = sub.f32 %a, %b\n"
                "  %ad: f32 = abs.f32 %d\n"
                "  %r: f32 = sqrt.f32 %ad\n"
                "  ret %r"
            )
            return SynthSpec("c5_fp", fn, [("%a", "f32"), ("%b", "f32")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        if sub == "trunc_sub":
            op = rng.choice(["floor.f32", "ceil.f32", "trunc.f32", "round.f32"])
            contract = f"Return %x - {op}(%x) in `f32`."
            body = (
                f"entry:\n"
                f"  %b: f32 = {op} %x\n"
                f"  %r: f32 = sub.f32 %x, %b\n"
                f"  ret %r"
            )
            return SynthSpec("c5_fp", fn, [("%x", "f32")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        contract = "Return %y if %x >= %thr else %z in `f32` using `ge.f32` and `select.f32`."
        body = (
            "entry:\n"
            "  %ok: bool = ge.f32 %x, %thr\n"
            "  %r: f32 = select.f32 %ok, %y, %z\n"
            "  ret %r"
        )
        return SynthSpec("c5_fp", fn, [("%x", "f32"), ("%thr", "f32"), ("%y", "f32"), ("%z", "f32")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))

    if kind == "f32_cast":
        sub = rng.choice(["floor_i64", "sitofp_scale", "fpext_add_trunc"])
        if sub == "floor_i64":
            contract = "Compute floor.f32(%x) and convert to signed `i64` via `fptosi.i64`."
            body = "entry:\n  %f: f32 = floor.f32 %x\n  %r: i64 = fptosi.i64 %f\n  ret %r"
            return SynthSpec("c5_fp", fn, [("%x", "f32")], "i64", ("pure", "leaf"), contract, body, _default_stub("i64"))
        if sub == "sitofp_scale":
            s = rng.choice([0.5, 0.25, 2.5, 1.25])
            contract = f"Convert signed `i64` %n to `f32` via `sitofp.f32` and multiply by {s}:f32."
            body = f"entry:\n  %f: f32 = sitofp.f32 %n\n  %r: f32 = mul.f32 %f, {s}:f32\n  ret %r"
            return SynthSpec("c5_fp", fn, [("%n", "i64")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        contract = "Promote `f32` %a and %b to `f64` (`fpext.f64`), compute their average (%a + %b) * 0.5, and narrow back to `f32` (`fptrunc.f32`)."
        body = (
            "entry:\n"
            "  %da: f64 = fpext.f64 %a\n"
            "  %db: f64 = fpext.f64 %b\n"
            "  %s: f64 = add.f64 %da, %db\n"
            "  %h: f64 = mul.f64 %s, 0.5:f64\n"
            "  %r: f32 = fptrunc.f32 %h\n"
            "  ret %r"
        )
        return SynthSpec("c5_fp", fn, [("%a", "f32"), ("%b", "f32")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))

    if kind == "f64_expr":
        sub = rng.choice(["hypot64", "clamp64", "fma64_div"])
        if sub == "hypot64":
            contract = "Return sqrt.f64(%x*%x + %y*%y) in `f64`."
            body = (
                "entry:\n"
                "  %xx: f64 = mul.f64 %x, %x\n"
                "  %s: f64 = fma.f64 %y, %y, %xx\n"
                "  %r: f64 = sqrt.f64 %s\n"
                "  ret %r"
            )
            return SynthSpec("c5_fp", fn, [("%x", "f64"), ("%y", "f64")], "f64", ("pure", "leaf"), contract, body, _default_stub("f64"))
        if sub == "clamp64":
            contract = "Clamp `f64` %x to [%lo, %hi] using `max.f64` and `min.f64`."
            body = "entry:\n  %a: f64 = max.f64 %x, %lo\n  %r: f64 = min.f64 %a, %hi\n  ret %r"
            return SynthSpec("c5_fp", fn, [("%x", "f64"), ("%lo", "f64"), ("%hi", "f64")], "f64", ("pure", "leaf"), contract, body, _default_stub("f64"))
        contract = "Compute (%a * %b + %c) / %d in `f64` (`%d != 0.0`)."
        body = (
            "entry:\n"
            "  %num: f64 = fma.f64 %a, %b, %c\n"
            "  %r: f64 = div.f64 %num, %d\n"
            "  ret %r"
        )
        return SynthSpec("c5_fp", fn, [("%a", "f64"), ("%b", "f64"), ("%c", "f64"), ("%d", "f64")], "f64", ("pure", "leaf"), contract, body, _default_stub("f64"))

    if kind == "vec4_ops":
        sub = rng.choice(["mix_dot3", "cross_len", "norm_scale", "clamp_vec4"])
        if sub == "mix_dot3":
            contract = "Return dot3.f32(%a, %b) + dot3.f32(%a, %c) on `f32x4` vectors."
            body = (
                "entry:\n"
                "  %d1: f32 = dot3.f32 %a, %b\n"
                "  %d2: f32 = dot3.f32 %a, %c\n"
                "  %r: f32 = add.f32 %d1, %d2\n"
                "  ret %r"
            )
            return SynthSpec("c5_simd", fn, [("%a", "f32x4"), ("%b", "f32x4"), ("%c", "f32x4")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        if sub == "cross_len":
            contract = "Return the area of the parallelogram spanned by 3D vectors %a and %b: `length3.f32(cross3.f32x4 %a, %b)`."
            body = (
                "entry:\n"
                "  %c: f32x4 = cross3.f32x4 %a, %b\n"
                "  %r: f32 = length3.f32 %c\n"
                "  ret %r"
            )
            return SynthSpec("c5_simd", fn, [("%a", "f32x4"), ("%b", "f32x4")], "f32", ("pure", "leaf"), contract, body, _default_stub("f32"))
        if sub == "norm_scale":
            contract = "Normalize 3D vector %v (`normalize3.f32x4`) and scale all lanes by scalar %s (`splat.f32x4` + `mul.f32x4`)."
            body = (
                "entry:\n"
                "  %u: f32x4 = normalize3.f32x4 %v\n"
                "  %sv: f32x4 = splat.f32x4 %s\n"
                "  %r: f32x4 = mul.f32x4 %u, %sv\n"
                "  ret %r"
            )
            return SynthSpec("c5_simd", fn, [("%v", "f32x4"), ("%s", "f32")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))
        contract = "Clamp each lane of `f32x4` %v to [%lo, %hi] using `max.f32x4` and `min.f32x4`."
        body = (
            "entry:\n"
            "  %a: f32x4 = max.f32x4 %v, %lo\n"
            "  %r: f32x4 = min.f32x4 %a, %hi\n"
            "  ret %r"
        )
        return SynthSpec("c5_simd", fn, [("%v", "f32x4"), ("%lo", "f32x4"), ("%hi", "f32x4")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))

    if kind == "vec4_swiz":
        pat = rng.choice(["yxzw", "yzxw", "zxyw", "wzyx", "xxxx", "yyyy", "xyxy"])
        contract = f"Permute lanes of `f32x4` %v using `swizzle.f32x4 %v, {pat}` and add %b."
        body = (
            f"entry:\n"
            f"  %sw: f32x4 = swizzle.f32x4 %v, {pat}\n"
            f"  %r: f32x4 = add.f32x4 %sw, %b\n"
            f"  ret %r"
        )
        return SynthSpec("c5_simd", fn, [("%v", "f32x4"), ("%b", "f32x4")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))

    if kind == "vec4_lane_math":
        lane = rng.choice([0, 1, 2, 3])
        contract = f"Extract lane {lane} of `f32x4` %v (`extract.f32`), add %delta, and insert the result back into lane {lane} (`insert.f32x4`)."
        body = (
            f"entry:\n"
            f"  %cur: f32 = extract.f32 %v, {lane}:i64\n"
            f"  %nv: f32 = add.f32 %cur, %delta\n"
            f"  %r: f32x4 = insert.f32x4 %v, %nv, {lane}:i64\n"
            f"  ret %r"
        )
        return SynthSpec("c5_simd", fn, [("%v", "f32x4"), ("%delta", "f32")], "f32x4", ("pure", "leaf"), contract, body, _default_stub("f32x4"))

    # f32x8_loop
    op_kind = rng.choice(["sub_copy", "mul_inplace", "min_copy", "fma_inplace"])
    eff = ("no_syscall", "no_alloc", "leaf")
    if op_kind == "sub_copy":
        contract = "Compute dst[i] = a[i] - b[i] for %n f32 elements (%n non-negative multiple of 8; use `loadu.f32x8`, `sub.f32x8`, `storeu.f32x8`; no-op if %n <= 0)."
        body = (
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
            "  %r: f32x8 = sub.f32x8 %va, %vb\n"
            "  storeu.f32x8 %pd, %r\n"
            "  %i2: i64 = add.i64 %i, 8:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_simd", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))
    if op_kind == "mul_inplace":
        contract = "Add scalar %bias to %n contiguous f32 elements at %a in place (%n multiple of 8; use `f32x8`). No-op if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  %bv: f32x8 = splat.f32x8 %bias\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 4:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: f32x8 = loadu.f32x8 %p\n"
            "  %nv: f32x8 = add.f32x8 %v, %bv\n"
            "  storeu.f32x8 %p, %nv\n"
            "  %i2: i64 = add.i64 %i, 8:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_simd", fn, [("%a", "ptr"), ("%n", "i64"), ("%bias", "f32")], "void", eff, contract, body, _default_stub("void"))
    if op_kind == "min_copy":
        contract = "Compute dst[i] = min(a[i], b[i]) for %n f32 elements (%n multiple of 8; use `f32x8`). No-op if %n <= 0."
        body = (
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
            "  %r: f32x8 = min.f32x8 %va, %vb\n"
            "  storeu.f32x8 %pd, %r\n"
            "  %i2: i64 = add.i64 %i, 8:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_simd", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))
    contract = "Update a[i] = a[i] * %s + %b in place for %n f32 elements (%n multiple of 8; use `fma.f32x8`). No-op if %n <= 0."
    body = (
        "entry:\n"
        "  %empty: bool = le.i64 %n, 0:i64\n"
        "  %sv: f32x8 = splat.f32x8 %s\n"
        "  %bv: f32x8 = splat.f32x8 %b\n"
        "  br %empty, done, loop(0:i64)\n"
        "loop(%i: i64):\n"
        "  %off: i64 = mul.i64 %i, 4:i64\n"
        "  %p: ptr = ptradd.ptr %a, %off\n"
        "  %v: f32x8 = loadu.f32x8 %p\n"
        "  %nv: f32x8 = fma.f32x8 %v, %sv, %bv\n"
        "  storeu.f32x8 %p, %nv\n"
        "  %i2: i64 = add.i64 %i, 8:i64\n"
        "  %more: bool = lt.i64 %i2, %n\n"
        "  br %more, loop(%i2), done\n"
        "done:\n"
        "  ret"
    )
    return SynthSpec("c5_simd", fn, [("%a", "ptr"), ("%n", "i64"), ("%s", "f32"), ("%b", "f32")], "void", eff, contract, body, _default_stub("void"))


# ===========================================================================
# 5. Multi-Function & Stdlib Compositions
# ===========================================================================

def _gen_multi_std(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["str_len_diff", "str_eq_cstr", "mem_count_eq", "vec_mix_clamp", "vec_max3_min3_avg", "local_helper_loop", "local_helper_pair"])
    fn = f"c5_std_{kind}_{idx}"
    assert_no_eval_leakage(fn)

    if kind == "str_len_diff":
        contract = "Return |str_len(%a) - str_len(%b)| for NUL-terminated strings %a and %b using `str_len` from `std/str.rig`."
        body = (
            "entry:\n"
            "  %la: i64 = call str_len(%a)\n"
            "  %lb: i64 = call str_len(%b)\n"
            "  %d: i64 = sub.i64 %la, %lb\n"
            "  %neg: bool = lt.i64 %d, 0:i64\n"
            "  %md: i64 = sub.i64 0:i64, %d\n"
            "  %r: i64 = select.i64 %neg, %md, %d\n"
            "  ret %r"
        )
        return SynthSpec(
            "c5_std", fn, [("%a", "ptr"), ("%b", "ptr")], "i64", ("pure", "no_alloc"), contract, body, _default_stub("i64"),
            imports=("std/str.rig",), helper_signatures=("fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",),
        )
    if kind == "str_eq_cstr":
        contract = "Return 1:bool iff C string %s equals either %opt1 or %opt2 using `cstr_eq` from `std/str.rig`."
        body = (
            "entry:\n"
            "  %e1: bool = call cstr_eq(%s, %opt1)\n"
            "  %e2: bool = call cstr_eq(%s, %opt2)\n"
            "  %r: bool = or.bool %e1, %e2\n"
            "  ret %r"
        )
        return SynthSpec(
            "c5_std", fn, [("%s", "ptr"), ("%opt1", "ptr"), ("%opt2", "ptr")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/str.rig",), helper_signatures=("fn cstr_eq(%a: ptr, %b: ptr) -> bool effects [pure, no_alloc, leaf]",),
        )
    if kind == "mem_count_eq":
        contract = "Return 1:bool iff byte buffer (%a, %n) and (%b, %n) have the same count of byte %ch using `mem_count_byte` from `std/mem.rig`."
        body = (
            "entry:\n"
            "  %ca: i64 = call mem_count_byte(%a, %n, %ch)\n"
            "  %cb: i64 = call mem_count_byte(%b, %n, %ch)\n"
            "  %r: bool = eq.i64 %ca, %cb\n"
            "  ret %r"
        )
        return SynthSpec(
            "c5_std", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64"), ("%ch", "i64")], "bool", ("pure", "no_alloc"), contract, body, _default_stub("bool"),
            imports=("std/mem.rig",), helper_signatures=("fn mem_count_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",),
        )
    if kind == "vec_mix_clamp":
        contract = "Clamp %t to [0.0, 1.0], splat to `f32x4`, and linearly interpolate %a toward %b using `vec_mix` from `std/vec.rig`."
        body = (
            "entry:\n"
            "  %t0: f32 = max.f32 %t, 0.0:f32\n"
            "  %tc: f32 = min.f32 %t0, 1.0:f32\n"
            "  %tv: f32x4 = splat.f32x4 %tc\n"
            "  %r: f32x4 = call vec_mix(%a, %b, %tv)\n"
            "  ret %r"
        )
        return SynthSpec(
            "c5_std", fn, [("%a", "f32x4"), ("%b", "f32x4"), ("%t", "f32")], "f32x4", ("pure",), contract, body, _default_stub("f32x4"),
            imports=("std/vec.rig",), helper_signatures=("fn vec_mix(%a: f32x4, %b: f32x4, %t: f32x4) -> f32x4 effects [pure, leaf]",),
        )
    if kind == "vec_max3_min3_avg":
        contract = "Return 0.5 * (vec_max3(%v) + vec_min3(%v)) using `std/vec.rig`."
        body = (
            "entry:\n"
            "  %hi: f32 = call vec_max3(%v)\n"
            "  %lo: f32 = call vec_min3(%v)\n"
            "  %s: f32 = add.f32 %hi, %lo\n"
            "  %r: f32 = mul.f32 %s, 0.5:f32\n"
            "  ret %r"
        )
        return SynthSpec(
            "c5_std", fn, [("%v", "f32x4")], "f32", ("pure",), contract, body, _default_stub("f32"),
            imports=("std/vec.rig",), helper_signatures=(
                "fn vec_max3(%v: f32x4) -> f32 effects [pure, leaf]",
                "fn vec_min3(%v: f32x4) -> f32 effects [pure, leaf]",
            ),
        )
    if kind == "local_helper_loop":
        k = rng.choice([2, 3, 5])
        hname = f"c5_hlp_map_{idx}"
        neighbor = (
            f"fn {hname}(%v: i64) -> i64\n"
            f"  effects [pure, leaf]\n"
            f"{{\n"
            f"entry:\n"
            f"  %t: i64 = mul.i64 %v, {k}:i64\n"
            f"  %r: i64 = add.i64 %t, 7:i64\n"
            f"  ret %r\n"
            f"}}"
        )
        contract = f"Apply local helper `{hname}` to each of the first %n elements of %a in place (a[i] = {hname}(a[i])). Do nothing if %n <= 0."
        body = (
            f"entry:\n"
            f"  %empty: bool = le.i64 %n, 0:i64\n"
            f"  br %empty, done, loop(0:i64)\n"
            f"loop(%i: i64):\n"
            f"  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %p: ptr = ptradd.ptr %a, %off\n"
            f"  %v: i64 = load.i64 %p\n"
            f"  %nv: i64 = call {hname}(%v)\n"
            f"  store.i64 %p, %nv\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, %n\n"
            f"  br %more, loop(%i2), done\n"
            f"done:\n"
            f"  ret"
        )
        return SynthSpec("c5_std", fn, [("%a", "ptr"), ("%n", "i64")], "void", ("no_syscall", "no_alloc"), contract, body, _default_stub("void"), neighbor_source=neighbor)

    hname = f"c5_hlp_comb_{idx}"
    neighbor = (
        f"fn {hname}(%x: i64, %y: i64) -> i64\n"
        f"  effects [pure, leaf]\n"
        f"{{\n"
        f"entry:\n"
        f"  %s: i64 = add.i64 %x, %y\n"
        f"  %r: i64 = mul.i64 %s, %s\n"
        f"  ret %r\n"
        f"}}"
    )
    contract = f"Return {hname}(%a, %b) + {hname}(%b, %c) using local helper `{hname}`."
    body = (
        f"entry:\n"
        f"  %v1: i64 = call {hname}(%a, %b)\n"
        f"  %v2: i64 = call {hname}(%b, %c)\n"
        f"  %r: i64 = add.i64 %v1, %v2\n"
        f"  ret %r"
    )
    return SynthSpec("c5_std", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"), neighbor_source=neighbor)


# ===========================================================================
# 6. SPIR-V GPU `kernel fn`s (1D & 2D, f32/i32/i64/f32x4)
# ===========================================================================

def _gen_gpu_kernel(rng: random.Random, idx: int) -> tuple[SynthSpec, tuple[int, int, int]]:
    kind = rng.choice(["k1d_f32_bin", "k1d_f32_unary", "k1d_i32_op", "k1d_i64_op", "k1d_vec4_op", "k2d_f32_op"])
    fn = f"c5_kern_{kind}_{idx}"
    assert_no_eval_leakage(fn)
    wg = rng.choice([(32, 1, 1), (64, 1, 1), (128, 1, 1)]) if "2d" not in kind else (8, 8, 1)

    if kind == "k1d_f32_bin":
        op, sym = rng.choice([("add.f32", "+"), ("sub.f32", "-"), ("mul.f32", "*"), ("max.f32", "max"), ("min.f32", "min")])
        expr = f"{sym}(a[i], b[i])" if sym in ("max", "min") else f"a[i] {sym} b[i]"
        contract = f"GPU kernel: for %i = global_id 0:i64 < %n, store out[i] = {expr} (f32, 4-byte stride). Return if %i >= %n."
        body = (
            f"entry:\n"
            f"  %i: i64 = global_id 0:i64\n"
            f"  %oob: bool = ge.i64 %i, %n\n"
            f"  br %oob, done, work\n"
            f"work:\n"
            f"  %off: i64 = mul.i64 %i, 4:i64\n"
            f"  %pa: ptr = ptradd.ptr %a, %off\n"
            f"  %pb: ptr = ptradd.ptr %b, %off\n"
            f"  %po: ptr = ptradd.ptr %out, %off\n"
            f"  %va: f32 = load.f32 %pa\n"
            f"  %vb: f32 = load.f32 %pb\n"
            f"  %r: f32 = {op} %va, %vb\n"
            f"  store.f32 %po, %r\n"
            f"  br done\n"
            f"done:\n"
            f"  ret"
        )
        return SynthSpec("c5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_f32_unary":
        sub = rng.choice(["floor", "ceil", "abs", "scale_inplace"])
        if sub == "scale_inplace":
            contract = "GPU kernel: for %i = global_id 0:i64 < %n, update buf[i] = buf[i] * %s + %b in place (`fma.f32`, 4-byte stride). Return if %i >= %n."
            body = (
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %buf, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %r: f32 = fma.f32 %v, %s, %b\n"
                "  store.f32 %p, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            )
            return SynthSpec("c5_kern", fn, [("%buf", "ptr"), ("%s", "f32"), ("%b", "f32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg
        contract = f"GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = {sub}.f32(inp[i]) (4-byte stride). Return if %i >= %n."
        body = (
            f"entry:\n"
            f"  %i: i64 = global_id 0:i64\n"
            f"  %oob: bool = ge.i64 %i, %n\n"
            f"  br %oob, done, work\n"
            f"work:\n"
            f"  %off: i64 = mul.i64 %i, 4:i64\n"
            f"  %pi: ptr = ptradd.ptr %inp, %off\n"
            f"  %po: ptr = ptradd.ptr %out, %off\n"
            f"  %v: f32 = load.f32 %pi\n"
            f"  %r: f32 = {sub}.f32 %v\n"
            f"  store.f32 %po, %r\n"
            f"  br done\n"
            f"done:\n"
            f"  ret"
        )
        return SynthSpec("c5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_i32_op":
        op, desc = rng.choice([("add.i32", "inp[i] + %k"), ("and.i32", "inp[i] & %k"), ("or.i32", "inp[i] | %k"), ("mul.i32", "inp[i] * %k")])
        contract = f"GPU kernel: for %i = global_id 0:i64 < %n, store out[i] = {desc} on `i32` buffers (4-byte stride). Return if %i >= %n."
        body = (
            f"entry:\n"
            f"  %i: i64 = global_id 0:i64\n"
            f"  %oob: bool = ge.i64 %i, %n\n"
            f"  br %oob, done, work\n"
            f"work:\n"
            f"  %off: i64 = mul.i64 %i, 4:i64\n"
            f"  %pi: ptr = ptradd.ptr %inp, %off\n"
            f"  %po: ptr = ptradd.ptr %out, %off\n"
            f"  %v: i32 = load.i32 %pi\n"
            f"  %r: i32 = {op} %v, %k\n"
            f"  store.i32 %po, %r\n"
            f"  br done\n"
            f"done:\n"
            f"  ret"
        )
        return SynthSpec("c5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%k", "i32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_i64_op":
        contract = "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = (inp[i] ^ %mask) + %bias on `i64` buffers (8-byte stride). Return if %i >= %n."
        body = (
            "entry:\n"
            "  %i: i64 = global_id 0:i64\n"
            "  %oob: bool = ge.i64 %i, %n\n"
            "  br %oob, done, work\n"
            "work:\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %pi: ptr = ptradd.ptr %inp, %off\n"
            "  %po: ptr = ptradd.ptr %out, %off\n"
            "  %v: i64 = load.i64 %pi\n"
            "  %t: i64 = xor.i64 %v, %mask\n"
            "  %r: i64 = add.i64 %t, %bias\n"
            "  store.i64 %po, %r\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%mask", "i64"), ("%bias", "i64"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    if kind == "k1d_vec4_op":
        contract = "GPU kernel: each thread %i = global_id 0:i64 (< %nvec) loads `f32x4` from %a and %b at 16-byte stride (`loadu.f32x4`), adds them, and stores to %out (`storeu.f32x4`). Return if %i >= %nvec."
        body = (
            "entry:\n"
            "  %i: i64 = global_id 0:i64\n"
            "  %oob: bool = ge.i64 %i, %nvec\n"
            "  br %oob, done, work\n"
            "work:\n"
            "  %off: i64 = mul.i64 %i, 16:i64\n"
            "  %pa: ptr = ptradd.ptr %a, %off\n"
            "  %pb: ptr = ptradd.ptr %b, %off\n"
            "  %po: ptr = ptradd.ptr %out, %off\n"
            "  %va: f32x4 = loadu.f32x4 %pa\n"
            "  %vb: f32x4 = loadu.f32x4 %pb\n"
            "  %r: f32x4 = add.f32x4 %va, %vb\n"
            "  storeu.f32x4 %po, %r\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("c5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%nvec", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg

    # k2d_f32_op
    contract = "2D GPU kernel: let %x = global_id 0:i64, %y = global_id 1:i64. If %x >= %w or %y >= %h return; else idx = %y * %w + %x and store out[idx] = a[idx] + %bias (f32, 4-byte stride)."
    body = (
        "entry:\n"
        "  %x: i64 = global_id 0:i64\n"
        "  %y: i64 = global_id 1:i64\n"
        "  %ox: bool = ge.i64 %x, %w\n"
        "  %oy: bool = ge.i64 %y, %h\n"
        "  %oob: bool = or.bool %ox, %oy\n"
        "  br %oob, done, work\n"
        "work:\n"
        "  %yw: i64 = mul.i64 %y, %w\n"
        "  %idx: i64 = add.i64 %yw, %x\n"
        "  %off: i64 = mul.i64 %idx, 4:i64\n"
        "  %pa: ptr = ptradd.ptr %a, %off\n"
        "  %po: ptr = ptradd.ptr %out, %off\n"
        "  %v: f32 = load.f32 %pa\n"
        "  %r: f32 = add.f32 %v, %bias\n"
        "  store.f32 %po, %r\n"
        "  br done\n"
        "done:\n"
        "  ret"
    )
    return SynthSpec("c5_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%bias", "f32"), ("%w", "i64"), ("%h", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True), wg


# ===========================================================================
# 7. Compiler-Error Corruption Engine (real rigc JSON diagnostic capture!)
# ===========================================================================

def _inject_compile_bug(body: str, spec: SynthSpec, rng: random.Random) -> tuple[str, str] | None:
    lines = body.splitlines()
    bug_types = [
        "redefined_value",
        "undef_value",
        "missing_suffix",
        "untyped_literal",
        "bad_spacing",
        "illegal_comment",
        "missing_terminator",
        "wrong_void_ret",
        "bad_op_min_i64",
        "effect_alloca",
        "block_args_drop",
    ]
    rng.shuffle(bug_types)
    for bt in bug_types:
        if bt == "redefined_value":
            # Find two distinct %defs of same type and rename the second to the first
            defs = [(i, ln.strip().split(":", 1)[0]) for i, ln in enumerate(lines) if ln.startswith("  %") and "=" in ln]
            if len(defs) >= 2:
                i1, n1 = defs[0]
                i2, n2 = defs[1]
                out = list(lines)
                out[i2] = out[i2].replace(f"  {n2}:", f"  {n1}:", 1)
                return "\n".join(out), "redefined_value"
        elif bt == "undef_value":
            uses = [i for i, ln in enumerate(lines) if ln.startswith("  %") and "=" in ln]
            if uses:
                i = rng.choice(uses)
                out = list(lines)
                out[i] = out[i] + ""
                parts = out[i].split("=", 1)
                toks = parts[1].split()
                for ti, t in enumerate(toks):
                    if t.startswith("%"):
                        toks[ti] = t.rstrip(",") + "_typo" + ("," if t.endswith(",") else "")
                        out[i] = parts[0] + "= " + " ".join(toks)
                        return "\n".join(out), "undef_value"
        elif bt == "missing_suffix":
            for i, ln in enumerate(lines):
                for op in ("add.i64", "sub.i64", "mul.i64", "add.f32", "mul.f32", "lt.i64"):
                    if f" {op} " in ln:
                        out = list(lines)
                        out[i] = ln.replace(f" {op} ", f" {op.split('.')[0]} ", 1)
                        return "\n".join(out), "syntax_missing_suffix"
        elif bt == "untyped_literal":
            for i, ln in enumerate(lines):
                for lit in (":i64", ":f32", ":i32"):
                    if lit in ln:
                        out = list(lines)
                        out[i] = ln.replace(lit, "", 1)
                        return "\n".join(out), "syntax_untyped_lit"
        elif bt == "bad_spacing":
            for i, ln in enumerate(lines):
                if ": " in ln and ", " in ln and ln.startswith("  %"):
                    out = list(lines)
                    out[i] = ln.replace(": ", " : ", 1).replace(", ", ",", 1)
                    return "\n".join(out), "syntax_spacing"
        elif bt == "illegal_comment":
            if len(lines) >= 3:
                out = [lines[0], "  ; helper note"] + lines[1:]
                return "\n".join(out), "syntax_comment"
        elif bt == "missing_terminator":
            terms = [i for i, ln in enumerate(lines) if ln.startswith("  ret") or ln.startswith("  br ")]
            if terms:
                i = terms[-1]
                out = list(lines)
                out.pop(i)
                if out:
                    return "\n".join(out), "missing_terminator"
        elif bt == "wrong_void_ret" and spec.ret == "void":
            for i, ln in enumerate(lines):
                if ln.strip() == "ret":
                    out = list(lines)
                    out[i] = "  ret 0:i64"
                    return "\n".join(out), "type_mismatch_void_ret"
        elif bt == "effect_alloca" and ("pure" in spec.effects or "no_alloc" in spec.effects):
            if len(lines) >= 2:
                out = [lines[0], "  %_bad_tmp: ptr = alloca 8:i64"] + lines[1:]
                return "\n".join(out), "effect_violation_alloca"
        elif bt == "block_args_drop":
            for i, ln in enumerate(lines):
                if ln.startswith("  br ") and "(" in ln and ", " in ln:
                    # Drop last arg inside first (...)
                    p0 = ln.find("(")
                    p1 = ln.find(")", p0)
                    if p0 != -1 and p1 != -1 and "," in ln[p0:p1]:
                        inner = ln[p0 + 1 : p1].rsplit(",", 1)[0]
                        out = list(lines)
                        out[i] = ln[: p0 + 1] + inner + ln[p1:]
                        return "\n".join(out), "block_args"
    return None


def _inject_semantic_bug(body: str, spec: SynthSpec, rng: random.Random) -> tuple[str, str, str] | None:
    """Inject a realistic compilable semantic bug and return (buggy_body, bug_tag, feedback_summary)."""
    lines = body.splitlines()
    muts = [
        ("off_by_one_lt_le", " lt.i64 ", " le.i64 ", "Oracle mismatch: off-by-one loop/comparison boundary (expected strict `<`, got `<=`)."),
        ("off_by_one_le_lt", " le.i64 ", " lt.i64 ", "Oracle mismatch: off-by-one boundary (expected inclusive `<=`, got `<`)."),
        ("off_by_one_ge_gt", " ge.i64 ", " gt.i64 ", "Oracle mismatch: off-by-one guard (expected `>=`, got `>`)."),
        ("wrong_shift_sar_shr", " sar.i64 ", " shr.i64 ", "Oracle mismatch on negative input: logical `shr.i64` used instead of arithmetic `sar.i64`."),
        ("wrong_shift_shr_sar", " shr.i64 ", " sar.i64 ", "Oracle mismatch on negative/MSB input: arithmetic `sar.i64` used instead of logical `shr.i64`."),
        ("wrong_stride_8_to_4", ", 8:i64", ", 4:i64", "Oracle mismatch on multi-element array: wrong element byte stride (4 instead of 8 bytes per i64)."),
        ("wrong_stride_4_to_8", ", 4:i64", ", 8:i64", "Oracle mismatch on f32/i32 buffer: wrong element byte stride (8 instead of 4 bytes)."),
        ("wrong_sign_add_sub", " add.i64 ", " sub.i64 ", "Oracle mismatch: subtraction produced wrong sign/value where addition was required."),
        ("wrong_sign_sub_add", " sub.i64 ", " add.i64 ", "Oracle mismatch: addition produced wrong value where subtraction was required."),
        ("wrong_f32_min_max", " min.f32 ", " max.f32 ", "Oracle mismatch: `max.f32` used where `min.f32` was required."),
        ("wrong_f32_max_min", " max.f32 ", " min.f32 ", "Oracle mismatch: `min.f32` used where `max.f32` was required."),
        ("wrong_sext_zext", " sext.i64 ", " zext.i64 ", "Oracle mismatch on negative i32: zero-extension `zext.i64` used instead of sign-extension `sext.i64`."),
        ("wrong_ult_lt", " ult.i64 ", " lt.i64 ", "Oracle mismatch on high-bit inputs: signed `lt.i64` used instead of unsigned `ult.i64`."),
        ("wrong_ugt_gt", " ugt.i64 ", " gt.i64 ", "Oracle mismatch on high-bit inputs: signed `gt.i64` used instead of unsigned `ugt.i64`."),
    ]
    rng.shuffle(muts)
    for tag, src_tok, dst_tok, msg in muts:
        hits = [i for i, ln in enumerate(lines) if src_tok in ln]
        if hits:
            i = rng.choice(hits)
            out = list(lines)
            out[i] = out[i].replace(src_tok, dst_tok, 1)
            return "\n".join(out), tag, msg
    # Swap select arms if present
    sel_hits = [i for i, ln in enumerate(lines) if " select." in ln]
    if sel_hits:
        i = rng.choice(sel_hits)
        ln = lines[i]
        head, rhs = ln.split("=", 1)
        op_and_args = rhs.strip().split(None, 1)
        if len(op_and_args) == 2:
            op, rest = op_and_args
            parts = [p.strip() for p in rest.split(",")]
            if len(parts) == 3:
                out = list(lines)
                out[i] = f"{head}= {op} {parts[0]}, {parts[2]}, {parts[1]}"
                return "\n".join(out), "swapped_select", "Oracle mismatch: `select` true/false operands are swapped."
    return None


# ===========================================================================
# 8. Calibrated CLARIFY vs Clear-Boundary Contrasts (0% overlap with eval)
# ===========================================================================

_CLARIFY_PAIRS: list[tuple[str, list[tuple[str, str]], str, tuple[str, ...], str, str, str, str]] = [
    # (tag, params, ret, effects, ambig_contract, question, clear_contract, clear_body)
    (
        "c5_empty_avg",
        [("%a", "ptr"), ("%n", "i64")], "i64", ("no_syscall", "no_alloc", "leaf"),
        "Return the integer average of the %n elements in %a. Callers may pass %n == 0.",
        "What value should be returned when %n == 0, and should integer division truncate or floor?",
        "Return the truncated integer average sum(a[0..n-1]) / %n using `div.i64`. Return 0:i64 when %n <= 0.",
        "entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done(0:i64), loop(0:i64, 0:i64)\nloop(%i: i64, %s: i64):\n  %o: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr %a, %o\n  %v: i64 = load.i64 %p\n  %s2: i64 = add.i64 %s, %v\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2, %s2), fin(%s2)\nfin(%tot: i64):\n  %q: i64 = div.i64 %tot, %n\n  br done(%q)\ndone(%r: i64):\n  ret %r",
    ),
    (
        "c5_tie_search",
        [("%a", "ptr"), ("%n", "i64"), ("%val", "i64")], "i64", ("no_syscall", "no_alloc", "leaf"),
        "Find an index of %val in i64 array %a (length %n). The array may contain duplicate occurrences of %val and %val may be missing.",
        "Should the first or last matching index be returned on duplicates, and what sentinel value should be returned if %val is absent?",
        "Return the first 0-based index i (0 <= i < %n) with a[i] == %val, or -1:i64 if absent or %n <= 0.",
        "entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done(-1:i64), loop(0:i64)\nloop(%i: i64):\n  %o: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr %a, %o\n  %v: i64 = load.i64 %p\n  %hit: bool = eq.i64 %v, %val\n  br %hit, done(%i), nxt(%i)\nnxt(%ni: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2), done(-1:i64)\ndone(%r: i64):\n  ret %r",
    ),
    (
        "c5_div_round",
        [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"),
        "Divide signed integer %a by positive integer %b (%b > 0) and return an integer result.",
        "Should division truncate toward zero, floor toward negative infinity, ceil toward positive infinity, or round to nearest?",
        "Return truncated signed integer quotient %a / %b using `div.i64` (%b > 0 is guaranteed by caller).",
        "entry:\n  %r: i64 = div.i64 %a, %b\n  ret %r",
    ),
    (
        "c5_voxel_axes",
        [("%x", "i64"), ("%y", "i64"), ("%z", "i64")], "i64", ("pure", "leaf"),
        "Map 3D coordinates (%x, %y, %z) in [0, 31] into a linear 1D buffer index.",
        "Which axis stride order should be used (e.g., x contiguous then y then z, or z contiguous)?",
        "Coordinates %x, %y, %z are in 0..31 (caller's responsibility). Return %z * 1024 + %y * 32 + %x.",
        "entry:\n  %z1: i64 = mul.i64 %z, 1024:i64\n  %y1: i64 = mul.i64 %y, 32:i64\n  %zy: i64 = add.i64 %z1, %y1\n  %r: i64 = add.i64 %zy, %x\n  ret %r",
    ),
    (
        "c5_sat_or_wrap",
        [("%a", "i32"), ("%b", "i32")], "i32", ("pure", "leaf"),
        "Subtract two signed 32-bit integers %a and %b where the difference may underflow or overflow i32.",
        "Should overflow wrap around modulo 2^32 or saturate to [-2147483648, 2147483647]?",
        "Return wrapping two's-complement 32-bit difference `sub.i32 %a, %b`.",
        "entry:\n  %r: i32 = sub.i32 %a, %b\n  ret %r",
    ),
    (
        "c5_float_cmp_nan",
        [("%a", "f32"), ("%b", "f32")], "f32", ("pure", "leaf"),
        "Return the smaller of two f32 values %a and %b; callers may pass NaN inputs.",
        "What should be returned when one operand is NaN (propagate NaN or return the finite operand)?",
        "Return the smaller of two finite f32 values using `min.f32 %a, %b` (inputs are guaranteed finite).",
        "entry:\n  %r: f32 = min.f32 %a, %b\n  ret %r",
    ),
    (
        "c5_bit_endian",
        [("%p", "ptr")], "i64", ("no_syscall", "no_alloc", "leaf"),
        "Read a 16-bit unsigned integer from the two bytes starting at %p and return it in i64.",
        "Are the two bytes stored in little-endian (low byte first) or big-endian (high byte first) order?",
        "Read an unsigned 16-bit little-endian integer from %p using `load16.i64 %p`.",
        "entry:\n  %r: i64 = load16.i64 %p\n  ret %r",
    ),
    (
        "c5_zero_div_safe",
        [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"),
        "Compute %a % %b safely when %b might be 0.",
        "What value should be returned when %b == 0, and should negative %a use truncated remainder or Euclidean modulo?",
        "Return truncated signed remainder `rem.i64 %a, %b`, or 0:i64 if %b == 0.",
        "entry:\n  %z: bool = eq.i64 %b, 0:i64\n  br %z, zero, nz\nzero:\n  ret 0:i64\nnz:\n  %r: i64 = rem.i64 %a, %b\n  ret %r",
    ),
    (
        "c5_shift_signedness",
        [("%x", "i64"), ("%k", "i64")], "i64", ("pure", "leaf"),
        "Shift 64-bit integer %x right by %k bits (0 <= %k <= 63). %x may be negative.",
        "Should this perform an arithmetic right shift (sign-extending) or a logical right shift (zero-filling)?",
        "Perform logical (zero-filling) right shift of %x by %k bits (0 <= %k <= 63) using `shr.i64`.",
        "entry:\n  %r: i64 = shr.i64 %x, %k\n  ret %r",
    ),
    (
        "c5_bounds_inclusive",
        [("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")], "bool", ("pure", "leaf"),
        "Check whether %x lies between %lo and %hi (%lo <= %hi).",
        "Are the endpoints %lo and %hi inclusive (closed interval) or exclusive (open interval)?",
        "Return 1:bool iff %lo <= %x and %x <= %hi (closed inclusive interval).",
        "entry:\n  %c1: bool = ge.i64 %x, %lo\n  %c2: bool = le.i64 %x, %hi\n  %r: bool = and.bool %c1, %c2\n  ret %r",
    ),
    (
        "c5_neg_fact",
        [("%n", "i64")], "i64", ("pure", "leaf"),
        "Compute %n! (factorial of %n). Callers may pass negative integers %n < 0.",
        "What value should be returned when %n < 0 (e.g., 0, 1, or -1 error sentinel)?",
        "Return %n! for %n >= 1, and return 1:i64 when %n <= 0.",
        "entry:\n  %le1: bool = le.i64 %n, 1:i64\n  br %le1, done(1:i64), loop(2:i64, 1:i64)\nloop(%i: i64, %acc: i64):\n  %acc2: i64 = mul.i64 %acc, %i\n  %i2: i64 = add.i64 %i, 1:i64\n  %more: bool = le.i64 %i2, %n\n  br %more, loop(%i2, %acc2), done(%acc2)\ndone(%r: i64):\n  ret %r",
    ),
    (
        "c5_color_order",
        [("%r", "i64"), ("%g", "i64"), ("%b", "i64"), ("%a", "i64")], "i64", ("pure", "leaf"),
        "Pack four 8-bit channels (%r, %g, %b, %a) into a 32-bit pixel stored in i64.",
        "Which channel byte layout is required (RGBA, ARGB, ABGR, or BGRA)?",
        "Pack low 8 bits of each channel as RGBA with R in bits 0..7, G in 8..15, B in 16..23, A in 24..31.",
        "entry:\n  %r0: i64 = and.i64 %r, 255:i64\n  %g0: i64 = and.i64 %g, 255:i64\n  %g1: i64 = shl.i64 %g0, 8:i64\n  %b0: i64 = and.i64 %b, 255:i64\n  %b1: i64 = shl.i64 %b0, 16:i64\n  %a0: i64 = and.i64 %a, 255:i64\n  %a1: i64 = shl.i64 %a0, 24:i64\n  %rg: i64 = or.i64 %r0, %g1\n  %ba: i64 = or.i64 %b1, %a1\n  %out: i64 = or.i64 %rg, %ba\n  ret %out",
    ),
    (
        "c5_rot_dir",
        [("%a", "ptr"), ("%n", "i64")], "void", ("no_syscall", "no_alloc", "leaf"),
        "Cyclically shift the %n elements of array %a by one slot.",
        "Should the array be rotated left (a[0] -> a[n-1]) or right (a[n-1] -> a[0])?",
        "Reverse-copy nothing; swap a[0] and a[1] in place if %n >= 2 (no-op if %n < 2).",
        "entry:\n  %s: bool = lt.i64 %n, 2:i64\n  br %s, done, sw\nsw:\n  %p1: ptr = ptradd.ptr %a, 8:i64\n  %v0: i64 = load.i64 %a\n  %v1: i64 = load.i64 %p1\n  store.i64 %a, %v1\n  store.i64 %p1, %v0\n  br done\ndone:\n  ret",
    ),
    (
        "c5_str_case",
        [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "i64", ("no_syscall", "no_alloc", "leaf"),
        "Count how many byte positions 0..%n-1 match between ASCII strings %a and %b.",
        "Should matching be case-sensitive (exact byte equality) or case-insensitive for ASCII letters?",
        "Count positions 0..%n-1 where byte a[i] == byte b[i] (exact byte match using `load8.i64`; 0 if %n <= 0).",
        "entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done(0:i64), loop(0:i64, 0:i64)\nloop(%i: i64, %cnt: i64):\n  %pa: ptr = ptradd.ptr %a, %i\n  %pb: ptr = ptradd.ptr %b, %i\n  %va: i64 = load8.i64 %pa\n  %vb: i64 = load8.i64 %pb\n  %eqv: bool = eq.i64 %va, %vb\n  %inc: i64 = zext.i64 %eqv\n  %cnt2: i64 = add.i64 %cnt, %inc\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2, %cnt2), done(%cnt2)\ndone(%r: i64):\n  ret %r",
    ),
    (
        "c5_oob_clamp_err",
        [("%a", "ptr"), ("%n", "i64"), ("%idx", "i64")], "i64", ("no_syscall", "no_alloc", "leaf"),
        "Read element %idx from non-empty array %a (%n > 0), where %idx might be negative or >= %n.",
        "When %idx is out of range, should it clamp to [0, %n-1], wrap modulo %n, or return a default sentinel?",
        "Clamp %idx to [0, %n - 1] (%n > 0 guaranteed by caller) and return a[clamped_idx].",
        "entry:\n  %last: i64 = sub.i64 %n, 1:i64\n  %lt0: bool = lt.i64 %idx, 0:i64\n  %c1: i64 = select.i64 %lt0, 0:i64, %idx\n  %gt: bool = gt.i64 %c1, %last\n  %c2: i64 = select.i64 %gt, %last, %c1\n  %o: i64 = mul.i64 %c2, 8:i64\n  %p: ptr = ptradd.ptr %a, %o\n  %r: i64 = load.i64 %p\n  ret %r",
    ),
    (
        "c5_mat2_order",
        [("%r", "i64"), ("%c", "i64"), ("%rows", "i64"), ("%cols", "i64")], "i64", ("pure", "leaf"),
        "Compute the 1D offset of element (%r, %c) in a %rows x %cols matrix.",
        "Is the matrix stored in row-major (%r * %cols + %c) or column-major (%c * %rows + %r) order?",
        "Return row-major index %r * %cols + %c (bounds checked by caller).",
        "entry:\n  %rc: i64 = mul.i64 %r, %cols\n  %out: i64 = add.i64 %rc, %c\n  ret %out",
    ),
    (
        "c5_vec_dist_metric",
        [("%x1", "i64"), ("%y1", "i64"), ("%x2", "i64"), ("%y2", "i64")], "i64", ("pure", "leaf"),
        "Compute the integer distance between 2D points (%x1, %y1) and (%x2, %y2).",
        "Which distance metric should be computed (squared Euclidean, Manhattan L1, or Chebyshev L-infinity)?",
        "Return the squared Euclidean distance (%x1 - %x2)^2 + (%y1 - %y2)^2 in signed i64.",
        "entry:\n  %dx: i64 = sub.i64 %x1, %x2\n  %dy: i64 = sub.i64 %y1, %y2\n  %dx2: i64 = mul.i64 %dx, %dx\n  %dy2: i64 = mul.i64 %dy, %dy\n  %r: i64 = add.i64 %dx2, %dy2\n  ret %r",
    ),
    (
        "c5_hash_spec",
        [("%a", "ptr"), ("%n", "i64")], "i64", ("no_syscall", "no_alloc", "leaf"),
        "Compute a 64-bit checksum over the %n i64 words at %a.",
        "Which exact checksum or hash formula and initial seed should be used?",
        "Return the XOR checksum of all %n i64 elements at %a starting from seed 0:i64 (0:i64 if %n <= 0).",
        "entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done(0:i64), loop(0:i64, 0:i64)\nloop(%i: i64, %acc: i64):\n  %o: i64 = mul.i64 %i, 8:i64\n  %p: ptr = ptradd.ptr %a, %o\n  %v: i64 = load.i64 %p\n  %acc2: i64 = xor.i64 %acc, %v\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2, %acc2), done(%acc2)\ndone(%r: i64):\n  ret %r",
    ),
    (
        "c5_sort_dir",
        [("%a", "ptr"), ("%n", "i64")], "bool", ("no_syscall", "no_alloc", "leaf"),
        "Check whether the %n i64 elements in %a are in sorted order.",
        "Should sorted order be non-decreasing (ascending), strictly increasing, or descending?",
        "Return 1:bool iff a[i] <= a[i+1] for all 0 <= i < %n - 1 (non-decreasing order; 1:bool if %n <= 1).",
        "entry:\n  %s: bool = le.i64 %n, 1:i64\n  br %s, ok, loop(1:i64)\nloop(%i: i64):\n  %p0: i64 = sub.i64 %i, 1:i64\n  %o0: i64 = mul.i64 %p0, 8:i64\n  %o1: i64 = mul.i64 %i, 8:i64\n  %q0: ptr = ptradd.ptr %a, %o0\n  %q1: ptr = ptradd.ptr %a, %o1\n  %v0: i64 = load.i64 %q0\n  %v1: i64 = load.i64 %q1\n  %bad: bool = gt.i64 %v0, %v1\n  br %bad, no, nxt(%i)\nnxt(%ni: i64):\n  %i2: i64 = add.i64 %ni, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2), ok\nok:\n  ret 1:bool\nno:\n  ret 0:bool",
    ),
    (
        "c5_f32_round_mode",
        [("%x", "f32")], "i64", ("pure", "leaf"),
        "Convert finite floating-point value %x to a 64-bit integer.",
        "Which rounding rule should be used before converting to i64 (truncate toward zero, floor, ceil, or round-to-nearest)?",
        "Compute `floor.f32 %x` and convert to signed i64 via `fptosi.i64` (inputs are finite and within i64 range).",
        "entry:\n  %f: f32 = floor.f32 %x\n  %r: i64 = fptosi.i64 %f\n  ret %r",
    ),
    (
        "c5_vec_w_lane",
        [("%a", "f32x4"), ("%b", "f32x4")], "f32", ("pure", "leaf"),
        "Compute the dot product of vectors %a and %b.",
        "Should this be a 3-component dot product (`dot3.f32` ignoring lane w) or a 4-component dot product (`dot4.f32`)?",
        "Compute the 4-component dot product of `f32x4` %a and %b using `dot4.f32`.",
        "entry:\n  %r: f32 = dot4.f32 %a, %b\n  ret %r",
    ),
    (
        "c5_zero_bit_pos",
        [("%x", "i64")], "i64", ("pure", "leaf"),
        "Return the position of the highest set bit in %x. Callers may pass %x == 0.",
        "What should be returned when %x == 0 (e.g., -1, 0, or 64), and is bit 0 the least significant bit?",
        "Return `63 - lzcnt.i64(%x)` for %x != 0 (0-indexed from LSB), and return -1:i64 if %x == 0.",
        "entry:\n  %z: bool = eq.i64 %x, 0:i64\n  br %z, zero, nz\nzero:\n  ret -1:i64\nnz:\n  %lz: i64 = lzcnt.i64 %x\n  %r: i64 = sub.i64 63:i64, %lz\n  ret %r",
    ),
    (
        "c5_overlap_copy",
        [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")], "void", ("no_syscall", "no_alloc", "leaf"),
        "Copy %n i64 elements from %src to %dst. The %src and %dst regions may partially overlap.",
        "Must overlapping %dst > %src copy backward (memmove semantics) or are buffers guaranteed non-overlapping?",
        "Copy %n i64 elements from non-overlapping %src to %dst forward (0..%n-1). Do nothing if %n <= 0.",
        "entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done, loop(0:i64)\nloop(%i: i64):\n  %o: i64 = mul.i64 %i, 8:i64\n  %ps: ptr = ptradd.ptr %src, %o\n  %pd: ptr = ptradd.ptr %dst, %o\n  %v: i64 = load.i64 %ps\n  store.i64 %pd, %v\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2), done\ndone:\n  ret",
    ),
    (
        "c5_float_tol",
        [("%a", "f32"), ("%b", "f32")], "bool", ("pure", "leaf"),
        "Return 1:bool iff floating-point values %a and %b are approximately equal.",
        "What absolute or relative epsilon tolerance should be used for approximate equality?",
        "Return 1:bool iff |%a - %b| <= 0.001:f32 using `sub.f32`, `abs.f32`, and `le.f32`.",
        "entry:\n  %d: f32 = sub.f32 %a, %b\n  %ad: f32 = abs.f32 %d\n  %r: bool = le.f32 %ad, 0.001:f32\n  ret %r",
    ),
    (
        "c5_align_dir",
        [("%x", "i64"), ("%align", "i64")], "i64", ("pure", "leaf"),
        "Align non-negative byte offset %x to power-of-two boundary %align (%align > 0).",
        "Should %x be aligned up (next multiple >= %x) or aligned down (previous multiple <= %x)?",
        "Align non-negative %x DOWN to a power-of-two boundary %align: `%x & ~(%align - 1)`.",
        "entry:\n  %m: i64 = sub.i64 %align, 1:i64\n  %nm: i64 = xor.i64 %m, -1:i64\n  %r: i64 = and.i64 %x, %nm\n  ret %r",
    ),
    (
        "c5_pow_neg_exp",
        [("%b", "i64"), ("%e", "i64")], "i64", ("pure", "leaf"),
        "Compute integer power %b^%e where %e may be negative or zero.",
        "What should be returned when %e < 0 (e.g., 0, 1, or error sentinel), and what is 0^0?",
        "Compute %b^%e for %e >= 0 with 0^0 = 1, and return 0:i64 if %e < 0.",
        "entry:\n  %neg: bool = lt.i64 %e, 0:i64\n  br %neg, done(0:i64), chk0\nchk0:\n  %z: bool = eq.i64 %e, 0:i64\n  br %z, done(1:i64), loop(0:i64, 1:i64)\nloop(%i: i64, %acc: i64):\n  %acc2: i64 = mul.i64 %acc, %b\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %e\n  br %m, loop(%i2, %acc2), done(%acc2)\ndone(%r: i64):\n  ret %r",
    ),
    (
        "c5_prefix_inc_exc",
        [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")], "void", ("no_syscall", "no_alloc", "leaf"),
        "Write the running prefix sum of %n i64 elements from %src into %dst.",
        "Should the prefix sum be inclusive (dst[0] = src[0]) or exclusive (dst[0] = 0)?",
        "Write the inclusive prefix sum of %n i64 elements from %src into %dst (dst[i] = sum_{k=0..i} src[k]). No-op if %n <= 0.",
        "entry:\n  %e: bool = le.i64 %n, 0:i64\n  br %e, done, loop(0:i64, 0:i64)\nloop(%i: i64, %s: i64):\n  %o: i64 = mul.i64 %i, 8:i64\n  %ps: ptr = ptradd.ptr %src, %o\n  %pd: ptr = ptradd.ptr %dst, %o\n  %v: i64 = load.i64 %ps\n  %s2: i64 = add.i64 %s, %v\n  store.i64 %pd, %s2\n  %i2: i64 = add.i64 %i, 1:i64\n  %m: bool = lt.i64 %i2, %n\n  br %m, loop(%i2, %s2), done\ndone:\n  ret",
    ),
    (
        "c5_signed_cmp_mode",
        [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"),
        "Compare two 64-bit bit-patterns %a and %b and return the larger value.",
        "Should %a and %b be compared as signed two's-complement integers (`gt.i64`) or unsigned integers (`ugt.i64`)?",
        "Compare %a and %b as unsigned 64-bit integers (`ugt.i64`) and return the larger value.",
        "entry:\n  %c: bool = ugt.i64 %a, %b\n  %r: i64 = select.i64 %c, %a, %b\n  ret %r",
    ),
]


_AMBIG_WRAPPERS = [
    "{c}",
    "Implement the following requirement: {c}",
    "Task: {c} Keep the exact signature and effects.",
    "{c} Note: do not assume unspecified behavior.",
]


def _verify_and_build_chunk(
    items: list[tuple[SynthSpec, tuple[int, int, int] | None, bool, int]],
    rigc_bin_str: str,
) -> tuple[list[dict[str, Any]], int, int]:
    """Compile-verify every spec and optionally mine authentic rigc compile & semantic repair turns."""
    rigc_bin = Path(rigc_bin_str)
    records: list[dict[str, Any]] = []
    ok_cnt = 0
    fail_cnt = 0
    with tempfile.TemporaryDirectory(prefix="rigai_c5_") as tmp:
        tmp_dir = Path(tmp)
        for idx, (spec, wg, do_repair, seed) in enumerate(items):
            rng = random.Random(seed)
            src = _render_spec_file(spec, spec.body, workgroup=wg)
            f = tmp_dir / f"t_{idx}.rig"
            f.write_text(src, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, f)
            out_bin = tmp_dir / f"b_{idx}"
            comp = compile_rig(rigc_bin, entry, out_bin, stack_guard=True)
            if not comp.ok:
                fail_cnt += 1
                continue
            ok_cnt += 1

            # 1. Clean implement example
            ctx1 = _make_ctx(spec, spec.stub_body, attempt=1, workgroup=wg)
            ans = f"```rig\n{spec.body.strip()}\n```"
            records.append(_rec(spec, ctx1, ans, "implement"))

            # 2. Optional authentic rigc compile-error OR semantic-bug repair example
            if do_repair:
                if rng.random() < 0.65:
                    corrupted = _inject_compile_bug(spec.body, spec, rng)
                    if corrupted is not None:
                        bad_body, bug_tag = corrupted
                        bad_src = _render_spec_file(spec, bad_body, workgroup=wg)
                        bf = tmp_dir / f"bad_{idx}.rig"
                        bf.write_text(bad_src, encoding="utf-8")
                        bentry = ensure_entry_wrapper(tmp_dir, bf)
                        bout = tmp_dir / f"bb_{idx}"
                        bcomp = compile_rig(rigc_bin, bentry, bout, stack_guard=True)
                        if not bcomp.ok and bcomp.diagnostic:
                            diag = bcomp.diagnostic
                            summary = f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}"
                            err_slice = None
                            if isinstance(diag.get("line"), int):
                                bl = file_line_to_body_line(bad_src, spec.fn_name, diag["line"])
                                err_slice = extract_ssa_backward_slice(bad_body, bl, hops=2)
                            fb = RepairFeedback(
                                kind="compile_error",
                                summary=summary,
                                diagnostic=diag,
                                source_excerpt=bcomp.source_excerpt,
                                failed_body=bad_body,
                                error_slice=err_slice,
                            )
                            # Upgrade 1: keep Attempt 1's immutable original stub as current_function_source!
                            ctx_rep = _make_ctx(spec, spec.stub_body, attempt=2, feedback=fb, workgroup=wg)
                            records.append(_rec(spec, ctx_rep, ans, f"repair_compile_{bug_tag}"))
                else:
                    sem = _inject_semantic_bug(spec.body, spec, rng)
                    if sem is not None:
                        bad_body, bug_tag, fb_summary = sem
                        bad_src = _render_spec_file(spec, bad_body, workgroup=wg)
                        bf = tmp_dir / f"sem_{idx}.rig"
                        bf.write_text(bad_src, encoding="utf-8")
                        bentry = ensure_entry_wrapper(tmp_dir, bf)
                        bout = tmp_dir / f"bs_{idx}"
                        bcomp = compile_rig(rigc_bin, bentry, bout, stack_guard=True)
                        if bcomp.ok:
                            fb = RepairFeedback(
                                kind="oracle_mismatch",
                                summary=fb_summary,
                                failed_body=bad_body,
                            )
                            ctx_rep = _make_ctx(spec, spec.stub_body, attempt=2, feedback=fb, workgroup=wg)
                            records.append(_rec(spec, ctx_rep, ans, f"repair_semantic_{bug_tag}"))
    return records, ok_cnt, fail_cnt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rig_sft_v5_proc.jsonl")
    ap.add_argument("--seed", type=int, default=202605)
    ap.add_argument("--n-int", type=int, default=4500)
    ap.add_argument("--n-loop", type=int, default=3500)
    ap.add_argument("--n-mem", type=int, default=4000)
    ap.add_argument("--n-fp", type=int, default=3000)
    ap.add_argument("--n-std", type=int, default=2000)
    ap.add_argument("--n-kern", type=int, default=1800)
    ap.add_argument("--n-clarify-reps", type=int, default=45)
    ap.add_argument("--repair-frac", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--rigc-bin", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()

    work: list[tuple[SynthSpec, tuple[int, int, int] | None, bool, int]] = []
    idx = 0

    for _ in range(args.n_int):
        idx += 1
        work.append((_gen_int_dag(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_loop):
        idx += 1
        work.append((_gen_cfg_loop(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_mem):
        idx += 1
        work.append((_gen_mem_ptr(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_fp):
        idx += 1
        work.append((_gen_float_simd(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_std):
        idx += 1
        work.append((_gen_multi_std(rng, idx), None, rng.random() < args.repair_frac, rng.randint(1, 10**9)))
    for _ in range(args.n_kern):
        idx += 1
        sp, wg = _gen_gpu_kernel(rng, idx)
        work.append((sp, wg, rng.random() < args.repair_frac, rng.randint(1, 10**9)))

    # Clear-boundary twins of clarify tasks (all compiled!)
    clarify_records: list[dict[str, Any]] = []
    for rep in range(args.n_clarify_reps):
        for tag, params, ret, eff, ambig_c, q, clear_c, clear_b in _CLARIFY_PAIRS:
            idx += 1
            fn_a = f"{tag}_amb_{idx}"
            fn_c = f"{tag}_clr_{idx}"
            assert_no_eval_leakage(fn_a)
            assert_no_eval_leakage(fn_c)
            ambig_text = rng.choice(_AMBIG_WRAPPERS).format(c=ambig_c)
            sp_a = SynthSpec("c5_clarify", fn_a, params, ret, eff, ambig_text, f"CLARIFY: {q}", _default_stub(ret))
            ctx_a = _make_ctx(sp_a, sp_a.stub_body, attempt=1)
            clarify_records.append(_rec(sp_a, ctx_a, f"CLARIFY: {q}", "clarify"))
            sp_c = SynthSpec("c5_clear_twin", fn_c, params, ret, eff, clear_c, clear_b, _default_stub(ret))
            work.append((sp_c, None, False, rng.randint(1, 10**9)))

    # Parallel rigc --stack-guard verification in chunks
    chunk_size = 250
    chunks = [work[i : i + chunk_size] for i in range(0, len(work), chunk_size)]
    all_records: list[dict[str, Any]] = list(clarify_records)
    tot_ok = 0
    tot_fail = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_verify_and_build_chunk, ch, str(rigc_bin)) for ch in chunks]
        for fut in concurrent.futures.as_completed(futs):
            recs, ok_c, fail_c = fut.result()
            all_records.extend(recs)
            tot_ok += ok_c
            tot_fail += fail_c

    # Final strict anti-leakage assertion over every record
    for r in all_records:
        assert r["fn_name"] not in FORBIDDEN_EVAL_NAMES_V3

    rng.shuffle(all_records)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in all_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    fam_counts: dict[str, int] = {}
    sub_counts: dict[str, int] = {}
    for r in all_records:
        fam_counts[r["family"]] = fam_counts.get(r["family"], 0) + 1
        if r["subkind"].startswith("repair_compile"):
            sk = "repair_compile"
        elif r["subkind"].startswith("repair_semantic"):
            sk = "repair_semantic"
        else:
            sk = r["subkind"]
        sub_counts[sk] = sub_counts.get(sk, 0) + 1

    manifest = {
        "out": str(out_path),
        "total_records": len(all_records),
        "verified_specs_ok": tot_ok,
        "verified_specs_failed": tot_fail,
        "prompt_version": PROMPT_VERSION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "family_counts": fam_counts,
        "subkind_counts": sub_counts,
    }
    man_path = out_path.with_name(out_path.stem + "_manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
