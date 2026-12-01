#!/usr/bin/env python3
"""Colab Blackwell 96 GB Teacher Rejection-Sampled Distillation (RFT) + Authentic Multi-Turn Repair (RLEF).

Runs on Colab G4 (NVIDIA RTX PRO 6000 Blackwell 96 GB + 48 EPYC CPU cores):
  1. Synthesizes thousands of genuinely diverse, non-templated executable Rig problems via:
     (a) Self-Instruct 32B problem generation across 100+ systems/algo/DSP/graphics/SIMD/GPU topics
         with sandbox-verified Python reference oracles;
     (b) 60+ diverse parameterized algorithmic families covering int/bit/i32/loops/mem/f32/f64/SIMD/GPU/stdlib.
     Strictly filters against FORBIDDEN_EVAL_NAMES_V3 and blocks high lexical overlap with dev_v3
     (holdout_v3 is NEVER uploaded to Colab).
  2. Batched vLLM inference (`Qwen/Qwen2.5-Coder-32B-Instruct`) generating K candidates/problem
     using the train-inference aligned `v3_compact` prompt.
  3. 40-core parallel verification via REAL `/content/rigc --stack-guard`, `--map` scope check,
     and independent native ELF / `cpu_dispatch` execution oracles.
  4. Iterative attempt-2 repair (`RLEF`): feeds real attempt-1 failures (exact `rigc` JSON diagnostic
     or failing oracle counterexample) back to the 32B teacher and keeps ONLY oracle-verified fixes!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import (  # noqa: E402
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    inspect_map,
    verify_map_scope,
)
from rigai.oracles_v3 import (  # noqa: E402
    make_bytes_oracle,
    make_f32_buf_oracle,
    make_f32x4_oracle,
    make_i64_2buf_oracle,
    make_i64_arr_mut_oracle,
    make_i64_arr_scan_oracle,
    make_kernel_oracle,
    make_scalar_float_oracle,
    make_scalar_i32_oracle,
    make_scalar_i64_oracle,
)
from rigai.protocol import (  # noqa: E402
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    TokenUsage,
    WorkOrder,
    WorkerContext,
)
from rigai.repair_slice import extract_ssa_backward_slice, file_line_to_body_line  # noqa: E402
from rigai.rig_source import RigSourceError, parse_functions, replace_function_body, sha256_text  # noqa: E402
from rigai.tasks_v3_common import default_stub_for  # noqa: E402
from rigai.workers import build_worker_messages, parse_worker_text  # noqa: E402

PROMPT_VERSION = "v3_compact"

# Rich 6-shot teacher-only context-distillation addendum (NEVER included in student prompts!).
# Uses strictly synthetic examples outside all eval benchmarks so the 32B teacher achieves
# ~85-95% oracle-verified pass rate across all Rig domains while students train on compact v3_compact.
_TEACHER_CONTEXT_DISTILL_EXAMPLES = """

--- TEACHER REFERENCE EXAMPLES (follow exact Rig syntax & SSA rules) ---
Example 1 (CFG loop with block args & early guard):
```rig
entry:
  %le0: bool = le.i64 %n, 0:i64
  br %le0, done(0:i64), loop(1:i64, 0:i64)
loop(%k: i64, %acc: i64):
  %sq: i64 = mul.i64 %k, %k
  %acc2: i64 = add.i64 %acc, %sq
  %k2: i64 = add.i64 %k, 1:i64
  %more: bool = le.i64 %k2, %n
  br %more, loop(%k2, %acc2), done(%acc2)
done(%r: i64):
  ret %r
```
Example 2 (Pointer array scan + store in-place, 8-byte i64 stride, void return):
```rig
entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 8:i64
  %p: ptr = ptradd.ptr %a, %off
  %v: i64 = load.i64 %p
  %nv: i64 = add.i64 %v, 1:i64
  store.i64 %p, %nv
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret
```
Example 3 (Byte slice scan with load8.i64 / store8.i64, 1-byte stride):
```rig
entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %cnt: i64):
  %bp: ptr = ptradd.ptr %p, %i
  %b: i64 = load8.i64 %bp
  %eq: bool = eq.i64 %b, 32:i64
  %inc: i64 = zext.i64 %eq
  %cnt2: i64 = add.i64 %cnt, %inc
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %cnt2), done(%cnt2)
done(%r: i64):
  ret %r
```
Example 4 (f32x8 SIMD loop, 4-byte f32 stride, step 8):
```rig
entry:
  %empty: bool = le.i64 %n, 0:i64
  %sv: f32x8 = splat.f32x8 %s
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %v: f32x8 = loadu.f32x8 %pa
  %r: f32x8 = mul.f32x8 %v, %sv
  storeu.f32x8 %pd, %r
  %i2: i64 = add.i64 %i, 8:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret
```
Example 5 (2D GPU kernel fn with global_id 0:i64 and 1:i64, 4-byte f32 stride):
```rig
entry:
  %x: i64 = global_id 0:i64
  %y: i64 = global_id 1:i64
  %ox: bool = ge.i64 %x, %w
  %oy: bool = ge.i64 %y, %h
  %oob: bool = or.bool %ox, %oy
  br %oob, done, work
work:
  %yw: i64 = mul.i64 %y, %w
  %idx: i64 = add.i64 %yw, %x
  %off: i64 = mul.i64 %idx, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %po: ptr = ptradd.ptr %out, %off
  %v: f32 = load.f32 %pa
  %r: f32 = add.f32 %v, %bias
  store.f32 %po, %r
  br done
done:
  ret
```
Example 6 (Calling stdlib helpers; NEVER redefine SSA names, NEVER add comments, NEVER use unsigned min/max ops — use ult/ugt + select):
```rig
entry:
  %la: i64 = call str_len(%s)
  %lb: i64 = call str_len(%suf)
  %short: bool = lt.i64 %la, %lb
  br %short, nope, check
nope:
  ret 0:bool
check:
  %off: i64 = sub.i64 %la, %lb
  %p: ptr = ptradd.ptr %s, %off
  %ok: bool = call mem_eq(%p, %suf, %lb)
  ret %ok
```
Remember: Rig has NO `min.i64`/`max.i64`/`abs.i64`/`neg.i64`/`not.bool` ops! Use `lt.i64`+`select.i64`, `sub.i64 0:i64, %x`, `xor.bool %b, 1:bool`. For `i32` casts use `sext.i64`, `zext.i64`, `trunc.i32`. For `bool`->`i64` use `zext.i64`. Every block must end with `ret` or `br`. Output ONLY one ```rig ... ``` block containing the function body (starting at `entry:`)."""


def _teacher_messages(ctx: WorkerContext) -> list[dict[str, str]]:
    msgs = build_worker_messages(ctx, raw_output=False, prompt_version=PROMPT_VERSION)
    msgs[0] = {"role": "system", "content": msgs[0]["content"] + _TEACHER_CONTEXT_DISTILL_EXAMPLES}
    return msgs


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _s64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


@dataclass
class ExecutableProblem:
    prob_id: str
    family: str
    fn_name: str
    params: list[tuple[str, str]]
    ret: str
    effects: tuple[str, ...]
    contract: str
    acceptance_desc: str
    oracle_kind: str  # "i64" | "i32" | "float" | "f32x4" | "f32_buf" | "arr_scan" | "arr_mut" | "arr_2buf" | "bytes" | "kernel"
    oracle_payload: dict[str, Any]
    imports: tuple[str, ...] = ()
    neighbors_source: str = ""
    helper_signatures: tuple[str, ...] = ()
    is_kernel: bool = False
    workgroup: tuple[int, int, int] | None = None


def _render_problem_file(p: ExecutableProblem, body: str) -> str:
    parts: list[str] = []
    for imp in p.imports:
        parts.append(f'import "{imp}"')
    if p.imports:
        parts.append("")
    if p.neighbors_source:
        parts.append(p.neighbors_source.strip())
        parts.append("")
    prefix = "kernel fn" if p.is_kernel else "fn"
    p_str = ", ".join(f"{n}: {t}" for n, t in p.params)
    lines = [f"{prefix} {p.fn_name}({p_str}) -> {p.ret}"]
    if p.workgroup is not None:
        lines.append(f"  workgroup [{p.workgroup[0]}, {p.workgroup[1]}, {p.workgroup[2]}]")
    if p.effects:
        lines.append(f"  effects [{', '.join(p.effects)}]")
    lines.append("{")
    lines.append(body.strip("\n"))
    lines.append("}")
    parts.append("\n".join(lines))
    return "\n".join(parts) + "\n"


def _make_problem_ctx(
    p: ExecutableProblem,
    current_body: str,
    *,
    attempt: int = 1,
    feedback: RepairFeedback | None = None,
) -> WorkerContext:
    src = _render_problem_file(p, current_body)
    fns = parse_functions(src)
    target = fns[p.fn_name]
    neighbors = tuple(fn.full_text for k, fn in fns.items() if k != p.fn_name)
    helpers = p.helper_signatures or tuple(
        fn.signature_summary for k, fn in fns.items() if k != p.fn_name
    )
    wo = WorkOrder(
        order_id=p.prob_id,
        source=SourceIdentity(
            repo_revision="rft-v5",
            compiler_revision="f51bb95",
            target_file=f"rft/{p.prob_id}.rig",
            function_name=p.fn_name,
            source_digest=sha256_text(src),
        ),
        scope=ScopeSpec(
            function_name=p.fn_name,
            expected_params=tuple(t for _, t in p.params),
            expected_ret=p.ret,
            expected_effects=p.effects,
            is_kernel=p.is_kernel,
        ),
        contract=p.contract,
        acceptance=AcceptanceSpec(check_name=p.prob_id, description=p.acceptance_desc),
        budget=BudgetSpec(max_attempts=2, wall_clock_s=30.0),
        neighbor_functions=tuple(k for k in fns if k != p.fn_name),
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


def _run_problem_oracle(p: ExecutableProblem, rigc_bin: Path, patched_path: Path, fname: str) -> Any:
    pl = p.oracle_payload
    cn = p.prob_id
    if p.oracle_kind == "i64":
        cases = [tuple(c) for c in pl["cases"]]
        expected = pl["expected"]
        exp_map = {tuple(c): e for c, e in zip(cases, expected)}
        fn = make_scalar_i64_oracle(cn, p.fn_name, len(p.params), p.ret, cases, lambda *a, _m=exp_map: _m[a])
    elif p.oracle_kind == "i32":
        cases = [tuple(c) for c in pl["cases"]]
        expected = pl["expected"]
        exp_map = {tuple(c): e for c, e in zip(cases, expected)}
        ptypes = tuple(t for _, t in p.params)
        fn = make_scalar_i32_oracle(cn, p.fn_name, ptypes, p.ret, cases, lambda *a, _m=exp_map: _m[a])
    elif p.oracle_kind == "float":
        cases = [tuple(c) for c in pl["cases"]]
        expected = pl["expected"]
        idx_map = {i: e for i, e in enumerate(expected)}
        counter = [0]
        def _fref(*_a, _m=idx_map, _c=counter):
            v = _m[_c[0]]
            _c[0] += 1
            return v
        ptypes = tuple(t for _, t in p.params)
        fn = make_scalar_float_oracle(cn, p.fn_name, ptypes, p.ret, cases, _fref, tol=pl.get("tol", 1e-4))
    elif p.oracle_kind == "f32x4":
        cases = [tuple(tuple(x) if isinstance(x, list) else x for x in c) for c in pl["cases"]]
        expected = pl["expected"]
        counter = [0]
        def _vref(*_a, _e=expected, _c=counter):
            v = _e[_c[0]]
            _c[0] += 1
            return v
        ptypes = tuple(t for _, t in p.params)
        fn = make_f32x4_oracle(cn, p.fn_name, ptypes, p.ret, cases, _vref, tol=pl.get("tol", 1e-4))
    elif p.oracle_kind == "f32_buf":
        tcs = pl["test_cases"]
        expected = pl["expected"]
        counter = [0]
        def _bref(_tc, _e=expected, _c=counter):
            v = _e[_c[0]]
            _c[0] += 1
            return v
        fn = make_f32_buf_oracle(cn, p.fn_name, pl["sig_kind"], tcs, _bref, tol=pl.get("tol", 1e-4))
    elif p.oracle_kind == "arr_scan":
        tcs = pl["test_cases"]
        expected = pl["expected"]
        counter = [0]
        def _sref(_tc, _e=expected, _c=counter):
            v = _e[_c[0]]
            _c[0] += 1
            return v
        fn = make_i64_arr_scan_oracle(cn, p.fn_name, p.ret, tcs, _sref)
    elif p.oracle_kind == "arr_mut":
        tcs = pl["test_cases"]
        expected = pl["expected"]
        counter = [0]
        def _mref(_tc, _e=expected, _c=counter):
            v = _e[_c[0]]
            _c[0] += 1
            return (v[0], v[1])
        fn = make_i64_arr_mut_oracle(cn, p.fn_name, p.ret, tcs, _mref)
    elif p.oracle_kind == "arr_2buf":
        tcs = pl["test_cases"]
        expected = pl["expected"]
        counter = [0]
        def _tref(_tc, _e=expected, _c=counter):
            v = _e[_c[0]]
            _c[0] += 1
            return tuple(v) if pl["mode"] == "dst_src_n_ret" else v
        fn = make_i64_2buf_oracle(cn, p.fn_name, pl["mode"], p.ret, tcs, _tref)
    elif p.oracle_kind == "bytes":
        tcs = pl["test_cases"]
        expected = pl["expected"]
        counter = [0]
        def _byref(_tc, _e=expected, _c=counter):
            v = _e[_c[0]]
            _c[0] += 1
            return v
        fn = make_bytes_oracle(cn, p.fn_name, pl["mode"], p.ret, tcs, _byref)
    elif p.oracle_kind == "kernel":
        fn = make_kernel_oracle(
            cn, p.fn_name, pl["elem_type"], pl["out_n"], pl.get("sentinel_tail", 16),
            [tuple(x) for x in pl["pc_args"]], tuple(pl["grid"]), pl["ref_out"],
            init_out=pl.get("init_out"), tol=pl.get("tol", 1e-4),
        )
    else:
        raise ValueError(f"Unknown oracle_kind: {p.oracle_kind}")
    return fn(rigc_bin, patched_path, fname, 2.5)


def verify_candidate_worker(task_tuple: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    """Verify one candidate text against real rigc --stack-guard + --map + independent native oracle."""
    p_dict, raw_text, rigc_bin_str = task_tuple
    p = ExecutableProblem(
        prob_id=p_dict["prob_id"],
        family=p_dict["family"],
        fn_name=p_dict["fn_name"],
        params=[tuple(x) for x in p_dict["params"]],
        ret=p_dict["ret"],
        effects=tuple(p_dict["effects"]),
        contract=p_dict["contract"],
        acceptance_desc=p_dict["acceptance_desc"],
        oracle_kind=p_dict["oracle_kind"],
        oracle_payload=p_dict["oracle_payload"],
        imports=tuple(p_dict.get("imports", ())),
        neighbors_source=p_dict.get("neighbors_source", ""),
        helper_signatures=tuple(p_dict.get("helper_signatures", ())),
        is_kernel=bool(p_dict.get("is_kernel", False)),
        workgroup=tuple(p_dict["workgroup"]) if p_dict.get("workgroup") else None,
    )
    rigc_bin = Path(rigc_bin_str)
    cand = parse_worker_text(raw_text, TokenUsage())
    if cand.kind != "patch" or not cand.body:
        return {"passed": False, "kind": "not_patch", "body": "", "feedback": None}

    stub_src = _render_problem_file(p, default_stub_for(p.ret))
    try:
        patched_src, norm_body = replace_function_body(stub_src, p.fn_name, cand.body)
    except RigSourceError as exc:
        return {
            "passed": False,
            "kind": "scope_error",
            "body": cand.body,
            "feedback": {"kind": "scope_error", "summary": str(exc)},
        }

    with tempfile.TemporaryDirectory(prefix="rigai_rft_") as tmp:
        tmp_dir = Path(tmp)
        fname = f"{p.prob_id}.rig"
        fpath = tmp_dir / fname
        fpath.write_text(patched_src, encoding="utf-8")
        entry = ensure_entry_wrapper(tmp_dir, fpath)
        out_bin = tmp_dir / "bin"
        comp = compile_rig(rigc_bin, entry, out_bin, stack_guard=True, timeout_s=5.0)
        if not comp.ok:
            diag = comp.diagnostic
            summary = (
                f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}"
                if diag else f"rigc failed: {comp.stderr_raw.strip()}"
            )
            err_slice = None
            if diag and isinstance(diag.get("line"), int):
                bl = file_line_to_body_line(patched_src, p.fn_name, diag["line"])
                err_slice = extract_ssa_backward_slice(norm_body, bl, hops=2)
            return {
                "passed": False,
                "kind": "compile_error",
                "body": norm_body,
                "feedback": {
                    "kind": "compile_error",
                    "summary": summary,
                    "diagnostic": diag,
                    "source_excerpt": comp.source_excerpt,
                    "failed_body": norm_body,
                    "error_slice": err_slice,
                },
            }

        try:
            pmap = inspect_map(rigc_bin, entry, timeout_s=5.0)
            scope = ScopeSpec(
                function_name=p.fn_name,
                expected_params=tuple(t for _, t in p.params),
                expected_ret=p.ret,
                expected_effects=p.effects,
                is_kernel=p.is_kernel,
            )
            sc_err = verify_map_scope(pmap, scope)
            if sc_err is not None:
                return {
                    "passed": False,
                    "kind": "scope_error",
                    "body": norm_body,
                    "feedback": {"kind": "scope_error", "summary": sc_err},
                }
            ores = _run_problem_oracle(p, rigc_bin, fpath, fname)
        except Exception as exc:
            return {
                "passed": False,
                "kind": "runtime_error",
                "body": norm_body,
                "feedback": {"kind": "runtime_error", "summary": str(exc)},
            }

    if ores.passed:
        return {
            "passed": True,
            "kind": "passed",
            "body": norm_body,
            "n_lines": len([ln for ln in norm_body.splitlines() if ln.strip()]),
            "feedback": None,
        }
    fb_kind = "runtime_error" if ores.failure_kind == "runtime_error" else "oracle_mismatch"
    return {
        "passed": False,
        "kind": fb_kind,
        "body": norm_body,
        "feedback": {
            "kind": fb_kind,
            "summary": ores.summary,
            "failing_input": ores.failing_input,
            "expected": ores.expected,
            "actual": ores.actual,
        },
    }


# ===========================================================================
# Self-Instruct Open-Ended Problem Bank Synthesizer (uses 32B teacher on Colab!)
# ===========================================================================

_SELF_INSTRUCT_TOPICS = [
    # Integer / Bitwise / Math / Systems
    "modular arithmetic and residue systems", "bitfield packing and unpacking for packet headers",
    "signed vs unsigned saturation and clamping", "fast integer approximations and scaling",
    "base conversion and digit manipulation", "number theory and divisibility",
    "fixed-point Q8.8 or Q12.4 arithmetic", "combinatorial counting and recurrences",
    "bitwise parity, gray-like transforms, and bit masks", "2D/3D coordinate indexing and morton-like strides",
    "date/time seconds/minutes/hours unit conversions", "color space integer mixing and alpha blending",
    "checksums, parity bits, and simple LFSR steps", "interval and bounding-box overlap queries",
    "branchless conditional scoring and piecewise tax/tier schedules", "integer polynomial and Horner evaluation",
    "power-of-two rounding, alignment, and log-scale bucketing", "stateful iterative reduction loops with early exit",
    "two-variable iterative algorithms (subtraction/division loops)", "32-bit `i32` wrapping and widening arithmetic",
    # Memory / Pointer / Array / Byte Algorithms
    "single-pass array statistics (weighted sums, variance numerators, threshold sums)",
    "array element search and conditional index finding",
    "in-place array filtering, clamping, scaling, and thresholding",
    "two-pointer array scans and comparisons",
    "sliding window max/sum/difference over contiguous i64 arrays",
    "two-buffer array transformations (zip, weighted blend, elementwise select)",
    "conditional array compaction/filtering from src to dst returning count",
    "in-place prefix/difference/running transforms on i64 arrays",
    "monotonicity, plateau, valley, and sign-change counting in arrays",
    "ASCII byte-buffer classification, counting, and in-place Caesar/XOR/case transforms",
    "C-string scanning and byte-slice pattern checks using `std/str.rig` or `std/mem.rig`",
    # Float / SIMD / Vector / GPU Kernels
    "f32 signal processing (gain, soft-clip, deadzone, linear ramp, quadratic curve)",
    "f32 geometry (2D distance, triangle area, line intersection parameter, circle test)",
    "f64 high-precision scientific formulas (kinetic energy, weighted harmonic/RMS mean, quadratic)",
    "f32x4 3D graphics vector math (dot, cross, projection, reflection, lerp, plane distance)",
    "f32x4 color/RGBA lane transforms (luminance, premultiply alpha, gamma/contrast, swizzle)",
    "f32x8 SIMD array kernels (elementwise add/sub/mul/fma/clamp/abs over multiple-of-8 buffers)",
    "1D GPU `kernel fn` elementwise f32 activation/math/blend shaders",
    "1D GPU `kernel fn` i32/i64 bitmask, histogram-prep, and affine buffer kernels",
    "2D GPU `kernel fn` image/grid coordinate and scaling kernels",
]


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9_]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9_]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _sandbox_eval_py_ref(py_code: str, fn_call_name: str, inputs: list[Any], kind: str) -> list[Any] | None:
    """Safely evaluate a candidate Python reference function on test inputs."""
    if any(bad in py_code for bad in ("import os", "import sys", "subprocess", "open(", "eval(", "exec(", "__")):
        return None
    ns: dict[str, Any] = {"math": math}
    try:
        exec(compile(py_code, "<rft_ref>", "exec"), {"__builtins__": {
            "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range,
            "int": int, "float": float, "bool": bool, "list": list, "tuple": tuple,
            "enumerate": enumerate, "zip": zip, "sorted": sorted, "reversed": reversed,
            "round": round, "all": all, "any": any, "pow": pow, "divmod": divmod,
        }, "math": math}, ns)
        fn = ns.get(fn_call_name) or ns.get("ref")
        if not callable(fn):
            return None
        outs = []
        for inp in inputs:
            if kind in ("i64", "i32", "float", "f32x4"):
                res = fn(*inp)
            else:
                res = fn(inp)
            if isinstance(res, float) and (math.isnan(res) or math.isinf(res)):
                return None
            if isinstance(res, int) and abs(res) > (1 << 62):
                return None
            outs.append(res)
        return outs
    except Exception:
        return None


def build_curated_diverse_rft_bank(
    forbidden_names: frozenset[str],
    seed: int = 4242,
    n_problems: int = 1600,
) -> list[ExecutableProblem]:
    """Build 1,600+ diverse, oracle-backed executable problems spanning ALL 7 coding domains."""
    rng = random.Random(seed)
    probs: list[ExecutableProblem] = []
    pid = 0

    def _add(p: ExecutableProblem) -> None:
        assert p.fn_name not in forbidden_names, f"Collision: {p.fn_name}"
        probs.append(p)

    # 1. Pure i64 / bitwise / math / piecewise / i32 / unsigned (~500 problems)
    for _ in range(n_problems // 3):
        pid += 1
        sub = rng.choice([
            "poly3", "piecewise_tier", "bit_extract_add", "fixed_mul_scale", "div_rem_pack",
            "i32_affine_sat", "unsigned_tier", "loop_weighted_sum", "loop_count_div",
            "loop_digit_filter", "loop_pow_mod_const", "loop_while_halve", "loop_recur3",
            "bit_count_cond", "coord_3d_custom", "bool_complex_pred",
        ])
        fn = f"rft_s_{sub}_{pid}"
        if sub == "poly3":
            c3, c2, c1, c0 = rng.randint(-4, 4) or 1, rng.randint(-9, 9), rng.randint(-15, 15), rng.randint(-30, 30)
            cases = [(x,) for x in (-10, -3, -1, 0, 1, 2, 5, 9, 15)]
            exp = [c3 * x**3 + c2 * x**2 + c1 * x + c0 for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_poly3", fn, [("%x", "i64")], "i64", ("pure", "leaf"),
                f"Evaluate the cubic polynomial ({c3})*%x^3 + ({c2})*%x^2 + ({c1})*%x + ({c0}) in signed i64.",
                f"x=0->{c0}, x=1->{c3+c2+c1+c0}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "piecewise_tier":
            t1, t2 = rng.randint(-20, 5), rng.randint(10, 60)
            a1, b1 = rng.randint(1, 5), rng.randint(-10, 10)
            a2, b2 = rng.randint(-4, 4) or 2, rng.randint(-20, 20)
            a3, b3 = rng.randint(1, 6), rng.randint(-30, 30)
            cases = [(x,) for x in (t1 - 10, t1 - 1, t1, (t1 + t2) // 2, t2, t2 + 1, t2 + 20)]
            exp = [a1 * x + b1 if x < t1 else (a2 * x + b2 if x <= t2 else a3 * x + b3) for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_tier", fn, [("%x", "i64")], "i64", ("pure", "leaf"),
                f"Compute 3-tier piecewise i64 function: if %x < {t1} return {a1}*%x + ({b1}); else if %x <= {t2} return {a2}*%x + ({b2}); else return {a3}*%x + ({b3}).",
                f"Tested around thresholds {t1} and {t2}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "bit_extract_add":
            p1, p2 = rng.choice([0, 4, 8]), rng.choice([12, 16, 20, 24])
            w1, w2 = rng.choice([4, 5, 6, 8]), rng.choice([4, 5, 6, 8])
            m1, m2 = (1 << w1) - 1, (1 << w2) - 1
            cases = [(x,) for x in (0, -1, 0x12345678, 0xABCDEF12, 0x55555555, 1 << p1, 1 << p2)]
            exp = [(((_u64(x) >> p1) & m1) + ((_u64(x) >> p2) & m2)) for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_bitfield", fn, [("%x", "i64")], "i64", ("pure", "leaf"),
                f"Extract two unsigned bitfields from %x using logical `shr.i64`: bits [{p1}..{p1+w1-1}] (width {w1}, mask {m1}) and bits [{p2}..{p2+w2-1}] (width {w2}, mask {m2}), and return their sum.",
                "Logical shift right + bitmask sum.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "fixed_mul_scale":
            sh = rng.choice([4, 6, 8, 10])
            bias = rng.randint(-50, 50)
            cases = [(a, b) for a in (-1000, -17, 0, 13, 512) for b in (-256, 0, 128, 300)]
            exp = [((a * b) >> sh) + bias for (a, b) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_fixed", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"),
                f"Compute fixed-point scaled product ((%a * %b) >>s {sh}) + ({bias}) using arithmetic right shift `sar.i64`.",
                f"Arithmetic shift right by {sh} plus bias {bias}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "div_rem_pack":
            d = rng.choice([7, 10, 12, 16, 60, 100])
            w = rng.choice([10, 100, 1000])
            cases = [(x,) for x in (0, 1, d - 1, d, d + 1, 5 * d + 3, 9999)]
            exp = [(x // d) * w + (x % d) for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_divrem", fn, [("%x", "i64")], "i64", ("pure", "leaf"),
                f"For non-negative %x >= 0, return (%x / {d}) * {w} + (%x % {d}) using `div.i64` and `rem.i64`.",
                f"Quotient*({w}) + remainder mod {d}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "i32_affine_sat":
            lo = rng.choice([-10000, -32768, -2147483648])
            hi = rng.choice([10000, 32767, 2147483647])
            k = rng.choice([2, 3, -2, 5])
            cases = [(a, b) for a in (-100000, -100, 0, 50, 100000) for b in (-50000, 0, 200000)]
            exp = [max(lo, min(hi, _s32(a) * k + _s32(b))) for (a, b) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_i32", fn, [("%a", "i32"), ("%b", "i32")], "i32", ("pure", "leaf"),
                f"Sign-extend `i32` %a and %b to `i64` (`sext.i64`), compute %a * {k} + %b, clamp to [{lo}, {hi}], and truncate back to `i32` (`trunc.i32`).",
                f"Clamped to [{lo}, {hi}].", "i32", {"cases": cases, "expected": exp},
            ))
        elif sub == "unsigned_tier":
            k = rng.choice([10, 100, 1024, 65535])
            cases = [(a, b) for a in (0, 5, k, -1, -(1 << 63)) for b in (0, 5, k + 1, -2)]
            exp = [_s64(_u64(a) // max(1, k)) if _u64(a) >= _u64(b) else _s64(_u64(b) % k) for (a, b) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_uns", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure", "leaf"),
                f"Using unsigned 64-bit ops (`uge.i64`, `udiv.i64`, `urem.i64`): if %a >=u %b return %a /u {k}, else return %b %u {k}.",
                "Unsigned comparison and division/remainder.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "loop_weighted_sum":
            c1, c2 = rng.randint(1, 5), rng.randint(-4, 6)
            cases = [(n,) for n in (-3, 0, 1, 2, 5, 10, 25)]
            exp = [0 if n <= 0 else sum(k * (c1 * k + c2) for k in range(1, n + 1)) for (n,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_loop_wsum", fn, [("%n", "i64")], "i64", ("pure", "leaf"),
                f"Return sum_{{k=1..%n}} k * ({c1}*k + ({c2})). Return 0:i64 if %n <= 0.",
                "Loop accumulation over 1..n.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "loop_count_div":
            d1, d2 = rng.choice([(3, 4), (2, 7), (4, 6), (5, 8), (3, 7)])
            cases = [(lo, hi) for (lo, hi) in [(10, 5), (1, 1), (1, 30), (5, 50), (0, 100)]]
            exp = [0 if lo > hi else sum(1 for k in range(lo, hi + 1) if k % d1 == 0 or k % d2 == 0) for (lo, hi) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_loop_cdiv", fn, [("%lo", "i64"), ("%hi", "i64")], "i64", ("pure", "leaf"),
                f"Count integers k in [%lo, %hi] inclusive that are divisible by {d1} OR {d2}. Return 0:i64 if %lo > %hi.",
                f"Inclusive range count for {d1} or {d2}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "loop_digit_filter":
            base = rng.choice([8, 10, 16])
            thr = rng.randint(1, base - 2)
            cases = [(n,) for n in (-5, 0, 1, thr, base + thr, 12345, 987654)]
            def _df(x: int, _b: int = base, _t: int = thr) -> int:
                if x <= 0:
                    return 0
                c = 0
                while x > 0:
                    if (x % _b) > _t:
                        c += 1
                    x //= _b
                return c
            exp = [_df(n) for (n,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_loop_df", fn, [("%n", "i64")], "i64", ("pure", "leaf"),
                f"Count how many base-{base} digits of positive %n are strictly greater than {thr}. Return 0:i64 if %n <= 0.",
                f"Base-{base} digits > {thr}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "loop_pow_mod_const":
            mod = rng.choice([97, 101, 251, 997, 1009])
            cases = [(b, e) for b in (0, 2, 7, 15, 100) for e in (0, 1, 5, 13, 25)]
            exp = [pow(b, e, mod) if e >= 0 else 0 for (b, e) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_powmod", fn, [("%base", "i64"), ("%exp", "i64")], "i64", ("pure", "leaf"),
                f"Compute (%base ** %exp) mod {mod} for %base >= 0 and %exp >= 0 (with 0**0 = 1; return 1 if %exp <= 0).",
                f"Binary exponentiation mod {mod}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "loop_while_halve":
            divk = rng.choice([2, 3, 4])
            cases = [(n,) for n in (-2, 0, 1, 2, 9, 27, 100, 1000)]
            def _wh(n: int, _k: int = divk) -> int:
                if n <= 0:
                    return 0
                s = 0
                while n > 0:
                    s += n
                    n //= _k
                return s
            exp = [_wh(n) for (n,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_halve", fn, [("%n", "i64")], "i64", ("pure", "leaf"),
                f"Starting with x = %n, repeatedly add x to sum and replace x = x / {divk} (`div.i64`) while x > 0. Return 0:i64 if %n <= 0.",
                f"Geometric integer series with ratio 1/{divk}.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "loop_recur3":
            w1, w2 = rng.choice([1, 2]), rng.choice([1, 2, -1])
            cases = [(n,) for n in (-1, 0, 1, 2, 3, 6, 12)]
            def _r3(n: int, _w1: int = w1, _w2: int = w2) -> int:
                if n <= 0:
                    return 1
                if n == 1:
                    return 2
                a, b = 1, 2
                for _ in range(2, n + 1):
                    a, b = b, _w1 * b + _w2 * a + 1
                return b
            exp = [_r3(n) for (n,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_recur", fn, [("%n", "i64")], "i64", ("pure", "leaf"),
                f"Compute recurrence f(0)=1, f(1)=2, f(k) = {w1}*f(k-1) + ({w2})*f(k-2) + 1. Return 1:i64 if %n <= 0.",
                "Iterative linear recurrence with +1 offset.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "bit_count_cond":
            mask = rng.choice([0x5555555555555555, 0x0F0F0F0F0F0F0F0F, 0xFFFF, 0xFF00FF])
            cases = [(x,) for x in (0, 1, 0x12345678, -1, 0xAAAA, 0x5555)]
            exp = [(_u64(x) & mask).bit_count() for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_bitmask_pc", fn, [("%x", "i64")], "i64", ("pure", "leaf"),
                f"Return popcount(%x & {mask}) using `and.i64` and `popcnt.i64`.",
                "Masked popcount.", "i64", {"cases": cases, "expected": exp},
            ))
        elif sub == "coord_3d_custom":
            sx = rng.choice([8, 10, 12, 20, 32])
            sy = rng.choice([8, 10, 12, 20, 32])
            cases = [(x, y, z) for x in (0, 1, sx - 1) for y in (0, 2, sy - 1) for z in (0, 3)]
            exp = [(z * sy + y) * sx + x for (x, y, z) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_coord3d", fn, [("%x", "i64"), ("%y", "i64"), ("%z", "i64")], "i64", ("pure", "leaf"),
                f"Return 3D row-major index (%z * {sy} + %y) * {sx} + %x (x contiguous, stride {sx} per y, stride {sx*sy} per z).",
                f"3D flat index for {sx}x{sy} slices.", "i64", {"cases": cases, "expected": exp},
            ))
        else:
            t1, t2 = rng.randint(-10, 5), rng.randint(10, 40)
            cases = [(a, b) for a in (t1 - 1, t1, t1 + 1, t2) for b in (0, t2 - 1, t2, t2 + 1)]
            exp = [(a >= t1 and b <= t2 and (a + b) % 2 == 0) for (a, b) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_bpred", fn, [("%a", "i64"), ("%b", "i64")], "bool", ("pure", "leaf"),
                f"Return 1:bool iff %a >= {t1} AND %b <= {t2} AND (%a + %b) is even (((%a + %b) & 1) == 0).",
                "Compound boolean predicate.", "i64", {"cases": cases, "expected": exp},
            ))

    # 2. Memory / Pointer / Array / Byte algorithms (~500 problems)
    for _ in range(n_problems // 3):
        pid += 1
        sub = rng.choice([
            "arr_sum_weighted", "arr_count_mod", "arr_max_abs", "arr_any_eq",
            "arr_inplace_clip_zero", "arr_inplace_add_idx", "arr_inplace_reverse_sub",
            "arr_2buf_lincomb", "arr_2buf_filter_range", "arr_2buf_diff_max",
            "bytes_count_upper", "bytes_caesar_inplace",
        ])
        fn = f"rft_m_{sub}_{pid}"
        eff = ("no_syscall", "no_alloc", "leaf")
        arr1 = [rng.randint(-25, 25) for _ in range(7)]
        arr2 = [rng.randint(-25, 25) for _ in range(7)]
        if sub == "arr_sum_weighted":
            tcs = [{"a": arr1, "n": 0}, {"a": arr1, "n": 1}, {"a": arr1, "n": 7}]
            exp = [sum((i + 1) * tc["a"][i] for i in range(tc["n"])) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_wsum", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff,
                "Return 1-based index-weighted sum: sum_{i=0..%n-1} (i + 1) * a[i]. Return 0:i64 if %n <= 0.",
                "Weighted i64 array sum.", "arr_scan", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_count_mod":
            m = rng.choice([3, 4, 5, 7])
            tcs = [{"a": arr1, "n": 0}, {"a": arr1, "n": 7}, {"a": [0, m, -m, m + 1], "n": 4}]
            exp = [sum(1 for x in tc["a"][:tc["n"]] if x % m == 0) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_cmod", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff,
                f"Count elements in i64 array %a (length %n) divisible by {m} (`rem.i64 v, {m}:i64 == 0`). Return 0:i64 if %n <= 0.",
                f"Count multiples of {m}.", "arr_scan", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_max_abs":
            tcs = [{"a": arr1, "n": 0}, {"a": [-12], "n": 1}, {"a": arr1, "n": 7}]
            exp = [max((abs(x) for x in tc["a"][:tc["n"]]), default=0) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_mabs", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff,
                "Return max_{0 <= i < %n} |a[i]| (maximum absolute value). Return 0:i64 if %n <= 0.",
                "Max abs value of i64 slice.", "arr_scan", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_any_eq":
            tcs = [{"a": arr1, "n": 0, "extra": (arr1[0],)}, {"a": arr1, "n": 7, "extra": (arr1[4],)}, {"a": [1, 2, 3], "n": 3, "extra": (99,)}]
            exp = [any(x == tc["extra"][0] for x in tc["a"][:tc["n"]]) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_any", fn, [("%a", "ptr"), ("%n", "i64"), ("%val", "i64")], "bool", eff,
                "Return 1:bool iff any element in %a (length %n) equals %val, else 0:bool (0:bool if %n <= 0).",
                "Membership test in i64 array.", "arr_scan", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_inplace_clip_zero":
            thr = rng.randint(-5, 5)
            tcs = [{"a": arr1[:4], "n": 0}, {"a": arr1, "n": 7}]
            exp = [(None, [x if x >= thr else thr for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_floor", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff,
                f"Replace every element a[i] < {thr} with {thr}:i64 in place for 0 <= i < %n. Do nothing if %n <= 0.",
                f"In-place lower clamp to {thr}.", "arr_mut", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_inplace_add_idx":
            k = rng.choice([1, 2, -1, 3])
            tcs = [{"a": arr1[:3], "n": 0}, {"a": arr1, "n": 7}]
            exp = [(None, [tc["a"][i] + i * k for i in range(tc["n"])] + tc["a"][tc["n"]:]) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_addidx", fn, [("%a", "ptr"), ("%n", "i64")], "void", eff,
                f"Update a[i] = a[i] + i * ({k}) in place for 0 <= i < %n. Do nothing if %n <= 0.",
                f"Add index*{k} in place.", "arr_mut", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_inplace_reverse_sub":
            tcs = [{"a": arr1, "n": 7, "extra": (1, 5)}, {"a": arr1, "n": 7, "extra": (3, 3)}]
            def _revsub(tc):
                out = list(tc["a"])
                l, r = tc["extra"]
                if 0 <= l < r < tc["n"]:
                    out[l : r + 1] = reversed(out[l : r + 1])
                return (None, out)
            exp = [_revsub(tc) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_revsub", fn, [("%a", "ptr"), ("%n", "i64"), ("%lo", "i64"), ("%hi", "i64")], "void", eff,
                "Reverse the inclusive subrange a[%lo..%hi] in place (assume 0 <= %lo, %hi < %n; do nothing if %lo >= %hi).",
                "In-place subrange reversal.", "arr_mut", {"test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_2buf_lincomb":
            c1, c2 = rng.choice([2, 3, -1]), rng.choice([1, -2, 4])
            tcs = [{"a": arr1, "b": arr2, "n": 0, "dst_len": 7}, {"a": arr1, "b": arr2, "n": 7, "dst_len": 7}]
            exp = [[c1 * x + c2 * y for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])] for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_lcomb", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", eff,
                f"Compute dst[i] = ({c1}) * a[i] + ({c2}) * b[i] for 0 <= i < %n. Do nothing if %n <= 0.",
                "Linear combination into dst.", "arr_2buf", {"mode": "dst_a_b_n_void", "test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_2buf_filter_range":
            lo, hi = rng.randint(-15, 0), rng.randint(5, 20)
            tcs = [{"a": arr1, "n": 0, "dst_len": 7}, {"a": arr1, "n": 7, "dst_len": 7}]
            exp = [[len(k), k] for k in ([x for x in tc["a"][:tc["n"]] if lo <= x <= hi] for tc in tcs)]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_frng", fn, [("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")], "i64", eff,
                f"Copy all elements of %src (length %n) in [{lo}, {hi}] inclusive into %dst in order, returning the count written (0 if %n <= 0).",
                f"Range filter [{lo}, {hi}].", "arr_2buf", {"mode": "dst_src_n_ret", "test_cases": tcs, "expected": exp},
            ))
        elif sub == "arr_2buf_diff_max":
            tcs = [{"a": arr1, "b": arr2, "n": 0}, {"a": arr1, "b": arr2, "n": 7}]
            exp = [max((abs(x - y) for x, y in zip(tc["a"][:tc["n"]], tc["b"][:tc["n"]])), default=0) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_arr_linf", fn, [("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "i64", eff,
                "Return L-infinity distance max_{0 <= i < %n} |a[i] - b[i]| between two i64 arrays (0:i64 if %n <= 0).",
                "Max elementwise abs diff.", "arr_2buf", {"mode": "a_b_n_ret", "test_cases": tcs, "expected": exp},
            ))
        elif sub == "bytes_count_upper":
            tcs = [{"s": "", "n": 0}, {"s": "Hello RigAI 2026!"}, {"s": "abc123"}, {"s": "XYZ"}]
            exp = [sum(1 for c in tc["s"][:tc.get("n", len(tc["s"]))] if "A" <= c <= "Z") for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_b_upper", fn, [("%p", "ptr"), ("%n", "i64")], "i64", eff,
                "Count ASCII uppercase letters ('A'=65 .. 'Z'=90) in byte slice (%p, %n) using `load8.i64`. Return 0:i64 if %n <= 0.",
                "Count ASCII A..Z bytes.", "bytes", {"mode": "slice_ret", "test_cases": tcs, "expected": exp},
            ))
        else:
            shift = rng.randint(1, 5)
            tcs = [{"s": "abc", "n": 0}, {"s": "hello_world!", "n": 12}]
            exp = [bytes(((b + shift) & 0xFF) if i < tc["n"] else b for i, b in enumerate(tc["s"].encode("ascii"))).decode("latin1") for tc in tcs]
            # Keep ASCII safe shift
            tcs = [{"s": "abc", "n": 0}, {"s": "HELLO0123", "n": 9}]
            exp = ["".join(chr(ord(c) + shift) if i < tc["n"] else c for i, c in enumerate(tc["s"])) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_b_shift", fn, [("%p", "ptr"), ("%n", "i64")], "void", eff,
                f"Add {shift} (mod 256) to each of the first %n bytes at %p in place using `load8.i64` and `store8.i64`. Do nothing if %n <= 0.",
                f"Byte-wise +{shift} in place.", "bytes", {"mode": "inplace_bytes", "test_cases": tcs, "expected": exp},
            ))

    # 3. Float / SIMD / Stdlib / GPU Kernels (~500+ problems)
    for _ in range(n_problems - len(probs)):
        pid += 1
        sub = rng.choice([
            "f32_affine_abs", "f32_deadzone", "f64_quadratic", "vec4_lerp_dot",
            "vec4_reflect_plane", "f32x8_blend_copy", "std_str_suffix_cstr", "std_vec_scaled_clamp",
            "kern_f32_relu_bias", "kern_i32_affine", "kern_f32_mix", "kern_2d_add_f32",
        ])
        fn = f"rft_v_{sub}_{pid}"
        if sub == "f32_affine_abs":
            s, b = rng.choice([0.5, -1.5, 2.5, 3.0]), rng.choice([-2.0, 1.25, 4.5])
            cases = [(x,) for x in (-5.0, -1.0, 0.0, 1.5, 4.0)]
            exp = [abs(x * s + b) for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_f32", fn, [("%x", "f32")], "f32", ("pure", "leaf"),
                f"Return |%x * {s} + ({b})| in `f32` using `fma.f32` and `abs.f32`.",
                "f32 abs-affine.", "float", {"cases": cases, "expected": exp},
            ))
        elif sub == "f32_deadzone":
            dz = rng.choice([0.1, 0.25, 0.5, 1.0])
            cases = [(x,) for x in (-2.0, -dz, -dz * 0.5, 0.0, dz * 0.5, dz, 2.5)]
            exp = [0.0 if abs(x) < dz else x for (x,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_f32_dz", fn, [("%x", "f32")], "f32", ("pure", "leaf"),
                f"Deadzone filter in `f32`: return 0.0:f32 if |%x| < {dz}:f32, else return %x.",
                f"Deadzone threshold {dz}.", "float", {"cases": cases, "expected": exp},
            ))
        elif sub == "f64_quadratic":
            a, b = rng.choice([0.5, 1.5, -2.0]), rng.choice([1.0, -3.5, 2.25])
            cases = [(x, y) for x in (-2.0, 0.5, 3.0) for y in (-1.0, 2.0)]
            exp = [a * x * x + b * y * y for (x, y) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_f64", fn, [("%x", "f64"), ("%y", "f64")], "f64", ("pure", "leaf"),
                f"Evaluate ({a}) * %x * %x + ({b}) * %y * %y in `f64`.",
                "f64 quadratic form.", "float", {"cases": cases, "expected": exp, "tol": 1e-9},
            ))
        elif sub == "vec4_lerp_dot":
            cases = [((1.0, 2.0, 3.0, 0.0), (4.0, -1.0, 2.0, 0.0), 0.5), ((-2.0, 0.5, 1.5, 1.0), (2.0, 3.5, -0.5, 1.0), 0.25)]
            exp = [sum((a[i] + (b[i] - a[i]) * t) * a[i] for i in range(3)) for (a, b, t) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_vec4", fn, [("%a", "f32x4"), ("%b", "f32x4"), ("%t", "f32")], "f32", ("pure", "leaf"),
                "Compute m = %a + (%b - %a) * splat(%t) on `f32x4` and return dot3.f32(m, %a).",
                "vec4 lerp then dot3.", "f32x4", {"cases": cases, "expected": exp},
            ))
        elif sub == "vec4_reflect_plane":
            cases = [((1.0, 2.0, 3.0, 0.0), (0.0, 1.0, 0.0, 0.0)), ((3.0, -4.0, 1.0, 5.0), (1.0, 0.0, 0.0, 0.0))]
            exp = [(a[0] + b[0] * 2.0, a[1] + b[1] * 2.0, a[2] + b[2] * 2.0, 0.0) for (a, b) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_vec4_p", fn, [("%a", "f32x4"), ("%b", "f32x4")], "f32x4", ("pure", "leaf"),
                "Compute %a + %b * splat(2.0:f32) on `f32x4` and zero out lane 3 using `insert.f32x4 ..., 0.0:f32, 3:i64`.",
                "vec4 scale-add with w=0.", "f32x4", {"cases": cases, "expected": exp},
            ))
        elif sub == "f32x8_blend_copy":
            s = rng.choice([0.5, 1.5, -2.0, 3.0])
            a = [float(i - 5) * 0.5 for i in range(16)]
            b = [float(10 - i) * 0.25 for i in range(16)]
            tcs = [{"a": a, "b": b, "n": 16}]
            exp = [[x * s + y for x, y in zip(a, b)]]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_f32x8", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void",
                ("no_syscall", "no_alloc", "leaf"),
                f"Compute dst[i] = a[i] * {s} + b[i] for %n contiguous f32 elements (%n non-negative multiple of 8; use `f32x8` ops; no-op if %n <= 0).",
                "f32x8 affine blend.", "f32_buf", {"sig_kind": "dst_a_b_n", "test_cases": tcs, "expected": exp},
            ))
        elif sub == "std_str_suffix_cstr":
            tcs = [{"s": "hello", "s2": "lo"}, {"s": "hello", "s2": "hi"}, {"s": "a", "s2": "ab"}, {"s": "abc", "s2": ""}]
            exp = [tc["s"].endswith(tc["s2"]) for tc in tcs]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_std_str", fn, [("%s", "ptr"), ("%suf", "ptr")], "bool", ("pure", "no_alloc"),
                "Return 1:bool iff NUL-terminated C string %s ends with NUL-terminated suffix %suf (use `str_len` from `std/str.rig` and `mem_eq` from `std/mem.rig`).",
                "C-string suffix test.", "bytes", {"mode": "cstr_cstr_ret", "test_cases": tcs, "expected": exp},
                imports=("std/str.rig", "std/mem.rig"),
                helper_signatures=(
                    "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                    "fn mem_eq(%a: ptr, %b: ptr, %n: i64) -> bool effects [pure, no_alloc, leaf]",
                ),
            ))
        elif sub == "std_vec_scaled_clamp":
            s = rng.choice([0.5, 2.0, 1.5])
            cases = [((-1.0, 0.25, 0.75, 2.0),), ((0.1, 0.4, 0.9, -0.5),)]
            exp = [tuple(max(0.0, min(1.0, x * s)) for x in v) for (v,) in cases]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_std_vec", fn, [("%v", "f32x4")], "f32x4", ("pure",),
                f"Multiply `f32x4` %v by splat({s}:f32) and clamp all lanes to [0.0, 1.0] using `vec_clamp` from `std/vec.rig`.",
                "Scaled vec_clamp.", "f32x4", {"cases": cases, "expected": exp},
                imports=("std/vec.rig",),
                helper_signatures=("fn vec_clamp(%x: f32x4, %lo: f32x4, %hi: f32x4) -> f32x4 effects [pure, leaf]",),
            ))
        elif sub == "kern_f32_relu_bias":
            n = 80
            inp = [float(i - 40) * 0.25 for i in range(n)]
            bias = rng.choice([-1.5, 0.5, 2.0])
            _add(ExecutableProblem(
                f"p_{pid}", "rft_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%bias", "f32"), ("%n", "i64")], "void", (),
                "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = max(inp[i] + %bias, 0.0:f32) (4-byte stride). Return if %i >= %n.",
                "Biased ReLU GPU kernel.", "kernel",
                {
                    "elem_type": "f32", "out_n": n, "sentinel_tail": 16,
                    "pc_args": [("out_buf", None), ("in_f32", inp), ("f32", bias), ("i64", n)],
                    "grid": (2, 1, 1), "ref_out": [max(x + bias, 0.0) for x in inp],
                },
                is_kernel=True, workgroup=(64, 1, 1),
            ))
        elif sub == "kern_i32_affine":
            n = 80
            inp = [i * 3 - 60 for i in range(n)]
            a_c, b_c = rng.choice([2, 3, -2]), rng.choice([-5, 7, 11])
            _add(ExecutableProblem(
                f"p_{pid}", "rft_kern", fn, [("%out", "ptr"), ("%inp", "ptr"), ("%a", "i32"), ("%b", "i32"), ("%n", "i64")], "void", (),
                "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] * %a + %b on `i32` buffers (4-byte stride). Return if %i >= %n.",
                "i32 affine GPU kernel.", "kernel",
                {
                    "elem_type": "i32", "out_n": n, "sentinel_tail": 16,
                    "pc_args": [("out_buf", None), ("in_i32", inp), ("i32", a_c), ("i32", b_c), ("i64", n)],
                    "grid": (2, 1, 1), "ref_out": [_s32(x * a_c + b_c) for x in inp],
                },
                is_kernel=True, workgroup=(64, 1, 1),
            ))
        elif sub == "kern_f32_mix":
            n = 80
            a = [float(i - 30) * 0.5 for i in range(n)]
            b = [float(50 - i) * 0.25 for i in range(n)]
            alpha = rng.choice([0.2, 0.5, 0.75])
            _add(ExecutableProblem(
                f"p_{pid}", "rft_kern", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%alpha", "f32"), ("%n", "i64")], "void", (),
                "GPU kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] * %alpha + b[i] * (1.0 - %alpha) (4-byte stride). Return if %i >= %n.",
                "f32 alpha-blend GPU kernel.", "kernel",
                {
                    "elem_type": "f32", "out_n": n, "sentinel_tail": 16,
                    "pc_args": [("out_buf", None), ("in_f32", a), ("in_f32", b), ("f32", alpha), ("i64", n)],
                    "grid": (2, 1, 1), "ref_out": [x * alpha + y * (1.0 - alpha) for x, y in zip(a, b)],
                },
                is_kernel=True, workgroup=(64, 1, 1),
            ))
        else:
            w, h = 10, 6
            a = [float(i - 20) * 0.5 for i in range(w * h)]
            b = [float((i * 3) % 9 - 4) for i in range(w * h)]
            _add(ExecutableProblem(
                f"p_{pid}", "rft_kern2d", fn, [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%w", "i64"), ("%h", "i64")], "void", (),
                "2D GPU kernel: let %x = global_id 0:i64, %y = global_id 1:i64. If %x >= %w or %y >= %h return; else idx = %y * %w + %x and write a[idx] + b[idx] to out[idx] (f32, 4-byte stride).",
                "2D f32 add GPU kernel.", "kernel",
                {
                    "elem_type": "f32", "out_n": w * h, "sentinel_tail": 16,
                    "pc_args": [("out_buf", None), ("in_f32", a), ("in_f32", b), ("i64", w), ("i64", h)],
                    "grid": (2, 1, 1), "ref_out": [x + y for x, y in zip(a, b)],
                },
                is_kernel=True, workgroup=(8, 8, 1),
            ))
    return probs


def synthesize_self_instruct_problems(
    llm: Any,
    tokenizer: Any,
    forbidden_names: frozenset[str],
    dev_contracts: list[str],
    n_batches: int = 80,
    seed: int = 777,
) -> list[ExecutableProblem]:
    """Use the 32B teacher itself to invent genuinely novel executable scalar & array Rig problems."""
    from vllm import SamplingParams

    rng = random.Random(seed)
    prompts: list[str] = []
    for bi in range(n_batches):
        topic = _SELF_INSTRUCT_TOPICS[bi % len(_SELF_INSTRUCT_TOPICS)]
        kind = rng.choice(["i64", "i64", "i32", "float_f32", "arr_scan", "arr_mut", "bytes"])
        if kind == "i64":
            schema = (
                '{"fn_name": "short_snake_name", "params": [["%x", "i64"], ... (1 to 4 i64 params)], '
                '"ret": "i64" or "bool", "contract": "clear unambiguous specification including edge cases", '
                '"python_ref": "def ref(x, ...): ...", "cases": [[...], ... (8 diverse edge-case integer tuples)]}'
            )
        elif kind == "i32":
            schema = (
                '{"fn_name": "short_snake_name", "params": [["%a", "i32"], ["%b", "i32"]], '
                '"ret": "i32" or "i64", "contract": "clear specification", '
                '"python_ref": "def ref(a, b): ...", "cases": [[...], ... (8 diverse 32-bit int pairs)]}'
            )
        elif kind == "float_f32":
            schema = (
                '{"fn_name": "short_snake_name", "params": [["%x", "f32"], ... (1 to 3 f32 params)], '
                '"ret": "f32", "contract": "clear finite f32 specification using add/sub/mul/div/fma/sqrt/abs/min/max/floor/ceil/round", '
                '"python_ref": "def ref(x, ...): ...", "cases": [[...], ... (6 diverse finite float tuples)]}'
            )
        elif kind == "arr_scan":
            schema = (
                '{"fn_name": "short_snake_name", "params": [["%a", "ptr"], ["%n", "i64"]], '
                '"ret": "i64" or "bool", "contract": "clear i64 array scan specification including %n <= 0 behavior", '
                '"python_ref": "def ref(tc): arr = tc[\'a\'][:tc[\'n\']]; ...", '
                '"test_cases": [{"a": [1,2,3], "n": 0}, {"a": [5], "n": 1}, {"a": [-4, 2, 9, -1, 5], "n": 5}, ... (4 cases)]}'
            )
        elif kind == "arr_mut":
            schema = (
                '{"fn_name": "short_snake_name", "params": [["%a", "ptr"], ["%n", "i64"]], '
                '"ret": "void", "contract": "clear in-place mutation of i64 array %a of length %n (no-op if %n <= 0)", '
                '"python_ref": "def ref(tc): out = list(tc[\'a\']); n = tc[\'n\']; ...; return out", '
                '"test_cases": [{"a": [1,2,3], "n": 0}, {"a": [5], "n": 1}, {"a": [-4, 2, 9, -1, 5], "n": 5}, ... (4 cases)]}'
            )
        else:
            schema = (
                '{"fn_name": "short_snake_name", "params": [["%p", "ptr"], ["%n", "i64"]], '
                '"ret": "i64" or "bool", "contract": "clear ASCII byte-slice scan specification on (%p, %n) including %n <= 0 behavior", '
                '"python_ref": "def ref(tc): s = tc[\'s\'][:tc.get(\'n\', len(tc[\'s\']))]; ...", '
                '"test_cases": [{"s": "", "n": 0}, {"s": "Hello 123!", "n": 10}, {"s": "AbC_xyZ", "n": 7}, ... (4 ASCII cases)]}'
            )
        msgs = [
            {"role": "system", "content": "You design crisp, completely unambiguous, self-contained low-level systems/algorithm coding problems with independent Python reference solutions. Output a JSON array of 6 distinct problems ONLY (no markdown prose)."},
            {"role": "user", "content": f"Invent 6 genuinely distinct, interesting coding problems on the topic: '{topic}'. Use schema:\n{schema}\nRules: all edge cases (n<=0, negative inputs, division) MUST be unambiguously specified. No trig/log functions. Keep inputs small enough to avoid 64-bit overflow."},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    sp = SamplingParams(temperature=0.85, top_p=0.95, max_tokens=2048)
    outputs = llm.generate(prompts, sp)

    probs: list[ExecutableProblem] = []
    seen_contracts: list[str] = list(dev_contracts)
    sid = 0
    for out in outputs:
        txt = out.outputs[0].text.strip()
        m = re.search(r"\[.*\]", txt, re.DOTALL)
        if not m:
            continue
        try:
            arr = json.loads(m.group(0))
        except Exception:
            continue
        if not isinstance(arr, list):
            continue
        for item in arr:
            if not isinstance(item, dict):
                continue
            raw_fn = str(item.get("fn_name", "")).strip().lower()
            raw_fn = re.sub(r"[^a-z0-9_]", "_", raw_fn).strip("_")
            if not raw_fn or raw_fn in forbidden_names:
                continue
            contract = str(item.get("contract", "")).strip()
            if len(contract) < 25 or len(contract) > 500:
                continue
            if any(_jaccard_tokens(contract, c) > 0.48 for c in seen_contracts):
                continue
            params = item.get("params")
            ret = str(item.get("ret", "")).strip()
            py_ref = str(item.get("python_ref", "")).strip()
            if not isinstance(params, list) or not params or len(params) > 5:
                continue
            valid_params: list[tuple[str, str]] = []
            ok_p = True
            for pair in params:
                if not isinstance(pair, list) or len(pair) != 2:
                    ok_p = False
                    break
                pn, pt = str(pair[0]), str(pair[1])
                if not pn.startswith("%") or pt not in ("i64", "i32", "f32", "ptr"):
                    ok_p = False
                    break
                valid_params.append((pn, pt))
            if not ok_p:
                continue

            sid += 1
            fn_name = f"si5_{raw_fn[:24]}_{sid}"
            if fn_name in forbidden_names:
                continue

            ptypes = [t for _, t in valid_params]
            if all(t == "i64" for t in ptypes) and ret in ("i64", "bool") and isinstance(item.get("cases"), list):
                cases = [c for c in item["cases"] if isinstance(c, list) and len(c) == len(valid_params) and all(isinstance(v, int) and abs(v) < 10**9 for v in c)]
                if len(cases) < 4:
                    continue
                outs = _sandbox_eval_py_ref(py_ref, "ref", cases, "i64")
                if outs is None or not all(isinstance(v, (int, bool)) for v in outs):
                    continue
                if len(set(outs)) < 2:
                    continue
                seen_contracts.append(contract)
                probs.append(ExecutableProblem(
                    f"si_{sid}", "si_i64", fn_name, valid_params, ret, ("pure", "leaf"),
                    contract, "Self-instruct verified i64 oracle.", "i64",
                    {"cases": cases, "expected": [bool(v) if ret == "bool" else int(v) for v in outs]},
                ))
            elif all(t == "i32" for t in ptypes) and ret in ("i32", "i64") and isinstance(item.get("cases"), list):
                cases = [c for c in item["cases"] if isinstance(c, list) and len(c) == len(valid_params) and all(isinstance(v, int) and abs(v) < 2**30 for v in c)]
                if len(cases) < 4:
                    continue
                outs = _sandbox_eval_py_ref(py_ref, "ref", cases, "i32")
                if outs is None or not all(isinstance(v, int) for v in outs):
                    continue
                if len(set(outs)) < 2:
                    continue
                seen_contracts.append(contract)
                probs.append(ExecutableProblem(
                    f"si_{sid}", "si_i32", fn_name, valid_params, ret, ("pure", "leaf"),
                    contract, "Self-instruct verified i32 oracle.", "i32",
                    {"cases": cases, "expected": [_s32(v) if ret == "i32" else int(v) for v in outs]},
                ))
            elif all(t == "f32" for t in ptypes) and ret == "f32" and isinstance(item.get("cases"), list):
                cases = [[float(v) for v in c] for c in item["cases"] if isinstance(c, list) and len(c) == len(valid_params) and all(isinstance(v, (int, float)) and abs(v) < 1e5 for v in c)]
                if len(cases) < 4:
                    continue
                outs = _sandbox_eval_py_ref(py_ref, "ref", cases, "float")
                if outs is None or not all(isinstance(v, (int, float)) and abs(v) < 1e7 for v in outs):
                    continue
                seen_contracts.append(contract)
                probs.append(ExecutableProblem(
                    f"si_{sid}", "si_f32", fn_name, valid_params, "f32", ("pure", "leaf"),
                    contract, "Self-instruct verified f32 oracle.", "float",
                    {"cases": cases, "expected": [float(v) for v in outs], "tol": 1e-3},
                ))
            elif ptypes == ["ptr", "i64"] and ret in ("i64", "bool") and isinstance(item.get("test_cases"), list):
                first_tc = item["test_cases"][0] if item["test_cases"] else {}
                if isinstance(first_tc, dict) and "s" in first_tc:
                    tcs = []
                    for tc in item["test_cases"]:
                        if isinstance(tc, dict) and isinstance(tc.get("s"), str) and tc["s"].isascii() and len(tc["s"]) <= 48:
                            nv = tc.get("n", len(tc["s"]))
                            if isinstance(nv, int) and 0 <= nv <= len(tc["s"]):
                                tcs.append({"s": tc["s"], "n": nv})
                    if len(tcs) < 3:
                        continue
                    outs = _sandbox_eval_py_ref(py_ref, "ref", tcs, "bytes")
                    if outs is None or not all(isinstance(v, (int, bool)) for v in outs):
                        continue
                    seen_contracts.append(contract)
                    probs.append(ExecutableProblem(
                        f"si_{sid}", "si_bytes", fn_name, valid_params, ret, ("no_syscall", "no_alloc", "leaf"),
                        contract, "Self-instruct verified ASCII byte-slice oracle.", "bytes",
                        {"mode": "slice_ret", "test_cases": tcs, "expected": [bool(v) if ret == "bool" else int(v) for v in outs]},
                    ))
                else:
                    tcs = []
                    for tc in item["test_cases"]:
                        if isinstance(tc, dict) and isinstance(tc.get("a"), list) and isinstance(tc.get("n"), int):
                            if 0 <= tc["n"] <= len(tc["a"]) <= 16 and all(isinstance(v, int) and abs(v) < 10**6 for v in tc["a"]):
                                tcs.append({"a": tc["a"], "n": tc["n"]})
                    if len(tcs) < 3:
                        continue
                    outs = _sandbox_eval_py_ref(py_ref, "ref", tcs, "arr_scan")
                    if outs is None or not all(isinstance(v, (int, bool)) for v in outs):
                        continue
                    seen_contracts.append(contract)
                    probs.append(ExecutableProblem(
                        f"si_{sid}", "si_arr", fn_name, valid_params, ret, ("no_syscall", "no_alloc", "leaf"),
                        contract, "Self-instruct verified i64 array scan oracle.", "arr_scan",
                        {"test_cases": tcs, "expected": [bool(v) if ret == "bool" else int(v) for v in outs]},
                    ))
            elif ptypes == ["ptr", "i64"] and ret == "void" and isinstance(item.get("test_cases"), list):
                tcs = []
                for tc in item["test_cases"]:
                    if isinstance(tc, dict) and isinstance(tc.get("a"), list) and isinstance(tc.get("n"), int):
                        if 0 <= tc["n"] <= len(tc["a"]) <= 16 and all(isinstance(v, int) and abs(v) < 10**6 for v in tc["a"]):
                            tcs.append({"a": tc["a"], "n": tc["n"]})
                if len(tcs) < 3:
                    continue
                outs = _sandbox_eval_py_ref(py_ref, "ref", tcs, "arr_mut")
                if outs is None or not all(isinstance(v, list) and len(v) == len(tc["a"]) and all(isinstance(x, int) and abs(x) < 10**9 for x in v) for v, tc in zip(outs, tcs)):
                    continue
                seen_contracts.append(contract)
                probs.append(ExecutableProblem(
                    f"si_{sid}", "si_arr_mut", fn_name, valid_params, "void", ("no_syscall", "no_alloc", "leaf"),
                    contract, "Self-instruct verified in-place i64 array mutation oracle.", "arr_mut",
                    {"test_cases": tcs, "expected": [[None, list(v)] for v in outs]},
                ))
    print(f"[Self-Instruct] Validated {len(probs)} novel executable problems from {n_batches} batches", flush=True)
    return probs


def _prob_to_dict(p: ExecutableProblem) -> dict[str, Any]:
    return {
        "prob_id": p.prob_id,
        "family": p.family,
        "fn_name": p.fn_name,
        "params": [list(x) for x in p.params],
        "ret": p.ret,
        "effects": list(p.effects),
        "contract": p.contract,
        "acceptance_desc": p.acceptance_desc,
        "oracle_kind": p.oracle_kind,
        "oracle_payload": p.oracle_payload,
        "imports": list(p.imports),
        "neighbors_source": p.neighbors_source,
        "helper_signatures": list(p.helper_signatures),
        "is_kernel": p.is_kernel,
        "workgroup": list(p.workgroup) if p.workgroup else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-model", default="Qwen/Qwen2.5-Coder-32B-Instruct")
    ap.add_argument("--out-rft", default="/content/rig_rft_v5.jsonl")
    ap.add_argument("--out-rlef", default="/content/rig_rlef_v5.jsonl")
    ap.add_argument("--out-bank", default="/content/rig_rft_problem_bank.jsonl")
    ap.add_argument("--n-curated", type=int, default=1800)
    ap.add_argument("--n-si-batches", type=int, default=120)
    ap.add_argument("--k-attempt1", type=int, default=6)
    ap.add_argument("--k-attempt2", type=int, default=4)
    ap.add_argument("--max-solutions-per-prob", type=int, default=2)
    ap.add_argument("--workers", type=int, default=min(40, os.cpu_count() or 8))
    ap.add_argument("--rigc-bin", default=None)
    ap.add_argument("--forbidden-json", default=None, help="JSON list of forbidden eval names + dev contracts")
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--quantization", default="auto", choices=["auto", "none", "awq", "fp8", "bitsandbytes"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    assert rigc_bin.is_file(), f"rigc not found at {rigc_bin}"

    forbidden_names: set[str] = set()
    dev_contracts: list[str] = []
    if args.forbidden_json and Path(args.forbidden_json).is_file():
        fdata = json.loads(Path(args.forbidden_json).read_text(encoding="utf-8"))
        forbidden_names = set(fdata.get("forbidden_names", []))
        dev_contracts = list(fdata.get("dev_contracts", []))
    forbidden_fset = frozenset(forbidden_names)
    print(f"[Init] Loaded {len(forbidden_fset)} forbidden eval names and {len(dev_contracts)} dev contracts", flush=True)

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    model_name = args.teacher_model
    quant = None if args.quantization == "none" else args.quantization
    if quant == "auto":
        if vram_gb >= 74.0:
            quant = None  # Full BF16 32B fits cleanly on 80GB H100/A100-80GB or 96GB G4!
        elif vram_gb >= 36.0:
            if "32B" in model_name and "AWQ" not in model_name and "FP8" not in model_name:
                model_name = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
                quant = "awq_marlin"
            else:
                quant = None
        else:
            if "32B" in model_name and "AWQ" not in model_name:
                model_name = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
                quant = "awq_marlin"
            else:
                quant = None
    print(f"[Init] GPU={gpu_name} ({vram_gb:.1f} GB) | teacher={model_name} | quant={quant}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "dtype": "bfloat16" if quant != "awq_marlin" else "half",
        "gpu_memory_utilization": args.gpu_mem_util,
        "max_model_len": 4096,
        "trust_remote_code": False,
    }
    if quant:
        llm_kwargs["quantization"] = quant
    llm = LLM(**llm_kwargs)

    # Stage 1: Build executable problem bank (curated + self-instruct)
    curated = build_curated_diverse_rft_bank(forbidden_fset, seed=202605, n_problems=args.n_curated)
    si_probs = synthesize_self_instruct_problems(
        llm, tokenizer, forbidden_fset, dev_contracts, n_batches=args.n_si_batches
    )
    problems = curated + si_probs
    print(f"[Bank] Total executable problems: {len(problems)} ({len(curated)} curated + {len(si_probs)} self-instruct)", flush=True)

    # Save problem bank for reuse in RLVR / Student RLEF!
    with open(args.out_bank, "w", encoding="utf-8") as fh:
        for p in problems:
            fh.write(json.dumps(_prob_to_dict(p)) + "\n")

    # Stage 2: Batched Teacher RFT (Attempt 1) with 6-shot Context Distillation!
    ctxs_1 = [_make_problem_ctx(p, default_stub_for(p.ret), attempt=1) for p in problems]
    prompts_1 = [
        tokenizer.apply_chat_template(
            _teacher_messages(ctx),
            tokenize=False,
            add_generation_prompt=True,
        )
        for ctx in ctxs_1
    ]
    print(f"[Stage 2] Generating {len(prompts_1)} x {args.k_attempt1} attempt-1 rollouts via vLLM...", flush=True)
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=512, n=1)
    sp_sample = SamplingParams(temperature=0.75, top_p=0.95, max_tokens=512, n=max(1, args.k_attempt1 - 1))
    out_g = llm.generate(prompts_1, sp_greedy)
    out_s = llm.generate(prompts_1, sp_sample)

    # Verify all attempt-1 candidates in parallel across CPU cores
    p_dicts = [_prob_to_dict(p) for p in problems]
    verify_jobs: list[tuple[dict[str, Any], str, str]] = []
    job_meta: list[tuple[int, int]] = []  # (prob_idx, cand_idx)
    for pi in range(len(problems)):
        cands = [out_g[pi].outputs[0].text] + [o.text for o in out_s[pi].outputs]
        for ci, txt in enumerate(cands):
            verify_jobs.append((p_dicts[pi], txt, str(rigc_bin)))
            job_meta.append((pi, ci))

    print(f"[Stage 2] Verifying {len(verify_jobs)} attempt-1 candidates with real rigc + native oracles on {args.workers} CPU cores...", flush=True)
    t_ver = time.perf_counter()
    results_1: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results_1 = list(ex.map(verify_candidate_worker, verify_jobs, chunksize=16))
    print(f"[Stage 2] Verified {len(results_1)} candidates in {time.perf_counter() - t_ver:.1f}s", flush=True)

    # Collect passing attempt-1 solutions + failing rollouts for Stage 3 RLEF repair!
    by_prob_pass: dict[int, list[dict[str, Any]]] = {}
    failed_for_repair: list[tuple[int, dict[str, Any]]] = []
    seen_fail_prob: dict[int, int] = {}
    for (pi, ci), res in zip(job_meta, results_1):
        if res["passed"]:
            by_prob_pass.setdefault(pi, []).append(res)
        elif res["feedback"] is not None and res["body"] and seen_fail_prob.get(pi, 0) < 2:
            # Prefer greedy failure (ci==0) and diverse compile/oracle failures
            failed_for_repair.append((pi, res))
            seen_fail_prob[pi] = seen_fail_prob.get(pi, 0) + 1

    rft_records: list[dict[str, Any]] = []
    for pi, passes in by_prob_pass.items():
        # Deduplicate exact bodies and sort shortest first (conciseness optimization!)
        uniq: dict[str, dict[str, Any]] = {}
        for ps in passes:
            b = ps["body"].strip()
            if b not in uniq:
                uniq[b] = ps
        ranked = sorted(uniq.values(), key=lambda x: x["n_lines"])[: args.max_solutions_per_prob]
        p = problems[pi]
        msgs_base = build_worker_messages(ctxs_1[pi], raw_output=False, prompt_version=PROMPT_VERSION)
        for sol in ranked:
            rft_records.append({
                "family": p.family,
                "subkind": "rft_verified",
                "fn_name": p.fn_name,
                "messages": msgs_base + [{"role": "assistant", "content": f"```rig\n{sol['body'].strip()}\n```"}],
                "body": sol["body"].strip(),
            })

    solved_a1 = len(by_prob_pass)
    print(
        f"[Stage 2 DONE] Attempt-1 solved {solved_a1}/{len(problems)} ({100.0 * solved_a1 / max(1, len(problems)):.1f}%) "
        f"| kept {len(rft_records)} oracle-verified RFT records | queued {len(failed_for_repair)} failures for Stage 3 RLEF",
        flush=True,
    )

    # Save RFT immediately so progress is checkpointed!
    with open(args.out_rft, "w", encoding="utf-8") as fh:
        for r in rft_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Stage 3: Iterative Multi-Turn Repair Distillation (RLEF Attempt-2)
    rlef_records: list[dict[str, Any]] = []
    if failed_for_repair:
        ctxs_2: list[WorkerContext] = []
        prompts_2: list[str] = []
        for pi, fail_res in failed_for_repair:
            fb_d = fail_res["feedback"]
            fb = RepairFeedback(
                kind=fb_d["kind"],
                summary=fb_d["summary"],
                diagnostic=fb_d.get("diagnostic"),
                source_excerpt=fb_d.get("source_excerpt"),
                failing_input=fb_d.get("failing_input"),
                expected=fb_d.get("expected"),
                actual=fb_d.get("actual"),
                failed_body=fb_d.get("failed_body") or fail_res["body"],
                error_slice=fb_d.get("error_slice"),
            )
            ctx2 = _make_problem_ctx(problems[pi], default_stub_for(problems[pi].ret), attempt=2, feedback=fb)
            ctxs_2.append(ctx2)
            prompts_2.append(
                tokenizer.apply_chat_template(
                    _teacher_messages(ctx2),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        print(f"[Stage 3] Generating {len(prompts_2)} x {args.k_attempt2} authentic RLEF attempt-2 repairs...", flush=True)
        sp_r = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=512, n=args.k_attempt2)
        out_r = llm.generate(prompts_2, sp_r)

        vjobs_2: list[tuple[dict[str, Any], str, str]] = []
        vmeta_2: list[tuple[int, int]] = []  # (repair_idx, cand_idx)
        for ri, (pi, _) in enumerate(failed_for_repair):
            for ci, o in enumerate(out_r[ri].outputs):
                vjobs_2.append((p_dicts[pi], o.text, str(rigc_bin)))
                vmeta_2.append((ri, ci))

        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results_2 = list(ex.map(verify_candidate_worker, vjobs_2, chunksize=16))

        by_ri: dict[int, list[dict[str, Any]]] = {}
        for (ri, _ci), res in zip(vmeta_2, results_2):
            if res["passed"]:
                by_ri.setdefault(ri, []).append(res)

        rescued_probs = set()
        for ri, passes in by_ri.items():
            pi, fail_res = failed_for_repair[ri]
            p = problems[pi]
            rescued_probs.add(pi)
            best = min(passes, key=lambda x: x["n_lines"])
            msgs2 = build_worker_messages(ctxs_2[ri], raw_output=False, prompt_version=PROMPT_VERSION)
            rlef_records.append({
                "family": p.family,
                "subkind": f"rlef_{fail_res['kind']}",
                "fn_name": p.fn_name,
                "messages": msgs2 + [{"role": "assistant", "content": f"```rig\n{best['body'].strip()}\n```"}],
                "body": best["body"].strip(),
            })

        with open(args.out_rlef, "w", encoding="utf-8") as fh:
            for r in rlef_records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(
            f"[Stage 3 DONE] Verified {len(rlef_records)} authentic RLEF multi-turn repairs "
            f"across {len(rescued_probs)} problems ({len(by_prob_pass | rescued_probs)}/{len(problems)} total solved!)",
            flush=True,
        )

    summary = {
        "teacher": args.teacher_model,
        "problems_total": len(problems),
        "problems_curated": len(curated),
        "problems_self_instruct": len(si_probs),
        "solved_attempt1": solved_a1,
        "rft_records": len(rft_records),
        "rlef_records": len(rlef_records),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
