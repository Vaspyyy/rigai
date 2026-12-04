#!/usr/bin/env python3
"""Colab A100 Open-Weight Constrained Teacher Distillation for v7.3 (32B / 14B -> Student SFT).

Generates verified single-turn gold bodies AND dual multi-turn repair records
(`full_repair` + round-trip-verified surgical `rigpatch`) from an open-weight
HuggingFace teacher (`Qwen/Qwen2.5-Coder-32B-Instruct` or `14B-Instruct`) running
under `RigConstrainedLogitsProcessor(mode="opcode_type_ssa")` + `FenceCloseStoppingCriteria`.

Scientific Invariants:
1. STRICT TRAIN-ONLY ISOLATION (zero eval leakage):
   Refuses ANY task with `split != "train"`, ANY `fn_name` starting with `riginfer_`
   (case-insensitive) or in `FORBIDDEN_EVAL_NAMES_V3` / `FORBIDDEN_EVAL_NAMES_V4`,
   or ANY `family` in the 7 held-out validation families on bank ingestion,
   `--student-failures-jsonl` ingestion, AND right before writing every SFT row.
2. TEACHER-ONLY CONTEXT DISTILLATION:
   Rich Wave-2 (and optional `--wave3-ops`) Rig syntax examples are appended ONLY to
   the teacher's system prompt and strictly stripped from all emitted student SFT
   records (which always use `_SYSTEM_PROMPT_V3_COMPACT`).
3. ANTI-COPY-ANCHORING:
   Rejects any Turn-2 repair whose fixed body is identical or alpha-equivalent
   (`bodies_alpha_equivalent`) to its failing parent body.
4. DUAL TURN-2 SYNTHESIS:
   Teacher generates full Rig bodies under `opcode_type_ssa` constrained decoding.
   Every verified `(failed_body, fixed_body)` pair emits BOTH:
     (a) `full_repair`: concise progressive diagnostic + failing body -> ```rig```
     (b) `localized_patch`: numbered failing body + `LOCALIZED_PATCH_INSTRUCTIONS` ->
         ```rigpatch``` synthesized deterministically via `extract_minimal_patch_hunks`
         ONLY when `apply_localized_patch` round-trips losslessly (or passes
         `rigc --stack-guard` + oracle).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ablate_v73_iterative import (  # noqa: E402
    build_base_user_prompt,
    evaluate_task_candidate,
    render_header,
    render_module,
)
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, FORBIDDEN_EVAL_NAMES_V4  # noqa: E402
from rigai.hf_constrained import (  # noqa: E402
    FenceCloseStoppingCriteria,
    RigConstrainedLogitsProcessor,
    build_vocab_index_from_hf_tokenizer,
)
from rigai.ir_profiler import profile_rig_body  # noqa: E402
from rigai.iterative_engineer import (  # noqa: E402
    BudgetCap,
    CandidateNode,
    OracleCaseFailure,
    OracleSummary,
    PerfSummary,
    build_progressive_feedback,
)
from rigai.kernel_curriculum import guard_curriculum_fn_name  # noqa: E402
from rigai.kernel_curriculum_v71 import (  # noqa: E402
    TRAIN_FAMILIES,
    VAL_FAMILIES,
    generate_v71_specs,
    resolve_rigc_bin,
)
from rigai.opt_pair_curriculum_v72 import generate_v72_opt_pairs  # noqa: E402
from rigai.protocol import TokenUsage  # noqa: E402
from rigai.rig_source import sha256_text  # noqa: E402
from rigai.rsi_ladder import _alpha_normalize_rig_body  # noqa: E402
from rigai.ssa_patch import (  # noqa: E402
    LOCALIZED_PATCH_INSTRUCTIONS,
    apply_localized_patch,
    extract_minimal_patch_hunks,
    format_numbered_rig_body,
)
from rigai.v73_trajectory_dataset import _assert_not_eval  # noqa: E402
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT, parse_worker_text  # noqa: E402

# ---------------------------------------------------------------------------
# Strict Eval-Leakage Isolation Constants & Guards
# ---------------------------------------------------------------------------

HELD_OUT_VAL_FAMILIES: frozenset[str] = frozenset(
    {
        "mat_fused2_gemv",
        "norm_logsumexp",
        "scan_top2",
        "scan_mask_compact",
        "gpu_tile_head_reduce",
        "opt_val_hoist_nib_unpack",
        "opt_val_avx2_scale_relu",
    }
)

# Verify our hard-coded set stays a superset of v7.1 VAL_FAMILIES
assert VAL_FAMILIES.issubset(HELD_OUT_VAL_FAMILIES), (
    f"VAL_FAMILIES drift detected: {sorted(VAL_FAMILIES - HELD_OUT_VAL_FAMILIES)}"
)

_TEACHER_WAVE2_SENTINEL = "--- TEACHER REFERENCE EXAMPLES (Wave-2 Rig ISA; teacher-only) ---"
_TEACHER_WAVE3_SENTINEL = "--- WAVE-3 ISA EXTENSIONS (teacher-only) ---"

_TEACHER_WAVE2_ADDENDUM = f"""

{_TEACHER_WAVE2_SENTINEL}
Follow exact Wave-2 Rig typed-SSA syntax & dominance rules (NO comments, NO `fn` header, NO outer braces, start directly with `entry:` inside one ```rig ... ``` block).

Wave-2 Native Ops (USE these cleanly):
- Element addressing: `elem_ptr.{{i32,f32,i64,f64,ptr,f32x4,i32x4,f32x8,i32x8}} %base, %idx` (replaces manual stride mul + `ptradd.ptr`).
- Integer min/max/clamp/abs: `min.i64`, `max.i64`, `umin.i64`, `umax.i64`, `clamp.i64 %x, %lo, %hi`, `uclamp.i64`, `abs.i64` (and `.i32` variants); float `clamp.f32`, `clamp.f64`.
- Negate/Not: use `sub.i64 0:i64, %x` / `sub.f32 0.0:f32, %x` and `xor.bool %b, 1:bool`.
- FP16 storage (NO `f16` or `f16x4` value type!): `load16.f32 %p` / `store16.f32 %p, %v` (2 bytes) and `load16.f32x4 %p` / `store16.f32x4 %p, %v4` (8 bytes).

Example 1 (Wave-2 `elem_ptr.i64`, `min.i64`, `max.i64`, `clamp.i64`, `abs.i64`):
```rig
entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %acc: i64):
  %p: ptr = elem_ptr.i64 %arr, %i
  %v: i64 = load.i64 %p
  %av: i64 = abs.i64 %v
  %c: i64 = clamp.i64 %av, 0:i64, %hi
  %acc2: i64 = max.i64 %acc, %c
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %acc2), done(%acc2)
done(%r: i64):
  ret %r
```

Example 2 (AVX2 `f32x8` vectorized loop with scalar tail):
```rig
entry:
  %sv: f32x8 = splat.f32x8 %scale
  %bv: f32x8 = splat.f32x8 %bias
  %n8: i64 = and.i64 %n, -8:i64
  br vloop(0:i64)
vloop(%i: i64):
  %vmore: bool = lt.i64 %i, %n8
  br %vmore, vbody, tail(%i)
vbody:
  %px: ptr = elem_ptr.f32 %x, %i
  %pd: ptr = elem_ptr.f32 %dst, %i
  %vx: f32x8 = loadu.f32x8 %px
  %vy: f32x8 = fma.f32x8 %vx, %sv, %bv
  storeu.f32x8 %pd, %vy
  %i2: i64 = add.i64 %i, 8:i64
  br vloop(%i2)
tail(%ti: i64):
  %tmore: bool = lt.i64 %ti, %n
  br %tmore, tbody, done
tbody:
  %tpx: ptr = elem_ptr.f32 %x, %ti
  %tpd: ptr = elem_ptr.f32 %dst, %ti
  %tv: f32 = load.f32 %tpx
  %tr: f32 = fma.f32 %tv, %scale, %bias
  store.f32 %tpd, %tr
  %ti2: i64 = add.i64 %ti, 1:i64
  br tail(%ti2)
done:
  ret
```

Example 3 (Q4 nibble unpacking: AVX2 `i32x8` shift-vector + FP16 scale `load16.f32`):
```rig
entry:
  %sh_p: ptr = alloca 32:i64
  store32.i64 %sh_p, 0:i64
  %s1: ptr = ptradd.ptr %sh_p, 4:i64
  store32.i64 %s1, 4:i64
  %s2: ptr = ptradd.ptr %sh_p, 8:i64
  store32.i64 %s2, 8:i64
  %s3: ptr = ptradd.ptr %sh_p, 12:i64
  store32.i64 %s3, 12:i64
  %s4: ptr = ptradd.ptr %sh_p, 16:i64
  store32.i64 %s4, 16:i64
  %s5: ptr = ptradd.ptr %sh_p, 20:i64
  store32.i64 %s5, 20:i64
  %s6: ptr = ptradd.ptr %sh_p, 24:i64
  store32.i64 %s6, 24:i64
  %s7: ptr = ptradd.ptr %sh_p, 28:i64
  store32.i64 %s7, 28:i64
  %shifts: i32x8 = loadu.i32x8 %sh_p
  %m15: i32x8 = splat.i32x8 15:i64
  %czp: i32x8 = splat.i32x8 8:i64
  %word: i64 = load32.i64 %w
  %sc: f32 = load16.f32 %scales
  %vsc: f32x8 = splat.f32x8 %sc
  %wv: i32x8 = splat.i32x8 %word
  %shv: i32x8 = shr.i32x8 %wv, %shifts
  %nib: i32x8 = and.i32x8 %shv, %m15
  %qv: i32x8 = sub.i32x8 %nib, %czp
  %qf: f32x8 = sitofp.f32x8 %qv
  %deq: f32x8 = mul.f32x8 %qf, %vsc
  storeu.f32x8 %out, %deq
  ret
```

Example 4 (FP16 vector storage `load16.f32x4` / `store16.f32x4` + Vulkan `kernel fn` subgroup & LDS reduction):
```rig
entry:
  %gid: i64 = global_id 0:i64
  %lane: i32 = sg_lane
  %sg: i32 = sg_id
  %oob: bool = ge.i64 %gid, %n4
  br %oob, zero_lane, load_lane
zero_lane:
  br red(0.0:f32)
load_lane:
  %off: i64 = shl.i64 %gid, 3:i64
  %sp: ptr = ptradd.ptr %src_f16, %off
  %v: f32x4 = load16.f32x4 %sp
  %op: ptr = ptradd.ptr %dst_f16, %off
  store16.f32x4 %op, %v
  %ones: f32x4 = splat.f32x4 1.0:f32
  %lsum: f32 = dot4.f32 %v, %ones
  br red(%lsum)
red(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %lane, 0:i32
  br %is0, wr_lds, sync
wr_lds:
  %slot: i32 = shl.i32 %sg, 2:i32
  lds_store.f32 %slot, %sgs
  br sync
sync:
  barrier
  %g0: bool = eq.i64 %gid, 0:i64
  br %g0, wr_out, done
wr_out:
  %t0: f32 = lds_load.f32 0:i32
  store.f32 %out, %t0
  br done
done:
  ret
```
Remember: in `kernel fn`, scalar float constants arrive as `i64` raw bits and are recovered with `%c: f32 = bitcast.f32 %c_bits`. Every block must end with `br` or `ret`. Output ONLY one ```rig ... ``` block starting at `entry:`."""

_TEACHER_WAVE3_ADDENDUM = f"""

{_TEACHER_WAVE3_SENTINEL}
Wave-3 SIMD & sub-byte intrinsics (prefer these when targeting Wave-3 `rigc`):
- Horizontal vector sum (`hsum.{{f32x8,f32x4,i32x8,i32x4}}`):
  `%s8: f32 = hsum.f32x8 %v8`  |  `%s4: f32 = hsum.f32x4 %v4`  |  `%si8: i32 = hsum.i32x8 %iv8`  |  `%si4: i32 = hsum.i32x4 %iv4`
- Hardware Q4 nibble unpack (`unpack_u4.i32x8`, `unpack_u4_lo.i32x4`, `unpack_u4_hi.i32x4`; operand `%word32` MUST be `i32`, e.g. `load.i32 %p` or `trunc.i32 %w64`):
  `%q8: i32x8 = unpack_u4.i32x8 %word32`  (8 unsigned 4-bit nibbles `[w&15, (w>>4)&15, ..., (w>>28)&15]` -> `i32x8`)
  `%qlo: i32x4 = unpack_u4_lo.i32x4 %word32`  |  `%qhi: i32x4 = unpack_u4_hi.i32x4 %word32`  (low/high 4 nibbles; CPU + SPIR-V GPU)
- Zero-extending 8-byte load (`load_u8x8.i32x8`):
  `%u8v: i32x8 = load_u8x8.i32x8 %byte_ptr`
- 8-wide IEEE binary16 storage (`load16.f32x8` / `store16.f32x8`, 16-byte memory span):
  `%h8: f32x8 = load16.f32x8 %fp16_ptr`  |  `store16.f32x8 %fp16_ptr, %v8`"""


def build_teacher_system_prompt(*, wave3_ops: bool = False) -> str:
    """Return teacher-only system prompt with Wave-2 (and optional Wave-3) syntax examples."""
    prompt = _SYSTEM_PROMPT_V3_COMPACT + _TEACHER_WAVE2_ADDENDUM
    if wave3_ops:
        prompt += _TEACHER_WAVE3_ADDENDUM
    return prompt


def bodies_alpha_equivalent(
    body_a: str,
    body_b: str,
    fn_params: Sequence[tuple[str, str]] = (),
) -> bool:
    """Return True if two Rig bodies are identical or alpha-equivalent up to SSA/label renaming."""
    ca = (body_a or "").strip()
    cb = (body_b or "").strip()
    if ca == cb:
        return True
    if not ca or not cb:
        return False
    return _alpha_normalize_rig_body(ca, fn_params) == _alpha_normalize_rig_body(cb, fn_params)


def assert_strict_train_only(rec: Mapping[str, Any], *, context: str = "record") -> None:
    """Hard train-only isolation guard; raises `ValueError('EVAL LEAKAGE BLOCKED: ...')` on any violation."""
    rec_id = rec.get("prob_id") or rec.get("task_id") or "<unknown>"

    if rec.get("eval_contaminated_do_not_train"):
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {context} {rec_id} marked eval_contaminated_do_not_train")

    split = str(rec.get("split", "")).strip().lower()
    if split != "train":
        raise ValueError(
            f"EVAL LEAKAGE BLOCKED: {context} {rec_id} has split={rec.get('split')!r} (must be 'train')"
        )

    family = str(rec.get("family", "")).strip()
    if family in HELD_OUT_VAL_FAMILIES:
        raise ValueError(
            f"EVAL LEAKAGE BLOCKED: {context} {rec_id} family={family!r} is in held-out val families"
        )

    fn_name = str(rec.get("fn_name", "")).strip()
    if not fn_name:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {context} {rec_id} missing fn_name")

    low = fn_name.lower()
    if low.startswith("riginfer_"):
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {context} fn_name={fn_name!r} has forbidden riginfer_ prefix")
    if low in FORBIDDEN_EVAL_NAMES_V3 or low in FORBIDDEN_EVAL_NAMES_V4:
        raise ValueError(
            f"EVAL LEAKAGE BLOCKED: {context} fn_name={fn_name!r} is in FORBIDDEN_EVAL_NAMES_V3/V4"
        )

    # Also guard prob_id / task_id against eval prefixes or forbidden names
    for id_key in ("prob_id", "task_id"):
        val = str(rec.get(id_key, "") or "").strip().lower()
        if not val:
            continue
        if val.startswith("riginfer_") or val in FORBIDDEN_EVAL_NAMES_V3:
            raise ValueError(f"EVAL LEAKAGE BLOCKED: {context} {id_key}={rec.get(id_key)!r} is forbidden")

    # Reuse repo-standard guards
    try:
        guard_curriculum_fn_name(fn_name)
    except ValueError as exc:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {context} {exc}") from exc

    _assert_not_eval(dict(rec))


def validate_output_sft_row(row: Mapping[str, Any]) -> None:
    """Validate an output student SFT row right before writing to JSONL."""
    assert_strict_train_only(row, context="output_sft_row")
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        raise ValueError(f"Invalid SFT messages structure for {row.get('task_id') or row.get('prob_id')}")
    if msgs[0].get("role") != "system" or msgs[0].get("content") != _SYSTEM_PROMPT_V3_COMPACT:
        raise ValueError("TEACHER LEAKAGE BLOCKED: student system prompt must equal _SYSTEM_PROMPT_V3_COMPACT")
    for m in msgs:
        content = str(m.get("content", ""))
        if _TEACHER_WAVE2_SENTINEL in content or _TEACHER_WAVE3_SENTINEL in content:
            raise ValueError("TEACHER LEAKAGE BLOCKED: teacher addendum detected inside student SFT message")


# ---------------------------------------------------------------------------
# Problem Bank & Student Failure Ingestion
# ---------------------------------------------------------------------------


def load_problem_bank(
    bank_jsonl: Path,
    *,
    families: set[str] | None = None,
    max_problems: int | None = None,
    drop_val_from_bank: bool = False,
) -> list[dict[str, Any]]:
    """Load train-only tasks from a merged v7.1+v7.2 JSONL bank with strict leakage enforcement."""
    if families:
        bad_fams = families & HELD_OUT_VAL_FAMILIES
        if bad_fams:
            raise ValueError(
                f"EVAL LEAKAGE BLOCKED: requested held-out val families {sorted(bad_fams)}"
            )

    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_no, raw_ln in enumerate(bank_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        ln = raw_ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        if drop_val_from_bank:
            # Even with explicit opt-in val-row dropping, NEVER silently accept riginfer_* or forbidden names!
            fn_low = str(rec.get("fn_name", "")).strip().lower()
            if (
                fn_low.startswith("riginfer_")
                or fn_low in FORBIDDEN_EVAL_NAMES_V3
                or fn_low in FORBIDDEN_EVAL_NAMES_V4
                or rec.get("eval_contaminated_do_not_train")
            ):
                assert_strict_train_only(rec, context=f"bank:{bank_jsonl.name}:{line_no}")
            if str(rec.get("split", "")).strip().lower() == "val" or str(rec.get("family", "")).strip() in HELD_OUT_VAL_FAMILIES:
                continue

        assert_strict_train_only(rec, context=f"bank:{bank_jsonl.name}:{line_no}")

        if families and rec.get("family") not in families:
            continue
        pid = str(rec["prob_id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        tasks.append(rec)
        if max_problems is not None and len(tasks) >= max_problems:
            break
    return tasks


def build_fresh_train_bank(
    *,
    seed: int = 20261203,
    v71_per_family: int = 16,
    v72_per_family: int = 10,
    families: set[str] | None = None,
    max_problems: int | None = None,
) -> list[dict[str, Any]]:
    """Build fresh strictly train-only v7.1 + v7.2 tasks directly from in-repo curricula."""
    if families:
        bad_fams = families & HELD_OUT_VAL_FAMILIES
        if bad_fams:
            raise ValueError(
                f"EVAL LEAKAGE BLOCKED: requested held-out val families {sorted(bad_fams)}"
            )

    tasks: list[dict[str, Any]] = []
    if v71_per_family > 0:
        v71_fams = tuple(sorted(TRAIN_FAMILIES & families)) if families else tuple(sorted(TRAIN_FAMILIES))
        if v71_fams:
            for spec in generate_v71_specs(seed=seed, per_family=v71_per_family, families=v71_fams):
                rec = spec.to_rlvr_record()
                assert_strict_train_only(rec, context="build_bank:v71")
                tasks.append(rec)

    if v72_per_family > 0:
        for spec in generate_v72_opt_pairs(per_family=v72_per_family, seed=seed):
            if spec.split != "train" or spec.family in HELD_OUT_VAL_FAMILIES:
                continue
            if families and spec.family not in families:
                continue
            rec = spec.to_rlvr_record()
            assert_strict_train_only(rec, context="build_bank:v72")
            tasks.append(rec)

    if max_problems is not None:
        tasks = tasks[:max_problems]
    return tasks


@dataclass(frozen=True)
class HarvestedFailureParent:
    task_id: str
    fn_name: str
    family: str
    split: str
    failed_body: str
    source_tag: str  # "student_7b" | "teacher_turn1"
    oracle: OracleSummary | None = None
    perf: PerfSummary | None = None


def _oracle_from_dict(d: Mapping[str, Any] | None) -> OracleSummary | None:
    if not isinstance(d, Mapping) or "compile_ok" not in d:
        return None
    ff_raw = d.get("first_failure")
    ff = None
    if isinstance(ff_raw, Mapping) and ff_raw.get("case_id") is not None:
        ff = OracleCaseFailure(
            case_id=str(ff_raw["case_id"]),
            input_desc=str(ff_raw.get("input_desc", "")),
            expected=ff_raw.get("expected"),
            actual=ff_raw.get("actual"),
            abs_err=ff_raw.get("abs_err"),
            ratio=ff_raw.get("ratio"),
        )
    return OracleSummary(
        compile_ok=bool(d["compile_ok"]),
        spirv_ok=d.get("spirv_ok"),
        oracle_ok=bool(d.get("oracle_ok", False)),
        cases_passed=int(d.get("cases_passed", 0)),
        cases_total=int(d.get("cases_total", 0)),
        passing_case_ids=tuple(d.get("passing_case_ids") or ()),
        max_abs_err=d.get("max_abs_err"),
        first_failure=ff,
        compile_error=d.get("compile_error"),
        compile_error_code=d.get("compile_error_code"),
        failing_line=d.get("failing_line"),
        runtime_trace=d.get("runtime_trace"),
        reason=str(d.get("reason", "")),
    )


def _perf_from_dict(d: Mapping[str, Any] | None) -> PerfSummary | None:
    if not isinstance(d, Mapping) or "measured" not in d:
        return None
    return PerfSummary(
        measured=bool(d.get("measured", False)),
        speedup_x=d.get("speedup_x"),
        speedup_ci_low=d.get("speedup_ci_low"),
        speedup_iqr=d.get("speedup_iqr"),
        base_median_ms=d.get("base_median_ms"),
        cand_median_ms=d.get("cand_median_ms"),
        pair_ratios=tuple(d.get("pair_ratios") or ()),
        noise_verified=bool(d.get("noise_verified", False)),
        reason=str(d.get("reason", "")),
    )


def load_student_failures_jsonl(path: Path) -> dict[str, list[HarvestedFailureParent]]:
    """Load harvested 7B train-only failed trajectories/attempts grouped by task_id.

    Enforces `assert_strict_train_only` on EVERY record (hard `ValueError` on any leakage).
    Supports both `v73_authentic_trajectory_v1` trajectory records and flat failure dicts.
    """
    by_task: dict[str, list[HarvestedFailureParent]] = defaultdict(list)
    seen_keys: set[tuple[str, str]] = set()

    for line_no, raw_ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        ln = raw_ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        assert_strict_train_only(rec, context=f"student_failures:{path.name}:{line_no}")

        tid = str(rec.get("task_id") or rec.get("prob_id") or "")
        fn_name = str(rec["fn_name"])
        family = str(rec["family"])
        split = str(rec["split"])

        # Format A: `v73_authentic_trajectory_v1` from `export_authentic_trajectories`
        if isinstance(rec.get("steps"), list):
            for st in rec["steps"]:
                node = st.get("node") if isinstance(st, Mapping) else None
                if not isinstance(node, Mapping):
                    continue
                body = str(node.get("body") or "").strip()
                if not body.startswith("entry:"):
                    continue
                o_sum = _oracle_from_dict(node.get("oracle"))
                p_sum = _perf_from_dict(node.get("perf"))
                # Only harvest failing or unpromoted-opt attempts as repair parents
                if o_sum is not None and o_sum.oracle_ok and (p_sum is None or p_sum.noise_verified):
                    continue
                key = (tid, sha256_text(body))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                by_task[tid].append(
                    HarvestedFailureParent(
                        task_id=tid,
                        fn_name=fn_name,
                        family=family,
                        split=split,
                        failed_body=body,
                        source_tag="student_7b",
                        oracle=o_sum,
                        perf=p_sum,
                    )
                )
        else:
            # Format B: flat failure record (`failed_body` or `body`)
            body = str(rec.get("failed_body") or rec.get("body") or "").strip()
            if not body.startswith("entry:"):
                continue
            key = (tid, sha256_text(body))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            by_task[tid].append(
                HarvestedFailureParent(
                    task_id=tid,
                    fn_name=fn_name,
                    family=family,
                    split=split,
                    failed_body=body,
                    source_tag="student_7b",
                    oracle=_oracle_from_dict(rec.get("oracle")),
                    perf=_perf_from_dict(rec.get("perf")),
                )
            )
    return dict(by_task)


# ---------------------------------------------------------------------------
# Output Extraction & Turn-2 Prompt / Dual Synthesis Helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:rig)?\s*\n(.*?)\n```", re.DOTALL)


def extract_candidate_body(raw_text: str) -> str:
    """Extract Rig body using `parse_worker_text`, with safe fallback for unclosed fences."""
    cand = parse_worker_text(raw_text, TokenUsage())
    if cand.kind == "patch" and cand.body:
        return cand.body.strip()
    s = (raw_text or "").strip()
    m = _FENCE_RE.search(s)
    if m:
        return m.group(1).strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            body = s[nl + 1 :].strip()
            if body.endswith("```"):
                body = body[:-3].strip()
            if body.startswith("entry:"):
                return body
    if s.startswith("entry:"):
        return s
    return ""


def _make_parent_node(
    rec: dict[str, Any],
    failed_body: str,
    oracle: OracleSummary,
    perf: PerfSummary,
) -> CandidateNode:
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    clean = failed_body.strip("\n")
    ir_prof = profile_rig_body(clean, fn_params) if oracle.compile_ok else None
    return CandidateNode(
        node_id="c1",
        parent_id="c0",
        branch_id="b1",
        depth=1,
        body=clean,
        body_sha256=sha256_text(clean),
        alpha_sha256=sha256_text(_alpha_normalize_rig_body(clean, fn_params)),
        edit_mode="full_rewrite",
        oracle=oracle,
        perf=perf,
        ir_profile=ir_prof,
    )


def build_repair_prompts(
    rec: dict[str, Any],
    failed_body: str,
    oracle: OracleSummary,
    perf: PerfSummary,
    *,
    min_speedup_x: float = 1.05,
) -> tuple[str, str, str]:
    """Build matched `(feedback_level, full_repair_user_prompt, localized_patch_user_prompt)`.

    Reuses `build_base_user_prompt` (`ablate_v73_iterative.py`) and `build_progressive_feedback`
    (`iterative_engineer.py`). Guarantees `localized_patch_user_prompt` always contains the
    numbered failing body (`format_numbered_rig_body`) and `LOCALIZED_PATCH_INSTRUCTIONS`.
    """
    parent_node = _make_parent_node(rec, failed_body, oracle, perf)
    base_no_body = build_base_user_prompt(rec, failed_body, include_body=False)
    is_gpu = bool(rec.get("is_kernel"))
    profile_guided = bool(rec.get("is_optimization_pair"))

    fb_level, full_diag = build_progressive_feedback(
        parent_node,
        parent=None,
        min_speedup_x=min_speedup_x,
        is_gpu=is_gpu,
        localized_patch=False,
        profile_guided=profile_guided,
    )
    full_user = base_no_body + "\n\n" + full_diag

    _loc_level, loc_diag = build_progressive_feedback(
        parent_node,
        parent=None,
        min_speedup_x=min_speedup_x,
        is_gpu=is_gpu,
        localized_patch=True,
        profile_guided=profile_guided,
    )
    if not oracle.compile_ok:
        # `build_progressive_feedback` only appends numbered lines + LOCALIZED_PATCH_INSTRUCTIONS
        # when `compile_ok=True`. Replace the unnumbered tail so surgical patch SFT prompts
        # for compile-error repairs also match the exact numbered + LOCALIZED_PATCH_INSTRUCTIONS format.
        marker = "\n\nCurrent implementation:\n```rig\n"
        if marker in loc_diag:
            prefix = loc_diag.split(marker, 1)[0]
        else:
            prefix = loc_diag
        loc_diag = (
            prefix
            + "\n\nCurrent implementation (numbered for surgical patching):\n```rig\n"
            + format_numbered_rig_body(failed_body)
            + "\n```\n\n"
            + LOCALIZED_PATCH_INSTRUCTIONS
        )
    loc_user = base_no_body + "\n\n" + loc_diag
    return fb_level, full_user, loc_user


def synthesize_verified_dual_repairs(
    rec: dict[str, Any],
    failed_body: str,
    failed_oracle: OracleSummary,
    failed_perf: PerfSummary,
    fixed_body: str,
    *,
    source_tag: str,
    min_speedup_x: float = 1.05,
    eval_fn: Callable[[dict[str, Any], str], tuple[OracleSummary, PerfSummary]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Synthesize student SFT records (`full_repair` + round-trip-verified `rigpatch`).

    Returns `(sft_rows, stats_delta)`.
    Enforces:
    - Anti-copy-anchoring: rejects identical or alpha-equivalent `(failed_body, fixed_body)`.
    - Round-trip verification for `rigpatch`: emits `localized_patch` ONLY if
      `apply_localized_patch(failed_body, patch_text)` reproduces `fixed_body` exactly
      (or passes `rigc --stack-guard` + oracle via `eval_fn`).
    - Zero teacher addendum in emitted student messages (`_SYSTEM_PROMPT_V3_COMPACT` only).
    """
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    stats = {
        "full_repair_rows": 0,
        "rigpatch_rows": 0,
        "rejected_alpha_equiv_repairs": 0,
        "rejected_non_roundtrip_patches": 0,
    }
    clean_fail = failed_body.strip()
    clean_fix = fixed_body.strip()

    if bodies_alpha_equivalent(clean_fail, clean_fix, fn_params):
        stats["rejected_alpha_equiv_repairs"] += 1
        return [], stats

    fb_level, full_user, loc_user = build_repair_prompts(
        rec, clean_fail, failed_oracle, failed_perf, min_speedup_x=min_speedup_x
    )

    base_meta = {
        "curriculum": "v7.3-distill-32b",
        "task_id": rec["prob_id"],
        "prob_id": rec["prob_id"],
        "family": rec["family"],
        "fn_name": rec["fn_name"],
        "split": rec["split"],
        "prompt_version": "v3_compact",
        "parent_source": source_tag,
        "feedback_level": fb_level,
        "parent_compile_ok": failed_oracle.compile_ok,
        "parent_reason": failed_oracle.reason,
    }

    rows: list[dict[str, Any]] = []
    full_row = {
        **base_meta,
        "subkind": "full_repair",
        "edit_style": "full_repair",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
            {"role": "user", "content": full_user},
            {"role": "assistant", "content": f"```rig\n{clean_fix}\n```"},
        ],
    }
    validate_output_sft_row(full_row)
    rows.append(full_row)
    stats["full_repair_rows"] += 1

    # Deterministic minimal `rigpatch` synthesis + strict round-trip verification
    patch_hunks = extract_minimal_patch_hunks(clean_fail, clean_fix)
    if not patch_hunks.strip():
        stats["rejected_non_roundtrip_patches"] += 1
        return rows, stats

    patch_reply = f"```rigpatch\n{patch_hunks}\n```"
    pa = apply_localized_patch(
        clean_fail,
        patch_reply,
        fn_params=fn_params,
        allow_full_rewrite_fallback=False,
    )
    roundtrip_ok = False
    if pa.ok and pa.edit_mode == "localized_patch" and pa.patched_body is not None and not pa.alpha_equivalent:
        if pa.patched_body.strip() == clean_fix:
            roundtrip_ok = True
        elif eval_fn is not None:
            rt_o, rt_p = eval_fn(rec, pa.patched_body)
            roundtrip_ok = is_passing_solution(rec, pa.patched_body, rt_o, rt_p)

    if roundtrip_ok:
        patch_row = {
            **base_meta,
            "subkind": "localized_patch",
            "edit_style": "localized_patch",
            "hunks_applied": pa.hunks_applied,
            "lines_changed": pa.lines_changed,
            "lines_preserved": pa.lines_preserved,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
                {"role": "user", "content": loc_user},
                {"role": "assistant", "content": patch_reply},
            ],
        }
        validate_output_sft_row(patch_row)
        rows.append(patch_row)
        stats["rigpatch_rows"] += 1
    else:
        stats["rejected_non_roundtrip_patches"] += 1

    return rows, stats


def is_passing_solution(
    rec: dict[str, Any],
    body: str,
    oracle: OracleSummary,
    perf: PerfSummary,
) -> bool:
    """Return True if candidate passes full oracle parity (and opt-pair speedup + anti-rename)."""
    if not oracle.oracle_ok or oracle.spirv_ok is False:
        return False
    if rec.get("is_optimization_pair"):
        base_body = (rec.get("baseline_body") or rec.get("stub_body") or "").strip()
        fn_params = tuple((p[0], p[1]) for p in rec["params"])
        if base_body and bodies_alpha_equivalent(body, base_body, fn_params):
            return False
        if rec.get("require_vec4") or rec.get("bench_driver"):
            return bool(perf.measured and perf.noise_verified)
    return True


def _pick_distinct_gold(
    rec: dict[str, Any],
    passing: Sequence[tuple[str, OracleSummary, PerfSummary]],
    *,
    max_gold: int,
) -> list[tuple[str, OracleSummary, PerfSummary]]:
    """Select up to `max_gold` distinct non-alpha-equivalent passing solutions.

    Prefers fastest (`speedup_x`) on optimization pairs, and shortest line/char count otherwise.
    """
    if not passing or max_gold <= 0:
        return []
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    is_opt = bool(rec.get("is_optimization_pair"))

    def _rank_key(item: tuple[str, OracleSummary, PerfSummary]) -> tuple[float, int, int]:
        body, _o, perf = item
        n_lines = sum(1 for ln in body.splitlines() if ln.strip())
        spd = float(perf.speedup_x) if (is_opt and perf.measured and perf.speedup_x is not None) else 0.0
        return (-spd if is_opt else 0.0, n_lines, len(body))

    chosen: list[tuple[str, OracleSummary, PerfSummary]] = []
    for item in sorted(passing, key=_rank_key):
        body = item[0]
        if any(bodies_alpha_equivalent(body, prev[0], fn_params) for prev in chosen):
            continue
        chosen.append(item)
        if len(chosen) >= max_gold:
            break
    return chosen


def _pick_best_informative_failure(
    rec: dict[str, Any],
    failures: Sequence[tuple[str, OracleSummary, PerfSummary]],
) -> tuple[str, OracleSummary, PerfSummary] | None:
    """Pick the most informative failing candidate as a Turn-2 repair parent."""
    valid = [(b, o, p) for (b, o, p) in failures if b.strip().startswith("entry:")]
    if not valid:
        return None
    # Priority:
    # 1) Compiled cleanly, partial/wrong oracle (highest pass_fraction first)
    # 2) Opt-pair compiled & parity ok, but below speedup target
    # 3) Compile error with actionable diagnostic + failing line
    # 4) Runtime error / other compile error
    def _score(item: tuple[str, OracleSummary, PerfSummary]) -> tuple[int, float, int]:
        _b, o, _p = item
        if o.compile_ok and not o.oracle_ok:
            return (4, o.pass_fraction, 1 if o.first_failure is not None else 0)
        if o.compile_ok and o.oracle_ok:
            return (3, 1.0, 0)
        if (not o.compile_ok) and o.compile_error and o.failing_line is not None:
            return (2, 0.0, 1)
        if (not o.compile_ok) and o.compile_error:
            return (1, 0.0, 0)
        return (0, 0.0, 0)

    return max(valid, key=_score)


# ---------------------------------------------------------------------------
# Teacher Generation Backends (Lazy PyTorch / HF / BnB Imports)
# ---------------------------------------------------------------------------


class TeacherBackend(Protocol):
    def generate_batch(
        self,
        messages_list: Sequence[list[dict[str, str]]],
        *,
        headers: Sequence[str],
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> tuple[list[str], int, float]:
        """Generate one completion per prompt. Returns `(texts, total_new_tokens, elapsed_s)`."""
        ...


class HFConstrainedTeacher:
    """HuggingFace open-weight teacher (32B / 14B) with `RigConstrainedLogitsProcessor`."""

    def __init__(
        self,
        model_name: str,
        *,
        quant_4bit: bool = True,
        constrained_mode: str = "opcode_type_ssa",
        batch_size: int = 8,
    ) -> None:
        # Lazy imports so CPU unit tests and py_compile require zero GPU dependencies.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.quant_4bit = bool(quant_4bit)
        self.constrained_mode = constrained_mode
        self.batch_size = max(1, int(batch_size))

        print(
            f"[Distill32B] Loading tokenizer & model={model_name} "
            f"(quant_4bit={self.quant_4bit}, constrained={self.constrained_mode}) ...",
            flush=True,
        )
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.tok.padding_side = "left"

        if self.quant_4bit:
            from transformers import BitsAndBytesConfig

            compute_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
                else torch.float16
            )
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_cfg,
                torch_dtype=compute_dtype,
                device_map={"": 0} if torch.cuda.is_available() else "auto",
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.bfloat16,
                device_map={"": 0} if torch.cuda.is_available() else "auto",
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
        self.model.eval()

        self.vocab_idx = (
            build_vocab_index_from_hf_tokenizer(self.tok)
            if self.constrained_mode != "none"
            else None
        )
        if self.vocab_idx is not None:
            print(
                f"[Distill32B] Built HF VocabConstraintIndex ({len(self.vocab_idx.id_to_text)} tokens)",
                flush=True,
            )

    def generate_batch(
        self,
        messages_list: Sequence[list[dict[str, str]]],
        *,
        headers: Sequence[str],
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> tuple[list[str], int, float]:
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        if len(messages_list) != len(headers):
            raise ValueError(f"messages_list ({len(messages_list)}) != headers ({len(headers)})")
        if not messages_list:
            return [], 0, 0.0

        all_texts: list[str] = []
        total_new_tok = 0
        t0 = time.perf_counter()

        pad_id = int(self.tok.pad_token_id)
        eos_id = int(self.tok.eos_token_id)

        for start in range(0, len(messages_list), self.batch_size):
            sub_msgs = messages_list[start : start + self.batch_size]
            sub_hdrs = headers[start : start + self.batch_size]
            prompts = [
                self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in sub_msgs
            ]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            p_len = int(enc["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(do_sample),
                "eos_token_id": eos_id,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            if self.vocab_idx is not None and self.constrained_mode != "none":
                proc = RigConstrainedLogitsProcessor(
                    self.vocab_idx,
                    sub_hdrs,
                    prompt_len=p_len,
                    mode=self.constrained_mode,  # type: ignore[arg-type]
                    stop_on_fence_close=True,
                )
                gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([FenceCloseStoppingCriteria(proc)])

            with torch.no_grad():
                out = self.model.generate(**gen_kwargs)

            comp_ids = out[:, p_len:]
            for row_ids in comp_ids:
                ids_list = row_ids.tolist()
                # Count tokens up to first EOS/PAD for accurate tok/s
                n_tok = 0
                for tid in ids_list:
                    n_tok += 1
                    if tid == eos_id or tid == pad_id:
                        break
                total_new_tok += n_tok
                all_texts.append(self.tok.decode(ids_list, skip_special_tokens=True))

        elapsed = time.perf_counter() - t0
        return all_texts, total_new_tok, elapsed


# ---------------------------------------------------------------------------
# Resumable Checkpoint State
# ---------------------------------------------------------------------------


@dataclass
class DistillState:
    completed_task_ids: list[str] = field(default_factory=list)
    committed_out_bytes: int = 0
    turn1_attempted: int = 0
    turn1_solved: int = 0
    turn2_attempted: int = 0
    turn2_repaired: int = 0
    gold_rows: int = 0
    full_repair_rows: int = 0
    rigpatch_rows: int = 0
    rejected_alpha_equiv_repairs: int = 0
    rejected_non_roundtrip_patches: int = 0
    total_generated_tokens: int = 0
    total_generation_s: float = 0.0
    per_family: dict[str, dict[str, int]] = field(default_factory=dict)

    def ensure_family(self, family: str) -> dict[str, int]:
        if family not in self.per_family:
            self.per_family[family] = {
                "tasks": 0,
                "turn1_solved": 0,
                "turn2_attempted": 0,
                "turn2_repaired": 0,
                "gold_rows": 0,
                "full_repair_rows": 0,
                "rigpatch_rows": 0,
                "total_rows": 0,
            }
        return self.per_family[family]

    def to_summary(self, *, elapsed_s: float, model: str, wave3_ops: bool, quant_4bit: bool) -> dict[str, Any]:
        total_sft = self.gold_rows + self.full_repair_rows + self.rigpatch_rows
        tok_s = (
            round(self.total_generated_tokens / self.total_generation_s, 2)
            if self.total_generation_s > 0
            else 0.0
        )
        return {
            "schema": "v73_colab_distill_32b_summary_v1",
            "model": model,
            "quant_4bit": quant_4bit,
            "wave3_ops": wave3_ops,
            "tasks_completed": len(self.completed_task_ids),
            "turn1_attempted": self.turn1_attempted,
            "turn1_solved": self.turn1_solved,
            "turn1_solve_rate": round(self.turn1_solved / max(1, self.turn1_attempted), 4),
            "turn2_attempted": self.turn2_attempted,
            "turn2_repaired": self.turn2_repaired,
            "turn2_repair_rate": round(self.turn2_repaired / max(1, self.turn2_attempted), 4),
            "gold_rows": self.gold_rows,
            "full_repair_rows": self.full_repair_rows,
            "rigpatch_rows": self.rigpatch_rows,
            "total_sft_rows": total_sft,
            "rejected_alpha_equiv_repairs": self.rejected_alpha_equiv_repairs,
            "rejected_non_roundtrip_patches": self.rejected_non_roundtrip_patches,
            "total_generated_tokens": self.total_generated_tokens,
            "total_generation_s": round(self.total_generation_s, 3),
            "tok_per_s": tok_s,
            "elapsed_s": round(elapsed_s, 3),
            "per_family": dict(sorted(self.per_family.items())),
        }


def _load_state(path: Path) -> DistillState:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DistillState(
        completed_task_ids=list(raw.get("completed_task_ids") or []),
        committed_out_bytes=int(raw.get("committed_out_bytes", 0)),
        turn1_attempted=int(raw.get("turn1_attempted", 0)),
        turn1_solved=int(raw.get("turn1_solved", 0)),
        turn2_attempted=int(raw.get("turn2_attempted", 0)),
        turn2_repaired=int(raw.get("turn2_repaired", 0)),
        gold_rows=int(raw.get("gold_rows", 0)),
        full_repair_rows=int(raw.get("full_repair_rows", 0)),
        rigpatch_rows=int(raw.get("rigpatch_rows", 0)),
        rejected_alpha_equiv_repairs=int(raw.get("rejected_alpha_equiv_repairs", 0)),
        rejected_non_roundtrip_patches=int(raw.get("rejected_non_roundtrip_patches", 0)),
        total_generated_tokens=int(raw.get("total_generated_tokens", 0)),
        total_generation_s=float(raw.get("total_generation_s", 0.0)),
        per_family=dict(raw.get("per_family") or {}),
    )


def _save_state_atomic(path: Path, state: DistillState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Core Batched Distillation Loop (Turn 1 + Turn 2 + Checkpointing)
# ---------------------------------------------------------------------------


def _generate_k_per_prompt(
    teacher: TeacherBackend,
    teacher_prompts: Sequence[list[dict[str, str]]],
    headers: Sequence[str],
    *,
    k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[list[list[str]], int, float]:
    """Generate `k` candidates per prompt: 1 greedy + (k-1) sampled."""
    n = len(teacher_prompts)
    if n == 0 or k <= 0:
        return [[] for _ in range(n)], 0, 0.0

    per_item: list[list[str]] = [[] for _ in range(n)]
    tot_tok = 0
    tot_s = 0.0

    # Candidate 0: greedy
    g_texts, g_tok, g_s = teacher.generate_batch(
        teacher_prompts,
        headers=headers,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
    )
    tot_tok += g_tok
    tot_s += g_s
    for idx, txt in enumerate(g_texts):
        per_item[idx].append(txt)

    # Candidates 1..k-1: sampled
    n_samp = k - 1
    if n_samp > 0:
        samp_msgs: list[list[dict[str, str]]] = []
        samp_hdrs: list[str] = []
        owners: list[int] = []
        for idx, (m, h) in enumerate(zip(teacher_prompts, headers)):
            for _ in range(n_samp):
                samp_msgs.append(m)
                samp_hdrs.append(h)
                owners.append(idx)
        s_texts, s_tok, s_s = teacher.generate_batch(
            samp_msgs,
            headers=samp_hdrs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        tot_tok += s_tok
        tot_s += s_s
        for owner, txt in zip(owners, s_texts):
            per_item[owner].append(txt)

    return per_item, tot_tok, tot_s


def run_distillation(
    tasks: Sequence[dict[str, Any]],
    *,
    teacher: TeacherBackend,
    eval_fn: Callable[[dict[str, Any], str], tuple[OracleSummary, PerfSummary]],
    out_jsonl: Path,
    state_file: Path,
    summary_out: Path | None = None,
    student_failures: Mapping[str, list[HarvestedFailureParent]] | None = None,
    batch_size: int = 8,
    k_turn1: int = 6,
    k_turn2: int = 4,
    max_new_tokens: int = 1280,
    temperature: float = 0.75,
    top_p: float = 0.95,
    workers: int = 4,
    max_gold_per_task: int = 2,
    max_repairs_per_parent: int = 1,
    min_speedup_x: float = 1.05,
    wave3_ops: bool = False,
    resume: bool = False,
    model_name: str = "Qwen/Qwen2.5-Coder-32B-Instruct",
    quant_4bit: bool = True,
) -> dict[str, Any]:
    """Execute resumable two-turn constrained teacher distillation over strictly train-only tasks."""
    t_wall0 = time.perf_counter()

    # Pre-flight leakage check across ALL input tasks & student failures
    for rec in tasks:
        assert_strict_train_only(rec, context="distill_input_task")
    if student_failures:
        for tid, plist in student_failures.items():
            for fp in plist:
                assert_strict_train_only(
                    {
                        "task_id": fp.task_id or tid,
                        "fn_name": fp.fn_name,
                        "family": fp.family,
                        "split": fp.split,
                    },
                    context="distill_student_failure",
                )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if resume and state_file.is_file():
        state = _load_state(state_file)
        # Crash recovery: truncate uncommitted partial trailing bytes if present
        if out_jsonl.is_file():
            cur_size = out_jsonl.stat().st_size
            if cur_size > state.committed_out_bytes:
                with out_jsonl.open("r+b") as fh:
                    fh.truncate(state.committed_out_bytes)
        elif state.committed_out_bytes > 0:
            state.committed_out_bytes = 0
    else:
        state = DistillState()
        out_jsonl.write_text("", encoding="utf-8")
        _save_state_atomic(state_file, state)

    completed_set = set(state.completed_task_ids)
    pending_tasks = [rec for rec in tasks if str(rec["prob_id"]) not in completed_set]

    teacher_sys = build_teacher_system_prompt(wave3_ops=wave3_ops)
    step_batch = max(1, int(batch_size))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for b_start in range(0, len(pending_tasks), step_batch):
            batch = pending_tasks[b_start : b_start + step_batch]
            batch_rows: list[dict[str, Any]] = []

            # ---------------------------------------------------------------
            # Turn 1: Batched Constrained Teacher Rollouts
            # ---------------------------------------------------------------
            t1_student_users: list[str] = []
            t1_teacher_msgs: list[list[dict[str, str]]] = []
            t1_headers: list[str] = []
            for rec in batch:
                base_body = (rec.get("baseline_body") or rec.get("stub_body") or "entry:\n  ret").strip("\n")
                s_user = build_base_user_prompt(rec, base_body, include_body=True)
                t1_student_users.append(s_user)
                t1_teacher_msgs.append(
                    [
                        {"role": "system", "content": teacher_sys},
                        {"role": "user", "content": s_user},
                    ]
                )
                t1_headers.append(render_header(rec))

            t1_raw_per_task, g1_tok, g1_s = _generate_k_per_prompt(
                teacher,
                t1_teacher_msgs,
                t1_headers,
                k=k_turn1,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            state.total_generated_tokens += g1_tok
            state.total_generation_s += g1_s

            # Verify all Turn-1 candidates in parallel across CPU workers
            eval_jobs: list[tuple[int, str, concurrent.futures.Future[tuple[OracleSummary, PerfSummary]]]] = []
            for ti, (rec, raw_list) in enumerate(zip(batch, t1_raw_per_task)):
                for raw in raw_list:
                    body = extract_candidate_body(raw)
                    fut = pool.submit(eval_fn, rec, body)
                    eval_jobs.append((ti, body, fut))

            t1_passing: list[list[tuple[str, OracleSummary, PerfSummary]]] = [[] for _ in batch]
            t1_failing: list[list[tuple[str, OracleSummary, PerfSummary]]] = [[] for _ in batch]
            for ti, body, fut in eval_jobs:
                rec = batch[ti]
                o_sum, p_sum = fut.result()
                if is_passing_solution(rec, body, o_sum, p_sum):
                    t1_passing[ti].append((body, o_sum, p_sum))
                else:
                    t1_failing[ti].append((body, o_sum, p_sum))

            # Collect Turn-1 gold SFT rows & select Turn-2 repair parents
            # Each Turn-2 parent tuple: (task_idx, failed_body, failed_oracle, failed_perf, source_tag)
            t2_parents: list[tuple[int, str, OracleSummary, PerfSummary, str]] = []

            for ti, rec in enumerate(batch):
                fam_stat = state.ensure_family(str(rec["family"]))
                fam_stat["tasks"] += 1
                state.turn1_attempted += 1

                golds = _pick_distinct_gold(rec, t1_passing[ti], max_gold=max_gold_per_task)
                if golds:
                    state.turn1_solved += 1
                    fam_stat["turn1_solved"] += 1
                    for g_body, _go, gp in golds:
                        gold_row = {
                            "curriculum": "v7.3-distill-32b",
                            "task_id": rec["prob_id"],
                            "prob_id": rec["prob_id"],
                            "family": rec["family"],
                            "fn_name": rec["fn_name"],
                            "split": rec["split"],
                            "prompt_version": "v3_compact",
                            "subkind": "gold",
                            "edit_style": "single_turn",
                            "speedup_x": gp.speedup_x if gp.measured else None,
                            "messages": [
                                {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
                                {"role": "user", "content": t1_student_users[ti]},
                                {"role": "assistant", "content": f"```rig\n{g_body.strip()}\n```"},
                            ],
                        }
                        validate_output_sft_row(gold_row)
                        batch_rows.append(gold_row)
                        state.gold_rows += 1
                        fam_stat["gold_rows"] += 1
                        fam_stat["total_rows"] += 1

                # (a) Harvested 7B student failure parents for this task (always high priority)
                tid = str(rec["prob_id"])
                if student_failures and tid in student_failures:
                    for fp in student_failures[tid]:
                        fo, fpf = (fp.oracle, fp.perf)
                        if fo is None:
                            fo, fpf = eval_fn(rec, fp.failed_body)
                        elif fpf is None:
                            fpf = PerfSummary(measured=False, reason=fo.reason or "unmeasured")
                        if not is_passing_solution(rec, fp.failed_body, fo, fpf):
                            t2_parents.append((ti, fp.failed_body, fo, fpf, fp.source_tag))

                # (b) Teacher's own Turn-1 failure parent
                best_fail = _pick_best_informative_failure(rec, t1_failing[ti])
                if best_fail is not None:
                    f_body, f_o, f_p = best_fail
                    t2_parents.append((ti, f_body, f_o, f_p, "teacher_turn1"))

            # ---------------------------------------------------------------
            # Turn 2: Batched Constrained Teacher Repair + Dual Synthesis
            # ---------------------------------------------------------------
            if t2_parents and k_turn2 > 0:
                t2_teacher_msgs: list[list[dict[str, str]]] = []
                t2_headers: list[str] = []
                for ti, f_body, f_o, f_p, _src in t2_parents:
                    rec = batch[ti]
                    _lvl, full_user, _loc_user = build_repair_prompts(
                        rec, f_body, f_o, f_p, min_speedup_x=min_speedup_x
                    )
                    t2_teacher_msgs.append(
                        [
                            {"role": "system", "content": teacher_sys},
                            {"role": "user", "content": full_user},
                        ]
                    )
                    t2_headers.append(render_header(rec))

                t2_raw_per_parent, g2_tok, g2_s = _generate_k_per_prompt(
                    teacher,
                    t2_teacher_msgs,
                    t2_headers,
                    k=k_turn2,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                state.total_generated_tokens += g2_tok
                state.total_generation_s += g2_s

                t2_eval_jobs: list[
                    tuple[int, str, concurrent.futures.Future[tuple[OracleSummary, PerfSummary]]]
                ] = []
                for pi, ((ti, _fb, _fo, _fp, _src), raw_list) in enumerate(zip(t2_parents, t2_raw_per_parent)):
                    rec = batch[ti]
                    for raw in raw_list:
                        body = extract_candidate_body(raw)
                        fut = pool.submit(eval_fn, rec, body)
                        t2_eval_jobs.append((pi, body, fut))

                t2_passing: list[list[tuple[str, OracleSummary, PerfSummary]]] = [[] for _ in t2_parents]
                for pi, body, fut in t2_eval_jobs:
                    ti = t2_parents[pi][0]
                    rec = batch[ti]
                    o_sum, p_sum = fut.result()
                    if is_passing_solution(rec, body, o_sum, p_sum):
                        t2_passing[pi].append((body, o_sum, p_sum))

                for pi, (ti, f_body, f_o, f_p, src_tag) in enumerate(t2_parents):
                    rec = batch[ti]
                    fam_stat = state.ensure_family(str(rec["family"]))
                    state.turn2_attempted += 1
                    fam_stat["turn2_attempted"] += 1

                    repaired_this_parent = False
                    emitted_fixes: list[str] = []
                    fn_params = tuple((p[0], p[1]) for p in rec["params"])

                    # Rank passing repairs (fastest on opt-pairs, shortest otherwise)
                    ranked_fixes = _pick_distinct_gold(
                        rec, t2_passing[pi], max_gold=max(1, max_repairs_per_parent + 2)
                    )
                    for fix_body, _fix_o, _fix_p in ranked_fixes:
                        if len(emitted_fixes) >= max_repairs_per_parent:
                            break
                        if any(bodies_alpha_equivalent(fix_body, prev, fn_params) for prev in emitted_fixes):
                            continue
                        rep_rows, r_stats = synthesize_verified_dual_repairs(
                            rec,
                            f_body,
                            f_o,
                            f_p,
                            fix_body,
                            source_tag=src_tag,
                            min_speedup_x=min_speedup_x,
                            eval_fn=eval_fn,
                        )
                        state.rejected_alpha_equiv_repairs += r_stats["rejected_alpha_equiv_repairs"]
                        state.rejected_non_roundtrip_patches += r_stats["rejected_non_roundtrip_patches"]
                        if rep_rows:
                            batch_rows.extend(rep_rows)
                            state.full_repair_rows += r_stats["full_repair_rows"]
                            state.rigpatch_rows += r_stats["rigpatch_rows"]
                            fam_stat["full_repair_rows"] += r_stats["full_repair_rows"]
                            fam_stat["rigpatch_rows"] += r_stats["rigpatch_rows"]
                            fam_stat["total_rows"] += len(rep_rows)
                            emitted_fixes.append(fix_body)
                            repaired_this_parent = True

                    if repaired_this_parent:
                        state.turn2_repaired += 1
                        fam_stat["turn2_repaired"] += 1

            # ---------------------------------------------------------------
            # Atomic Per-Batch Flush + Checkpoint Commit
            # ---------------------------------------------------------------
            for row in batch_rows:
                validate_output_sft_row(row)

            with out_jsonl.open("a", encoding="utf-8") as fh:
                for row in batch_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

            state.committed_out_bytes = out_jsonl.stat().st_size
            for rec in batch:
                pid = str(rec["prob_id"])
                if pid not in completed_set:
                    completed_set.add(pid)
                    state.completed_task_ids.append(pid)
            _save_state_atomic(state_file, state)

            done_n = len(state.completed_task_ids)
            print(
                f"[Distill32B] batch done: {done_n}/{len(tasks)} tasks | "
                f"t1_solve={state.turn1_solved}/{state.turn1_attempted} | "
                f"t2_repair={state.turn2_repaired}/{state.turn2_attempted} | "
                f"rows: gold={state.gold_rows} full_rep={state.full_repair_rows} rigpatch={state.rigpatch_rows}",
                flush=True,
            )

    summary = state.to_summary(
        elapsed_s=time.perf_counter() - t_wall0,
        model=model_name,
        wave3_ops=wave3_ops,
        quant_4bit=quant_4bit,
    )
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Colab A100 open-weight constrained teacher distillation for v7.3 (32B/14B -> student SFT)."
    )
    ap.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-Coder-32B-Instruct",
        help="HF teacher model ID or local path (e.g. Qwen/Qwen2.5-Coder-32B-Instruct or 14B-Instruct).",
    )
    qgrp = ap.add_mutually_exclusive_group()
    qgrp.add_argument(
        "--quant-4bit",
        dest="quant_4bit",
        action="store_true",
        default=True,
        help="Load teacher in 4-bit NF4 (bnb_4bit_compute_dtype=bfloat16, double quant). Default.",
    )
    qgrp.add_argument(
        "--bf16",
        dest="quant_4bit",
        action="store_false",
        help="Load teacher in pure BF16 (recommended for 80GB A100/H100 or 14B on 40GB A100).",
    )
    ap.add_argument(
        "--wave3-ops",
        action="store_true",
        default=False,
        help="Append Wave-3 ISA syntax examples (hsum, unpack_u4, load_u8x8, load16/store16.f32x8) to teacher prompt ONLY.",
    )
    ap.add_argument(
        "--constrained-mode",
        choices=("opcode_type_ssa", "opcode_grammar", "none"),
        default="opcode_type_ssa",
        help="Constrained decoding mode for teacher generation (default: opcode_type_ssa).",
    )
    ap.add_argument("--batch-size", type=int, default=8, help="Tasks/prompts per GPU batch (default: 8).")
    ap.add_argument("--k-turn1", type=int, default=6, help="Turn-1 candidates/task: 1 greedy + K-1 sampled (default: 6).")
    ap.add_argument("--k-turn2", type=int, default=4, help="Turn-2 repair candidates/parent: 1 greedy + K-1 sampled (default: 4).")
    ap.add_argument("--max-new-tokens", type=int, default=1280, help="Max new tokens per generation (default: 1280).")
    ap.add_argument("--temperature", type=float, default=0.75, help="Sampling temperature for non-greedy rollouts (default: 0.75).")
    ap.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling threshold (default: 0.95).")
    ap.add_argument("--rigc-bin", type=Path, default=None, help="Path to Wave-2/3 rigc binary (default: auto-resolved).")
    ap.add_argument("--spirv-val-bin", type=str, default=None, help="Path to spirv-val binary (default: PATH lookup).")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(16, max(4, os.cpu_count() or 4)),
        help="Parallel CPU verification workers (ThreadPoolExecutor).",
    )

    bgrp = ap.add_mutually_exclusive_group(required=True)
    bgrp.add_argument(
        "--bank-jsonl",
        type=Path,
        default=None,
        help="Input train-only (or combined with --drop-val-from-bank) v7.1+v7.2 JSONL problem bank.",
    )
    bgrp.add_argument(
        "--build-bank",
        action="store_true",
        default=False,
        help="Build fresh strictly train-only v7.1 + v7.2 tasks on the fly.",
    )
    ap.add_argument(
        "--drop-val-from-bank",
        action="store_true",
        default=False,
        help="Explicit opt-in to drop split=='val' rows when reading a combined train+val bank JSONL.",
    )
    ap.add_argument("--v71-per-family", type=int, default=16, help="Problems/family for v7.1 when --build-bank is set.")
    ap.add_argument("--v72-per-family", type=int, default=10, help="Problems/family for v7.2 when --build-bank is set.")
    ap.add_argument("--seed", type=int, default=20261203, help="RNG seed for --build-bank.")
    ap.add_argument(
        "--student-failures-jsonl",
        type=Path,
        default=None,
        help="Optional harvested 7B train-only failed trajectories/attempts JSONL for teacher Turn-2 repair.",
    )
    ap.add_argument("--max-problems", type=int, default=None, help="Optional cap on number of tasks to process.")
    ap.add_argument("--families", type=str, default=None, help="Optional comma-separated train family filter.")
    ap.add_argument("--out", type=Path, required=True, help="Output student SFT JSONL path.")
    ap.add_argument("--state-file", type=Path, default=None, help="Checkpoint state JSON path (default: <out>.state.json).")
    ap.add_argument("--resume", action="store_true", default=False, help="Resume from --state-file, skipping completed tasks.")
    ap.add_argument("--summary-out", type=Path, default=None, help="Optional summary metrics JSON output path.")
    ap.add_argument("--max-gold-per-task", type=int, default=2, help="Max distinct non-alpha-equiv gold rows per task (default: 2).")
    ap.add_argument("--max-repairs-per-parent", type=int, default=1, help="Max distinct repair fixes per failing parent (default: 1).")
    ap.add_argument("--bench-repeats", type=int, default=5, help="Interleaved benchmark repeats for opt-pairs (default: 5).")
    ap.add_argument("--min-speedup-x", type=float, default=1.05, help="Minimum noise-verified speedup for opt-pairs (default: 1.05).")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    families = (
        {f.strip() for f in args.families.split(",") if f.strip()}
        if args.families
        else None
    )

    if args.build_bank:
        tasks = build_fresh_train_bank(
            seed=args.seed,
            v71_per_family=args.v71_per_family,
            v72_per_family=args.v72_per_family,
            families=families,
            max_problems=args.max_problems,
        )
    else:
        assert args.bank_jsonl is not None
        tasks = load_problem_bank(
            args.bank_jsonl,
            families=families,
            max_problems=args.max_problems,
            drop_val_from_bank=args.drop_val_from_bank,
        )

    student_failures = (
        load_student_failures_jsonl(args.student_failures_jsonl)
        if args.student_failures_jsonl is not None
        else None
    )

    rigc_bin = resolve_rigc_bin(args.rigc_bin)
    spirv_val_bin = args.spirv_val_bin if args.spirv_val_bin is not None else shutil.which("spirv-val")
    state_file = args.state_file or Path(f"{args.out}.state.json")
    budget = BudgetCap(min_speedup_x=args.min_speedup_x)

    def _eval(rec: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
        return evaluate_task_candidate(
            rec,
            body,
            rigc_bin=rigc_bin,
            spirv_val_bin=spirv_val_bin,
            budget=budget,
            measure_perf_if_parity=bool(rec.get("is_optimization_pair")),
            bench_repeats=args.bench_repeats,
        )

    teacher = HFConstrainedTeacher(
        args.model,
        quant_4bit=args.quant_4bit,
        constrained_mode=args.constrained_mode,
        batch_size=args.batch_size,
    )

    print(
        f"[Distill32B] Starting distillation: tasks={len(tasks)} "
        f"student_failure_tasks={len(student_failures or {})} "
        f"rigc={rigc_bin} spirv_val={spirv_val_bin} resume={args.resume}",
        flush=True,
    )

    summary = run_distillation(
        tasks,
        teacher=teacher,
        eval_fn=_eval,
        out_jsonl=args.out,
        state_file=state_file,
        summary_out=args.summary_out,
        student_failures=student_failures,
        batch_size=args.batch_size,
        k_turn1=args.k_turn1,
        k_turn2=args.k_turn2,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        workers=args.workers,
        max_gold_per_task=args.max_gold_per_task,
        max_repairs_per_parent=args.max_repairs_per_parent,
        min_speedup_x=args.min_speedup_x,
        wave3_ops=args.wave3_ops,
        resume=args.resume,
        model_name=args.model,
        quant_4bit=args.quant_4bit,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
