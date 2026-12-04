"""CPU-only unit tests for `scripts/colab_distill_32b_v73.py`.

Covers:
1. Hard refusal (`ValueError('EVAL LEAKAGE BLOCKED: ...')`) on all 7 held-out val families,
   `split != 'train'`, `riginfer_*` (case-insensitive), and `FORBIDDEN_EVAL_NAMES_V3` across
   bank loading, `--student-failures-jsonl` loading, and output SFT row export.
2. Teacher-only context distillation: Wave-2 addendum present in teacher prompt (and free of
   outdated `NO min.i64/max.i64` text) and 100% ABSENT from student SFT messages (`gold`,
   `full_repair`, `localized_patch`).
3. Dual Turn-2 synthesis (`full_repair` + round-trip-verified `rigpatch` via
   `extract_minimal_patch_hunks` & `apply_localized_patch`), anti-copy-anchoring rejection of
   alpha-equivalent repairs, and real Wave-2 `rigc --stack-guard` + oracle verification when
   the Wave-2 compiler binary is present.
4. Resumable per-batch checkpointing (`--resume` skips completed tasks with zero duplicate SFT
   rows and truncates uncommitted crash tails).
5. `--wave3-ops` flag adds Wave-3 syntax block ONLY to teacher prompts without altering student
   SFT prompts, plus lazy GPU-dependency import check and CLI flag parsing.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_distill_32b_v73 as distill
from ablate_v73_iterative import evaluate_task_candidate
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3
from rigai.iterative_engineer import BudgetCap, OracleCaseFailure, OracleSummary, PerfSummary
from rigai.kernel_curriculum_v71 import TRAIN_FAMILIES, WAVE2_RIGC, generate_v71_specs
from rigai.ssa_patch import LOCALIZED_PATCH_INSTRUCTIONS, apply_localized_patch
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT

_VAL_FAMILIES_EXPECTED = {
    "mat_fused2_gemv",
    "norm_logsumexp",
    "scan_top2",
    "scan_mask_compact",
    "gpu_tile_head_reduce",
    "opt_val_hoist_nib_unpack",
    "opt_val_avx2_scale_relu",
}


def _make_dummy_train_task(
    *,
    prob_id: str = "unit_train_task_0",
    fn_name: str = "unit_train_add_0",
    family: str = "quant_nib_dot",
    split: str = "train",
    is_opt: bool = False,
) -> dict[str, Any]:
    return {
        "prob_id": prob_id,
        "family": family,
        "fn_name": fn_name,
        "split": split,
        "params": [["%a", "i64"], ["%b", "i64"]],
        "ret": "i64",
        "effects": [],
        "is_kernel": False,
        "is_optimization_pair": is_opt,
        "imports": [],
        "contract": "Return %a + %b.",
        "acceptance_desc": "Exact integer sum.",
        "stub_body": "entry:\n  ret 0:i64",
        "baseline_body": "entry:\n  ret 0:i64",
        "oracle_payload": {
            "driver": "",
            "mode": "i64",
            "cases": [{"id": "c0", "expected": 5}],
        },
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class _ScriptedTeacher:
    """Deterministic fake TeacherBackend that records all teacher prompts and returns scripted replies."""

    def __init__(self, reply_fn: Any) -> None:
        self.reply_fn = reply_fn
        self.recorded_calls: list[dict[str, Any]] = []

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
        self.recorded_calls.append(
            {
                "messages_list": [list(m) for m in messages_list],
                "headers": list(headers),
                "do_sample": do_sample,
                "temperature": temperature,
            }
        )
        texts: list[str] = []
        for idx, (msgs, hdr) in enumerate(zip(messages_list, headers)):
            texts.append(self.reply_fn(msgs, hdr, do_sample, idx))
        return texts, len(texts) * 64, 0.05


# ---------------------------------------------------------------------------
# 1. Hard Refusal on Eval / Val Leakage (Bank, Student Failures, Output Export)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("val_family", sorted(_VAL_FAMILIES_EXPECTED))
def test_refuses_all_seven_val_families_everywhere(tmp_path: Path, val_family: str) -> None:
    # Even if `split="train"` is forged, held-out val families MUST be hard-refused.
    bad_rec = _make_dummy_train_task(
        prob_id=f"p_{val_family}",
        fn_name=f"fn_{val_family}_0",
        family=val_family,
        split="train",
    )

    bank_p = tmp_path / f"bank_{val_family}.jsonl"
    _write_jsonl(bank_p, [bad_rec])
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.load_problem_bank(bank_p)

    # Family filter requesting a val family also fails loudly
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.load_problem_bank(bank_p, families={val_family})
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.build_fresh_train_bank(v71_per_family=1, v72_per_family=0, families={val_family})

    # Student failures ingestion refuses val family
    fail_p = tmp_path / f"fail_{val_family}.jsonl"
    _write_jsonl(
        fail_p,
        [
            {
                "task_id": bad_rec["prob_id"],
                "fn_name": bad_rec["fn_name"],
                "family": val_family,
                "split": "train",
                "failed_body": "entry:\n  ret 0:i64",
            }
        ],
    )
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.load_student_failures_jsonl(fail_p)

    # Output SFT row validation refuses val family
    bad_sft = {
        "task_id": bad_rec["prob_id"],
        "fn_name": bad_rec["fn_name"],
        "family": val_family,
        "split": "train",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "```rig\nentry:\n  ret 0:i64\n```"},
        ],
    }
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.validate_output_sft_row(bad_sft)


@pytest.mark.parametrize(
    "label,mutator",
    [
        ("split_val", lambda r: {**r, "split": "val"}),
        ("split_missing", lambda r: {k: v for k, v in r.items() if k != "split"}),
        ("riginfer_lower", lambda r: {**r, "fn_name": "riginfer_rmsnorm_q4"}),
        ("riginfer_mixed", lambda r: {**r, "fn_name": "RigInfer_GQA_Attn"}),
        ("forbidden_v3_chunk_index", lambda r: {**r, "fn_name": "chunk_index"}),
        (
            "forbidden_v3_sampled",
            lambda r: {**r, "fn_name": sorted(FORBIDDEN_EVAL_NAMES_V3)[0]},
        ),
        ("eval_contaminated_flag", lambda r: {**r, "eval_contaminated_do_not_train": True}),
    ],
)
def test_refuses_split_val_riginfer_and_forbidden_v3_across_all_boundaries(
    tmp_path: Path,
    label: str,
    mutator: Any,
) -> None:
    rec = mutator(_make_dummy_train_task(prob_id=f"p_{label}"))

    # 1. Bank loading
    bank_p = tmp_path / f"bank_{label}.jsonl"
    _write_jsonl(bank_p, [rec])
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.load_problem_bank(bank_p)

    # 2. Student failures loading (both flat format and v73 trajectory format)
    flat_fail_p = tmp_path / f"flat_{label}.jsonl"
    _write_jsonl(
        flat_fail_p,
        [{**rec, "task_id": rec["prob_id"], "failed_body": "entry:\n  ret 0:i64"}],
    )
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.load_student_failures_jsonl(flat_fail_p)

    traj_fail_p = tmp_path / f"traj_{label}.jsonl"
    _write_jsonl(
        traj_fail_p,
        [
            {
                "schema": "v73_authentic_trajectory_v1",
                "task_id": rec["prob_id"],
                "fn_name": rec["fn_name"],
                "family": rec["family"],
                **({"split": rec["split"]} if "split" in rec else {}),
                **(
                    {"eval_contaminated_do_not_train": True}
                    if rec.get("eval_contaminated_do_not_train")
                    else {}
                ),
                "steps": [
                    {
                        "node": {
                            "body": "entry:\n  ret 0:i64",
                            "oracle": {"compile_ok": True, "oracle_ok": False, "cases_passed": 0, "cases_total": 1},
                        }
                    }
                ],
            }
        ],
    )
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.load_student_failures_jsonl(traj_fail_p)

    # 3. Output SFT row export guard
    sft_row = {
        **rec,
        "task_id": rec["prob_id"],
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "```rig\nentry:\n  ret 0:i64\n```"},
        ],
    }
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        distill.validate_output_sft_row(sft_row)


# ---------------------------------------------------------------------------
# 2. Teacher Prompt Context Distillation & Wave-3 Ops Isolation
# ---------------------------------------------------------------------------


def test_teacher_prompt_has_wave2_and_absent_from_all_student_rows(tmp_path: Path) -> None:
    t_sys = distill.build_teacher_system_prompt(wave3_ops=False)
    assert distill._TEACHER_WAVE2_SENTINEL in t_sys
    assert distill._TEACHER_WAVE3_SENTINEL not in t_sys
    # Verify Wave-2 ops are taught cleanly and outdated "NO min.i64" line is gone
    assert "elem_ptr." in t_sys
    assert "min.i64" in t_sys and "clamp.i64" in t_sys and "abs.i64" in t_sys
    assert "f32x8" in t_sys and "i32x8" in t_sys
    assert "load16.f32x4" in t_sys and "store16.f32x4" in t_sys
    assert "sg_add.f32" in t_sys
    assert "Rig has NO `min.i64`" not in t_sys

    # Direct leak guard check: teacher addendum inside student SFT row MUST raise ValueError
    leaked_row = {
        "task_id": "t0",
        "fn_name": "unit_train_add_0",
        "family": "quant_nib_dot",
        "split": "train",
        "messages": [
            {"role": "system", "content": t_sys},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "```rig\nentry:\n  ret 0:i64\n```"},
        ],
    }
    with pytest.raises(ValueError, match="TEACHER LEAKAGE BLOCKED"):
        distill.validate_output_sft_row(leaked_row)


def test_wave3_ops_flag_augments_teacher_only_and_keeps_student_identical(tmp_path: Path) -> None:
    t_w2 = distill.build_teacher_system_prompt(wave3_ops=False)
    t_w3 = distill.build_teacher_system_prompt(wave3_ops=True)
    assert distill._TEACHER_WAVE3_SENTINEL not in t_w2
    assert distill._TEACHER_WAVE3_SENTINEL in t_w3
    for tok in (
        "hsum.f32x8",
        "hsum.f32x4",
        "hsum.i32x8",
        "hsum.i32x4",
        "unpack_u4.i32x8",
        "unpack_u4_lo.i32x4",
        "unpack_u4_hi.i32x4",
        "load_u8x8.i32x8",
        "load16.f32x8",
        "store16.f32x8",
    ):
        assert tok in t_w3, f"Missing Wave-3 op {tok}"

    task = _make_dummy_train_task(prob_id="w3_t0", fn_name="unit_w3_fn_0")
    buggy_body = "entry:\n  %r: i64 = sub.i64 %a, %b\n  ret %r"
    fixed_body = "entry:\n  %r: i64 = add.i64 %a, %b\n  ret %r"

    def _eval(_rec: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
        if "add.i64" in body:
            return (
                OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=1, cases_total=1, passing_case_ids=("c0",), reason="ok"),
                PerfSummary(measured=False, reason="no_bench"),
            )
        return (
            OracleSummary(
                compile_ok=True,
                oracle_ok=False,
                cases_passed=0,
                cases_total=1,
                first_failure=OracleCaseFailure("c0", "a=2,b=3", expected=5, actual=-1, abs_err=6.0),
                reason="mismatch_0/1",
            ),
            PerfSummary(measured=False, reason="not_parity"),
        )

    def _reply(msgs: list[dict[str, str]], _hdr: str, do_sample: bool, idx: int) -> str:
        if "Engineering State" in msgs[1]["content"]:
            return f"```rig\n{fixed_body}\n```"
        # Turn 1: greedy passes (gold), sampled fails (triggers Turn-2 repair!)
        return f"```rig\n{fixed_body}\n```" if not do_sample else f"```rig\n{buggy_body}\n```"

    outputs: dict[bool, list[dict[str, Any]]] = {}
    teachers: dict[bool, _ScriptedTeacher] = {}
    for w3 in (False, True):
        teacher = _ScriptedTeacher(_reply)
        teachers[w3] = teacher
        out_p = tmp_path / f"out_w3_{w3}.jsonl"
        distill.run_distillation(
            [task],
            teacher=teacher,
            eval_fn=_eval,
            out_jsonl=out_p,
            state_file=tmp_path / f"state_w3_{w3}.json",
            k_turn1=2,
            k_turn2=1,
            batch_size=2,
            workers=2,
            wave3_ops=w3,
        )
        rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        outputs[w3] = rows

    # Teacher received Wave-3 block ONLY when wave3_ops=True
    assert distill._TEACHER_WAVE3_SENTINEL not in teachers[False].recorded_calls[0]["messages_list"][0][0]["content"]
    assert distill._TEACHER_WAVE3_SENTINEL in teachers[True].recorded_calls[0]["messages_list"][0][0]["content"]

    # Student rows emitted (gold, full_repair, localized_patch) are 100% identical regardless of --wave3-ops
    assert {r["subkind"] for r in outputs[False]} == {"gold", "full_repair", "localized_patch"}
    assert [r["messages"] for r in outputs[False]] == [r["messages"] for r in outputs[True]]
    for r in outputs[True]:
        assert r["messages"][0]["content"] == _SYSTEM_PROMPT_V3_COMPACT
        for m in r["messages"]:
            assert distill._TEACHER_WAVE2_SENTINEL not in m["content"]
            assert distill._TEACHER_WAVE3_SENTINEL not in m["content"]


# ---------------------------------------------------------------------------
# 3. Dual Turn-2 Synthesis, Anti-Copy-Anchoring & Real Wave-2 `rigc` Oracle
# ---------------------------------------------------------------------------


def test_dual_turn2_synthesis_rejects_alpha_equiv_and_verifies_rigpatch_with_real_rigc(
    tmp_path: Path,
) -> None:
    # Build a real v7.1 train task (strictly train split)
    v71_specs = generate_v71_specs(seed=20261203, per_family=1, families=(sorted(TRAIN_FAMILIES)[0],))
    spec = v71_specs[0]
    rec = spec.to_rlvr_record()
    ref_body = spec.reference_body.strip()

    # Construct a realistic compiling-but-wrong body by mutating a numeric literal in ref_body
    # (e.g. `15:i64` -> `7:i64` or `1:i64` -> `2:i64` or `0.0:f32` -> `1.0:f32`).
    buggy_body = None
    for pat, rep in [
        ("15:i64", "7:i64"),
        ("8:i64", "6:i64"),
        ("1:i64", "2:i64"),
        ("0.0:f32", "1.0:f32"),
    ]:
        if pat in ref_body:
            buggy_body = ref_body.replace(pat, rep, 1)
            break
    assert buggy_body is not None and buggy_body != ref_body

    # Also build an alpha-equivalent cosmetic rename of `buggy_body` (rename a defined SSA var)
    var_matches = re.findall(r"^\s+(%[A-Za-z_][A-Za-z0-9_]*)\s*:", buggy_body, re.M)
    assert var_matches
    target_v = var_matches[0]
    alpha_renamed_buggy = re.sub(
        rf"{re.escape(target_v)}(?![A-Za-z0-9_])",
        f"{target_v}_renamed_noop",
        buggy_body,
    )
    assert alpha_renamed_buggy != buggy_body
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    assert distill.bodies_alpha_equivalent(buggy_body, alpha_renamed_buggy, fn_params)

    has_real_rigc = WAVE2_RIGC.is_file()
    budget = BudgetCap()

    if has_real_rigc:
        def _eval(r: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
            return evaluate_task_candidate(
                r,
                body,
                rigc_bin=WAVE2_RIGC,
                spirv_val_bin=None,
                budget=budget,
                measure_perf_if_parity=False,
            )
    else:
        def _eval(_r: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
            if body.strip() == ref_body:
                return (
                    OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=2, cases_total=2, passing_case_ids=("c0", "c1"), reason="ok"),
                    PerfSummary(measured=False, reason="no_bench"),
                )
            return (
                OracleSummary(
                    compile_ok=True,
                    oracle_ok=False,
                    cases_passed=0,
                    cases_total=2,
                    first_failure=OracleCaseFailure("c0", expected=1.0, actual=0.5, abs_err=0.5),
                    reason="mismatch_0/2",
                ),
                PerfSummary(measured=False, reason="not_parity"),
            )

    # Confirm real `rigc` oracle rejects buggy_body and passes ref_body
    o_bug, p_bug = _eval(rec, buggy_body)
    o_ref, p_ref = _eval(rec, ref_body)
    assert o_bug.compile_ok and not o_bug.oracle_ok, f"Expected compiling failing mutant, got {o_bug}"
    assert o_ref.compile_ok and o_ref.oracle_ok, f"Expected passing ref, got {o_ref}"

    # 1. Direct anti-copy-anchoring check: alpha-renamed copy MUST be rejected
    noop_rows, noop_stats = distill.synthesize_verified_dual_repairs(
        rec,
        buggy_body,
        o_bug,
        p_bug,
        alpha_renamed_buggy,
        source_tag="teacher_turn1",
        eval_fn=_eval,
    )
    assert noop_rows == []
    assert noop_stats["rejected_alpha_equiv_repairs"] == 1

    # 2. Full end-to-end Turn-1 fail -> Turn-2 repair via `run_distillation`
    def _reply(msgs: list[dict[str, str]], _hdr: str, do_sample: bool, idx: int) -> str:
        # Turn 2 repair prompt contains Engineering State
        if "Engineering State" in msgs[1]["content"]:
            # Greedy emits alpha-renamed buggy (must be rejected), sampled emits true fix!
            return f"```rig\n{alpha_renamed_buggy}\n```" if not do_sample else f"```rig\n{ref_body}\n```"
        # Turn 1: always emits compiling-but-wrong buggy_body
        return f"```rig\n{buggy_body}\n```"

    teacher = _ScriptedTeacher(_reply)
    out_p = tmp_path / "dual_out.jsonl"
    sum_p = tmp_path / "dual_summary.json"
    summary = distill.run_distillation(
        [rec],
        teacher=teacher,
        eval_fn=_eval,
        out_jsonl=out_p,
        state_file=tmp_path / "dual_state.json",
        summary_out=sum_p,
        k_turn1=2,
        k_turn2=2,
        batch_size=1,
        workers=2,
    )

    assert summary["turn1_attempted"] == 1
    assert summary["turn1_solved"] == 0
    assert summary["turn2_attempted"] == 1
    assert summary["turn2_repaired"] == 1
    assert summary["gold_rows"] == 0
    assert summary["full_repair_rows"] == 1
    assert summary["rigpatch_rows"] == 1
    assert sum_p.is_file()

    rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    by_sub = {r["subkind"]: r for r in rows}
    assert set(by_sub.keys()) == {"full_repair", "localized_patch"}

    # Check full_repair record
    fr = by_sub["full_repair"]
    assert fr["messages"][0]["content"] == _SYSTEM_PROMPT_V3_COMPACT
    assert fr["messages"][2]["content"] == f"```rig\n{ref_body}\n```"
    assert distill._TEACHER_WAVE2_SENTINEL not in fr["messages"][1]["content"]

    # Check localized_patch (`rigpatch`) record
    lp = by_sub["localized_patch"]
    assert lp["messages"][0]["content"] == _SYSTEM_PROMPT_V3_COMPACT
    assert LOCALIZED_PATCH_INSTRUCTIONS in lp["messages"][1]["content"]
    assert "L 1:" in lp["messages"][1]["content"] or "L1:" in lp["messages"][1]["content"]
    patch_reply = lp["messages"][2]["content"]
    assert patch_reply.startswith("```rigpatch\n") and patch_reply.endswith("\n```")

    # Independent round-trip check + real `rigc` execution of the patched body!
    pa = apply_localized_patch(buggy_body, patch_reply, fn_params=fn_params, allow_full_rewrite_fallback=False)
    assert pa.ok and pa.edit_mode == "localized_patch" and pa.patched_body is not None
    assert pa.patched_body.strip() == ref_body
    o_patched, _ = _eval(rec, pa.patched_body)
    assert o_patched.compile_ok and o_patched.oracle_ok


def test_student_failures_jsonl_ingestion_and_compile_error_rigpatch(tmp_path: Path) -> None:
    task = _make_dummy_train_task(prob_id="sf_t0", fn_name="unit_sf_add_0")
    compile_err_body = "entry:\n  %r: i64 = badop.i64 %a, %b\n  ret %r"
    fixed_body = "entry:\n  %r: i64 = add.i64 %a, %b\n  ret %r"

    sf_path = tmp_path / "student_failures.jsonl"
    _write_jsonl(
        sf_path,
        [
            {
                "task_id": "sf_t0",
                "fn_name": "unit_sf_add_0",
                "family": "quant_nib_dot",
                "split": "train",
                "failed_body": compile_err_body,
                "oracle": {
                    "compile_ok": False,
                    "oracle_ok": False,
                    "cases_passed": 0,
                    "cases_total": 1,
                    "compile_error": "unknown opcode badop.i64",
                    "compile_error_code": "unknown_op",
                    "failing_line": 2,
                    "reason": "compile_fail",
                },
            }
        ],
    )
    loaded_sf = distill.load_student_failures_jsonl(sf_path)
    assert "sf_t0" in loaded_sf and len(loaded_sf["sf_t0"]) == 1

    def _eval(_rec: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
        ok = "add.i64" in body
        return (
            OracleSummary(compile_ok=ok, oracle_ok=ok, cases_passed=1 if ok else 0, cases_total=1, reason="ok" if ok else "compile_fail"),
            PerfSummary(measured=False, reason="no_bench"),
        )

    teacher = _ScriptedTeacher(lambda _m, _h, _s, _i: f"```rig\n{fixed_body}\n```")
    out_p = tmp_path / "sf_out.jsonl"
    summary = distill.run_distillation(
        [task],
        teacher=teacher,
        eval_fn=_eval,
        out_jsonl=out_p,
        state_file=tmp_path / "sf_state.json",
        student_failures=loaded_sf,
        k_turn1=1,
        k_turn2=1,
        batch_size=1,
        workers=1,
    )
    # Turn 1 passed -> 1 gold row; harvested 7B student failure repaired -> 1 full_repair + 1 rigpatch
    assert summary["gold_rows"] == 1
    assert summary["turn2_repaired"] == 1
    assert summary["full_repair_rows"] == 1
    assert summary["rigpatch_rows"] == 1

    rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lp = [r for r in rows if r["subkind"] == "localized_patch"][0]
    assert lp["parent_source"] == "student_7b"
    assert LOCALIZED_PATCH_INSTRUCTIONS in lp["messages"][1]["content"]
    assert "L 2:" in lp["messages"][1]["content"] or "L2:" in lp["messages"][1]["content"]
    pa = apply_localized_patch(compile_err_body, lp["messages"][2]["content"], allow_full_rewrite_fallback=False)
    assert pa.ok and pa.patched_body is not None and pa.patched_body.strip() == fixed_body


# ---------------------------------------------------------------------------
# 4. Resumable Per-Batch Checkpointing (`--resume`) & Crash Recovery
# ---------------------------------------------------------------------------


def test_resumable_batch_checkpointing_skips_completed_and_deduplicates(tmp_path: Path) -> None:
    tasks = [
        _make_dummy_train_task(prob_id=f"res_t{i}", fn_name=f"unit_res_fn_{i}")
        for i in range(4)
    ]
    good_body = "entry:\n  %r: i64 = add.i64 %a, %b\n  ret %r"

    def _eval(_rec: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
        ok = "add.i64" in body
        return (
            OracleSummary(compile_ok=ok, oracle_ok=ok, cases_passed=1 if ok else 0, cases_total=1, reason="ok"),
            PerfSummary(measured=False, reason="no_bench"),
        )

    out_p = tmp_path / "res_out.jsonl"
    state_p = tmp_path / "res_state.json"

    # Phase 1: run first 2 tasks (batch_size=2)
    t1 = _ScriptedTeacher(lambda _m, _h, _s, _i: f"```rig\n{good_body}\n```")
    s1 = distill.run_distillation(
        tasks[:2],
        teacher=t1,
        eval_fn=_eval,
        out_jsonl=out_p,
        state_file=state_p,
        batch_size=2,
        k_turn1=1,
        k_turn2=0,
        workers=2,
        resume=False,
    )
    assert s1["tasks_completed"] == 2
    assert s1["gold_rows"] == 2

    # Simulate an uncommitted crash tail appended to out_jsonl before state commit
    with out_p.open("a", encoding="utf-8") as fh:
        fh.write('{"partial_uncommitted_garbage": true}\n')

    # Phase 2: resume over ALL 4 tasks -> must truncate garbage, skip res_t0/res_t1, run ONLY res_t2/res_t3
    t2 = _ScriptedTeacher(lambda _m, _h, _s, _i: f"```rig\n{good_body}\n```")
    s2 = distill.run_distillation(
        tasks,
        teacher=t2,
        eval_fn=_eval,
        out_jsonl=out_p,
        state_file=state_p,
        batch_size=2,
        k_turn1=1,
        k_turn2=0,
        workers=2,
        resume=True,
    )
    assert s2["tasks_completed"] == 4
    assert s2["gold_rows"] == 4
    # Teacher t2 saw ONLY the 2 remaining tasks!
    seen_headers = [h for c in t2.recorded_calls for h in c["headers"]]
    assert len(seen_headers) == 2
    assert all("unit_res_fn_2" in h or "unit_res_fn_3" in h for h in seen_headers)

    rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 4
    assert [r["task_id"] for r in rows] == ["res_t0", "res_t1", "res_t2", "res_t3"]

    # Phase 3: resume again when already complete -> 0 teacher calls, 0 duplicate rows
    t3 = _ScriptedTeacher(lambda _m, _h, _s, _i: f"```rig\n{good_body}\n```")
    s3 = distill.run_distillation(
        tasks,
        teacher=t3,
        eval_fn=_eval,
        out_jsonl=out_p,
        state_file=state_p,
        batch_size=2,
        k_turn1=1,
        k_turn2=0,
        workers=2,
        resume=True,
    )
    assert len(t3.recorded_calls) == 0
    assert s3["gold_rows"] == 4
    rows_after = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows_after) == 4


# ---------------------------------------------------------------------------
# 5. CLI Flags, Lazy GPU Imports & `--build-bank` Train-Only Sanity
# ---------------------------------------------------------------------------


def test_lazy_imports_and_cli_parser_and_build_bank() -> None:
    # Importing `colab_distill_32b_v73` must NOT eagerly import torch / transformers / bitsandbytes
    for mod in ("torch", "transformers", "bitsandbytes"):
        assert mod not in sys.modules, f"{mod} should be lazily imported only inside HFConstrainedTeacher"

    ap = distill.build_arg_parser()
    ns_q4 = ap.parse_args(
        [
            "--build-bank",
            "--quant-4bit",
            "--wave3-ops",
            "--batch-size", "4",
            "--k-turn1", "6",
            "--k-turn2", "4",
            "--max-gold-per-task", "2",
            "--out", "/tmp/x.jsonl",
            "--resume",
        ]
    )
    assert ns_q4.model == "Qwen/Qwen2.5-Coder-32B-Instruct"
    assert ns_q4.quant_4bit is True
    assert ns_q4.wave3_ops is True
    assert ns_q4.resume is True
    assert ns_q4.batch_size == 4

    ns_bf16 = ap.parse_args(
        [
            "--model", "Qwen/Qwen2.5-Coder-14B-Instruct",
            "--bf16",
            "--bank-jsonl", "/tmp/bank.jsonl",
            "--out", "/tmp/x.jsonl",
        ]
    )
    assert ns_bf16.model == "Qwen/Qwen2.5-Coder-14B-Instruct"
    assert ns_bf16.quant_4bit is False

    # `--build-bank` produces strictly train-only v7.1 + v7.2 tasks with zero val families
    built = distill.build_fresh_train_bank(seed=20261203, v71_per_family=1, v72_per_family=1)
    assert len(built) > 0
    assert all(r["split"] == "train" for r in built)
    assert {r["family"] for r in built}.isdisjoint(_VAL_FAMILIES_EXPECTED)


def test_max_gold_per_task_deduplicates_alpha_equiv_and_ranks_shortest_or_fastest() -> None:
    # Fresh task: prefer shortest distinct non-alpha-equivalent bodies
    fresh_rec = _make_dummy_train_task(prob_id="g_fresh", fn_name="unit_g_fresh_0", is_opt=False)
    o_ok = OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=1, cases_total=1, reason="ok")
    p_none = PerfSummary(measured=False, reason="no_bench")

    short_a = "entry:\n  %r: i64 = add.i64 %a, %b\n  ret %r"
    short_a_rename = "entry:\n  %sum_renamed: i64 = add.i64 %a, %b\n  ret %sum_renamed"
    med_b = "entry:\n  %t: i64 = add.i64 %a, 0:i64\n  %r: i64 = add.i64 %t, %b\n  ret %r"
    long_c = (
        "entry:\n  %t1: i64 = add.i64 %a, 0:i64\n  %t2: i64 = add.i64 %b, 0:i64\n"
        "  %r: i64 = add.i64 %t1, %t2\n  ret %r"
    )
    picked_fresh = distill._pick_distinct_gold(
        fresh_rec,
        [(long_c, o_ok, p_none), (short_a_rename, o_ok, p_none), (short_a, o_ok, p_none), (med_b, o_ok, p_none)],
        max_gold=2,
    )
    assert len(picked_fresh) == 2
    assert picked_fresh[0][0] in (short_a, short_a_rename)
    assert picked_fresh[1][0] == med_b

    # Opt-pair task: reject alpha-equiv to baseline, prefer fastest speedup_x!
    opt_rec = _make_dummy_train_task(
        prob_id="g_opt", fn_name="unit_g_opt_0", family="opt_avx2_dot_vec8", is_opt=True
    )
    opt_rec["baseline_body"] = short_a
    opt_rec["bench_driver"] = "dummy"
    p_fast = PerfSummary(measured=True, speedup_x=3.1, speedup_ci_low=2.9, noise_verified=True, reason="ok")
    p_mid = PerfSummary(measured=True, speedup_x=1.8, speedup_ci_low=1.6, noise_verified=True, reason="ok")

    assert not distill.is_passing_solution(opt_rec, short_a_rename, o_ok, p_fast)
    assert distill.is_passing_solution(opt_rec, long_c, o_ok, p_fast)

    picked_opt = distill._pick_distinct_gold(
        opt_rec,
        [(med_b, o_ok, p_mid), (long_c, o_ok, p_fast)],
        max_gold=1,
    )
    assert len(picked_opt) == 1
    assert picked_opt[0][0] == long_c  # Fastest wins even though longer!


def test_non_roundtrip_rigpatch_is_rejected_without_blocking_full_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _make_dummy_train_task(prob_id="rt_bad", fn_name="unit_rt_bad_0")
    failed = "entry:\n  %r: i64 = sub.i64 %a, %b\n  ret %r"
    fixed = "entry:\n  %r: i64 = add.i64 %a, %b\n  ret %r"
    o_fail = OracleSummary(compile_ok=True, oracle_ok=False, cases_passed=0, cases_total=1, reason="mismatch_0/1")
    p_fail = PerfSummary(measured=False, reason="not_parity")

    # Force a broken hunk that cannot apply cleanly
    monkeypatch.setattr(distill, "extract_minimal_patch_hunks", lambda _a, _b: "@@ REPLACE\n  NONEXISTENT\n@@ WITH\n  X\n@@ END")
    rows, stats = distill.synthesize_verified_dual_repairs(
        rec, failed, o_fail, p_fail, fixed, source_tag="teacher_turn1"
    )
    assert len(rows) == 1
    assert rows[0]["subkind"] == "full_repair"
    assert stats["full_repair_rows"] == 1
    assert stats["rigpatch_rows"] == 0
    assert stats["rejected_non_roundtrip_patches"] == 1

