"""Unit tests for v7.3 Stateful Iterative Engineering infrastructure.

Covers:
1. Deterministic Rig IR Static/Differential Profiler (`ir_profiler.py`)
2. Localized SSA Patch Protocol & Minimal Hunk Extraction (`ssa_patch.py`)
3. Persistent Candidate Lineage, Correctness-First Retention, Interleaved Noise-Aware
   Benchmarking, Progressive Escalation (L1->L2->L3), Adaptive Branch Pruning,
   Compute-Efficiency Metrics, Trajectory-Level Credit Assignment, and
   Strict Eval-Leakage Isolation (`iterative_engineer.py`)
4. Controlled 4-arm Ablation Runner under matched token/wall-clock caps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from rigai.ir_profiler import (
    format_concise_profile,
    format_differential_profile,
    profile_rig_body,
)
from rigai.iterative_engineer import (
    BudgetCap,
    CandidateLineage,
    OracleCaseFailure,
    OracleSummary,
    PerfSummary,
    build_progressive_feedback,
    compute_engineering_metrics,
    compute_trajectory_credit,
    export_authentic_trajectories,
    summarize_interleaved_ratios,
)
from rigai.ssa_patch import (
    apply_localized_patch,
    extract_minimal_patch_hunks,
    format_numbered_rig_body,
)


_SCALAR_LOOP_BODY = """\
entry:
  br loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %done: bool = ge.i64 %i, %n
  br %done, exit, body
body:
  %stride: i64 = mul.i64 4:i64, 1:i64
  %off: i64 = mul.i64 %i, %stride
  %pa: i64 = add.i64 %a, %off
  %va: f32 = load.f32 %pa
  %inv: f32 = div.f32 1.0:f32, %scale
  %scaled: f32 = mul.f32 %va, %inv
  %acc2: f32 = add.f32 %acc, %scaled
  %ni: i64 = add.i64 %i, 1:i64
  br loop(%ni, %acc2)
exit:
  ret %acc"""

_SIMD_HOISTED_BODY = """\
entry:
  %inv: f32 = div.f32 1.0:f32, %scale
  %vinv: f32x8 = splat.f32x8 %inv
  %vacc0: f32x8 = splat.f32x8 0.0:f32
  br loop(0:i64, %vacc0)
loop(%i: i64, %vacc: f32x8):
  %done: bool = ge.i64 %i, %n
  br %done, exit, body
body:
  %off: i64 = mul.i64 %i, 4:i64
  %pa: i64 = add.i64 %a, %off
  %va: f32x8 = loadu.f32x8 %pa
  %prod: f32x8 = mul.f32x8 %va, %vinv
  %vacc2: f32x8 = add.f32x8 %vacc, %prod
  %ni: i64 = add.i64 %i, 8:i64
  br loop(%ni, %vacc2)
exit:
  %sum: f32 = hsum.f32 %vacc
  ret %sum"""


def test_ir_profiler_detects_loops_invariants_expensive_ops_and_simd_delta() -> None:
    p_base = profile_rig_body(_SCALAR_LOOP_BODY)
    p_opt = profile_rig_body(_SIMD_HOISTED_BODY)

    assert p_base.loop_count == 1
    assert p_base.loop_simd_ops == 0
    assert p_base.loop_expensive_ops == 1  # div.f32 inside loop!
    assert len(p_base.loop_invariant_lines) >= 2  # %stride and %inv are hoistable!

    assert p_opt.loop_count == 1
    assert p_opt.loop_simd_ops >= 3  # loadu.f32x8, mul.f32x8, add.f32x8
    assert p_opt.loop_expensive_ops == 0  # div.f32 hoisted out of loop!
    assert p_opt.simd_ratio_in_loops > 0.3

    concise = format_concise_profile(
        p_base, speedup_x=0.965, min_speedup_x=1.05, base_ms=10.0, cand_ms=10.36
    )
    assert "0.965x" in concise
    assert "hoistable" in concise
    assert "0 SIMD ops" in concise

    diff_txt = format_differential_profile(
        p_base, p_opt, parent_speedup_x=0.965, cand_speedup_x=4.20, cand_body=_SIMD_HOISTED_BODY
    )
    assert "loop_expensive: 1->0 (-1)" in diff_txt
    assert "loop_simd: 0->" in diff_txt


def test_ssa_patch_localized_hunks_and_minimal_roundtrip() -> None:
    buggy = _SCALAR_LOOP_BODY.replace("4:i64", "8:i64")
    patch = (
        "```rigpatch\n"
        "@@ REPLACE\n"
        "  %stride: i64 = mul.i64 8:i64, 1:i64\n"
        "@@ WITH\n"
        "  %stride: i64 = mul.i64 4:i64, 1:i64\n"
        "@@ END\n"
        "```"
    )
    res = apply_localized_patch(
        buggy, patch, fn_params=(("%a", "i64"), ("%n", "i64"), ("%scale", "f32"))
    )
    assert res.ok
    assert res.edit_mode == "localized_patch"
    assert res.hunks_applied == 1
    assert res.lines_changed == 1
    assert res.lines_preserved >= 14
    assert res.patched_body == _SCALAR_LOOP_BODY
    assert not res.alpha_equivalent

    # Round-trip minimal hunk extractor
    extracted = extract_minimal_patch_hunks(buggy, _SCALAR_LOOP_BODY)
    res2 = apply_localized_patch(buggy, f"```rigpatch\n{extracted}\n```")
    assert res2.ok and res2.patched_body == _SCALAR_LOOP_BODY

    # Line-range patch preserves indentation
    numbered = format_numbered_rig_body(buggy)
    assert "L 7:" in numbered or "L7:" in numbered
    lr_patch = "```rigpatch\n@@ L7\n%stride: i64 = mul.i64 4:i64, 1:i64\n@@ END\n```"
    res3 = apply_localized_patch(buggy, lr_patch)
    assert res3.ok and res3.patched_body == _SCALAR_LOOP_BODY

    # Ambiguous or missing hunks rejected cleanly
    bad = apply_localized_patch(
        buggy, "```rigpatch\n@@ REPLACE\n  %nope: i64 = add.i64 1:i64, 2:i64\n@@ WITH\n  ret\n@@ END\n```"
    )
    assert not bad.ok and "not found" in (bad.error or "")

    # Alpha-rename detected as alpha_equivalent!
    renamed = _SCALAR_LOOP_BODY.replace("%acc2", "%acc_next")
    pa_ren = apply_localized_patch(
        _SCALAR_LOOP_BODY,
        f"```rig\n{renamed}\n```",
        fn_params=(("%a", "i64"), ("%n", "i64"), ("%scale", "f32")),
    )
    assert pa_ren.ok and pa_ren.edit_mode == "full_rewrite" and pa_ren.alpha_equivalent


def test_interleaved_noise_aware_perf_rejects_jitter_and_accepts_stable_gain() -> None:
    # Jittery 1.06x median where 1 pair drops to 0.96x -> ci_low < 1.02x -> rejected!
    jitter = summarize_interleaved_ratios(
        [10.0, 10.0, 10.0, 10.0, 10.0],
        [9.4, 9.4, 10.4, 9.4, 10.2],
        min_speedup_x=1.05,
        noise_floor_x=1.02,
    )
    assert jitter.measured
    assert jitter.speedup_x is not None and jitter.speedup_x >= 1.05
    assert not jitter.noise_verified

    # Stable 1.35x across all 5 interleaved pairs -> verified!
    stable = summarize_interleaved_ratios(
        [10.0, 10.1, 9.9, 10.0, 10.2],
        [7.4, 7.5, 7.3, 7.4, 7.5],
        min_speedup_x=1.05,
        noise_floor_x=1.02,
    )
    assert stable.measured and stable.noise_verified and (stable.speedup_x or 0.0) > 1.30


def test_lineage_retention_progressive_escalation_adaptive_pruning_and_trajectory_credit(
    tmp_path: Path,
) -> None:
    params = (("%a", "i64"), ("%n", "i64"), ("%scale", "f32"))
    base_o = OracleSummary(
        compile_ok=True,
        oracle_ok=False,
        cases_passed=1,
        cases_total=2,
        passing_case_ids=("k64",),
        max_abs_err=0.50,
        first_failure=OracleCaseFailure("k128", "n=128", 2.0, 1.5, 0.50, 0.75),
        runtime_trace="iter0: %i=0 %acc=0.0",
    )
    lin = CandidateLineage(
        task_id="test_opt_0",
        fn_name="opt_test_fn",
        fn_params=params,
        baseline_body=_SCALAR_LOOP_BODY,
        baseline_oracle=base_o,
        split="train",
        family="opt_hoist_nib_dot",
        budget=BudgetCap(max_total_tokens=4000, max_wall_clock_s=60.0, max_iterations=8, max_stagnant_steps=2),
    )

    # Child c1 regresses k64 to pass k128 -> MUST be flagged as regression & zero positive progress!
    reg_o = OracleSummary(
        compile_ok=True,
        oracle_ok=False,
        cases_passed=1,
        cases_total=2,
        passing_case_ids=("k128",),
        max_abs_err=0.10,
        first_failure=OracleCaseFailure("k64", "n=64", 1.0, 0.9, 0.10, 0.90),
    )
    c1 = lin.add_candidate(
        "c0",
        _SCALAR_LOOP_BODY.replace("1.0:f32", "2.0:f32"),
        reg_o,
        perf=PerfSummary(measured=True, speedup_x=5.0, noise_verified=True),  # MUST be ignored!
        prompt_tokens=200,
        completion_tokens=100,
        wall_ms=1000.0,
    )
    assert c1.retention is not None and c1.retention.regressed_case_ids == ("k64",)
    assert not c1.measurable_progress
    assert not c1.perf.measured  # Strict correctness-first gating!

    # Second stagnant step on branch b1 -> terminates b1!
    c2 = lin.add_candidate(
        c1.node_id,
        _SCALAR_LOOP_BODY.replace("1.0:f32", "3.0:f32"),
        reg_o,
        prompt_tokens=200,
        completion_tokens=100,
        wall_ms=1000.0,
    )
    assert c2.stagnant_streak == 2 and c2.branch_terminated

    # Branch b2 (from root c0): achieves 100% parity at 0.965x (exact Rung-3 scenario!)
    parity_slow_body = _SCALAR_LOOP_BODY.replace("mul.i64 4:i64, 1:i64", "add.i64 4:i64, 0:i64")
    parity_o = OracleSummary(
        compile_ok=True,
        oracle_ok=True,
        cases_passed=2,
        cases_total=2,
        passing_case_ids=("k64", "k128"),
        max_abs_err=1e-6,
    )
    slow_perf = PerfSummary(
        measured=True, speedup_x=0.965, speedup_ci_low=0.95, base_median_ms=10.0, cand_median_ms=10.36, noise_verified=False
    )
    c3 = lin.add_candidate(
        "c0",
        parity_slow_body,
        parity_o,
        perf=slow_perf,
        edit_mode="localized_patch",
        lines_changed=1,
        lines_preserved=15,
        prompt_tokens=250,
        completion_tokens=80,
        wall_ms=1200.0,
    )
    assert c3.measurable_progress and c3.progress_reason == "achieved_full_parity"
    assert not c3.promoted
    # Scheduler MUST select c3 (parity-passing) over terminated branch b1!
    assert lin.select_next_parent().node_id == c3.node_id

    # Level-1 progressive feedback on c3 should be concise (no differential profile yet)
    lvl1, fb1 = build_progressive_feedback(c3, parent=lin.root, localized_patch=True, profile_guided=True)
    assert lvl1 == "L1_concise"
    assert "0.965x" in fb1 and "Differential IR Profile" not in fb1

    # Child c4 builds on c3 to hoist & vectorize -> 4.2x noise-verified promotion!
    fast_perf = PerfSummary(
        measured=True, speedup_x=4.20, speedup_ci_low=4.05, base_median_ms=10.0, cand_median_ms=2.38, noise_verified=True
    )
    c4 = lin.add_candidate(
        c3.node_id,
        _SIMD_HOISTED_BODY,
        parity_o,
        perf=fast_perf,
        edit_mode="profile_guided_patch",
        lines_changed=6,
        lines_preserved=6,
        prompt_tokens=300,
        completion_tokens=120,
        wall_ms=1500.0,
    )
    assert c4.measurable_progress and c4.promoted
    assert lin.promoted_node_id == c4.node_id

    # Level-3 escalation on depth>=2 parity node includes differential IR profile
    lvl3, fb3 = build_progressive_feedback(c4, parent=c3, localized_patch=True, profile_guided=True)
    assert lvl3 == "L3_diff_profile"
    assert "Differential IR Profile" in fb3

    # Trajectory-level credit assignment: c3 (0.965x parity) gets strong discounted credit from c4 (4.2x)!
    credits = compute_trajectory_credit(lin, c4.node_id, gamma=0.85)
    assert len(credits) == 2
    assert credits[0].node_id == c3.node_id
    assert credits[0].step_delta > 0.0
    assert credits[0].terminal_return_credit > 0.40  # Discounted terminal credit for enabling 4.2x!
    assert credits[1].node_id == c4.node_id and credits[1].total_credit > 0.50

    # Metrics check
    m = compute_engineering_metrics([lin])
    assert m.tasks_parity_achieved == 1 and m.tasks_promoted == 1
    assert m.verified_improvements_total == 2  # c3 parity + c4 speedup
    assert m.cumulative_verified_speedup_gain == pytest.approx(3.2, abs=0.05)
    assert m.verified_improvements_per_minute > 0
    assert m.verified_improvements_per_10k_tokens > 0
    assert m.frontier_intervention_rate == 0.0

    # Authentic trajectory export works on train, HARD-BLOCKS val & riginfer_*!
    out_p = tmp_path / "traj.jsonl"
    n_exp = export_authentic_trajectories([lin], out_p)
    assert n_exp >= 2
    rows = [json.loads(ln) for ln in out_p.read_text().splitlines()]
    assert all(r["eval_contaminated_do_not_train"] is False for r in rows)

    val_lin = CandidateLineage(
        task_id="val_1",
        fn_name="opt_val_avx2",
        fn_params=params,
        baseline_body=_SCALAR_LOOP_BODY,
        baseline_oracle=base_o,
        split="val",
        family="opt_val_avx2_scale_relu",
    )
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        export_authentic_trajectories([val_lin], out_p)


def test_ablation_runner_enforces_matched_budget_across_all_4_arms() -> None:
    import ablate_v73_iterative as abl

    rec = {
        "prob_id": "mock_opt_0",
        "fn_name": "mock_opt_fn",
        "params": [["%a", "i64"], ["%n", "i64"], ["%scale", "f32"]],
        "ret": "f32",
        "effects": [],
        "contract": "Optimize scaled sum.",
        "acceptance_desc": "Exact parity + speedup",
        "baseline_body": _SCALAR_LOOP_BODY,
        "is_optimization_pair": True,
        "split": "val",
        "family": "mock_val",
    }
    budget = BudgetCap(max_total_tokens=900, max_wall_clock_s=30.0, max_iterations=4, max_stagnant_steps=2)

    def mock_eval(_rec, body):
        if "loadu.f32x8" in body:
            return (
                OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=2, cases_total=2, passing_case_ids=("c0", "c1"), max_abs_err=0.0),
                PerfSummary(measured=True, speedup_x=4.0, speedup_ci_low=3.8, noise_verified=True),
            )
        return (
            OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=2, cases_total=2, passing_case_ids=("c0", "c1"), max_abs_err=0.0),
            PerfSummary(measured=True, speedup_x=0.98, speedup_ci_low=0.96, noise_verified=False),
        )

    def mock_gen(msgs, **kw):
        user = msgs[-1]["content"]
        # Profile-guided arm receives concise IR profile ("0 SIMD ops") and emits SIMD upgrade!
        if "0 SIMD ops" in user:
            return f"```rig\n{_SIMD_HOISTED_BODY}\n```", 150, 120, 500.0
        return f"```rig\n{_SCALAR_LOOP_BODY}\n```", 150, 120, 500.0

    results = {}
    for arm in abl.ARMS:
        lin = abl.run_arm_on_task(arm, rec, generate_fn=mock_gen, eval_fn=mock_eval, budget=budget)
        assert lin.total_tokens <= budget.max_total_tokens + 300
        results[arm] = compute_engineering_metrics([lin])

    assert results["single_turn"].tasks_promoted == 0
    assert results["profile_guided_opt"].tasks_promoted == 1
    assert results["profile_guided_opt"].verified_improvements_per_10k_tokens > 0


def test_v73_trajectory_dataset_builder_and_eval_isolation(tmp_path: Path) -> None:
    import py_compile
    from rigai.v73_trajectory_dataset import build_v73_sft_from_authentic_trajectories

    # Verify multi-turn RLVR trainer compiles cleanly
    py_compile.compile(str(ROOT / "scripts" / "train_v73_multiturn_rlvr.py"), doraise=True)

    params = (("%a", "i64"), ("%n", "i64"), ("%scale", "f32"))
    buggy = _SCALAR_LOOP_BODY.replace("4:i64", "8:i64")
    base_o = OracleSummary(
        compile_ok=True, oracle_ok=False, cases_passed=1, cases_total=2, passing_case_ids=("c0",)
    )
    lin = CandidateLineage(
        task_id="train_opt_0",
        fn_name="train_scale_sum",
        fn_params=params,
        baseline_body=buggy,
        baseline_oracle=base_o,
        split="train",
        family="opt_hoist_nib_dot",
    )
    ok_o = OracleSummary(
        compile_ok=True, oracle_ok=True, cases_passed=2, cases_total=2, passing_case_ids=("c0", "c1")
    )
    lin.add_candidate(
        "c0",
        _SCALAR_LOOP_BODY,
        ok_o,
        perf=PerfSummary(measured=True, speedup_x=1.40, speedup_ci_low=1.32, noise_verified=True),
        edit_mode="localized_patch",
        diagnostics_text="First failure [c1]: expected=2.0 got=1.0 ratio=0.5x",
    )
    traj_p = tmp_path / "traj.jsonl"
    export_authentic_trajectories([lin], traj_p)

    bank_p = tmp_path / "bank.jsonl"
    bank_p.write_text(
        json.dumps(
            {
                "prob_id": "train_opt_0",
                "fn_name": "train_scale_sum",
                "params": [["%a", "i64"], ["%n", "i64"], ["%scale", "f32"]],
                "ret": "f32",
                "effects": [],
                "contract": "Compute scaled sum.",
                "baseline_body": buggy,
                "split": "train",
                "family": "opt_hoist_nib_dot",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_sft = tmp_path / "v73_sft.jsonl"
    st = build_v73_sft_from_authentic_trajectories(traj_p, bank_p, out_sft)
    assert st.sft_records_written == 1
    assert st.localized_patch_records == 1
    assert st.profile_guided_records == 1
    row = json.loads(out_sft.read_text().splitlines()[0])
    assert "```rigpatch" in row["messages"][-1]["content"]
    assert row["trajectory_credit"] > 0.5

    # Hard block any contaminated trajectory
    bad_traj = tmp_path / "bad_traj.jsonl"
    bad_traj.write_text(
        json.dumps({"task_id": "v1", "fn_name": "riginfer_q4_gemv", "split": "val", "eval_contaminated_do_not_train": True}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        build_v73_sft_from_authentic_trajectories(bad_traj, bank_p, out_sft)


def test_riginfer_session_lcp_kv_prefix_reuse() -> None:
    import array
    from types import SimpleNamespace
    from rigai.riginfer_backend import RigInferSession

    sess = RigInferSession.__new__(RigInferSession)
    sess.engine_bin = Path("/fake/engine")
    sess.engine_sha256 = "deadbeef"
    sess.model_path = Path("/fake/model.rwtm")
    sess.max_seq_len = 128
    sess.cfg = SimpleNamespace(vocab_size=8, eos_token_id=7)
    sess._proc = None
    sess._kv_tokens = []
    sess._last_prompt_tokens = None
    sess._last_prompt_logits = None

    calls: list[tuple[tuple[int, ...], int]] = []

    def fake_step(token_ids, *, start_pos: int = 0):
        toks = tuple(int(t) for t in token_ids)
        assert len(toks) > 0, "bin_v3_gpu_step rejects n_prompt == 0"
        calls.append((toks, int(start_pos)))
        if sess._last_prompt_tokens is not None and start_pos < len(sess._last_prompt_tokens):
            sess._last_prompt_tokens = None
            sess._last_prompt_logits = None
        if start_pos > len(sess._kv_tokens):
            sess._kv_tokens.extend([-1] * (start_pos - len(sess._kv_tokens)))
        else:
            del sess._kv_tokens[start_pos:]
        sess._kv_tokens.extend(toks)
        lg = array.array("f", [0.0] * 8)
        lg[7] = 10.0  # emit EOS immediately after 1 step
        return lg, 1.0

    sess.is_alive = lambda: True  # type: ignore[method-assign]
    sess.step_logits = fake_step  # type: ignore[method-assign]

    # 1. Cold prompt prefills from pos=0
    p1 = [1, 2, 3, 4]
    _, lg1 = sess.generate_sampled(p1, max_new_tokens=1, temperature=0.0)
    assert calls == [((1, 2, 3, 4), 0)]

    # 2. Identical prompt reuses cached logits with 0 step_logits calls
    calls.clear()
    sess.generate_sampled(p1, max_new_tokens=1, temperature=0.0)
    assert calls == []

    # 3. Repair turn sharing prefix [1, 2, 3] prefills ONLY delta [5, 6] from start_pos=3
    p2 = [1, 2, 3, 5, 6]
    calls.clear()
    # Also pass stale `prefill_logits=lg1` to confirm stale cache cannot corrupt KV!
    sess.generate_sampled(p2, max_new_tokens=1, temperature=0.0, prefill_logits=lg1)
    assert calls == [((5, 6), 3)]

    # 4. Strict prefix [1, 2, 3] re-runs ONLY final token (3,) at start_pos=2 (never empty!)
    p3 = [1, 2, 3]
    calls.clear()
    sess.generate_sampled(p3, max_new_tokens=1, temperature=0.0)
    assert calls == [((3,), 2)]

    # 5. External step_logits overwriting pos=1 invalidates exact prompt cache
    calls.clear()
    sess.step_logits([9], start_pos=1)
    assert sess._last_prompt_tokens is None
    sess.generate_sampled(p3, max_new_tokens=1, temperature=0.0)
    assert calls[-1] == ((2, 3), 1)

    # 6. close() clears KV tracking
    sess.close()
    assert sess._kv_tokens == []
    assert sess._last_prompt_tokens is None


def test_rsi_ladder_nan_json_and_finite_error_selection() -> None:
    from rigai.protocol import RepairFeedback
    from rigai.rsi_ladder import _pick_better_feedback, _sanitize_json

    raw = {"actual": float("nan"), "hi": float("inf"), "lo": float("-inf"), "nested": [1.5, float("nan")]}
    encoded = json.dumps(_sanitize_json(raw), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded == {"actual": "NaN", "hi": "Infinity", "lo": "-Infinity", "nested": [1.5, "NaN"]}

    fb_nan = RepairFeedback(
        "oracle_mismatch",
        "riginfer_rmsnorm_f32 slot 2: got nan, expected 0.182574",
        expected=0.182574,
        actual=float("nan"),
    )
    fb_2x = RepairFeedback(
        "oracle_mismatch",
        "riginfer_rmsnorm_f32 slot 2: got 0.365148, expected 0.182574",
        expected=0.182574,
        actual=0.365148,
    )
    fb_far = RepairFeedback(
        "oracle_mismatch",
        "riginfer_rmsnorm_f32 slot 2: got 5.0, expected 0.182574",
    )
    assert _pick_better_feedback(fb_nan, fb_2x) is fb_2x
    assert _pick_better_feedback(fb_2x, fb_nan) is fb_2x
    assert _pick_better_feedback(fb_far, fb_2x) is fb_2x
    assert _pick_better_feedback(fb_2x, fb_far) is fb_2x

    # Even huge finite errors (1e20) must beat NaN/None in select_next_parent!
    lin = CandidateLineage(
        task_id="r3",
        fn_name="f",
        fn_params=(("%a", "i64"), ("%n", "i64"), ("%scale", "f32")),
        baseline_body=_SCALAR_LOOP_BODY,
        baseline_oracle=OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=1, cases_total=1),
    )
    lin.add_candidate(
        "c0",
        _SCALAR_LOOP_BODY.replace("4:i64", "8:i64"),
        OracleSummary(compile_ok=True, oracle_ok=False, cases_passed=0, cases_total=1, max_abs_err=None),
    )
    huge_node = lin.add_candidate(
        "c0",
        _SCALAR_LOOP_BODY.replace("4:i64", "2:i64"),
        OracleSummary(compile_ok=True, oracle_ok=False, cases_passed=0, cases_total=1, max_abs_err=1e20),
    )
    assert lin.select_next_parent().node_id == huge_node.node_id


def test_trainer_batched_multi_prompt_rollout_routes_rows_back_per_prompt(monkeypatch) -> None:
    """P=2 prompts x G=2 samples x 2 turns: one generate() per turn, rows routed to the right lineage."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import concurrent.futures

    import train_v73_multiturn_rlvr as tr
    from rigai.hf_constrained import BatchedRolloutRow

    texts: list[str] = []  # id registry shared by the fake tokenizer and the fake generate()

    class _Tok:
        eos_token_id = 0
        pad_token_id = 1

        def __call__(self, text: str):
            texts.append(text)
            return {"input_ids": [100 + len(texts) - 1]}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return texts[ids[0] - 100]

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True) -> str:
            return msgs[-1]["content"]

    class _Model:
        device = torch.device("cpu")

        def eval(self):
            return self

        def gradient_checkpointing_disable(self) -> None:
            pass

        def set_adapter(self, name: str) -> None:
            pass

    calls: list[dict] = []
    turn_counter = {"n": 0}

    def fake_generate(model, prompt_ids, *, headers, row_modes, row_max_new_tokens, **kw):
        turn_counter["n"] += 1
        calls.append({"n_rows": len(prompt_ids), "modes": list(row_modes), "budgets": list(row_max_new_tokens), "headers": list(headers)})
        out = []
        seen: dict[str, int] = {}
        for pid, hdr in zip(prompt_ids, headers):
            prompt = texts[pid[0] - 100]
            fn = "a_fn" if "a_fn" in hdr else "b_fn"
            assert fn in prompt  # the prompt and header of a row belong to the same record
            g = seen.get(fn, 0)
            seen[fn] = g + 1
            if turn_counter["n"] == 1:
                val = {("a_fn", 0): 7}.get((fn, g), 2 + g)
                txt = f"```rig\nentry:\n  ret {val}:i64\n```"
            else:
                old = "  ret 1:i64" if "ret 1:i64" in prompt else ("  ret 2:i64" if "ret 2:i64" in prompt else "  ret 3:i64")
                txt = f"```rigpatch\n@@ REPLACE\n{old}\n@@ WITH\n  ret 7:i64\n@@ END\n```"
            texts.append(txt)
            out.append(BatchedRolloutRow(prompt_ids=list(pid), comp_ids=[100 + len(texts) - 1], step_masks=None))
        return out

    def fake_eval(rec, body, **kw):
        ok = "ret 7:i64" in body
        compiled = body.strip().startswith("entry:")
        return (
            OracleSummary(compile_ok=compiled, oracle_ok=ok, cases_passed=2 if ok else 0, cases_total=2,
                          passing_case_ids=("c0", "c1") if ok else ()),
            PerfSummary(measured=False),
        )

    monkeypatch.setattr(tr, "generate_constrained_rollouts", fake_generate)
    monkeypatch.setattr(tr, "evaluate_task_candidate", fake_eval)

    def _rec(fn: str) -> dict:
        return {
            "prob_id": f"p_{fn}", "fn_name": fn, "params": [["%n", "i64"]], "ret": "i64", "effects": [],
            "contract": f"Return 7 ({fn}).", "acceptance_desc": "oracle", "stub_body": "entry:\n  ret 0:i64",
            "split": "train", "family": f"fam_{fn}",
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = tr._rollout_multiturn_groups(
            _Model(), _Tok(), [_rec("a_fn"), _rec("b_fn")],
            group_size=2, max_turns=2, allow_localized_patch=True, vocab_idx=object(),
            constrained_mode="opcode_type_ssa", max_new_tokens=1280, do_sample=True, temperature=0.8,
            top_p=0.95, gamma=0.85, rigc_bin=Path("/nonexistent/rigc"), spirv_val_bin=None,
            budget=BudgetCap(max_iterations=2), pool=pool, record_masks=True, patch_max_new_tokens=512,
        )

    # Exactly ONE batched generate() per turn: 4 rows, then the 3 still-failing rows.
    assert [c["n_rows"] for c in calls] == [4, 3]
    assert calls[0]["modes"] == ["opcode_type_ssa"] * 4 and calls[0]["budgets"] == [1280] * 4
    assert calls[1]["modes"] == ["none"] * 3 and calls[1]["budgets"] == [512] * 3  # rigpatch rows

    (lins_a, trajs_a), (lins_b, trajs_b) = results
    assert [lin.fn_name for lin in lins_a] == ["a_fn", "a_fn"]
    assert [lin.fn_name for lin in lins_b] == ["b_fn", "b_fn"]
    assert lins_a[0].nodes["c1"].oracle.oracle_ok and len(trajs_a[0]) == 1  # solved at turn 1
    assert len(trajs_a[1]) == 2 and lins_a[1].nodes["c2"].edit_mode == "localized_patch"
    for lin, tj in zip(lins_b, trajs_b):
        assert len(tj) == 2 and lin.nodes["c2"].oracle.oracle_ok
        assert tj[1].turn_idx == 2 and tj[1].credit > tj[0].credit - 1e-9
    # Bodies never cross prompts.
    assert all(n.body.endswith(("7:i64", "2:i64", "3:i64", "0:i64")) for n in lins_b[0].nodes.values())


# ---------------------------------------------------------------------------
# v7.3 gap-closing dataset builders (synthetic semantic repair, profile-guided opt, replay)
# ---------------------------------------------------------------------------

_BUGGABLE_BODY = """\
entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
zero:
  ret 0.0:f32
setup:
  %inv: f32 = div.f32 1.0:f32, %scale
  br loop(0:i64, %x, 0.0:f32)
loop(%i: i64, %p: ptr, %acc: f32):
  %v: f32 = load.f32 %p
  %w: f32 = mul.f32 %v, %inv
  %acc2: f32 = fma.f32 %w, %v, %acc
  %h: i64 = sar.i64 %i, 1:i64
  %off: i64 = shl.i64 %h, 2:i64
  %p2: ptr = ptradd.ptr %p, 4:i64
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %p2, %acc2), done(%acc2)
done(%r: f32):
  ret %r"""


def _fake_train_rec(**over) -> dict:
    rec = {
        "prob_id": "train_fake_scaled_sum_0",
        "fn_name": "train_fake_scaled_sum_0",
        "family": "fake_scaled_sum",
        "split": "train",
        "params": [["%x", "ptr"], ["%n", "i64"], ["%scale", "f32"]],
        "ret": "f32",
        "effects": [],
        "imports": [],
        "is_kernel": False,
        "contract": "Return sum(x[i] * x[i] / scale).",
        "acceptance_desc": "Native oracle on n=0, 5, 9.",
        "stub_body": "entry:\n  ret 0.0:f32",
        "reference_body": _BUGGABLE_BODY,
        "curriculum": "v7.1-kernel",
        "oracle_payload": {"driver": "", "mode": "f32", "cases": [{}, {}, {}, {}]},
    }
    rec.update(over)
    return rec


def test_semantic_bug_injector_covers_all_kinds_and_reports_exact_lines() -> None:
    import random

    from rigai.v73_trajectory_dataset import BUG_KINDS, inject_semantic_bugs

    cands = inject_semantic_bugs(_BUGGABLE_BODY, rng=random.Random(0), max_single=64, max_double=6)
    again = inject_semantic_bugs(_BUGGABLE_BODY, rng=random.Random(0), max_single=64, max_double=6)
    assert [c.body for c in cands] == [c.body for c in again]  # deterministic per seed
    assert {k for c in cands for k in c.kinds} == set(BUG_KINDS)
    ref_lines = _BUGGABLE_BODY.splitlines()
    for c in cands:
        new_lines = c.body.splitlines()
        assert len(new_lines) == len(ref_lines)
        diff = tuple(i + 1 for i, (a, b) in enumerate(zip(ref_lines, new_lines)) if a != b)
        assert diff == c.changed_lines and 1 <= len(diff) <= 2
        assert len(c.kinds) == len(diff)
    doubles = [c for c in cands if len(c.kinds) == 2]
    assert doubles and all(c.kinds[0] != c.kinds[1] for c in doubles)
    by_kind = {c.kinds[0]: c for c in cands if len(c.kinds) == 1}
    assert "le.i64 %n" not in by_kind["drop_tail_guard"].body
    assert "div.f32 %v, %inv" in by_kind["div_in_loop"].body
    assert "shr.i64 %i, 1:i64" in by_kind["sar_shr_swap"].body


def test_v73_gap_builders_hard_block_eval_leakage(tmp_path: Path, monkeypatch) -> None:
    from rigai import v73_trajectory_dataset as ds

    for bad in (
        _fake_train_rec(split="val"),
        _fake_train_rec(split=""),
        _fake_train_rec(fn_name="riginfer_rmsnorm_f32"),
        _fake_train_rec(fn_name="dot_i64"),  # sealed v2 eval name
        _fake_train_rec(eval_contaminated_do_not_train=True),
    ):
        with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
            ds.assert_train_task_leak_free(bad)
        with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
            ds.build_synthetic_semantic_repair_pairs([bad], tmp_path / "x.jsonl", evaluate_fn=lambda r, b: None)
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        ds.build_profile_guided_opt_sft_records(
            [_fake_train_rec(split="val", is_optimization_pair=True, baseline_body=_BUGGABLE_BODY)],
            tmp_path / "y.jsonl",
        )

    # Structural similarity >= 0.80 to an eval reference: the task is skipped, nothing is written.
    monkeypatch.setattr(ds, "eval_structure_similarity", lambda body, hdr: (0.93, "riginfer_vec_dot_f32"))
    calls: list[str] = []
    st = ds.build_synthetic_semantic_repair_pairs(
        [_fake_train_rec()], tmp_path / "sim.jsonl", evaluate_fn=lambda r, b: calls.append(b)
    )
    assert st.blocked_eval_similarity == 1 and st.records_written == 0 and not calls
    assert (tmp_path / "sim.jsonl").read_text() == ""


def test_synthetic_semantic_repair_builder_emits_verified_noncopy_replies(tmp_path: Path, monkeypatch) -> None:
    from rigai import v73_trajectory_dataset as ds

    monkeypatch.setattr(ds, "eval_structure_similarity", lambda body, hdr: (0.42, "riginfer_vec_dot_f32"))
    rec = _fake_train_rec()
    ref = rec["reference_body"]

    def fake_eval(r, body, trace="RigTrace buffer/kernel diagnostic:\n  diagnosis: ratio=2"):
        b = body.strip("\n")
        if b == ref:
            return OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=4, cases_total=4,
                                 passing_case_ids=("c0", "c1", "c2", "c3"), reason="ok"), PerfSummary()
        if b == rec["stub_body"]:
            return OracleSummary(compile_ok=True, cases_passed=1, cases_total=4, passing_case_ids=("c0",),
                                 reason="mismatch_1/4"), PerfSummary()
        return (
            OracleSummary(compile_ok=True, cases_passed=2, cases_total=4, passing_case_ids=("c0", "c1"),
                          first_failure=OracleCaseFailure("c2", "n=5", 2.5, 5.0, 2.5, 2.0),
                          runtime_trace=trace, reason="mismatch_2/4"),
            PerfSummary(),
        )

    out = tmp_path / "repair.jsonl"
    st = ds.build_synthetic_semantic_repair_pairs([rec], out, evaluate_fn=fake_eval, bugs_per_task=3, max_workers=2)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert st.verified_bugs == 3 and st.double_line_bugs >= 1
    assert st.records_written == len(rows) == st.rigpatch_records + st.full_repair_records
    assert st.by_feedback_level == {"L1_concise": st.records_written // 2, "L2_slice_trace": st.records_written // 2}
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    for row in rows:
        assert row["split"] == "train" and not row["fn_name"].startswith("riginfer_")
        user, reply = row["messages"][1]["content"], row["messages"][2]["content"]
        # Trainer turn-2 format: base prompt WITHOUT body + progressive feedback with the buggy body.
        assert user.startswith(ds.build_task_user_prompt(rec, "", include_body=False))
        assert f"level={row['feedback_level']}" in user
        assert ("Concrete SSA execution trace" in user) == (row["feedback_level"] == "L2_slice_trace")
        assert "First failure [c2]" in user
        buggy = user.split("```rig\n", 1)[1].split("\n```", 1)[0]
        if row["edit_style"] == "localized_patch":
            buggy = "\n".join(ln.split(": ", 1)[1] if ": " in ln else "" for ln in buggy.splitlines())
            pa = apply_localized_patch(buggy, reply, fn_params=fn_params)
            assert pa.ok and pa.edit_mode == "localized_patch" and pa.patched_body == ref  # verified minimal patch
            assert reply.startswith("```rigpatch\n@@ REPLACE")
        else:
            assert reply == f"```rig\n{ref}\n```"
        assert buggy.strip() != ref.strip()  # the parent really is broken ...
        assert reply.strip() != f"```rig\n{buggy.strip()}\n```"  # ... and the reply never copies it

    # Without a trace, L2 would equal L1: the duplicate level is dropped instead of emitted twice.
    st2 = ds.build_synthetic_semantic_repair_pairs(
        [rec], tmp_path / "r2.jsonl", evaluate_fn=lambda r, b: fake_eval(r, b, trace=None), bugs_per_task=1
    )
    assert st2.by_feedback_level == {"L1_concise": 2} and st2.duplicate_level_skipped == 2


def test_synthetic_semantic_repair_builder_with_real_wave2_rigc(tmp_path: Path) -> None:
    from rigai.kernel_curriculum_v71 import resolve_rigc_bin
    from rigai.v73_trajectory_dataset import (
        build_synthetic_semantic_repair_pairs,
        load_v7x_train_reference_tasks,
        make_rigc_evaluator,
    )

    if not Path(resolve_rigc_bin(None)).is_file():
        pytest.skip("Wave-2 rigc not available")
    tasks = load_v7x_train_reference_tasks(include_v72_opt=False, families=("scan_prefix", "scan_argsel"), per_family=1)
    assert len(tasks) == 2 and all(t["split"] == "train" for t in tasks)
    ev = make_rigc_evaluator()
    out = tmp_path / "real.jsonl"
    st = build_synthetic_semantic_repair_pairs(tasks, out, evaluate_fn=ev, bugs_per_task=1, max_workers=2)
    assert st.tasks_used == 2 and st.verified_bugs == 2 and st.records_written >= 4
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    by_id = {t["prob_id"]: t for t in tasks}
    for row in rows:
        rec = by_id[row["task_id"]]
        assert row["oracle_reason"] != "ok" and row["eval_similarity_max"] < 0.80
        user, reply = row["messages"][1]["content"], row["messages"][2]["content"]
        assert "Compiled cleanly; oracle" in user  # REAL rigc oracle diagnostic
        if row["feedback_level"] == "L2_slice_trace":
            assert "RigTrace" in user  # real trace now reaches L2 feedback
        if row["edit_style"] == "full_repair":
            body = reply.split("```rig\n", 1)[1].rsplit("\n```", 1)[0]
            o, _ = ev(rec, body)
            assert o.oracle_ok  # the taught repair passes 100% of the real oracle


def test_task_prompt_renderers_match_ablation_and_trainer() -> None:
    import ablate_v73_iterative as ab
    from rigai.v73_trajectory_dataset import build_task_user_prompt, render_task_header

    kern = _fake_train_rec(is_kernel=True, workgroup=[64, 1, 1], shared_bytes=32, imports=["std/math.rig"],
                           params=[["%x", "ptr"], ["%n", "i64"]], ret="void")
    for rec in (_fake_train_rec(), kern):
        assert render_task_header(rec) == ab.render_header(rec)
        for inc in (True, False):
            assert build_task_user_prompt(rec, _BUGGABLE_BODY, include_body=inc) == ab.build_base_user_prompt(
                rec, _BUGGABLE_BODY, include_body=inc
            )


def test_profile_guided_opt_builder_and_stage1_replay(tmp_path: Path) -> None:
    from rigai.v73_trajectory_dataset import (
        DEFAULT_STAGE1_REPLAY_FAMILIES,
        build_profile_guided_opt_sft_records,
        load_v7x_train_reference_tasks,
    )

    opt = load_v7x_train_reference_tasks(include_v71=False, include_kernels=True)
    rep = load_v7x_train_reference_tasks(include_v72_opt=False, families=DEFAULT_STAGE1_REPLAY_FAMILIES)
    fams = {t["family"] for t in opt}
    assert len(fams) == 6 and not any(f.startswith("opt_val_") for f in fams) and len(opt) == 60
    assert all(t["split"] == "train" for t in opt + rep)

    out = tmp_path / "opt.jsonl"
    st = build_profile_guided_opt_sft_records(opt, out, max_per_family=2, replay_tasks=rep, replay_per_family=3)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    # Fail-closed default: the two avx2 families whose scalar BASELINES are near-copies of the
    # Stage-1 eval references (vec_dot / relu2_gate) are excluded.
    assert st.opt_families == ("opt_gpu_vec4_affine", "opt_hoist_i8_blk_dot", "opt_hoist_nib_dot", "opt_unroll_l2_scale")
    assert st.blocked_eval_similarity == 20
    assert st.rig_records == st.opt_tasks_used == 8 and st.rigpatch_records >= 1
    assert st.replay_records == 3 * len(DEFAULT_STAGE1_REPLAY_FAMILIES)
    for row in rows:
        assert row["split"] == "train" and not row["fn_name"].startswith("riginfer_")
        assert row["eval_similarity_max"] < 0.80
        user, reply = row["messages"][1]["content"], row["messages"][2]["content"]
        if row["curriculum"] == "v7.3-profile-guided-opt":
            assert "Parity PASSED" in user and "IR Profile:" in user  # real ir_profiler counters
            assert row["profile_counters"]["loop_count"] >= 1
            fence = "```rigpatch\n" if row["edit_style"] == "localized_patch" else "```rig\n"
            assert reply.startswith(fence)
        else:
            assert row["curriculum"] == "v7.3-stage1-replay" and row["family"] in DEFAULT_STAGE1_REPLAY_FAMILIES
            assert "Current function definition:" in user and reply.startswith("```rig\nentry:")

    st_all = build_profile_guided_opt_sft_records(opt, tmp_path / "opt_all.jsonl", max_per_family=1, check_baseline_similarity=False)
    assert len(st_all.opt_families) == 6 and st_all.blocked_eval_similarity == 0
    with pytest.raises(ValueError, match="not an optimization pair"):
        build_profile_guided_opt_sft_records([rep[0]], tmp_path / "bad.jsonl")


# ---------------------------------------------------------------------------
# Builder 3: authentic Nano failure -> verified reference repair pairs
# ---------------------------------------------------------------------------


def _write_failures(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _failure_row(rec: dict, body: str, **over) -> dict:
    row = {
        "prob_id": rec["prob_id"],
        "task_id": rec["prob_id"],
        "family": rec["family"],
        "fn_name": rec["fn_name"],
        "split": "train",
        "failed_body": body,
        "reason": "mismatch_2/4",
        "source": "v72_crlvr_stateful_full_repair",
    }
    row.update(over)
    return row


def test_authentic_failure_to_ref_builder_pairs_and_rejects_noops(tmp_path: Path, monkeypatch) -> None:
    from rigai import v73_trajectory_dataset as ds

    monkeypatch.setattr(ds, "eval_structure_similarity", lambda body, hdr: (0.41, "riginfer_vec_dot_f32"))
    rec = _fake_train_rec()
    ref = rec["reference_body"]
    nano = ref.replace("br %more, loop(%i2, %p2, %acc2), done(%acc2)", "br %more, loop(%i2, %p2, %acc), done(%acc)")
    renamed_ref = ref.replace("%acc2", "%accZ")  # alpha-equivalent to the reference: a no-op pair
    passing = ref.replace("%w: f32 = mul.f32 %v, %inv", "%w: f32 = mul.f32 %inv, %v")  # commuted: still correct
    broken = nano.replace("ret %r", "ret %nope")
    trace = "RigTrace buffer/kernel diagnostic:\n  diagnosis: actual==0.0 while expected!=0"

    def fake_eval(r, body):
        b = body.strip("\n")
        if b in (ref, passing):
            return OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=4, cases_total=4,
                                 passing_case_ids=("c0", "c1", "c2", "c3"), reason="ok"), PerfSummary()
        if b == broken:
            return OracleSummary(compile_ok=False, compile_error="undefined value %nope", reason="compile_fail"), PerfSummary()
        if b == rec["stub_body"]:
            return OracleSummary(compile_ok=True, cases_passed=1, cases_total=4, passing_case_ids=("c0",),
                                 reason="mismatch_1/4"), PerfSummary()
        return (
            OracleSummary(compile_ok=True, cases_passed=1, cases_total=4, passing_case_ids=("c0",),
                          first_failure=OracleCaseFailure("c1", "n=5", 2.5, 0.0, 2.5, 0.0),
                          runtime_trace=trace, reason="mismatch_1/4"),
            PerfSummary(),
        )

    fails = _write_failures(tmp_path / "f.jsonl", [
        _failure_row(rec, nano),
        _failure_row(rec, nano.replace("%acc2", "%acc_n")),  # alpha-duplicate of the first failure
        _failure_row(rec, renamed_ref),
        _failure_row(rec, passing),
        _failure_row(rec, broken),
        _failure_row(rec, nano, prob_id="unknown_task_0", task_id="unknown_task_0"),
    ])
    out = tmp_path / "auth.jsonl"
    st = ds.build_authentic_failure_to_ref_sft(fails, [rec], out, evaluate_fn=fake_eval, val_families=frozenset())
    assert (st.failures_read, st.failures_used, st.duplicate_failure, st.skipped_alpha_equivalent) == (6, 1, 1, 1)
    assert (st.skipped_not_failing, st.skipped_compile_fail, st.missing_task) == (1, 1, 1)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert st.records_written == len(rows) == 4 and st.rigpatch_records == 2 and st.full_repair_records == 2
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    for row in rows:
        assert row["split"] == "train" and row["curriculum"] == "v7.3-authentic-failure-repair"
        assert row["failure_source"] == "v72_crlvr_stateful_full_repair" and row["oracle_reason"] == "mismatch_1/4"
        user, reply = row["messages"][1]["content"], row["messages"][2]["content"]
        assert user.startswith(ds.build_task_user_prompt(rec, "", include_body=False))
        assert "First failure [c1]" in user
        assert ("RigTrace" in user) == (row["feedback_level"] == "L2_slice_trace")
        shown = user.split("```rig\n", 1)[1].split("\n```", 1)[0]
        if row["edit_style"] == "localized_patch":
            shown = "\n".join(ln.split(": ", 1)[1] if ": " in ln else "" for ln in shown.splitlines())
            pa = apply_localized_patch(shown, reply, fn_params=fn_params)
            assert pa.ok and pa.patched_body == ref and not pa.alpha_equivalent  # lossless verified patch
        else:
            assert reply == f"```rig\n{ref}\n```"
        assert shown.strip() == nano.strip()  # the REAL failing body is what the prompt shows
        assert reply.strip() != f"```rig\n{nano.strip()}\n```"  # the reply never copies it

    # A strict patch-ratio cap drops the rigpatch style but keeps the full repair.
    st2 = ds.build_authentic_failure_to_ref_sft(fails, [rec], tmp_path / "a2.jsonl", evaluate_fn=fake_eval,
                                                val_families=frozenset(), max_patch_lines_ratio=0.01)
    assert st2.rigpatch_records == 0 and st2.patch_rejected == 1 and st2.full_repair_records == 2


def test_authentic_failure_to_ref_builder_hard_refuses_eval_leakage(tmp_path: Path) -> None:
    from rigai import v73_trajectory_dataset as ds
    from rigai.kernel_curriculum_v71 import VAL_FAMILIES

    val_fam = sorted(VAL_FAMILIES)[0]
    assert val_fam in ds._all_val_families()
    assert "opt_val_avx2_scale_relu" in ds._all_val_families()  # v7.2 val family is covered too
    rec = _fake_train_rec()
    calls: list[str] = []

    def ev(r, b):
        calls.append(b)
        raise AssertionError("must refuse before any evaluation")

    bad_rows = [
        _failure_row(rec, _BUGGABLE_BODY, split="val"),
        _failure_row(rec, _BUGGABLE_BODY, split=""),
        _failure_row(rec, _BUGGABLE_BODY, fn_name="riginfer_rwt_q4_gemv_row"),
        _failure_row(rec, _BUGGABLE_BODY, family=val_fam),
        _failure_row(rec, _BUGGABLE_BODY, family="opt_avx2_dot_vec8"),
        _failure_row(rec, _BUGGABLE_BODY, fn_name="opt_avx2_axpby_vec8_3"),
        _failure_row(rec, _BUGGABLE_BODY, eval_contaminated_do_not_train=True),
    ]
    for i, row in enumerate(bad_rows):
        out = tmp_path / f"o{i}.jsonl"
        with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
            ds.build_authentic_failure_to_ref_sft(_write_failures(tmp_path / f"f{i}.jsonl", [_failure_row(rec, "entry:\n  ret 1.0:f32"), row]),
                                                  [rec], out, evaluate_fn=ev)
        assert not out.exists()
    # A leaking reference TASK is refused just as hard as a leaking failure row.
    good = _write_failures(tmp_path / "g.jsonl", [_failure_row(rec, "entry:\n  ret 1.0:f32")])
    for bad_task in (_fake_train_rec(split="val"), _fake_train_rec(family="opt_avx2_axpby_vec8"), _fake_train_rec(family=val_fam)):
        with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
            ds.build_authentic_failure_to_ref_sft(good, [bad_task], tmp_path / "t.jsonl", evaluate_fn=ev)
    assert not calls


def test_authentic_failure_to_ref_builder_with_real_rigc(tmp_path: Path) -> None:
    from rigai.kernel_curriculum_v71 import resolve_rigc_bin
    from rigai.v73_trajectory_dataset import (
        build_authentic_failure_to_ref_sft,
        load_v7x_train_reference_tasks,
        make_rigc_evaluator,
    )

    wave3 = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave3-overnight/build/rigc")
    rigc = wave3 if wave3.is_file() else Path(resolve_rigc_bin(None))
    if not rigc.is_file():
        pytest.skip("rigc not available")
    rec = load_v7x_train_reference_tasks(families=("opt_gpu_vec4_affine",), per_family=1, include_kernels=True)[0]
    ref = rec["reference_body"].strip("\n")
    off_line = next(ln for ln in ref.splitlines() if "shl.i64" in ln and "%off" in ln.split("=")[0])
    base_v = off_line.split("shl.i64 ")[1].split(",")[0].strip()
    # The authentic v7.2 Nano bug: element index used as the raw ptradd byte offset (real SIGSEGV).
    nano = "\n".join(ln.replace("%off", base_v) for ln in ref.splitlines() if ln != off_line)
    fails = _write_failures(tmp_path / "f.jsonl", [_failure_row(rec, nano, reason="run_fail_rc-11")])
    ev = make_rigc_evaluator(rigc)
    out = tmp_path / "real_auth.jsonl"
    st = build_authentic_failure_to_ref_sft(fails, [rec], out, evaluate_fn=ev)
    assert st.failures_used == 1 and st.records_written >= 2
    assert st.by_oracle_reason and next(iter(st.by_oracle_reason)).startswith("run_fail")
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    styles = {r["edit_style"] for r in rows}
    assert "full_repair" in styles and "localized_patch" in styles  # 1-line fix: patch ratio well under 0.65
    for row in rows:
        user = row["messages"][1]["content"]
        assert "Runtime failure" in user and row["eval_similarity_max"] < 0.80
        if rigc == wave3:
            assert "[segfault fault_addr=" in user  # real Wave-3 rich runtime JSON reaches the prompt
        if row["edit_style"] == "full_repair":
            body = row["messages"][2]["content"].split("```rig\n", 1)[1].rsplit("\n```", 1)[0]
            assert ev(rec, body)[0].oracle_ok


def test_anti_reward_hacking_alpha_clone_penalty_and_positive_gate() -> None:
    from rigai.iterative_engineer import (
        compute_gated_turn_advantages,
        is_step_eligible_positive,
        node_potential,
    )

    params = (("%a", "ptr"), ("%b", "ptr"), ("%n", "i64"))
    ok_o = OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=8, cases_total=8, passing_case_ids=tuple(range(8)))
    part_o = OracleSummary(compile_ok=True, oracle_ok=False, cases_passed=2, cases_total=8, passing_case_ids=(0, 1))
    fail_o = OracleSummary(compile_ok=False, oracle_ok=False, cases_passed=0, cases_total=8)
    stub_o = OracleSummary(compile_ok=True, oracle_ok=False, cases_passed=0, cases_total=8)

    # 1. Opt-pair: alpha-clone of slow baseline must be strictly BELOW compile fail AND partial SIMD attempt
    lin_opt = CandidateLineage(
        task_id="opt_t",
        fn_name="f",
        fn_params=params,
        baseline_body=_SCALAR_LOOP_BODY,
        baseline_oracle=ok_o,
        baseline_perf=PerfSummary(measured=True, speedup_x=1.0),
    )
    clone_body = _SCALAR_LOOP_BODY.replace("%i", "%idx")
    c_clone = lin_opt.add_candidate("c0", clone_body, ok_o, perf=PerfSummary(measured=True, speedup_x=1.0))
    c_fail = lin_opt.add_candidate("c0", "entry:\n  bad", fail_o)
    c_simd_bug = lin_opt.add_candidate("c0", "entry:\n  %z: i64 = add.i64 %n, 1:i64\n  ret", part_o)
    c_simd_win = lin_opt.add_candidate(
        "c0",
        "entry:\n  %z: i64 = add.i64 %n, 2:i64\n  ret",
        ok_o,
        perf=PerfSummary(measured=True, speedup_x=2.2, speedup_ci_low=1.9, noise_verified=True),
    )
    assert c_clone.alpha_equivalent_to_root
    assert node_potential(c_clone) == 0.0
    cr_clone = compute_trajectory_credit(lin_opt, c_clone.node_id)[0].total_credit
    cr_fail = compute_trajectory_credit(lin_opt, c_fail.node_id)[0].total_credit
    cr_bug = compute_trajectory_credit(lin_opt, c_simd_bug.node_id)[0].total_credit
    cr_win = compute_trajectory_credit(lin_opt, c_simd_win.node_id)[0].total_credit
    assert cr_clone < cr_fail < cr_bug < cr_win

    # Zero-winner group ({clone, fail, bug, bug}) is completely filtered out by positive_gate
    assert (
        compute_gated_turn_advantages(
            [cr_clone, cr_fail, cr_bug, cr_bug],
            eligible_positive=[False, False, False, False],
            is_alpha_clone=[True, False, False, False],
            positive_gate=True,
        )
        is None
    )
    # Mixed group with 1 winner reinforces ONLY the winner and never gives clone/bug positive adv
    advs = compute_gated_turn_advantages(
        [cr_clone, cr_fail, cr_bug, cr_win],
        eligible_positive=[
            is_step_eligible_positive(c_clone, lin_opt.root, is_opt=True),
            is_step_eligible_positive(c_fail, lin_opt.root, is_opt=True),
            is_step_eligible_positive(c_simd_bug, lin_opt.root, is_opt=True),
            is_step_eligible_positive(c_simd_win, lin_opt.root, is_opt=True),
        ],
        is_alpha_clone=[True, False, False, False],
        positive_gate=True,
    )
    assert advs is not None
    assert advs[0] < 0.0 and advs[1] <= 0.0 and advs[2] <= 0.0 and advs[3] > 0.0

    # 2. Fresh task: Turn-2 alpha-clone of partial draft gets negative credit, 0-case stub < partial draft
    lin_fr = CandidateLineage(
        task_id="fr_t",
        fn_name="g",
        fn_params=params,
        baseline_body="entry:\n  ret",
        baseline_oracle=fail_o,
    )
    c_stub = lin_fr.add_candidate("c0", "entry:\n  %z: i64 = add.i64 %n, 0:i64\n  ret", stub_o)
    c_part = lin_fr.add_candidate("c0", _SCALAR_LOOP_BODY, part_o)
    c_pclone = lin_fr.add_candidate(c_part.node_id, clone_body, part_o)
    assert node_potential(c_stub) == 0.08 < node_potential(c_part)
    assert not is_step_eligible_positive(c_stub, lin_fr.root, is_opt=False)
    assert is_step_eligible_positive(c_part, lin_fr.root, is_opt=False)
    assert c_pclone.alpha_equivalent_to_parent and node_potential(c_pclone) == 0.0
    assert compute_trajectory_credit(lin_fr, c_pclone.node_id)[-1].total_credit < -0.15
