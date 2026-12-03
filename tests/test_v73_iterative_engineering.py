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
