"""Tests for Track 2: Rai Puny 1 Multi-Module Planner, CapabilityRouter, Trajectory Harvester
(SFT/RLVR export + eval_guard), and Rollback-Safe Closed-Loop Level-3 RSI Cycle Runner.

100% CPU-verifiable — ZERO GPU usage.
"""

from __future__ import annotations

import json
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.harness import HarnessConfig
from rigai.protocol import WorkerCandidate, WorkerContext
from rigai.puny_rsi import (
    CapabilityRouter,
    CheckpointCapabilityProfile,
    MultiModulePunyPlanner,
    PunyTrajectoryHarvester,
    RSICycleRunner,
    build_riginfer_full_workspace,
    is_eval_contaminated_name,
)
from rigai.rig_build import RigBuildCache
from rigai.riginfer_stage2 import RIGINFER_STAGE2_REFERENCE_BODIES
from rigai.riginfer_suite import RIGINFER_REFERENCE_BODIES
from rigai.workers import ScriptedWorker


def test_multi_module_planner_and_capability_router() -> None:
    ws = build_riginfer_full_workspace()
    planner = MultiModulePunyPlanner()
    plan = planner.plan(ws)

    assert plan.module_waves == (("riginfer_stage1",), ("riginfer_stage2",))
    assert plan.total_nodes == 18
    assert len(plan.planned_modules) == 2

    # Check static feature classification across Stage 1 + Stage 2
    s2 = plan.planned_modules[1]
    feats = {nf.fn_name: nf for nf in s2.node_features}
    assert feats["riginfer_k_rwt_q4_gemv"].stratum == "gpu_subgroup"
    assert feats["riginfer_k_rwt_q4_gemv"].is_kernel
    assert feats["riginfer_k_rwt_q4_gemv"].uses_subgroups
    assert feats["riginfer_kv_cache_append_f16"].stratum == "f16_kv"
    assert feats["riginfer_rwt_q4_gemv_mat"].stratum == "composite_dag"
    assert feats["riginfer_gqa_attn_head_f16"].stratum == "composite_dag"

    # CapabilityRouter routes easy strata to nano_1.5b and harder strata (gpu_subgroup/quant_pack) to nano_7b
    profile = CheckpointCapabilityProfile.default_rai3_profile("rai3_v6_test")
    router = CapabilityRouter(profile, available_tiers=("nano_1.5b", "nano_7b"), target_reliability=0.85)
    routing = router.route_plan(plan)
    assert routing[("riginfer_stage1", "riginfer_vec_dot_f32")].selected_tier == "nano_1.5b"
    assert routing[("riginfer_stage1", "riginfer_k_residual_add_f32")].selected_tier == "nano_1.5b"
    assert routing[("riginfer_stage2", "riginfer_k_rwt_q4_gemv")].selected_tier == "nano_7b"
    assert routing[("riginfer_stage2", "riginfer_rwt_q4_gemv_row")].selected_tier == "nano_7b"

    # Online Beta-Bernoulli calibration updates expected pass rate monotonically
    before = profile.get_prior("nano_1.5b", "quant_pack").expected_pass_rate
    for _ in range(10):
        profile.observe("nano_1.5b", "quant_pack", passed=True, latency_ms=210.0)
    after = profile.get_prior("nano_1.5b", "quant_pack").expected_pass_rate
    assert after > before


def test_rsi_cycle_cold_warm_commit_and_puny1_export(tmp_path: Path) -> None:
    rb = default_rigc_bin()
    all_refs = {**RIGINFER_REFERENCE_BODIES, **RIGINFER_STAGE2_REFERENCE_BODIES}
    tier_calls: dict[str, list[str]] = {"nano_1.5b": [], "nano_7b": []}

    def _make_tier_worker(tier: str) -> ScriptedWorker:
        def _propose(ctx: WorkerContext) -> WorkerCandidate:
            fn = ctx.work_order.scope.function_name
            tier_calls[tier].append(fn)
            return WorkerCandidate(kind="patch", body=all_refs[fn])

        return ScriptedWorker(_propose)

    cache = RigBuildCache(tmp_path / ".rigbuild" / "manifest.json")
    harvester = PunyTrajectoryHarvester(tmp_path / "puny_trajectories.jsonl")
    ledger = tmp_path / "rsi_ledger.jsonl"
    commit_dir = tmp_path / "committed"
    router = CapabilityRouter(CheckpointCapabilityProfile.default_rai3_profile("rai3_v6_cascade"))

    runner = RSICycleRunner(
        rigc_bin=rb,
        harness_config=HarnessConfig(rigc_bin=rb),
        build_cache=cache,
        router=router,
        harvester=harvester,
        rsi_ledger_path=ledger,
        enable_rig_mutant=False,  # RigMutant is tested separately for speed here
    )

    ws = build_riginfer_full_workspace(generation="gen1_cold")
    workers = {"nano_1.5b": _make_tier_worker("nano_1.5b"), "nano_7b": _make_tier_worker("nano_7b")}
    sc_cold, traj_cold, reports_cold = runner.run_cycle(
        ws,
        workers,
        rigtwin_gate_fn=lambda: {"passed": True},
        commit_dir=commit_dir,
    )

    assert sc_cold.accepted and not sc_cold.rolled_back
    assert sc_cold.rsi_level_achieved == 3
    assert sc_cold.nodes_passed == 18 and sc_cold.nodes_total == 18
    assert sc_cold.all_outer_oracles_passed
    assert sc_cold.autonomous_local_ratio == 1.0
    assert traj_cold.frontier_compression_ratio > 1.5
    assert traj_cold.puny1_rlvr_reward > 1.0
    # Both tiers were routed appropriately!
    assert len(tier_calls["nano_1.5b"]) > 0
    assert len(tier_calls["nano_7b"]) > 0
    # Atomic commit wrote both assembled modules
    assert (commit_dir / "riginfer_block.rig").is_file()
    assert (commit_dir / "riginfer_stage2.rig").is_file()
    assert reports_cold["riginfer_stage1"].outer_oracle["passed"]
    assert reports_cold["riginfer_stage2"].outer_oracle["passed"]

    # Warm rebuild: 18/18 cache hits, 0 worker calls, 0 marginal Frontier tokens!
    tier_calls["nano_1.5b"].clear()
    tier_calls["nano_7b"].clear()
    sc_warm, traj_warm, _ = runner.run_cycle(
        build_riginfer_full_workspace(generation="gen1_warm"),
        workers,
        rigtwin_gate_fn=lambda: {"passed": True},
    )
    assert sc_warm.accepted
    assert traj_warm.cache_hits == 18
    assert traj_warm.system_c_total_frontier_tokens == 0
    assert len(tier_calls["nano_1.5b"]) == 0 and len(tier_calls["nano_7b"]) == 0

    # Export Puny 1 SFT & RLVR datasets
    sft_path = tmp_path / "puny1_sft.jsonl"
    rlvr_path = tmp_path / "puny1_rlvr.jsonl"
    sft_stats = harvester.export_puny1_sft_jsonl(sft_path)
    rlvr_stats = harvester.export_puny1_rlvr_jsonl(rlvr_path)
    assert sft_stats["exported"] == 2 and sft_stats["skipped_eval_leak"] == 0
    assert rlvr_stats["exported"] == 2 and rlvr_stats["skipped_eval_leak"] == 0
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 2


def test_rsi_rollback_on_rigtwin_failure_and_eval_guard(tmp_path: Path) -> None:
    rb = default_rigc_bin()
    all_refs = {**RIGINFER_REFERENCE_BODIES, **RIGINFER_STAGE2_REFERENCE_BODIES}
    worker = ScriptedWorker(lambda ctx: WorkerCandidate(kind="patch", body=all_refs[ctx.work_order.scope.function_name]))

    harvester = PunyTrajectoryHarvester(tmp_path / "traj.jsonl")
    ledger = tmp_path / "ledger.jsonl"
    commit_dir = tmp_path / "should_not_exist"
    runner = RSICycleRunner(
        rigc_bin=rb,
        harness_config=HarnessConfig(rigc_bin=rb),
        harvester=harvester,
        rsi_ledger_path=ledger,
        enable_rig_mutant=False,
    )

    # Simulate RigTwin catching a subtle kernel regression -> MUST roll back & NOT commit!
    sc, traj, _ = runner.run_cycle(
        build_riginfer_full_workspace(generation="gen_bad_twin"),
        worker,
        rigtwin_gate_fn=lambda: {"passed": False, "error": "injected_tail_bug"},
        commit_dir=commit_dir,
    )
    assert not sc.accepted
    assert sc.rolled_back
    assert sc.rollback_reason and "rigtwin_differential_gate_failed" in sc.rollback_reason
    assert sc.frontier_tokens_per_verified_improvement is None
    assert traj.puny1_rlvr_reward == 0.0
    assert not commit_dir.exists()

    # Eval leakage guard blocks v2/v3/v4 eval names from entering Puny 1 SFT/RLVR exports!
    assert is_eval_contaminated_name("chunk_index")
    assert is_eval_contaminated_name("d3_rotr32")
    assert is_eval_contaminated_name("h3_popcount")
    assert is_eval_contaminated_name("h4_q4_gemv")
    assert not is_eval_contaminated_name("riginfer_k_rwt_q4_gemv")

    # Inject a contaminated trajectory row and confirm exporter strictly drops it
    contaminated = traj.to_dict()
    contaminated["all_outer_oracles_passed"] = True
    contaminated["puny1_rlvr_reward"] = 3.5
    contaminated["counterfactual_labels"] = [{"fn_name": "h4_secret_task"}]
    with (tmp_path / "traj.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(contaminated) + "\n")

    sft_stats = harvester.export_puny1_sft_jsonl(tmp_path / "sft.jsonl")
    rlvr_stats = harvester.export_puny1_rlvr_jsonl(tmp_path / "rlvr.jsonl")
    assert sft_stats["skipped_eval_leak"] == 1
    assert rlvr_stats["skipped_eval_leak"] == 1
