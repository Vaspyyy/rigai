"""Tests for RigBuild incremental DAG, RigVault, ToolforgeBridge, RigInfer, and Puny v0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.harness import HarnessConfig
from rigai.protocol import ScopeSpec, WorkerCandidate, WorkerContext
from rigai.puny import FeatureSpec, NodeBrief, PunyOrchestrator
from rigai.rig_build import (
    RigBuildCache,
    RigVault,
    ToolforgeBridge,
    extract_static_call_graph,
    topological_layers,
)
from rigai.rig_solver import RigSolverConfig
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    run_riginfer_hardware_profile,
    run_riginfer_outer_oracle,
)
from rigai.workers import ScriptedWorker


def _make_riginfer_feature_spec() -> FeatureSpec:
    return FeatureSpec(
        feature_id="riginfer_v0_test",
        module_path=RIGINFER_FIXTURE,
        goal="Quantized Q8_0 transformer forward micro-block (RMSNorm, RoPE, Q8 GEMV, ReLU^2 gate, GPU residual add).",
        nodes=tuple(
            NodeBrief(
                fn_name=s.fn_name,
                brief=s.concise_brief,
                check_name=s.check_name,
                deps=s.deps,
                acceptance_desc=s.acceptance_desc,
            )
            for s in RIGINFER_NODE_SPECS
        ),
    )


def test_toolforge_bridge_on_riginfer_fixture() -> None:
    tf = ToolforgeBridge()
    sym_map = tf.glint_symbols(RIGINFER_FIXTURE)
    assert "riginfer_dequant_q8_vec" in sym_map
    assert "riginfer_q8_gemv_mat" in sym_map
    defn = tf.seek_definition("riginfer_rmsnorm_f32", RIGINFER_FIXTURE)
    assert "riginfer_rmsnorm_f32" in defn


def test_topological_layers_and_cycle_detection() -> None:
    declared = {s.fn_name: s.deps for s in RIGINFER_NODE_SPECS}
    graph = extract_static_call_graph(RIGINFER_FIXTURE.read_text(encoding="utf-8"), declared_deps=declared)
    layers = topological_layers([s.fn_name for s in RIGINFER_NODE_SPECS], graph)
    assert len(layers) == 3
    assert set(layers[0]) == {
        "riginfer_dequant_q8_vec",
        "riginfer_vec_dot_f32",
        "riginfer_rms_inv_scale",
        "riginfer_rope_apply_pair",
        "riginfer_relu2_gate_f32",
        "riginfer_k_residual_add_f32",
    }
    assert set(layers[1]) == {"riginfer_rmsnorm_f32", "riginfer_q8_gemv_row"}
    assert layers[2] == ["riginfer_q8_gemv_mat"]

    with pytest.raises(ValueError, match="Cycle"):
        topological_layers(["a", "b"], {"a": {"b"}, "b": {"a"}})


def test_puny_rigbuild_cold_warm_and_partial_invalidation(tmp_path: Path) -> None:
    rb = default_rigc_bin()
    cache = RigBuildCache(tmp_path / ".rigbuild" / "manifest.json")
    traj_log = tmp_path / "puny_traj.jsonl"
    spec = _make_riginfer_feature_spec()

    called_fns: list[str] = []

    def _ref_worker(ctx: WorkerContext) -> WorkerCandidate:
        fn = ctx.work_order.scope.function_name
        called_fns.append(fn)
        return WorkerCandidate(kind="patch", body=RIGINFER_REFERENCE_BODIES[fn])

    puny = PunyOrchestrator(
        rigc_bin=rb,
        harness_config=HarnessConfig(rigc_bin=rb),
        build_cache=cache,
        trajectory_log_path=traj_log,
    )

    # 1. Cold build: all 9 nodes built via worker, outer E2E oracle & HW profile pass!
    rep_cold = puny.build(
        spec,
        ScriptedWorker(_ref_worker),
        outer_oracle_fn=run_riginfer_outer_oracle,
        hardware_profile_fn=lambda rigc, mod: run_riginfer_hardware_profile(rigc, mod, iters=2000),
    )
    assert rep_cold.nodes_passed == 9
    assert rep_cold.cache_hits == 0
    assert rep_cold.nano_verified == 9
    assert rep_cold.crux_ok
    assert rep_cold.outer_oracle is not None and rep_cold.outer_oracle["passed"]
    assert rep_cold.outer_oracle["max_abs_err"] < 1e-4
    assert rep_cold.hardware_profile is not None and rep_cold.hardware_profile["ok"]
    assert len(called_fns) == 9

    # 2. Warm no-op rebuild: 9/9 CACHE HIT, 0 worker calls!
    called_fns.clear()
    rep_warm = puny.build(spec, ScriptedWorker(_ref_worker), outer_oracle_fn=run_riginfer_outer_oracle)
    assert rep_warm.nodes_passed == 9
    assert rep_warm.cache_hits == 9
    assert rep_warm.nano_verified == 0
    assert len(called_fns) == 0
    assert rep_warm.outer_oracle is not None and rep_warm.outer_oracle["passed"]

    # 3. Targeted single-leaf contract change (`riginfer_dequant_q8_vec`):
    #    Its content_key changes; we return a semantically identical body with a different local %name
    #    so its body_digest also changes -> MUST invalidate ONLY its transitive subgraph (3/9 nodes),
    #    leaving the other 6/9 nodes as 0-token CACHE HITS!
    called_fns.clear()

    def _edited_worker(ctx: WorkerContext) -> WorkerCandidate:
        fn = ctx.work_order.scope.function_name
        called_fns.append(fn)
        body = RIGINFER_REFERENCE_BODIES[fn]
        if fn == "riginfer_dequant_q8_vec":
            body = body.replace("%raw", "%raw_v2")
        return WorkerCandidate(kind="patch", body=body)

    rep_inc = puny.build(
        spec,
        ScriptedWorker(_edited_worker),
        contract_overrides={"riginfer_dequant_q8_vec": "Updated contract v2 for Q8 dequant"},
        outer_oracle_fn=run_riginfer_outer_oracle,
    )
    assert rep_inc.nodes_passed == 9
    assert rep_inc.cache_hits == 6
    assert rep_inc.nano_verified == 3
    assert set(called_fns) == {
        "riginfer_dequant_q8_vec",
        "riginfer_q8_gemv_row",
        "riginfer_q8_gemv_mat",
    }
    assert rep_inc.outer_oracle is not None and rep_inc.outer_oracle["passed"]

    # Verify trajectory log recorded all 3 builds
    trajs = [json.loads(ln) for ln in traj_log.read_text(encoding="utf-8").splitlines()]
    assert len(trajs) == 3
    assert [t["cache_hits"] for t in trajs] == [0, 9, 6]


def test_rigvault_reverification_and_eval_guard(tmp_path: Path) -> None:
    rb = default_rigc_bin()
    vault = RigVault(tmp_path / "vault.jsonl", enabled=True)

    # Anti-leakage guardrail: eval/holdout function names MUST be rejected by RigVault!
    eval_scope = ScopeSpec("d3_rotr32", ("i32", "i32"), "i32", ("pure",))
    assert vault.store(
        fn_name="d3_rotr32",
        scope=eval_scope,
        contract="rotr",
        verified_body="entry:\n  ret %x",
        compiler_revision="f51bb95",
    ) is False

    # Populate vault on a real RigInfer cold build, then rebuild with EMPTY RigBuildCache
    # and a failing worker -> ALL 9/9 MUST resolve cleanly via oracle-reverified RigVault hits!
    spec = _make_riginfer_feature_spec()
    puny_seed = PunyOrchestrator(
        rigc_bin=rb,
        harness_config=HarnessConfig(rigc_bin=rb),
        vault=vault,
    )
    rep1 = puny_seed.build(
        spec,
        ScriptedWorker(lambda ctx: WorkerCandidate(kind="patch", body=RIGINFER_REFERENCE_BODIES[ctx.work_order.scope.function_name])),
    )
    assert rep1.nodes_passed == 9

    puny_vault_only = PunyOrchestrator(
        rigc_bin=rb,
        harness_config=HarnessConfig(rigc_bin=rb),
        build_cache=RigBuildCache(tmp_path / "fresh_cache.json"),
        vault=vault,
    )
    rep2 = puny_vault_only.build(
        spec,
        ScriptedWorker(lambda ctx: WorkerCandidate(kind="patch", body="entry:\n  ret 0:i64")),
        outer_oracle_fn=run_riginfer_outer_oracle,
    )
    assert rep2.nodes_passed == 9
    assert rep2.vault_hits == 9
    assert rep2.nano_verified == 0
    assert rep2.outer_oracle is not None and rep2.outer_oracle["passed"]


def test_puny_with_rigsolver_rescues_1op_bug_and_passes_outer_oracle(tmp_path: Path) -> None:
    rb = default_rigc_bin()
    spec = _make_riginfer_feature_spec()
    harvest = tmp_path / "riginfer_harvest.jsonl"

    def _buggy_on_dot(ctx: WorkerContext) -> WorkerCandidate:
        fn = ctx.work_order.scope.function_name
        body = RIGINFER_REFERENCE_BODIES[fn]
        if fn == "riginfer_vec_dot_f32":
            # Inject classic stride 8 instead of 4 bug on f32 array!
            body = body.replace("mul.i64 %i, 4:i64", "mul.i64 %i, 8:i64")
        return WorkerCandidate(kind="patch", body=body)

    puny = PunyOrchestrator(
        rigc_bin=rb,
        harness_config=HarnessConfig(
            rigc_bin=rb,
            rig_solver=RigSolverConfig(enabled=True, budget_ms=100.0, harvest_path=str(harvest)),
        ),
        max_attempts=1,
    )
    rep = puny.build(
        spec,
        ScriptedWorker(_buggy_on_dot),
        outer_oracle_fn=run_riginfer_outer_oracle,
    )
    assert rep.nodes_passed == 9
    assert rep.rigsolver_rescued == 1
    assert rep.outer_oracle is not None and rep.outer_oracle["passed"]
    recs = [json.loads(ln) for ln in harvest.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 1
    assert recs[0]["function_name"] == "riginfer_vec_dot_f32"


def test_puny_pipe_matches_sequential_and_overlaps_cpu_verify_and_rigmutant(tmp_path: Path) -> None:
    """§8.4 Puny-Pipe must produce identical verified DAG output while overlapping CPU verify + RigMutant."""
    import time

    rb = default_rigc_bin()
    spec = _make_riginfer_feature_spec()

    def _delayed_gpu_worker(ctx: WorkerContext) -> WorkerCandidate:
        # Simulate ~25 ms C=1 GPU decode per node so async CPU verify + RigMutant clearly overlaps
        time.sleep(0.025)
        fn = ctx.work_order.scope.function_name
        return WorkerCandidate(kind="patch", body=RIGINFER_REFERENCE_BODIES[fn])

    puny_pipe = PunyOrchestrator(
        rigc_bin=rb,
        harness_config=HarnessConfig(rigc_bin=rb),
        enable_pipeline=True,
        pipeline_verify_workers=2,
        enable_rig_mutant=True,
        rig_mutant_max_mutants=16,
    )
    rep = puny_pipe.build(
        spec,
        ScriptedWorker(_delayed_gpu_worker),
        outer_oracle_fn=run_riginfer_outer_oracle,
    )
    assert rep.pipeline_enabled
    assert rep.nodes_passed == 9
    assert rep.nano_verified == 9
    assert rep.crux_ok
    assert rep.outer_oracle is not None and rep.outer_oracle["passed"]
    assert rep.mutant_audits_total >= 8
    assert rep.mutant_audits_passed == rep.mutant_audits_total
    assert rep.cpu_overlapped_ms > 10.0

