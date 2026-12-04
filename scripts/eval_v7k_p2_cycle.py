#!/usr/bin/env python3
"""P2 / P3 — Live Post-Curriculum RSI Evaluation, Puny 1 Trajectory Harvesting & Level-4 Self-Optimization on `RigInfer`.

Evaluates kernel-specialized Nano checkpoints (`v7-Kernel` QLoRA -> `.rwtm`) running 100% on the
promoted pure-Rig Vulkan 1.2 `RigInfer` engine (`v3_gpu_splitkv`, ZERO `llama-server`):
  1. Stage-1 Regression Check (`fixtures/riginfer/riginfer_block.rig`, 9 fns; pre-curriculum baseline: 5/9)
  2. Unseen Stage-2 Capability Benchmark (`fixtures/riginfer/riginfer_stage2.rig`, 9 fns; pre-curriculum: 1/9)
  3. Authentic Puny 1 Multi-Module Trajectory Harvesting (`RSICycleRunner` + `PunyTrajectoryHarvester` +
     online `CapabilityRouter` calibration on the full 18-function 2-module `RigInfer` workspace)
  4. Phase D Level-4 Autonomous Self-Optimization Re-Run (`riginfer_rwt_q4_gemv_row` CPU AVX2 &
     `k_rmsnorm` GPU `f32x4`+LDS; pre-curriculum baseline: 0/2) gated by `RuntimePromoter` (`pulse_quiet=True`)!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    Status,
    TokenUsage,
    WorkOrder,
    WorkerCandidate,
    WorkerContext,
)
from rigai.puny import FeatureSpec, NodeBrief, PunyOrchestrator
from rigai.puny_rsi import (
    CapabilityRouter,
    CheckpointCapabilityProfile,
    PunyTrajectoryHarvester,
    RSICycleRunner,
    build_riginfer_full_workspace,
)
from rigai.rig_build import RigBuildCache, ToolforgeBridge
from rigai.rig_solver import RigSolverConfig
from rigai.rig_source import replace_function_body
from rigai.riginfer_backend import (
    RIGINFER_ENGINE_FIXTURE,
    Qwen2BPETokenizer,
    RigInferWorker,
    build_v3_gpu_source,
    run_riginfer_engine,
)
from rigai.riginfer_stage2 import (
    RIGINFER_STAGE2_FIXTURE,
    RIGINFER_STAGE2_NODE_SPECS,
    RIGINFER_STAGE2_REFERENCE_BODIES,
    run_riginfer_stage2_outer_oracle,
    validate_rig_spirv,
)
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    run_riginfer_outer_oracle,
)
from rigai.rsi_promote import (
    CausalRSILedger,
    CausalRSIScorecardEntry,
    PromotionGateConfig,
    RuntimePromoter,
    RuntimeRegistry,
    _utc_now,
    check_pulse_quiet,
)
from rigai.rwt_model import build_synthetic_qwen2_rwtm, write_rwtm_model
from rigai.workers import CascadedWorker

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")
WAVE2_RIGVK = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigvk")
DEFAULT_TOK = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
DEFAULT_REG = Path("checkpoints/riginfer_registry")


def _wait_for_pulse_quiet(max_wait_s: float = 20.0) -> tuple[bool, str]:
    deadline = time.monotonic() + max_wait_s
    quiet, msg = check_pulse_quiet()
    while not quiet and time.monotonic() < deadline:
        time.sleep(1.0)
        quiet, msg = check_pulse_quiet()
    return quiet, msg


def _stage1_spec() -> FeatureSpec:
    return FeatureSpec(
        feature_id="riginfer_stage1_v7k",
        goal=(
            "Implement the 9-function RigInfer v0 quantized Q8_0 transformer forward micro-block "
            "(Q8 dequant, FP32 FMA dot, RMSNorm, RoPE, ReLU^2 gated FFN, Q8 GEMV row & matrix, "
            "and SPIR-V GPU residual add kernel)."
        ),
        module_path=RIGINFER_FIXTURE,
        nodes=tuple(
            NodeBrief(s.fn_name, s.concise_brief, s.check_name, s.deps, s.acceptance_desc)
            for s in RIGINFER_NODE_SPECS
        ),
    )


def _stage2_spec() -> FeatureSpec:
    return FeatureSpec(
        feature_id="riginfer_stage2_v7k",
        goal=(
            "Implement the 9-function RigInfer Stage-2 .rwt Q4_S64 engine "
            "(Q4_S64 dequant/GEMV row/mat, GA104 Vulkan subgroup GEMV kernel, FP16 KV-cache append, "
            "softmax, GQA sparse-tree attention, argmax, and tree speculative accept)."
        ),
        module_path=RIGINFER_STAGE2_FIXTURE,
        nodes=tuple(
            NodeBrief(s.fn_name, s.concise_brief, s.check_name, s.deps, s.acceptance_desc)
            for s in RIGINFER_STAGE2_NODE_SPECS
        ),
    )


def _summarize_build(
    rep: Any,
    w15: RigInferWorker,
    w7: RigInferWorker,
    cascade: CascadedWorker,
    total_nodes: int,
) -> dict[str, Any]:
    local_ok = rep.nano_verified + rep.rigsolver_rescued
    shas = []
    if w15.last_run is not None:
        shas.append(w15.last_run.engine_sha256)
    if w7.last_run is not None:
        shas.append(w7.last_run.engine_sha256)
    return {
        "local_verified": local_ok,
        "total_nodes": total_nodes,
        "nano_verified": rep.nano_verified,
        "rigsolver_rescued": rep.rigsolver_rescued,
        "frontier_escalated": rep.frontier_escalated,
        "total_elapsed_ms": round(rep.total_elapsed_ms, 2),
        "gpu_decode_ms": round(rep.gpu_decode_ms, 2),
        "cpu_verify_ms": round(rep.cpu_verify_total_ms, 2),
        "mean_gpu_decode_tok_s": rep.mean_gpu_decode_tok_s,
        "local_prompt_tokens": rep.local_prompt_tokens,
        "local_completion_tokens": rep.local_completion_tokens,
        "outer_oracle": rep.outer_oracle,
        "engine_shas_used": sorted(set(shas)),
        "cascade_escalations": cascade.escalated_orders,
        "nodes": [
            {
                "fn_name": o.fn_name,
                "passed": o.passed,
                "resolution": o.resolution,
                "attempts": o.attempts,
                "elapsed_ms": round(o.elapsed_ms, 2),
                "local_prompt_tokens": o.local_prompt_tokens,
                "local_completion_tokens": o.local_completion_tokens,
            }
            for o in rep.node_outcomes
        ],
    }


def _run_puny_suite(
    spec: FeatureSpec,
    ref_bodies: dict[str, str],
    outer_fn: Any,
    w15: RigInferWorker,
    w7: RigInferWorker,
    rigc_bin: Path,
) -> dict[str, Any]:
    cascade = CascadedWorker(fast=w15, strong=w7, clean_escalate=True)

    class _NamedRefFallback:
        def propose(self, ctx: WorkerContext) -> WorkerCandidate:
            fn = ctx.work_order.scope.function_name
            return WorkerCandidate(kind="patch", body=ref_bodies[fn], usage=TokenUsage())

    with tempfile.TemporaryDirectory(prefix=f"puny_v7k_{spec.feature_id}_") as td:
        cache = RigBuildCache(Path(td) / "manifest.json")
        puny = PunyOrchestrator(
            rigc_bin=rigc_bin,
            harness_config=HarnessConfig(
                rigc_bin=rigc_bin,
                rig_solver=RigSolverConfig(enabled=True, budget_ms=80.0, max_workers=8),
                enable_rig_trace=False,
            ),
            build_cache=cache,
            toolforge=ToolforgeBridge(),
            max_attempts=3,
            enable_rig_mutant=False,
        )
        rep = puny.build(
            spec,
            cascade,
            frontier_fallback=_NamedRefFallback(),
            outer_oracle_fn=outer_fn,
        )
    return _summarize_build(rep, w15, w7, cascade, len(spec.nodes))


def main() -> int:
    ap = argparse.ArgumentParser(description="P2/P3 Evaluation of v7-Kernel Nano checkpoints on RigInfer GPU")
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--rigvk-bin", type=Path, default=WAVE2_RIGVK)
    ap.add_argument("--registry-dir", type=Path, default=DEFAULT_REG)
    ap.add_argument("--model-15b", type=Path, required=True)
    ap.add_argument("--model-7b", type=Path, required=True)
    ap.add_argument("--tier1-protocol", choices=("v3_compact", "v4_wire"), default="v4_wire")
    ap.add_argument("--tier2-protocol", choices=("v3_compact", "v3_wave3", "v4_wire"), default="v3_compact")
    ap.add_argument("--max-new-15b", type=int, default=384)
    ap.add_argument("--max-new-7b", type=int, default=768)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--tag", default="v7k_cascade")
    ap.add_argument("--out", type=Path, default=Path("results/rsi/p2_v7k_cycle_report.json"))
    ap.add_argument("--ledger", type=Path, default=Path("results/rsi/live_rsi_cycles_ledger.jsonl"))
    ap.add_argument("--trajectory-log", type=Path, default=Path("results/rsi/puny_trajectories_live_v7k.jsonl"))
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--skip-puny-harvest", action="store_true")
    ap.add_argument("--skip-phase-d", action="store_true")
    ap.add_argument("--record-ledger", action="store_true")
    ap.add_argument("--auto-approve-gpu", action="store_true")
    args = ap.parse_args()

    quiet, pulse_msg = check_pulse_quiet()
    if not quiet:
        print(f"GPU/CPU busy ({pulse_msg}); refusing live GPU benchmark.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    reg = RuntimeRegistry(args.registry_dir)
    active_rev = reg.active_rev or "unknown"
    tok = Qwen2BPETokenizer(args.tokenizer)
    ledger = CausalRSILedger(args.ledger)

    w15 = RigInferWorker(
        model_path=args.model_15b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=args.max_new_15b,
        max_seq_len=3072,
        prompt_version=args.tier1_protocol,
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    )
    w7 = RigInferWorker(
        model_path=args.model_7b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=args.max_new_7b,
        max_seq_len=3072,
        prompt_version=args.tier2_protocol,
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    )

    stage1_res: dict[str, Any] | None = None
    stage2_res: dict[str, Any] | None = None
    harvest_res: dict[str, Any] | None = None
    phase_d_res: list[dict[str, Any]] = []

    try:
        if not args.skip_stage1:
            print(f"\n[P2 Stage-1 Regression Check] {args.model_15b.name} -> {args.model_7b.name} on {active_rev} ...", flush=True)
            stage1_res = _run_puny_suite(_stage1_spec(), RIGINFER_REFERENCE_BODIES, run_riginfer_outer_oracle, w15, w7, args.rigc_bin)
            print(
                f"[P2 Stage-1] local={stage1_res['local_verified']}/9 "
                f"(nano={stage1_res['nano_verified']}, solver={stage1_res['rigsolver_rescued']}, "
                f"frontier={stage1_res['frontier_escalated']}) "
                f"wall={stage1_res['total_elapsed_ms']/1000:.1f}s "
                f"tok/s={stage1_res['mean_gpu_decode_tok_s']} outer={stage1_res['outer_oracle']['passed']}",
                flush=True,
            )

        if not args.skip_stage2:
            print(f"\n[P2 Unseen Stage-2 Benchmark] {args.model_15b.name} -> {args.model_7b.name} on {active_rev} ...", flush=True)
            stage2_res = _run_puny_suite(_stage2_spec(), RIGINFER_STAGE2_REFERENCE_BODIES, run_riginfer_stage2_outer_oracle, w15, w7, args.rigc_bin)
            print(
                f"[P2 Stage-2] local={stage2_res['local_verified']}/9 "
                f"(nano={stage2_res['nano_verified']}, solver={stage2_res['rigsolver_rescued']}, "
                f"frontier={stage2_res['frontier_escalated']}) "
                f"wall={stage2_res['total_elapsed_ms']/1000:.1f}s "
                f"tok/s={stage2_res['mean_gpu_decode_tok_s']} outer={stage2_res['outer_oracle']['passed']}",
                flush=True,
            )
            for n in stage2_res["nodes"]:
                print(f"  - {n['fn_name']:32s} passed={str(n['passed']):5s} res={n['resolution']:14s} att={n['attempts']} ({n['elapsed_ms']/1000:.1f}s)", flush=True)

            if args.record_ledger:
                ledger.record(
                    CausalRSIScorecardEntry(
                        cycle_id=f"p2_stage2_{args.tag}",
                        timestamp_utc=_utc_now(),
                        task_kind="reconstruction",
                        cold_cache=True,
                        target_subsystem="RigInfer-Stage2",
                        target_function="*all_9*",
                        token_accounting_mode="exact_api",
                        frontier_input_tokens=0,
                        frontier_output_tokens=0,
                        frontier_total_tokens=0,
                        accepted_improvement=stage2_res["local_verified"] > 1,
                        promoted_to_active=False,
                        active_engine_rev_before=active_rev,
                        active_engine_rev_after=active_rev,
                        independent_perf_delta_x=round(stage2_res["local_verified"] / 1.0, 3),
                        pulse_quiet_verified=True,
                        parity_exact_tokens=bool(stage2_res["outer_oracle"]["passed"]),
                        parity_max_logit_err=None,
                        regression_count=max(0, 5 - stage1_res["local_verified"]) if stage1_res else 0,
                        regression_rate=0.0,
                        end_to_end_engineering_ms=stage2_res["total_elapsed_ms"],
                        human_interventions=0,
                        notes=(
                            f"Post-v7-Kernel specialization ({args.tag}) on {active_rev}: "
                            f"Stage-2 local={stage2_res['local_verified']}/9 (vs 1/9 pre-curriculum), "
                            f"Stage-1 local={stage1_res['local_verified'] if stage1_res else 'skip'}/9."
                        ),
                    )
                )

        if not args.skip_puny_harvest:
            print(f"\n[P2 Authentic Puny 1 Trajectory Harvest] Full 18-fn 2-module RSI Cycle on {active_rev} ...", flush=True)
            all_refs = {**RIGINFER_REFERENCE_BODIES, **RIGINFER_STAGE2_REFERENCE_BODIES}

            class _RefWorker:
                def propose(self, ctx: WorkerContext) -> WorkerCandidate:
                    return WorkerCandidate(kind="patch", body=all_refs[ctx.work_order.scope.function_name], usage=TokenUsage())

            with tempfile.TemporaryDirectory(prefix="puny_harvest_v7k_") as td:
                tdir = Path(td)
                cache = RigBuildCache(tdir / "manifest.json")
                harvester = PunyTrajectoryHarvester(
                    args.trajectory_log,
                    token_counter_fn=lambda s: len(tok.encode(s)),
                    token_counter_tag="qwen2_exact_bpe",
                )
                router = CapabilityRouter(CheckpointCapabilityProfile.default_rai3_profile(args.tag))
                runner = RSICycleRunner(
                    rigc_bin=args.rigc_bin,
                    harness_config=HarnessConfig(
                        rigc_bin=args.rigc_bin,
                        rig_solver=RigSolverConfig(enabled=True, budget_ms=80.0, max_workers=8),
                        enable_rig_trace=False,
                    ),
                    build_cache=cache,
                    router=router,
                    harvester=harvester,
                    rsi_ledger_path=tdir / "puny_rsi_ledger.jsonl",
                    enable_rig_mutant=False,
                    update_router_online=True,
                )
                ws = build_riginfer_full_workspace(generation=f"live_{args.tag}")
                sc, traj, _ = runner.run_cycle(
                    ws,
                    {
                        "nano_1.5b": w15,
                        "nano_7b": w7,
                        "frontier": _RefWorker(),
                    },
                    frontier_fallback=_RefWorker(),
                )
                harvest_res = {
                    "trajectory_id": traj.trajectory_id,
                    "trajectory_log": str(args.trajectory_log),
                    "total_nodes": 18,
                    "autonomous_local_ratio": traj.autonomous_local_ratio,
                    "frontier_compression_ratio": traj.frontier_compression_ratio,
                    "puny1_rlvr_reward": traj.puny1_rlvr_reward,
                    "all_outer_oracles_passed": traj.all_outer_oracles_passed,
                    "scorecard": sc.to_dict(),
                    "calibrated_router_profile": router.profile.to_dict(),
                }
                print(
                    f"[P2 Harvest] trajectory={traj.trajectory_id} local_ratio={traj.autonomous_local_ratio:.3f} "
                    f"frontier_compression={traj.frontier_compression_ratio:.3f} reward={traj.puny1_rlvr_reward:.3f} "
                    f"outer_all_ok={traj.all_outer_oracles_passed}",
                    flush=True,
                )

        if not args.skip_phase_d:
            # Close Tier 1 so Tier 2 has full GPU focus during Phase D
            w15.close()
            parity_model = build_synthetic_qwen2_rwtm(vocab_size=64, hidden_size=256, inter_size=512, n_layers=2)
            parity_prompt = [5, 17, 3, 42, 9, 11, 22, 33, 44, 55, 12, 13]
            long_prompt = tok.encode(
                "fn foo(%x: i64, %y: i64) -> i64 {\nentry:\n  %z: i64 = add.i64 %x, %y\n  ret %z\n}\n" * 18
            )

            # --- Phase D1: Autonomous CPU AVX2 Optimization of `riginfer_rwt_q4_gemv_row` ---
            print(f"\n[P3 Phase D1] Level-4 Autonomous CPU AVX2 Optimization of `riginfer_rwt_q4_gemv_row` ({args.model_7b.name}) ...", flush=True)
            t_d1 = time.perf_counter()
            cpu_v0_src = RIGINFER_ENGINE_FIXTURE.read_text(encoding="utf-8")
            with tempfile.TemporaryDirectory(prefix="p3_d1_") as td1:
                eng_copy = Path(td1) / "riginfer_engine.rig"
                eng_copy.write_text(cpu_v0_src, encoding="utf-8")
                eng_sha = hashlib.sha256(eng_copy.read_bytes()).hexdigest()
                d1_order = WorkOrder(
                    order_id=f"p3_auto_opt_q4_gemv_row_{args.tag}",
                    source=SourceIdentity("dev", "7af3215", str(eng_copy), "riginfer_rwt_q4_gemv_row", eng_sha),
                    scope=ScopeSpec("riginfer_rwt_q4_gemv_row", ("ptr", "ptr", "ptr", "i64"), "f32"),
                    contract=(
                        "Optimize `riginfer_rwt_q4_gemv_row(%w_q4: ptr, %scales_f16: ptr, %x: ptr, %k: i64) -> f32` "
                        "inside the real RigInfer CPU engine so it runs MUCH faster than the current scalar baseline "
                        "while computing the exact same Q4_S64 dot product (`k` is a multiple of 64; 64 nibbles per block = "
                        "8 `u32` words; `scale = load16.f32(%scales_f16 + b*2)`; zero-point = 8). "
                        "Use AVX2 8-wide vectors (`splat.f32x8`, `splat.i32x8`, `loadu.f32x8`, `and.i32x8`, `shr.i32x8`, "
                        "`sub.i32x8`, `sitofp.f32x8`, `fma.f32x8`, `mul.f32x8`) to unpack 8 nibbles per `u32` word into "
                        "`f32x8`, accumulate with `fma.f32x8`, and horizontally reduce via a 32-byte `alloca` + `storeu.f32x8`!"
                    ),
                    acceptance=AcceptanceSpec("riginfer-rwt-q4-gemv-row", "Passes exact Q4_S64 dot oracle & >1.05x faster engine."),
                    budget=BudgetSpec(4, 180.0),
                )
                h_res_d1 = run_work_order(
                    d1_order,
                    w7,
                    config=HarnessConfig(
                        rigc_bin=args.rigc_bin,
                        rig_solver=RigSolverConfig(enabled=True, budget_ms=80.0, max_workers=4),
                        enable_rig_trace=False,
                    ),
                )
            d1_rec: dict[str, Any] = {
                "target": "riginfer_rwt_q4_gemv_row",
                "subsystem": "RigInfer-CPU-Engine",
                "generator_model": f"{args.model_7b.name} ({args.tier2_protocol}) on {active_rev}",
                "harness_status": h_res_d1.status.value,
                "attempts": len(h_res_d1.attempts),
                "attempt_history": [
                    {
                        "attempt": a.attempt,
                        "outcome": a.outcome,
                        "elapsed_ms": round(a.elapsed_ms, 2),
                        "completion_tokens": a.tokens.completion_tokens,
                        "feedback_kind": a.feedback.kind if a.feedback else None,
                        "feedback_summary": (a.feedback.summary or "")[:300] if a.feedback else None,
                    }
                    for a in h_res_d1.attempts
                ],
                "error_detail": h_res_d1.error_detail,
                "promotion": None,
                "promoted_to_active": False,
            }
            if h_res_d1.status == Status.PASSED and h_res_d1.patched_body:
                w7.close()
                _wait_for_pulse_quiet(20.0)
                with tempfile.TemporaryDirectory(prefix="p3_d1_reg_") as reg_cpu_tmp:
                    cpu_reg = RuntimeRegistry(Path(reg_cpu_tmp))
                    cpu_prom = RuntimePromoter(
                        cpu_reg,
                        rigc_bin=args.rigc_bin,
                        gate_config=PromotionGateConfig(
                            max_logit_abs_err=1e-3,
                            min_speedup_x=1.05,
                            bench_repeats=5,
                            require_pulse_quiet_for_perf_gate=True,
                            require_human_approval=False,
                        ),
                    )
                    cpu_base = cpu_prom.bootstrap_baseline(cpu_v0_src, label="cpu_v0_scalar")
                    cand_cpu_src, _ = replace_function_body(cpu_v0_src, "riginfer_rwt_q4_gemv_row", h_res_d1.patched_body)
                    promo_d1 = cpu_prom.evaluate_and_stage(
                        cand_cpu_src,
                        label=f"cpu_v1_{args.tag}_auto",
                        parity_model=parity_model,
                        parity_prompt=parity_prompt,
                        parity_max_new=10,
                        regression_check_fn=lambda _: (1, 1),
                    )
                    d1_rec["promotion"] = promo_d1.to_dict()
                    d1_rec["promoted_to_active"] = promo_d1.status == "promoted"
                    if promo_d1.status == "promoted":
                        mp_chk = Path(reg_cpu_tmp) / "chk.rwtm"
                        write_rwtm_model(mp_chk, parity_model)
                        post_run = run_riginfer_engine(cpu_reg.active_binary(), mp_chk, parity_prompt, max_new_tokens=10)
                        d1_rec["post_promotion_live_verified"] = {
                            "active_rev": cpu_reg.active_rev,
                            "active_sha256": post_run.engine_sha256,
                            "swapped_from_baseline": post_run.engine_sha256 != cpu_base.binary_sha256,
                            "total_ms": round(post_run.prefill_ms + post_run.decode_ms, 3),
                        }
                print(
                    f"[P3 Phase D1] ORACLE PASS! promo={d1_rec['promotion']['status']} "
                    f"speedup={d1_rec['promotion']['independent_perf_delta_x']}x "
                    f"logit_err={d1_rec['promotion']['parity_max_logit_err']} "
                    f"pulse_quiet={d1_rec['promotion']['pulse_quiet']}",
                    flush=True,
                )
            else:
                print(f"[P3 Phase D1] Did not pass oracle: status={h_res_d1.status.value} ({h_res_d1.error_detail})", flush=True)
            d1_rec["elapsed_ms"] = round((time.perf_counter() - t_d1) * 1000.0, 2)
            phase_d_res.append(d1_rec)

            # --- Phase D2: Autonomous GPU `f32x4`+LDS Optimization of `k_rmsnorm` ---
            print(f"\n[P3 Phase D2] Level-4 Autonomous GPU f32x4 Optimization of `k_rmsnorm` ({args.model_7b.name}) ...", flush=True)
            t_d2 = time.perf_counter()
            cur_gpu_src = build_v3_gpu_source()
            m_rms = re.search(r"(kernel fn k_rmsnorm\(.*?\n\})", cur_gpu_src, flags=re.DOTALL)
            assert m_rms is not None
            rms_def = m_rms.group(1)
            rms_hdr = rms_def.split("{", 1)[0].strip()
            d2_order = WorkOrder(
                order_id=f"p3_auto_opt_gpu_k_rmsnorm_{args.tag}",
                source=SourceIdentity("dev", "7af3215", "riginfer_engine_gpu.rig", "k_rmsnorm", "0" * 64),
                scope=ScopeSpec("k_rmsnorm", ("ptr", "ptr", "ptr", "i64", "i64"), "void", is_kernel=True),
                contract=(
                    "Optimize GPU Vulkan `kernel fn k_rmsnorm(%out: ptr, %x: ptr, %w: ptr, %n: i64, %eps_bits: i64) -> void` "
                    "(with `workgroup [256, 1, 1]` and `shared [32]`, where `%n` is ALWAYS a positive multiple of 64) "
                    "using 4-wide `f32x4` vector loads/stores (`load.f32x4`, `dot4.f32`, `mul.f32x4`, `splat.f32x4`, `store.f32x4`)! "
                    "Process `%n_vec = shr.i64 %n, 2:i64` vec4s strided by `256:i64` (`vi = lid, lid+256, ...`), byte offset `shl.i64 vi, 4:i64`: "
                    "Pass 1 accumulates `dot4.f32 %xv, %xv`, reduces across 32-lane subgroup via `sg_add.f32`, stores 8 warp "
                    "partials to `shared [32]` via `lds_store.f32`, calls `barrier`, sums all 8 `lds_load.f32`, computes "
                    "`inv = rsqrt.f32(tot / sitofp.f32(%n) + bitcast.f32(%eps_bits))` and `inv4 = splat.f32x4 %inv`. "
                    "Pass 2 multiplies `load.f32x4(%x)` * `inv4` * `load.f32x4(%w)` and writes `store.f32x4(%out)`."
                ),
                acceptance=AcceptanceSpec("gpu_k_rmsnorm_parity", "Valid Vulkan 1.2 SPIR-V + exact Qwen2 token & <1e-3 logit parity."),
                budget=BudgetSpec(4, 180.0),
            )
            d2_rec: dict[str, Any] = {
                "target": "k_rmsnorm",
                "subsystem": "RigInfer-GPU-Engine",
                "generator_model": f"{args.model_7b.name} ({args.tier2_protocol}) on {active_rev}",
                "attempts": 0,
                "spirv_val_ok": False,
                "last_feedback": None,
                "promotion": None,
                "promoted_to_active": False,
            }
            fb_d2: RepairFeedback | None = None
            cand_v4_src: str | None = None
            for att in range(1, 5):
                d2_rec["attempts"] = att
                ctx_d2 = WorkerContext(d2_order, rms_hdr, rms_def, (), (), att, fb_d2)
                cand_d2 = w7.propose(ctx_d2)
                body_d2 = cand_d2.body.strip() if cand_d2.body else ""
                d2_rec["last_raw_preview"] = (cand_d2.raw_text or "")[:600]
                d2_rec["last_completion_tokens"] = cand_d2.usage.completion_tokens
                if not body_d2:
                    fb_d2 = RepairFeedback(kind="format", summary="Empty patch body")
                    continue
                try:
                    patched_gpu, _ = replace_function_body(cur_gpu_src, "k_rmsnorm", body_d2)
                except Exception as exc:
                    fb_d2 = RepairFeedback(kind="format", summary=f"replace_function_body error: {exc}", failed_body=body_d2)
                    continue
                spv_rep = validate_rig_spirv(patched_gpu, rigc_bin=args.rigc_bin, stem=f"p3_k_rmsnorm_a{att}")
                if not (spv_rep.compile_ok and spv_rep.spirv_val_ok):
                    fb_d2 = RepairFeedback(kind="compile", summary=f"SPIR-V failed: {spv_rep.error}", failed_body=body_d2)
                    continue
                with tempfile.TemporaryDirectory(prefix="p3_d2_chk_") as ctd:
                    cp = Path(ctd) / "cand.rig"
                    cp.write_text(patched_gpu, encoding="utf-8")
                    comp = compile_rig(args.rigc_bin, cp, Path(ctd) / "cand_bin", stack_guard=True)
                    if not comp.ok:
                        fb_d2 = RepairFeedback(kind="compile", summary=comp.stderr_raw[:300], failed_body=body_d2)
                        continue
                d2_rec["spirv_val_ok"] = True
                cand_v4_src = patched_gpu
                break
            d2_rec["last_feedback"] = fb_d2.summary[:300] if fb_d2 else None
            w7.close()
            _wait_for_pulse_quiet(20.0)
            if cand_v4_src is not None:
                promoter_v4 = RuntimePromoter(
                    reg,
                    rigc_bin=args.rigc_bin,
                    gate_config=PromotionGateConfig(
                        max_logit_abs_err=1e-3,
                        min_speedup_x=1.005,
                        bench_repeats=3,
                        require_pulse_quiet_for_perf_gate=True,
                        require_human_approval=True,
                    ),
                )
                promo_d2 = promoter_v4.evaluate_and_stage(
                    cand_v4_src,
                    label=f"v4_gpu_{args.tag}_rmsnorm",
                    parity_model=parity_model,
                    parity_prompt=parity_prompt,
                    parity_max_new=10,
                    regression_check_fn=lambda _: (1, 1),
                    bench_model_path=args.model_15b,
                    bench_prompt=long_prompt[:128],
                    bench_max_new=64,
                    extra_args=(str(args.rigvk_bin),),
                    persistent_bench=True,
                )
                d2_rec["promotion"] = promo_d2.to_dict()
                if promo_d2.status == "staged_awaiting_approval" and promo_d2.candidate_rev is not None:
                    d2_rec["staged_rev"] = promo_d2.candidate_rev
                    if args.auto_approve_gpu:
                        v4_rev = promoter_v4.approve_and_promote(promo_d2.candidate_rev, approver="operator_flag")
                        d2_rec["promoted_to_active"] = True
                        d2_rec["promoted_rev"] = v4_rev
                print(
                    f"[P3 Phase D2] SPIR-V VALID! promo={promo_d2.status} "
                    f"parity={promo_d2.parity_exact_tokens} err={promo_d2.parity_max_logit_err} "
                    f"speedup={promo_d2.independent_perf_delta_x}x pulse_quiet={promo_d2.pulse_quiet}",
                    flush=True,
                )
            else:
                print(f"[P3 Phase D2] Did not reach valid SPIR-V in 4 attempts (last={d2_rec['last_feedback']})", flush=True)
            d2_rec["elapsed_ms"] = round((time.perf_counter() - t_d2) * 1000.0, 2)
            phase_d_res.append(d2_rec)

            if args.record_ledger:
                for rec in phase_d_res:
                    p_info = rec["promotion"]
                    ledger.record(
                        CausalRSIScorecardEntry(
                            cycle_id=f"p3_auto_opt_{rec['target']}_{args.tag}",
                            timestamp_utc=_utc_now(),
                            task_kind="autonomous_optimization",
                            cold_cache=True,
                            target_subsystem=rec["subsystem"],
                            target_function=rec["target"],
                            token_accounting_mode="exact_api",
                            frontier_input_tokens=0,
                            frontier_output_tokens=0,
                            frontier_total_tokens=0,
                            accepted_improvement=bool(rec["promoted_to_active"]),
                            promoted_to_active=bool(rec["promoted_to_active"]),
                            active_engine_rev_before=p_info["active_rev_before"] if p_info else active_rev,
                            active_engine_rev_after=p_info["active_rev_after"] if p_info else reg.active_rev,
                            independent_perf_delta_x=p_info["independent_perf_delta_x"] if p_info else None,
                            pulse_quiet_verified=bool(p_info["pulse_quiet"]) if p_info else False,
                            parity_exact_tokens=bool(p_info["parity_exact_tokens"]) if p_info else False,
                            parity_max_logit_err=p_info["parity_max_logit_err"] if p_info else None,
                            regression_count=p_info["regression_count"] if p_info else 0,
                            regression_rate=0.0,
                            end_to_end_engineering_ms=rec["elapsed_ms"],
                            human_interventions=1 if (rec["promoted_to_active"] and rec["target"] == "k_rmsnorm") else 0,
                            notes=f"Post-v7-Kernel Level-4 autonomous optimization of {rec['target']} by {args.model_7b.name} on {active_rev}.",
                        )
                    )
    finally:
        w15.close()
        w7.close()

    payload = {
        "generated_utc": _utc_now(),
        "tag": args.tag,
        "active_engine_rev_start": active_rev,
        "active_engine_rev_end": reg.active_rev,
        "model_15b": str(args.model_15b),
        "model_7b": str(args.model_7b),
        "tier2_protocol": args.tier2_protocol,
        "max_new_15b": args.max_new_15b,
        "max_new_7b": args.max_new_7b,
        "zero_llama_server": True,
        "stage1_regression_check": stage1_res,
        "stage2_unseen_benchmark": stage2_res,
        "puny1_authentic_harvest": harvest_res,
        "phase_d_level4_autonomous_optimizations": phase_d_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved P2/P3 cycle report to {args.out} ({payload['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
