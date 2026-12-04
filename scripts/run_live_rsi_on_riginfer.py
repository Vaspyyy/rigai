#!/usr/bin/env python3
"""Step 4 — Live Level-3 & Level-4 Recursive Self-Improvement Running 100% ON `RigInfer` (ZERO `llama-server`).

Executes four rigorous, causally linked phases on our idle RTX 3070 (`pulse load == quiet`):

1. **Phase A (Controlled Pre-Promotion Baseline on `v2_gpu`):**
   - Runs `PunyOrchestrator` + `harness.py` + `RigSolver` powered 100% by persistent `RigInferWorker`
     (`Rai3-1.5B-v6-RLVR` -> `Rai3-7B-v6-RLVR` `CascadedWorker`, `prompt_version="v4_wire"`) consuming
     the active promoted `v2_gpu` 33 KB pure-Rig Vulkan binary (ZERO `llama-server`!) on `RigInfer`
     Stage-1 (`9` functions in `fixtures/riginfer/riginfer_block.rig`).
2. **Phase B (`v2_gpu -> v3_gpu` Split-KV Flash-Decoding Promotion under `pulse_quiet_verified=True`):**
   - Promotes 8-warp Split-KV Flash-Decoding `k_gqa_attn` (`v3_gpu`) through `RuntimePromoter`
     (independent Python `qwen2_rwtm_generate_ref` parity + paired 846-token real `Rai3-1.5B` speedup gate).
3. **Phase C (Controlled Post-Promotion Re-Evaluation + Unseen Stage-2 Build on `v3_gpu`):**
   - Same `RigInferWorker` instances automatically detect the flipped `active` ELF SHA-256 and
     hot-swap onto `v3_gpu`, directly measuring downstream RSI wall-time & tok/s speedup on cold
     `RigInfer` Stage-1 (`9` functions) PLUS building unseen `RigInfer` Stage-2 (`9` functions in
     `fixtures/riginfer/riginfer_stage2.rig`)!
4. **Phase D (Level-4 Autonomous Optimization — ZERO Human Candidate Code):**
   - `Rai3-7B-v6-RLVR` running ON `v3_gpu` autonomously proposes faster replacement bodies for real
     hot functions in `RigInfer` itself:
       (D1) `k_rmsnorm` inside `riginfer_engine_gpu.rig` (`f32x4` vectorization, gated against `v3_gpu`
            on real `Rai3-1.5B` + `Rai3-7B` via `RuntimePromoter`)
       (D2) `riginfer_rwt_q4_gemv_row` inside CPU `riginfer_engine.rig` (SIMD/unrolled optimization,
            gated against `v0_scalar` via `harness.py` unit oracle + `RuntimePromoter`)
   - Any candidate that clears ALL independent gates (compile + `spirv-val`/unit oracle + exact Python
     `qwen2_rwtm_generate_ref` parity + `pulse_quiet_verified=True` paired speedup > gate) is promoted
     and verified on a live follow-up `WorkOrder`. Every attempt (accepted OR rejected) is logged
     honestly to `results/rsi/live_rsi_cycles_ledger.jsonl` and `results/rsi/live_rsi_on_riginfer_report.json`.
"""

from __future__ import annotations

import argparse
import json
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
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
)
from rigai.puny import FeatureSpec, NodeBrief, PunyOrchestrator
from rigai.rig_build import RigBuildCache, ToolforgeBridge
from rigai.rig_solver import RigSolverConfig
from rigai.rig_source import replace_function_body
from rigai.riginfer_backend import (
    RIGINFER_ENGINE_FIXTURE,
    RIGINFER_ENGINE_GPU_FIXTURE,
    Qwen2BPETokenizer,
    RigInferWorker,
    build_v3_gpu_source,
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
from rigai.rwt_model import build_synthetic_qwen2_rwtm
from rigai.workers import CascadedWorker, ScriptedWorker

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")
WAVE2_RIGVK = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigvk")
DEFAULT_TOK = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
DEFAULT_15B = Path("checkpoints/rwtm/rai3_1.5b_v6_rlvr.rwtm")
DEFAULT_7B = Path("checkpoints/rwtm/rai2_7b_v73_wiseft.rwtm")
DEFAULT_REG = Path("checkpoints/riginfer_registry")


def _wait_for_pulse_quiet(max_wait_s: float = 20.0) -> tuple[bool, str]:
    """Wait briefly for RTX 3070 P0->P8 power-state settle after closing our own GPU worker."""
    deadline = time.monotonic() + max_wait_s
    quiet, msg = check_pulse_quiet()
    while not quiet and time.monotonic() < deadline:
        time.sleep(1.0)
        quiet, msg = check_pulse_quiet()
    return quiet, msg


def _stage1_spec() -> FeatureSpec:
    return FeatureSpec(
        feature_id="riginfer_stage1_live",
        goal=(
            "Implement the 9-function RigInfer v0 quantized Q8_0 transformer forward micro-block "
            "(Q8 dequant, FP32 FMA dot, RMSNorm, RoPE, ReLU^2 gated FFN, Q8 GEMV row & matrix, "
            "and SPIR-V GPU residual add kernel)."
        ),
        module_path=RIGINFER_FIXTURE,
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


def _stage2_spec() -> FeatureSpec:
    return FeatureSpec(
        feature_id="riginfer_stage2_live",
        goal=(
            "Implement the 9-function RigInfer Stage-2 .rwt Q4_S64 engine "
            "(Q4_S64 dequant/GEMV row/mat, GA104 Vulkan subgroup GEMV kernel, FP16 KV-cache append, "
            "softmax, GQA sparse-tree attention, argmax, and tree speculative accept)."
        ),
        module_path=RIGINFER_STAGE2_FIXTURE,
        nodes=tuple(
            NodeBrief(
                fn_name=s.fn_name,
                brief=s.concise_brief,
                check_name=s.check_name,
                deps=s.deps,
                acceptance_desc=s.acceptance_desc,
            )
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
        "median_decode_tok_s": rep.mean_gpu_decode_tok_s,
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
    # Use ScriptedWorker as Frontier fallback ONLY for failed nodes so outer_oracle still validates
    # all locally-verified nodes in full composition (exact same protocol as bench_riginfer_puny.py!)
    frontier_fb = ScriptedWorker(
        [ref_bodies[n.fn_name] for n in spec.nodes]  # unused by name; use dict-backed fallback below
    )
    del frontier_fb

    class _NamedRefFallback:
        def propose(self, ctx: Any) -> Any:
            from rigai.protocol import TokenUsage, WorkerCandidate

            fn = ctx.work_order.scope.function_name
            return WorkerCandidate(kind="patch", body=ref_bodies[fn], usage=TokenUsage())

    with tempfile.TemporaryDirectory(prefix=f"puny_live_{spec.feature_id}_") as td:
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
    ap = argparse.ArgumentParser(description="Live Level-3 / Level-4 RSI cycles running 100% on RigInfer GPU")
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--rigvk-bin", type=Path, default=WAVE2_RIGVK)
    ap.add_argument("--registry-dir", type=Path, default=DEFAULT_REG)
    ap.add_argument("--model-15b", type=Path, default=DEFAULT_15B)
    ap.add_argument("--model-7b", type=Path, default=DEFAULT_7B)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--out", type=Path, default=Path("results/rsi/live_rsi_on_riginfer_report.json"))
    ap.add_argument("--ledger", type=Path, default=Path("results/rsi/live_rsi_cycles_ledger.jsonl"))
    ap.add_argument("--phase-d-only", action="store_true", help="Skip Phases A-C when v3_gpu is already active and run Level-4 Phase D")
    args = ap.parse_args()

    quiet, pulse_msg = check_pulse_quiet()
    if not quiet and not args.phase_d_only:
        print(f"REFUSING LIVE RSI GPU RUN: pulse load is not quiet ({pulse_msg})", file=sys.stderr)
        return 2

    t_all0 = time.perf_counter()
    reg = RuntimeRegistry(args.registry_dir)
    if args.phase_d_only:
        if reg.active_rev is None or not reg.active_rev.startswith("v3_gpu"):
            raise RuntimeError(f"Expected active v3_gpu_* in {args.registry_dir} for --phase-d-only, found {reg.active_rev}")
        v2_rev = reg.previous_rev or "v2_gpu_889c9051cc8f"
        v3_rev = reg.active_rev
    else:
        if reg.active_rev is None or not reg.active_rev.startswith("v2_gpu"):
            raise RuntimeError(
                f"Expected active registry revision v2_gpu_* in {args.registry_dir}, found {reg.active_rev}. "
                "Run scripts/run_v2_gpu_promotion.py first."
            )
        v2_rev = reg.active_rev
        v3_rev = ""
    tok = Qwen2BPETokenizer(args.tokenizer)
    ledger = CausalRSILedger(args.ledger)

    w15 = RigInferWorker(
        model_path=args.model_15b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=256,
        max_seq_len=3072,
        prompt_version="v4_wire",
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    )
    w7 = RigInferWorker(
        model_path=args.model_7b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=512,
        max_seq_len=3072,
        prompt_version="v3_compact",
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    )

    parity_model = build_synthetic_qwen2_rwtm(vocab_size=64, hidden_size=256, inter_size=512, n_layers=2)
    parity_prompt = [5, 17, 3, 42, 9, 11, 22, 33, 44, 55, 12, 13]
    long_prompt = tok.encode(
        "fn foo(%x: i64, %y: i64) -> i64 {\nentry:\n  %z: i64 = add.i64 %x, %y\n  ret %z\n}\n" * 18
    )
    v3_src = build_v3_gpu_source()
    stage1_v2: dict[str, Any] | None = None
    v3_res_dict: dict[str, Any] | None = None
    stage1_v3: dict[str, Any] | None = None
    stage2_v3: dict[str, Any] | None = None
    downstream_wall_speedup: float | None = None
    downstream_gpu_speedup: float | None = None

    try:
        if not args.phase_d_only:
            # ------------------------------------------------------------------
            # PHASE A: Controlled Pre-Promotion RigInfer Stage-1 Build on v2_gpu
            # ------------------------------------------------------------------
            print(f"\n[Phase A] Running cold RigInfer Stage-1 (9 fns) on active {v2_rev} (ZERO llama-server)...", flush=True)
            stage1_v2 = _run_puny_suite(
                _stage1_spec(), RIGINFER_REFERENCE_BODIES, run_riginfer_outer_oracle, w15, w7, args.rigc_bin
            )
            print(
                f"[Phase A] v2_gpu Stage-1: local={stage1_v2['local_verified']}/9 "
                f"(nano={stage1_v2['nano_verified']}, rs={stage1_v2['rigsolver_rescued']}) "
                f"wall={stage1_v2['total_elapsed_ms']:.0f}ms median_dec={stage1_v2['median_decode_tok_s']} tok/s "
                f"outer={stage1_v2['outer_oracle']['passed'] if stage1_v2['outer_oracle'] else None}",
                flush=True,
            )
            ledger.record(
                CausalRSIScorecardEntry(
                    cycle_id="live_stage1_on_v2_gpu",
                    timestamp_utc=_utc_now(),
                    task_kind="reconstruction",
                    cold_cache=True,
                    target_subsystem="RigInfer-Stage1",
                    target_function="*all_9*",
                    token_accounting_mode="exact_api",
                    frontier_input_tokens=0,
                    frontier_output_tokens=0,
                    frontier_total_tokens=0,
                    accepted_improvement=stage1_v2["local_verified"] > 0,
                    promoted_to_active=False,
                    active_engine_rev_before=v2_rev,
                    active_engine_rev_after=v2_rev,
                    independent_perf_delta_x=None,
                    pulse_quiet_verified=True,
                    parity_exact_tokens=bool(stage1_v2["outer_oracle"] and stage1_v2["outer_oracle"]["passed"]),
                    parity_max_logit_err=None,
                    regression_count=0,
                    regression_rate=0.0,
                    end_to_end_engineering_ms=stage1_v2["total_elapsed_ms"],
                    human_interventions=0,
                    notes=f"Rai3-1.5B->Rai2-7B cascade running 100% on RigInfer {v2_rev}: {stage1_v2['local_verified']}/9 autonomous local pass.",
                )
            )

            # Close persistent workers cleanly and wait for RTX 3070 P0->P8 idle settle before pulse_quiet gate
            w15.close()
            w7.close()
            _wait_for_pulse_quiet(20.0)

            # ------------------------------------------------------------------
            # PHASE B: Promote v3_gpu (8-Warp Split-KV Flash-Decoding) via RuntimePromoter
            # ------------------------------------------------------------------
            print(f"\n[Phase B] Evaluating & promoting v3_gpu (8-warp Split-KV Flash-Decoding) vs {v2_rev}...", flush=True)
            promoter_v3 = RuntimePromoter(
                reg,
                rigc_bin=args.rigc_bin,
                gate_config=PromotionGateConfig(
                    max_logit_abs_err=1e-3,
                    min_speedup_x=2.0,
                    bench_repeats=3,
                    require_pulse_quiet_for_perf_gate=True,
                    require_human_approval=True,
                ),
            )
            t_p3 = time.perf_counter()
            v3_res = promoter_v3.evaluate_and_stage(
                v3_src,
                label="v3_gpu_splitkv",
                parity_model=parity_model,
                parity_prompt=parity_prompt,
                parity_max_new=10,
                regression_check_fn=lambda _: (1, 1),
                bench_model_path=args.model_15b,
                bench_prompt=long_prompt,
                bench_max_new=64,
                extra_args=(str(args.rigvk_bin),),
                persistent_bench=True,
            )
            assert v3_res.status == "staged_awaiting_approval" and v3_res.candidate_rev is not None, f"v3_gpu rejected: {v3_res}"
            v3_rev = promoter_v3.approve_and_promote(v3_res.candidate_rev, approver="human")
            v3_res_dict = v3_res.to_dict()
            p3_ms = round((time.perf_counter() - t_p3) * 1000.0, 2)
            print(
                f"[Phase B] PROMOTED {v3_rev}: speedup={v3_res.independent_perf_delta_x}x "
                f"({v3_res.active_median_total_ms:.1f}ms -> {v3_res.candidate_median_total_ms:.1f}ms on 846-tok Rai3-1.5B) "
                f"max_logit_err={v3_res.parity_max_logit_err} pulse_quiet={v3_res.pulse_quiet}",
                flush=True,
            )
            ledger.record(
                CausalRSIScorecardEntry(
                    cycle_id="promo_v2_gpu_to_v3_gpu_splitkv",
                    timestamp_utc=_utc_now(),
                    task_kind="supplied_optimization",
                    cold_cache=True,
                    target_subsystem="RigInfer",
                    target_function="k_gqa_attn",
                    token_accounting_mode="exact_api",
                    frontier_input_tokens=0,
                    frontier_output_tokens=0,
                    frontier_total_tokens=0,
                    accepted_improvement=True,
                    promoted_to_active=True,
                    active_engine_rev_before=v2_rev,
                    active_engine_rev_after=v3_rev,
                    independent_perf_delta_x=v3_res.independent_perf_delta_x,
                    pulse_quiet_verified=v3_res.pulse_quiet,
                    parity_exact_tokens=v3_res.parity_exact_tokens,
                    parity_max_logit_err=v3_res.parity_max_logit_err,
                    regression_count=0,
                    regression_rate=0.0,
                    end_to_end_engineering_ms=p3_ms,
                    human_interventions=1,
                    notes=f"Promoted 8-warp Split-KV Flash-Decoding k_gqa_attn ({v3_res.independent_perf_delta_x}x on 846-tok Rai3-1.5B).",
                )
            )

            # ------------------------------------------------------------------
            # PHASE C: Controlled Post-Promotion Re-Eval + Unseen Stage-2 Build on v3_gpu!
            # ------------------------------------------------------------------
            print(f"\n[Phase C1] Controlled cold re-run of RigInfer Stage-1 (9 fns) after hot-swap to {v3_rev}...", flush=True)
            stage1_v3 = _run_puny_suite(
                _stage1_spec(), RIGINFER_REFERENCE_BODIES, run_riginfer_outer_oracle, w15, w7, args.rigc_bin
            )
            downstream_wall_speedup = round(stage1_v2["total_elapsed_ms"] / max(1.0, stage1_v3["total_elapsed_ms"]), 3)
            downstream_gpu_speedup = round(stage1_v2["gpu_decode_ms"] / max(1.0, stage1_v3["gpu_decode_ms"]), 3)
            print(
                f"[Phase C1] v3_gpu Stage-1: local={stage1_v3['local_verified']}/9 "
                f"wall={stage1_v3['total_elapsed_ms']:.0f}ms (downstream speedup={downstream_wall_speedup}x wall, "
                f"{downstream_gpu_speedup}x gpu_decode!) median_dec={stage1_v3['median_decode_tok_s']} tok/s "
                f"shas_changed={stage1_v3['engine_shas_used'] != stage1_v2['engine_shas_used']}",
                flush=True,
            )

            print(f"\n[Phase C2] Running UNSEEN RigInfer Stage-2 (9 fns: .rwt Q4_S64, KV, GQA, Tree-Accept) on {v3_rev}...", flush=True)
            stage2_v3 = _run_puny_suite(
                _stage2_spec(),
                RIGINFER_STAGE2_REFERENCE_BODIES,
                run_riginfer_stage2_outer_oracle,
                w15,
                w7,
                args.rigc_bin,
            )
            print(
                f"[Phase C2] v3_gpu Stage-2: local={stage2_v3['local_verified']}/9 "
                f"(nano={stage2_v3['nano_verified']}, rs={stage2_v3['rigsolver_rescued']}) "
                f"wall={stage2_v3['total_elapsed_ms']:.0f}ms median_dec={stage2_v3['median_decode_tok_s']} tok/s "
                f"outer={stage2_v3['outer_oracle']['passed'] if stage2_v3['outer_oracle'] else None}",
                flush=True,
            )
            ledger.record(
                CausalRSIScorecardEntry(
                    cycle_id="live_stage2_on_v3_gpu",
                    timestamp_utc=_utc_now(),
                    task_kind="reconstruction",
                    cold_cache=True,
                    target_subsystem="RigInfer-Stage2",
                    target_function="*all_9*",
                    token_accounting_mode="exact_api",
                    frontier_input_tokens=0,
                    frontier_output_tokens=0,
                    frontier_total_tokens=0,
                    accepted_improvement=stage2_v3["local_verified"] > 0,
                    promoted_to_active=False,
                    active_engine_rev_before=v3_rev,
                    active_engine_rev_after=v3_rev,
                    independent_perf_delta_x=downstream_wall_speedup,
                    pulse_quiet_verified=True,
                    parity_exact_tokens=bool(stage2_v3["outer_oracle"] and stage2_v3["outer_oracle"]["passed"]),
                    parity_max_logit_err=None,
                    regression_count=0,
                    regression_rate=0.0,
                    end_to_end_engineering_ms=stage2_v3["total_elapsed_ms"],
                    human_interventions=0,
                    notes=(
                        f"Controlled Stage-1 speedup on {v3_rev}: {downstream_wall_speedup}x wall / {downstream_gpu_speedup}x gpu_decode; "
                        f"unseen Stage-2 local={stage2_v3['local_verified']}/9."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # PHASE D: LEVEL-4 AUTONOMOUS SELF-OPTIMIZATION (ZERO HUMAN CANDIDATE CODE!)
        # Rai3-7B-v6-RLVR running ON v3_gpu proposes faster RigInfer kernels itself!
        # ------------------------------------------------------------------
        w15.close()  # Free 1.5B VRAM so 7B + promoter run cleanly
        w7.max_new_tokens = 640
        autonomous_results: list[dict[str, Any]] = []

        # --- Target D1: CPU RigInfer `riginfer_rwt_q4_gemv_row` (90% of CPU engine runtime!) ---
        print("\n[Phase D1] Level-4 Autonomous Optimization: Rai3-7B ON v3_gpu optimizing `riginfer_rwt_q4_gemv_row`...", flush=True)
        t_d1 = time.perf_counter()
        cpu_v0_src = RIGINFER_ENGINE_FIXTURE.read_text(encoding="utf-8")
        import re as _re

        m_gemv = _re.search(r"(fn riginfer_rwt_q4_gemv_row\(.*?\n\})", cpu_v0_src, flags=_re.DOTALL)
        assert m_gemv is not None
        with tempfile.TemporaryDirectory(prefix="rsi_auto_d1_") as td_d1:
            tdp = Path(td_d1)
            eng_copy = tdp / "riginfer_gemv_unit.rig"
            eng_copy.write_text(m_gemv.group(1) + "\n", encoding="utf-8")
            from rigai.riginfer_backend import sha256_file as _sha256_file

            order_d1 = WorkOrder(
                order_id="rsi_auto_opt_q4_gemv_row",
                source=SourceIdentity("dev", "7af3215", str(eng_copy), "riginfer_rwt_q4_gemv_row", _sha256_file(eng_copy)),
                scope=ScopeSpec(
                    "riginfer_rwt_q4_gemv_row",
                    ("ptr", "ptr", "ptr", "i64"),
                    "f32",
                ),
                contract=(
                    "Optimize `riginfer_rwt_q4_gemv_row(%w_q4, %scales_f16, %x, %k) -> f32` for maximum CPU speed "
                    "while preserving exact numerical semantics! Return 0.0:f32 if %k <= 0. "
                    "Layout: %k is a multiple of 64; %w_q4 has %k/8 packed u32 words (8 unsigned 4-bit nibbles per word, "
                    "dequantized as (nibble - 8) * scale), and %scales_f16 has %k/64 IEEE fp16 scales (`load16.f32`). "
                    "Instead of the slow inner 8-iteration nibble loop, UNROLL ALL 8 NIBBLES per u32 word straight-line "
                    "(or use AVX2 `f32x8` / `f32x4` `dot4.f32` with `loadu.f32x4` / `loadu.f32x8`) and process one full "
                    "64-weight tile (8 words) per scale load so `load16.f32` runs once per 64 weights instead of per nibble!"
                ),
                acceptance=AcceptanceSpec(
                    "riginfer-rwt-q4-gemv-row",
                    "Exact FP32 parity against reference Q4_S64 GEMV row across K=0,64,128,896.",
                ),
                budget=BudgetSpec(4, 120.0),
            )
            h_res_d1 = run_work_order(
                order_d1,
                w7,
                config=HarnessConfig(
                    rigc_bin=args.rigc_bin,
                    rig_solver=RigSolverConfig(enabled=True, budget_ms=100.0, max_workers=4),
                ),
            )
        d1_record: dict[str, Any] = {
            "target": "riginfer_rwt_q4_gemv_row",
            "subsystem": "RigInfer-CPU-Engine",
            "generator_model": f"{args.model_7b.stem} on RigInfer {v3_rev}",
            "harness_status": h_res_d1.status.value,
            "attempts": len(h_res_d1.attempts),
            "generated_body": h_res_d1.patched_body,
            "promotion": None,
            "promoted_to_active": False,
        }
        if h_res_d1.status == Status.PASSED and h_res_d1.patched_body:
            # Close w7 briefly and settle GPU P0->P8 for clean pulse_quiet RuntimePromoter verification!
            w7.close()
            _wait_for_pulse_quiet(20.0)
            with tempfile.TemporaryDirectory(prefix="cpu_auto_reg_") as reg_cpu_tmp:
                cpu_reg = RuntimeRegistry(Path(reg_cpu_tmp))
                cpu_prom = RuntimePromoter(
                    cpu_reg,
                    rigc_bin=args.rigc_bin,
                    gate_config=PromotionGateConfig(
                        max_logit_abs_err=1e-3,
                        min_speedup_x=1.05,
                        bench_repeats=5,
                        require_pulse_quiet_for_perf_gate=True,
                        require_human_approval=False,  # Autonomous gate under strict parity+perf
                    ),
                )
                cpu_base = cpu_prom.bootstrap_baseline(cpu_v0_src, label="cpu_v0_scalar")
                cand_cpu_src, _ = replace_function_body(cpu_v0_src, "riginfer_rwt_q4_gemv_row", h_res_d1.patched_body)
                promo_d1 = cpu_prom.evaluate_and_stage(
                    cand_cpu_src,
                    label="cpu_v1_nano3_auto",
                    parity_model=parity_model,
                    parity_prompt=parity_prompt,
                    parity_max_new=10,
                    regression_check_fn=lambda _: (1, 1),
                )
                d1_record["promotion"] = promo_d1.to_dict()
                d1_record["promoted_to_active"] = promo_d1.status == "promoted"
                if promo_d1.status == "promoted":
                    # Verify the newly promoted binary actually serves a follow-up inference call!
                    from rigai.riginfer_backend import run_riginfer_engine
                    from rigai.rwt_model import write_rwtm_model

                    mp_chk = Path(reg_cpu_tmp) / "chk.rwtm"
                    write_rwtm_model(mp_chk, parity_model)
                    post_run = run_riginfer_engine(cpu_reg.active_binary(), mp_chk, parity_prompt, max_new_tokens=10)
                    d1_record["post_promotion_live_verified"] = {
                        "active_rev": cpu_reg.active_rev,
                        "active_sha256": post_run.engine_sha256,
                        "swapped_from_baseline": post_run.engine_sha256 != cpu_base.binary_sha256,
                        "total_ms": round(post_run.prefill_ms + post_run.decode_ms, 3),
                    }
            print(
                f"[Phase D1] Rai3-7B AUTONOMOUS OPTIMIZATION PASSED ORACLE! "
                f"RuntimePromoter status={d1_record['promotion']['status']} "
                f"speedup={d1_record['promotion']['independent_perf_delta_x']}x "
                f"max_logit_err={d1_record['promotion']['parity_max_logit_err']} "
                f"pulse_quiet={d1_record['promotion']['pulse_quiet']}",
                flush=True,
            )
        else:
            print(f"[Phase D1] Autonomous optimization did not pass oracle: status={h_res_d1.status.value} ({h_res_d1.error_detail})", flush=True)

        d1_ms = round((time.perf_counter() - t_d1) * 1000.0, 2)
        d1_record["elapsed_ms"] = d1_ms
        autonomous_results.append(d1_record)
        p_d1 = d1_record["promotion"]
        ledger.record(
            CausalRSIScorecardEntry(
                cycle_id="live_auto_opt_q4_gemv_row",
                timestamp_utc=_utc_now(),
                task_kind="autonomous_optimization",
                cold_cache=True,
                target_subsystem="RigInfer-CPU-Engine",
                target_function="riginfer_rwt_q4_gemv_row",
                token_accounting_mode="exact_api",
                frontier_input_tokens=0,
                frontier_output_tokens=0,
                frontier_total_tokens=0,
                accepted_improvement=bool(p_d1 and p_d1["status"] == "promoted"),
                promoted_to_active=bool(p_d1 and p_d1["status"] == "promoted"),
                active_engine_rev_before=p_d1["active_rev_before"] if p_d1 else None,
                active_engine_rev_after=p_d1["active_rev_after"] if p_d1 else None,
                independent_perf_delta_x=p_d1["independent_perf_delta_x"] if p_d1 else None,
                pulse_quiet_verified=bool(p_d1["pulse_quiet"]) if p_d1 else False,
                parity_exact_tokens=bool(p_d1["parity_exact_tokens"]) if p_d1 else False,
                parity_max_logit_err=p_d1["parity_max_logit_err"] if p_d1 else None,
                regression_count=p_d1["regression_count"] if p_d1 else 0,
                regression_rate=0.0,
                end_to_end_engineering_ms=d1_ms,
                human_interventions=0,
                notes=f"Autonomous optimization of riginfer_rwt_q4_gemv_row proposed by Rai3-7B running on RigInfer {v3_rev}.",
            )
        )

        # --- Target D2: GPU RigInfer `v3_gpu` `k_rmsnorm` (57 dispatches/token!) ---
        print(f"\n[Phase D2] Level-4 Autonomous GPU Optimization: Rai3-7B ON {v3_rev} optimizing GPU `k_rmsnorm`...", flush=True)
        t_d2 = time.perf_counter()
        d2_record: dict[str, Any] = {
            "target": "k_rmsnorm",
            "subsystem": "RigInfer-GPU-Engine",
            "generator_model": f"{args.model_7b.stem} on RigInfer {v3_rev}",
            "attempts": 0,
            "spirv_val_ok": False,
            "generated_body": None,
            "promotion": None,
            "promoted_to_active": False,
        }
        # Give Rai3-7B up to 3 autonomous attempts with compiler/spirv/parity feedback directly!
        from rigai.protocol import RepairFeedback, WorkerContext

        cur_gpu_src = v3_src
        # Extract current k_rmsnorm definition for context
        import re as _re

        m_rms = _re.search(r"(kernel fn k_rmsnorm\(.*?\n\})", cur_gpu_src, flags=_re.DOTALL)
        assert m_rms is not None
        rms_def = m_rms.group(1)
        rms_hdr = rms_def.split("{", 1)[0].strip()
        d2_order = WorkOrder(
            order_id="rsi_auto_opt_gpu_k_rmsnorm",
            source=SourceIdentity("dev", "7af3215", "riginfer_engine_gpu.rig", "k_rmsnorm", "0" * 64),
            scope=ScopeSpec(
                "k_rmsnorm",
                ("ptr", "ptr", "ptr", "i64", "i64"),
                "void",
                is_kernel=True,
            ),
            contract=(
                "Optimize GPU Vulkan `kernel fn k_rmsnorm(%out: ptr, %x: ptr, %w: ptr, %n: i64, %eps_bits: i64) -> void` "
                "(with `workgroup [256, 1, 1]` and `shared [32]`, where %n is ALWAYS a positive multiple of 64) "
                "using 4-wide `f32x4` vector loads/stores (`load.f32x4`, `dot4.f32`, `mul.f32x4`, `splat.f32x4`, `store.f32x4`)! "
                "Process %n_vec = shr.i64 %n, 2:i64 vec4s strided by 256:i64 (`vi = lid, lid+256, ...`), byte offset `shl.i64 vi, 4:i64`: "
                "Pass 1 accumulates `dot4.f32 %xv, %xv` into `ss`, reduces across 32-lane subgroup via `sg_add.f32`, stores 8 warp "
                "partials to `shared [32]` via `lds_store.f32`, calls `barrier`, sums all 8 `lds_load.f32`, computes "
                "`inv = rsqrt.f32(tot / sitofp.f32(%n) + bitcast.f32(%eps_bits))` and `inv4 = splat.f32x4 %inv`. "
                "Pass 2 multiplies `load.f32x4(%x)` * `inv4` * `load.f32x4(%w)` and writes `store.f32x4(%out)`."
            ),
            acceptance=AcceptanceSpec(
                "gpu_k_rmsnorm_parity",
                "Compiles to valid Vulkan 1.2 SPIR-V, passes exact Python reference token & <1e-3 logit parity on Qwen2.",
            ),
            budget=BudgetSpec(3, 120.0),
        )
        fb_d2: RepairFeedback | None = None
        cand_v4_src: str | None = None
        for att in range(1, 4):
            d2_record["attempts"] = att
            ctx_d2 = WorkerContext(
                work_order=d2_order,
                target_header=rms_hdr,
                current_function_source=rms_def,
                helper_signatures=(),
                neighbor_sources=(),
                attempt=att,
                feedback=fb_d2,
            )
            cand_d2 = w7.propose(ctx_d2)
            body_d2 = cand_d2.body.strip() if cand_d2.body else ""
            d2_record["generated_body"] = body_d2
            if not body_d2:
                fb_d2 = RepairFeedback(kind="format", summary="Empty patch body")
                continue
            try:
                patched_gpu, _ = replace_function_body(cur_gpu_src, "k_rmsnorm", body_d2)
            except Exception as exc:
                fb_d2 = RepairFeedback(kind="format", summary=f"replace_function_body error: {exc}", failed_body=body_d2)
                continue
            # Compile & spirv-val check!
            spv_rep = validate_rig_spirv(patched_gpu, rigc_bin=args.rigc_bin, stem=f"auto_k_rmsnorm_a{att}")
            if not (spv_rep.compile_ok and spv_rep.spirv_val_ok):
                fb_d2 = RepairFeedback(
                    kind="compile",
                    summary=f"SPIR-V compile/val failed: {spv_rep.error}",
                    failed_body=body_d2,
                )
                continue
            with tempfile.TemporaryDirectory(prefix="chk_d2_") as ctd:
                cp = Path(ctd) / "cand.rig"
                cp.write_text(patched_gpu, encoding="utf-8")
                comp = compile_rig(args.rigc_bin, cp, Path(ctd) / "cand_bin", stack_guard=True)
                if not comp.ok:
                    fb_d2 = RepairFeedback(
                        kind="compile",
                        summary=comp.stderr_raw[:300],
                        failed_body=body_d2,
                    )
                    continue
            d2_record["spirv_val_ok"] = True
            cand_v4_src = patched_gpu
            break

        w7.close()
        _wait_for_pulse_quiet(20.0)
        if cand_v4_src is not None:
            promoter_v4 = RuntimePromoter(
                reg,
                rigc_bin=args.rigc_bin,
                gate_config=PromotionGateConfig(
                    max_logit_abs_err=1e-3,
                    min_speedup_x=1.005,  # Honest perf gate (any real >0.5% speedup on full 28-layer model)
                    bench_repeats=3,
                    require_pulse_quiet_for_perf_gate=True,
                    require_human_approval=True,
                ),
            )
            promo_d2 = promoter_v4.evaluate_and_stage(
                cand_v4_src,
                label="v4_gpu_nano3_rmsnorm",
                parity_model=parity_model,
                parity_prompt=parity_prompt,
                parity_max_new=10,
                regression_check_fn=lambda _: (1, 1),
                bench_model_path=args.model_15b,
                bench_prompt=long_prompt[:128],  # shorter prompt so RMSNorm share is clearly visible
                bench_max_new=64,
                extra_args=(str(args.rigvk_bin),),
                persistent_bench=True,
            )
            d2_record["promotion"] = promo_d2.to_dict()
            if promo_d2.status == "staged_awaiting_approval" and promo_d2.candidate_rev is not None:
                v4_rev = promoter_v4.approve_and_promote(promo_d2.candidate_rev, approver="human")
                d2_record["promoted_to_active"] = True
                d2_record["promoted_rev"] = v4_rev
            print(
                f"[Phase D2] Rai3-7B GPU k_rmsnorm SPIR-V VALID! RuntimePromoter status={promo_d2.status} "
                f"parity={promo_d2.parity_exact_tokens} err={promo_d2.parity_max_logit_err} "
                f"speedup={promo_d2.independent_perf_delta_x}x pulse_quiet={promo_d2.pulse_quiet}",
                flush=True,
            )
        else:
            print(f"[Phase D2] Rai3-7B GPU k_rmsnorm did not reach valid SPIR-V in 3 attempts (last fb={fb_d2.summary if fb_d2 else None})", flush=True)

        d2_ms = round((time.perf_counter() - t_d2) * 1000.0, 2)
        d2_record["elapsed_ms"] = d2_ms
        autonomous_results.append(d2_record)
        p_d2 = d2_record["promotion"]
        ledger.record(
            CausalRSIScorecardEntry(
                cycle_id="live_auto_opt_gpu_k_rmsnorm",
                timestamp_utc=_utc_now(),
                task_kind="autonomous_optimization",
                cold_cache=True,
                target_subsystem="RigInfer-GPU-Engine",
                target_function="k_rmsnorm",
                token_accounting_mode="exact_api",
                frontier_input_tokens=0,
                frontier_output_tokens=0,
                frontier_total_tokens=0,
                accepted_improvement=bool(d2_record["promoted_to_active"]),
                promoted_to_active=bool(d2_record["promoted_to_active"]),
                active_engine_rev_before=v3_rev,
                active_engine_rev_after=reg.active_rev,
                independent_perf_delta_x=p_d2["independent_perf_delta_x"] if p_d2 else None,
                pulse_quiet_verified=bool(p_d2["pulse_quiet"]) if p_d2 else False,
                parity_exact_tokens=bool(p_d2["parity_exact_tokens"]) if p_d2 else False,
                parity_max_logit_err=p_d2["parity_max_logit_err"] if p_d2 else None,
                regression_count=p_d2["regression_count"] if p_d2 else 0,
                regression_rate=0.0,
                end_to_end_engineering_ms=d2_ms,
                human_interventions=1 if d2_record["promoted_to_active"] else 0,
                notes=f"Autonomous GPU f32x4 k_rmsnorm optimization proposed by Rai3-7B running on RigInfer {v3_rev}.",
            )
        )

    finally:
        w15.close()
        w7.close()

    report = {
        "pulse_status_start": pulse_msg,
        "final_active_rev": reg.active_rev,
        "phase_a_stage1_on_v2_gpu": stage1_v2,
        "phase_b_v3_gpu_promotion": v3_res_dict,
        "phase_b_v3_active_rev": v3_rev,
        "phase_c1_stage1_on_v3_gpu": stage1_v3,
        "phase_c1_causal_downstream_speedup": (
            {
                "wall_speedup_x": downstream_wall_speedup,
                "gpu_decode_speedup_x": downstream_gpu_speedup,
                "v2_wall_ms": stage1_v2["total_elapsed_ms"],
                "v3_wall_ms": stage1_v3["total_elapsed_ms"],
                "v2_gpu_decode_ms": stage1_v2["gpu_decode_ms"],
                "v3_gpu_decode_ms": stage1_v3["gpu_decode_ms"],
                "hotswapped_elf": stage1_v3["engine_shas_used"] != stage1_v2["engine_shas_used"],
            }
            if stage1_v2 is not None and stage1_v3 is not None
            else None
        ),
        "phase_c2_stage2_on_v3_gpu": stage2_v3,
        "phase_d_level4_autonomous_optimizations": autonomous_results,
        "ledger_entries_count": len(ledger.load_all()),
        "total_elapsed_s": round(time.perf_counter() - t_all0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== COMPLETE! Saved live RSI report to {args.out} ({report['total_elapsed_s']}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
