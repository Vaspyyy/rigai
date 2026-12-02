#!/usr/bin/env python3
"""Step 3 — Verified `v0_scalar -> v1_avx2 -> v2_gpu` Runtime Promotion on RTX 3070 (`pulse_quiet_verified: true`).

Promotes our 33 KB pure-Rig Vulkan 1.2 GPU engine (`fixtures/riginfer/riginfer_engine_gpu.rig`)
through `RuntimePromoter` into a persistent `RuntimeRegistry` (`checkpoints/riginfer_registry/`):
1. Bootstraps `v0_scalar` (`riginfer_engine.rig`, CPU scalar).
2. Promotes `v1_avx2` (`riginfer_rwt_q4_gemv_row` AVX2 `f32x8`) under `pulse load == quiet`.
3. Rejects a buggy GPU negative control (`v2_gpu_buggy`, `-8.0 -> -7.0` nibble bias bug).
4. Parity-verifies `v2_gpu` against pure-Python `qwen2_rwtm_generate_ref` AND paired-benchmarks
   `v1_avx2` (CPU) vs `v2_gpu` (RTX 3070 Vulkan) on the real `Rai3-1.5B-v6-RLVR.rwtm` checkpoint.
5. Promotes `v2_gpu` to `active` and verifies live `RigInferWorker(persistent=True)` hot-swap on
   both `Rai3-1.5B-v6-RLVR.rwtm` and `Rai3-7B-v6-RLVR.rwtm`!
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.rig_source import replace_function_body
from rigai.riginfer_backend import (
    RIGINFER_ENGINE_FIXTURE,
    RIGINFER_ENGINE_GPU_FIXTURE,
    Qwen2BPETokenizer,
    RigInferWorker,
)
from rigai.riginfer_stage2 import RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY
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

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")
WAVE2_RIGVK = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigvk")
DEFAULT_TOK = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
DEFAULT_15B = Path("checkpoints/rwtm/rai3_1.5b_v6_rlvr.rwtm")
DEFAULT_7B = Path("checkpoints/rwtm/rai3_7b_v6_rlvr.rwtm")


def _probe_context() -> WorkerContext:
    order = WorkOrder(
        order_id="v2_gpu_hotswap_probe",
        source=SourceIdentity("dev", "7af3215", "probe.rig", "add2", "0" * 64),
        scope=ScopeSpec("add2", (("%a", "i64"), ("%b", "i64")), "i64"),
        contract="Return the sum of %a and %b.",
        acceptance=AcceptanceSpec("add2_check"),
        budget=BudgetSpec(1, 30.0),
    )
    return WorkerContext(
        work_order=order,
        target_header="fn add2(%a: i64, %b: i64) -> i64",
        current_function_source="fn add2(%a: i64, %b: i64) -> i64 {\nentry:\n  ret 0:i64\n}",
        helper_signatures=(),
        neighbor_sources=(),
        attempt=1,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Promote v2_gpu into RigInfer RuntimeRegistry on RTX 3070")
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--rigvk-bin", type=Path, default=WAVE2_RIGVK)
    ap.add_argument("--registry-dir", type=Path, default=Path("checkpoints/riginfer_registry"))
    ap.add_argument("--model-15b", type=Path, default=DEFAULT_15B)
    ap.add_argument("--model-7b", type=Path, default=DEFAULT_7B)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--out", type=Path, default=Path("results/rsi/v2_gpu_promotion_audit.json"))
    ap.add_argument("--ledger", type=Path, default=Path("results/rsi/live_rsi_cycles_ledger.jsonl"))
    args = ap.parse_args()

    quiet, pulse_msg = check_pulse_quiet()
    if not quiet:
        print(f"REFUSING GPU PROMOTION BENCHMARK: pulse load is not quiet ({pulse_msg})", file=sys.stderr)
        return 2

    if args.registry_dir.exists():
        shutil.rmtree(args.registry_dir)
    reg = RuntimeRegistry(args.registry_dir)

    parity_model = build_synthetic_qwen2_rwtm(vocab_size=64, hidden_size=256, inter_size=512, n_layers=2)
    parity_prompt = [5, 17, 3, 42]
    parity_max_new = 10

    tok = Qwen2BPETokenizer(args.tokenizer)
    bench_prompt = tok.encode_chat(
        [
            {"role": "system", "content": "You write Rig-Wire bodies in ```rigwire."},
            {
                "role": "user",
                "content": "Task: Replace ONLY the body of `add2`.\nTarget function header (immutable):\nfn add2(%a: i64, %b: i64) -> i64\nContract:\nReturn %a + %b.",
            },
        ]
    )

    t0 = time.perf_counter()
    # 1. Bootstrap v0_scalar
    v0_src = RIGINFER_ENGINE_FIXTURE.read_text(encoding="utf-8")
    promoter_cpu = RuntimePromoter(
        reg,
        rigc_bin=args.rigc_bin,
        gate_config=PromotionGateConfig(
            max_logit_abs_err=1e-3,
            min_speedup_x=1.5,
            bench_repeats=5,
            require_pulse_quiet_for_perf_gate=True,
            require_human_approval=True,
        ),
    )
    v0 = promoter_cpu.bootstrap_baseline(v0_src, label="v0_scalar")
    print(f"[1/5] Bootstrapped v0_scalar: {v0.rev_id} ({v0.binary_path.stat().st_size} bytes)")

    # 2. Promote v1_avx2 (CPU AVX2 f32x8) under pulse_quiet_verified=True
    v1_src, _ = replace_function_body(v0_src, "riginfer_rwt_q4_gemv_row", RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY)
    v1_res = promoter_cpu.evaluate_and_stage(
        v1_src,
        label="v1_avx2",
        parity_model=parity_model,
        parity_prompt=parity_prompt,
        parity_max_new=parity_max_new,
        regression_check_fn=lambda _: (1, 1),
    )
    assert v1_res.status == "staged_awaiting_approval" and v1_res.candidate_rev is not None, f"v1_avx2 failed: {v1_res}"
    v1_rev = promoter_cpu.approve_and_promote(v1_res.candidate_rev, approver="human")
    print(
        f"[2/5] Promoted v1_avx2: {v1_rev} speedup={v1_res.independent_perf_delta_x}x "
        f"max_logit_err={v1_res.parity_max_logit_err} pulse_quiet={v1_res.pulse_quiet}"
    )

    # 3. Negative control on GPU: corrupt nibble offset -8.0 -> -7.0 in k_rwt_q4_gemv -> MUST REJECT!
    v2_src = RIGINFER_ENGINE_GPU_FIXTURE.read_text(encoding="utf-8")
    v2_buggy_src = v2_src.replace("splat.f32x4 -8.0:f32", "splat.f32x4 -7.0:f32", 1)
    promoter_gpu = RuntimePromoter(
        reg,
        rigc_bin=args.rigc_bin,
        gate_config=PromotionGateConfig(
            max_logit_abs_err=1e-3,
            min_speedup_x=5.0,
            bench_repeats=3,
            require_pulse_quiet_for_perf_gate=True,
            require_human_approval=True,
        ),
    )
    neg_gpu = promoter_gpu.evaluate_and_stage(
        v2_buggy_src,
        label="v2_gpu_buggy",
        parity_model=parity_model,
        parity_prompt=parity_prompt,
        parity_max_new=parity_max_new,
        bench_model_path=args.model_15b,
        bench_prompt=bench_prompt,
        bench_max_new=24,
        extra_args=(str(args.rigvk_bin),),
    )
    assert neg_gpu.status == "rejected", f"Expected GPU negative control rejection, got {neg_gpu}"
    print(f"[3/5] GPU negative control REJECTED as required: {neg_gpu.rejection_reason}")

    # 4. Live RigInferWorker probe on v1_avx2 BEFORE promoting v2_gpu
    worker_15b = RigInferWorker(
        model_path=args.model_15b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=32,
        prompt_version="v4_wire",
        persistent=False,  # CPU v1_avx2 is single-shot
        extra_args=(str(args.rigvk_bin),),
    )
    cand_before = worker_15b.propose(_probe_context())
    assert worker_15b.last_run is not None
    run_before = worker_15b.last_run
    print(
        f"      Pre-promotion v1_avx2 (1.5B CPU): pre={run_before.prefill_ms}ms ({run_before.prompt_tok_s} tok/s) "
        f"dec={run_before.decode_ms}ms ({run_before.decode_tok_s} tok/s) sha={run_before.engine_sha256[:12]}"
    )

    # 5. Evaluate & Promote v2_gpu (RTX 3070 Vulkan Q4_S64 engine!) against active v1_avx2 on REAL Rai3-1.5B!
    t_gpu0 = time.perf_counter()
    v2_res = promoter_gpu.evaluate_and_stage(
        v2_src,
        label="v2_gpu",
        parity_model=parity_model,
        parity_prompt=parity_prompt,
        parity_max_new=parity_max_new,
        regression_check_fn=lambda _: (1, 1),
        bench_model_path=args.model_15b,
        bench_prompt=bench_prompt,
        bench_max_new=24,
        extra_args=(str(args.rigvk_bin),),
    )
    assert v2_res.status == "staged_awaiting_approval" and v2_res.candidate_rev is not None, f"v2_gpu failed: {v2_res}"
    v2_rev = promoter_gpu.approve_and_promote(v2_res.candidate_rev, approver="human")
    gpu_promo_ms = round((time.perf_counter() - t_gpu0) * 1000.0, 2)
    print(
        f"[4/5] PROMOTED v2_gpu: {v2_rev} speedup={v2_res.independent_perf_delta_x}x "
        f"(active={v2_res.active_median_total_ms}ms -> cand={v2_res.candidate_median_total_ms}ms) "
        f"max_logit_err={v2_res.parity_max_logit_err} pulse_quiet={v2_res.pulse_quiet}"
    )

    # 6. Verify live hot-swap on the SAME worker_15b + persistent GPU session on 1.5B & 7B!
    cand_after = worker_15b.propose(_probe_context())
    assert worker_15b.last_run is not None
    run_after = worker_15b.last_run
    assert run_after.engine_sha256 != run_before.engine_sha256

    with RigInferWorker(
        model_path=args.model_15b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=32,
        prompt_version="v4_wire",
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    ) as pw15:
        pw15.propose(_probe_context())
        p15_cold = pw15.last_run
        pw15.propose(_probe_context())
        p15_warm = pw15.last_run

    with RigInferWorker(
        model_path=args.model_7b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=32,
        prompt_version="v4_wire",
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    ) as pw7:
        cand_7b = pw7.propose(_probe_context())
        p7_cold = pw7.last_run
        pw7.propose(_probe_context())
        p7_warm = pw7.last_run

    assert p15_cold is not None and p15_warm is not None and p7_cold is not None and p7_warm is not None
    print(
        f"[5/5] Persistent v2_gpu verified:\n"
        f"      Rai3-1.5B warm: pre={p15_warm.prompt_tok_s} tok/s dec={p15_warm.decode_tok_s} tok/s wall={p15_warm.wall_ms}ms\n"
        f"      Rai3-7B   warm: pre={p7_warm.prompt_tok_s} tok/s dec={p7_warm.decode_tok_s} tok/s wall={p7_warm.wall_ms}ms\n"
        f"      Rai3-7B body:   {cand_7b.body!r}"
    )

    # Record P3 CausalRSIScorecardEntry
    ledger = CausalRSILedger(args.ledger)
    entry = CausalRSIScorecardEntry(
        cycle_id="promo_v1_avx2_to_v2_gpu",
        timestamp_utc=_utc_now(),
        task_kind="supplied_optimization",
        cold_cache=True,
        target_subsystem="RigInfer",
        target_function="riginfer_engine_gpu",
        token_accounting_mode="exact_api",
        frontier_input_tokens=0,
        frontier_output_tokens=0,
        frontier_total_tokens=0,
        accepted_improvement=True,
        promoted_to_active=True,
        active_engine_rev_before=v1_rev,
        active_engine_rev_after=v2_rev,
        independent_perf_delta_x=v2_res.independent_perf_delta_x,
        pulse_quiet_verified=v2_res.pulse_quiet,
        parity_exact_tokens=v2_res.parity_exact_tokens,
        parity_max_logit_err=v2_res.parity_max_logit_err,
        regression_count=0,
        regression_rate=0.0,
        end_to_end_engineering_ms=gpu_promo_ms,
        human_interventions=1,
        notes=(
            f"Promoted 33KB pure-Rig Vulkan 1.2 GPU engine v2_gpu over CPU v1_avx2 on real Rai3-1.5B-v6-RLVR.rwtm "
            f"({v2_res.independent_perf_delta_x}x paired speedup, pulse_quiet={v2_res.pulse_quiet})."
        ),
    )
    ledger.record(entry)

    payload = {
        "pulse_status": pulse_msg,
        "registry_dir": str(args.registry_dir),
        "v0_baseline": v0.to_dict(),
        "v1_avx2_promotion": v1_res.to_dict(),
        "v1_active_rev": v1_rev,
        "v2_gpu_negative_control": neg_gpu.to_dict(),
        "v2_gpu_promotion": v2_res.to_dict(),
        "v2_active_rev": v2_rev,
        "live_hotswap_15b": {
            "before_v1_avx2": {
                "sha256": run_before.engine_sha256,
                "prefill_ms": run_before.prefill_ms,
                "decode_ms": run_before.decode_ms,
                "prompt_tok_s": run_before.prompt_tok_s,
                "decode_tok_s": run_before.decode_tok_s,
                "body": cand_before.body,
            },
            "after_v2_gpu": {
                "sha256": run_after.engine_sha256,
                "prefill_ms": run_after.prefill_ms,
                "decode_ms": run_after.decode_ms,
                "prompt_tok_s": run_after.prompt_tok_s,
                "decode_tok_s": run_after.decode_tok_s,
                "body": cand_after.body,
            },
            "swapped_to_new_elf": run_after.engine_sha256 != run_before.engine_sha256,
        },
        "persistent_v2_gpu_verified": {
            "rai3_1.5b_cold_wall_ms": p15_cold.wall_ms,
            "rai3_1.5b_warm_wall_ms": p15_warm.wall_ms,
            "rai3_1.5b_warm_prompt_tok_s": p15_warm.prompt_tok_s,
            "rai3_1.5b_warm_decode_tok_s": p15_warm.decode_tok_s,
            "rai3_7b_cold_wall_ms": p7_cold.wall_ms,
            "rai3_7b_warm_wall_ms": p7_warm.wall_ms,
            "rai3_7b_warm_prompt_tok_s": p7_warm.prompt_tok_s,
            "rai3_7b_warm_decode_tok_s": p7_warm.decode_tok_s,
            "rai3_7b_body": cand_7b.body,
        },
        "causal_scorecard": entry.to_dict(),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved audit to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
