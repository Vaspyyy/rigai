#!/usr/bin/env python3
"""CPU-Only End-to-End Audit for Track 1 (RigInfer Stage 2 / .rwt / RigInfer-JIT / Tree-N-Gram)
and Track 2 (Rai Puny 1 Multi-Module Planner, Capability Router, Trajectory Harvester & RSI Cycle).

Zero GPU usage — safe to run while RTX 3070 is training Rai Nano 3.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from rigai.compiler import default_rigc_bin
from rigai.harness import HarnessConfig
from rigai.protocol import WorkerCandidate, WorkerContext
from rigai.puny_rsi import (
    CapabilityRouter,
    CheckpointCapabilityProfile,
    PunyTrajectoryHarvester,
    RSICycleRunner,
    build_riginfer_full_workspace,
)
from rigai.rig_build import RigBuildCache
from rigai.rig_source import parse_functions, replace_function_body
from rigai.rig_wire import rig_to_wire
from rigai.riginfer_jit import (
    RAI_MODEL_SHAPES,
    RigInferJIT,
    simulate_tree_vs_linear_speculation,
)
from rigai.riginfer_stage2 import (
    RIGINFER_STAGE2_REFERENCE_BODIES,
    assemble_stage2_reference_source,
    run_rwt_q4_rigtwin_differential,
)
from rigai.riginfer_suite import RIGINFER_FIXTURE, RIGINFER_REFERENCE_BODIES
from rigai.workers import ScriptedWorker


def _run_tree_ngram_eval() -> dict[str, Any]:
    vocab: dict[str, int] = {}

    def _tok(wire: str) -> list[int]:
        out: list[int] = []
        for line in wire.splitlines():
            for w in line.strip().split():
                if w not in vocab:
                    vocab[w] = len(vocab) + 1
                out.append(vocab[w])
            if "\n" not in vocab:
                vocab["\n"] = len(vocab) + 1
            out.append(vocab["\n"])
        return out

    train_seqs: list[list[int]] = []
    repo_root = Path(__file__).resolve().parents[1]
    for d in (
        Path.home() / "Projekte" / "rigc" / "std",
        repo_root / "fixtures" / "bits",
        repo_root / "fixtures" / "math",
        repo_root / "fixtures" / "mem",
        repo_root / "fixtures" / "voxel",
    ):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.rig")):
            try:
                fns = parse_functions(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fn in fns.values():
                try:
                    seq = _tok(rig_to_wire(fn.body, fn.header))
                    if len(seq) >= 12:
                        train_seqs.append(seq)
                except Exception:
                    continue

    s1_src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    for k, v in RIGINFER_REFERENCE_BODIES.items():
        s1_src, _ = replace_function_body(s1_src, k, v)
    s2_src = assemble_stage2_reference_source()

    eval_seqs: list[list[int]] = []
    for src in (s1_src, s2_src):
        for fn in parse_functions(src).values():
            seq = _tok(rig_to_wire(fn.body, fn.header))
            if len(seq) >= 12:
                eval_seqs.append(seq)

    cold = simulate_tree_vs_linear_speculation(
        train_seqs, eval_seqs, prompt_prefix_len=6, linear_m=16, tree_nodes=22, tree_branch=3, use_rolling_session=False
    )
    session = simulate_tree_vs_linear_speculation(
        train_seqs, eval_seqs, prompt_prefix_len=6, linear_m=16, tree_nodes=22, tree_branch=3, use_rolling_session=True
    )
    return {
        "train_wire_fns": len(train_seqs),
        "eval_riginfer_wire_fns": len(eval_seqs),
        "wire_vocab_size": len(vocab),
        "cold_function": cold,
        "rolling_rigsession": session,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only RSI Stage-2 + Puny 1 End-to-End Audit")
    ap.add_argument("--rigc-bin", type=Path, default=None)
    ap.add_argument("--max-workers", type=int, default=2, help="Keep <=2 when RTX 3070 training is active")
    ap.add_argument("--out", type=Path, default=Path("results/rsi/stage2_puny1_audit.json"))
    args = ap.parse_args()

    rb = args.rigc_bin or default_rigc_bin()
    all_refs = {**RIGINFER_REFERENCE_BODIES, **RIGINFER_STAGE2_REFERENCE_BODIES}

    def _ref_propose(ctx: WorkerContext) -> WorkerCandidate:
        fn = ctx.work_order.scope.function_name
        return WorkerCandidate(kind="patch", body=all_refs[fn])

    # 1. Track 1: RigInfer-JIT static shape SPIR-V + cpu_dispatch + RigTwin 3-way differential
    preset_footprints = {
        name: round(spec.total_rwt_weight_bytes() / (1024**2), 2)
        for name, spec in RAI_MODEL_SHAPES.items()
    }
    jit_checks = {
        "8x896_0.5b": RigInferJIT.verify_static_kernel_cpu_and_spirv("k_rwt_05b_8x896", 8, 896, verify_cpu_dispatch=True, rigc_bin=rb),
        "12x512_unroll2": RigInferJIT.verify_static_kernel_cpu_and_spirv("k_rwt_u2_12x512", 12, 512, unroll_words=2, verify_cpu_dispatch=True, rigc_bin=rb),
        "3584x3584_7b_spirv": RigInferJIT.verify_static_kernel_cpu_and_spirv("k_rwt_7b_3584", 3584, 3584, unroll_words=2, verify_cpu_dispatch=False, rigc_bin=rb),
    }
    rigtwin = run_rwt_q4_rigtwin_differential(rigc_bin=rb, fuzz_iters=1024)
    tree_sim = _run_tree_ngram_eval()

    # 2. Track 2: Full 18-fn 2-module RSI Cycle (cold + warm + Puny 1 SFT/RLVR dataset export)
    with tempfile.TemporaryDirectory(prefix="rsi_stage2_audit_") as tmp:
        td = Path(tmp)
        cache = RigBuildCache(td / ".rigbuild" / "manifest.json")
        harvester = PunyTrajectoryHarvester(td / "puny_trajectories.jsonl")
        ledger_path = td / "rsi_ledger.jsonl"
        router = CapabilityRouter(CheckpointCapabilityProfile.default_rai3_profile("rai3_v6_cascade"))
        runner = RSICycleRunner(
            rigc_bin=rb,
            harness_config=HarnessConfig(rigc_bin=rb),
            build_cache=cache,
            router=router,
            harvester=harvester,
            rsi_ledger_path=ledger_path,
            enable_rig_mutant=True,
            rig_mutant_max_mutants=24,
            rig_mutant_max_workers=args.max_workers,
            rig_mutant_min_kill_rate=0.85,
        )
        ws = build_riginfer_full_workspace(generation="rai3_stage2_cold")
        worker = ScriptedWorker(_ref_propose)
        sc_cold, traj_cold, _ = runner.run_cycle(
            ws,
            {"nano_1.5b": worker, "nano_7b": worker},
            rigtwin_gate_fn=lambda: rigtwin,
            commit_dir=td / "committed",
        )
        # Warm incremental rebuild (0 marginal Frontier tokens, 18/18 cache hits!)
        ws_warm = build_riginfer_full_workspace(generation="rai3_stage2_warm")
        runner.enable_rig_mutant = False
        sc_warm, traj_warm, _ = runner.run_cycle(
            ws_warm,
            {"nano_1.5b": worker, "nano_7b": worker},
            rigtwin_gate_fn=lambda: rigtwin,
        )
        sft_stats = harvester.export_puny1_sft_jsonl(td / "puny1_sft.jsonl")
        rlvr_stats = harvester.export_puny1_rlvr_jsonl(td / "puny1_rlvr.jsonl")

    payload = {
        "track1_riginfer_stage2": {
            "rwt_preset_mib": preset_footprints,
            "jit_static_kernels": jit_checks,
            "rigtwin_rwt_q4_differential": rigtwin,
            "tree_ngram_vs_linear": tree_sim,
        },
        "track2_puny1_rsi": {
            "cold_scorecard": sc_cold.to_dict(),
            "warm_scorecard": sc_warm.to_dict(),
            "cold_frontier_compression": traj_cold.frontier_compression_ratio,
            "cold_puny1_rlvr_reward": traj_cold.puny1_rlvr_reward,
            "warm_cache_hits": traj_warm.cache_hits,
            "sft_export": sft_stats,
            "rlvr_export": rlvr_stats,
            "calibrated_router_profile": router.profile.to_dict(),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if (sc_cold.accepted and sc_warm.accepted and rigtwin["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
