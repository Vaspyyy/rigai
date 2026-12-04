"""Run the progressive RigInfer optimization ladder or verify its controls."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

from rigai.constrained_decode import ConstrainedMode
from rigai.rig_solver import RigSolverConfig
from rigai.riginfer_backend import Qwen2BPETokenizer, RigInferWorker
from rigai.rsi_ladder import DEFAULT_RIGC, RSILadderRunner, build_rsi_ladder_rungs
from rigai.rsi_promote import (
    CausalRSILedger,
    CausalRSIScorecardEntry,
    check_pulse_quiet,
)


def record_ledger(report, path):
    ledger = CausalRSILedger(path)
    targets = {r.rung_id: r for r in build_rsi_ladder_rungs()}
    for row in report["rungs"]:
        p = row["promotion"] or {}
        rung = targets[row["rung_id"]]
        promoted = row["status"] == "promoted"
        stamp = datetime.now(timezone.utc).isoformat()
        ledger.record(
            CausalRSIScorecardEntry(
                cycle_id=f"{rung.rung_id}_{stamp}",
                timestamp_utc=stamp,
                task_kind="supplied_optimization"
                if report["verify_controls"]
                else "autonomous_optimization",
                cold_cache=False,
                target_subsystem="RigInfer GPU" if rung.gpu else "RigInfer CPU",
                target_function=rung.function,
                token_accounting_mode="exact_bpe",
                frontier_input_tokens=0,
                frontier_output_tokens=0,
                frontier_total_tokens=0,
                accepted_improvement=promoted,
                promoted_to_active=promoted,
                active_engine_rev_before=p.get("active_rev_before"),
                active_engine_rev_after=p.get("active_rev_after"),
                independent_perf_delta_x=row["speedup_x"],
                pulse_quiet_verified=p.get("pulse_quiet", False),
                parity_exact_tokens=p.get("parity_exact_tokens", False),
                parity_max_logit_err=p.get("parity_max_logit_err"),
                regression_count=p.get("regression_count", 0),
                regression_rate=p.get("regression_count", 0)
                / max(1, p.get("regression_total", 0)),
                end_to_end_engineering_ms=row["elapsed_ms"],
                human_interventions=0,
                notes=row["status"],
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-controls", action="store_true")
    parser.add_argument(
        "--allow-busy-cpu-check",
        action="store_true",
        help="Validate controls without any benchmark or GPU execution",
    )
    parser.add_argument("--rungs", default="1,2,3,4,5")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--step-bin", type=Path)
    parser.add_argument(
        "--rigvk-bin", type=Path, help="Explicit GPU runtime for live GPU promotion"
    )
    parser.add_argument(
        "--tokenizer", type=Path, help="Defaults to tokenizer.json beside model"
    )
    parser.add_argument("--rigc-bin", type=Path, default=DEFAULT_RIGC)
    parser.add_argument(
        "--constrained-mode",
        choices=get_args(ConstrainedMode),
        default="opcode_type_ssa",
    )
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--wall-clock-s", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--prompt-version", choices=("v3_compact", "v3_wave3"), default="v3_compact")
    parser.add_argument("--solver", action="store_true")
    parser.add_argument("--stateful-v73", action="store_true", help="Enable v7.3 persistent candidate lineage, progressive IR profiling, and adaptive branch pruning")
    parser.add_argument("--localized-patch", action="store_true", help="Request surgical ```rigpatch``` edits on attempt>=2 compiling parents (with --stateful-v73)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("results/rsi/rsi_ladder_report.json")
    )
    parser.add_argument(
        "--record-ledger",
        nargs="?",
        const=Path("results/rsi/rsi_ladder_ledger.jsonl"),
        type=Path,
    )
    args = parser.parse_args()
    if args.allow_busy_cpu_check and not args.verify_controls:
        parser.error("--allow-busy-cpu-check requires --verify-controls")
    try:
        rungs = tuple(map(int, args.rungs.split(",")))
    except ValueError:
        parser.error("--rungs expects comma-separated rung numbers")
    if not args.allow_busy_cpu_check:
        ok, reason = check_pulse_quiet()
        if not ok or reason == "pulse_not_found":
            parser.exit(2, f"Pulse quiet check failed: {reason}\n")
    with ExitStack() as stack:
        worker = None
        if not args.verify_controls:
            if not args.model or not args.step_bin:
                parser.error("--model and --step-bin are required for live generation")
            worker = stack.enter_context(
                RigInferWorker(
                    model_path=args.model,
                    engine_bin=args.step_bin,
                    max_new_tokens=args.max_new_tokens,
                    max_seq_len=4096,
                    persistent=True,
                    tokenizer=Qwen2BPETokenizer(
                        args.tokenizer or args.model.with_name("tokenizer.json")
                    ),
                    temperature=args.temperature,
                    prompt_version=args.prompt_version,
                    constrained_mode=args.constrained_mode,
                    extra_args=(str(args.rigvk_bin),) if args.rigvk_bin else (),
                )
            )
        runner = RSILadderRunner(
            args.rigc_bin,
            samples=args.samples,
            temperature=args.temperature,
            constrained_mode=args.constrained_mode,
            rigvk_bin=args.rigvk_bin,
            gpu_bench_model=args.model,
            solver=RigSolverConfig(enabled=True) if args.solver else None,
            max_attempts=args.max_attempts,
            wall_clock_s=args.wall_clock_s,
            stateful_v73=args.stateful_v73,
            localized_patch=args.localized_patch,
        )
        report = runner.run(
            rungs,
            worker=worker,
            verify_controls=args.verify_controls,
            correctness_only=args.allow_busy_cpu_check,
            out=args.out,
            resume=args.resume,
        )
    if args.record_ledger:
        record_ledger(report, args.record_ledger)
    for row in report["rungs"]:
        print(row["rung_id"], row["status"], row["speedup_x"])
    return int(any(row["status"] == "failed" for row in report["rungs"]))


if __name__ == "__main__":
    raise SystemExit(main())
