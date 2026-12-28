"""Re-run RL arms from a completed paired RigTrain benchmark on the same Colab VM."""

import argparse
import json
import sys
from pathlib import Path

from bench_rigtrain import HERE, compare, run


def flags(options):
    result = []
    for key, value in options.items():
        name = "--" + key.replace("_", "-")
        if value is True:
            result.append(name)
        elif value is not None and value is not False:
            result.extend([name, str(value)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--extended-eval",
        action="store_true",
        help="Evaluate both final adapters with larger generation budgets instead of running the sweep",
    )
    args = parser.parse_args()
    pair, out = args.pair.resolve(), args.out_dir.resolve()
    source = json.loads((pair / "rl-fast/v73_rlvr_metrics.json").read_text())["args"]
    if not source["rig_drafts"] or not source["rigtrain"] or source["hf_rollouts"]:
        parser.error("Expected a complete --rig-drafts benchmark on this VM")
    baseline = compare(pair)
    if baseline["work_mismatches"] or not baseline["matched_trajectories"]:
        parser.error("Use a matched pair with trajectory hashes as the starting point")
    out.mkdir(parents=True, exist_ok=False)
    if args.extended_eval:
        # Same inference code for both checkpoints, all eight fixture tasks.
        # Zero optimizer steps. Keep these numbers out of the matched training clock.
        for arm in ("ref", "fast"):
            dest = out / arm
            options = {
                **source,
                "out_dir": dest,
                "init_adapter": pair / f"rl-{arm}" / "adapter_final",
                "steps": 0,
                "eval_n": 8,
                "max_new_tokens": 896,
                "eval_prompts_per_batch": 8,
                "draft_tokens": 1,
                "eval_draft_tokens": 6,
                "compiler_drafts": True,
                "parallel_drafts": False,
            }
            run(
                [sys.executable, "-u", str(HERE / "train_v73_multiturn_rlvr.py"), *flags(options)],
                dest.with_suffix(".log"),
            )
        return
    report = {}
    for name, train, greedy, compiler, parallel in [
        ("templates", 1, 6, False, False),
        ("wide", 1, 12, True, False),
        ("sample", 4, 8, True, True),
    ]:
        dest = out / name
        options = {
            **source,
            "out_dir": dest,
            "draft_tokens": train,
            "eval_draft_tokens": greedy,
            "compiler_drafts": compiler,
            "parallel_drafts": parallel,
            "no_grad_ckpt": True,
        }
        wall = run(
            [sys.executable, "-u", str(HERE / "train_v73_multiturn_rlvr.py"), *flags(options)],
            dest.with_suffix(".log"),
        )
        comparison = compare(pair, rl_dir=dest)
        report[name] = {
            "rl_process_s": wall,
            "work_mismatches": comparison["work_mismatches"],
            "matched_trajectories": comparison["matched_trajectories"],
            "metrics": comparison["fast"],
        }
        (out / "sweep.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, wall, comparison["work_mismatches"], flush=True)


if __name__ == "__main__":
    main()
