"""Paired Colab benchmark. Keep the two process clocks separate from logged phase times."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_run(root: Path, arm: str, rl_dir: Path | None = None) -> dict:
    sft = json.loads((root / f"sft-{arm}" / "train_summary.json").read_text())
    rl = json.loads(((rl_dir or root / f"rl-{arm}") / "v73_rlvr_metrics.json").read_text())
    if not sft["base_weight_fingerprint"] or sft["base_weight_fingerprint"] != rl["fingerprint"]:
        raise ValueError(f"{arm} SFT and policy fingerprints differ")
    steps, evals = rl["steps"], rl["evals"]
    configured_steps = rl.get("args", {}).get("steps", len(steps))
    if (
        not steps
        or len(steps) != configured_steps
        or not evals
        or evals[0]["step"] != 0
        or evals[-1]["step"] != configured_steps
        or not all(r["tasks_total"] for r in evals)
    ):
        raise ValueError(f"{arm} has incomplete RLVR metrics")
    rows = steps + evals
    return {
        "fingerprint": rl["fingerprint"],
        "gpu": rl.get("gpu"),
        "sft_steps": sft["opt_steps"],
        "sft_examples": sft.get("train_examples"),
        "sft_tokens": sft.get("supervised_tokens"),
        "sft_s": sft["train_elapsed_s"],
        "sft_final_val": sft["history"][-1]["val_loss"],
        "train_s": sum(r["elapsed_s"] for r in steps),
        "eval_s": sum(r["elapsed_s"] for r in evals),
        "phase_s": sft["train_elapsed_s"] + sum(r["elapsed_s"] for r in rows),
        "generate_s": sum(r["generate_s"] for r in rows),
        "backward_s": sum(r["backward_s"] for r in steps),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "updates": sum(r["active_groups"] > 0 for r in steps),
        "trajectories": [r.get("trajectory_sha256") for r in rows],
        "work": [
            [
                r["step"],
                r["tasks_total"],
                r["total_candidates"],
                r["prompt_tokens"],
                r["completion_tokens"],
                r.get("active_groups"),
            ]
            for r in rows
        ],
        "repairs": sum(r["repair_successes"] for r in steps),
        "held_out": [
            {
                k: r[k]
                for k in (
                    "step",
                    "compile_count",
                    "best_cases_passed",
                    "tasks_parity_achieved",
                    "verified_improvements_total",
                )
            }
            for r in evals
        ],
    }


def compare(root: Path, wall: dict | None = None, rl_dir: Path | None = None) -> dict:
    ref, fast = read_run(root, "ref"), read_run(root, "fast", rl_dir)
    checks = ("fingerprint", "gpu", "sft_steps", "sft_examples", "sft_tokens", "work", "trajectories")
    unmatched = [k for k in checks if ref[k] != fast[k]]
    if not ref["updates"] or not fast["updates"]:
        unmatched.append("no optimizer signal")
    report = {
        "ref": ref,
        "fast": fast,
        "work_mismatches": unmatched,
        "matched_trajectories": bool(
            all(ref["trajectories"]) and ref["trajectories"] == fast["trajectories"]
        ),
        "phase_ratio": ref["phase_s"] / fast["phase_s"],
    }
    if wall is not None:
        report["process_wall_s"] = wall
        report["process_ratio"] = sum(wall["ref"].values()) / sum(wall["fast"].values())
    return report


def run(cmd, log):
    print("Running", *cmd, flush=True)
    start = time.perf_counter()
    with log.open("x") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--summarize", action="store_true", help="Read an existing pair without using CUDA")
    parser.add_argument("--base-model")
    parser.add_argument("--resume-adapter")
    parser.add_argument("--rigc-bin", type=Path)
    parser.add_argument("--data-dir", type=Path, help="Directory with train.jsonl, val.jsonl and bank.jsonl")
    parser.add_argument("--fp16-base", action="store_true")
    parser.add_argument("--isolate-rl", action="store_true", help="Both RL arms start at reference SFT")
    parser.add_argument("--draft-tokens", type=int, default=1)
    parser.add_argument("--eval-draft-tokens", type=int)
    parser.add_argument("--rig-drafts", type=Path)
    parser.add_argument("--compiler-drafts", action="store_true")
    parser.add_argument("--parallel-drafts", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable checkpointing for RigTrain RL")
    parser.add_argument("--backward-tokens", type=int, default=2400)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--sft-steps", type=int, default=4)
    parser.add_argument("--rl-steps", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-n", type=int, default=2)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if args.summarize:
        print(json.dumps(compare(out), indent=2))
        return
    if not args.base_model or not args.rigc_bin or not os.access(args.rigc_bin, os.X_OK):
        parser.error("Provide --base-model and an executable --rigc-bin")
    blocks = (args.draft_tokens, 1 if args.eval_draft_tokens is None else args.eval_draft_tokens)
    if min(blocks) < 1 or max(blocks) > 64 or args.backward_tokens < 1:
        parser.error("Use block sizes 1 to 64 and a positive backward token budget")
    if (args.rig_drafts or args.compiler_drafts) and max(blocks) == 1:
        parser.error("Proposal sources require a block above one")
    if args.parallel_drafts and args.draft_tokens == 1:
        parser.error("Parallel sampling requires --draft-tokens above one")
    if min(args.repeats, args.sft_steps, args.rl_steps, args.eval_n, args.max_new_tokens) < 1:
        parser.error("Use positive repeat counts and budgets")
    if not shutil.which("spirv-val"):
        parser.error("Install spirv-tools on the runtime")
    import torch

    if not torch.cuda.is_available():
        parser.error("Run the benchmark on a Colab GPU")
    out.mkdir(parents=True, exist_ok=False)
    data = args.data_dir or out / "fixture"
    if not args.data_dir:
        from rigtrain_fixture import build

        build(data)
    files = [data / name for name in ("train.jsonl", "val.jsonl", "bank.jsonl")]
    digests = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in [*files, args.rigc_bin]}
    if args.rig_drafts:
        digests[str(args.rig_drafts)] = hashlib.sha256(args.rig_drafts.read_bytes()).hexdigest()
    manifest = {"args": vars(args), "sha256": digests, "gpu": torch.cuda.get_device_name(), "pairs": []}
    (out / "benchmark.json").write_text(json.dumps(manifest, default=str, indent=2))
    base = ["--base-model", args.base_model, "--seed", str(args.seed)]
    if args.fp16_base:
        base.append("--fp16-base")
    for i in range(args.repeats):
        root = out / f"pair-{i + 1}"
        root.mkdir()
        order = ["ref", "fast"] if i % 2 == 0 else ["fast", "ref"]
        wall = {a: {} for a in order}
        for phase in ("sft", "rl"):
            for arm in order:
                dest = root / f"{phase}-{arm}"
                flags = base + ["--out-dir", str(dest)]
                if arm == "fast":
                    flags.append("--rigtrain")
                if phase == "sft":
                    script = "train_sft_fast.py"
                    flags += [
                        "--dataset",
                        str(files[0]),
                        "--val-dataset",
                        str(files[1]),
                        "--slug",
                        "rt",
                        "--mode",
                        "lora-bf16",
                        "--micro-batch",
                        "2",
                        "--grad-accum",
                        "1",
                        "--max-steps",
                        str(args.sft_steps),
                        "--lr",
                        "3.5e-5",
                        "--skip-export",
                        "--adapter-only",
                        "--grad-ckpt",
                    ]
                    if args.resume_adapter:
                        flags += ["--resume-adapter", args.resume_adapter]
                else:
                    script = "train_v73_multiturn_rlvr.py"
                    init = root / ("sft-ref" if args.isolate_rl else f"sft-{arm}")
                    sft = json.loads((init / "train_summary.json").read_text())
                    if sft["opt_steps"] != args.sft_steps:
                        raise ValueError("SFT step cap exceeds available examples at 1.5 epochs")
                    flags += [
                        "--init-adapter",
                        str(init / "adapter"),
                        "--expected-base-fingerprint",
                        sft["base_weight_fingerprint"],
                        "--rlvr-bank",
                        str(files[2]),
                        "--rigc-bin",
                        str(args.rigc_bin.resolve()),
                        "--steps",
                        str(args.rl_steps),
                        "--grad-accum",
                        "1",
                        "--prompts-per-batch",
                        "2",
                        "--group-size",
                        "3",
                        "--max-new-tokens",
                        str(args.max_new_tokens),
                        "--max-turns",
                        "2",
                        "--allow-localized-patch",
                        "--patch-max-new-tokens",
                        "128",
                        "--eval-n",
                        str(args.eval_n),
                        "--eval-every",
                        "2",
                        "--save-every",
                        "0",
                    ]
                    if arm == "fast":
                        flags += [
                            "--draft-tokens",
                            str(args.draft_tokens),
                            "--backward-tokens",
                            str(args.backward_tokens),
                        ]
                        if args.eval_draft_tokens is not None:
                            flags += ["--eval-draft-tokens", str(args.eval_draft_tokens)]
                        if args.parallel_drafts:
                            flags.append("--parallel-drafts")
                        if args.no_grad_ckpt:
                            flags.append("--no-grad-ckpt")
                        if args.compiler_drafts:
                            flags.append("--compiler-drafts")
                        if args.rig_drafts:
                            flags += ["--rig-drafts", str(args.rig_drafts)]
                wall[arm][phase] = run(
                    [sys.executable, "-u", str(HERE / script), *flags], dest.with_suffix(".log")
                )
        report = compare(root, wall)
        manifest["pairs"].append(report)
        manifest["median_process_ratio"] = (
            None
            if any(p["work_mismatches"] for p in manifest["pairs"])
            else statistics.median(p["process_ratio"] for p in manifest["pairs"])
        )
        (out / "benchmark.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
