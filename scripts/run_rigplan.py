"""Measure Colab request time including public queries. Keep the private audit separate."""

import argparse
import gzip
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from fit_rigquality import digest
from rigplan_tasks import ARMS, INDEXED, ROUTED, fingerprint, groups

from rigai.rigtrain.atlas import Atlas
from rigai.rigtrain.planner import load_backbone, load_head, predict_plan, solve
from rigai.rigtrain.reasoning import calibrate, resolve


def record(result):
    return {
        "key": result.plan.key if result.plan else None,
        "calls": len(result.native),
        "tried": result.tested,
        "shortcut": result.shortcut,
        "corrected": result.corrected,
        "refined": result.refined,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, nargs="+", required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--rigc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--indexed", action="store_true")
    mode.add_argument("--routed", action="store_true")
    args = parser.parse_args()
    if not (torch.cuda.is_available() and Path("/content").is_dir()):
        parser.error("Use a Colab GPU")
    with gzip.open(args.trained / "scores.json.gz") as f:
        scores = json.load(f)
    if "17" not in scores["runs"]:
        parser.error("The timing protocol uses the preselected seed 17")
    run = scores["runs"]["17"]
    checkpoint = args.trained / "17.pt"
    tasks = groups()
    if (
        digest(checkpoint) != run["weights"]
        or scores["prompts"] != fingerprint({k: [t.prompt for t in items] for k, items in tasks.items()})
        or scores["runtime"]["base"] != [digest(f) for f in sorted(args.base.glob("*.safetensors"))]
        or scores["runtime"]["adapters"] != [digest(f / "adapter_model.safetensors") for f in args.adapters]
    ):
        raise ValueError("Score inputs changed")
    threshold = calibrate(run["predictions"]["dev"]["fast"])
    model, tok = load_backbone(args.base, args.adapters)
    head = load_head(checkpoint, "cuda")

    build = perf_counter()
    atlas = Atlas() if args.indexed or args.routed else None
    index_seconds = perf_counter() - build if atlas else 0
    variants = ROUTED if args.routed else (INDEXED if atlas else ARMS)

    def trial(task, arm):
        text = task.prompt
        torch.cuda.synchronize()
        start = perf_counter()
        if atlas:
            questions = []

            def ask(rows):
                questions.append(rows)
                return task.answer(rows)

            def predict():
                return predict_plan(model, tok, head, text, direct=arm.startswith("direct"))

            decision = resolve(
                atlas,
                ask,
                args.rigc,
                predict=None if arm.startswith("atlas") else predict,
                challenge=arm.endswith("3"),
                selective=arm.startswith("select"),
            )
            torch.cuda.synchronize()
            return dict(record(decision), seconds=perf_counter() - start, questions=len(questions))
        branch, strategy, adaptive = ARMS[arm]
        decision = solve(
            model,
            tok,
            head,
            text,
            task.answer,
            args.rigc,
            branch=branch,
            strategy=strategy,
            threshold=threshold if adaptive else None,
        )
        torch.cuda.synchronize()
        return dict(record(decision), seconds=perf_counter() - start)

    for i, arm in enumerate(variants):
        trial(tasks["dev"][i], arm)
    rng = random.Random(391)
    order = [(group, i) for group in ("fresh", "fresh_rewrite") for i in range(len(tasks[group]))]
    rng.shuffle(order)
    results = {}
    for j, (group, i) in enumerate(order):
        arms = list(variants)
        rng.shuffle(arms)
        results[f"{group}/{i}"] = {name: trial(tasks[group][i], name) for name in arms}
        if j % 30 == 0:
            print("Timed", j, flush=True)
    data = {
        "gpu": torch.cuda.get_device_name(),
        "rigc": digest(args.rigc),
        "weights": run["weights"],
        "threshold": threshold,
        "requests": results,
    }
    if atlas:
        data["index_seconds"] = index_seconds
    with gzip.open(args.out, "wt") as f:
        json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
