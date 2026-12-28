"""RigQuality. Freeze all proposals before running the native audit."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

from rigquality_cases import OUTSIDE, audit_inputs, prompts, reference, split
from rigquality_transfer import evaluate_transfer
from score_rigquality import fingerprint, requests

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.behavior import (
    CROSS_CHECK,
    GATES,
    PLANS,
    SCANS,
    VALUES,
    WITNESS,
    BehaviorIndex,
    StreamCatalog,
    execute,
    probe_pool,
)
from rigai.rigtrain.intent import pooled

# A separate control. Costs one more query with eight rows, after three tiny ones.
CHALLENGE = ((-55, 33), (13, -17), (0, 0), (13, 1), (-1, 0), (0, 7), (15, 14), (3, -18))
GROUPS = ("dev", "test", "shift", "outside")
BUDGET = 3


def prior(scores):
    """Factorized linear readouts are stored as centilogits."""
    if len(scores) != len(GATES) + len(VALUES) + len(SCANS):
        raise ValueError("Wrong head dimensions")
    gate = scores[: len(GATES)]
    expr = scores[len(GATES) : -len(SCANS)]
    scan = scores[-len(SCANS) :]
    raw = [sum(x) for x in itertools.product(gate, expr, scan)]
    best = max(raw)
    return [math.exp((s - best) / 100) for s in raw]


def tasks(group):
    if group == "outside":
        return tuple(OUTSIDE)
    return tuple(p for p in PLANS if split(p) == ("test" if group == "shift" else group))


def choice_priors(questions, limit):
    for start in range(0, len(questions), 3):
        scores = [v for q in questions[start : start + 3] for v in pooled(q[:limit])]
        yield prior(scores)


def freeze(index, predictions, choices, seed):
    if predictions["prompts_sha256"] != hashlib.sha256(json.dumps(prompts()).encode()).hexdigest():
        raise ValueError("Contract set changed. Refit the readouts.")
    result = {}
    for group in GROUPS:
        work = tasks(group)
        priors = {"uniform": [[1] * len(PLANS)] * len(work)}
        for name in ("base", "rig"):
            priors[name] = [prior(scores) for scores in predictions[name][group]]
            if group in ("test", "shift"):
                for mode, limit in (("single", 1), ("pooled", 2)):
                    priors[f"{name}_choice_{mode}"] = list(choice_priors(choices[name][group], limit))
        # Wrong instructions, same score distribution. Do not feed gold plan IDs to the decoder.
        priors["mismatched"] = (
            priors["rig"][31:] + priors["rig"][:31]
            if len(work) > 31
            else priors["rig"][1:] + priors["rig"][:1]
        )
        arms = {}
        for name, rows in priors.items():
            for strategy in ("active", "random"):
                paths = []
                for i, (task, weights) in enumerate(zip(work, rows, strict=True)):

                    def ask(probe, target=task):
                        return reference(target, probe)

                    path = list(index.decode(weights, ask, budget=BUDGET, strategy=strategy, seed=seed + i))
                    paths.append(path)
                arms[name + "_" + strategy] = paths
        result[group] = arms
    return result


def identify_programs(catalog):
    # The traps intentionally agree with a legal program on the nine rows.
    # Neither was part of witness discovery. Neither is used by a readout.
    traps = {
        "clip127": lambda rows: tuple(min(127, max(-127, x)) for x, _ in rows),
        "first16": lambda rows: tuple(x for x, _ in rows[:16]),
    }
    result = {}
    for name, group in (("all", PLANS), ("outside", OUTSIDE), ("collisions", traps)):
        totals = Counter()
        for task in group:
            fn = traps[task] if name == "collisions" else lambda rows, t=task: reference(t, rows)
            answer = fn(WITNESS)
            for mode, check in (("one", None), ("two", fn(CROSS_CHECK))):
                plan = catalog.identify(answer, check)
                status = "abstain" if plan is None else "match" if plan == task else "wrong"
                totals[mode + "_" + status] += 1
        result[name] = dict(totals)
    return result


def audit(index, frozen, rigc, seed):
    # The audit only sees frozen plans. Execute both ABIs, and check the
    # native fingerprint of every plan against the independent specification.
    hidden = audit_inputs(seed)
    if set(hidden) & (set(index.probes) | {CHALLENGE, WITNESS, CROSS_CHECK}):
        raise ValueError("Overlapping query and audit inputs")
    gold = {p: tuple(reference(p, r) for r in hidden) for p in (*PLANS, *OUTSIDE)}
    native = {}
    for p, row in zip(PLANS, zip(*index.columns, strict=True), strict=True):
        if row != tuple(reference(p, r) for r in index.probes):
            raise ValueError(f"Native public disagreement {p}")
        for names in (("a", "b"), ("left", "right")):
            outputs = execute(p, hidden + (CHALLENGE,), rigc, names=names)
            if outputs[:-1] != gold[p] or outputs[-1] != reference(p, CHALLENGE):
                raise ValueError(f"Native disagreement {p} with {names}")
            native[names, p] = outputs
    report = {}
    for group, arms in frozen.items():
        names = ("left", "right") if group in ("shift", "outside") else ("a", "b")
        work = tasks(group)
        report[group] = {}
        for arm, paths in arms.items():
            curve = []
            for budget in range(BUDGET + 2):
                counts = Counter(correct=0, wrong=0, abstain=0, unique=0, wrong_unique=0, queries=0)
                for target, path in zip(work, paths, strict=True):
                    decision = path[min(budget, BUDGET)]
                    p = decision.plan
                    counts["queries"] += len(decision.questions)
                    if budget > BUDGET and p is not None:
                        counts["queries"] += 1
                        if native[names, p][-1] != reference(target, CHALLENGE):
                            p = None
                    if p is None:
                        counts["abstain"] += 1
                        continue
                    ok = native[names, p][:-1] == gold[target]
                    counts["correct" if ok else "wrong"] += 1
                    if decision.survivors == 1:
                        counts["unique"] += 1
                        counts["wrong_unique"] += int(not ok)
                curve.append(dict(counts))
            report[group][arm] = curve
    return {
        "seed": seed,
        "rigc_sha256": hashlib.sha256(rigc.read_bytes()).hexdigest(),
        "programs": len(PLANS),
        "probes": len(index.probes),
        "hidden_inputs": len(hidden),
        "native_builds": {
            "index": len(PLANS),
            "renamed_audits": len(PLANS) * 2,
            "catalog": len(PLANS),
            "transfer": 32,
        },
        "distinct_public": len(set(zip(*index.columns))),
        "distinct_hidden": len({gold[p] for p in PLANS}),
        "train": len(prompts()["train"]),
        "sizes": {g: len(tasks(g)) for g in GROUPS},
        "budgets": [0, 1, 2, 3, "3+challenge"],
        "curves": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--artifacts", type=Path, default=Path("results/rigquality"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43039)
    parser.add_argument("--probe-seed", type=int, default=83)
    args = parser.parse_args()
    files = {
        name: (args.artifacts / f"{name}.json").read_bytes()
        for name in ("predictions", "choices", "controls")
    }
    predictions, choices, controls = map(json.loads, files.values())
    if choices["sha256"] != fingerprint(requests()) or controls["sha256"] != fingerprint(
        requests(controls_only=True)
    ):
        raise ValueError("Choice prompt mismatch. Regenerate logits.")
    index = BehaviorIndex.build(args.rigc, probe_pool(seed=args.probe_seed))
    frozen = freeze(index, predictions, choices, args.seed)
    catalog = identify_programs(StreamCatalog(args.rigc))
    report = audit(index, frozen, args.rigc, args.seed)
    report["probe_seed"] = args.probe_seed
    report["catalog"] = catalog
    report["transfer"] = evaluate_transfer(choices, controls, args.rigc)
    report["artifact_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for group, arms in report["curves"].items():
        print(group, report["sizes"][group])
        for arm, curve in arms.items():
            print(arm, [c["abstain" if group == "outside" else "correct"] for c in curve])


if __name__ == "__main__":
    main()
