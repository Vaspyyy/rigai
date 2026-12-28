"""Audit frozen first choices and timed submissions. No model or training needed."""

import argparse
import gzip
import json
import math
from functools import cache
from pathlib import Path

from bench_rigloop import suite
from fit_rigquality import digest
from rigplan_tasks import ARMS, INDEXED, ROUTED, corpus, fingerprint, groups

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.atlas import Atlas, challenges, separating_probe
from rigai.rigtrain.behavior import execute
from rigai.rigtrain.induction import counterexample, rank
from rigai.rigtrain.pipeline import Pipeline
from rigai.rigtrain.reasoning import PROBES, calibrate, targets


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def check(scores, tasks):
    if (
        fingerprint([(text, p.key) for text, p in corpus()]) != scores["training"]
        or fingerprint({k: [t.prompt for t in values] for k, values in tasks.items()}) != scores["prompts"]
    ):
        raise ValueError("Training or evaluation contracts changed")
    for run in scores["runs"].values():
        predictions = run["predictions"]
        if predictions.keys() != tasks.keys():
            raise ValueError("Missing groups")
        for group, examples in tasks.items():
            rows = predictions[group]
            if set(rows) != {"fast", "control", "plan", "effects"} or any(
                len(x) != len(examples) for x in rows.values()
            ):
                raise ValueError("Incomplete prediction archive")


def audit(path, rigc):
    scores = read(path / "scores.json.gz")
    tasks = groups()
    check(scores, tasks)
    compiler = digest(rigc)
    probes = ((),) + tuple(p for seed in (4111, 4112, 4113, 4114) for p in suite(seed))

    @cache
    def native(candidate):
        observed = execute(candidate, PROBES + probes, rigc)
        if observed != tuple(candidate.run(p) for p in PROBES + probes):
            raise ValueError("Native and proposed semantics diverged")
        return observed

    @cache
    def gold(task):
        return tuple(task.answer(p) for p in PROBES + probes)

    # Retain earlier checks even after enlarging the primary audit. A rare
    # overflow bug disappeared when we switched random seeds during development.
    stress = tuple(p for seed in (333, *range(338, 348)) for p in suite(seed))
    failures = {}

    @cache
    def passes(candidate, task):
        if native(candidate) != gold(task):
            return False
        if candidate == task.plan:
            return True
        bad = next((p for p in stress if candidate.run(p) != task.answer(p)), None)
        if bad is None:
            failure = counterexample(candidate, task.answer, seed=2409, limit=256)
            if failure is None:
                return True
            bad = failure.probe
        observed = execute(candidate, (bad,), rigc)[0]
        if observed == task.answer(bad) or observed != candidate.run(bad):
            raise ValueError("Counterexample did not reproduce natively")
        failures[candidate.key + " vs " + task.plan.key] = bad
        return False

    result = {
        "runtime": scores["runtime"],
        "compiler": compiler,
        "audit_inputs": len(probes),
        "extra_counterexamples": failures,
        "seeds": {},
    }
    for seed, run in scores["runs"].items():
        summary = {}
        for group, examples in tasks.items():
            records = run["predictions"][group]

            summary[group] = {
                branch: sum(
                    passes(next(rank(s, limit=1)), t) for s, t in zip(records[branch], examples, strict=True)
                )
                for branch in ("fast", "control", "plan")
            }
            summary[group]["all_effects"] = sum(
                tuple(y) == targets(t.plan)[1] for y, t in zip(records["effects"], examples, strict=True)
            )
        result["seeds"][seed] = {
            "first_choice": summary,
            "weights": run["weights"],
            "threshold": calibrate(run["predictions"]["dev"]["fast"]),
            "fit_seconds": run["fit_seconds"],
        }

    atlas = Atlas()
    names = {f"{g}/{i}": t for g in ("fresh", "fresh_rewrite") for i, t in enumerate(tasks[g])}

    @cache
    def challenge(task):
        candidates = atlas.candidates(gold(task)[:2])
        if len(candidates) <= 1:
            return None
        return separating_probe(candidates, challenges(148, 33))

    @cache
    def native_third(plan, probe):
        return execute(plan, (probe,), rigc)[0]

    for mode, arms in (("live", ARMS), ("indexed", INDEXED), ("routed", ROUTED)):
        data = read(path / f"{mode}.json.gz")
        submissions = data["requests"]
        if (
            data["rigc"] != compiler
            or data["weights"] != scores["runs"]["17"]["weights"]
            or data["threshold"] != result["seeds"]["17"]["threshold"]
            or names.keys() != submissions.keys()
            or data["gpu"] != scores["runtime"]["gpu"]
            or any(set(row) != set(arms) for row in submissions.values())
        ):
            raise ValueError("Mismatched hardware, weights, requests or arms")
        report = {}
        for arm in arms:
            rows = [submissions[key][arm] for key in names]
            wrong = []
            correct = 0
            rewritten = 0
            for (name, t), row in zip(names.items(), rows, strict=True):
                if not (
                    math.isfinite(row["seconds"])
                    and row["seconds"] > 0
                    and 0 <= row["calls"] <= 8
                    and (mode != "live" or 0 <= row["tried"] <= 8)
                ):
                    raise ValueError("Invalid budget or duration")
                if row["key"] is None:
                    continue
                plan = Pipeline.parse(row["key"])
                actual = native(plan)
                probe = challenge(t) if arm.endswith("3") else None
                if (
                    not row["calls"]
                    or actual[:2] != gold(t)[:2]
                    or row.get("questions", 2) != 2 + int(probe is not None)
                    or (probe is not None and native_third(plan, probe) != t.answer(probe))
                ):
                    raise ValueError("Reported program failed a public check")
                if passes(plan, t):
                    correct += 1
                    rewritten += int(name.startswith("fresh_rewrite/"))
                else:
                    wrong.append(name)
            seconds = sum(r["seconds"] for r in rows)
            report[arm] = {
                "correct": correct,
                "rewrite_correct": rewritten,
                "wrong": wrong,
                "abstain": len(rows) - correct - len(wrong),
                "native_calls": sum(r["calls"] for r in rows),
                "questions": sum(r.get("questions", 2) for r in rows),
                "refined": sum(r["refined"] for r in rows),
                "shortcuts": sum(r["shortcut"] for r in rows),
                "seconds": round(seconds, 5),
                "correct_per_second": round(correct / seconds, 2),
            }
        result[mode] = {"one_time_index_seconds": data.get("index_seconds", 0), "arms": report}
    result["unique_native_programs"] = native.cache_info().currsize
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("results/rigplan"))
    p.add_argument("--rigc", type=Path, default=default_rigc_bin())
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(audit(args.archive, args.rigc), indent=2, sort_keys=True) + "\n")
