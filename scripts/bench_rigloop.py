"""Replay frozen policies and verify proposed Rig programs. CPU only."""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from functools import cache, partial
from pathlib import Path

from fit_rigloop import evaluation_prompts
from rigloop_tasks import Task, heldout
from rigquality_cases import OUTSIDE, reference

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.induction import from_examples, probes, rank, solve
from rigai.rigtrain.pipeline import MAX, MIN, SPACE, Pipeline
from rigai.rigtrain.verified_library import Library, digest

K = 128


def suite(seed):
    """Private to the evaluator. No answers, seeds or scores are fed back."""
    rng = random.Random(seed)
    alphabet = (MIN, MAX, MAX - 1, MIN + 1, -2, -1, 0, 1, 2, 127, 128, -129)
    return tuple(
        tuple((rng.choice(alphabet), rng.choice(alphabet)) for _ in range(n))
        for n in (2, 4, 7, 9, 16, 31, 64)
    ) + tuple(
        tuple((rng.randint(-31, 31), rng.randint(-31, 31)) for _ in range(n))
        for n in (1, 3, 5, 8, 11, 23, 37, 48)
    )


def read(path):
    if path.is_file():
        return json.loads(gzip.decompress(path.read_bytes()))
    scores = json.loads((path / "predictions.json").read_text())
    logs = {
        name: [json.loads(s) for s in (path / (name + ".jsonl")).read_text().splitlines()]
        for name in scores["history"]
    }
    libraries = {k: json.loads((path / (k + ".library.json")).read_text()) for k in scores["policy"]}
    return {"scores": scores, "logs": logs, "libraries": libraries}


def verify_archive(data, rigc):
    scores = data["scores"]
    if digest(evaluation_prompts()) != scores["prompts_sha256"]:
        raise ValueError("Evaluation prompts changed")
    result = {}
    for arm, trace in scores["history"].items():
        records = data["logs"][arm]
        if len(records) != trace["rounds"][-1]["training_examples"]:
            raise ValueError("Incomplete curriculum")
        for record in records:
            for field in ("positive", "teacher"):
                if Task(Pipeline.parse(record[field]), 0).split != "train":
                    raise ValueError("Split leakage")
        for entry in trace["rounds"]:
            name = entry["name"]
            if name in result:
                continue
            archive = Library.restore(data["libraries"][name], rigc)
            keys = {row["positive"] for row in records[: entry["training_examples"]]}
            if keys != {p.key for p in archive.entries}:
                raise ValueError(f"{name} library and lessons disagree")
            macros = archive.macros()
            if {"/".join(m): n for m, n in macros.items()} != entry["macros"]:
                raise ValueError("Invalid macro history")
            result[name] = tuple(macros)
    return result


def freeze(data, libs):
    scores = data["scores"]
    experiments = {}
    requests = heldout()
    for name, predictions in scores["policy"].items():
        for use_library in (False, True):
            arm = name + ("/reuse" if use_library else "/flat")
            macros = libs[name] if use_library else ()
            groups = {}
            for group, tasks in requests.items():
                paths = []
                for idx, (task, scores_) in enumerate(zip(tasks, predictions[group], strict=True)):
                    logits = [[v / 100 for v in dim] for dim in scores_]
                    options = list(rank(logits, macros=macros, limit=K))
                    if len(options) != K:
                        raise ValueError("Search budget underfilled")
                    pool = probes(1729 + idx, count=12)
                    path = list(solve(options, task.answer, budget=2, pool=pool))
                    random_path = list(solve(options, task.answer, budget=2, pool=pool, active=False))
                    paths.append([path[0].plan, path[1].plan, path[2].plan, random_path[2].plan])
                groups[group] = paths
            experiments[arm] = groups
        print("frozen", name, flush=True)
    return experiments


def broad():
    results = {}
    for group, tasks in {**heldout(), "legacy": list(OUTSIDE)}.items():
        if group.endswith("_rewrite"):
            continue
        rows = []
        for task in tasks:
            ask = task.answer if isinstance(task, Task) else partial(reference, task)
            result = from_examples({r: ask(r) for r in (WITNESS, CROSS_CHECK)})
            rows.append(result)
        results[group] = rows
    return results


def audit(frozen, wide, rigc, seed):
    hidden = suite(seed)
    if set(hidden).intersection(
        [WITNESS, CROSS_CHECK, *[p for i in range(54) for p in probes(1729 + i, 12)]]
    ):
        raise ValueError("Overlapping probes")

    @cache
    def native(p):
        outputs = execute(p, hidden, rigc)
        if outputs != tuple(p.run(r) for r in hidden):
            raise ValueError(f"Native semantic mismatch for {p}")
        return outputs

    def tally(plans, expected):
        counts = Counter(correct=0, wrong=0, abstain=0)
        for p, want in zip(plans, expected, strict=True):
            counts["abstain" if p is None else "correct" if native(p) == want else "wrong"] += 1
        return dict(counts)

    groups = {**heldout(), "legacy": list(OUTSIDE)}
    answers = {}
    for group, tasks in groups.items():
        answers[group] = [
            tuple(t.answer(r) if isinstance(t, Task) else reference(t, r) for r in hidden) for t in tasks
        ]
    metrics = {}
    for key, paths in frozen.items():
        metrics[key] = {
            g: [tally(plans, answers[g]) for plans in zip(*seq, strict=True)] for g, seq in paths.items()
        }
    full = {}
    for group, results in wide.items():
        plans = [r.plan for r in results]
        full[group] = {
            "measured": tally(plans, answers[group]),
            "evaluated": sum(r.evaluated for r in results),
            "prefixes_merged": sum(r.merged for r in results),
        }
        if group == "legacy":
            full[group]["programs"] = {
                name: p.key if p else None for name, p in zip(OUTSIDE, plans, strict=True)
            }
    return {
        "audit_seed": seed,
        "audit_cases": len(hidden),
        "unique_native_builds": native.cache_info().misses,
        "columns": ["text", "active_1", "active_2", "random_2"],
        "curves": metrics,
        "two_large_examples": full,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--data", type=Path, default=Path("results/rigloop/frozen.json.gz"))
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--seed", type=int, default=902791)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = read(args.data)
    libs = verify_archive(data, args.rigc)
    print("verified libraries", flush=True)
    if args.pack:
        args.pack.parent.mkdir(exist_ok=True, parents=True)
        args.pack.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    frozen = freeze(data, libs)
    wide = broad()
    report = audit(frozen, wide, args.rigc, args.seed)
    report.update(
        {
            "grammar": SPACE,
            "budget": K,
            "data_digest": digest(data),
            "history": data["scores"]["history"],
            "runtime": data["scores"]["runtime"],
        }
    )
    for arm, logs in data["logs"].items():
        attempts = [a for r in logs for a in r["recovery"]]
        report["history"][arm]["evidence"] = {
            "verified_negatives": sum(bool(r["negative"]) for r in logs),
            "recovered": sum(bool(r["recovery"]) for r in logs),
            "alternate_programs": sum(r["positive"] != r["teacher"] for r in logs),
            "searches": len(attempts),
            "refuted": sum(r["counterexample"] is not None for r in attempts),
        }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for key, groups in report["curves"].items():
        print(
            key,
            *[
                [
                    sum(groups[g][i]["correct"] for g in groups if g.endswith("_rewrite") == rewritten)
                    for i in range(4)
                ]
                for rewritten in (False, True)
            ],
        )


if __name__ == "__main__":
    main()
