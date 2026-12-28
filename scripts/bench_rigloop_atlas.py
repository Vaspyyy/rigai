"""Follow-up experiment on behavioral ambiguity. No learned ranking or training."""

import argparse
import json
from collections import Counter
from functools import cache, partial
from pathlib import Path

from bench_rigloop import suite
from rigloop_tasks import generate, heldout
from rigquality_cases import OUTSIDE, reference

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.atlas import SHORT, Atlas
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.pipeline import SPACE


def workloads():
    bank = heldout()
    initial = bank["recurring"] + bank["novel"]
    fresh = generate(701981, 216, "test", (3, 4), exclude={t.plan for t in initial})
    confirmation = generate(
        140987, 216, "test", (4,), regime="novel", exclude={t.plan for t in initial + fresh}
    )
    return {
        "confirmation": [t.answer for t in confirmation],
        "original": [t.answer for t in initial],
        "fresh": [t.answer for t in fresh],
        "legacy": [partial(reference, t) for t in OUTSIDE],
        "long_only": [
            lambda rows: tuple(x for x, _ in rows[:20]),
            lambda rows: tuple(y if i < 24 else 0 for i, (_, y) in enumerate(rows)),
        ],
    }


def freeze(groups):
    frozen = {}
    for name, pair in (("wide", (WITNESS, CROSS_CHECK)), ("short", SHORT)):
        catalog = Atlas(pair)
        if catalog.size != SPACE:
            raise RuntimeError("Incomplete enumeration")
        for strategy in ("active", "random"):
            key = name + "_" + strategy
            frozen[key] = {
                g: [
                    list(
                        catalog.query(
                            ask,
                            extra=2,
                            seed=483 + i,
                            active=strategy == "active",
                            stress=True,
                            challenge=True,
                        )
                    )
                    for i, ask in enumerate(tasks)
                ]
                for g, tasks in groups.items()
            }
        del catalog
    return frozen


def benchmark(rigc):
    groups = workloads()
    frozen = freeze(groups)
    hidden = suite(136700) + suite(751463)
    for paths in frozen.values():
        for rows in paths.values():
            if any(set(path[-1].questions).intersection(hidden) for path in rows):
                raise ValueError("Overlapping samples")

    @cache
    def native(p):
        outputs = execute(p, hidden, rigc)
        if outputs != tuple(p.run(r) for r in hidden):
            raise ValueError(f"Native semantic mismatch for {p}")
        return outputs

    answers = {g: [tuple(ask(r) for r in hidden) for ask in tasks] for g, tasks in groups.items()}
    curves = {}
    for key, results in frozen.items():
        curves[key] = {}
        for g, paths in results.items():
            curve = []
            for decisions in zip(*paths, strict=True):
                counts = Counter(correct=0, wrong=0, abstain=0, queries=0, ambiguous=0)
                for d, expected in zip(decisions, answers[g], strict=True):
                    counts["queries"] += len(d.questions)
                    counts["ambiguous"] += int(d.remaining > 1)
                    counts[
                        "abstain" if d.plan is None else "correct" if native(d.plan) == expected else "wrong"
                    ] += 1
                curve.append(dict(counts))
            curves[key][g] = curve
    return {
        "programs": SPACE,
        "heldout_cases": len(hidden),
        "native_builds": native.cache_info().misses,
        "columns": [
            "initial_pair",
            "one_followup",
            "two_followups",
            "plus_33_rows",
            "plus_counterexample_if_found",
        ],
        "curves": curves,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    report = benchmark(args.rigc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for key, groups in report["curves"].items():
        print(key, {g: [c["correct"] for c in curve] for g, curve in groups.items()})
