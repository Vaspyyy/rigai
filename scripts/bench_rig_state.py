"""RigState. Practice, freeze the library, then submit and audit native programs."""

from __future__ import annotations

import argparse
import inspect
import json
import random
import secrets
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import rig_state_cases as cases

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import (
    autonomy,
    state_ir,
    state_library,
    state_search,
    tomorrow,
    transfer,
    transfer_bank,
)
from rigai.rigtrain.behavior import execute
from rigai.rigtrain.discovery_library import _tree
from rigai.rigtrain.verified_library import digest

LIMITED = 128


def version():
    return digest(
        [
            tomorrow.version(),
            LIMITED,
            *(
                inspect.getsource(m)
                for m in (cases, state_ir, state_library, state_search, transfer_bank, trial)
            ),
        ]
    )


def trial(task, arm, rigc, banks, library):
    queries = []

    def oracle(rows):
        queries.append(rows)
        return task.answer(rows)

    start = perf_counter_ns()
    if arm == "transfer":
        result = transfer_bank.portfolio(oracle, rigc, banks)
    elif arm == "state":
        result = state_search.solve(oracle, rigc)
    elif arm == "practiced":
        result = library.solve(oracle)
    elif arm == "limited":
        result = state_search.solve(oracle, rigc, budget=LIMITED)
    elif arm == "limited_practiced":
        result = library.solve(oracle, budget=LIMITED)
    else:
        raise ValueError(arm)
    ns = perf_counter_ns() - start
    if len(set(queries)) != len(queries) or len(queries) != result.questions:
        raise ValueError("Invalid public query accounting")
    return {
        "plan": result.plan.key if result.plan else None,
        "reason": result.reason,
        "ns": ns,
        "public": [digest(rows) for rows in queries],
        "transitions": sum(t.get("transitions", 0) for t in result.attempts),
        "reused": bool(result.plan and result.attempts[-1].get("reuse_hit")),
        "refinements": sum("counterexample_length" in t for t in result.attempts),
    }


def arms_for(suite):
    if suite in ("regression", "fresh"):
        return ["transfer", "state"]
    return ["transfer", "state", "practiced", "limited", "limited_practiced"]


def run(folder, rigc, exclude):
    with autonomy._lock(folder):
        autonomy.idle()
        manifest = folder / "freeze.gz"
        archive = folder / "memory.json"
        if not manifest.exists():
            seed = secrets.randbits(63)
            library = state_library.Library(rigc)
            lessons = []
            start = perf_counter_ns()
            for task in cases.curriculum(seed):
                r = library.learn(task.answer, split="train")
                lessons.append({"id": cases._signature(task), "status": r.reason, "queries": r.questions})
            practice_ns = perf_counter_ns() - start
            library.save(archive)
            autonomy.idle()
            tomorrow.save(
                manifest,
                {
                    "practice_seed": seed,
                    "lessons": lessons,
                    "practice_ns": practice_ns,
                    "compiler": library.compiler,
                    "version": version(),
                    "excluded": sorted(set(exclude)),
                    "library": digest(json.loads(archive.read_bytes())),
                    "base": tomorrow.read(cases.ROOT / "end.gz")["bank"],
                },
            )
        frozen = tomorrow.read(manifest)
        library = check(frozen, archive, rigc)
        exam = folder / "exam.gz"
        if not exam.exists():
            tomorrow.save(exam, {"seed": secrets.randbits(63), "freeze": digest(frozen)})
        test = tomorrow.read(exam)
        if test["freeze"] != digest(frozen):
            raise ValueError("Changed baseline")
        responses = folder / "submissions.gz"
        if not responses.exists():
            rng = random.Random(test["seed"])
            banks = transfer_bank.deployment(autonomy.unpack(frozen["base"]))
            records = []
            cohort = list(tasks(test, frozen))
            for i, (suite, family, key, task) in enumerate(cohort):
                if i % 16 == 0:
                    autonomy.idle()
                    print("Submitting", i, suite, flush=True)
                arms = arms_for(suite)
                rng.shuffle(arms)
                trials = {arm: trial(task, arm, rigc, banks, library) for arm in arms}
                records.append({"id": key, "suite": suite, "family": family, "arms": trials})
            autonomy.idle()
            if autonomy.compiler_id(rigc) != frozen["compiler"]:
                raise ValueError("Changed compiler")
            tomorrow.save(responses, {"exam": digest(test), "records": records})
        audit = folder / "audit.gz"
        if not audit.exists():
            tomorrow.save(
                audit, {"submissions": digest(tomorrow.read(responses)), "seed": secrets.randbits(63)}
            )
        return replay(folder, rigc)


def check(frozen, archive, rigc):
    if (
        frozen["version"] != version()
        or frozen["compiler"] != autonomy.compiler_id(rigc)
        or frozen["library"] != digest(json.loads(archive.read_bytes()))
    ):
        raise ValueError("Changed experiment or compiler")
    return state_library.Library.load(archive, rigc)


def tasks(test, frozen):
    training = cases.curriculum(frozen["practice_seed"])
    ids = [cases._signature(task) for task in training]
    if ids != [lesson["id"] for lesson in frozen["lessons"]]:
        raise ValueError("Changed curriculum")
    used = set(ids) | set(frozen["excluded"])
    for row in cases.exam(test["seed"], training, frozen["excluded"]):
        if row[2] in used:
            raise ValueError("Request overlap")
        used.add(row[2])
        yield row


def verify(record, task, probes, private, rigc):
    truth = tuple(task.answer(rows) for rows in probes)
    for name, sample in record["arms"].items():
        if private.intersection(sample["public"]) or len(set(sample["public"])) != len(sample["public"]):
            raise ValueError("Audit probes leaked into discovery")
        if type(sample["ns"]) is not int or sample["ns"] <= 0:
            raise ValueError("Invalid timing")
        raw = sample["plan"]
        sample["status"] = "abstain"
        if raw is not None:
            plan = transfer.Circuit(*_tree(raw)) if name == "transfer" else state_library.decode(raw)
            actual = execute(plan, probes, rigc)
            if actual != tuple(plan.run(x) for x in probes):
                raise ValueError("Native audit differs from interpreter")
            sample["status"] = "correct" if actual == truth else "wrong"


def summary(records):
    rows = [r["arms"] for r in records]
    scores = {}
    for name in sorted(rows[0]):
        samples = [row[name] for row in rows]
        scores[name] = {s: sum(r["status"] == s for r in samples) for s in ("correct", "wrong", "abstain")}
        scores[name].update(
            queries=sum(len(r["public"]) for r in samples),
            seconds=round(sum(r["ns"] for r in samples) / 1e9, 6),
            transitions=sum(r["transitions"] for r in samples),
            reused=sum(r["reused"] for r in samples),
            refinements=sum(r["refinements"] for r in samples),
        )
    deltas = {}
    for a, b in (("transfer", "state"), ("state", "practiced"), ("limited", "limited_practiced")):
        if b not in scores:
            continue

        def gains(before, after):
            return [
                r["id"]
                for r in records
                if r["arms"][after]["status"] == "correct" and r["arms"][before]["status"] != "correct"
            ]

        deltas[b] = {"gained": gains(a, b), "lost": gains(b, a)}
    return {"size": len(rows), "scores": scores, "paired": deltas}


def replay(folder, rigc):
    frozen, test, data, audit = [
        tomorrow.read(folder / f"{label}.gz") for label in ("freeze", "exam", "submissions", "audit")
    ]
    if (
        test["freeze"] != digest(frozen)
        or data["exam"] != digest(test)
        or audit["submissions"] != digest(data)
    ):
        raise ValueError("Broken audit chain")
    library = check(frozen, folder / "memory.json", rigc)
    probes = tuple(cases.private(audit["seed"]))
    private = {digest(x) for x in probes}
    grouped = defaultdict(list)
    for (suite, family, key, task), r in zip(tasks(test, frozen), data["records"], strict=True):
        if (suite, family, key) != (r["suite"], r["family"], r["id"]) or set(r["arms"]) != set(
            arms_for(suite)
        ):
            raise ValueError("Exam composition changed")
        verify(r, task, probes, private, rigc)
        grouped[suite].append(r)
    panel = {}
    for suite, records in grouped.items():
        panel[suite] = summary(records)
        panel[suite]["families"] = {
            f: summary([r for r in records if r["family"] == f])["scores"]
            for f in sorted({r["family"] for r in records})
        }
    return {
        "version": version(),
        "controllers": len(library.controllers),
        "lessons": len(frozen["lessons"]),
        "practice_queries": sum(r["queries"] for r in frozen["lessons"]),
        "practice_seconds": round(frozen["practice_ns"] / 1e9, 6),
        "probe_count": len(probes),
        "limited_budget": LIMITED,
        "panel": panel,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "replay"))
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--exclude", type=Path, help="JSON list of earlier task fingerprints")
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    directory = args.folder
    if args.command == "run":
        exclude = json.loads(args.exclude.read_bytes()) if args.exclude else []
        report = run(directory, args.rigc, exclude)
    else:
        report = replay(directory, args.rigc)
    expected = directory / "report.json"
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    if args.command == "replay" or expected.is_file():
        if expected.read_bytes() != payload:
            raise ValueError("Report differs from native replay")
    else:
        autonomy._atomic(expected, payload)
    print("Controllers", report["controllers"])
    for name, p in report["panel"].items():
        print(name, p["size"], {k: (v["correct"], v["wrong"]) for k, v in p["scores"].items()})


if __name__ == "__main__":
    main()
