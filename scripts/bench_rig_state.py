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
    state_evidence,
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
QUESTIONS = 64


def version():
    return digest(
        [
            tomorrow.version(),
            Path(__file__).read_text(),
            *(
                inspect.getsource(m)
                for m in (cases, state_ir, state_library, state_search, state_evidence, transfer_bank)
            ),
        ]
    )


def trial(task, arm, rigc, banks, library, control):
    queries = []

    def oracle(rows):
        if len(queries) >= QUESTIONS:
            raise ValueError("Exceeded public question budget")
        queries.append(rows)
        return task.answer(rows)

    policies = {
        "state": ((), "parts"),
        "practiced": (library.controllers, "parts"),
        "whole": (library.controllers, "whole"),
        "simple": (library.controllers, "simple"),
        "control": (control.controllers, "adaptive"),
        "gated": (library.controllers, "gated"),
        "explore": ((), "adaptive"),
        "adaptive": (library.controllers, "adaptive"),
    }
    start = perf_counter_ns()
    if arm == "transfer":
        result = transfer_bank.portfolio(oracle, rigc, banks)
    else:
        known, strategy = policies["state" if arm == "limited" else arm.removeprefix("limited_")]
        result = state_search.solve(
            oracle,
            rigc,
            known=known,
            strategy=strategy,
            budget=LIMITED if arm.startswith("limited") else 80000,
            question_budget=QUESTIONS,
        )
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
        "priority": bool(result.plan and result.attempts[-1].get("priority_hit")),
        "refinements": sum("counterexample_length" in t for t in result.attempts),
        "route": (result.attempts[-1].get("route") if result.plan else None),
        "abandoned": sum(t.get("abandoned", 0) for t in result.attempts),
        "index_trials": sum(t.get("index_terms", 0) + t.get("root_queries", 0) for t in result.attempts),
        "public_rows": sum(map(len, queries)),
    }


def arms_for(suite):
    if suite in ("regression", "fresh"):
        return ["transfer", "state", "adaptive"]
    return [
        "transfer",
        "state",
        "practiced",
        "limited",
        "limited_whole",
        "limited_simple",
        "limited_control",
        "limited_practiced",
        "limited_gated",
        "limited_explore",
        "limited_adaptive",
        "adaptive",
    ]


def independent_tasks(seed, reserved):
    # Draw independently from the same five families, without matching the
    # specific memory rules. Natural collisions between controllers are allowed.
    used = set(reserved)
    rng = random.Random(seed)
    for i in range(80):
        yield cases.distinct(rng, cases.FAMILIES[i % len(cases.FAMILIES)], used, practice=True)


def train(tasks, rigc, *, size=None):
    library = state_library.Library(rigc)
    lessons = []
    start = perf_counter_ns()
    for task in tasks:
        result = library.learn(task.answer, split="train")
        lessons.append({"id": cases._signature(task), "status": result.reason, "queries": result.questions})
        if size is not None and len(library.controllers) == size:
            break
    if not library.controllers or (size is not None and len(library.controllers) != size):
        raise ValueError("Could not build matched libraries")
    return library, lessons, perf_counter_ns() - start


def run(folder, rigc, exclude):
    with autonomy._lock(folder):
        autonomy.idle()
        manifest = folder / "freeze.gz"
        archive = folder / "memory.json"
        if not manifest.exists():
            seed = secrets.randbits(63)
            library, lessons, practice_ns = train(cases.curriculum(seed), rigc)
            control_seed = secrets.randbits(63)
            random_lessons = independent_tasks(control_seed, [lesson["id"] for lesson in lessons])
            control, control_lessons, control_ns = train(random_lessons, rigc, size=len(library.controllers))
            control.save(folder / "control.json")
            library.save(archive)
            autonomy.idle()
            tomorrow.save(
                manifest,
                {
                    "practice_seed": seed,
                    "lessons": lessons,
                    "practice_ns": practice_ns,
                    "control_seed": control_seed,
                    "control_lessons": control_lessons,
                    "control_ns": control_ns,
                    "control": digest(json.loads((folder / "control.json").read_bytes())),
                    "compiler": library.compiler,
                    "version": version(),
                    "excluded": sorted(set(exclude)),
                    "library": digest(json.loads(archive.read_bytes())),
                    "base": tomorrow.read(cases.ROOT / "end.gz")["bank"],
                },
            )
        frozen = tomorrow.read(manifest)
        library, control = check(frozen, archive, rigc)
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
                trials = {arm: trial(task, arm, rigc, banks, library, control) for arm in arms}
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
    control_file = archive.with_name("control.json")
    if digest(json.loads(control_file.read_bytes())) != frozen["control"]:
        raise ValueError("Changed control library")
    library = state_library.Library.load(archive, rigc)
    control = state_library.Library.load(control_file, rigc)
    if not library.controllers or len(control.controllers) != len(library.controllers):
        raise ValueError("Unequal library sizes")
    return library, control


def tasks(test, frozen):
    training = cases.curriculum(frozen["practice_seed"])
    ids = [cases._signature(task) for task in training]
    if ids != [lesson["id"] for lesson in frozen["lessons"]]:
        raise ValueError("Changed curriculum")
    independent = independent_tasks(frozen["control_seed"], ids)
    control_ids = [lesson["id"] for lesson in frozen["control_lessons"]]
    if control_ids != [cases._signature(next(independent)) for _ in control_ids]:
        raise ValueError("Changed control curriculum")
    excluded = set(frozen["excluded"]) | set(control_ids)
    used = set(ids) | excluded
    for row in cases.exam(test["seed"], training, excluded):
        if row[2] in used:
            raise ValueError("Request overlap")
        used.add(row[2])
        yield row


def verify(record, task, probes, private, rigc):
    truth = tuple(task.answer(rows) for rows in probes)
    for name, sample in record["arms"].items():
        if private.intersection(sample["public"]) or len(set(sample["public"])) != len(sample["public"]):
            raise ValueError("Audit probes leaked into discovery")
        limit = LIMITED if name.startswith("limited") else 80000
        if (
            len(sample["public"]) > QUESTIONS
            or not 0 <= sample["index_trials"] <= sample["transitions"] <= limit
        ):
            raise ValueError("Search or question budget exceeded")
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
            priority=sum(r["priority"] for r in samples),
            refinements=sum(r["refinements"] for r in samples),
            routes={
                route: sum(r["status"] == "correct" and r["route"] == route for r in samples)
                for route in ("whole", "rank", "priority", "explore", "uncertain")
            },
            abandoned=sum(r["abandoned"] > 0 for r in samples),
            index_trials=sum(r["index_trials"] for r in samples),
            max_queries=max(len(r["public"]) for r in samples),
            public_rows=sum(r["public_rows"] for r in samples),
        )
    deltas = {}
    for a, b in (
        ("transfer", "state"),
        ("state", "practiced"),
        ("limited", "limited_practiced"),
        ("limited", "limited_control"),
        ("limited_control", "limited_practiced"),
        ("limited_whole", "limited_practiced"),
        ("limited_simple", "limited_practiced"),
        ("limited", "limited_simple"),
        ("limited", "limited_adaptive"),
        ("limited_practiced", "limited_adaptive"),
        ("limited_gated", "limited_adaptive"),
        ("limited_explore", "limited_adaptive"),
        ("limited_control", "limited_adaptive"),
        ("practiced", "adaptive"),
        ("state", "adaptive"),
    ):
        if a not in scores or b not in scores:
            continue

        def gains(before, after):
            return [
                r["id"]
                for r in records
                if r["arms"][after]["status"] == "correct" and r["arms"][before]["status"] != "correct"
            ]

        deltas[f"{a}_to_{b}"] = {"gained": gains(a, b), "lost": gains(b, a)}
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
    library, control = check(frozen, folder / "memory.json", rigc)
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
        "control_lessons": len(frozen["control_lessons"]),
        "control_queries": sum(r["queries"] for r in frozen["control_lessons"]),
        "control_seconds": round(frozen["control_ns"] / 1e9, 6),
        "controller_overlap": len(set(library.controllers) & set(control.controllers)),
        "probe_count": len(probes),
        "limited_budget": LIMITED,
        "question_budget": QUESTIONS,
        "panel": panel,
    }


def exclusions(path):
    if path.is_dir():
        previous = tomorrow.read(path / "freeze.gz")
        records = tomorrow.read(path / "submissions.gz")["records"]
        return set(previous["excluded"]) | {r["id"] for r in records if r["suite"] != "regression"}
    data = json.loads(path.read_bytes())
    if not isinstance(data, list) or not all(isinstance(s, str) and len(s) == 64 for s in data):
        raise ValueError("Expected a list of task fingerprints")
    return set(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "replay"))
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument(
        "--exclude", type=Path, help="Previous exam folder or JSON list of earlier task fingerprints"
    )
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    directory = args.folder
    if args.command == "run":
        exclude = exclusions(args.exclude) if args.exclude else []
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
