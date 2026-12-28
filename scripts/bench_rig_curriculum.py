"""Measure learning to teach on paired student copies. Never updates a live notebook."""

from __future__ import annotations

import argparse
import json
import random
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, bank_audit, tomorrow
from rigai.rigtrain import bank_practice as bank
from rigai.rigtrain import bank_products as products
from rigai.rigtrain import bank_school as school
from rigai.rigtrain import bank_search as search
from rigai.rigtrain import bank_teacher as teacher
from rigai.rigtrain.verified_library import digest

REFERENCE = Path(__file__).resolve().parents[1] / "results/rig_bank"
PANELS = {"related": 20, "distant": 12}
REPEATS = 3
CYCLES = 3


def version(rigc):
    return {
        **bank_audit._version(rigc),
        "teacher": school.version(),
        "trial": digest(Path(__file__).read_text()),
    }


def _reference():
    state = tomorrow.read(REFERENCE / "service/freeze.gz")["state"]
    starts = [p["skills"] for p in [*state["previous"], state["active"]]]
    exclude = set()
    for folder in (REFERENCE, REFERENCE / "service"):
        for panel in tomorrow.read(folder / "audit.gz")["panels"].values():
            exclude.update(p["signature"] for p in panel)
    return starts, sorted(exclude)


def _records(root, rigc):
    with autonomy._lock(root):
        state = bank._load(root, bank.identity(rigc))
        if state["cycles"] != CYCLES:
            raise ValueError(f"Expected {CYCLES} rounds in a separate fresh school")
        return [
            {name: tomorrow.read(root / name / f"{i:08d}.gz") for name in ("school", "rounds")}
            for i in range(1, CYCLES + 1)
        ]


def _check_path(records):
    # A rejected teacher still contributes experience to the next challenger.
    prior = school._initial()
    active = {"generation": 0, "skills": [], "retain": []}
    seen = []
    for i, record in enumerate(records, 1):
        info, student = record["school"], record["rounds"]
        if (
            info["cycle"] != i
            or info["advice"]["previous"] != prior
            or info["tested"] != seen
            or info["student"] != digest(student)
            or student["parent"] != active
        ):
            raise ValueError("Broken teacher or student lineage")
        prior = info["elected"]
        retain = list(active["retain"])
        for role in ("gate", "confirm"):
            for pair in student.get(role, {}).get("pairs", []):
                seen.append(pair["signature"])
                if bank.wins(pair):
                    retain.append({"problem": pair["problem"], "signature": pair["signature"]})
        if student["summary"]["accepted"]:
            active = {"generation": i, "skills": student["proposal"], "retain": retain}
    return prior


def _teach(args):
    rigc, raw, batches, catalog = args
    start = search.decode(raw)
    model = teacher.learn(batches)
    choices = teacher.choose(model, catalog, start, controls=True)
    fixed = replace(model, pair_weight=1)
    choices["fixed_weight"] = teacher.choose(fixed, catalog, start)["teacher"]
    # Independently train even when two methods picked the same book.
    students = {name: school.teach(seed, start, rigc, lambda: None) for name, seed in choices.items()}
    direct = bank_audit._prior(catalog, len(start) + bank.ADDITIONS)
    privileged = tuple(e for e in direct if e not in start)[: bank.ADDITIONS]
    return {"start": start, "catalog": catalog, "students": students, "privileged": start + privileged}


def _prepare(records, starts, seed, rigc, workers):
    prior = _check_path(records)
    # Decide what gets tested before any exam seed exists. With no accepted
    # teacher, label the final proposal experimental rather than deployed.
    batches = prior["champion"] or prior["batches"]
    rng = random.Random(seed)
    jobs = [(rigc, skills, batches, rng.getrandbits(63)) for _ in range(REPEATS) for skills in starts]
    return list(workers.map(_teach, jobs))


def _grade(args):
    group, exams, rigc = args
    policies = {"start": search.decode(group["start"]), "direct": search.decode(group["privileged"])}
    policies.update({name: search.decode(x["skills"]) for name, x in group["students"].items()})
    return {
        name: bank.compare(tasks, policies, rigc, probe_seed, lambda: None)
        for name, (tasks, probe_seed) in exams.items()
    }


def _exam(frozen, seed, rigc, workers):
    rng = random.Random(seed)
    seen = set(frozen["excluded"])
    jobs = []
    for group in frozen["groups"]:
        panels = {}
        for name, count in PANELS.items():
            tasks = list(
                products.products(
                    rng.getrandbits(63), "audit", count, distant=name == "distant", exclude=seen
                )
            )
            seen.update(products.signature(t.update) for t in tasks)
            panels[name] = (tasks, rng.getrandbits(63))
        jobs.append((group, panels, rigc))
    return list(workers.map(_grade, jobs))


def _paired(classes, control):
    wins = [sum(bank.wins(p, control, "teacher") for p in pairs) for pairs in classes]
    losses = [sum(bank.wins(p, "teacher", control) for p in pairs) for pairs in classes]
    delta = [a - b for a, b in zip(wins, losses, strict=True)]
    # Resample whole classrooms within each starting level. Individual tasks
    # share the same notebook, so treating them as independent is misleading.
    rng = random.Random(137)
    levels = len(classes) // REPEATS
    draws = sorted(
        sum(sum(rng.choices(delta[i::levels], k=REPEATS)) for i in range(levels)) for _ in range(5000)
    )
    return {
        "gained": sum(wins),
        "lost": sum(losses),
        "net": sum(delta),
        "by_class": delta,
        "bootstrap_95": [draws[125], draws[4874]],
    }


def summarize(frozen, seed, graded):
    classes = [[p for name in PANELS for p in group[name]] for group in graded]
    flat = [p for group in classes for p in group]
    totals = bank.totals(flat)
    history = frozen["records"]
    prior = _check_path(history)
    costs = {}
    for name in frozen["groups"][0]["students"]:
        copies = [g["students"][name] for g in frozen["groups"]]
        costs[name] = {
            "calls": sum(c["calls"] for c in copies),
            "exercises": sum(len(c["practice"]) for c in copies),
            "new_skills": sum(
                len(c["skills"]) - len(g["start"]) for c, g in zip(copies, frozen["groups"], strict=True)
            ),
        }
    return {
        "freeze": digest(frozen),
        "seed": seed,
        "audit": digest(graded),
        "tasks": len(flat),
        "classes": len(classes),
        "excluded": len(frozen["excluded"]),
        "active_revision": prior["revision"],
        "teacher_trials": [
            dict(
                r["school"]["elected"]["last"],
                weight=r["school"]["advice"]["trial"]["pair_weight"],
                student_accepted=r["rounds"]["summary"]["accepted"],
            )
            for r in history
        ],
        "limits": {"books": teacher.BOOKS, "exercises": bank.LESSONS, "new_skills": bank.ADDITIONS},
        "student_costs": costs,
        "totals": totals,
        "panels": {name: bank.totals([p for group in graded for p in group[name]]) for name in PANELS},
        "against": {name: _paired(classes, name) for name in totals if name != "teacher"},
    }


def run(root, output, rigc, workers):
    autonomy.idle()
    identity = version(rigc)
    records = _records(root, rigc)
    starts, exclude = _reference()
    seed = secrets.randbits(63)
    groups = _prepare(records, starts, seed, rigc, workers)
    frozen = {
        "version": identity,
        "records": records,
        "starts": starts,
        "excluded": exclude,
        "catalog_seed": seed,
        "groups": groups,
    }
    output.mkdir(parents=True, exist_ok=False)
    tomorrow.save(output / "freeze.gz", frozen)
    autonomy.idle()
    exam = secrets.randbits(63)
    graded = _exam(frozen, exam, rigc, workers)
    if version(rigc) != identity:
        raise ValueError("Experiment changed during audit")
    report = summarize(frozen, exam, graded)
    tomorrow.save(output / "audit.gz", {"seed": exam, "graded": graded})
    autonomy._atomic(output / "report.json", json.dumps(report, indent=2).encode() + b"\n")
    return report


def _replay(args):
    record, rigc = args
    return school.replay(record["school"], record["rounds"], rigc)


def replay(output, rigc, workers):
    autonomy.idle()
    frozen = tomorrow.read(output / "freeze.gz")
    report = json.loads((output / "report.json").read_text())
    audit = tomorrow.read(output / "audit.gz")
    if version(rigc) != frozen["version"] or digest(frozen) != report["freeze"]:
        raise ValueError("Different freeze or experiment")
    if _reference() != (frozen["starts"], frozen["excluded"]):
        raise ValueError("Different prior notebooks or exclusions")
    records = frozen["records"]
    verified = list(workers.map(_replay, [(record, rigc) for record in records]))
    groups = _prepare(records, frozen["starts"], frozen["catalog_seed"], rigc, workers)
    if digest(groups) != digest(frozen["groups"]):
        raise ValueError("Different curricula")
    autonomy.idle()
    graded = _exam(frozen, audit["seed"], rigc, workers)
    if digest(graded) != digest(audit["graded"]) or digest(report) != digest(
        summarize(frozen, audit["seed"], graded)
    ):
        raise ValueError("Different results")
    return {"replayed": len(verified), "tasks": report["tasks"], "audit": report["audit"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "replay"))
    parser.add_argument("--state", type=Path, help="A new, isolated three-round school")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    if args.command == "run":
        if not args.state or args.state.resolve() == bank.home().resolve():
            parser.error("Provide a separate --state directory")
        if args.output.exists():
            parser.error("Use a fresh output directory")
        current = bank.status(args.state, args.rigc)
        for _ in range(current["cycles"], CYCLES):
            school.cycle(args.state, args.rigc)
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        data = (
            run(args.state, args.output, args.rigc, workers)
            if args.command == "run"
            else replay(args.output, args.rigc, workers)
        )
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
