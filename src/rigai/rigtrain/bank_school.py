"""Promote a teaching policy and a student's notebook in separate trials."""

from __future__ import annotations

import inspect
import secrets
import sys

from . import autonomy, tomorrow
from . import bank_practice as bank
from . import bank_products as products
from . import bank_search as search
from . import bank_teacher as teacher
from .verified_library import digest

CLASS_SIZE = 48
MARGIN = 3


def version():
    return digest([inspect.getsource(m) for m in (teacher, sys.modules[__name__])])


def _initial():
    return {"version": version(), "batches": [], "champion": [], "revision": 0, "last": None}


def _plan(model, seed, skills, seen):
    choices = teacher.choose(model, seed, skills, seen=seen)
    return choices.get("teacher", choices["original"])


def teach(seed, start, rigc, checkpoint):
    skills, trace = bank.practice(start, rigc, seed, checkpoint)
    calls = sum(row[key]["questions"] for row in trace for key in ("before", "lesson", "retry") if key in row)
    return {"seed": seed, "skills": skills, "practice": trace, "calls": calls}


def decide(classes):
    """The teacher trades off different six-slot notebooks. The live student
    still has to meet the stricter zero-loss standard on both transfer banks.
    """
    votes = [bank.verdict(group["pairs"], 1) for group in classes]
    gains = sum(v["gains"] for v in votes)
    losses = sum(v["losses"] for v in votes)
    wins = sum(v["gains"] > v["losses"] for v in votes)
    wrong = sum(v["totals"]["after"]["wrong"] for v in votes)
    return {
        "accepted": wins >= 2 and gains - losses >= MARGIN and wrong == 0,
        "gains": gains,
        "losses": losses,
        "classes_won": wins,
        "wrong": wrong,
    }


def elect(school, skills, rigc, draw, checkpoint):
    if school["version"] != version():
        raise ValueError("Teaching policy changed. Reset the teacher before continuing.")
    batches = [*school["batches"], draw()][-teacher.WINDOW :]
    if len(batches) == 1:
        batches.append(draw())
    checkpoint()
    old = teacher.learn(school["champion"])
    new = teacher.learn(batches)
    classes = []
    seen = set()
    # Fork three students at different stages. Neither teacher controls the exams.
    for start in ((), skills[: bank.ADDITIONS], skills):
        checkpoint()
        catalog = draw()
        before = _plan(old, catalog, start, seen)
        after = _plan(new, catalog, start, seen)
        original = teach(before, start, rigc, checkpoint)
        proposed = original if before == after else teach(after, start, rigc, checkpoint)
        for textbook in (original, proposed):
            for row in textbook["practice"]:
                seen.add(products.signature(row["problem"]["update"]))
        classes.append({"catalog": catalog, "before": original, "after": proposed})
    # Even rejected preview exercises are excluded from this teaching test.
    for group in classes:
        seed = draw()
        tasks = teacher.customers(seed, CLASS_SIZE, validation=True, exclude=seen)
        policies = {k: group[k]["skills"] for k in ("before", "after")}
        pairs = bank.compare(tasks, policies, rigc, seed, checkpoint)
        seen.update(p["signature"] for p in pairs)
        group.update(seed=seed, pairs=pairs)
    verdict = decide(classes)
    elected = {**school, "batches": batches, "last": verdict}
    if verdict["accepted"]:
        elected.update(champion=batches, revision=school["revision"] + 1)
    return elected, {
        "classes": classes,
        "model": new.fingerprint(),
        "decision": verdict,
        "pair_weight": new.pair_weight,
        "scores": new.scores,
    }


def advise(school, skills, rigc, draw, checkpoint):
    elected, trial = elect(school, skills, rigc, draw, checkpoint)
    catalog = draw()
    seed = _plan(teacher.learn(elected["champion"]), catalog, skills, set())
    return elected, {"previous": school, "trial": trial, "catalog": catalog, "seed": seed}


def _run(state, rigc, draw, checkpoint):
    active = state["active"]
    skills = search.decode(active["skills"])
    school = state.get("school") or _initial()
    elected, advice = advise(school, skills, rigc, draw, checkpoint)
    # A teacher supplies only the first draw. Both transfer seeds and the
    # retention probes remain independent, outside the teacher's interface.
    initial = [advice["seed"]]
    report, summary, retain = bank.experiment(
        active, rigc, lambda: initial.pop() if initial else draw(), checkpoint, tested=state["tested"]
    )
    number = state["cycles"] + 1
    student = dict(report, version=state["version"], cycle=number, summary=summary)
    return elected, advice, student, retain


def _commit(root, state, elected, receipt, student, retain):
    number = student["cycle"]
    summary = student["summary"]
    for role in ("gate", "confirm"):
        if role in student:
            state["tested"].extend(p["signature"] for p in student[role]["pairs"])
    if summary["accepted"]:
        state["previous"].append(state["active"])
        state["active"] = {"generation": number, "skills": student["proposal"], "retain": retain}
    state.update(
        cycles=number, stalls=0 if summary["accepted"] else state["stalls"] + 1, last=summary, school=elected
    )
    tomorrow.save(root / "school" / f"{number:08d}.gz", receipt)
    tomorrow.save(root / "rounds" / f"{number:08d}.gz", student)
    tomorrow.save(root / "state.gz", state)
    for folder in ("school", "rounds"):
        for old in sorted((root / folder).glob("*.gz"))[: -autonomy.KEEP_REPORTS]:
            old.unlink()


def cycle(root, rigc):
    checks = 0

    def checkpoint():
        nonlocal checks
        if (root / "paused").exists():
            raise autonomy.Deferred("Bank practice paused")
        if checks % 12 == 0:
            autonomy.idle()
        checks += 1

    with autonomy._lock(root):
        checkpoint()
        identity = bank.identity(rigc)
        state = bank._load(root, identity)
        if len(state["active"]["skills"]) >= search.CAPACITY or state["stalls"] >= bank.STALL_LIMIT:
            raise autonomy.Deferred("Bank curriculum complete or stalled")
        seeds = []

        def draw():
            seeds.append(secrets.randbits(63))
            return seeds[-1]

        elected, advice, student, retain = _run(state, rigc, draw, checkpoint)
        receipt = {
            "advice": advice,
            "seeds": seeds,
            "elected": elected,
            "student": digest(student),
            "tested": state["tested"].copy(),
            "cycle": student["cycle"],
        }
        autonomy.idle()
        if identity != bank.identity(rigc) or elected["version"] != version():
            raise autonomy.Deferred("Implementation changed during practice")
        checkpoint()
        _commit(root, state, elected, receipt, student, retain)
        return receipt


def status(root, rigc):
    state = bank._load(root, bank.identity(rigc))
    school = state.get("school") or _initial()
    return {
        **bank.status(root, rigc),
        "teacher": {
            "revision": school["revision"],
            "batches": len(school["batches"]),
            "active_batches": len(school["champion"]),
            "last": school["last"],
        },
    }


def reset(root, rigc):
    autonomy.pause(root)
    with autonomy._lock(root):
        state = bank._load(root, bank.identity(rigc))
        state.pop("school", None)
        tomorrow.save(root / "state.gz", state)


def replay(receipt, student, rigc):
    if student["version"] != bank.identity(rigc) or receipt["student"] != digest(student):
        raise ValueError("Different student or compiler")
    state = {
        "school": receipt["advice"]["previous"],
        "active": student["parent"],
        "version": student["version"],
        "cycles": receipt["cycle"] - 1,
        "tested": receipt["tested"],
    }
    seeds = iter(receipt["seeds"])
    elected, advice, actual, _ = _run(state, rigc, seeds.__next__, lambda: None)
    if (
        next(seeds, None) is not None
        or digest(elected) != digest(receipt["elected"])
        or digest(advice) != digest(receipt["advice"])
        or digest(actual) != digest(student)
    ):
        raise ValueError("Teacher or student replay drift")
    return {"verified": True, "cycle": student["cycle"], "decision": elected["last"]}
