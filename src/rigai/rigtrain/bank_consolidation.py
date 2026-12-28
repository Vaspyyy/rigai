"""Transactional continuation of RigBank when the working set is full."""

from __future__ import annotations

import inspect
import secrets
import sys

from . import autonomy, bank_guard, tomorrow
from . import bank_memory as memory
from . import bank_practice as bank
from . import bank_recall as recall
from . import bank_school as school
from . import bank_search as search
from . import bank_teacher as teacher
from .verified_library import digest


def version():
    return digest(
        [
            school.version(),
            *(inspect.getsource(m) for m in (bank_guard, recall, memory, sys.modules[__name__])),
        ]
    )


def _load(root, rigc):
    state = bank._load(root, bank.identity(rigc))
    if "memory" in state and state["memory"] != version():
        raise ValueError("Bank memory implementation changed. Revalidate before continuing.")
    for entry in [state["active"], *state["previous"]]:
        if "archive" in entry and "memory" not in state:
            raise ValueError("Unversioned skill archive")
        recall.Notebook.load(entry)
    return state


def policy(root, rigc):
    return recall.Notebook.load(_load(root, rigc)["active"])


def status(root, rigc):
    book = policy(root, rigc)
    return {
        **school.status(root, rigc),
        "archived": len(book.archive),
        "known": len(book.known),
        "capacity": search.CAPACITY,
    }


def _run(state, rigc, draw, checkpoint):
    active = state["active"]
    before = recall.Notebook.load(active)
    previous = state.get("school") or school._initial()
    # Keep the third comparison meaningful. Give both competing teachers
    # identical students with room to learn, never access to the live exams.
    start, _ = memory.arrange(
        teacher.learn(previous["champion"]), before.known, search.CAPACITY - bank.ADDITIONS
    )
    elected, trial = school.elect(previous, start, rigc, draw, checkpoint)
    catalog = draw()
    model = teacher.learn(elected["champion"])
    seed = memory.textbook(model, catalog, before.known)
    advice = {"previous": previous, "trial": trial, "catalog": catalog, "seed": seed}
    report, summary, retain = memory.experiment(active, model, seed, rigc, draw, checkpoint, state["tested"])
    student = dict(
        report, version=state["version"], memory=version(), cycle=state["cycles"] + 1, summary=summary
    )
    return elected, advice, student, retain


def _commit(root, state, receipt, student, retain):
    number = student["cycle"]
    summary = student["summary"]
    for role in ("gate", "confirm"):
        if role in student:
            state["tested"].extend(p["signature"] for p in student[role]["pairs"])
    if summary["accepted"]:
        state["previous"].append(state["active"])
        state["active"] = {"generation": number, **student["proposal"], "retain": retain}
    state.update(
        memory=student["memory"],
        cycles=number,
        stalls=0 if summary["accepted"] else state["stalls"] + 1,
        last=summary,
        school=receipt["elected"],
    )
    tomorrow.save(root / "school" / f"{number:08d}.gz", receipt)
    tomorrow.save(root / "rounds" / f"{number:08d}.gz", student)
    # The state is the commit point. Ignore orphaned receipts from interrupted runs.
    tomorrow.save(root / "state.gz", state)
    for folder in ("school", "rounds"):
        for path in sorted((root / folder).glob("*.gz"))[: -autonomy.KEEP_REPORTS]:
            path.unlink()


def cycle(root, rigc):
    if len(policy(root, rigc).desk) < search.CAPACITY:
        return school.cycle(root, rigc)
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
        state = _load(root, rigc)
        book = recall.Notebook.load(state["active"])
        if len(book.desk) != search.CAPACITY or state["stalls"] >= bank.STALL_LIMIT:
            raise autonomy.Deferred("Bank state changed or curriculum stalled")
        if set(memory.repertoire()) <= set(book.known):
            raise autonomy.Deferred("All available balance lessons learned")
        source = version()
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
        if source != version() or state["version"] != bank.identity(rigc):
            raise autonomy.Deferred("Implementation changed during practice")
        checkpoint()
        _commit(root, state, receipt, student, retain)
        return receipt


def replay(receipt, student, rigc):
    if "memory" not in student:
        return school.replay(receipt, student, rigc)
    if (
        student["version"] != bank.identity(rigc)
        or student["memory"] != version()
        or receipt["student"] != digest(student)
        or receipt["cycle"] != student["cycle"]
    ):
        raise ValueError("Different memory, student or compiler")
    state = {
        "school": receipt["advice"]["previous"],
        "active": student["parent"],
        "version": student["version"],
        "cycles": receipt["cycle"] - 1,
        "tested": receipt["tested"],
    }
    seeds = iter(receipt["seeds"])
    try:
        elected, advice, actual, _ = _run(state, rigc, seeds.__next__, lambda: None)
    except StopIteration as exc:
        raise ValueError("Missing practice draw") from exc
    if (
        next(seeds, None) is not None
        or digest(elected) != digest(receipt["elected"])
        or digest(advice) != digest(receipt["advice"])
        or digest(actual) != digest(student)
    ):
        raise ValueError("Memory replay drift")
    return {
        "verified": True,
        "cycle": student["cycle"],
        "decision": elected["last"],
        "student": actual["summary"],
    }
