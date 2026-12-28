"""Transactional successor to the frozen, fixed-width language experiment."""

from __future__ import annotations

import inspect
import secrets
import sys
import time

from . import (
    autonomy,
    bank_recall,
    bank_search,
    lex_practice,
    lex_search,
    lex_world,
    lexicon,
    tomorrow,
    word_memory,
)
from . import bank_practice as bank
from . import bank_products as products
from .verified_library import digest
from .word_memory import Archive


def version(rigc):
    return {
        **lex_practice.version(rigc),
        "storage": digest([inspect.getsource(m) for m in (word_memory, sys.modules[__name__])]),
    }


def _book(entry):
    if "archive" in entry:
        return Archive.unpack(entry["archive"])
    return Archive.build(entry["definitions"])


def load(root, rigc):
    if not (root / "memory.gz").exists():
        parent = lex_practice.load(root, rigc)
        return {
            k: parent[k] for k in ("active", "base", "previous", "tested", "cycles", "stalls", "last")
        } | {"version": version(rigc)}
    state = tomorrow.read(root / "memory.gz")
    if version(rigc) != state["version"]:
        raise ValueError("Different memory implementation or compiler")
    _book(state["active"])
    return state


def policy(root, rigc):
    state = load(root, rigc)
    return bank_recall.Notebook.load(state["base"]), _book(state["active"])


def solve(ask, rigc, *, notebook, archive, budget=bank_search.TRIALS, question_budget=bank_search.QUESTIONS):
    prefix = lex_search.start(ask, rigc, notebook, budget=budget, question_budget=question_budget)
    return word_memory.extend(ask, rigc, prefix, archive, question_budget)


def status(root, rigc):
    if not (root / "memory.gz").exists():
        return lex_practice.status(root, rigc)
    state = load(root, rigc)
    active = state["active"]
    book = _book(active)
    return {
        "state": str(root),
        "paused": (root / "paused").exists(),
        "cycles": state["cycles"],
        "generation": active["generation"],
        "bank_generation": state["base"]["generation"],
        "stalls": state["stalls"],
        "words": len(book.words),
        "working_limit": lexicon.MAX_WORDS,
        "derived": sum(type(w[0]) is int for w in book.words),
        "largest_body": max(map(bank_search.size, book.bodies), default=0),
        "retained": len(state["base"]["retain"]) + len(active["retain"]),
        "pending": (root / "pending.gz").exists(),
        "last": state["last"],
    }


def rollback(root, rigc):
    if not (root / "memory.gz").exists():
        return lex_practice.rollback(root, rigc)
    autonomy.pause(root)
    with autonomy._lock(root):
        state = load(root, rigc)
        if not state["previous"]:
            raise ValueError("No previous language")
        state["active"] = state["previous"].pop()
        state.update(stalls=0, last={"accepted": False, "reason": "operator rollback"})
        tomorrow.save(root / "memory.gz", state)
        (root / "pending.gz").unlink(missing_ok=True)


def compare(tasks, notebook, policies, rigc, seed, checkpoint):
    from dataclasses import asdict

    pairs = []
    for i, task in enumerate(tasks):
        checkpoint()
        prefix = lex_search.start(task.answer, rigc, notebook)
        scores = {}
        for name, book in policies.items():
            answer = word_memory.extend(task.answer, rigc, prefix, book)
            scores[name] = lex_practice._grade(answer, task, rigc, seed + i)
            scores[name]["working"] = answer.attempts[-1].get("working", 0) if answer.attempts else 0
        pairs.append(
            {"signature": products.signature(task.update), "problem": asdict(task), "scores": scores}
        )
    return pairs


def propose(state, rigc, draw, checkpoint):
    active = state["active"]
    before = _book(active)
    notebook = bank_recall.Notebook.load(state["base"])
    if active["world"] is None or active["level"] >= lex_world.LEVELS or state["stalls"]:
        world, level = draw(), 1
    else:
        world, level = active["world"], active["level"] + 1
    tasks = lex_world.exercises(world, level, draw())
    after, proofs = before.study(tasks, rigc, checkpoint, lex_practice.NEW_WORDS)
    summary = {
        "accepted": False,
        "reason": "no shared calculation",
        "level": level,
        "proposed": len(proofs),
        "examples": len(tasks),
        "verified": sum(len(r["solutions"]) for r in proofs),
    }
    report = {
        "world": world,
        "level": level,
        "proofs": proofs,
        "proposal": after.encoded,
        "summary": summary,
        "practice": [products.signature(p.update) for p in tasks],
    }
    if not proofs:
        return report
    exclude = set(state["tested"]) | {products.signature(e) for e in after.bodies}
    for role, minimum in (("gate", 3), ("confirm", 2)):
        seed = draw()
        tasks = lex_world.exam(world, level, seed, role, lex_practice.PANEL, exclude)
        pairs = compare(tasks, notebook, {"before": before, "after": after}, rigc, seed, checkpoint)
        report[role] = pairs
        summary[role] = lex_practice.verdict(pairs, minimum)
        if not summary[role]["accepted"]:
            summary["reason"] = f"failed {role}"
            return report
    report.update(retention_seed=draw(), retention=[])
    return report


def retain(state, report, rigc, checkpoint):
    if "retention" not in report:
        return
    book = Archive.unpack(report["proposal"])
    notebook = bank_recall.Notebook.load(state["base"])
    prior = [*state["base"]["retain"], *state["active"]["retain"]]
    done = report["retention"]
    summary = report["summary"]
    for i in range(len(done), len(prior)):
        checkpoint()
        task = bank._restore(prior[i]["problem"])
        result = solve(task.answer, rigc, notebook=notebook, archive=book)
        score = lex_practice._grade(result, task, rigc, report["retention_seed"] + i)
        if score["status"] != "correct":
            summary.update(reason="lost an earlier win", retained=i)
            return
        done.append(digest(score))
    summary.update(accepted=True, reason="passed both exams and retention", retained=len(done))


def advance(state, report):
    state["cycles"] += 1
    state["stalls"] += 1
    state["last"] = report["summary"]
    wins = []
    for role in ("gate", "confirm"):
        for pair in report.get(role, ()):
            state["tested"].append(pair["signature"])
            if bank.wins(pair):
                wins.append({"signature": pair["signature"], "problem": pair["problem"]})
    if report["summary"]["accepted"]:
        old = state["active"]
        state["previous"].append(old)
        state["active"] = {
            "generation": state["cycles"],
            "archive": report["proposal"],
            "world": report["world"],
            "level": report["level"],
            "retain": [*old["retain"], *wins],
        }
        state["stalls"] = 0


def cycle(root, rigc, bank_root):
    if not (root / "state.gz").exists() and not (root / "memory.gz").exists():
        return lex_practice.cycle(root, rigc, bank_root)
    started = time.monotonic()
    checks = 0

    def checkpoint():
        nonlocal checks
        if (root / "paused").exists():
            raise autonomy.Deferred("Language practice paused")
        if checks % 12 == 0:
            autonomy.idle()
        checks += 1
        if time.monotonic() - started > 210:
            raise autonomy.Deferred("Yield to next service window")

    with autonomy._lock(root):
        checkpoint()
        state = load(root, rigc)
        pending = root / "pending.gz"
        parent = digest(state)
        record = tomorrow.read(pending) if pending.exists() else None
        if record is None or record["parent"] != parent:
            seeds = []

            def draw():
                seeds.append(secrets.randbits(63))
                return seeds[-1]

            report = propose(state, rigc, draw, checkpoint)
            record = {
                "parent": parent,
                "seeds": seeds,
                "report": report,
                "start": {k: state[k] for k in ("active", "base", "stalls", "tested")}
                | {"tested": state["tested"].copy()},
            }
            tomorrow.save(pending, record)
        report = record["report"]
        try:
            retain(state, report, rigc, checkpoint)
            checkpoint()
            autonomy.idle()
        except autonomy.Deferred:
            tomorrow.save(pending, record)
            raise
        if version(rigc) != state["version"]:
            raise autonomy.Deferred("Implementation changed during practice")
        advance(state, report)
        tomorrow.save(root / "rounds" / f"{state['cycles']:08d}.gz", record)
        tomorrow.save(root / "memory.gz", state)
        pending.unlink(missing_ok=True)
        return report
