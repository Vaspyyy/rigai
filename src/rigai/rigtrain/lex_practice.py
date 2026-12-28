"""One autonomous language experiment, including a frozen RigBank and sealed gates."""

from __future__ import annotations

import inspect
import secrets
import sys
from dataclasses import asdict

from . import (
    autonomy,
    bank_consolidation,
    bank_recall,
    bank_search,
    behavior,
    lex_search,
    lex_world,
    lexicon,
    tomorrow,
)
from . import bank_practice as bank
from . import bank_products as products
from .verified_library import digest

PANEL = 16
NEW_WORDS = 4
STALL_LIMIT = 6


def home():
    return bank.home().parent / "language"


def version(rigc):
    return {
        **bank.identity(rigc),
        "bank": bank_consolidation.version(),
        "language": digest(
            [inspect.getsource(m) for m in (lexicon, lex_search, lex_world, sys.modules[__name__])]
        ),
    }


def initial(base, identity):
    bank_recall.Notebook.load(base)
    return {
        "version": identity,
        "base": base,
        "tested": [],
        "cycles": 0,
        "stalls": 0,
        "events": [],
        "last": None,
        "active": {"generation": 0, "definitions": [], "retain": [], "world": None, "level": 0},
        "previous": [],
    }


def load(root, rigc):
    state = tomorrow.read(root / "state.gz")
    if version(rigc) != state["version"]:
        raise ValueError("Language or compiler changed. Revalidate before use.")
    bank_recall.Notebook.load(state["base"])
    for entry in [state["active"], *state["previous"]]:
        lexicon.decode(entry["definitions"])
    return state


def policy(root, rigc):
    state = load(root, rigc)
    return bank_recall.Notebook.load(state["base"]), lexicon.decode(state["active"]["definitions"])[0]


def status(root, rigc):
    if not (root / "state.gz").exists():
        return {"cycles": 0, "words": 0, "paused": (root / "paused").exists()}
    state = load(root, rigc)
    active = state["active"]
    words, bodies = lexicon.decode(active["definitions"])
    return {
        "state": str(root),
        "paused": (root / "paused").exists(),
        "cycles": state["cycles"],
        "stalls": state["stalls"],
        "generation": active["generation"],
        "bank_generation": state["base"]["generation"],
        "words": len(words),
        "derived": sum(type(w[0]) is int for w in words),
        "largest_body": max(map(bank_search.size, bodies), default=0),
        "retained": len(state["base"]["retain"]) + len(active["retain"]),
        "last": state["last"],
    }


def _grade(result, task, rigc, seed):
    trace = result.attempts[-1] if result.attempts else {}
    row = {
        "status": "abstain",
        "reason": result.reason,
        "questions": result.questions,
        "bindings": trace.get("bindings", 0),
        "call": trace.get("call"),
    }
    if result.plan:
        plan = result.plan
        probes = products.private_probes(seed)
        answers = tuple(task.answer(rows) for rows in probes)
        passed = behavior.execute(plan, probes, rigc) == answers == tuple(plan.run(rows) for rows in probes)
        row.update(
            status="correct" if passed else "wrong",
            plan=plan.key,
            size=bank_search.size(plan.memory.update) if not plan.memory.ranked else 0,
        )
    return row


def compare(tasks, notebook, policies, rigc, seed, checkpoint):
    """Reuse only the frozen public transcript. No arm sees another's extra probes."""
    pairs = []
    for i, task in enumerate(tasks):
        checkpoint()
        prefix = lex_search.start(task.answer, rigc, notebook)
        scores = {}
        base_score = None
        for name, defs in policies.items():
            result = lex_search.extend(task.answer, rigc, prefix, defs)
            if result is prefix[0]:
                if base_score is None:
                    base_score = _grade(result, task, rigc, seed + i)
                scores[name] = base_score
            else:
                scores[name] = _grade(result, task, rigc, seed + i)
        pairs.append(
            {"signature": products.signature(task.update), "problem": asdict(task), "scores": scores}
        )
    return pairs


def verdict(pairs, minimum):
    gains = sum(bank.wins(p) for p in pairs)
    losses = sum(bank.wins(p, "after", "before") for p in pairs)
    wrong = sum(p["scores"]["after"]["status"] == "wrong" for p in pairs)
    return {
        "accepted": gains >= minimum and not losses and not wrong,
        "gains": gains,
        "losses": losses,
        "wrong": wrong,
    }


def experiment(state, rigc, draw, checkpoint):
    active = state["active"]
    before = lexicon.decode(active["definitions"])[0]
    notebook = bank_recall.Notebook.load(state["base"])
    if active["world"] is None or active["level"] >= lex_world.LEVELS or state["stalls"]:
        world, level = draw(), 1
    else:
        world, level = active["world"], active["level"] + 1
    tasks = lex_world.exercises(world, level, draw())
    checkpoint()
    after, proofs = lexicon.invent([p.answer for p in tasks], before, rigc, checkpoint, limit=NEW_WORDS)
    summary = {
        "accepted": False,
        "reason": "no shared calculation",
        "level": level,
        "proposed": len(after) - len(before),
        "examples": len(tasks),
        "verified": sum(len(r["solutions"]) for r in proofs),
    }
    report = {
        "world": world,
        "level": level,
        "practice": [products.signature(p.update) for p in tasks],
        "proofs": proofs,
        "proposal": after,
        "summary": summary,
    }
    retain = list(active["retain"])
    if before == after:
        return report, retain
    # Draw independently after the word list is fixed. Keep all teacher and
    # student choices outside the gate, including rejected proposals.
    excluded = set(state["tested"]) | {products.signature(e) for e in lexicon.decode(after)[1]}
    for role, minimum in (("gate", 3), ("confirm", 2)):
        seed = draw()
        tasks = lex_world.exam(world, level, seed, role, PANEL, excluded)
        pairs = compare(tasks, notebook, {"before": before, "after": after}, rigc, seed, checkpoint)
        report[role] = pairs
        summary[role] = verdict(pairs, minimum)
        if not summary[role]["accepted"]:
            summary["reason"] = f"failed {role}"
            return report, retain
        retain.extend({"signature": p["signature"], "problem": p["problem"]} for p in pairs if bank.wins(p))
    protected = [*state["base"]["retain"], *active["retain"]]
    report["retention"] = compare(
        (bank._restore(item["problem"]) for item in protected),
        notebook,
        {"after": after},
        rigc,
        draw(),
        checkpoint,
    )
    summary["retained"] = sum(p["scores"]["after"]["status"] == "correct" for p in report["retention"])
    if summary["retained"] != len(protected):
        summary["reason"] = "lost an earlier win"
        return report, retain
    summary.update(accepted=True, reason="passed both exams and retention")
    return report, retain


def _advance(state, report, retain, seeds):
    state["cycles"] += 1
    for role in ("gate", "confirm"):
        state["tested"].extend(p["signature"] for p in report.get(role, ()))
    state["last"] = report["summary"]
    state["stalls"] += 1
    if state["last"]["accepted"]:
        state["previous"].append(state["active"])
        state["active"] = {
            "generation": state["cycles"],
            "definitions": report["proposal"],
            "retain": retain,
            "world": report["world"],
            "level": report["level"],
        }
        state["stalls"] = 0
    state["events"].append({"seeds": seeds, "digest": digest(report)})


def _rollback(state):
    if not state["previous"]:
        raise ValueError("No previous language")
    state["active"] = state["previous"].pop()
    state["stalls"] = 0
    state["last"] = {"accepted": False, "reason": "operator rollback"}
    state["events"].append({"rollback": True})


def rollback(root, rigc):
    autonomy.pause(root)
    with autonomy._lock(root):
        state = load(root, rigc)
        _rollback(state)
        tomorrow.save(root / "state.gz", state)


def cycle(root, rigc, bank_root):
    checks = 0

    def checkpoint():
        nonlocal checks
        if (root / "paused").exists():
            raise autonomy.Deferred("Language practice paused")
        if checks % 12 == 0:
            autonomy.idle()
        checks += 1

    with autonomy._lock(root):
        checkpoint()
        if (root / "state.gz").exists():
            state = load(root, rigc)
        else:
            if not (bank_root / "state.gz").is_file() or root.resolve() == bank_root.resolve():
                raise ValueError("Provide a separate, existing bank to freeze")
            base = bank_consolidation._load(bank_root, rigc)["active"]
            state = initial(base, version(rigc))
        if state["stalls"] >= STALL_LIMIT or len(state["active"]["definitions"]) >= lexicon.MAX_WORDS:
            raise autonomy.Deferred("Language capacity reached or practice stalled")
        seeds = []

        def draw():
            seeds.append(secrets.randbits(63))
            return seeds[-1]

        report, retain = experiment(state, rigc, draw, checkpoint)
        _advance(state, report, retain, seeds)
        autonomy.idle()
        if version(rigc) != state["version"]:
            raise autonomy.Deferred("Implementation changed during practice")
        checkpoint()
        tomorrow.save(root / "rounds" / f"{state['cycles']:08d}.gz", report)
        tomorrow.save(root / "state.gz", state)
        return report


def replay(state, rigc):
    if state["version"] != version(rigc):
        raise ValueError("Language implementation changed")
    actual = initial(state["base"], version(rigc))
    for event in state["events"]:
        autonomy.idle()
        if event.get("rollback"):
            _rollback(actual)
            continue
        seeds = iter(event["seeds"])
        try:
            report, retain = experiment(actual, rigc, seeds.__next__, lambda: None)
        except StopIteration as exc:
            raise ValueError("Missing practice draw") from exc
        if next(seeds, None) is not None or digest(report) != event["digest"]:
            raise ValueError("Practice evidence drift")
        _advance(actual, report, retain, event["seeds"])
    if digest(actual) != digest(state):
        raise ValueError("Language promotion drift")
