"""Reproduce the learning path and compare fresh compositions with negative controls."""

from __future__ import annotations

import inspect
import json
import random
import secrets
import sys

from . import (
    autonomy,
    bank_memory,
    bank_recall,
    bank_teacher,
    lex_practice,
    lex_world,
    lexicon,
    tomorrow,
)
from . import bank_practice as bank
from . import bank_products as products
from .verified_library import digest

TASKS = 32


def version():
    return digest(inspect.getsource(sys.modules[__name__]))


def scrambled(words, seed):
    """Match root operations, call graph, arity and number of possible bindings."""
    rng = random.Random(seed)
    for _ in range(32):
        control = []
        for op, _, _ in words:
            for _ in range(128):
                word = (op, *rng.choice(lexicon.BINDINGS))
                try:
                    lexicon.decode([*control, word])
                except ValueError:
                    continue
                control.append(word)
                break
            else:
                break
        if len(control) == len(words):
            return tuple(control)
    raise ValueError("Cannot match the control language")


def _policies(state, seed):
    words, _ = lexicon.decode(state["active"]["definitions"])
    return {
        "frozen": (),
        "flat": tuple(w for w in words if type(w[0]) is str),
        "scrambled": scrambled(words, seed),
        "learned": words,
    }


def freeze(root, rigc):
    with autonomy._lock(root):
        state = lex_practice.load(root, rigc)
        if not state["active"]["definitions"]:
            raise ValueError("No promoted language to audit")
        reports = []
        for i, event in enumerate((e for e in state["events"] if "seeds" in e), 1):
            report = tomorrow.read(root / "rounds" / f"{i:08d}.gz")
            if digest(report) != event["digest"]:
                raise ValueError("Practice receipt mismatch")
            reports.append(report)
        control = secrets.randbits(63)
        return {
            "version": version(),
            "state": state,
            "reports": reports,
            "control": control,
            "policies": _policies(state, control),
        }


def _verify(frozen, rigc):
    state = frozen["state"]
    if version() != frozen["version"] or state["version"] != lex_practice.version(rigc):
        raise ValueError("Different language experiment")
    if digest(_policies(state, frozen["control"])) != digest(frozen["policies"]):
        raise ValueError("Unmatched control")
    if [digest(r) for r in frozen["reports"]] != [e["digest"] for e in state["events"] if "seeds" in e]:
        raise ValueError("Different practice reports")


def _excluded(frozen):
    state = frozen["state"]
    seen = set(state["tested"])
    for r in frozen["reports"]:
        seen.update(r["practice"])
        seen.update(products.signature(body) for body in lexicon.decode(r["proposal"])[1])
        seen.update(products.signature(law) for law in lex_world.market(r["world"], r["level"]))
    return seen


def _summarize(pairs):
    result = {}
    for name in pairs[0]["scores"]:
        rows = [p["scores"][name] for p in pairs]
        result[name] = {
            **{k: sum(r["status"] == k for r in rows) for k in ("correct", "wrong", "abstain")},
            "gains": sum(bank.wins(p, "frozen", name) for p in pairs),
            "losses": sum(bank.wins(p, name, "frozen") for p in pairs),
            "questions": sum(r["questions"] for r in rows),
            "max_questions": max(r["questions"] for r in rows),
            "bindings": sum(r["bindings"] for r in rows),
            "largest_correct": max((r["size"] for r in rows if r["status"] == "correct"), default=0),
        }
    return result


def _evaluate(frozen, rigc, seed):
    _verify(frozen, rigc)
    state = frozen["state"]
    path = [*state["previous"], state["active"]]
    notebook = bank_recall.Notebook.load(state["base"])
    panels = {}
    scores = {}
    seen = _excluded(frozen)
    rng = random.Random(seed)
    families = {f"round_{p['generation']}": (p["world"], p["level"]) for p in path if p["level"]}
    families["unrelated"] = (rng.getrandbits(63), lex_world.LEVELS)
    families["ordinary"] = None
    # An oracle with every old register, including those Rig never learned.
    # This is an upper bound on the old join on a finite observation grid.
    complete = bank_teacher._index().needs
    for name, family in families.items():
        autonomy.idle()
        exam = rng.getrandbits(63)
        if family is None:
            tasks = bank_memory.challenges(exam, "audit", TASKS, seen)
        else:
            tasks = lex_world.exam(*family, exam, "audit", TASKS, seen)
        tasks = list(tasks)
        pairs = lex_practice.compare(
            tasks, notebook, frozen["policies"], rigc, rng.getrandbits(63), lambda: None
        )
        for task, pair in zip(tasks, pairs, strict=True):
            pair["old_join_possible"] = bank_teacher._observe(task.update) in complete
            if pair["signature"] in seen:
                raise ValueError("Duplicate or excluded exam")
            seen.add(pair["signature"])
        scores[name] = _summarize(pairs)
        panels[name] = pairs
    _verify(frozen, rigc)
    report = {
        "freeze": digest(frozen),
        "audit": digest(panels),
        "seed": seed,
        "per_panel": TASKS,
        "rounds": [r["summary"] for r in frozen["reports"]],
        "words": len(state["active"]["definitions"]),
        "protected": len(state["base"]["retain"]) + len(state["active"]["retain"]),
        "outside_old_join": {
            k: sum(not p["old_join_possible"] and p["scores"]["learned"]["status"] == "correct" for p in v)
            for k, v in panels.items()
        },
        "scores": scores,
    }
    return report, panels


def audit(root, rigc, output):
    autonomy.idle()
    frozen = freeze(root, rigc)
    output.mkdir(parents=True, exist_ok=False)
    tomorrow.save(output / "freeze.gz", frozen)
    seed = secrets.randbits(63)
    report, panels = _evaluate(frozen, rigc, seed)
    tomorrow.save(output / "audit.gz", {"seed": seed, "panels": panels})
    autonomy._atomic(output / "report.json", json.dumps(report, indent=2).encode() + b"\n")
    return report


def replay(rigc, output):
    frozen = tomorrow.read(output / "freeze.gz")
    report = json.loads((output / "report.json").read_text())
    exam = tomorrow.read(output / "audit.gz")
    _verify(frozen, rigc)
    if digest(frozen) != report["freeze"] or digest(exam["panels"]) != report["audit"]:
        raise ValueError("Changed language freeze or audit")
    lex_practice.replay(frozen["state"], rigc)
    actual, panels = _evaluate(frozen, rigc, exam["seed"])
    if digest(report) != digest(actual) or digest(panels) != report["audit"]:
        raise ValueError("Language evaluation drift")
    return {
        "verified": True,
        "cycles": len(frozen["reports"]),
        "tasks": sum(map(len, panels.values())),
        "audit": report["audit"],
    }
