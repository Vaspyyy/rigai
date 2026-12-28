"""Freeze the bank policy before drawing either audit, then replay from receipts."""

from __future__ import annotations

import inspect
import json
import random
import secrets
import sys

from . import autonomy, bank_practice, bank_products, bank_search, tomorrow
from .verified_library import digest

PANELS = {"related": 96, "distant": 64}
RANDOM_BANKS = 3


def _prior(seed, count):
    # A privileged baseline gets the inventor's distribution and reads formulas
    # directly, without solving or transferring any products.
    rng = random.Random(seed)
    vocabulary = {bank_products.signature(e): e for e in bank_search.vocabulary()}
    chosen = []
    for _ in range(10000):
        if len(chosen) == count:
            return tuple(chosen)
        expr = bank_products._adjustment(rng)
        canonical = vocabulary.get(bank_products.signature(expr))
        if canonical and canonical not in chosen and bank_products._interesting(expr):
            chosen.append(canonical)
    raise RuntimeError("Insufficient independent adjustment formulas")


def _version(rigc):
    return {**bank_practice.identity(rigc), "audit": digest(inspect.getsource(sys.modules[__name__]))}


def freeze(root, rigc):
    with autonomy._lock(root):
        version = _version(rigc)
        state = bank_practice._load(root, bank_practice.identity(rigc))
        if not state["cycles"]:
            raise ValueError("Run a bank practice cycle before auditing")
        rounds = [
            tomorrow.read(path)
            for path in sorted((root / "rounds").glob("*.gz"))
            if int(path.stem) <= state["cycles"]
        ]
        if not rounds or rounds[-1]["cycle"] != state["cycles"]:
            raise ValueError("Missing practice report")
        skills = bank_search.decode(state["active"]["skills"])
        seed = secrets.randbits(63)
        policies = {"empty": (), "practiced": skills, "prior": _prior(seed, len(skills))}
        for i in range(1, RANDOM_BANKS + 1):
            policies[f"random_{i}"] = bank_search.random_skills(seed + i, len(skills))
        return {
            "version": version,
            "state": state,
            "practice": rounds,
            "control_seed": seed,
            "policies": policies,
        }


def _replay_rounds(frozen, rigc):
    """Replay invention, admission, selection and retention on their original seeds."""
    tested = list(frozen["state"]["tested"])
    records = frozen["practice"]
    start = sum(len(r[k]["pairs"]) for r in records for k in ("gate", "confirm") if k in r)
    if start:
        del tested[-start:]
    for record in records:
        autonomy.idle()
        draws = iter(
            [
                record["practice_seed"],
                *(record[k]["seed"] for k in ("gate", "confirm", "retention") if k in record),
            ]
        )
        report, summary, retained = bank_practice.experiment(
            record["parent"], rigc, draws.__next__, lambda: None, tested=tested
        )
        if record["cycle"] == frozen["state"]["active"]["generation"]:
            promoted = {"generation": record["cycle"], "skills": report["proposal"], "retain": retained}
            if not summary["accepted"] or digest(promoted) != digest(frozen["state"]["active"]):
                raise ValueError("Frozen bank does not reproduce the promotion")
        expected = dict(report, version=bank_practice.identity(rigc), cycle=record["cycle"], summary=summary)
        if digest(expected) != digest(record):
            raise ValueError(f"Practice drift in cycle {record['cycle']}")
        for k in ("gate", "confirm"):
            if k in report:
                tested.extend(p["signature"] for p in report[k]["pairs"])
    if tested != frozen["state"]["tested"]:
        raise ValueError("Different transfer tasks in replay")


def _evaluate(frozen, rigc, seed):
    if frozen["version"] != _version(rigc):
        raise ValueError("Frozen experiment or compiler changed")
    policies = {name: bank_search.decode(raw) for name, raw in frozen["policies"].items()}
    active = frozen["state"]["active"]
    if policies["practiced"] != bank_search.decode(active["skills"]):
        raise ValueError("Unmatched active bank")
    panels = {}
    summaries = {}
    seen = set()
    for i, (name, count) in enumerate(PANELS.items()):
        autonomy.idle()
        tasks = bank_products.products(seed + i, "audit", count, distant=name == "distant", exclude=seen)
        pairs = bank_practice.compare(tasks, policies, rigc, seed + 1000 * (i + 1), lambda: None)
        seen.update(p["signature"] for p in pairs)
        panels[name] = pairs
        summaries[name] = {
            "tasks": len(pairs),
            "totals": bank_practice.totals(pairs),
            "gains": sum(bank_practice.wins(p, "empty", "practiced") for p in pairs),
            "losses": sum(bank_practice.wins(p, "practiced", "empty") for p in pairs),
        }
    if _version(rigc) != frozen["version"]:
        raise ValueError("Changed during audit")
    report = {
        "generation": active["generation"],
        "skills": len(policies["practiced"]),
        "cycles": {str(r["cycle"]): r["summary"] for r in frozen["practice"]},
        "limits": {
            "trials": bank_search.TRIALS,
            "questions": bank_search.QUESTIONS,
            "joins": bank_search.MAX_JOINS,
            "fits": bank_search.MAX_FITS,
        },
        "panels": summaries,
        "freeze": digest(frozen),
        "seed": seed,
        "pairs": digest(panels),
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
    previous = json.loads((output / "report.json").read_text())
    audit = tomorrow.read(output / "audit.gz")
    if _version(rigc) != frozen["version"] or digest(frozen) != previous["freeze"]:
        raise ValueError("Different freeze or experiment")
    _replay_rounds(frozen, rigc)
    report, panels = _evaluate(frozen, rigc, audit["seed"])
    if digest(panels) != digest(audit["panels"]) or digest(previous) != digest(report):
        raise ValueError("Audit replay drift")
    return {
        "verified": True,
        "cycles": len(frozen["practice"]),
        "tasks": sum(map(len, panels.values())),
        "pairs": digest(panels),
    }
