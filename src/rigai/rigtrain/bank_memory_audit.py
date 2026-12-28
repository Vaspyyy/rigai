"""Measure continued learning, replacement and retrieval on the same fresh accounts."""

from __future__ import annotations

import inspect
import json
import secrets
import sys

from . import autonomy, tomorrow
from . import bank_consolidation as cycle
from . import bank_memory as memory
from . import bank_practice as bank
from . import bank_recall as recall
from . import bank_search as search
from .discovery_library import _tree
from .verified_library import digest

TASKS = 192


def exclusions(confirmation):
    """Use only previously examined law hashes. Never expose them to practice."""
    previous = tomorrow.read(confirmation / "freeze.gz")
    exam = tomorrow.read(confirmation / "audit.gz")
    return sorted(
        set(previous["excluded"])
        | {p["signature"] for group in exam["graded"] for panel in group.values() for p in panel}
    )


def _version(rigc):
    return {
        **bank.identity(rigc),
        "memory": cycle.version(),
        "protocol": digest(inspect.getsource(sys.modules[__name__])),
    }


def freeze(root, rigc, exclude):
    with autonomy._lock(root):
        state = cycle._load(root, rigc)
        if "memory" not in state:
            raise ValueError("No extended practice yet")
        records = []
        for path in sorted((root / "rounds").glob("*.gz")):
            if int(path.stem) > state["cycles"]:
                continue
            student = tomorrow.read(path)
            # A rollback can temporarily return the student to the original
            # school. Include its receipts in the tested-law chain as well.
            if records or "memory" in student or student["cycle"] == state["cycles"]:
                records.append({"student": student, "receipt": tomorrow.read(root / "school" / path.name)})
        return {
            "version": _version(rigc),
            "state": state,
            "records": records,
            "excluded": sorted(set(exclude)),
        }


def _promoted(student):
    retain = list(student["parent"]["retain"])
    for role in ("gate", "confirm"):
        retain.extend(
            {"signature": p["signature"], "problem": p["problem"]}
            for p in student[role]["pairs"]
            if bank.wins(p)
        )
    return {"generation": student["cycle"], **student["proposal"], "retain": retain}


def policies(frozen):
    """Rebuild arrival order on the active branch, excluding rolled back lessons."""
    state = frozen["state"]
    history = [*state["previous"], state["active"]]
    records = frozen["records"]
    if not records or records[-1]["student"]["cycle"] != state["cycles"]:
        raise ValueError("Incomplete memory history")
    arrivals = {}
    tested = records[0]["receipt"]["tested"].copy()
    for expected, entry in enumerate(records, start=state["cycles"] - len(records) + 1):
        student, receipt = entry["student"], entry["receipt"]
        number = student["cycle"]
        if (
            receipt["tested"] != tested
            or receipt["student"] != digest(student)
            or receipt["cycle"] != number
            or number != expected
        ):
            raise ValueError("Invalid memory receipt")
        for role in ("gate", "confirm"):
            if role in student:
                tested.extend(p["signature"] for p in student[role]["pairs"])
        arrivals[number] = student
    if tested != state["tested"] or len(tested) != len(set(tested)):
        raise ValueError("Inconsistent memory exam lineage")

    # Receipts rotate. Start at the oldest fully replayable ancestor of
    # the current generation. Rollback may remove an accepted descendant.
    start = len(history) - 1
    while start and history[start]["generation"] in arrivals:
        step = arrivals[history[start]["generation"]]
        if "memory" not in step:
            break
        if (
            not step["summary"]["accepted"]
            or digest(step["parent"]) != digest(history[start - 1])
            or digest(_promoted(step)) != digest(history[start])
        ):
            raise ValueError("Unmatched promoted notebook")
        start -= 1
    initial = recall.Notebook.load(history[start])
    active = recall.Notebook.load(state["active"])
    order = list(initial.known)
    for policy in history[start + 1 :]:
        student = arrivals[policy["generation"]]
        order.extend(_tree(r["acquired"]) for r in student["practice"] if "acquired" in r)
        if set(order) != set(recall.Notebook.load(policy).known) or len(set(order)) != len(order):
            raise ValueError("Practice and inventory disagree")
    fifo = tuple(order[-search.CAPACITY :])
    archive = recall.decode(recall.encode(order[: -search.CAPACITY]))
    return {
        "frozen": initial,
        "fifo": recall.Notebook(fifo),
        "desk": recall.Notebook(active.desk),
        "fifo_recall": recall.Notebook(fifo, archive),
        "recall": active,
    }


def _evaluate(frozen, rigc, seed):
    if frozen["version"] != _version(rigc):
        raise ValueError("Memory experiment changed")
    books = policies(frozen)
    tasks = memory.challenges(seed, "audit", TASKS, frozen["excluded"])
    pairs = memory.compare(tasks, books, rigc, seed + 1000, lambda: None)
    scores = bank.totals(pairs)
    for name, row in scores.items():
        row["gained"] = sum(bank.wins(p, "frozen", name) for p in pairs)
        row["lost"] = sum(bank.wins(p, name, "frozen") for p in pairs)
        row["screens"] = sum(p["scores"][name]["partitions"] for p in pairs)
        row["restored"] = sum(p["scores"][name]["restored"] for p in pairs)
        row["max_questions"] = max(p["scores"][name]["questions"] for p in pairs)
    report = {
        "freeze": digest(frozen),
        "pairs": digest(pairs),
        "seed": seed,
        "tasks": len(pairs),
        "excluded": len(frozen["excluded"]),
        "initial": len(books["frozen"].known),
        "known": len(books["recall"].known),
        "capacity": search.CAPACITY,
        "retained": len(frozen["state"]["active"]["retain"]),
        "cycles": {str(e["student"]["cycle"]): e["student"]["summary"] for e in frozen["records"]},
        "rescued": sum(bank.wins(p, "desk", "recall") for p in pairs),
        "disrupted": sum(bank.wins(p, "recall", "desk") for p in pairs),
        "scores": scores,
    }
    if frozen["version"] != _version(rigc):
        raise ValueError("Changed during audit")
    return report, pairs


def audit(root, rigc, output, exclude=()):
    autonomy.idle()
    frozen = freeze(root, rigc, exclude)
    policies(frozen)
    output.mkdir(parents=True, exist_ok=False)
    tomorrow.save(output / "freeze.gz", frozen)
    seed = secrets.randbits(63)
    report, pairs = _evaluate(frozen, rigc, seed)
    tomorrow.save(output / "audit.gz", {"seed": seed, "pairs": pairs})
    autonomy._atomic(output / "report.json", json.dumps(report, indent=2).encode() + b"\n")
    return report


def replay(rigc, output):
    frozen = tomorrow.read(output / "freeze.gz")
    previous = json.loads((output / "report.json").read_text())
    audit = tomorrow.read(output / "audit.gz")
    if _version(rigc) != frozen["version"] or digest(frozen) != previous["freeze"]:
        raise ValueError("Different memory freeze or experiment")
    policies(frozen)
    for entry in frozen["records"]:
        autonomy.idle()
        cycle.replay(entry["receipt"], entry["student"], rigc)
    autonomy.idle()
    report, pairs = _evaluate(frozen, rigc, audit["seed"])
    if digest(pairs) != digest(audit["pairs"]) or digest(report) != digest(previous):
        raise ValueError("Memory audit replay drift")
    return {"verified": True, "cycles": len(frozen["records"]), "tasks": len(pairs), "pairs": digest(pairs)}
