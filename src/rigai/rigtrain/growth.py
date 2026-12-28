"""RigGrowth. Freeze practice before drawing exams, and charge equal interviews."""

from __future__ import annotations

import inspect
import math
import secrets
import sys
import time
from dataclasses import asdict, astuple, dataclass

from . import (
    autonomy,
    behavior,
    induction,
    probe_search,
    procedure,
    procedure_exam,
    tomorrow,
)
from .procedure import FIXED, Interview
from .verified_library import digest


@dataclass(frozen=True)
class Budget:
    candidates: int = 16
    lessons: int = 64
    validation: int = 128
    exam: int = 96
    depth: int = 4

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in astuple(self)):
            raise ValueError("Positive integer budgets required")
        if self.depth < 3 or self.depth + len(FIXED.first) > 30:
            raise ValueError("Diagnostic depth must fit the i64 amount schedule")
        if self.candidates > 2 ** (3 * len(FIXED.first) - 1):
            raise ValueError("More candidates than unique programs")
        if self.validation % 2 or self.exam % 2 or self.lessons % 2:
            raise ValueError("Use even panels for paired markets")

    def cost(self):
        calls = 2 * (2 ** (self.depth + 1) - 1) + len(procedure.CALIBRATION)
        rows = 2 * sum((d + len(FIXED.first)) * 2**d for d in range(self.depth + 1))
        rows += sum(map(len, procedure.CALIBRATION))
        return {
            "calls": calls,
            "rows": rows,
            "practice_calls_per_arm": calls * self.candidates * self.lessons,
        }


def home():
    return autonomy.home().parent / "growth"


def version(rigc):
    modules = (sys.modules[__name__], procedure, procedure_exam, probe_search, behavior, induction)
    return {"compiler": autonomy.compiler_id(rigc), "code": digest([inspect.getsource(m) for m in modules])}


def initial():
    return {"generation": 0, "policy": astuple(FIXED), "retain": []}


def load(root, rigc):
    path = root / "state.gz"
    if not path.exists():
        return {"version": version(rigc), "cycles": 0, "active": initial(), "previous": [], "last": None}
    data = tomorrow.read(path)
    if data["version"] != version(rigc):
        raise ValueError("Different growth experiment or compiler")
    Interview(*data["active"]["policy"])
    return data


def policy(root, rigc):
    return Interview(*load(root, rigc)["active"]["policy"])


def status(root, rigc):
    data = load(root, rigc)
    active = data["active"]
    return {
        "state": str(root),
        "paused": (root / "paused").exists(),
        "cycles": data["cycles"],
        "generation": active["generation"],
        "program": active["policy"],
        "protected": len(active["retain"]),
        "last": data["last"],
    }


def rollback(root, rigc):
    autonomy.pause(root)
    with autonomy._lock(root):
        data = load(root, rigc)
        if not data["previous"]:
            raise ValueError("No previous interview")
        data.update(active=data["previous"].pop(), last={"reason": "operator rollback"})
        data.setdefault("rollbacks", {})[str(data["cycles"])] = data["active"]["generation"]
        tomorrow.save(root / "state.gz", data)


def grade(tasks, policies, depth, rigc, checkpoint):
    """No critic feedback within an interview. Share only native checks of identical code."""
    pairs = []
    for task in tasks:
        checkpoint()
        native = {}
        row = {}
        for name, interview in policies.items():
            program = procedure.infer(task.answer, interview, depth=depth)
            if program is None:
                row[name] = "abstain"
            else:
                if program not in native:
                    native[program] = task.equivalent(program) and task.native(program, rigc)
                row[name] = "correct" if native[program] else "wrong"
        pairs.append(
            {
                "family": task.family,
                "seed": task.seed,
                "scores": row,
                "programs": digest([p.edges for p in native]),
            }
        )
    return pairs


def compare(pairs, base, target):
    gains = losses = correct = wrong = 0
    for p in pairs:
        old = p["scores"][base] == "correct"
        new = p["scores"][target] == "correct"
        gains += new and not old
        losses += old and not new
        correct += new
        wrong += p["scores"][target] == "wrong"
    return {"correct": correct, "wrong": wrong, "gains": gains, "losses": losses}


def _passes(result):
    # One-sided paired sign test (per round, never a global significance claim).
    wins, losses = result["gains"], result["losses"]
    n = wins + losses
    return (
        not result["wrong"] and wins > losses and 20 * sum(math.comb(n, i) for i in range(losses + 1)) <= 2**n
    )


def _retain(old, candidate, rigc, checkpoint):
    for family, seed, depth in old["retain"]:
        checkpoint()
        task = procedure_exam.generate(seed, family, depth)
        p = procedure.infer(task.answer, candidate, depth=depth)
        if p is None or not task.equivalent(p) or not task.native(p, rigc):
            return False
    return True


def experiment(parent, number, budget, rigc, draw, checkpoint):
    incumbent = Interview(*parent["policy"])
    tasks = procedure_exam.panel(draw(), budget.lessons, budget.depth, "practice")
    search_seed = draw()
    arms = {"warm": (incumbent, False), "cold": (FIXED, False), "random": (incumbent, True)}
    policies = {"fixed": FIXED, "before": incumbent, "constant": Interview("0000", "1111", "1111")}
    trace = {}
    for name, (start, random_search) in arms.items():
        policies[name], trace[name] = probe_search.train(
            tasks,
            start,
            search_seed,
            budget.candidates,
            budget.depth,
            checkpoint,
            random_search=random_search,
        )
    candidate = policies["warm"]
    validation = procedure_exam.panel(draw(), budget.validation, budget.depth, "gate")
    gate = grade(validation, {"before": incumbent, "warm": candidate}, budget.depth, rigc, checkpoint)
    result = compare(gate, "before", "warm")
    elected = parent
    reason = "insufficient paired gains"
    if _passes(result):
        if _retain(parent, candidate, rigc, checkpoint):
            wins = [
                (p["family"], p["seed"], budget.depth)
                for p in gate
                if p["scores"]["before"] != "correct" and p["scores"]["warm"] == "correct"
            ]
            elected = {
                "generation": number,
                "policy": astuple(candidate),
                "retain": [*parent["retain"], *wins],
            }
            reason = "passed paired gate and retention"
        else:
            reason = "lost a protected case"
    # No test scores, tasks, seeds or gradients are passed back into search or promotion.
    policies["active"] = Interview(*elected["policy"])
    summary = {"accepted": elected is not parent, "reason": reason, "gate": result, "budget": budget.cost()}
    evidence = {
        "training": digest(trace),
        "gate": digest(gate),
        "policies": {k: astuple(v) for k, v in policies.items()},
    }
    for role, size in (
        ("exam", budget.exam),
        ("transfer", budget.exam // 2),
        ("switching", budget.exam // 2),
    ):
        panel = procedure_exam.panel(draw(), size, budget.depth, role)
        pairs = grade(panel, policies, budget.depth, rigc, checkpoint)
        evidence[role] = digest(pairs)
        counts = {key: compare(pairs, "fixed", key) for key in policies}
        # Gains after an identical practice budget, with and without inherited knowledge.
        warm = counts["warm"]["correct"] - counts["before"]["correct"]
        cold = counts["cold"]["correct"] - counts["fixed"]["correct"]
        summary[role] = {
            "n": size,
            "scores": counts,
            "warm_gain": warm,
            "cold_gain": cold,
            "gain_difference": warm - cold,
            "vs_random": compare(pairs, "random", "warm"),
            "vs_previous": compare(pairs, "before", "active"),
        }
    return elected, summary, evidence


def cycle(root, rigc, budget=Budget()):
    started = time.monotonic()
    checks = 0

    def checkpoint():
        nonlocal checks
        if (root / "paused").exists():
            raise autonomy.Deferred("Growth paused")
        if checks % 32 == 0:
            autonomy.idle()
        checks += 1
        if time.monotonic() - started > 240:
            raise autonomy.Deferred("Growth exceeded service window")

    with autonomy._lock(root):
        checkpoint()
        state = load(root, rigc)
        number = state["cycles"] + 1
        parent = state["active"]
        seeds = []

        def draw():
            seeds.append(secrets.randbits(63))
            return seeds[-1]

        elected, summary, evidence = experiment(parent, number, budget, rigc, draw, checkpoint)
        checkpoint()
        autonomy.idle()
        if version(rigc) != state["version"]:
            raise autonomy.Deferred("Implementation changed during practice")
        receipt = {
            "version": state["version"],
            "parent": parent,
            "number": number,
            "seeds": seeds,
            "budget": asdict(budget),
            "elected": elected,
            "summary": summary,
            "evidence": evidence,
        }
        if summary["accepted"]:
            state["previous"].append(parent)
        state.update(cycles=number, active=elected, last=summary)
        tomorrow.save(root / "rounds" / f"{number:08d}.gz", receipt)
        tomorrow.save(root / "state.gz", state)
        return summary


def replay(root, rigc):
    autonomy.idle()
    state = load(root, rigc)
    parent = initial()
    reports = []
    previous = []
    for number in range(1, state["cycles"] + 1):
        receipt = tomorrow.read(root / "rounds" / f"{number:08d}.gz")
        if (
            receipt["version"] != state["version"]
            or receipt["number"] != number
            or digest(receipt["parent"]) != digest(parent)
        ):
            raise ValueError("Growth lineage mismatch")
        seeds = iter(receipt["seeds"])
        candidate, summary, evidence = experiment(
            parent, number, Budget(**receipt["budget"]), rigc, seeds.__next__, lambda: None
        )
        if next(seeds, None) is not None or digest((candidate, summary, evidence)) != digest(
            (receipt["elected"], receipt["summary"], receipt["evidence"])
        ):
            raise ValueError("Growth replay drift")
        reports.append(summary)
        if summary["accepted"]:
            previous.append(parent)
        parent = candidate
        last = summary
        if str(number) in state.get("rollbacks", {}):
            target = state["rollbacks"][str(number)]
            while previous and parent["generation"] > target:
                parent = previous.pop()
            if parent["generation"] != target:
                raise ValueError("Invalid rollback")
            last = {"reason": "operator rollback"}
    if (
        digest(parent) != digest(state["active"])
        or digest(previous) != digest(state["previous"])
        or not reports
        or digest(last) != digest(state["last"])
    ):
        raise ValueError("Unmatched growth state")
    return {"verified": True, "cycles": len(reports), "digest": digest(reports)}
