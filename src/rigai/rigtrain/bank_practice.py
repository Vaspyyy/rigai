"""One bounded invention, practice and paired transfer experiment."""

from __future__ import annotations

import inspect
import secrets
import sys
from dataclasses import asdict

from . import (
    autonomy,
    bank_products,
    bank_search,
    behavior,
    discovery_library,
    induction,
    packed_search,
    pipeline,
    relational,
    state_evidence,
    state_ir,
    state_search,
    tomorrow,
    verified_library,
)
from .bank_products import Product, private_probes, products, signature
from .verified_library import digest

LESSONS = 18
ADDITIONS = 6
PANEL = 32
STALL_LIMIT = 6


def home():
    return autonomy.home().parent / "bank"


def identity(rigc):
    modules = (
        sys.modules[__name__],
        bank_products,
        bank_search,
        behavior,
        discovery_library,
        induction,
        packed_search,
        pipeline,
        relational,
        state_evidence,
        state_ir,
        state_search,
        verified_library,
    )
    return {"compiler": autonomy.compiler_id(rigc), "code": digest([inspect.getsource(m) for m in modules])}


def _load(root, version):
    path = root / "state.gz"
    if not path.exists():
        return {
            "version": version,
            "cycles": 0,
            "stalls": 0,
            "previous": [],
            "tested": [],
            "last": None,
            "active": {"generation": 0, "skills": [], "retain": []},
        }
    state = tomorrow.read(path)
    if state["version"] != version:
        raise ValueError("Bank compiler or experiment changed. Revalidate in a fresh state directory.")
    for policy in [state["active"], *state["previous"]]:
        bank_search.decode(policy["skills"])
    return state


def policy(root, rigc):
    return bank_search.decode(_load(root, identity(rigc))["active"]["skills"])


def status(root, rigc):
    state = _load(root, identity(rigc))
    return {
        "state": str(root),
        "paused": (root / "paused").exists(),
        "cycles": state["cycles"],
        "stalls": state["stalls"],
        "generation": state["active"]["generation"],
        "skills": len(state["active"]["skills"]),
        "retained": len(state["active"]["retain"]),
        "last": state["last"],
    }


def rollback(root, rigc):
    autonomy.pause(root)
    with autonomy._lock(root):
        state = _load(root, identity(rigc))
        if not state["previous"]:
            raise ValueError("No previous bank policy")
        state["active"] = state["previous"].pop()
        state.update(stalls=0, last={"accepted": False, "reason": "operator rollback"})
        tomorrow.save(root / "state.gz", state)


def attempt(product, skills, rigc, seed, *, lesson=False):
    """The solver sees the public teacher. Only the scorer owns the private probes."""
    if lesson:
        result = state_search.solve(product.answer, rigc, budget=512, question_budget=bank_search.QUESTIONS)
    else:
        result = bank_search.solve(product.answer, rigc, skills=skills)
    plan = result.plan
    score = {
        "status": "abstain",
        "reason": result.reason,
        "questions": result.questions,
        "transitions": sum(t["transitions"] for t in result.attempts),
        "joins": sum(t.get("joins", 0) for t in result.attempts),
        "fits": sum(t.get("fits", 0) for t in result.attempts),
    }
    if plan:
        private = private_probes(seed)
        expected = tuple(product.answer(rows) for rows in private)
        actual = behavior.execute(plan, private, rigc)
        passed = actual == expected == tuple(plan.run(rows) for rows in private)
        score.update(status="correct" if passed else "wrong", plan=plan.key)
    return score


def practice(incumbent, rigc, seed, checkpoint):
    """Ask the inventor for an easier subproblem only after failing a product."""
    candidate = incumbent
    trace = []
    for i, product in enumerate(products(seed, "practice", LESSONS, learned=incumbent)):
        if len(candidate) >= min(bank_search.CAPACITY, len(incumbent) + ADDITIONS):
            break
        checkpoint()
        before = attempt(product, candidate, rigc, seed + i)
        record = {"problem": asdict(product), "before": before}
        trace.append(record)
        if before["status"] == "correct":
            continue
        # The inventor can isolate a constituent teacher. The student has
        # to rediscover its implementation from transactions on a blank bank.
        lesson = Product(product.update[1])
        answer = attempt(lesson, (), rigc, seed + i + LESSONS, lesson=True)
        record["lesson"] = answer
        if answer["status"] != "correct":
            continue
        _, memory = answer["plan"]
        skill = memory[-1]
        if skill not in bank_search.vocabulary() or skill in candidate:
            continue
        proposed = (*candidate, skill)
        repaired = attempt(product, proposed, rigc, seed + i + 2 * LESSONS)
        record["retry"] = repaired
        if repaired["status"] == "correct":
            record["acquired"] = skill
            candidate = proposed
    return candidate, trace


def compare(tasks, policies, rigc, seed, checkpoint):
    pairs = []
    for i, task in enumerate(tasks):
        checkpoint()
        scores = {name: attempt(task, skills, rigc, seed + i) for name, skills in policies.items()}
        pairs.append({"problem": asdict(task), "signature": signature(task.update), "scores": scores})
    return pairs


def totals(pairs):
    return {
        name: {
            **{
                status: sum(p["scores"][name]["status"] == status for p in pairs)
                for status in ("correct", "wrong", "abstain")
            },
            **{
                k: sum(p["scores"][name][k] for p in pairs)
                for k in ("questions", "transitions", "joins", "fits")
            },
        }
        for name in pairs[0]["scores"]
    }


def wins(pair, a="before", b="after"):
    return pair["scores"][a]["status"] != "correct" and pair["scores"][b]["status"] == "correct"


def verdict(pairs, minimum):
    gains = sum(wins(p) for p in pairs)
    losses = sum(wins(p, "after", "before") for p in pairs)
    summary = totals(pairs)
    return {
        "accepted": gains >= minimum and not losses and not summary["after"]["wrong"],
        "gains": gains,
        "losses": losses,
        "totals": summary,
    }


def _restore(problem):
    return Product(**{**problem, "update": discovery_library._tree(problem["update"])})


def experiment(active, rigc, draw, checkpoint, *, tested=()):
    before = bank_search.decode(active["skills"])
    seed = draw()
    after, trace = practice(before, rigc, seed, checkpoint)
    report = {"practice_seed": seed, "parent": active, "proposal": after, "practice": trace}
    summary = {
        "accepted": False,
        "reason": "no new skill",
        "acquired": len(after) - len(before),
        "invented": len(trace),
        "lessons": sum("lesson" in r for r in trace),
    }
    retain = list(active["retain"])
    if before == after:
        return report, summary, retain
    for role, minimum in (("gate", 2), ("confirm", 1)):
        exam = draw()
        tasks = products(exam, role, PANEL, exclude=tested)
        pairs = compare(tasks, {"before": before, "after": after}, rigc, exam, checkpoint)
        report[role] = {"seed": exam, "pairs": pairs}
        summary[role] = verdict(pairs, minimum)
        if not summary[role]["accepted"]:
            summary["reason"] = f"failed {role}"
            return report, summary, retain
        retain.extend({"signature": p["signature"], "problem": p["problem"]} for p in pairs if wins(p))
    if active["retain"]:
        seed = draw()
        retained = compare(
            (_restore(x["problem"]) for x in active["retain"]), {"after": after}, rigc, seed, checkpoint
        )
        report["retention"] = {"seed": seed, "pairs": retained}
        summary["retained"] = totals(retained)["after"]["correct"]
        if summary["retained"] != len(retained):
            summary["reason"] = "lost an earlier win"
            return report, summary, retain
    summary.update(accepted=True, reason="passed both banks and retention")
    return report, summary, retain


def cycle(root, rigc):
    checked = 0

    def checkpoint():
        nonlocal checked
        if (root / "paused").exists():
            raise autonomy.Deferred("Bank practice paused")
        if checked % 12 == 0:
            autonomy.idle()
        checked += 1

    with autonomy._lock(root):
        checkpoint()
        version = identity(rigc)
        state = _load(root, version)
        active = state["active"]
        if len(active["skills"]) >= bank_search.CAPACITY or state["stalls"] >= STALL_LIMIT:
            raise autonomy.Deferred("Bank curriculum complete or stalled")
        report, summary, retain = experiment(
            active, rigc, lambda: secrets.randbits(63), checkpoint, tested=state["tested"]
        )
        for role in ("gate", "confirm"):
            if role in report:
                state["tested"].extend(p["signature"] for p in report[role]["pairs"])
        autonomy.idle()
        checkpoint()
        if version != identity(rigc):
            raise autonomy.Deferred("Bank implementation changed")
        number = state["cycles"] + 1
        if summary["accepted"]:
            state["previous"].append(active)
            state["active"] = {"generation": number, "skills": report["proposal"], "retain": retain}
        state.update(cycles=number, stalls=0 if summary["accepted"] else state["stalls"] + 1, last=summary)
        history = root / "rounds"
        tomorrow.save(
            history / f"{number:08d}.gz", dict(report, version=version, cycle=number, summary=summary)
        )
        tomorrow.save(root / "state.gz", state)
        for old in sorted(history.glob("*.gz"))[: -autonomy.KEEP_REPORTS]:
            old.unlink()
        return summary
