"""Generate executable challenges and distill solutions using only observations."""

from __future__ import annotations

import operator
import random
from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

from .behavior import execute
from .discovery import discover
from .primitives import propose
from .verified_library import digest

# The curriculum and the reference interpreter are independent of Rig lowering.
# No evaluation task body enters the solver or primitive miner.
FAMILIES = {
    "arithmetic": (operator.add, operator.sub, operator.mul, operator.xor),
    "selection": (max, min, operator.sub, operator.add),
    "mixed": (operator.add, operator.sub, operator.mul, operator.xor, min, max),
}
FINGERPRINT = tuple((n * 17 % 43 - 21, n**3 % 67 - 33) for n in range(29))


def _reference(tree, inputs):
    if type(tree) is int:
        return inputs[tree]
    op, x, y = tree
    z = op(_reference(x, inputs), _reference(y, inputs))
    return (z + 2**63) % 2**64 - 2**63


@dataclass(frozen=True)
class Challenge:
    family: str
    tree: tuple

    def answer(self, rows):
        last = 0
        out = []
        for a, b in rows:
            last = _reference(self.tree, (a, b, last))
            out.append(last)
        return tuple(out)

    @property
    def fingerprint(self):
        return digest(self.answer(FINGERPRINT))

    def parts(self):
        """Generate simpler exercises for a failure, never solution labels."""
        for child in self.tree[1:]:
            if isinstance(child, tuple) and any(isinstance(x, tuple) for x in child[1:]):
                part = Challenge(self.family, child)
                yield part
                yield from part.parts()


def reserved(fingerprint):
    return int(fingerprint[:2], 16) % 4 == 0


def generate(seed, count, *, exclude=(), weights=None, holdout=False):
    rng = random.Random(seed)
    used = set(exclude)
    tasks = []
    for _ in range(100 * count):
        family = (
            rng.choices(tuple(FAMILIES), weights=weights)[0]
            if weights
            else tuple(FAMILIES)[len(tasks) % len(FAMILIES)]
        )
        n = rng.choice((3, 4, 4, 5, 5, 6, 7))
        leaves = [0, 1, 2] + [rng.randrange(3) for _ in range(n - 2)]
        rng.shuffle(leaves)

        def build(k, ops=FAMILIES[family], args=leaves):
            if k == 0:
                return args.pop()
            left = rng.randrange(k)
            return rng.choice(ops), build(left), build(k - left - 1)

        task = Challenge(family, build(n))
        if (
            len(set(task.answer(FINGERPRINT))) < 10
            or task.fingerprint in used
            or reserved(task.fingerprint) != holdout
        ):
            continue
        used.add(task.fingerprint)
        tasks.append(task)
        if len(tasks) == count:
            return tasks
    raise RuntimeError("Insufficient distinct challenges")


def audit_probes(seed):
    rng = random.Random(seed)
    edge = (-(1 << 63), (1 << 63) - 1, -3, 0, 1, 7)
    return tuple(
        tuple((rng.choice(edge), rng.choice(edge)) for _ in range(n)) for n in (11, 23, 37, 71)
    ) + tuple(
        tuple((rng.randrange(-(2**63), 2**63), rng.randrange(-(2**63), 2**63)) for _ in range(n))
        for n in (5, 9, 16, 31, 53, 113)
    )


def attempt(task, policy, rigc, *, audit, budget, full=False):
    """Time a complete solve, including CEGIS and native verification. Audit separately."""

    def teacher(rows):
        if rows in audit:
            raise RuntimeError("Probe overlaps independent audit")
        return task.answer(rows)

    start = perf_counter_ns()
    run = discover(teacher, rigc, primitives=policy, budget=budget, active=full, fallback=full)
    elapsed = perf_counter_ns() - start
    plan = run.plan
    status = "abstain"
    if plan is not None:
        truth = tuple(task.answer(x) for x in audit)
        status = "correct" if execute(plan, audit, rigc) == truth else "wrong"
    record = {
        "status": status,
        "ns": elapsed,
        "queries": run.questions,
        "rounds": len(run.attempts),
        "fast": bool(run.attempts[-1].get("primitive_match")),
        "expansions": sum(x["expressions"] + x.get("primitive_expressions", 0) for x in run.attempts),
        "plan": plan.key if plan else None,
    }
    return record, plan if status == "correct" else None


def study(rigc, policy, seed, loss, *, count=18, budget=1200):
    """Diagnose, simplify missed tasks, mine checked traces and retry the misses."""
    weights = [1 + loss.get(k, 0) for k in FAMILIES]
    tasks = generate(seed, count, weights=weights)
    probes = audit_probes(seed + 1)
    examples = []
    misses = []
    found = []
    failures = Counter()
    seen = {t.fingerprint for t in tasks}
    for task in tasks:
        score, plan = attempt(task, policy, rigc, audit=probes, budget=budget)
        examples.append(score)
        if plan is None:
            misses.append(task)
            failures[task.family] += 1
        else:
            found.append(plan)
    # Give the next cycle a bias towards high failure rates, with continued
    # exploration of every family. Only curriculum outcomes drive this choice.
    next_loss = {
        k: round(3 * (failures[k] + 1) / (2 + sum(t.family == k for t in tasks)), 3) for k in FAMILIES
    }
    lessons = []
    for task in misses:
        for part in task.parts():
            if reserved(part.fingerprint) or part.fingerprint in seen or len(lessons) >= 2 * count:
                continue
            seen.add(part.fingerprint)
            score, plan = attempt(part, policy, rigc, audit=probes, budget=budget)
            lessons.append(score)
            if plan is not None:
                found.append(plan)
    draft = propose(policy, found)
    repairs = []
    for task in misses:
        score, plan = attempt(task, draft, rigc, audit=probes, budget=budget)
        repairs.append(score)
        if plan is not None:
            found.append(plan)
    candidate = propose(policy, found)
    report = {
        "train": len(tasks),
        "misses": len(misses),
        "lessons": len(lessons),
        "repaired": sum(s["status"] == "correct" for s in repairs),
        "failures": dict(failures),
        "loss": next_loss,
        "sources": len(found),
        "new_primitives": len(set(candidate) - set(policy)),
        "training_queries": sum(r["queries"] for r in examples + lessons + repairs),
    }
    return candidate, seen, report


def decision(pairs):
    """Check individual regressions before aggregating paired timings."""
    summary = {}
    for key in ("before", "after"):
        scores = [p[key] for p in pairs]
        summary[key] = {
            "correct": sum(x["status"] == "correct" for x in scores),
            "wrong": sum(x["status"] == "wrong" for x in scores),
            "queries": sum(x["queries"] for x in scores),
            "ms": round(sum(x["ns"] for x in scores) / 1e6, 3),
            "fast": sum(x["fast"] for x in scores),
        }
    common = [p for p in pairs if p["before"]["status"] == p["after"]["status"] == "correct"]
    before, after = summary["before"], summary["after"]
    summary["common"] = len(common)

    def ratio(rows):
        return sum(p["before"]["ns"] for p in rows) / max(1, sum(p["after"]["ns"] for p in rows))

    summary["speedup"] = round(ratio(pairs), 3)
    summary["common_speedup"] = round(ratio(common), 3)
    if after["wrong"]:
        reason = "incorrect answer"
    elif len(common) != before["correct"]:
        reason = "lost a solution"
    elif len(common) < 4:
        reason = "too few matched solutions"
    elif ratio(common) < 1 or ratio(pairs) < 1:
        reason = "slower"
    elif after["correct"] > before["correct"]:
        reason = "coverage"
    elif ratio(common) >= 1.08 and ratio(pairs) >= 1.08:
        reason = "speed"
    else:
        reason = "insufficient gain"
    summary.update(reason=reason, accepted=reason in ("coverage", "speed"))
    return summary


def compare(rigc, before, after, tasks, seed, *, budget=2400, repeats=2, full=False, checkpoint=None):
    """Alternate AB/BA order across tasks, reverse it across repeats."""
    audit = audit_probes(seed)
    pairs = []
    for i, task in enumerate(tasks):
        if checkpoint and i % 6 == 0:
            checkpoint()
        pair = {"task": task.fingerprint, "family": task.family}
        arms = (("before", before), ("after", after))
        for repeat in range(repeats):
            for key, policy in arms[:: (-1 if (i + repeat) % 2 else 1)]:
                score, _ = attempt(task, policy, rigc, audit=audit, budget=budget, full=full)
                if key not in pair:
                    pair[key] = score
                    score["samples"] = [score["ns"]]
                else:
                    previous = pair[key]
                    if any(previous[k] != score[k] for k in ("status", "plan", "queries")):
                        raise ValueError("Non-deterministic solver result")
                    previous["samples"].append(score["ns"])
                    previous["ns"] = sum(previous["samples"]) // len(previous["samples"])
        pairs.append(pair)
    return {
        "summary": decision(pairs),
        "pairs": pairs,
        "audit": digest(audit),
        "budget": budget,
        "full": full,
        "repeats": repeats,
        "seed": seed,
    }
