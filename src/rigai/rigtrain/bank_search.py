"""Combine small, verified balance updates on a new account grouping."""

from __future__ import annotations

import random
from functools import lru_cache

from . import state_evidence, state_search
from .behavior import execute
from .discovery_library import _tree
from .induction import _observe
from .packed_search import Lanes
from .state_ir import Machine, Memory, evaluate

CAPACITY = 28
MAX_JOINS = 4
MAX_FITS = 96
TRIALS = 128
QUESTIONS = 64


def size(e):
    return 0 if not isinstance(e, tuple) else 1 + size(e[1]) + size(e[2])


@lru_cache(maxsize=1)
def vocabulary():
    return tuple(e for e in state_search._updates() if size(e) == 2)


def decode(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) > CAPACITY:
        raise ValueError("Invalid skill count")
    result = []
    for item in raw:
        expr = _tree(item) if type(item) is list else item
        Memory(0, 0, None, 0, expr)
        if expr not in vocabulary() or expr in result:
            raise ValueError("Invalid or duplicate balance skill")
        result.append(expr)
    return tuple(result)


def random_skills(seed, count):
    # A stronger control than uniformly sampling all terms, which includes
    # updates that ignore the balance or ignore the new deposit.
    def leaves(e):
        return {e} if not isinstance(e, tuple) else leaves(e[1]) | leaves(e[2])

    return tuple(random.Random(seed).sample([e for e in vocabulary() if leaves(e) == {"s", "x"}], count))


def _join(facts, skills):
    # At most 48 terms including three leaves and 17 one-operation terms.
    # The pool contains no stored observations or complete account programs.
    facts = facts[:32]
    lanes = Lanes(len(facts))
    old, new, target = (lanes.pack(column) for column in zip(*facts, strict=True))
    values = {"s": old, "x": new, 0: 0}
    pool = {old: "s", new: "x", 0: 0}

    def compute(expr):
        if expr not in values:
            op, left, right = expr
            values[expr] = lanes.ops[op](compute(left), compute(right))
        return values[expr]

    for e in state_search._updates():
        if size(e) == 1:
            pool.setdefault(compute(e), e)
    for e in skills:
        pool.setdefault(compute(e), e)
    return lanes.join(pool, target)


def _propose(observations, skills, stats):
    singles = {rows[0]: ys[0] for rows, ys in observations.items() if len(rows) == 1}
    value = state_search._deposit(singles, stats)
    if value is None:
        return
    events = [
        [(a, b, evaluate(value, {"a": a, "b": b}), y) for (a, b), y in zip(rows, ys, strict=True)]
        for rows, ys in observations.items()
        if len(rows) > 1
    ]
    if not any(x != y for stream in events for _, _, x, y in stream):
        return
    partitions = []
    for addr, mod in state_search._addresses():
        groups = state_search._groups(events, addr, mod)
        if not groups:
            continue
        facts = state_evidence.witnesses(groups)
        if not facts:
            continue
        unexplained = sum(x == y for g in groups for _, _, x, y in g[1:])
        partitions.append((unexplained, addr, mod, groups, facts))
    for _, addr, mod, groups, facts in sorted(partitions, key=lambda row: row[0])[:MAX_JOINS]:
        stats["joins"] += 1
        expr = _join(facts, skills)
        if expr is None:
            continue

        def step(s, x, expr=expr):
            return evaluate(expr, {"s": s, "x": x})

        if any(step(s, x) != y for s, x, y in facts) or not state_evidence.third_writes(groups, step):
            continue
        for reset, pieces in state_search._cuts(groups):
            if stats["fits"] >= MAX_FITS:
                return
            stats["fits"] += 1
            width = state_search._retention(pieces, step)
            if width is None:
                continue
            plan = Machine(value, Memory(addr, mod, reset, width, expr))
            if all(plan.run(rows) == ys for rows, ys in observations.items()):
                yield plan


def solve(ask, rigc, *, skills, known=(), budget=TRIALS, question_budget=QUESTIONS):
    """First run unchanged RigState. Only a miss can enter the extra join stage."""
    observations = {}

    def teacher(rows):
        if rows not in observations:
            observations[rows] = _observe(ask, rows)
        return observations[rows]

    skills = decode(skills)
    base = state_search.solve(teacher, rigc, known=known, budget=budget, question_budget=question_budget)
    if base.plan or base.reason not in ("no memory fit", "budget exhausted", "refinement limit"):
        return base
    if any(len(x) != len(y) for x, y in observations.items()):
        return base
    stats = {
        "route": "join",
        "expressions": 0,
        "skills": len(skills),
        "joins": 0,
        "fits": 0,
        "transitions": 0,
    }

    def finish(reason, plan=None):
        return state_search.Result(plan, len(observations), (*base.attempts, stats), reason)

    for plan in _propose(observations, skills, stats):
        # A failed check is a veto, never an excuse to drop the probe.
        stats["proposal"] = plan.key
        for rows in (*state_search._collisions(plan, 715), *state_search._challenge(714)):
            if (
                rows not in observations
                and question_budget is not None
                and len(observations) >= question_budget
            ):
                return finish("question budget exhausted")
            if plan.run(rows) != teacher(rows):
                return finish("join contradicted")
        if execute(plan, tuple(observations), rigc) != tuple(observations.values()):
            return finish("native mismatch")
        return finish("native match", plan)
    return finish("no join")
