"""Use new operations only after an ordinary bank search has found no join."""

from __future__ import annotations

from . import (
    bank_guard,
    bank_recall,
    bank_search,
    behavior,
    lexicon,
    state_evidence,
    state_search,
)
from .induction import _observe
from .state_ir import evaluate


def start(ask, rigc, notebook, *, budget=bank_search.TRIALS, question_budget=bank_search.QUESTIONS):
    """Capture exactly the public transcript for paired, independent continuations."""
    seen = {}

    def observe(rows):
        if rows not in seen:
            seen[rows] = _observe(ask, rows)
        return seen[rows]

    result = bank_recall.solve(
        observe, rigc, notebook=notebook, budget=budget, question_budget=question_budget
    )
    return result, seen


def _plans(observations, bodies, stats):
    singles = {rows[0]: ys[0] for rows, ys in observations.items() if len(rows) == 1}
    value = state_search._deposit(singles, stats)
    if value is None:
        return
    events = [
        [(a, b, evaluate(value, {"a": a, "b": b}), y) for (a, b), y in zip(rows, ys, strict=True)]
        for rows, ys in observations.items()
        if len(rows) > 1
    ]
    partitions = []
    for addr, mod in state_search._addresses():
        groups = state_search._groups(events, addr, mod)
        if groups and (facts := state_evidence.witnesses(groups)):
            score = sum(x == y for g in groups for _, _, x, y in g[1:])
            partitions.append((score, addr, mod, groups, facts))
    for _, addr, mod, groups, facts in sorted(partitions, key=lambda row: row[0])[: bank_search.MAX_JOINS]:
        stats["partitions"] += 1
        for binding, expr in lexicon.candidates(bodies, facts, stats):

            def step(s, x, expr=expr):
                return evaluate(expr, {"s": s, "x": x})

            if not state_evidence.third_writes(groups, step):
                continue
            for reset, pieces in state_search._cuts(groups):
                if stats["fits"] >= bank_search.MAX_FITS:
                    return
                stats["fits"] += 1
                width = state_search._retention(pieces, step)
                if width is None:
                    continue
                plan = lexicon.Program(value, lexicon.Transition(addr, mod, reset, width, expr))
                if all(plan.run(rows) == ys for rows, ys in observations.items()):
                    yield binding, plan


def extend(ask, rigc, prefix, definitions, question_budget=bank_search.QUESTIONS):
    base, observations = prefix
    _, bodies = lexicon.decode(definitions)
    if not bodies or base.plan or base.reason != "no join":
        return base
    seen = observations.copy()
    stats = {
        "route": "language",
        "transitions": 0,
        "expressions": 0,
        "partitions": 0,
        "bindings": 0,
        "checks": 0,
        "fits": 0,
    }

    def finish(reason, plan=None):
        return state_search.Result(plan, len(seen), (*base.attempts, stats), reason)

    for binding, plan in _plans(seen, bodies, stats):
        stats["call"] = binding
        probes = (*state_search._collisions(plan, 715), *state_search._challenge(714))
        if not plan.memory.retention and plan.memory.address != "i":
            probes += tuple(bank_guard.histories(plan))
        for rows in probes:
            if rows not in seen:
                if question_budget is not None and len(seen) >= question_budget:
                    return finish("question budget exhausted")
                seen[rows] = _observe(ask, rows)
            if plan.run(rows) != seen[rows]:
                return finish("macro contradicted")
        if behavior.execute(plan, tuple(seen), rigc) != tuple(seen.values()):
            return finish("native mismatch")
        return finish("native match", plan)
    return finish("no macro fit")


def solve(
    ask, rigc, *, notebook, definitions, budget=bank_search.TRIALS, question_budget=bank_search.QUESTIONS
):
    prefix = start(ask, rigc, notebook, budget=budget, question_budget=question_budget)
    return extend(ask, rigc, prefix, definitions, question_budget)
