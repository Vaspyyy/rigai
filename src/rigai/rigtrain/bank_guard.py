"""Challenge inferred permanent balances before emitting a customer-facing program."""

from dataclasses import replace

from . import bank_search, state_search
from .behavior import execute
from .induction import _observe
from .state_ir import LIMIT

SAMPLES = 12


def histories(plan):
    """Find two histories differing only in the opening deposit.

    A bounded account must forget the difference after enough common writes.
    Pick a suffix where the proposed program still remembers it.
    """
    best = ()
    for seed in range(730, 730 + SAMPLES):
        rows = next(state_search._collisions(plan, seed))
        cell = plan.memory.cell(*rows[0], 0)
        pairs = [
            row
            for i, row in enumerate(rows)
            if plan.memory.cell(*row, i) == cell and not plan.memory.clear(*row)
        ]
        probe = tuple(state_search._persistence(plan, pairs))
        if probe and (not best or len(probe[0]) > len(best[0])):
            best = probe
            if len(best[0]) > LIMIT:
                break
    return best


def solve(ask, rigc, *, skills, budget=bank_search.TRIALS, question_budget=bank_search.QUESTIONS):
    """Use remaining public calls to distinguish eviction from a running balance."""
    seen = {}

    def observe(rows):
        if rows not in seen:
            seen[rows] = _observe(ask, rows)
        return seen[rows]

    result = bank_search.solve(observe, rigc, skills=skills, budget=budget, question_budget=question_budget)
    plan = result.plan
    if (
        not plan
        or result.attempts[-1].get("route") != "join"
        or plan.memory.retention
        or plan.memory.address == "i"
    ):
        return result
    probes = histories(plan)
    if not probes:
        return result
    extension = {"route": "history", "transitions": 0, "suffix": len(probes[0]) - 1}

    def finish(reason, candidate=None):
        return state_search.Result(candidate, len(seen), (*result.attempts, extension), reason)

    if question_budget is not None and len(set(probes) | seen.keys()) > question_budget:
        return finish("question budget exhausted")
    answers = tuple(observe(rows) for rows in probes)
    if all(plan.run(rows) == ys for rows, ys in zip(probes, answers, strict=True)):
        if execute(plan, probes, rigc) != answers:
            return finish("native mismatch")
        return finish("native match", plan)
    matches = []
    for width in range(2, LIMIT + 1):
        alternate = replace(plan, memory=replace(plan.memory, retention=width))
        if all(alternate.run(rows) == ys for rows, ys in zip(probes, answers, strict=True)) and all(
            alternate.run(rows) == ys for rows, ys in seen.items()
        ):
            matches.append(alternate)
    extension["window_checks"] = LIMIT - 1
    if len(matches) != 1:
        return finish("ambiguous history")
    corrected = matches[0]
    extension["proposal"] = corrected.key
    if execute(corrected, tuple(seen), rigc) != tuple(seen.values()):
        return finish("native mismatch")
    return finish("native match", corrected)
