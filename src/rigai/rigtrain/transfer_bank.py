"""Preserve broad two-operation coverage while reusing larger learned fragments."""

import random

from . import primitives, transfer
from .discovery import Result
from .induction import _observe


def static_bank(seed=8781):
    """Untrained search control. Breadth-first shells with fixed random tie breaks."""
    rng = random.Random(seed)
    levels = [[None]]
    for n in range(1, 4):
        shell = {
            primitives._node(op, x, y)
            for i in range(n)
            for x in levels[i]
            for y in levels[n - 1 - i]
            for op in primitives.OPS
        }
        level = sorted(shell, key=repr)
        rng.shuffle(level)
        levels.append(level)
    return (levels[2] + levels[3])[: primitives.MAX_PRIMITIVES]


def balanced(learned):
    """Match the control's prefix and slot count. Change only the larger fragments."""
    control = static_bank()
    base = [x for x in control if primitives.size(x) == 2]
    ranked = sorted(learned, key=primitives.size)
    return tuple(dict.fromkeys([*base, *ranked, *control]))[: primitives.MAX_PRIMITIVES]


def deployment(learned=()):
    """Two deterministic passes, then the accepted library only on a double miss."""
    base = (tuple(static_bank()), tuple(static_bank(21317)))
    return (*base, learned) if learned else base


def portfolio(ask, rigc, banks):
    """Stop at the first public match. No access to audit scores or reference plans."""
    observations = {}
    trace = []

    def observe(rows):
        if rows not in observations:
            observations[rows] = _observe(ask, rows)
        return observations[rows]

    if not banks:
        raise ValueError("Expected at least one policy")
    for number, bank in enumerate(banks):
        result = transfer.solve(observe, rigc, bank=bank)
        trace.extend(dict(attempt, policy=number) for attempt in result.attempts)
        if result.plan is not None:
            break
    return Result(result.plan, len(observations), tuple(trace), result.reason)
