"""Preserve all derivations when asking follow-ups about ambiguous stream programs."""

from __future__ import annotations

import random
from collections import Counter

from .behavior import CROSS_CHECK, WITNESS
from .induction import Decision, _observe, counterexample
from .pipeline import DEPTH, MAX, MIN, OPS, ROOTS, Pipeline, apply_stage, select

SHORT = (((-2, -3), (8, 1), (0, 4), (1, 0)), ((9, -8), (-5, 17), (0, 0), (-11, -17)))


def unpack(key):
    steps = []
    while key >= len(ROOTS):
        key, op = divmod(key - len(ROOTS), len(OPS))
        steps.append(OPS[op])
    return Pipeline(*ROOTS[key], tuple(reversed(steps)))


def challenges(seed, length=8, count=24):
    """Generated without a teacher. Mix repeated, extreme and small signed values."""
    rng = random.Random(seed)
    alphabet = (-31, -7, -1, 0, 0, 1, 2, 9, 47)
    return tuple(
        tuple((rng.choice(a), rng.choice(a)) for _ in range(length))
        for i in range(count)
        for a in [alphabet if i % 2 == 0 else (*alphabet, MIN, MAX)]
    )


def separating_probe(plans, pool):
    # Bound selection work for large ambiguous classes. Filtering after the
    # query still considers the whole class.
    sample = plans if len(plans) <= 48 else plans[:24] + random.Random(311).sample(plans[24:], 24)

    def collisions(rows):
        histogram = Counter(p.run(rows) for p in sample)
        return sum(n * n for n in histogram.values())

    return min(pool, key=collisions)


class Atlas:
    """Build once per fixed probe pair. Hash collisions only add work to the exact recheck."""

    def __init__(self, initial=(WITNESS, CROSS_CHECK)):
        self.initial = initial
        self.buckets = {}
        self.size = 0

        def visit(key, signature, depth):
            self.size += 1
            self.buckets.setdefault(hash(signature), []).append(key)
            if depth < DEPTH:
                for i, op in enumerate(OPS):
                    child = len(ROOTS) + key * len(OPS) + i
                    visit(child, tuple(apply_stage(op, values) for values in signature), depth + 1)

        for i, root in enumerate(ROOTS):
            visit(i, tuple(select(*root, r) for r in initial), 0)
        for keys in self.buckets.values():
            if len(keys) > 1:
                keys.sort()

    def candidates(self, answers):
        plans = map(unpack, self.buckets.get(hash(answers), ()))
        return [p for p in plans if tuple(p.run(r) for r in self.initial) == answers]

    def query(self, ask, *, extra=2, seed=148, active=True, length=8, stress=False, challenge=False):
        """One decision per budget after the initial pair. Optional long final challenge."""
        if not 0 <= extra <= 24:
            raise ValueError("Invalid follow-up budget")
        asked = list(self.initial)
        answers = tuple(_observe(ask, probe) for probe in asked)
        plans = self.candidates(answers)
        pool = list(challenges(seed, length))
        total = extra + int(stress)
        for i in range(total + 1):
            yield Decision(plans[0] if plans else None, len(plans), tuple(asked))
            if i == total or not plans:
                continue
            if i == extra:
                pool = list(challenges(seed + 98401, 33))
            probe = separating_probe(plans, pool) if active and len(plans) > 1 else pool[0]
            pool.remove(probe)
            asked.append(probe)
            observed = _observe(ask, probe)
            plans = [p for p in plans if p.run(probe) == observed]
        if challenge:
            # Search for a disagreement privately. Only the final distinguishing
            # input, if found, consumes an additional external query.
            for other in plans[1:17]:
                difference = counterexample(plans[0], other.run, seed=seed, limit=96)
                if difference:
                    asked.append(difference.probe)
                    observed = _observe(ask, difference.probe)
                    plans = [p for p in plans if p.run(difference.probe) == observed]
                    break
            yield Decision(plans[0] if plans else None, len(plans), tuple(asked))
