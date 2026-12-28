"""Bounded best-first synthesis and distinguishing examples for stream pipelines."""

from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass

from .behavior import GATES, VALUES, Probe
from .pipeline import DEPTH, MAX, MIN, OPS, Pipeline

STOP = "end"
VOCABS = (GATES, VALUES) + ((STOP, *OPS),) * DEPTH


def rank(logits, *, macros=(), limit=128):
    """Lazy k-best Cartesian products. Every arm has full access to depth four.

    A macro freezes one contiguous subsequence, creating another frontier in
    the same heap. Reward saved decisions, and count a fully expanded program
    at most once regardless of how many derivations produced it.
    """
    if limit < 1 or len(logits) != len(VOCABS):
        raise ValueError("Invalid search limits or scores")
    choices = []
    for scores, vocab in zip(logits, VOCABS, strict=True):
        if len(scores) != len(vocab) or not all(math.isfinite(x) for x in scores):
            raise ValueError("Invalid logits")
        choices.append(dict(zip(vocab, scores, strict=True)))
    frontier = []
    serial = itertools.count()

    def push(dims, ranks, bonus):
        score = sum(dims[i][j][0] for i, j in enumerate(ranks)) + bonus
        heapq.heappush(frontier, (-score, next(serial), dims, ranks, bonus))

    for size in range(DEPTH + 1):
        for macro in ((), *macros):
            if macro and (not 2 <= len(macro) <= DEPTH or any(op not in OPS for op in macro)):
                raise ValueError("Invalid macro")
            for start in range(size - len(macro) + 1 if macro else 1):
                dims = []
                for idx, scores in enumerate(choices):
                    pos = idx - 2
                    if pos < 0:
                        allowed = scores
                    elif pos >= size:
                        allowed = (STOP,)
                    elif start <= pos < start + len(macro):
                        allowed = (macro[pos - start],)
                    else:
                        allowed = OPS
                    dims.append(sorted(((scores[x], x) for x in allowed), reverse=True))
                push(dims, (0,) * len(dims), 2.0 * max(0, len(macro) - 1))
    seen = set()
    while frontier and len(seen) < limit:
        _, _, dims, ranks, bonus = heapq.heappop(frontier)
        g, v, *ops = (d[r][1] for d, r in zip(dims, ranks, strict=True))
        plan = Pipeline(g, v, tuple(x for x in ops if x != STOP))
        if plan not in seen:
            seen.add(plan)
            yield plan
        # Unique parent by decrementing the first positive coordinate.
        for i, j in enumerate(ranks):
            if j + 1 < len(dims[i]):
                push(dims, ranks[:i] + (j + 1,) + ranks[i + 1 :], bonus)
            if j:
                break


def probes(seed, count=16):
    rng = random.Random(seed)
    values = (-5, -2, -1, 0, 0, 1, 2, 7)
    result = []
    while len(result) < count:
        pairs = tuple((rng.choice(values), rng.choice(values)) for _ in range(4))
        if pairs not in result:
            result.append(pairs)
    return tuple(result)


def _observe(ask, probe):
    response = tuple(ask(probe))
    if len(response) > len(probe) or any(type(x) is not int or not MIN <= x <= MAX for x in response):
        raise ValueError("Expected packed signed 64-bit results")
    return response


@dataclass(frozen=True)
class Decision:
    plan: Pipeline | None
    remaining: int
    questions: tuple[Probe, ...]


def solve(candidates, ask, *, budget=2, pool=None, active=True):
    """Only ask for selected public examples. Never inspect a hidden verifier."""
    alive = list(dict.fromkeys(candidates))
    available = list(probes(47) if pool is None else pool)
    if not 0 <= budget <= len(available) or len(available) != len(set(available)):
        raise ValueError("Expected enough distinct probes")
    asked = []
    for step in range(budget + 1):
        yield Decision(alive[0] if alive else None, len(alive), tuple(asked))
        if step == budget or not alive:
            continue

        # Focus on competing leaders to cap probe generation cost. Evaluate
        # the chosen example against *every* survivor, including the tail.
        def merit(rows, plans=alive[:16]):
            votes = Counter()
            for rank_, p in enumerate(plans):
                votes[p.run(rows)] += 1 / math.sqrt(rank_ + 1)
            return sum(x * x for x in votes.values())

        probe = min(available, key=merit) if active and len(alive) > 1 else available[0]
        available.remove(probe)
        asked.append(probe)
        output = _observe(ask, probe)
        alive = [p for p in alive if p.run(probe) == output]


@dataclass(frozen=True)
class Failure:
    probe: Probe
    expected: tuple[int, ...]
    observed: tuple[int, ...]
    calls: int


def counterexample(plan, ask, *, seed=0, limit=64):
    """Find and shrink a behavioral mismatch against a training teacher.

    The teacher-call cap includes every shrink attempt. No audit data enters
    this routine. Return None if the budget cannot refute the candidate.
    """
    if limit <= 0:
        raise ValueError("Invalid counterexample budget")
    rng = random.Random(seed)
    seen = set()

    def check(rows):
        if rows in seen or len(seen) >= limit:
            return None
        seen.add(rows)
        expected = _observe(ask, rows)
        observed = plan.run(rows)
        if expected != observed:
            return Failure(rows, expected, observed, len(seen))
        return None

    for i in range(limit):
        if i == 0:
            rows = ((1, 0), (-2, 3), (0, -5), (4, 7), (-1, -1), (0, 0), (7, -2))
        elif i == 1:
            rows = ((MIN, MAX), (MAX, 1), (-1, 0), (0, 0), (MIN, MIN), (1, -1))
        else:
            alphabet = (-19, -3, -1, 0, 1, 4, 12, MAX, MIN)
            rows = tuple((rng.choice(alphabet), rng.choice(alphabet)) for _ in range(rng.randint(1, 18)))
        bad = check(rows)
        if bad:
            break
    else:
        return None
    while len(seen) < limit:
        current = bad.probe
        for j in range(len(current)):
            smaller = check(current[:j] + current[j + 1 :])
            if smaller:
                bad = smaller
                break
        else:
            break
    for j in range(len(bad.probe)):
        for col in (0, 1):
            for value in (0, 1, -1):
                rows = list(bad.probe)
                a, b = rows[j]
                if abs(value) >= abs(rows[j][col]):
                    continue
                rows[j] = (value, b) if col == 0 else (a, value)
                smaller = check(tuple(rows))
                if smaller:
                    bad = smaller
                    break
    return Failure(bad.probe, bad.expected, bad.observed, len(seen))


@dataclass(frozen=True)
class SearchResult:
    plan: Pipeline | None
    depth: int | None
    evaluated: int
    merged: int


def from_examples(examples, *, max_depth=4, roots=None):
    """Shortest fitting program in the bounded grammar, independent of the model.

    All stages preserve length. Reject impossible filters before enumerating
    expressions. Prefixes with identical output vectors on *all supplied*
    examples have identical continuations on those examples. Keep one such
    prefix, never assume equivalence on any unobserved input.
    """
    from .pipeline import apply_stage, select

    if not 0 <= max_depth <= DEPTH or not examples:
        raise ValueError("Provide examples and a valid depth")
    rows = list(examples.items())
    goal = tuple(_observe(examples.__getitem__, r) for r, _ in rows)
    lengths = tuple(map(len, goal))
    states = {}
    evaluated = merged = 0
    for gate in GATES:
        if tuple(len(select(gate, "a", r)) for r, _ in rows) != lengths:
            continue
        for value in VALUES:
            if roots is not None and (gate, value) not in roots:
                continue
            signature = tuple(select(gate, value, r) for r, _ in rows)
            evaluated += 1
            if signature == goal:
                return SearchResult(Pipeline(gate, value), 0, evaluated, merged)
            if signature in states:
                merged += 1
            else:
                states[signature] = Pipeline(gate, value)
    visited = set(states)
    for depth in range(1, max_depth + 1):
        next_states = {}
        for signature, program in states.items():
            for op in OPS:
                evaluated += 1
                output = tuple(apply_stage(op, seq) for seq in signature)
                if output == goal:
                    winner = Pipeline(program.gate, program.value, program.steps + (op,))
                    return SearchResult(winner, depth, evaluated, merged)
                if depth == max_depth:
                    continue
                if output in visited:
                    merged += 1
                    continue
                visited.add(output)
                next_states[output] = Pipeline(program.gate, program.value, program.steps + (op,))
        states = next_states
    return SearchResult(None, None, evaluated, merged)
