"""Page verified balance updates into a bounded working set using public transactions."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import lru_cache

from . import bank_guard, bank_search, state_evidence, state_search
from .induction import _observe
from .packed_search import STRIDE, WORD, Lanes
from .state_ir import evaluate

# This filter can only recommend terms. The full solver and its own history
# checks still have to accept a program before it can leave the bank.
SAMPLE = 8


@lru_cache(maxsize=1)
def _bits():
    return {expr: 1 << i for i, expr in enumerate(bank_search.vocabulary())}


def encode(skills):
    bits = _bits()
    mask = 0
    for expr in skills:
        if expr not in bits or mask & bits[expr]:
            raise ValueError("Invalid archive entry")
        mask |= bits[expr]
    return mask.to_bytes((len(bits) + 7) // 8, "big").hex()


def decode(raw):
    if not isinstance(raw, str) or len(raw) != 2 * ((len(_bits()) + 7) // 8):
        raise ValueError("Invalid skill archive")
    mask = int(raw, 16)
    rules = tuple(expr for expr, bit in _bits().items() if mask & bit)
    if encode(rules) != raw:
        raise ValueError("Noncanonical skill archive")
    return rules


@dataclass(frozen=True)
class Notebook:
    desk: tuple
    archive: tuple = ()

    def __post_init__(self):
        if bank_search.decode(self.desk) != self.desk:
            raise ValueError("Invalid working set")
        if self.archive and (len(self.desk) != bank_search.CAPACITY or set(self.desk) & set(self.archive)):
            raise ValueError("Archive overlaps the desk or has empty working slots")
        if decode(encode(self.archive)) != self.archive:
            raise ValueError("Unordered archive")

    @property
    def known(self):
        return self.desk + self.archive

    @property
    def data(self):
        return {"skills": self.desk, "archive": encode(self.archive)}

    @classmethod
    def load(cls, active):
        return cls(
            bank_search.decode(active["skills"]), decode(active["archive"]) if "archive" in active else ()
        )


def _partitions(samples, streams):
    value = state_search._deposit(samples, {"expressions": 0})
    if value is None:
        return
    events = [
        [(a, b, evaluate(value, {"a": a, "b": b}), y) for (a, b), y in zip(rows, ys, strict=True)]
        for rows, ys in streams
    ]
    candidates = []
    for addr, mod in state_search._addresses():
        groups = state_search._groups(events, addr, mod)
        if groups and (facts := state_evidence.witnesses(groups)):
            score = sum(x == y for g in groups for _, _, x, y in g[1:])
            candidates.append((score, facts))
    for _, facts in sorted(candidates, key=lambda row: row[0])[: bank_search.MAX_JOINS]:
        yield facts


def _supports(facts, notebook):
    """Shortlist individual skills AND complementary pairs, including products.

    Only eight public examples are used. No candidate expression is returned.
    No truncation of the multiplication operands in this preliminary filter.
    """
    sample = facts[:SAMPLE]
    lanes = Lanes(len(sample))
    old, new, target = (lanes.pack(column) for column in zip(*sample, strict=True))
    values = {"s": old, "x": new, 0: 0}

    def compute(expr):
        if expr not in values:
            op, left, right = expr
            values[expr] = lanes.ops[op](compute(left), compute(right))
        return values[expr]

    terms = ("s", "x", 0, *(e for e in state_search._updates() if bank_search.size(e) == 1))
    candidates = [(compute(t), None) for t in terms]
    candidates.extend((compute(e), e) for e in notebook.known)
    supported = set()
    # Group equal outputs. For all but min/max and multiplication, one
    # inverse lookup per operand finds the possible partners.
    by_value = {}
    for v, e in candidates:
        by_value.setdefault(v, []).append(e)
    coords = lanes.unpack(target)
    shift = STRIDE * max(range(len(coords)), key=coords.__getitem__)
    want = (target >> shift) & WORD
    factors = {v: (v >> shift) & WORD for v in by_value}
    for left, exprs in by_value.items():
        partners = {lanes.sub(target, left), lanes.sub(left, target), lanes.add(target, left), target ^ left}
        smaller = lanes.ge(target, left) == lanes.guard
        larger = lanes.ge(left, target) == lanes.guard
        a = factors[left]
        for right, b in factors.items():
            if (
                smaller
                and lanes.maximum(left, right) == target
                or larger
                and lanes.minimum(left, right) == target
                or a * b & WORD == want
                and lanes.mul(left, right) == target
            ):
                partners.add(right)
        if not by_value.keys().isdisjoint(partners):
            supported.update(exprs)
    supported.discard(None)
    return supported


def select(notebook, partitions):
    """Protect already plausible rules. Fill the remaining seats in desk order."""
    priority = {}
    for facts in partitions:
        supported = _supports(facts, notebook)
        for e in notebook.known:
            if e in supported:
                priority.setdefault(e, None)
    wanted = set(tuple(priority)[: bank_search.CAPACITY])
    for e in notebook.desk:
        if len(wanted) == bank_search.CAPACITY:
            break
        wanted.add(e)
    return tuple(e for e in notebook.known if e in wanted)


def _prefix(observe):
    # Reproduce the fixed public prefix of RigState. The subsequent search
    # consumes these replies from the shared cache, in exactly this order.
    rng = random.Random(713)
    samples = {}
    for pair in (
        *state_search.WITNESS,
        *state_search.CROSS_CHECK,
        *(
            (rng.randint(state_search.MIN, state_search.MAX), rng.randint(state_search.MIN, state_search.MAX))
            for _ in range(9)
        ),
    ):
        y = observe((pair,))
        if len(y) != 1:
            return ()
        samples[pair] = y[0]
    streams = []
    for rows in state_search._experiments(rng):
        y = observe(rows)
        if len(y) != len(rows) or (rows[0] in samples and samples[rows[0]] != y[0]):
            return ()
        streams.append((rows, y))
    return tuple(_partitions(samples, streams))


def solve(ask, rigc, *, notebook, budget=bank_search.TRIALS, question_budget=bank_search.QUESTIONS):
    """One full search. The memory filter adds computation, never more questions."""
    if not notebook.archive or (
        question_budget is not None
        and (type(question_budget) is not int or question_budget < bank_search.QUESTIONS)
    ):
        return bank_guard.solve(
            ask, rigc, skills=notebook.desk, budget=budget, question_budget=question_budget
        )
    if type(budget) is not int or not 1 <= budget <= 500000:
        raise ValueError("Invalid memory search budget")
    seen = {}

    def observe(rows):
        if rows not in seen:
            seen[rows] = _observe(ask, rows)
        return seen[rows]

    partitions = _prefix(observe)
    selected = select(notebook, partitions)
    result = bank_guard.solve(observe, rigc, skills=selected, budget=budget, question_budget=question_budget)
    if result.questions != len(seen):
        raise RuntimeError("The public question prefix changed")
    trace = {
        "route": "recall",
        "transitions": 0,
        "partitions": len(partitions),
        "working": len(selected),
        "restored": [s for s in selected if s in notebook.archive],
    }
    return replace(result, attempts=(trace, *result.attempts))
