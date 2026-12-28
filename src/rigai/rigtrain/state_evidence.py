"""Necessary constraints on the first two transactions in each account.

The search owns the grammar and the budget. This module sees only public
observations and the candidate expressions, never a teacher or an exam.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from .pipeline import wrap
from .state_ir import LIMIT, evaluate


def witnesses(groups):
    # A reset always yields the current deposit. Any other output proves
    # this event was retained. A one-column threshold that retains those
    # events also retains every row inside their coordinate-wise bounds.
    retained = [row for group in groups for row in group[1:] if row[2] != row[3]]
    if not retained:
        return ()
    bounds = [(min(r[i] for r in retained), max(r[i] for r in retained)) for i in (0, 1)]
    facts = {}
    for group in groups:
        row = group[1]
        if all(lo <= row[i] <= hi for i, (lo, hi) in enumerate(bounds)):
            facts[group[0][2], row[2], row[3]] = None
    return tuple(facts)


def possible_rank(groups):
    # Even without knowing the reset law, a sorted read must return a
    # deposit in the largest possible history of this cell.
    for group in groups:
        for i, (_, _, x, y) in enumerate(group):
            if x != y and all(row[2] != y for row in group[max(0, i - LIMIT + 1) : i]):
                return False
    return True


def third_writes(groups, step):
    # At the third transaction only a two-write history could have
    # expired. Test both a running balance and that two-write window.
    for group in groups:
        if len(group) < 3:
            continue
        _, _, x, y = group[2]
        if y != x and step(group[1][3], x) != y and step(group[1][2], x) != y:
            return False
    return True


@lru_cache(maxsize=1)
def _split(updates):
    """Factor two-operation expressions into an inner term and an outer operation."""
    singles = []
    terms = {}
    roots = defaultdict(dict)
    residual = []
    for expr in updates:
        op, a, b = expr
        if not isinstance(a, tuple) and not isinstance(b, tuple):
            singles.append(expr)
            continue
        if op == "mul":
            # A product can wrap or have multiple preimages. Keep these
            # candidates for ordinary, individually charged forward checks.
            residual.append(expr)
            continue
        left = isinstance(a, tuple)
        inner, leaf = (a, b) if left else (b, a)
        terms[inner] = None
        roots[op, leaf, left if op == "sub" else False][inner] = expr
    return tuple(singles), tuple(terms), roots, tuple(residual)


def _needed(op, leaf, left, y):
    """Necessary inner value. None is an unconstrained min/max tie."""
    if op == "add":
        return wrap(y - leaf)
    if op == "sub":
        return wrap(y + leaf if left else leaf - y)
    if op == "xor":
        return y ^ leaf
    if op in ("min", "max"):
        return None if y == leaf else y
    raise ValueError("Invalid outer operation")


def explore(updates, facts, charge):
    """Join one-operation signatures to observed results. Verify every survivor.

    Limit the index size, never the number of examples used to validate a rule.
    Charge each inner expression and each root lookup to the same trial budget
    as an ordinary candidate. Screening a returned candidate is charged by the caller.
    """
    single, terms, roots, residual = _split(updates)
    yield from single
    sample = facts[:16]
    index = defaultdict(set)
    for term in terms:
        charge("index_terms")
        for i, (s, x, _) in enumerate(sample):
            index[i, evaluate(term, {"s": s, "x": x})].add(term)
    for (op, name, left), choices in roots.items():
        charge("root_queries")
        possible = set(choices)
        for i, (s, x, y) in enumerate(sample):
            leaf = {"s": s, "x": x, 0: 0}[name]
            if (op == "min" and y > leaf) or (op == "max" and y < leaf):
                possible.clear()
                break
            value = _needed(op, leaf, left, y)
            if value is not None:
                possible.intersection_update(index.get((i, value), ()))
                if not possible:
                    break
        for term, expr in choices.items():
            if term in possible:
                yield expr
    yield from residual
