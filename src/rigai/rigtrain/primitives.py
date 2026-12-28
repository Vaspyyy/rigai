"""Learn reusable arithmetic trees from verified traces. A hole can take any input.

Trees are data, never Python source. A learned primitive is inlined into the
existing checked stream IR; it cannot change the emitter or verifier.
"""

from __future__ import annotations

import itertools
from collections import Counter
from functools import cache, lru_cache

from .packed_search import Lanes
from .relational import OPS, Program

SLOTS = ("a", "b", "prev")
MAX_PRIMITIVES = 96
MAX_OPS = 4


def _node(op, left, right):
    if op != "sub" and repr(left) > repr(right):
        left, right = right, left
    return (op, left, right)


def decode(tree, depth=0):
    """Parse a JSON primitive. Leaves are independent typed argument slots."""
    if tree is None and depth:
        return None
    if (
        depth >= MAX_OPS
        or type(tree) is not list
        or len(tree) != 3
        or type(tree[0]) is not str
        or tree[0] not in OPS
    ):
        raise ValueError("Invalid primitive")
    op, x, y = tree
    result = _node(op, decode(x, depth + 1), decode(y, depth + 1))
    if depth == 0 and not 2 <= size(result) <= MAX_OPS:
        raise ValueError("Invalid primitive size")
    return result


def size(tree):
    return 0 if tree is None else 1 + size(tree[1]) + size(tree[2])


def mine(plan):
    """All rooted fragments, allowing cuts even inside a previously learned operation."""
    if not isinstance(plan, Program) or plan.order is not None or plan.keep is not None:
        return set()
    fragments = set()

    def visit(expr):
        if not isinstance(expr, tuple) or expr[0] not in OPS:
            return {None}
        left, right = visit(expr[1]), visit(expr[2])
        shapes = {None}
        for a, b in itertools.product(left, right):
            tree = _node(expr[0], a, b)
            n = size(tree)
            if n <= MAX_OPS:
                shapes.add(tree)
                if n > 1:
                    fragments.add(tree)
        return shapes

    visit(plan.value)
    return fragments


def propose(current, solutions, *, limit=MAX_PRIMITIVES):
    """Prefer recurring small fragments. Retain the incumbent when support is tied."""
    votes = Counter()
    for solution in solutions:
        votes.update(mine(solution))
    votes.update(current)
    return tuple(sorted(votes, key=lambda p: (-votes[p], size(p), p not in current, repr(p)))[:limit])


@lru_cache(maxsize=12)
def _expand(operations):
    # Compile a DAG once per policy. Common subtrees across learned operators
    # share instructions. There is no persistent cache of task answers.
    expressions = list(SLOTS)
    instructions = []

    @cache
    def emit(tree):
        if tree is None:
            return range(len(SLOTS))
        op, x, y = tree
        left, right = emit(x), emit(y)
        results = []
        for i, j in itertools.product(left, right):
            if x == y and op != "sub" and j < i:
                continue
            results.append(len(expressions))
            expressions.append((op, expressions[i], expressions[j]))
            instructions.append((op, i, j))
        return results

    # Allow a learned subtree on either side of an arbitrary new root.
    for op in OPS:
        emit((op, None, None))
    for tree in operations:
        emit(tree)
    emit.cache_clear()
    return tuple(expressions), tuple(instructions)


def match(operations, examples):
    """Fit a transition from (a, b, last result) to the observed next result."""
    samples = {}
    for rows, ys in examples.items():
        if len(ys) != len(rows):
            return None, 0
        prev = 0
        for (a, b), out in zip(rows, ys, strict=True):
            if samples.setdefault((a, b, prev), out) != out:
                return None, 0
            prev = out
    if not samples:
        return None, 0
    lanes = Lanes(len(samples))
    target = lanes.pack(samples.values())
    expressions, instructions = _expand(operations)
    vectors = [lanes.pack(column) for column in zip(*samples)]
    pool = dict(zip(vectors, SLOTS))
    if target in pool:
        return Program(pool[target]), len(vectors)
    for op, left, right in instructions:
        v = lanes.ops[op](vectors[left], vectors[right])
        expr = expressions[len(vectors)]
        if v == target:
            return Program(expr), len(vectors)
        vectors.append(v)
        pool.setdefault(v, expr)
    if root := lanes.join(pool, target):
        return Program(root), len(vectors)
    return None, len(vectors)
