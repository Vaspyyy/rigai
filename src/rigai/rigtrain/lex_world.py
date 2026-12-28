"""Private, procedurally generated families of related two-input ledger rules."""

from __future__ import annotations

import random
from functools import lru_cache

from . import bank_products as products

FAMILIES = 4
LEVELS = 3
# The reference generator has its own argument grammar and substitution.
# It never reads the learned lexicon, search traces or exam outcomes.
ARGS = tuple(
    (op, l, r) for op in products.ARITHMETIC for l, r in (("s", "x"), ("x", "s"), ("s", "s"), ("x", "x"))
)


def _compose(tree, a, b):
    if isinstance(tree, tuple):
        op, left, right = tree
        return op, _compose(left, a, b), _compose(right, a, b)
    return a if tree == "s" else b


def _inputs(rng):
    # Avoid an argument that is constant zero, or an identity min/max.
    def arg():
        while True:
            op, a, b = rng.choice(ARGS)
            if a != b or op in ("add", "mul"):
                return op, a, b

    return arg(), arg()


@lru_cache(maxsize=32)
def market(seed, level):
    """Draw recurring, hidden accounting conventions before the student exists."""
    if not 1 <= level <= LEVELS:
        raise ValueError("Invalid market level")
    rng = random.Random((seed << 4) + level)
    parents = market(seed, level - 1) if level > 1 else tuple((op, "s", "x") for op in products.ARITHMETIC)
    laws = []
    seen = set(products._simple())
    for _ in range(500):
        parent = parents[len(laws)] if level > 1 else rng.choice(parents)
        law = _compose(parent, *_inputs(rng))
        if products.signature(law) in seen or not products._interesting(law):
            continue
        # Reject near-constant conventions that have too few distinct audit variants.
        if len({products._compute(law, x, y) for x, y in zip(products.GRID, reversed(products.GRID))}) < 5:
            continue
        seen.add(products.signature(law))
        laws.append(law)
        if len(laws) == FAMILIES:
            return tuple(laws)
    raise RuntimeError("Insufficient independent accounting conventions")


def exercises(world, level, seed):
    """Disguise each shared calculation with different final adjustments."""
    rng = random.Random(seed)
    tasks = []
    seen = set()
    for law in market(world, level):
        options = [(op, law, t) for op in ("sub", "add", "xor") for t in (*ARGS, "x", "s")]
        rng.shuffle(options)
        count = 0
        for expr in options:
            key = products.signature(expr)
            if key in seen or key in products._simple() or int(key, 16) % 4 != 0:
                continue
            if key == products.signature(law) or not products._interesting(expr):
                continue
            seen.add(key)
            tasks.append(products.Product(expr))
            count += 1
            if count == 3:
                break
    rng.shuffle(tasks)
    return tasks


def exam(world, level, seed, role, count, exclude=()):
    if role not in ("gate", "confirm", "audit") or not 1 <= count <= 128:
        raise ValueError("Invalid language exam")
    rng = random.Random(seed)
    seen = set(exclude) | set(products._simple())
    laws = market(world, level)
    for _ in range(200 * count):
        expr = _compose(rng.choice(laws), *_inputs(rng))
        key = products.signature(expr)
        if key in seen or int(key, 16) % 4 != products.ROLES.index(role) or not products._interesting(expr):
            continue
        seen.add(key)
        yield products.Product(
            expr,
            rng.choice(("i", "b", "spread")),
            rng.randint(2, 9),
            rng.choice(("xor", "sub", "mul", "add")),
            rng.choice((0, 0, 3, 7)),
            rng.choice((None, None, 1, -2)),
        )
        count -= 1
        if not count:
            return
    raise RuntimeError("Exhausted independent ledger challenges")
