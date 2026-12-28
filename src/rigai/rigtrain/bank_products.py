"""Private bank teachers. No account IDs, formulas or split labels go to search."""

from __future__ import annotations

import itertools
import operator
import random
from dataclasses import dataclass
from functools import lru_cache, reduce

from . import state_search
from .pipeline import MAX, MIN
from .verified_library import checks, digest

ARITHMETIC = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "min": min,
    "max": max,
    "xor": operator.xor,
}
GRID = (MIN, MAX, -65539, -7, -1, 0, 1, 4, 97, 2**40 + 3)
ROLES = ("practice", "gate", "confirm", "audit")


def _apply(op, a, b):
    # Independent signed reference, including overflows inside a formula.
    return (ARITHMETIC[op](a, b) + 2**63) % 2**64 - 2**63


def _compute(expr, s, x):
    if not isinstance(expr, tuple):
        return s if expr == "s" else x if expr == "x" else 0
    op, left, right = expr
    return _apply(op, _compute(left, s, x), _compute(right, s, x))


@lru_cache(maxsize=4096)
def signature(expr):
    return digest([_compute(expr, s, x) for s, x in itertools.product(GRID, repeat=2)])


@lru_cache(maxsize=1)
def _simple():
    return {signature(e) for e in ("s", "x", 0, *state_search._updates())}


def _interesting(expr):
    return any(_compute(expr, 7, x) != _compute(expr, -3, x) for x in GRID) and any(
        _compute(expr, x, 7) != _compute(expr, x, -3) for x in GRID
    )


@dataclass(frozen=True)
class Product:
    update: tuple
    account: str = "a"
    modulus: int = 0
    deposit: str = "b"
    window: int = 0
    reset: int | None = None

    def answer(self, rows):
        ledger = {}
        out = []
        for i, (a, b) in enumerate(rows):
            key = {"a": a, "b": b, "i": i, "spread": _apply("sub", a, b)}[self.account]
            if self.modulus:
                key %= self.modulus
            if self.reset is not None and b < self.reset:
                ledger.pop(key, None)
            x = b if self.deposit == "b" else _apply(self.deposit, a, b)
            history = ledger.setdefault(key, [])
            history.append(x)
            if self.window:
                y = reduce(lambda s, t: _compute(self.update, s, t), history[-self.window :])
            else:
                y = x if len(history) == 1 else _compute(self.update, history[-2], x)
                history[-1] = y
            out.append(y)
        return tuple(out)


def private_probes(seed):
    rng = random.Random(seed)
    series = tuple(rng.choice(GRID) for _ in range(117))
    return (
        *checks(seed),
        tuple((7, x) for x in series),
        tuple((x, 1) for x in series),
        tuple((_apply("add", x, 11), x) for x in series),
        tuple((rng.randint(MIN, MAX), rng.randint(-10, 10)) for _ in range(193)),
    )


def _adjustment(rng):
    # A credit or charge applied to either the old or the incoming amount.
    base = rng.choice(("s", "x"))
    factor = rng.choice((("s", "x"), ("x", "s"), ("s", "s"), ("x", "x")))
    amount = (rng.choice(tuple(ARITHMETIC)), *factor)
    operation = rng.choice(tuple(ARITHMETIC)) if rng.randrange(5) == 0 else rng.choice(("add", "sub"))
    return (operation, base, amount)


def _exam(rng, distant):
    # Independently draw two registers and combine them. The distant panel
    # changes the distribution of the inner and outer operations as well.
    def register():
        ops = tuple(ARITHMETIC)
        old, new = rng.choice((("s", "x"), ("x", "s")))
        acc = (rng.choice(ops), old, rng.choice((old, new, new)))
        op = rng.choice(ops if distant else ("add", "sub"))
        return (op, rng.choice((new, old)), acc)

    left = register()
    right = register() if rng.randrange(3) == 0 else (rng.choice(tuple(ARITHMETIC)), "s", "x")
    return (rng.choice(tuple(ARITHMETIC)), left, right)


def products(seed, role, count, *, distant=False, exclude=(), learned=()):
    """Split by behavior of the complete update, before varying any account rules."""
    rng = random.Random(seed)
    seen = set(exclude)
    index = ROLES.index(role)
    if learned and role != "practice":
        raise ValueError("An exam cannot depend on the practiced policy")
    known = {signature(e) for e in learned}
    if not 1 <= count <= 256:
        raise ValueError("Expected 1 to 256 problems")
    for _ in range(1000 * count):
        if role == "practice":
            left = _adjustment(rng)
            if signature(left) in known:
                continue
            # Reuse an earlier discovery to invent more difficult products.
            right = (
                rng.choice(learned)
                if learned and rng.randrange(2)
                else (rng.choice(tuple(ARITHMETIC)), "s", "x")
            )
            expr = (rng.choice(tuple(ARITHMETIC)), left, right)
        else:
            expr = _exam(rng, distant)
        key = signature(expr)
        if int(key, 16) % len(ROLES) != index or key in seen or key in _simple() or not _interesting(expr):
            continue
        if role == "practice":
            if signature(left) not in _simple() or not _interesting(left):
                continue
            product = Product(expr)
        else:
            account = rng.choice(("b", "i", "spread"))
            modulus = rng.randint(2, 9) if account != "b" or rng.randrange(2) else 0
            product = Product(
                expr,
                account,
                modulus,
                rng.choice(("add", "sub", "xor", "mul")),
                rng.choice((0, 0, 3, 5, 8)),
                rng.choice((None, None, None, -2, 1)),
            )
        seen.add(key)
        yield product
        count -= 1
        if not count:
            return
    raise RuntimeError("Cannot produce enough distinct bank products")
