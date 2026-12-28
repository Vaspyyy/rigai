"""Checked IR for row expressions, reductions and inferred write positions.

A relation is an arbitrary truth table on the comparison outcomes of two
rows. The same 27 bits can drive a reduction, a filter, or an output offset.
No operation name or source text from a teacher is part of this IR.
"""

from __future__ import annotations

import itertools
import operator
import re
from dataclasses import dataclass
from functools import lru_cache

from .behavior import HEADER
from .pipeline import MAX, MIN, wrap

FIELDS = ("i", "a", "b")
STATES = tuple(itertools.product((-1, 0, 1), repeat=3))
ALL = (1 << len(STATES)) - 1
OPS = {
    "min": min,
    "max": max,
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "xor": operator.xor,
}
IDENTITY = {"add": 0, "xor": 0, "min": MAX, "max": MIN}
CMP = {name: getattr(operator, name) for name in ("eq", "ne", "lt", "gt", "le", "ge")}


def state(left, right):
    """Index by sign of j-i, a[j]-a[i], b[j]-b[i], without overflow."""
    value = 0
    for x, y in zip(left, right, strict=True):
        value = value * 3 + 1 + (x > y) - (x < y)
    return value


@lru_cache(maxsize=1)
def _triples():
    # Three ordered row indices suffice. Each column independently has
    # thirteen possible weak orderings, represented by coordinates in 0..2.
    patterns = set()
    for a, b in itertools.product(itertools.product(range(3), repeat=3), repeat=2):
        rows = list(zip(range(3), a, b))
        patterns.add(tuple(state(rows[i], rows[j]) for i, j in ((0, 1), (1, 2), (2, 0))))
    return tuple(patterns)


@lru_cache(maxsize=8192)
def strict_order(mask):
    """Exact for this relational domain. Exclude self, incomparability and all 3-cycles."""
    if mask & (1 << 13):
        return False
    for k in range(9):
        if (mask >> k & 1) == (mask >> (26 - k) & 1):
            return False
    for x, y, z in _triples():
        if (mask >> x & 1) == (mask >> y & 1) == (mask >> z & 1):
            return False
    return True


def _mask(mask):
    if type(mask) is not int or not 0 <= mask <= ALL:
        raise ValueError("Invalid relation")


CARRY = ("prev", "pa", "pb")


ANCHOR = ("outer_a", "outer_b")


def _check(expr, *, local=False, history=False, inner=False, depth=0):
    if depth > 12:
        raise ValueError("Expression too deep")
    if type(expr) is int and MIN <= expr <= MAX:
        return
    if type(expr) is str and (
        expr in (*FIELDS, "n") or history and expr in CARRY or inner and expr in ANCHOR
    ):
        return
    if type(expr) is tuple:
        if len(expr) == 4 and expr[0] == "fold" and not local and expr[1] in IDENTITY:
            _mask(expr[2])
            _check(expr[3], local=True, inner=True, depth=depth + 1)
            return
        if len(expr) == 3 and expr[0] in OPS:
            for child in expr[1:]:
                _check(child, local=local, history=history, inner=inner, depth=depth + 1)
            return
    raise ValueError("Invalid integer expression")


def evaluate(expr, rows, i, history=(), outer=()):
    if type(expr) is int:
        return expr
    if type(expr) is str:
        if expr in ANCHOR:
            return outer[1 + ANCHOR.index(expr)]
        if expr in CARRY:
            return history[CARRY.index(expr)]
        return len(rows) if expr == "n" else rows[i][FIELDS.index(expr)]
    if expr[0] == "fold":
        _, op, mask, term = expr
        value = IDENTITY[op]
        for j, other in enumerate(rows):
            if mask >> state(other, rows[i]) & 1:
                value = wrap(OPS[op](value, evaluate(term, rows, j, outer=rows[i])))
        return value
    op, x, y = expr
    return wrap(OPS[op](evaluate(x, rows, i, history, outer), evaluate(y, rows, i, history, outer)))


@dataclass(frozen=True)
class Program:
    value: int | str | tuple
    keep: tuple | None = None
    order: int | None = None

    def __post_init__(self):
        _check(self.value, history=self.keep is None and self.order is None)
        if self.keep is not None:
            if type(self.keep) is not tuple or len(self.keep) != 3 or self.keep[0] not in CMP:
                raise ValueError("Invalid comparison")
            for x in self.keep[1:]:
                _check(x, local=self.order is not None)
        if self.order is not None:
            _mask(self.order)
            if not strict_order(self.order):
                raise ValueError("Write ranks require a strict total order")

    @property
    def key(self):
        return (self.value, self.keep, self.order)

    def folds(self):
        def walk(expr):
            if isinstance(expr, tuple):
                if expr[0] == "fold":
                    yield expr
                else:
                    for part in expr[1:]:
                        yield from walk(part)

        yield from walk(self.value)
        yield from walk(self.keep)

    def relations(self):
        if self.order is not None:
            yield self.order
        for fold in self.folds():
            yield fold[2]

    def run(self, pairs):
        rows = [(i, a, b) for i, (a, b) in enumerate(pairs)]
        indices = range(len(rows))
        if self.keep:
            cmp, x, y = self.keep
            indices = [i for i in indices if CMP[cmp](evaluate(x, rows, i), evaluate(y, rows, i))]
        if self.order is not None:

            def rank(i):
                return sum(self.order >> state(rows[j], rows[i]) & 1 for j in indices)

            indices = sorted(indices, key=rank)
        out = []
        history = (0, 0, 0)
        for i in indices:
            v = evaluate(self.value, rows, i, history)
            out.append(v)
            history = (v, *pairs[i])
        return tuple(out)

    def source(self, names=("a", "b")):
        if names not in (("a", "b"), ("x", "y"), ("left", "right")):
            raise ValueError("Unsupported argument layout")
        code = _Emitter().render(self)
        return re.sub(r"%([ab])\b", lambda m: "%" + names[m[1] == "b"], code)


class _Emitter:
    """Only counted loops and checked expressions. Inputs and dst never alias."""

    def __init__(self):
        self.lines = []
        self.loops = 0

    def let(self, rhs, ty="i64"):
        name = f"%v{len(self.lines)}"
        self.lines.append(f"  {name}: {ty} = {rhs}")
        return name

    def row(self, index):
        fields = {"i": index, "n": "%n"}
        for col in ("a", "b"):
            p = self.let(f"elem_ptr.i64 %{col}, {index}", "ptr")
            fields[col] = self.let(f"load.i64 {p}")
        return fields

    def expr(self, expr, row):
        if type(expr) is int:
            return f"{expr}:i64"
        if type(expr) is str:
            return row[expr]
        if expr[0] == "fold":
            return self.fold(row, *expr[1:])
        op, x, y = expr
        lhs = self.expr(x, row)
        rhs = self.expr(y, row)
        return self.let(f"{op}.i64 {lhs}, {rhs}", "bool" if op in CMP else "i64")

    def relation(self, mask, other, row):
        # Compile a decision diagram. Equal branches disappear, so a relation
        # on one field never requires comparing the other two.
        memo = {}

        def emit(bits, depth):
            key = bits, depth
            if key in memo:
                return memo[key]
            if bits == 0 or bits == (1 << 3 ** (3 - depth)) - 1:
                return f"{int(bool(bits))}:bool"
            width = 3 ** (2 - depth)
            lo, eq, hi = [emit((bits >> (k * width)) & ((1 << width) - 1), depth + 1) for k in range(3)]
            col = FIELDS[depth]
            result = eq
            for op, branch in (("lt", lo), ("gt", hi)):
                if result != branch:
                    test = self.let(f"{op}.i64 {other[col]}, {row[col]}", "bool")
                    result = self.let(f"select.bool {test}, {branch}, {result}", "bool")
            memo[key] = result
            return result

        return emit(mask, 0)

    def fold(self, row, op, mask, term, keep=None):
        self.loops += 1
        t = self.loops
        j, acc = f"%j{t}", f"%acc{t}"
        self.lines += [
            f"  br loop{t}(0:i64, {IDENTITY[op]}:i64)",
            f"loop{t}({j}: i64, {acc}: i64):",
            f"  %more{t}: bool = lt.i64 {j}, %n",
            f"  br %more{t}, body{t}, exit{t}",
            f"body{t}:",
        ]
        other = self.row(j)
        other.update(zip(ANCHOR, (row["a"], row["b"])))
        test = self.relation(mask, other, row)
        if keep:
            allowed = self.expr(keep, other)
            test = self.let(f"and.bool {test}, {allowed}", "bool")
        v = self.expr(term, other)
        added = self.let(f"{op}.i64 {acc}, {v}")
        new = self.let(f"select.i64 {test}, {added}, {acc}")
        nxt = self.let(f"add.i64 {j}, 1:i64")
        self.lines += [f"  br loop{t}({nxt}, {new})", f"exit{t}:"]
        return acc

    def render(self, program):
        def uses(expr, name):
            if isinstance(expr, tuple):
                return any(uses(part, name) for part in expr[1:])
            return expr == name

        carried = [name for name in CARRY if uses(program.value, name)]
        init = ", 0:i64" * len(carried)
        params = "".join(f", %{name}: i64" for name in carried)
        self.lines = [
            HEADER + " {",
            "entry:",
            f"  br test(0:i64, 0:i64{init})",
            f"test(%i: i64, %k: i64{params}):",
            "  %more: bool = lt.i64 %i, %n",
            "  br %more, read, done",
            "read:",
            "  %next: i64 = add.i64 %i, 1:i64",
        ]
        row = self.row("%i")
        row.update({name: "%" + name for name in carried})
        if program.keep:
            test = self.expr(program.keep, row)
            self.lines += [f"  br {test}, write, test(%next, %k)", "write:"]
        value = self.expr(program.value, row)
        pos = "%k"
        if program.order is not None:
            pos = self.fold(row, "add", program.order, 1, program.keep)
        update = dict(zip(CARRY, (value, row["a"], row["b"])))
        args = "".join(", " + update[name] for name in carried)
        self.lines += [
            f"  %out: ptr = elem_ptr.i64 %dst, {pos}",
            f"  store.i64 %out, {value}",
            "  %inc: i64 = add.i64 %k, 1:i64",
            f"  br test(%next, %inc{args})",
            "done:",
            "  ret %k",
            "}",
            "",
        ]
        return "\n".join(self.lines)
