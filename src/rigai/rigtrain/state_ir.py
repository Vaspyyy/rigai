"""Checked event memory. A cell owns either a running state or a bounded history."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import reduce

from .behavior import HEADER
from .pipeline import wrap
from .relational import OPS, _Emitter

LIMIT = 32


def validate(expr, names, remaining):
    if type(expr) is str and expr in names or type(expr) is int and expr == 0:
        return
    if (
        remaining <= 0
        or type(expr) is not tuple
        or len(expr) != 3
        or type(expr[0]) is not str
        or expr[0] not in OPS
    ):
        raise ValueError("Invalid memory expression")
    for child in expr[1:]:
        validate(child, names, remaining - 1)


def evaluate(expr, values):
    if type(expr) is int:
        return expr
    if type(expr) is str:
        return values[expr]
    op, a, b = expr
    return wrap(OPS[op](evaluate(a, values), evaluate(b, values)))


@dataclass(frozen=True)
class Memory:
    """An address, optional reset before write, retention limit and transition.

    Zero modulus means an exact signed address. Zero retention stores the previous
    result indefinitely. Finite retention counts writes to this particular cell.
    """

    address: str | tuple | int
    modulus: int
    reset: tuple | None
    retention: int
    update: tuple

    def __post_init__(self):
        validate(self.address, ("i", "a", "b"), 2)
        for size in (self.modulus, self.retention):
            if type(size) is not int or size not in (0, *range(2, LIMIT + 1)):
                raise ValueError("Invalid memory extent")
        if self.reset is not None and (
            type(self.reset) is not tuple
            or len(self.reset) != 3
            or self.reset[0] not in ("a", "b")
            or self.reset[1] not in ("lt", "ge")
            or type(self.reset[2]) is not int
            or abs(self.reset[2]) > LIMIT
        ):
            raise ValueError("Invalid reset predicate")
        if self.ranked:
            ranks = self.update[1]
            if (
                not self.retention
                or type(ranks) is not tuple
                or len(ranks) != self.retention
                or any(type(r) is not int or not 0 <= r <= j for j, r in enumerate(ranks))
            ):
                raise ValueError("Invalid history read")
            return
        validate(self.update, ("s", "x"), 3)
        if type(self.update) is not tuple:
            raise ValueError("Expected a transition")

    @property
    def key(self):
        return self.address, self.modulus, self.reset, self.retention, self.update

    @property
    def ranked(self):
        return type(self.update) is tuple and len(self.update) == 2 and self.update[0] == "rank"

    def cell(self, a, b, i):
        value = evaluate(self.address, {"a": a, "b": b, "i": i})
        return value % self.modulus if self.modulus else value

    def clear(self, a, b):
        if not self.reset:
            return False
        field, cmp, k = self.reset
        return ((a if field == "a" else b) < k) == (cmp == "lt")

    def step(self, s, x):
        return evaluate(self.update, {"s": s, "x": x})


@dataclass(frozen=True)
class Machine:
    value: str | tuple | int
    memory: Memory

    def __post_init__(self):
        validate(self.value, ("a", "b"), 5)
        if type(self.memory) is not Memory:
            raise ValueError("Expected a memory controller")

    @property
    def key(self):
        return self.value, self.memory.key

    def run(self, rows):
        m = self.memory
        cells = {}
        out = []
        for i, (a, b) in enumerate(rows):
            x = evaluate(self.value, {"a": a, "b": b})
            key = m.cell(a, b, i)
            if m.clear(a, b):
                cells.pop(key, None)
            if m.retention:
                if key not in cells:
                    cells[key] = deque(maxlen=m.retention)
                cells[key].append(x)
                if m.ranked:
                    y = sorted(cells[key])[m.update[1][len(cells[key]) - 1]]
                else:
                    y = reduce(m.step, cells[key])
            else:
                y = m.step(cells[key], x) if key in cells else x
                cells[key] = y
            out.append(y)
        return tuple(out)

    def source(self, names=("a", "b")):
        if names != ("a", "b"):
            raise ValueError("Unsupported stream ABI")
        return _Lower(self).render()


class _Lower(_Emitter):
    """Dense cells use counted ring buffers. Sparse keys never alias by hash."""

    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        self.m = plan.memory

    def emit(self, *lines):
        self.lines.extend(lines)

    def ptr(self, base, index):
        return self.let(f"elem_ptr.i64 {base}, {index}", "ptr")

    def load(self, base, index):
        return self.let(f"load.i64 {self.ptr(base, index)}")

    def clear(self, row):
        if not self.m.reset:
            return "0:bool"
        col, cmp, k = self.m.reset
        return self.let(f"{cmp}.i64 {row[col]}, {k}:i64", "bool")

    def step(self, state, value):
        return self.expr(self.m.update, {"s": state, "x": value})

    def render(self):
        m = self.m
        sparse = m.address != 0 and not m.modulus
        width = m.retention or 1
        slots = m.modulus or 1
        self.emit(HEADER + " {", "entry:")
        if sparse:
            self.emit(f"  %history: ptr = alloca {width * 8}:i64")
        else:
            self.emit(
                f"  %counts: ptr = alloca {slots * 8}:i64",
                f"  %history: ptr = alloca {slots * width * 8}:i64",
                "  br zero(0:i64)",
                "zero(%z: i64):",
            )
            p = self.ptr("%counts", "%z")
            self.emit(
                f"  store.i64 {p}, 0:i64",
                "  %nz: i64 = add.i64 %z, 1:i64",
                f"  %again: bool = lt.i64 %nz, {slots}:i64",
                "  br %again, zero(%nz), start",
                "start:",
            )
        self.emit(
            "  br test(0:i64)",
            "test(%i: i64):",
            "  %more: bool = lt.i64 %i, %n",
            "  br %more, body, done",
            "body:",
        )
        row = self.row("%i")
        x = self.expr(self.plan.value, row)
        key = self.expr(m.address, row)
        clear = self.clear(row)
        if sparse:
            self.sparse(key, clear, x, width)
        else:
            self.dense(key, clear, x, width)
        self.emit(
            "write(%result: i64):",
            "  %dest: ptr = elem_ptr.i64 %dst, %i",
            "  store.i64 %dest, %result",
            "  %next: i64 = add.i64 %i, 1:i64",
            "  br test(%next)",
            "done:",
            "  ret %n",
            "}",
            "",
        )
        return "\n".join(self.lines)

    def dense(self, key, clear, x, width):
        m = self.m
        if m.modulus:
            # Rig rem truncates toward zero. Make the slot nonnegative even for MIN.
            r = self.let(f"rem.i64 {key}, {m.modulus}:i64")
            neg = self.let(f"lt.i64 {r}, 0:i64", "bool")
            pos = self.let(f"add.i64 {r}, {m.modulus}:i64")
            key = self.let(f"select.i64 {neg}, {pos}, {r}")
        p = self.ptr("%counts", key)
        old = self.let(f"load.i64 {p}")
        n = self.let(f"select.i64 {clear}, 0:i64, {old}")
        if not m.retention:
            empty = self.let(f"eq.i64 {n}, 0:i64", "bool")
            cell = self.ptr("%history", key)
            self.emit(f"  store.i64 {p}, 1:i64", f"  br {empty}, save({x}), resume", "resume:")
            updated = self.step(self.let(f"load.i64 {cell}"), x)
            self.emit(
                f"  br save({updated})",
                "save(%total: i64):",
                f"  store.i64 {cell}, %total",
                "  br write(%total)",
            )
            return
        base = self.ptr("%history", self.let(f"mul.i64 {key}, {width}:i64"))

        def at(index):
            return self.ptr(base, self.let(f"rem.i64 {index}, {width}:i64"))

        dest = at(n)
        end = self.let(f"add.i64 {n}, 1:i64")
        self.emit(f"  store.i64 {dest}, {x}", f"  store.i64 {p}, {end}")
        if m.ranked:
            self.rank(base, self.let(f"min.i64 {end}, {width}:i64"))
            return
        lo = self.let(f"sub.i64 {end}, {width}:i64")
        first = self.let(f"max.i64 {lo}, 0:i64")
        initial = self.let(f"load.i64 {at(first)}")
        second = self.let(f"add.i64 {first}, 1:i64")
        self.emit(
            f"  br fold({second}, {initial})",
            "fold(%j: i64, %acc: i64):",
            f"  %keep: bool = lt.i64 %j, {end}",
            "  br %keep, combine, write(%acc)",
            "combine:",
        )
        value = self.let(f"load.i64 {at('%j')}")
        updated = self.step("%acc", value)
        self.emit("  %inc: i64 = add.i64 %j, 1:i64", f"  br fold(%inc, {updated})")

    def sparse(self, key, clear, x, width):
        # Recover an arbitrary i64 key's preceding output from dst. A finite
        # window instead collects at most width-1 matching deposits backwards.
        self.emit(
            f"  br {clear}, write({x}), seek(%i, 0:i64)",
            "seek(%cursor: i64, %count: i64):",
            "  %prior: bool = gt.i64 %cursor, 0:i64",
            "  br %prior, read, found(%count)",
            "read:",
            "  %prev: i64 = sub.i64 %cursor, 1:i64",
        )
        row = self.row("%prev")
        other = self.expr(self.m.address, row)
        same = self.let(f"eq.i64 {key}, {other}", "bool")
        self.emit(f"  br {same}, hit, seek(%prev, %count)", "hit:")
        if not self.m.retention:
            updated = self.step(self.load("%dst", "%prev"), x)
            self.emit(f"  br write({updated})", "found(%unused: i64):", f"  br write({x})")
            return
        item = self.expr(self.plan.value, row)
        dst = self.ptr("%history", "%count")
        reset = self.clear(row)
        self.emit(
            f"  store.i64 {dst}, {item}",
            "  %size: i64 = add.i64 %count, 1:i64",
            f"  %full: bool = eq.i64 %size, {width - 1}:i64",
            f"  %stop: bool = or.bool {reset}, %full",
            "  br %stop, found(%size), seek(%prev, %size)",
            "found(%size2: i64):",
            "  %empty: bool = eq.i64 %size2, 0:i64",
            f"  br %empty, write({x}), seed",
            "seed:",
            "  %last: i64 = sub.i64 %size2, 1:i64",
        )
        if self.m.ranked:
            current = self.ptr("%history", "%size2")
            self.emit(f"  store.i64 {current}, {x}")
            self.rank("%history", self.let("add.i64 %size2, 1:i64"))
            return
        initial = self.load("%history", "%last")
        self.emit(
            f"  br fold(%last, {initial})",
            "fold(%j: i64, %acc: i64):",
            "  %keep: bool = gt.i64 %j, 0:i64",
            "  br %keep, combine, finish",
            "combine:",
            "  %dec: i64 = sub.i64 %j, 1:i64",
        )
        updated = self.step("%acc", self.load("%history", "%dec"))
        self.emit(f"  br fold(%dec, {updated})", "finish:")
        self.emit(f"  br write({self.step('%acc', x)})")

    def rank(self, base, size):
        # The ring may be out of chronological order. Find the first item
        # whose [number smaller, number no greater) interval contains the rank.
        target = "0:i64"
        for count, index in enumerate(self.m.update[1], 1):
            if index:
                applies = self.let(f"eq.i64 {size}, {count}:i64", "bool")
                target = self.let(f"select.i64 {applies}, {index}:i64, {target}")
        self.emit("  br choose(0:i64)", "choose(%j: i64):")
        item = self.load(base, "%j")
        self.emit("  br compare(0:i64, 0:i64, 0:i64)", "compare(%k: i64, %less: i64, %leq: i64):")
        other = self.load(base, "%k")
        self.emit(
            f"  %lt: bool = lt.i64 {other}, {item}",
            f"  %le: bool = le.i64 {other}, {item}",
            "  %dl: i64 = zext.i64 %lt",
            "  %du: i64 = zext.i64 %le",
            "  %lower: i64 = add.i64 %less, %dl",
            "  %upper: i64 = add.i64 %leq, %du",
            "  %inc: i64 = add.i64 %k, 1:i64",
            f"  %keep: bool = lt.i64 %inc, {size}",
            "  br %keep, compare(%inc, %lower, %upper), decide",
            "decide:",
            f"  %above: bool = ge.i64 {target}, %lower",
            f"  %below: bool = lt.i64 {target}, %upper",
            "  %pick: bool = and.bool %above, %below",
            f"  br %pick, write({item}), advance",
            "advance:",
            "  %nj: i64 = add.i64 %j, 1:i64",
            f"  %inbounds: bool = lt.i64 %nj, {size}",
            "  check %inbounds",
            "  br choose(%nj)",
        )
