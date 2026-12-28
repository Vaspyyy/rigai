"""Finite, composable Rig programs. All stages operate on the packed prefix in place."""

from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass

from .behavior import GATES, HEADER, VALUES, Plan, Probe

OPS = ("sum", "exclusive", "xor", "min", "max", "delta", "adjacent", "reverse", "neg", "abs")
DEPTH = 4
ROOTS = tuple(itertools.product(GATES, VALUES))
SPACE = len(ROOTS) * sum(len(OPS) ** d for d in range(DEPTH + 1))
MIN = -(1 << 63)
MAX = (1 << 63) - 1


def wrap(x):
    return ((x - MIN) & ((1 << 64) - 1)) + MIN


def apply_stage(op, values):
    """Fast proposal semantics. The independent specification and rigc check the finalists."""
    if op == "reverse":
        return values[::-1]
    if op == "neg":
        return tuple(wrap(-x) for x in values)
    if op == "abs":
        return tuple(wrap(abs(x)) for x in values)
    if op in ("delta", "adjacent"):
        binary = operator.sub if op == "delta" else operator.add
        return tuple(wrap(binary(x, y)) for x, y in zip(values, (0,) + values))
    if op == "exclusive":
        return tuple(map(wrap, itertools.accumulate(values, initial=0)))[:-1]
    if op == "sum":
        return tuple(map(wrap, itertools.accumulate(values)))
    return tuple(itertools.accumulate(values, {"xor": operator.xor, "min": min, "max": max}[op]))


def select(gate, value, rows):
    if gate != "all":
        col, cmp = gate.split(".")
        keep = getattr(operator, cmp)
        rows = (pair for pair in rows if keep(pair[col == "b"], 0))
    expr = {
        "a": lambda x, y: x,
        "b": lambda x, y: y,
        "add": operator.add,
        "sub": operator.sub,
        "rsub": lambda x, y: y - x,
        "mul": operator.mul,
        "min": min,
        "max": max,
    }[value]
    return tuple(wrap(expr(x, y)) for x, y in rows)


def _stage(i, op):
    """The input loop's %k dominates every stage. Prefix the SSA names for each pass."""
    if op == "reverse":
        body = """  %end: i64 = sub.i64 %k, 1:i64
  br swap_loop(0:i64, %end)
swap_loop(%lo: i64, %hi: i64):
  %more: bool = lt.i64 %lo, %hi
  br %more, swap_pair, finish
swap_pair:
  %l: ptr = elem_ptr.i64 %dst, %lo
  %r: ptr = elem_ptr.i64 %dst, %hi
  %x: i64 = load.i64 %l
  %y: i64 = load.i64 %r
  store.i64 %l, %y
  store.i64 %r, %x
  %inc: i64 = add.i64 %lo, 1:i64
  %dec: i64 = sub.i64 %hi, 1:i64
  br swap_loop(%inc, %dec)
finish:"""
    else:
        identity = {"min": MAX, "max": MIN}.get(op, 0)
        if op in ("abs", "neg"):
            compute = "  %v: i64 = sub.i64 0:i64, %x"
            if op == "abs":
                compute += "\n  %mag: i64 = max.i64 %v, %x"
        elif op == "delta":
            compute = "  %v: i64 = sub.i64 %x, %last"
        else:
            instruction = "add" if op in ("sum", "exclusive", "adjacent") else op
            compute = f"  %v: i64 = {instruction}.i64 %last, %x"
        stored = {"exclusive": "%last", "abs": "%mag"}.get(op, "%v")
        carried = "%x" if op in ("delta", "adjacent") else "%v"
        body = f"""  br stage_loop(0:i64, {identity}:i64)
stage_loop(%index: i64, %last: i64):
  %more: bool = lt.i64 %index, %k
  br %more, stage_step, finish
stage_step:
  %ptr: ptr = elem_ptr.i64 %dst, %index
  %x: i64 = load.i64 %ptr
{compute}
  store.i64 %ptr, {stored}
  %inc: i64 = add.i64 %index, 1:i64
  br stage_loop(%inc, {carried})
finish:"""
    prefix = f"s{i}_"
    # Only two external SSA names occur in these fixed fragments.
    body = (
        body.replace("%", "%" + prefix)
        .replace("%" + prefix + "dst", "%dst")
        .replace("%" + prefix + "k", "%k")
    )
    for label in ("stage_loop", "stage_step", "swap_loop", "swap_pair", "finish"):
        body = body.replace(label, prefix + label)
    return body


@dataclass(frozen=True, order=True)
class Pipeline:
    gate: str
    value: str
    steps: tuple[str, ...] = ()

    def __post_init__(self):
        if self.gate not in GATES or self.value not in VALUES:
            raise ValueError("Invalid stream root")
        if type(self.steps) is not tuple or len(self.steps) > DEPTH or any(s not in OPS for s in self.steps):
            raise ValueError("Invalid pipeline")

    def source(self, names=("a", "b")):
        if names != ("a", "b"):
            raise ValueError("Unsupported ABI")
        root = Plan(self.gate, self.value, "copy").body()
        base, ret = root.rsplit("\n", 1)
        if ret != "  ret %k":
            raise ValueError("Unexpected root lowering")
        return "\n".join(
            [HEADER + " {", base, *(_stage(i, op) for i, op in enumerate(self.steps)), ret, "}", ""]
        )

    def run(self, probe: Probe):
        result = select(self.gate, self.value, probe)
        for op in self.steps:
            result = apply_stage(op, result)
        return result

    @property
    def key(self):
        return "/".join((self.gate, self.value, *self.steps))

    @classmethod
    def parse(cls, key):
        gate, value, *steps = key.split("/")
        return cls(gate, value, tuple(steps))
