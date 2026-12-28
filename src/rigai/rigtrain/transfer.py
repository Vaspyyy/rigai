"""Reuse learned scalar fragments in new data flows. No training or task labels here."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from .behavior import CROSS_CHECK, HEADER, WITNESS, execute
from .discovery import Result, _stress
from .induction import _observe, counterexample
from .packed_search import Lanes
from .pipeline import apply_stage, wrap
from .primitives import SLOTS, _expand
from .relational import OPS, _Emitter

# All contexts start at zero. The expression always sees the old register.
CONTEXTS = ("feedback", "lag_a", "lag_b", "add_a", "add_b", "xor_a", "xor_b", "max_a", "max_b")
STAGES = ("sum", "xor", "delta")
DEPTH = 3
WIDTH = 2048


def _validate(tree, depth=0):
    if type(tree) is str and tree in SLOTS:
        return
    if (
        depth >= 9
        or type(tree) is not tuple
        or len(tree) != 3
        or type(tree[0]) is not str
        or tree[0] not in OPS
    ):
        raise ValueError("Invalid transfer expression")
    for child in tree[1:]:
        _validate(child, depth + 1)


def _eval(expr, env):
    if type(expr) is str:
        return env[expr]
    op, x, y = expr
    return wrap(OPS[op](_eval(x, env), _eval(y, env)))


def _update(context, state, a, b, output):
    if context == "feedback":
        return output
    op, col = context.split("_")
    value = a if col == "a" else b
    return value if op == "lag" else wrap(OPS[op](state, value))


@dataclass(frozen=True)
class Circuit:
    """One typed loop. Inner state and each subsequent scan carry separate registers."""

    context: str
    expr: str | tuple
    stages: tuple = ()

    def __post_init__(self):
        if (
            self.context not in CONTEXTS
            or type(self.stages) is not tuple
            or len(self.stages) > DEPTH
            or any(x not in STAGES for x in self.stages)
        ):
            raise ValueError("Invalid transfer circuit")
        _validate(self.expr)

    @property
    def key(self):
        return self.context, self.expr, self.stages

    def run(self, rows):
        out = []
        state = 0
        for a, b in rows:
            value = _eval(self.expr, {"a": a, "b": b, "prev": state})
            state = _update(self.context, state, a, b, value)
            out.append(value)
        values = tuple(out)
        for stage in self.stages:
            values = apply_stage(stage, values)
        return values

    def source(self, names=("a", "b")):
        if names != ("a", "b"):
            raise ValueError("Unsupported stream ABI")
        emitter = _Emitter()
        row = emitter.row("%i")
        row["prev"] = "%state"
        value = emitter.expr(self.expr, row)
        new = value
        if self.context != "feedback":
            op, col = self.context.split("_")
            new = row[col] if op == "lag" else emitter.let(f"{op}.i64 %state, {row[col]}")
        args = [new]
        for i, stage in enumerate(self.stages):
            op = {"delta": "sub", "sum": "add", "xor": "xor"}[stage]
            old = value
            value = emitter.let(f"{op}.i64 {value}, %s{i}")
            args.append(old if stage == "delta" else value)
        params = "".join(f", %s{i}: i64" for i in range(len(self.stages)))
        return "\n".join(
            [
                HEADER + " {",
                "entry:",
                "  br test(0:i64" + ", 0:i64" * len(args) + ")",
                f"test(%i: i64, %state: i64{params}):",
                "  %more: bool = lt.i64 %i, %n",
                "  br %more, body, done",
                "body:",
                *emitter.lines,
                "  %out: ptr = elem_ptr.i64 %dst, %i",
                f"  store.i64 %out, {value}",
                "  %next: i64 = add.i64 %i, 1:i64",
                "  br test(%next, " + ", ".join(args) + ")",
                "done:",
                "  ret %n",
                "}",
                "",
            ]
        )


def _undo(stage, values):
    if stage == "xor":
        return tuple(v ^ p for v, p in zip(values, (0,) + values))
    return apply_stage("delta" if stage == "sum" else "sum", values)


def _targets(lanes, sequences):
    # Work backwards from the observations. Keep one shortest suffix per
    # vector. A counterexample rebuilds this table with the extra observations.
    outputs = {}
    frontier = [(sequences, ())]
    for depth in range(DEPTH + 1):
        next_level = []
        for seqs, tail in frontier:
            key = lanes.pack(itertools.chain.from_iterable(seqs))
            if key in outputs:
                continue
            outputs[key] = tail
            if depth < DEPTH:
                for stage in STAGES:
                    next_level.append((tuple(_undo(stage, ys) for ys in seqs), (stage, *tail)))
        frontier = next_level
    return outputs


def _states(context, examples):
    for rows, ys in examples.items():
        state = 0
        for (a, b), out in zip(rows, ys, strict=True):
            yield state
            state = _update(context, state, a, b, out)


def fit(bank, examples, width=WIDTH):
    """Same DAG, instruction ceiling and join limit for every context and policy."""
    if not 1 <= width <= 8192 or not examples:
        raise ValueError("Invalid transfer budget or empty observation set")
    if any(len(rows) != len(out) for rows, out in examples.items()):
        return None, 0, False
    pairs = tuple(itertools.chain.from_iterable(examples))
    if not pairs:
        return None, 0, False
    lanes = Lanes(len(pairs))
    left, right = map(lanes.pack, zip(*pairs))
    targets = _targets(lanes, tuple(examples.values()))
    goal = next(iter(targets))
    expressions, code = _expand(bank)
    steps = 0
    for context in CONTEXTS:
        # Feedback observes the previous core output only without a suffix.
        wanted = {goal: ()} if context == "feedback" else targets
        values = [left, right, lanes.pack(_states(context, examples))]
        for value, expr in zip(values, SLOTS, strict=True):
            if value in wanted:
                return Circuit(context, expr, wanted[value]), steps, False
        for op, i, j in code[:width]:
            value = lanes.ops[op](values[i], values[j])
            steps += 1
            if value in wanted:
                return Circuit(context, expressions[len(values)], wanted[value]), steps, False
            values.append(value)
        # A new root may combine two independently learned fragments.
        pool = {}
        for value, expr in zip(values, expressions):
            pool.setdefault(value, expr)
            if len(pool) == 256:
                break
        if expr := lanes.join(pool, goal):
            return Circuit(context, expr), steps, True
    return None, steps, False


def solve(ask, rigc, *, bank=(), width=WIDTH, seed=1907, rounds=4):
    """Drive discovery with public observations only. Always verify emitted source."""
    if not 1 <= rounds <= 8:
        raise ValueError("Invalid round count")
    seen = {}

    def observe(rows):
        if rows not in seen:
            seen[rows] = _observe(ask, rows)
        return seen[rows]

    examples = {x: observe(x) for x in (WITNESS, CROSS_CHECK)}
    trace = []
    for _ in range(rounds):
        plan, count, joined = fit(bank, examples, width)
        trace.append({"proposal": plan.key if plan else None, "expressions": count, "joined": joined})
        if plan is None:
            return Result(None, len(seen), tuple(trace), "no fit")
        if any(plan.run(x) != y for x, y in examples.items()):
            raise RuntimeError("Packed transfer and interpreter disagree")
        bad = next((x for x, y in seen.items() if plan.run(x) != y), None)
        if bad is None:
            failure = counterexample(plan, observe, seed=seed, limit=32)
            bad = failure.probe if failure else None
        if bad is None:
            bad = next((x for x in _stress(seed) if plan.run(x) != observe(x)), None)
        if bad is not None:
            examples[bad] = seen[bad]
            trace[-1]["counterexample"] = bad
            continue
        if execute(plan, tuple(seen), rigc) != tuple(seen.values()):
            return Result(None, len(seen), tuple(trace), "native mismatch")
        return Result(plan, len(seen), tuple(trace), "native match")
    return Result(None, len(seen), tuple(trace), "refinement limit")
