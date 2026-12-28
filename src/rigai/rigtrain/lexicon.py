"""Checked two-argument Rig macros and induction from successful ledger programs."""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from . import bank_search, behavior, state_ir, state_search
from .discovery_library import _tree
from .induction import _observe
from .packed_search import Lanes
from .relational import OPS

MAX_WORDS = 24
MAX_DEPTH = 6
MAX_NODES = 63
TERMS = tuple(e for e in state_search._updates() if bank_search.size(e) == 1)
BINDINGS = tuple(itertools.product(TERMS, repeat=2))
# Each exercise is a black box. The names, grouping, intermediate values
# and private reference programs never enter the induction procedure.
GRID = tuple(itertools.product((-65539, -7, -1, 0, 1, 4, 97, 2**40 + 3, -(2**63), 2**63 - 1), repeat=2))
ROWS = tuple((i, x) for i, pair in enumerate(GRID) for x in pair)
LANES = Lanes(len(GRID))


def apply(expr, left, right):
    """Simultaneous substitution. A substituted operand is never rewritten."""
    if type(expr) is not tuple:
        return left if expr == "s" else right if expr == "x" else expr
    op, a, b = expr
    return op, apply(a, left, right), apply(b, left, right)


def packed(expr, lanes, s, x):
    if type(expr) is not tuple:
        return s if expr == "s" else x if expr == "x" else 0
    op, left, right = expr
    return lanes.ops[op](packed(left, lanes, s, x), packed(right, lanes, s, x))


def column(expr):
    return packed(expr, LANES, S, X)


S, X = (LANES.pack(seq) for seq in zip(*GRID, strict=True))
BASIC = {column(e) for e in ("s", "x", 0, *state_search._updates())}


def _expand(definition, bodies):
    if type(definition) is not tuple or len(definition) != 3:
        raise ValueError("Invalid macro definition")
    op, left, right = definition
    for term in (left, right):
        state_ir.validate(term, ("s", "x"), 1)
        if term not in TERMS:
            raise ValueError("Unknown argument expression")
    if type(op) is str and op in OPS:
        expr = definition
    elif type(op) is int and 0 <= op < len(bodies):
        expr = apply(bodies[op], left, right)
    else:
        raise ValueError("Macro needs a primitive or an earlier word")
    state_ir.validate(expr, ("s", "x"), MAX_DEPTH - 1)
    if bank_search.size(expr) > MAX_NODES // 2:
        raise ValueError("Oversized macro")
    return expr


def decode(raw):
    """Validate all edges and expanded sizes before evaluating any saved language."""
    if type(raw) not in (tuple, list) or len(raw) > MAX_WORDS:
        raise ValueError("Invalid vocabulary length")
    definitions = tuple(_tree(item) for item in raw)
    bodies = []
    seen = set(BASIC)
    for definition in definitions:
        expr = _expand(definition, bodies)
        signature = column(expr)
        if signature in seen:
            raise ValueError("Redundant macro")
        seen.add(signature)
        bodies.append(expr)
    return definitions, tuple(bodies)


@dataclass(frozen=True)
class Transition(state_ir.Memory):
    """Same controller and lowering as RigState, with a larger validated tree."""

    def __post_init__(self):
        state_ir.Memory(self.address, self.modulus, self.reset, self.retention, ("add", "s", "x"))
        state_ir.validate(self.update, ("s", "x"), MAX_DEPTH)
        if type(self.update) is not tuple or bank_search.size(self.update) > MAX_NODES:
            raise ValueError("Invalid expanded transition")


@dataclass(frozen=True)
class Program(state_ir.Machine):
    def __post_init__(self):
        state_ir.validate(self.value, ("a", "b"), 5)
        if type(self.memory) is not Transition:
            raise ValueError("Expected a checked macro controller")


def _library(bodies):
    """Enumerate possible shared calculations once per classroom."""
    lookup = {}
    seen = BASIC | {column(e) for e in bodies}
    for op in (*OPS, *range(len(bodies))):
        for left, right in BINDINGS:
            try:
                expr = _expand((op, left, right), bodies)
            except ValueError:
                continue
            signature = column(expr)
            if signature not in seen:
                lookup.setdefault(signature, ((op, left, right), expr))
    return lookup


def _fits(answers, library):
    """Solve outer contexts backwards without knowing the shared inner expression."""
    if len(answers) != len(ROWS) or answers[::2] != tuple(x for x, _ in GRID):
        return
    target = LANES.pack(answers[1::2])
    for term in ("s", "x", *TERMS):
        t = column(term)
        for op, needed in (("add", LANES.sub(target, t)), ("sub", LANES.add(target, t)), ("xor", target ^ t)):
            if needed in library:
                definition, body = library[needed]
                yield definition, (op, body, term)


def invent(teachers, definitions, rigc, checkpoint, *, limit):
    """Greedily compress distinct solved programs. Admit only native-verified reuse."""
    definitions, bodies = decode(definitions)
    lookup = _library(bodies)
    matches = defaultdict(dict)
    examples = {}
    for ask in teachers:
        checkpoint()
        answers = _observe(ask, ROWS)
        if answers in examples:
            continue
        examples[answers] = ask
        for word, expr in _fits(answers, lookup):
            matches[word].setdefault(answers, expr)
    chosen = []
    trace = []
    used = set()
    while matches and len(chosen) < min(limit, MAX_WORDS - len(definitions)):
        # Replacing N instances of a k-node subprogram by N calls costs
        # k nodes for its definition. A single saved answer never qualifies.
        def compression(word):
            count = len(matches[word].keys() - used)
            size = bank_search.size(_expand(word, bodies))
            return (count - 1) * size - count, count

        best = max(matches, key=compression)
        saving, count = compression(best)
        if saving <= 0 or count < 2:
            break
        proofs = []
        for answers, expr in matches.pop(best).items():
            if answers in used:
                continue
            checkpoint()
            program = Program("b", Transition("a", 0, None, 0, expr))
            streams = (ROWS, *state_search._challenge(8103 + len(proofs)))
            expected = tuple(_observe(examples[answers], rows) for rows in streams)
            if (
                all(program.run(rows) == ys for rows, ys in zip(streams, expected, strict=True))
                and behavior.execute(program, streams, rigc) == expected
            ):
                proofs.append((answers, expr))
        if len(proofs) >= 2:
            used.update(a for a, _ in proofs)
            chosen.append(best)
            trace.append({"definition": best, "solutions": [expr for _, expr in proofs]})
    return decode((*definitions, *chosen))[0], trace


@lru_cache(maxsize=256)
def _columns(s, x):
    # Evaluate all 289 distinct argument bindings simultaneously.
    vals = {e: state_ir.evaluate(e, {"s": s, "x": x}) for e in TERMS}
    return tuple(CALLS.pack(vals[p[i]] for p in BINDINGS) for i in range(2))


CALLS = Lanes(len(BINDINGS))


def candidates(bodies, facts, stats):
    """A public witness filters calls. A surviving call must fit every fact."""
    s, x, y = max(facts, key=lambda row: abs(row[2]))
    inputs = _columns(s, x)
    seen = set()
    for i, body in enumerate(bodies):
        stats["bindings"] += len(BINDINGS)
        values = CALLS.unpack(packed(body, CALLS, *inputs))
        for index, result in enumerate(values):
            if result != y & ((1 << 64) - 1):
                continue
            if stats["checks"] >= 256:
                return
            left, right = BINDINGS[index]
            expr = apply(body, left, right)
            if expr in seen:
                continue
            seen.add(expr)
            stats["checks"] += 1
            if all(state_ir.evaluate(expr, {"s": a, "x": b}) == z for a, b, z in facts):
                yield (i, left, right), expr
