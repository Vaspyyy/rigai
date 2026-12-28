"""Induce a typed register machine from a black-box stream. Never execute a teacher's code as Rig."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

from . import behavior
from .induction import _observe

# Action = which register is written and how. The last two read the OTHER
# register, so the two accounts need not be independent.
INITIAL = (3, 7)
OPS = ("add", "sub", "add", "sub", "sub", "sub")
DEST = (0, 0, 1, 1, 0, 1)


def _signed(x):
    return ((x + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)


def _outputs(left, right, amount):
    return (left + amount, left - amount, right + amount, right - amount, amount - right, amount - left)


@dataclass(frozen=True)
class Procedure:
    # Indexed by state, then by sign (negative first). Entries are (action, successor).
    edges: tuple

    def __post_init__(self):
        if not self.edges:
            raise ValueError("Empty procedure")
        for pair in self.edges:
            if len(pair) != 2:
                raise ValueError("Missing branch")
            for action, target in pair:
                if type(action) is not int or action not in range(len(OPS)):
                    raise ValueError("Invalid arithmetic")
                if type(target) is not int or target not in range(len(self.edges)):
                    raise ValueError("Invalid branch")
        reached = {0}
        todo = [0]
        while todo:
            for _, target in self.edges[todo.pop()]:
                if target not in reached:
                    reached.add(target)
                    todo.append(target)
        if len(reached) != len(self.edges):
            raise ValueError("Dead state")

    def answer(self, rows):
        pc = 0
        regs = list(INITIAL)
        out = []
        for event, amount in rows:
            action, pc = self.edges[pc][event >= 0]
            value = _signed(_outputs(*regs, amount)[action])
            regs[DEST[action]] = value
            out.append(value)
        return tuple(out)

    def source(self, names=("a", "b")):
        if names != ("a", "b"):
            raise ValueError("Unsupported procedure ABI")
        lines = [
            behavior.HEADER + " {",
            "entry:",
            "  br test(0:i64, 3:i64, 7:i64, 0:i64)",
            "test(%i: i64, %lo: i64, %hi: i64, %pc: i64):",
            "  %more: bool = lt.i64 %i, %n",
            "  br %more, read, done",
            "read:",
            "  %ap: ptr = elem_ptr.i64 %a, %i",
            "  %bp: ptr = elem_ptr.i64 %b, %i",
            "  %av: i64 = load.i64 %ap",
            "  %bv: i64 = load.i64 %bp",
            "  %neg: bool = lt.i64 %av, 0:i64",
            "  br dispatch0",
        ]
        for i, pair in enumerate(self.edges):
            lines.append(f"dispatch{i}:")
            if i + 1 < len(self.edges):
                lines.extend(
                    [
                        f"  %at{i}: bool = eq.i64 %pc, {i}:i64",
                        f"  br %at{i}, select{i}, dispatch{i + 1}",
                        f"select{i}:",
                    ]
                )
            lines.append(f"  br %neg, edge{i}_0, edge{i}_1")
            for bit, (action, target) in enumerate(pair):
                val = f"%v{i}_{bit}"
                regs = ["%lo", "%hi"]
                slot = DEST[action]
                args = f"%bv, {regs[1 - slot]}" if action >= 4 else f"{regs[slot]}, %bv"
                regs[slot] = val
                lines.extend(
                    [
                        f"edge{i}_{bit}:",
                        f"  {val}: i64 = {OPS[action]}.i64 {args}",
                        f"  br save({regs[0]}, {regs[1]}, {target}:i64, {val})",
                    ]
                )
        lines.extend(
            [
                "save(%l: i64, %r: i64, %next: i64, %result: i64):",
                "  %out: ptr = elem_ptr.i64 %dst, %i",
                "  store.i64 %out, %result",
                "  %inc: i64 = add.i64 %i, 1:i64",
                "  br test(%inc, %l, %r, %next)",
                "done:",
                "  ret %n",
                "}",
            ]
        )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Interview:
    """Three binary suffixes form a conditional two-question program.

    When the first trace changes actions, use changed. Otherwise use steady.
    Both paths must test the other first symbol, at identical query cost.
    """

    first: str
    steady: str
    changed: str
    orient: bool = False

    def __post_init__(self):
        if type(self.orient) is not bool:
            raise ValueError("Invalid orientation")
        for s in (self.first, self.steady, self.changed):
            if not s or set(s) - set("01") or len(s) != len(self.first):
                raise ValueError("Invalid diagnostic sequence")
        if self.first[0] in (self.steady[0], self.changed[0]):
            raise ValueError("Missing diagnostic branch")


FIXED = Interview("0101", "1010", "1010")
FLIP = str.maketrans("01", "10")
# Two complementary walks covering every four-event history.
CALIBRATION = ("0000100110101111000", "1111011001010000111")


@lru_cache(maxsize=4096)
def _probe(bits):
    # Powers of four separate all six arithmetic results at these lengths:
    # previous registers have different absolute values and are smaller than
    # the next amount. A collision, including any wrap, forces abstention.
    return tuple((-1 if bit == "0" else 1, 16 << (2 * i)) for i, bit in enumerate(bits))


def _decode(rows, values):
    regs = list(INITIAL)
    actions = []
    for (_, b), y in zip(rows, values, strict=True):
        options = _outputs(*regs, b)
        if options.count(y) != 1:
            return None
        a = options.index(y)
        actions.append(a)
        regs[DEST[a]] = y
    return tuple(actions)


def prefixes(depth):
    for i in range(depth + 1):
        for path in itertools.product("01", repeat=i):
            yield "".join(path)


def infer(ask, policy=FIXED, *, depth=4, observations=None):
    """Build the quotient of histories under observable suffix behavior.

    Depth d covers arbitrary graphs reachable in d-1 steps. Every observed
    alias must agree on BOTH successors. More complex teachers can abstain.
    """
    if depth < 1 or depth + len(policy.first) > 30:
        raise ValueError("Probe outside signed diagnostic range")

    def query(prefix, suffix):
        rows = _probe(prefix + suffix)
        values = _observe(ask, rows)
        if observations is not None:
            observations[rows] = values
        if len(values) != len(rows):
            return None
        actions = _decode(rows, values)
        return actions[len(prefix) :] if actions else None

    # Commit to one orientation for the entire table, including aliases.
    signals = {"0": set(), "1": set()}
    for walk in CALIBRATION:
        trace = query("", walk)
        if trace is None:
            return None
        for bit, action in zip(walk, trace, strict=True):
            signals[bit].add(action)
    if policy.orient and len(signals["0"]) > len(signals["1"]):
        policy = Interview(*(s.translate(FLIP) for s in (policy.first, policy.steady, policy.changed)))
    labels = {}
    states = {}
    for path in prefixes(depth):
        one = query(path, policy.first)
        if one is None:
            return None
        suffix = policy.steady if len(set(one)) == 1 else policy.changed
        two = query(path, suffix)
        if two is None:
            return None
        row = (one, two) if policy.first[0] == "0" else (two, one)
        labels[path] = row
        if len(path) < depth:
            states.setdefault(row, len(states))
    if any(row not in states for row in labels.values()):
        return None
    graph = {}
    for path, row in labels.items():
        if len(path) == depth:
            break
        pair = tuple((row[b][0], states[labels[path + str(b)]]) for b in (0, 1))
        if graph.setdefault(states[row], pair) != pair:
            return None
    return Procedure(tuple(graph[i] for i in range(len(graph))))


def discover(ask, rigc, policy=FIXED, *, depth=4):
    seen = {}
    program = infer(ask, policy, depth=depth, observations=seen)
    if program is not None:
        # Use magnitudes and signs outside the diagnostic alphabet as well.
        for rows in (behavior.WITNESS, behavior.CROSS_CHECK):
            seen[rows] = _observe(ask, rows)
        if any(program.answer(p) != v for p, v in seen.items()):
            return None
        if behavior.execute(program, tuple(seen), rigc) != tuple(seen.values()):
            return None
    return program
