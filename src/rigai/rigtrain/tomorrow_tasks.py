"""Private, procedural references for RigTomorrow. Never imported by the solver."""

from __future__ import annotations

import operator
import random
from dataclasses import dataclass

from .laboratory import FINGERPRINT, reserved
from .verified_library import digest

# Independent register-machine specification with explicit signed overflow.
ARITHMETIC = (operator.add, operator.sub, operator.mul, operator.xor, min, max)
HISTORY = ("left", "right", "balance", "ledger", "parity", "toggles", "high", "record")
FRONTIER = ("median", "segment", "window", "keyed", "lookahead", "alternating")


def signed(x):
    return ((x + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)


def _foreign(kind, rows, k):
    """Families absent from the source curriculum. No requirement of expressibility."""
    table = {}
    total = 0
    for i, (a, b) in enumerate(rows):
        if kind == "median":
            window = sorted(x for x, _ in rows[max(0, i - k + 1) : i + 1])
            yield window[len(window) // 2]
        elif kind == "segment":
            total = signed(a if b < k else total + a)
            yield total
        elif kind == "window":
            yield signed(sum(y for _, y in rows[max(0, i - k + 1) : i + 1]))
        elif kind == "keyed":
            key = a % k
            table[key] = signed(table.get(key, 0) + b)
            yield table[key]
        elif kind == "lookahead":
            yield signed(a - (rows[i + k][1] if i + k < len(rows) else 0))
        elif kind == "alternating":
            yield signed((a + b) if i % k else (a - b))
        else:
            raise ValueError("Unknown challenge")


@dataclass(frozen=True)
class Exam:
    suite: str
    kind: str
    instructions: tuple
    # Extra integrators after the primary transducer. Each carries its own state.
    cascade: tuple = ()
    param: int = 0

    def answer(self, rows, *, ablate=False):
        if self.suite == "frontier":
            # Vary the payload as well as window size. No new constant is
            # added to the output just to distinguish otherwise identical tasks.
            def project(a, b):
                values = [a, b, a]
                for op, x, y in self.instructions:
                    values.append(signed(ARITHMETIC[op](values[x], values[y])))
                return values[-1]

            mapped = tuple(
                (a, project(a, b)) if self.kind in ("keyed", "window", "lookahead") else (project(a, b), b)
                for a, b in rows
            )
            return tuple(_foreign(self.kind, mapped, self.param))
        out = []
        z = 0
        for a, b in rows:
            registers = [a, b, 0 if ablate else z]
            for op, x, y in self.instructions:
                registers.append(signed(ARITHMETIC[op](registers[x], registers[y])))
            value = registers[-1]
            out.append(value)
            if self.kind == "state":
                z = value
            elif self.kind in ("left", "right"):
                z = a if self.kind == "left" else b
            elif self.kind in ("balance", "ledger"):
                z = signed(z + (a if self.kind == "balance" else b))
            elif self.kind in ("parity", "toggles"):
                z ^= a if self.kind == "parity" else b
            elif self.kind in ("high", "record"):
                z = max(z, a if self.kind == "high" else b)
            else:
                raise ValueError("Invalid history")
        for stage in self.cascade:
            last = 0
            result = []
            for x in out:
                if stage == 0:
                    last = signed(last + x)
                    result.append(last)
                elif stage == 1:
                    last ^= x
                    result.append(last)
                else:
                    result.append(signed(x - last))
                    last = x
            out = result
        return tuple(out)

    @property
    def fingerprint(self):
        return digest(self.answer(FINGERPRINT))


def _graph(rng, size):
    # Combine two independently built subexpressions, not a sampled library entry.
    args = [0, 1, 2] + [rng.randrange(3) for _ in range(size - 2)]
    rng.shuffle(args)
    tape = []

    def combine(n):
        if not n:
            return args.pop()
        l = (n - 1) // 2 if n >= 5 else rng.randrange(n)
        x, y = combine(l), combine(n - l - 1)
        tape.append((rng.randrange(len(ARITHMETIC)), x, y))
        return 2 + len(tape)

    combine(size)
    return tuple(tape)


def _informative(task, used):
    output = task.answer(FINGERPRINT)
    if len(set(output)) < 9 or not reserved(digest(output)) or digest(output) in used:
        return False
    if task.suite == "frontier":
        return True
    # Require observable dependence on the new state and both input channels.
    if output == task.answer(FINGERPRINT, ablate=True):
        return False
    return all(
        task.answer(probe) != output
        for probe in (tuple((a, 0) for a, b in FINGERPRINT), tuple((0, b) for a, b in FINGERPRINT))
    )


def generate(seed, exclude=(), *, unit=6):
    """18*unit requests. The four scale levels share matched underlying circuits."""
    if not 1 <= unit <= 64:
        raise ValueError("Invalid exam size")
    rng = random.Random(seed)
    used = set(exclude)
    tasks = []

    def add(task):
        used.add(task.fingerprint)
        tasks.append(task)

    def draw(suite, kind, sizes):
        for _ in range(5000):
            task = Exam(suite, kind, _graph(rng, rng.choice(sizes)))
            if _informative(task, used):
                return task
        raise RuntimeError("Unable to generate distinct challenges")

    for i in range(unit):
        for _ in range(3):
            add(draw("evolution", "state", (2, 3, 4, 5, 6)))
        for kind in HISTORY:
            add(draw("transfer", kind, (2, 3, 3, 4)))
        for _ in range(2):
            add(draw("invent", rng.choice(HISTORY), (5, 6, 7)))
        # Every level must be reserved and distinct. Never choose by solve rate.
        for _ in range(500):
            core = draw("scale", rng.choice(HISTORY), (2, 3))
            group = [core]
            for _stage in range(3):
                prev = group[-1].cascade
                for extra in rng.sample(range(3), 3):
                    if prev and {prev[-1], extra} == {0, 2}:
                        continue
                    task = Exam("scale", core.kind, core.instructions, prev + (extra,))
                    if _informative(task, used | {x.fingerprint for x in group}):
                        group.append(task)
                        break
                else:
                    break
            if len(group) == 4:
                for task in group:
                    add(task)
                break
        else:
            raise RuntimeError("Unable to construct matched scale group")
    for i in range(unit):
        kind = FRONTIER[i % len(FRONTIER)]
        for _ in range(500):
            task = Exam("frontier", kind, _graph(rng, 3), param=rng.randint(3, 16))
            if _informative(task, used):
                add(task)
                break
        else:
            raise RuntimeError("Exhausted independent frontier controls")
    return tasks


def private_probes(seed):
    """Auditor-only data. Include resets, equal keys, overflow and branch boundaries."""
    rng = random.Random(seed)
    lo, hi = -(1 << 63), (1 << 63) - 1
    edge = (lo, lo + 1, hi - 1, hi, -1, 0, 1, 2, -2, 7)
    for n in (3, 7, 16, 27, 64, 65, 129, 257):
        yield tuple((rng.choice(edge), rng.choice(edge)) for _ in range(n))
        yield tuple((rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(n))
    yield tuple((a, b) for a in edge for b in reversed(edge))
