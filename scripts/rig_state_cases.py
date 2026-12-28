"""Independent executable specifications for hidden-memory transfer experiments."""

import itertools
import operator
import random
from dataclasses import dataclass, replace
from pathlib import Path

from rigai.rigtrain import tomorrow, tomorrow_tasks
from rigai.rigtrain.verified_library import digest

ROOT = Path(__file__).resolve().parents[1] / "results/rig_tomorrow"
FAMILIES = ("ledger", "sessions", "stripes", "buckets", "order")


def signed(v):
    return (v + 2**63) % 2**64 - 2**63


def deposit(code, a, b):
    return signed(
        (
            a + b,
            a - b,
            a ^ b,
            a * b,
            max(a, b) - min(a, b),
            a + 2 * b,
            (a * b) ^ a,
            min(a, b) + b,
            a + b * b,
            (a - b) * b,
            (a ^ b) - b,
            (a ^ b) + b,
            max(a, b) - b,
            (b * b) ^ a,
            a + b + a * b,
            a - b * b,
            min(a, b) ^ b,
            b - a * a,
            (b + a) ^ a,
            a * b - b,
            max(a, b) + a * b,
            min(a, b) * (a ^ b),
            a ^ (b - a),
            b + 2 * a,
        )[code]
    )


# A separate two-instruction interpreter for the arithmetic holdout.
_INSTRUCTIONS = (operator.add, operator.sub, operator.mul, operator.xor, min, max)


def merge(code, old, new):
    if isinstance(code, tuple):
        first, a, b, second, c, flip = code
        regs = (old, new)
        temp = signed(_INSTRUCTIONS[first](regs[a], regs[b]))
        lhs, rhs = (regs[c], temp) if flip else (temp, regs[c])
        return signed(_INSTRUCTIONS[second](lhs, rhs))
    return signed(
        (
            old + new,
            old ^ new,
            old - new,
            max(new, signed(old + new)),
            signed(old * new) + new,
            old ^ signed(old + new),
            min(signed(old + new), new),
            signed(old * new) - old,
            max(old, signed(new - old)),
        )[code]
    )


@dataclass(frozen=True)
class Contract:
    family: str
    formula: int
    combine: int | tuple
    slots: int
    clear_at: int | None
    span: int
    ranks: tuple
    shifted: bool = False

    def answer(self, rows):
        # Keep the entire sequence of deposits per owner. The native solver
        # has no access to this program, including the number of owners.
        values = {}
        out = []
        for i, (a, b) in enumerate(rows):
            if self.shifted:
                a, b = b, a
            if self.family in ("ledger", "sessions", "order"):
                owner = a
            elif self.family == "stripes":
                owner = i % self.slots
            elif self.family == "buckets":
                owner = (a ^ b if self.shifted else signed(a + b)) % self.slots
            else:
                raise ValueError(self.family)
            if self.clear_at is not None and b < self.clear_at:
                values[owner] = []
            events = values.setdefault(owner, [])
            events.append(deposit(self.formula, a, b))
            active = events[-self.span :] if self.span else events
            if self.ranks:
                out.append(sorted(active)[self.ranks[len(active) - 1]])
            else:
                value = active[0]
                for entry in active[1:]:
                    value = merge(self.combine, value, entry)
                out.append(value)
        return tuple(out)


def _contract(family, rng):
    slots = rng.randint(3, 14) if family in ("stripes", "buckets") else 0
    span = rng.randint(3, 11) if family != "ledger" else 0
    clear = rng.randint(-18, 18) if family in ("sessions", "buckets") else None
    ranks = tuple(rng.randrange(i) for i in range(1, span + 1)) if family == "order" else ()
    return Contract(family, rng.randrange(2), rng.randrange(5), slots, clear, span, ranks)


def _signature(task):
    return digest([task.answer(p) for p in diagnostic()])


def diagnostic():
    rng = random.Random(92814)
    yield tuple((rng.choice((43, -31, 17)), rng.randint(-26, 38)) for _ in range(161))
    yield tuple((rng.randint(-31, 81), rng.randint(34, 70)) for _ in range(201))
    yield tuple((17 if i % 2 else -41, 33 + i * 7) for i in range(75))


def distinct(rng, family, used, *, practice):
    for _ in range(1000):
        obj = _contract(family, rng)
        if not practice:
            obj = replace(
                obj,
                formula=rng.randrange(8, 24),
                shifted=True,
                slots=rng.randint(17, 26) if family == "stripes" else obj.slots,
            )
        if (key := _signature(obj)) not in used:
            used.add(key)
            return obj
    raise ValueError("Insufficient independent tasks")


def curriculum(seed):
    rng = random.Random(seed)
    used = set()
    return [distinct(rng, family, used, practice=True) for _ in range(4) for family in FAMILIES]


def historical():
    for path in (ROOT, ROOT / "validation", ROOT / "portfolio", ROOT / "deployment", ROOT / "bootstrap"):
        tasks = tomorrow.cohort(*(tomorrow.read(path / (part + ".gz")) for part in ("start", "end", "exam")))
        yield from (task for task in tasks if task.suite == "frontier")


def unseen_updates(rng, count=64):
    """Deduplicate by observed arithmetic, without importing solver expressions."""
    probes = list(itertools.product((-13, -2, 0, 1, 7, 2**63 - 1, -(2**63)), repeat=2))

    def fingerprint(code):
        return tuple(merge(code, s, x) for s, x in probes)

    used = {fingerprint(code) for code in range(9)}
    for operation in _INSTRUCTIONS:
        used.add(tuple(signed(operation(s, x)) for s, x in probes))
        used.add(tuple(signed(operation(x, s)) for s, x in probes))
    codes = list(itertools.product(range(6), range(2), range(2), range(6), range(2), range(2)))
    rng.shuffle(codes)
    for code in codes:
        outputs = fingerprint(code)
        if outputs in used or len(set(outputs)) < 6:
            continue
        if not any(merge(code, s, x) != merge(code, 0, x) for s, x in probes):
            continue
        if not any(merge(code, s, x) != merge(code, s, 0) for s, x in probes):
            continue
        used.add(outputs)
        yield code
        count -= 1
        if not count:
            return
    raise ValueError("Too few distinct update functions")


def exam(seed, training, excluded=()):
    rng = random.Random(seed)
    used = {_signature(t) for t in training} | set(excluded)
    prior = list(historical())
    used.update(_signature(t) for t in prior)
    for task in prior:
        yield "regression", task.kind, _signature(task), task
    # Draw independently after curriculum and controller admission are closed.
    reserved = tomorrow.exclusions([ROOT / "bootstrap"])
    remaining = {kind: 10 for kind in tomorrow_tasks.FRONTIER}
    for batch in range(10):
        for task in tomorrow_tasks.generate(seed + batch, reserved, unit=60 if batch == 0 else 12):
            if task.suite != "frontier" or not remaining[task.kind]:
                continue
            key = _signature(task)
            if key in used:
                continue
            used.add(key)
            reserved.add(task.fingerprint)
            remaining[task.kind] -= 1
            yield "fresh", task.kind, key, task
        if not any(remaining.values()):
            break
    else:
        raise ValueError("Too few unique challenges")
    for _ in range(2):
        for source in training:
            for formula in rng.sample(range(8, 24), 16):
                task = replace(source, formula=formula)
                key = _signature(task)
                if key not in used:
                    used.add(key)
                    yield "changed_deposit", task.family, key, task
                    break
            else:
                raise ValueError("Duplicate transfer task")
    for _ in range(12):
        for family in FAMILIES:
            task = distinct(rng, family, used, practice=False)
            yield "new_contract", family, _signature(task), task
    # Hold the update arithmetic itself out of both practice libraries.
    for combine in (5, 6, 7, 8):
        for family in ("ledger", "sessions", "stripes", "buckets") * 2:
            for _ in range(1000):
                task = replace(
                    _contract(family, rng), formula=rng.randrange(8, 24), shifted=True, combine=combine
                )
                key = _signature(task)
                if key not in used:
                    used.add(key)
                    yield "new_update", family, key, task
                    break
            else:
                raise ValueError("Insufficient independent updates")

    for family, code in zip(
        ("ledger", "sessions", "stripes", "buckets") * 16, unseen_updates(rng), strict=True
    ):
        for _ in range(1000):
            task = replace(_contract(family, rng), formula=rng.randrange(8, 24), shifted=True, combine=code)
            key = _signature(task)
            if key not in used:
                used.add(key)
                yield "unseen", family, key, task
                break
        else:
            raise ValueError("Insufficient independent tasks")


def private(seed):
    rng = random.Random(seed)
    yield from tomorrow_tasks.private_probes(seed)
    # Force long-lived, interleaved cells, reset boundaries and rare collisions.
    for sign in (-1, 1):
        yield tuple((rng.choice([-74, -1, 0, 9, 83]), sign * rng.randint(40, 100000)) for _ in range(313))
    yield tuple((23, rng.randint(-20, 25)) for _ in range(351))
    for swap in (False, True):
        for _ in range(2):
            # Visit both sides of unknown boundaries repeatedly in a small set
            # of interleaved accounts. Include long uninterrupted histories.
            keys = rng.sample(range(-1024, 1024), 3)
            values = list(range(-38, 39)) * 6
            rng.shuffle(values)
            values += [rng.randrange(40, 100000) for _ in range(180)]
            rows = [(rng.choice(keys), value) for value in values]
            yield tuple((b, a) if swap else (a, b) for a, b in rows)
    yield tuple((rng.randint(-(10**9), 10**9), rng.randint(100, 10**9)) for _ in range(733))
    yield tuple((i * 97, 2**30 - i * 97) for i in range(147))
    for k in (3, 7, 17, 29):
        yield tuple(((-1) ** i * k * i + 4, rng.randrange(-128, 128)) for i in range(65))
