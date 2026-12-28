"""Identify hidden memory from a trusted sequence oracle using isolated writes."""

from __future__ import annotations

import random
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from dataclasses import field as data_field
from functools import lru_cache, reduce
from itertools import islice

from . import state_evidence
from .behavior import CROSS_CHECK, WITNESS, execute
from .induction import _observe
from .packed_search import Lanes
from .pipeline import MAX, MIN
from .relational import OPS
from .state_ir import LIMIT, Machine, Memory, evaluate

MAX_ROUNDS = 5


@dataclass(frozen=True)
class Result:
    plan: Machine | None
    questions: int
    attempts: tuple
    reason: str


def _expressions(rows, names, depth):
    """Enumerate expression DAGs by cost, merging equal observation columns."""
    lanes = Lanes(len(rows))
    seen = set()
    shells = []
    for n in range(depth + 1):
        layer = []
        if n == 0:
            pairs = [(lanes.pack(col), var) for col, var in zip(zip(*rows), names, strict=True)]
            pairs.append((0, 0))
        else:
            pairs = (
                (lanes.ops[op](a, b), (op, x, y))
                for l in range(n)
                for a, x in shells[l]
                for b, y in shells[n - 1 - l]
                for op in OPS
                if op == "sub" or a <= b
            )
        for signature, expr in pairs:
            if signature not in seen:
                seen.add(signature)
                layer.append((signature, expr))
                yield signature, expr
        shells.append(layer)


def _deposit(samples, stats):
    rows = tuple(samples)
    target = Lanes(len(rows)).pack(samples.values())
    for signature, expr in _expressions(rows, ("a", "b"), 3):
        stats["expressions"] += 1
        if signature == target:
            return expr
    return None


@lru_cache(maxsize=1)
def _updates():
    rng = random.Random(301)
    probes = tuple((rng.randint(MIN, MAX), rng.randint(MIN, MAX)) for _ in range(32))
    return tuple(e for _, e in _expressions(probes, ("s", "x"), 2) if isinstance(e, tuple))


def _addresses():
    yield 0, 0
    for expr in ("a", "b", "i", *((op, "a", "b") for op in OPS)):
        if expr != "i":
            yield expr, 0
        for width in range(2, LIMIT + 1):
            yield expr, width


def _groups(events, expr, width):
    groups = []
    for stream in events:
        cells = {}
        for i, event in enumerate(stream):
            a, b, x, y = event
            addr = evaluate(expr, {"a": a, "b": b, "i": i})
            key = addr % width if width else addr
            if key not in cells:
                # A cell's first write must equal its isolated deposit.
                if x != y:
                    return None
                cells[key] = []
            cells[key].append(event)
        groups.extend(cell for cell in cells.values() if len(cell) > 1)
    return groups


def _cuts(groups):
    yield None, groups
    # A reset at an event is impossible if its result differs from the
    # singleton result. Use that constraint to bound the candidate thresholds.
    for field, name in enumerate(("a", "b")):
        values = [e[field] for g in groups for e in g[1:] if e[2] != e[3]]
        if not values:
            continue
        lo, hi = min(values), max(values)
        for cmp, ks in (
            ("lt", range(min(lo, LIMIT), -LIMIT - 1, -1)),
            ("ge", range(max(hi + 1, -LIMIT), LIMIT + 1)),
        ):
            seen = set()
            for k in ks:
                breaks = tuple(
                    (i, j)
                    for i, g in enumerate(groups)
                    for j, e in enumerate(g)
                    if j and ((e[field] < k) == (cmp == "lt"))
                )
                if not breaks or breaks in seen:
                    continue
                seen.add(breaks)
                pieces = []
                for group in groups:
                    part = [group[0]]
                    for e in group[1:]:
                        if (e[field] < k) == (cmp == "lt"):
                            if len(part) > 1:
                                pieces.append(part)
                            part = []
                        part.append(e)
                    if len(part) > 1:
                        pieces.append(part)
                yield (name, cmp, k), pieces


def _retention(groups, step):
    # Until something expires, every consecutive pair must satisfy the
    # transition. A contradiction bounds the lifetime by its zero-based index.
    conflict = None
    for group in groups:
        for i in range(1, len(group)):
            _, _, x, y = group[i]
            if step(group[i - 1][3], x) != y:
                if i == 1:
                    return None
                if conflict is None or i < conflict[0]:
                    conflict = (i, group)
                break
    if conflict is None:
        return 0
    i, group = conflict

    def answer(g, j, width):
        return reduce(step, (e[2] for e in g[j - width + 1 : j + 1]))

    for w in range(min(i, LIMIT), 1, -1):
        if answer(group, i, w) != group[i][3]:
            continue
        if all(answer(g, j, w) == g[j][3] for g in groups for j in range(w, len(g))):
            return w
    return None


def _ranks(groups):
    # Learn a read position for every occupancy. Ties leave an interval of
    # possible answers. No fitted curve or default for unseen occupancies.
    for width in range(2, min(LIMIT, max(map(len, groups))) + 1):
        low = [0] * width
        high = list(range(width))
        for group in groups:
            for j, (_, _, _, out) in enumerate(group):
                data = sorted(e[2] for e in group[max(0, j - width + 1) : j + 1])
                n = len(data) - 1
                low[n] = max(low[n], bisect_left(data, out))
                high[n] = min(high[n], bisect_right(data, out) - 1)
                if low[n] > high[n]:
                    break
            else:
                continue
            break
        else:
            if low == high:
                return tuple(low)
    return None


def _priorities(known, strategy):
    """Reuse a transition even when every other part of its controller changes."""
    if strategy not in ("whole", "simple", "parts", "gated", "adaptive"):
        raise ValueError("Invalid memory reuse strategy")
    if strategy == "whole" or not known:
        return ()
    # Try all binary one-operation interactions for either schedule. Fill the
    # same number of extra slots from practice or plain enumeration order.
    updates = _updates()
    basic = tuple(e for e in updates if set(e[1:]) == {"s", "x"})
    counts = Counter(
        m.update for m in known if not m.ranked and m.update not in basic and m.update in updates
    )
    n = min(len(counts), 8)
    if strategy == "simple":

        def uses(e):
            if not isinstance(e, tuple):
                return {e}
            return uses(e[1]) | uses(e[2])

        extra = tuple(islice((e for e in updates if e not in basic and uses(e) == {"s", "x"}), n))
    else:
        extra = tuple(e for e, _ in counts.most_common(n))
    return basic + extra


def _schedule(groups, priorities):
    # Test several resets before exhausting the transition space for the first.
    # Preserve the remaining work and never charge twice for the same trial.
    cuts = _cuts(groups)
    if priorities:
        deferred = []
        for reset, pieces in islice(cuts, 6):
            yield reset, pieces, True, priorities
            deferred.append((reset, pieces))
        tail = tuple(e for e in _updates() if e not in priorities)
        for reset, pieces in deferred:
            yield reset, pieces, False, tail
    for reset, pieces in cuts:
        yield reset, pieces, True, _updates()


class _Exhausted(Exception):
    pass


def _guided(groups, facts, stats, budget, priorities, indexed):
    """Try a transition across cuts only if it can explain every forced pair."""

    def charge(kind):
        if stats["transitions"] >= budget:
            raise _Exhausted
        stats["transitions"] += 1
        stats[kind] = stats.get(kind, 0) + 1

    # A sorted read on two events can return only one of the deposits.
    if all(y in (s, x) for s, x, y in facts) and state_evidence.possible_rank(groups):
        for reset, pieces in _cuts(groups):
            if pieces:
                charge("rank_trials")
                stats["partitions"] += 1
                if ranks := _ranks(pieces):
                    stats["route"] = "rank"
                    return reset, len(ranks), ("rank", ranks)

    def try_update(expr):
        def step(s, x):
            return evaluate(expr, {"s": s, "x": x})

        charge("screens")
        if any(step(s, x) != y for s, x, y in facts) or not state_evidence.third_writes(groups, step):
            stats["contradictions"] = stats.get("contradictions", 0) + 1
            return None
        # The first full check is included in this trial. Every additional
        # reset hypothesis costs a separate trial, even for an old rule.
        for i, (reset, pieces) in enumerate(_cuts(groups)):
            if not pieces:
                continue
            if i:
                charge("extra_cuts")
            stats["partitions"] += 1
            width = _retention(pieces, step)
            if width is not None:
                return reset, width, expr
        return None

    for expr in priorities:
        if result := try_update(expr):
            stats["priority_hit"] = True
            stats["route"] = "priority"
            return result
    if priorities:
        stats["abandoned"] = stats.get("abandoned", 0) + 1
    stats["route"] = "explore"
    updates = _updates()
    candidates = state_evidence.explore(updates, facts, charge) if indexed else updates
    for expr in candidates:
        if expr not in priorities and (result := try_update(expr)):
            return result
    return None


def _infer(value, examples, stats, budget, known, priorities, strategy):
    events = []
    for rows, ys in examples.items():
        events.append(
            [(a, b, evaluate(value, {"a": a, "b": b}), y) for (a, b), y in zip(rows, ys, strict=True)]
        )
    if not any(x != y for stream in events for _, _, x, y in stream):
        return None
    # A bad first write rules out every controller using that address.
    # Cache the ordinary address checks so the later search shares them.
    partitions = {}

    def partition(address, modulus):
        key = address, modulus
        if key not in partitions:
            stats["addresses"] += 1
            partitions[key] = _groups(events, address, modulus)
        return partitions[key]

    for memory in known:
        if strategy in ("gated", "adaptive") and not partition(memory.address, memory.modulus):
            stats["skipped_controllers"] = stats.get("skipped_controllers", 0) + 1
            continue
        if stats["transitions"] >= budget:
            return None
        stats["transitions"] += 1
        plan = Machine(value, memory)
        stats["reuse_trials"] += 1
        if all(plan.run(rows) == ys for rows, ys in examples.items()):
            stats["reuse_hit"] = True
            return plan
    # Coarsening a key (e.g. modulo 12 to modulo 3) can also satisfy the
    # first-write check. Prefer partitions that explain isolated responses
    # with a genuinely new cell rather than spurious resets.
    candidates = []
    for address, modulus in _addresses():
        groups = partition(address, modulus)
        if groups:
            unexplained = sum(x == y for g in groups for _, _, x, y in g[1:])
            candidates.append((unexplained, address, modulus, groups))
    for _, address, modulus, groups in sorted(candidates, key=lambda row: row[0]):
        if strategy in ("gated", "adaptive"):
            facts = state_evidence.witnesses(groups)
            stats["witnesses"] = len(facts)
            if facts:
                try:
                    fit = _guided(groups, facts, stats, budget, priorities, strategy == "adaptive")
                except _Exhausted:
                    return None
                if fit is not None:
                    return Machine(value, Memory(address, modulus, *fit))
                continue
            # No discriminating second writes. Do not infer a conflict.
            stats["route"] = "uncertain"
        for reset, pieces, first, updates in _schedule(groups, priorities):
            if not pieces:
                continue
            if first:
                if stats["transitions"] >= budget:
                    return None
                stats["partitions"] += 1
                stats["transitions"] += 1
                if ranks := _ranks(pieces):
                    return Machine(value, Memory(address, modulus, reset, len(ranks), ("rank", ranks)))
            for update in updates:
                if stats["transitions"] >= budget:
                    return None
                stats["transitions"] += 1

                def step(s, x, expr=update):
                    return evaluate(expr, {"s": s, "x": x})

                w = _retention(pieces, step)
                if w is not None:
                    stats["priority_hit"] = update in priorities
                    return Machine(value, Memory(address, modulus, reset, w, update))
    return None


def _experiments(rng):
    # Isolate each coordinate in turn, then vary both together. Long runs
    # distinguish a permanent state from the largest bounded buffer.
    yield WITNESS
    yield CROSS_CHECK
    for sign in (1, -1):
        for swap in (False, True):
            pairs = [(sign * 61, sign * rng.randint(35, 400)) for _ in range(2 * LIMIT + 5)]
            pairs.extend((sign * 61, v) for v in range(-LIMIT - 1, LIMIT + 2))
            yield tuple((b, a) if swap else (a, b) for a, b in pairs)
            anchor = sign * (MAX - 81)
            wide = [(anchor, rng.randint(-(2**50), 2**50)) for _ in range(LIMIT + 3)]
            yield tuple((b, a) if swap else (a, b) for a, b in wide)
    for bound in (8, 1000, MAX):
        yield tuple((rng.randint(-bound, bound), rng.randint(-bound, bound)) for _ in range(105))


def _challenge(seed):
    rng = random.Random(seed)
    yield ()
    for n in (3, 15, 51, 127, 193):
        yield tuple((rng.randint(MIN, MAX), rng.randint(MIN, MAX)) for _ in range(n))
    edge = (MIN, MAX, 0, 1, -1, MIN + 1, MAX - 1)
    yield tuple((a, b) for a in edge for b in edge)
    # Force reuse even for a sparse key, and visit both sides of each possible cut.
    for swap in (False, True):
        pairs = [(rng.choice(edge), rng.choice(edge)) for _ in range(81)]
        pairs.extend((37, rng.randint(33, 1300)) for _ in range(2 * LIMIT + 3))
        for x in range(-LIMIT - 1, LIMIT + 2):
            pairs.extend([(59, 37), (59, x), (-60, -43), (-60, x)])
        yield tuple((b, a) if swap else (a, b) for a, b in pairs)


def _persistence(plan, pairs):
    """Hold input history constant except for one write. Try to preserve
    its effect past every representable eviction time, including on overflow.
    """
    if plan.memory.ranked:
        return
    by_value = {evaluate(plan.value, {"a": a, "b": b}): (a, b) for a, b in pairs}
    if len(by_value) < 2:
        return
    values = sorted(by_value)
    # Try both extremes and the neighbouring pair with an odd difference.
    left, right = values[0], values[-1]
    if left % 2 == right % 2:
        right = next((v for v in reversed(values) if v % 2 != left % 2), right)
    starts = (by_value[left], by_value[right])
    suffix = []
    step = plan.memory.step
    for i in range(LIMIT + 1):
        for j in range(len(values)):
            v = values[(j + i) % len(values)]
            x, y = step(left, v), step(right, v)
            if x != y:
                left, right = x, y
                suffix.append(by_value[v])
                break
        else:
            break
    if len(suffix) > 1:
        for first in starts:
            yield (first, *suffix)


def _boundaries(plan, rng):
    """Try to make every possible reset observable, even for an absorbing update."""
    m = plan.memory

    def deposit(row):
        return evaluate(plan.value, dict(zip(("a", "b"), row, strict=True)))

    def visible(prior, target):
        s, x = deposit(prior), deposit(target)
        if m.ranked:
            return sorted((s, x))[m.update[1][1]] != x
        return m.step(s, x) != x

    # Time stripes can batch all the primers followed by all the targets.
    stride = m.modulus if m.address == "i" else 1
    for field in (0, 1):

        def pair(v, other, swap=field):
            return (other, v) if swap else (v, other)

        primers = {}
        if m.modulus and m.address != "i":
            for _ in range(32 * m.modulus):
                row = pair(rng.randint(-10000, 10000), rng.randint(-10000, 10000))
                primers.setdefault(m.cell(*row, 0), []).append(row)
        values = list(range(-LIMIT - 1, LIMIT + 2))
        rng.shuffle(values)
        trials = []
        for v in values:
            for other in (rng.randint(40, 10000), rng.randint(-10000, -40)):
                target = pair(v, other)
                if m.modulus and m.address != "i":
                    choices = primers.get(m.cell(*target, 0), [target])
                elif m.address in ("a", "b") and ("a", "b")[field] == m.address:
                    choices = [pair(v, -other), target]
                elif not m.modulus and isinstance(m.address, tuple):
                    swapped = target[::-1]
                    choices = [target]
                    if m.cell(*target, 0) == m.cell(*swapped, 0):
                        choices.append(swapped)
                else:
                    choices = [pair(k, other) for k in (47, -47, MAX, MIN, 0, other - 1)]
                prior = next((p for p in choices if visible(p, target)), choices[0])
                trials.append((prior, target))
        rows = []
        for start in range(0, len(trials), stride):
            batch = trials[start : start + stride]
            before, after = zip(*batch, strict=True)
            rows.extend(before)
            rows.extend([before[0]] * (stride - len(batch)))
            rows.extend(after)
        yield tuple(rows)


def _collisions(plan, seed):
    """Make long histories for the proposed address, even for rarely reused keys."""
    memory = plan.memory
    rng = random.Random(seed)

    def row():
        a, b = rng.randint(MIN, MAX), rng.randint(MIN, MAX)
        if memory.reset:
            name, cmp, _ = memory.reset
            force = abs(a if name == "a" else b) or LIMIT + 1
            force = max(LIMIT + 1, min(MAX, force)) * (1 if cmp == "lt" else -1)
            if name == "a":
                a = force
            else:
                b = force
        return a, b

    if memory.address == "i":
        yield tuple(row() for _ in range(memory.modulus * (LIMIT + 3)))
        yield from _boundaries(plan, rng)
        return
    a, b = row()
    key = memory.cell(a, b, 0)
    pairs = []
    for _ in range(6000):
        x, y = row()
        if not memory.modulus:
            if memory.address == "a":
                x = a
            elif memory.address == "b":
                y = b
        if memory.cell(x, y, 0) == key:
            pairs.append((x, y))
        if len(pairs) == 2 * LIMIT + 7:
            break
    if len(pairs) > 1:
        yield tuple(pairs)
        yield from _persistence(plan, pairs)
    yield from _boundaries(plan, rng)


@dataclass
class _Session:
    question_budget: int | None
    observations: dict = data_field(default_factory=dict)
    attempts: list = data_field(default_factory=list)

    def finish(self, reason, plan=None):
        return Result(plan, len(self.observations), tuple(self.attempts), reason)


def solve(ask, rigc, *, known=(), budget=80000, seed=713, strategy="adaptive", question_budget=None):
    """The solver receives no task name, reference program or private probes."""
    if type(budget) is not int or not 1 <= budget <= 500000 or len(known) > 64:
        raise ValueError("Invalid memory search budget")
    if question_budget is not None and (type(question_budget) is not int or question_budget < 1):
        raise ValueError("Invalid teacher question budget")
    session = _Session(question_budget)
    try:
        return _solve(ask, rigc, known, budget, seed, strategy, session)
    except _Exhausted:
        return session.finish("question budget exhausted")


def _solve(ask, rigc, known, budget, seed, strategy, session):
    priorities = _priorities(known, strategy)
    observations, finish = session.observations, session.finish

    def observe(rows):
        if rows not in observations:
            if session.question_budget is not None and len(observations) >= session.question_budget:
                raise _Exhausted
            observations[rows] = _observe(ask, rows)
        return observations[rows]

    rng = random.Random(seed)
    samples = {}
    for pair in (*WITNESS, *CROSS_CHECK, *((rng.randint(MIN, MAX), rng.randint(MIN, MAX)) for _ in range(9))):
        y = observe((pair,))
        if len(y) != 1:
            return finish("not row preserving")
        samples[pair] = y[0]
    examples = {}
    for rows in _experiments(rng):
        y = observe(rows)
        if len(y) != len(rows):
            return finish("not row preserving")
        if rows[0] in samples and samples[rows[0]] != y[0]:
            return finish("noncausal first write")
        examples[rows] = y
    remaining = budget
    for _ in range(MAX_ROUNDS):
        stats = {
            "addresses": 0,
            "partitions": 0,
            "expressions": 0,
            "transitions": 0,
            "reuse_trials": 0,
            "reuse_hit": False,
        }
        session.attempts.append(stats)
        value = _deposit(samples, stats)
        if value is None:
            return finish("no deposit")
        plan = _infer(value, examples, stats, remaining, known, priorities, strategy)
        if stats["reuse_hit"]:
            stats["route"] = "whole"
        remaining -= stats["transitions"]
        if plan is None:
            return finish("budget exhausted" if not remaining else "no memory fit")
        stats["proposal"] = plan.key
        if any(plan.run(rows) != ys for rows, ys in examples.items()):
            raise RuntimeError("Inferred memory and interpreter disagree")
        audits = (*observations, *_collisions(plan, seed + 2), *_challenge(seed + 1))
        failure = next((rows for rows in audits if plan.run(rows) != observe(rows)), None)
        if failure is not None:
            if len(failure) != len(observe(failure)):
                return finish("not row preserving")
            stats["counterexample_length"] = len(failure)
            for pair, y, true in zip(failure, plan.run(failure), observe(failure), strict=True):
                if y != true:
                    isolated = observe((pair,))
                    if len(isolated) != 1:
                        return finish("not row preserving")
                    samples[pair] = isolated[0]
                    break
            examples[failure] = observe(failure)
            continue
        actual = execute(plan, tuple(observations), rigc)
        if actual != tuple(observations.values()):
            return finish("native mismatch")
        return finish("native match", plan)
    return finish("refinement limit")
