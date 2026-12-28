"""Induce stream programs from packed observations. No target identifiers.

Infer unknown pair predicates directly from constraints on outputs. Search
integer expressions by observational equivalence, restarting on refutation.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .behavior import CROSS_CHECK, WITNESS, execute
from .induction import _observe, counterexample, from_examples
from .pipeline import Pipeline, wrap
from .relational import (
    ANCHOR,
    CARRY,
    CMP,
    IDENTITY,
    OPS,
    STATES,
    Program,
    evaluate,
    state,
    strict_order,
)
from .verified_library import checks

# When indices are equal the other coordinates must be equal too.
REAL = sum(1 << k for k, (i, a, b) in enumerate(STATES) if i or not (a or b))


def variants(mask):
    """Rename inputs and reverse coordinate comparisons, preserving index identity."""
    for si, sa, sb, swap in itertools.product((1, -1), (1, -1), (1, -1), (False, True)):
        bits = 0
        for k, (i, a, b) in enumerate(STATES):
            if swap:
                a, b = b, a
            if (mask >> (13 + 9 * si * i + 3 * sa * a + sb * b)) & 1:
                bits |= 1 << k
        yield bits & REAL


@lru_cache(maxsize=1)
def _orders():
    # Opposite comparisons must disagree. Every strict order is determined
    # by its answers on the nine states with j < i.
    result = []
    for left in range(512):
        mask = left | sum(1 << (26 - k) for k in range(9) if not left >> k & 1)
        if strict_order(mask):
            result.append(mask)
    return tuple(result)


def _subsets(columns, width, combine):
    totals = [((0,) * width, 0)]
    for bit, values in columns:
        totals += [(tuple(map(combine, row, values)), mask | bit) for row, mask in totals]
    return totals


def inverse_fold(columns, goal, op):
    """Meet in the middle on arbitrary truth tables, modulo i64.

    Each column is the contribution of *all* j in one comparison state, for
    every i in every probe. Identical half sums are interchangeable here.
    """
    combine = OPS[op]
    inverse = OPS["sub" if op == "add" else "xor"]
    items = sorted((bit, tuple(seq)) for bit, seq in columns.items() if any(seq))
    mid = len(items) // 2
    table = {}
    for vec, mask in _subsets(items[:mid], len(goal), combine):
        table.setdefault(tuple(map(wrap, vec)), mask)
    for vec, mask in _subsets(items[mid:], len(goal), combine):
        key = tuple(wrap(inverse(t, v)) for t, v in zip(goal, vec))
        if key in table:
            return mask | table[key]
    return None


def _align(values, goal, reverse):
    """One extremal monotone alignment. Equal values can make it ambiguous."""
    matches = [False] * len(values)
    step = -1 if reverse else 1
    pos = len(goal) - 1 if reverse else 0
    for i in range(len(values))[::step]:
        if 0 <= pos < len(goal) and values[i] == goal[pos]:
            matches[i] = True
            pos += step
    if sum(matches) == len(goal):
        return tuple(matches)
    return None


def _absence(groups, target):
    """Solve exists(j, R(j,i)) == target[i] as a finite hitting set."""
    allowed = REAL
    for states, yes in zip(groups, target):
        if not yes:
            allowed &= ~states
    needed = {s & allowed for s, yes in zip(groups, target) if yes}
    if 0 in needed:
        return None
    mask = 0
    while needed:
        bit = max((1 << k for k in range(27)), key=lambda b: sum(bool(s & b) for s in needed))
        needed = {s for s in needed if not s & bit}
        mask |= bit
    return mask


def _literals(examples):
    # Prefer observed lengths and repeated novel values. Literal proposals
    # never include an example-specific array or a lookup by row number.
    counts = Counter()
    for rows, ys in examples.items():
        counts[len(ys)] += 1
        counts[len(rows) - len(ys)] += 1
        original = {x for row in rows for x in row}
        counts.update(y for y in ys if y not in original)
    return tuple(dict.fromkeys([0, 1, -1, 2, -2] + [v for v, freq in counts.most_common(7) if freq > 1]))


def _expressions(leaves, budget):
    """Bottom-up cost layers. Keep one representative per observed vector."""
    seen = set()
    layers = [[]]

    def admit(expr, values, layer):
        if values not in seen:
            seen.add(values)
            layers[layer].append((expr, values))
            return True
        return False

    for expr, values in leaves:
        if admit(expr, values, 0):
            yield expr, values
    for cost in itertools.count(1):
        layers.append([])
        for left in range(cost):
            right = cost - 1 - left
            for i, (x, xs) in enumerate(layers[left]):
                for j, (y, ys) in enumerate(layers[right]):
                    if type(x) is int and type(y) is int:
                        continue
                    for op, func in OPS.items():
                        if op != "sub" and (left, i) > (right, j):
                            continue
                        if budget <= 0:
                            return
                        budget -= 1
                        values = tuple(wrap(func(a, b)) for a, b in zip(xs, ys))
                        expr = (op, x, y)
                        if admit(expr, values, cost):
                            yield expr, values
        if not layers[-1]:
            return


def _row_data(examples):
    for pairs in examples:
        rows = [(i, a, b) for i, (a, b) in enumerate(pairs)]
        for row in rows:
            yield row, tuple((1 << state(other, row), other) for other in rows)


def _columns(data, term, op):
    columns = {}
    combine = OPS[op]
    for i, (outer, others) in enumerate(data):
        rows = [row for _, row in others]
        for bit, row in others:
            if bit not in columns:
                columns[bit] = [0] * len(data)
            col = columns[bit]
            col[i] = combine(col[i], evaluate(term, rows, row[0], outer=outer))
    return columns


def _fold_vector(data, op, mask, term):
    combine = OPS[op]
    k = 0 if term == 1 else ("i", "a", "b").index(term)
    values = []
    for _, others in data:
        result = IDENTITY[op]
        for bit, row in others:
            if mask & bit:
                result = combine(result, 1 if term == 1 else row[k])
        values.append(wrap(result))
    return tuple(values)


def _ordered(examples, values, orders):
    cursor = 0
    for rows, goal in examples.items():
        n = len(rows)
        if sorted(values[cursor : cursor + n]) != sorted(goal):
            return None
        cursor += n
    for order in orders:
        cursor = 0
        permutation = Program("i", order=order)
        for rows, goal in examples.items():
            indices = permutation.run(rows)
            if tuple(values[cursor + k] for k in indices) != goal:
                break
            cursor += len(rows)
        else:
            return order
    return None


def _alignments(examples, values):
    for reverse in (False, True):
        start = 0
        mask = ()
        for rows, ys in examples.items():
            found = _align(values[start : start + len(rows)], ys, reverse)
            if found is None:
                break
            mask += found
            start += len(rows)
        else:
            yield mask


def _history(examples):
    # With one output per row the previous state is *observed*. A match on
    # these vectors also matches a free rollout by induction from zero.
    triples = []
    for rows, ys in examples.items():
        triples.extend((0, 0, 0) if not i else (ys[i - 1], *rows[i - 1]) for i in range(len(rows)))
    return list(zip(CARRY, zip(*triples)))


def _join(pool, expr, values, goal):
    # Close a binary root by inverting one operand instead of enumerating
    # the Cartesian square of the frontier.
    for op, bound in (("min", max(goal)), ("max", min(goal))):
        if tuple(map(OPS[op], values, itertools.repeat(bound))) == goal:
            return (op, expr, bound)
    for op, inverse in (("add", "sub"), ("sub", "add"), ("xor", "xor")):
        need = tuple(wrap(OPS[inverse](g, v)) for g, v in zip(goal, values))
        if need in pool:
            return (op, pool[need], expr)
    reverse = tuple(wrap(v - g) for v, g in zip(values, goal))
    if reverse in pool:
        return ("sub", expr, pool[reverse])


def _nonlinear(pool, goal):
    # For max, both children must be below the target, and one must
    # attain equality at every coordinate. Swap the bound for min.
    full = (1 << len(goal)) - 1
    for op, test in (("max", CMP["le"]), ("min", CMP["ge"])):
        coverage = {}
        for vector, expr in pool.items():
            if all(map(test, vector, goal)):
                hits = sum(1 << j for j, (x, y) in enumerate(zip(vector, goal)) if x == y)
                if hits:
                    coverage.setdefault(hits, expr)
        admissible = [0] * len(goal)
        for k, bits in enumerate(coverage):
            for i in range(len(goal)):
                if bits >> i & 1:
                    admissible[i] |= 1 << k
        options = list(coverage.values())
        for bits, expr in coverage.items():
            choices = (1 << len(options)) - 1
            missing = full ^ bits
            while missing and choices:
                low = missing & -missing
                choices &= admissible[low.bit_length() - 1]
                missing ^= low
            if choices:
                return op, expr, options[(choices & -choices).bit_length() - 1]
    # Multiplication has no unique inverse. Try small left subtrees,
    # rejecting on one discriminating coordinate before a full check.
    p = max(range(len(goal)), key=lambda i: abs(goal[i]))
    for left, x in itertools.islice(pool.items(), 48):
        for right, y in pool.items():
            if wrap(left[p] * right[p]) == goal[p] and all(
                wrap(a * b) == t for a, b, t in zip(left, right, goal)
            ):
                return "mul", x, y


@dataclass(frozen=True)
class Fit:
    plan: Program | None
    expressions: int
    inversions: int


def induce(observed, *, relations=(), terms=(), budget=12000, deep=True):
    """Single synthesis round. Only the caller's observations are visible."""
    if not observed or budget < 1:
        raise ValueError("Provide observations and a positive search budget")
    examples = {x: _observe(observed.__getitem__, x) for x in observed}
    if not any(examples):
        raise ValueError("Need at least one nonempty input")
    data = tuple(_row_data(examples))
    goal = tuple(itertools.chain.from_iterable(examples.values()))
    full = len(goal) == len(data)
    local = [(name, tuple(row[k] for row, _ in data)) for k, name in enumerate(("i", "a", "b"))]
    local += [("n", tuple(len(other) for _, other in data))]
    local += [(v, (v,) * len(data)) for v in _literals(examples)]
    masks = tuple(dict.fromkeys(itertools.chain.from_iterable(zip(*(variants(r) for r in relations)))))
    orders = tuple(dict.fromkeys([m for m in masks if strict_order(m)] + list(_orders())))
    count = inversions = 0
    groups = tuple(sum({bit for bit, _ in others}) for _, others in data)
    aligned = {}

    def match(expr, values):
        nonlocal count
        count += 1
        if full:
            if values == goal:
                return Program(expr)
            order = _ordered(examples, values, orders)
            if order is not None:
                return Program(expr, order=order)
        else:
            for target in _alignments(examples, values):
                aligned.setdefault(target, expr)

    def filter_for(expr, values):
        if not aligned:
            return None
        for rhs, seq in local:
            for cmp, test in CMP.items():
                target = tuple(map(test, values, seq))
                if target in aligned:
                    return Program(aligned[target], (cmp, expr, rhs))
        return None

    for expr, values in local:
        if plan := match(expr, values):
            return Fit(plan, count, inversions)
    if not full:
        for expr, values in local:
            if plan := filter_for(expr, values):
                return Fit(plan, count, inversions)
        for target, expr in aligned.items():
            for cmp, bits in (("eq", tuple(not x for x in target)), ("ne", target)):
                mask = _absence(groups, bits)
                if mask is not None:
                    return Fit(Program(expr, (cmp, ("fold", "add", mask, 1), 0)), count, inversions)

    # Reuse a learned predicate in a new context, including a different
    # accumulator and payload. Reserve search capacity for fresh derivations.
    learned = []
    for mask in masks[:32]:
        for op, term in itertools.product(IDENTITY, (1, "a", "b", "i")):
            if op != "add" and term == 1:
                continue
            expr = ("fold", op, mask, term)
            values = _fold_vector(data, op, mask, term)
            if plan := match(expr, values) or filter_for(expr, values):
                return Fit(plan, count, inversions)
            learned.append((expr, values))

    if full:
        for op, term in itertools.product(("add", "xor"), (1, "a", "b", "i", *terms[:8])):
            inversions += 1
            mask = inverse_fold(_columns(data, term, op), goal, op)
            if mask is not None:
                return Fit(Program(("fold", op, mask, term)), count, inversions)

    # Enumerate local syntax first, injecting learned nonlocal terms as
    # additional leaves. Keep the two frontiers separate so reuse cannot
    # crowd out short scalar programs.
    pool = {}
    leaves = local + (_history(examples) if full else [])
    if full:
        for expr, values in leaves + learned:
            pool.setdefault(values, expr)
        for values, expr in pool.items():
            if root := _join(pool, expr, values, goal):
                return Fit(Program(root), count, inversions)
    # Share the same expansion budget between the broad frontier and
    # deeper compositions of the two current inputs and the running state.
    focused = [(x, v) for x, v in leaves if x in ("a", "b", "prev")]
    share = budget // 2 if full and deep else 0
    frontier = _expressions(leaves, budget - share)
    if share:
        frontier = itertools.chain(frontier, _expressions(focused, share))
    for expr, values in frontier:
        count += 1
        if full:
            if values == goal:
                return Fit(Program(expr), count, inversions)
            pool.setdefault(values, expr)
            if root := _join(pool, expr, values, goal):
                return Fit(Program(root), count, inversions)
        else:
            for target in _alignments(examples, values):
                aligned.setdefault(target, expr)
            if plan := filter_for(expr, values):
                return Fit(plan, count, inversions)
    if full and deep and (root := _nonlinear(pool, goal)):
        return Fit(Program(root), count, inversions)
    return Fit(None, count, inversions)


@dataclass(frozen=True)
class Result:
    plan: Program | Pipeline | None
    questions: int
    attempts: tuple
    reason: str


def _intervene(observe):
    """Which neighbors can affect the answer at a fixed row?

    Use both orders and different magnitudes to expose accidental cancellation.
    Self membership is unobservable by removing the other row, so try both.
    The answers generate hypotheses only. All will participate in validation.
    """
    mask = 0
    for a, b in ((17, -29), (-11, 41)):
        pivot = (a, b)
        alone = observe((pivot,))
        if len(alone) != 1:
            return ()
        for x, y in itertools.product((-1, 0, 1), repeat=2):
            other = (a + 7 * x, b + 13 * y)
            for i, rows in enumerate(((pivot, other), (other, pivot))):
                output = observe(rows)
                if len(output) != 2:
                    return ()
                if output[i] != alone[0]:
                    mask |= 1 << state((1 - i, *other), (i, *pivot))
    return (mask, mask | (1 << 13))


def _scalar(samples, names, budget):
    goal = tuple(y for _, y in samples)
    leaves = list(zip(names, zip(*(x for x, _ in samples))))
    leaves += [(v, (v,) * len(goal)) for v in (0, 1, -1, 2, -2)]
    if len(set(goal)) == 1:
        return goal[0], 1
    pool = {}
    for count, (expr, values) in enumerate(_expressions(leaves, budget), 1):
        pool[values] = expr
        if values == goal:
            return expr, count
        if result := _join(pool, expr, values, goal):
            return result, count
    return None, len(pool)


def _decompose(observe, examples, budget):
    """Infer an unknown edge function, then solve its incidence matrix.

    Singleton results supply the base term. In two-row experiments the
    residual at each endpoint isolates one directed interaction. Zero can
    mean a zero weight or an absent edge. Try both interpretations, then
    require that the effects superpose on the full examples.
    """
    base_samples = []
    effects = []
    for row in WITNESS + CROSS_CHECK:
        ys = observe((row,))
        if len(ys) != 1:
            return Fit(None, 0, 0)
        base_samples.append((row, ys[0]))
    for (x, u), (y, v) in zip(base_samples, base_samples[1:] + base_samples[:1]):
        ys = observe((x, y))
        if len(ys) != 2:
            return Fit(None, 0, 0)
        for args, delta in ((x + y, wrap(ys[0] - u)), (y + x, wrap(ys[1] - v))):
            effects.append((args, delta))
    nonzero = [pair for pair in effects if pair[1]]
    if not nonzero:
        return Fit(None, 0, 0)
    base, cost = _scalar(base_samples, ("a", "b"), budget)
    if base is None:
        return Fit(None, cost, 0)
    goal = tuple(wrap(y - v) for rows, ys in examples.items() for y, v in zip(ys, Program(base).run(rows)))
    inversions = 0
    for samples in (effects, nonzero) if effects != nonzero else (effects,):
        term, steps = _scalar(samples, (*ANCHOR, "a", "b"), budget)
        cost += steps
        if term is None:
            continue
        columns = _columns(tuple(_row_data(examples)), term, "add")
        columns.pop(1 << 13, None)
        mask = inverse_fold(columns, goal, "add")
        inversions += 1
        if mask is not None:
            fold = ("fold", "add", mask, term)
            return Fit(Program(fold if base == 0 else ("add", base, fold)), cost, inversions)
    return Fit(None, cost, inversions)


def _stress(seed):
    yield from checks(seed)
    # Small integers and isolated extrema miss branches exposed by wrapped
    # products. Include independent wide values and mixed-width operands.
    rng = random.Random(seed)
    for bits in (32, 63, 63):
        yield tuple(
            (rng.randrange(-(1 << bits), 1 << bits), rng.randrange(-(1 << 63), 1 << 63)) for _ in range(19)
        )
    for x, y in itertools.product((-1, 0, 1), repeat=2):
        yield ((3, 5), (3 + x, 5 + y))
    # Exercise multiple size regimes, even when the candidate never reads n.
    for n in (2**7, 2**8):
        yield tuple(((i * 17 + seed) % 29 - 14, (i * 23 - seed) % 37 - 18) for i in range(n))


def discover(
    ask,
    rigc,
    *,
    relations=(),
    terms=(),
    primitives=None,
    seed=1907,
    rounds=8,
    budget=12000,
    legacy=False,
    fallback=True,
    active=True,
):
    """Learn from a trusted function, with a bounded falsification loop.

    Shrinking spends at most 32 probes per attempt. Retain every response for
    verification, including probes made while minimizing counterexamples.
    """
    if not 1 <= rounds <= 32:
        raise ValueError("Invalid round limit")
    seen = {}

    def observe(rows):
        if rows not in seen:
            seen[rows] = _observe(ask, rows)
        return seen[rows]

    examples = {x: observe(x) for x in (WITNESS, CROSS_CHECK)}
    trace = []
    probed = False
    for _ in range(rounds):
        fast, expanded = None, 0
        if primitives is not None and not legacy:
            from .primitives import match

            fast, expanded = match(primitives, examples)
        fit = None if legacy or fast else induce(examples, relations=relations, terms=terms, budget=budget)
        plan = fast or (fit and fit.plan)
        added = ()
        if (
            fit
            and plan is None
            and active
            and not probed
            and all(len(x) == len(y) for x, y in examples.items())
        ):
            probed = True
            added = _intervene(observe)
            if added:
                relations = added + tuple(relations)
                extra = induce(examples, relations=relations, budget=1)
                fit = Fit(extra.plan, fit.expressions + extra.expressions, fit.inversions + extra.inversions)
                plan = extra.plan
                if plan is None:
                    edge = _decompose(observe, examples, budget)
                    fit = Fit(edge.plan, fit.expressions + edge.expressions, fit.inversions + edge.inversions)
                    plan = edge.plan
                    if plan is not None:
                        terms = tuple(f[3] for f in plan.folds()) + terms
        if plan is None and (fallback or legacy):
            plan = from_examples(examples).plan
        record = {
            "proposal": plan.key if plan else None,
            "expressions": fit.expressions if fit else 0,
            "inversions": fit.inversions if fit else 0,
        }
        if expanded:
            record.update(primitive_expressions=expanded, primitive_match=fast is not None)
        if added:
            record["intervention"] = added
        trace.append(record)
        if plan is None:
            return Result(None, len(seen), tuple(trace), "no fit")
        if any(plan.run(x) != y for x, y in examples.items()):
            raise RuntimeError("Induction disagrees with interpreter")
        bad = next((x for x, y in seen.items() if plan.run(x) != y), None)
        if bad is None:
            failure = counterexample(plan, observe, seed=seed, limit=32)
            bad = failure.probe if failure else None
        if bad is None:
            bad = next((x for x in _stress(seed) if plan.run(x) != observe(x)), None)
        if bad is not None:
            record["counterexample"] = bad
            examples[bad] = seen[bad]
            continue
        if execute(plan, tuple(seen), rigc) != tuple(seen.values()):
            return Result(None, len(seen), tuple(trace), "native mismatch")
        return Result(plan, len(seen), tuple(trace), "native match")
    return Result(None, len(seen), tuple(trace), "refinement limit")
