"""Bounded inference from prompt scores and public examples, with native verification."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .behavior import CROSS_CHECK, GATES, WITNESS, execute
from .induction import STOP, VOCABS, _observe, rank
from .pipeline import DEPTH, Pipeline, apply_stage

# Coarse properties, deliberately many-to-one. None names a complete program.
EFFECTS = (
    ("always", "positive", "nonnegative", "negative", "nonzero"),
    ("projection", "symmetric", "ordered"),
) + (("done", "pointwise", "permutation", "previous", "inclusive", "exclusive"),) * DEPTH
CARRY = {
    STOP: "done",
    "reverse": "permutation",
    "neg": "pointwise",
    "abs": "pointwise",
    "delta": "previous",
    "adjacent": "previous",
    "sum": "inclusive",
    "xor": "inclusive",
    "min": "inclusive",
    "max": "inclusive",
    "exclusive": "exclusive",
}


def effects(plan):
    sign = {"all": "always", "gt": "positive", "ge": "nonnegative", "lt": "negative", "ne": "nonzero"}
    kind = (
        "projection"
        if plan.value in ("a", "b")
        else ("ordered" if plan.value in ("sub", "rsub") else "symmetric")
    )
    return (
        sign[plan.gate.split(".")[-1]],
        kind,
        *(CARRY[s] for s in plan.steps),
        *(("done",) * (DEPTH - len(plan.steps))),
    )


def targets(plan):
    labels = (plan.gate, plan.value, *plan.steps, *((STOP,) * (DEPTH - len(plan.steps))))
    return tuple(
        tuple(v.index(t) for v, t in zip(vocabs, values, strict=True))
        for vocabs, values in ((VOCABS, labels), (EFFECTS, effects(plan)))
    )


PROBES = (WITNESS, CROSS_CHECK)


def lengths(vectors):
    return tuple(map(len, vectors))


def simulate(plan):
    return tuple(plan.run(p) for p in PROBES)


def signature_table():
    table = {lengths(simulate(Pipeline(g, "a"))): g for g in GATES}
    if len(table) != len(GATES):
        raise ValueError("Public examples no longer distinguish filters")
    return table


FILTERS = signature_table()


def margin(logits):
    """The weakest slot sets confidence. Scores need no probability calibration."""
    gaps = []
    for row in logits:
        best, runner_up = sorted(row, reverse=True)[:2]
        gaps.append(best - runner_up)
    return min(gaps)


def calibrate(dev):
    """Route roughly the least confident quarter of dev prompts directly to refinement."""
    margins = sorted(map(margin, dev))
    if not margins or not all(map(math.isfinite, margins)):
        raise ValueError("Invalid calibration scores")
    return margins[len(margins) // 4]


@dataclass(frozen=True)
class Decision:
    plan: Pipeline | None
    symbols: tuple[str, ...]
    native: tuple[str, ...]
    tested: int
    refined: bool
    corrected: bool
    shortcut: bool


def reason(fast, refine, ask, rigc, *, strategy="compile", threshold=None, limit=8, native_limit=8):
    """Only call refine() if needed. No compiler accepts model-authored source.

    retries checks independent full programs. compile runs native subprograms
    and memoizes their output vectors. simulate is the same pruning with
    interpreted prefixes. Every emitted program is run natively on both probes.
    """
    if strategy not in ("retries", "compile", "simulate") or not (
        1 <= limit <= 4096 and 1 <= native_limit <= 64
    ):
        raise ValueError("Invalid strategy or search budget")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("Invalid margin threshold")
    goal = tuple(_observe(ask, p) for p in PROBES)
    native = {}
    tested = set()
    symbols = ()
    refined = corrected = shortcut = False

    def finish(p=None):
        return Decision(
            p, tuple(symbols), tuple(x.key for x in native), len(tested), refined, corrected, shortcut
        )

    def run(p):
        if p not in native:
            native[p] = execute(p, PROBES, rigc)
        return native[p]

    if threshold is not None and margin(fast) >= threshold:
        first = next(rank(fast, limit=1))
        tested.add(first)
        if run(first) == goal:
            shortcut = True
            return finish(first)
        if len(tested) >= limit or len(native) >= native_limit:
            return finish()

    if refine is None:
        logits = fast
    else:
        logits, symbols = refine()
        refined = True

    vectors = {}
    if strategy != "retries":
        # No suffix can alter output cardinality. A failed gate hypothesis
        # rules out its entire subtree, independent of the expression and passes.
        first = next(rank(logits, limit=1))
        prefix = Pipeline(first.gate, first.value)

        def initial(root):
            return run(root) if strategy == "compile" else simulate(root)

        vectors[prefix] = initial(prefix)
        if lengths(vectors[prefix]) != lengths(goal):
            gate = FILTERS.get(lengths(goal))
            if gate is None:
                return finish()
            corrected = True
            logits = ([0.0 if g == gate else -1e20 for g in GATES], *logits[1:])

    for candidate in rank(logits, limit=limit):
        if candidate in tested:
            continue
        if len(tested) >= limit or len(native) >= native_limit:
            break
        tested.add(candidate)
        if strategy != "retries":
            root = Pipeline(candidate.gate, candidate.value)
            if root not in vectors:
                # Reserve a compile for the final native check.
                if strategy == "compile" and len(native) + 1 >= native_limit:
                    continue
                vectors[root] = initial(root)
            values = vectors[root]
            for i, op in enumerate(candidate.steps):
                part = Pipeline(candidate.gate, candidate.value, candidate.steps[: i + 1])
                if part not in vectors:
                    vectors[part] = tuple(apply_stage(op, v) for v in values)
                values = vectors[part]
            if values != goal:
                continue
        if run(candidate) == goal:
            return finish(candidate)
    return finish()


def dispute(choices):
    """Cheap counterfactuals without teacher calls. Agreement is heuristic."""
    from .atlas import challenges

    for inputs in challenges(537, 12, count=6):
        reference = choices[0].run(inputs)
        if any(other.run(inputs) != reference for other in choices[1:]):
            return True
    return False


def resolve(atlas, ask, rigc, *, predict=None, challenge=False, selective=False):
    """Amortized alternative. Spend neural compute only on ambiguous observations.

    Compare against exactly the same examples and index with predict=None.
    An optional third question targets disagreements before any neural ranking.
    """
    from .atlas import challenges, separating_probe

    observations = {p: _observe(ask, p) for p in atlas.initial}
    choices = atlas.candidates(tuple(observations.values()))
    if challenge and len(choices) > 1:
        probe = separating_probe(choices, challenges(148, 33))
        observations[probe] = _observe(ask, probe)
        choices = [p for p in choices if p.run(probe) == observations[probe]]
    symbols = ()
    used = False
    if predict is not None and len(choices) > 1 and (not selective or dispute(choices)):
        logits, symbols = predict()
        used = True
        weights = [dict(zip(v, row, strict=True)) for v, row in zip(VOCABS, logits, strict=True)]

        def score(plan):
            program = (plan.gate, plan.value, *plan.steps, *((STOP,) * (DEPTH - len(plan.steps))))
            return sum(w[token] for w, token in zip(weights, program, strict=True))

        winner = max(choices, key=score)
    else:
        winner = choices[0] if choices else None
    native = ()
    if winner:
        native = (winner.key,)
        if execute(winner, tuple(observations), rigc) != tuple(observations.values()):
            winner = None
    return Decision(winner, tuple(symbols), native, len(choices), used, False, not used)
