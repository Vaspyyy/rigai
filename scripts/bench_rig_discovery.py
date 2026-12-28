"""Black-box discovery and transfer. Only the evaluator sees the task family and audit data."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import operator
import random
from collections import Counter
from functools import partial, reduce
from operator import xor
from pathlib import Path

from rigquality_cases import OUTSIDE, i64, reference

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.discovery import induce
from rigai.rigtrain.discovery_library import Discoverer
from rigai.rigtrain.verified_library import digest


def hidden(seed):
    rng = random.Random(seed)
    tiny = ((0, 4111), (0, -3727), (1111, 4111), (1111, -3727))
    probes = [rows for n in range(1, 4) for rows in itertools.product(tiny, repeat=n)]
    for n in (4, 6, 9, 12, 17, 29, 33, 65, 97):
        for alphabet in ((-(2**63), 2**63 - 1, 0, 0, 1, -1), range(-13, 14)):
            probes.append(tuple((rng.choice(alphabet), rng.choice(alphabet)) for _ in range(n)))
    return tuple(probes)


def concept(seed):
    """Sample an arbitrary interaction rule independently of the learner."""
    rng = random.Random(seed)
    return frozenset(
        (d, x, y)
        for d, x, y in itertools.product(range(-1, 2), repeat=3)
        if (d or x == y == 0) and rng.getrandbits(1)
    )


def interactions(rule, mode, pairs):
    def sign(x):
        return (x > 0) - (x < 0)

    def member(i, j):
        a, b = pairs[i]
        x, y = pairs[j]
        change = (sign(j - i), sign(x - a), sign(y - b))
        if mode in (2, 3):
            change = (change[0], change[2], change[1])
        return change in rule

    out = []
    for i in range(len(pairs)):
        kept = [pair for j, pair in enumerate(pairs) if member(i, j)]
        xs = [x for x, _ in kept]
        ys = [y for _, y in kept]
        if mode == 0:
            value = len(kept)
        elif mode == 1:
            value = sum(xs) - len(kept)
        elif mode == 2:
            value = sum(ys) + reduce(xor, xs, 0)
        elif mode == 3:
            value = max(xs, default=-(2**63)) ^ min(ys, default=2**63 - 1)
        elif mode == 4:
            value = sum(ys)
        else:
            raise ValueError(mode)
        out.append(i64(value))
    return tuple(out)


def by_key(col, direction, tie, pairs):
    indices = sorted(range(len(pairs)), key=lambda i: (direction * pairs[i][col], tie * i))
    return tuple(pairs[i][1 - col] for i in indices)


def distinct(col, last, pairs):
    order = range(len(pairs)) if last else reversed(range(len(pairs)))
    positions = {pairs[i][col]: i for i in order}
    return tuple(pairs[i][1 - col] for i in sorted(positions.values()))


def transition(step, pairs):
    out = []
    prev = 0
    for a, b in pairs:
        prev = i64(step(prev, a, b))
        out.append(prev)
    return tuple(out)


def weighted(term, pairs):
    return tuple(
        i64(sum(term(x, y, u, v) for j, (u, v) in enumerate(pairs) if j != i))
        for i, (x, y) in enumerate(pairs)
    )


def random_recurrences(seed):
    """Stress arbitrary nested dynamics with no guarantee they fit the solver."""
    rng = random.Random(seed)
    operators = [operator.add, operator.sub, operator.xor, min, max, operator.mul]

    def make():
        ops = [rng.choice(operators) for _ in range(4)]
        cols = [0, 1, 2, rng.randrange(3), rng.randrange(3)]
        rng.shuffle(cols)

        def step(prev, x, y):
            a, b, c, d, e = [(prev, x, y)[k] for k in cols]
            return ops[0](i64(ops[1](a, b)), i64(ops[2](c, i64(ops[3](d, e)))))

        return partial(transition, step)

    tasks = {}
    witness = tuple((rng.randint(-40, 40), rng.randint(-40, 40)) for _ in range(23))
    while len(tasks) < 12:
        ask = make()
        signature = ask(witness)
        if len(set(signature)) >= 8:
            tasks[signature] = ask
    return {str(k): ask for k, ask in enumerate(tasks.values())}


def workloads(seed):
    training = [partial(interactions, concept(seed + i), 0) for i in range(4)]
    tasks = {"prior": {name: partial(reference, name) for name in OUTSIDE}}
    tasks["ordering"] = {
        f"{c}/{d}/{t}": partial(by_key, c, d, t) for c, d, t in itertools.product((0, 1), (-1, 1), (-1, 1))
    }
    tasks["selection"] = {
        f"{c}/{t}": partial(distinct, c, t) for c, t in itertools.product((0, 1), (False, True))
    }
    tasks["local"] = {
        "clip": lambda p: tuple(min(19, max(-7, b)) for a, b in p),
        "last7": lambda p: tuple(b for a, b in p[-7:]),
        "skip5": lambda p: tuple(a for a, b in p[5:]),
        "bilinear": lambda p: tuple(i64(a * b + a) for a, b in p),
        "bounded streak": partial(transition, lambda s, a, b: max(a, i64(s + a))),
        "mix": partial(transition, lambda s, a, b: (s ^ b) + a),
        "double": partial(transition, lambda s, a, b: 2 * s - b),
        "variable coefficient": partial(transition, lambda s, a, b: s * a + b),
    }
    tasks["unseen"] = {str(i): partial(interactions, concept(seed + 100 + i), 4) for i in range(8)}
    tasks["transfer"] = {
        f"{i}/{mode}": partial(interactions, concept(seed + i), mode)
        for i, mode in itertools.product(range(4), (1, 2, 3))
    }
    tasks["fresh fusion"] = {
        f"{i}/{mode}": partial(interactions, concept(seed + 200 + i), mode)
        for i, mode in itertools.product(range(3), (1, 2, 3))
    }
    tasks["weighted"] = {
        "squared distance": partial(weighted, lambda x, y, u, v: (x - u) ** 2),
        "area": partial(weighted, lambda x, y, u, v: x * v - y * u),
        "one-sided distance": partial(weighted, lambda x, y, u, v: max(0, i64(x - v))),
        "cross": partial(weighted, lambda x, y, u, v: (x - u) * (y - v)),
        "interval": partial(weighted, lambda x, y, u, v: min(u, y) - max(x, v)),
        "cost": partial(weighted, lambda x, y, u, v: i64(u + y) ^ i64(x * v)),
    }
    tasks["random recurrence"] = random_recurrences(seed + 937)
    tasks["controls"] = {
        "running median": lambda p: tuple(sorted(x for x, y in p[: i + 1])[i // 2] for i in range(len(p))),
        "rotate": lambda p: tuple(a for a, b in p[1:] + p[:1]),
        "divide": lambda p: tuple(b // 3 for a, b in p),
        "distant switch": lambda p: tuple(a if len(p) < 65 else b for a, b in p),
    }
    return training, tasks


def evaluate(engine, tasks, private, arm, budget):
    results = {}
    for family, batch in tasks.items():
        records = []
        for label, ask in batch.items():

            def teacher(rows, answer=ask):
                if rows in private:
                    raise RuntimeError("Training probe overlaps the audit set")
                return answer(rows)

            run = engine.solve(teacher, legacy=arm == "pipeline", active=arm != "passive", budget=budget)
            status = "abstain"
            if run.plan is not None:
                actual = execute(run.plan, private, engine.rigc)
                truth = tuple(ask(x) for x in private)
                status = "correct" if actual == truth else "wrong"
            records.append(
                {
                    "label": label,
                    "status": status,
                    "queries": run.questions,
                    "reason": run.reason,
                    "attempts": run.attempts,
                }
            )
        scores = dict(Counter(x["status"] for x in records))
        results[family] = {"scores": scores, "records": records}
        print(arm, family, scores, flush=True)
    return results


def benchmark(rigc, seed, budget, archive):
    training, tasks = workloads(seed)
    private = hidden(seed + 8513)
    engine = Discoverer(rigc)
    receipts = []
    for ask in training:
        run = engine.learn(ask, split="train", budget=budget)
        receipts.append({"queries": run.questions, "attempts": run.attempts})
    engine.save(archive)
    engine = Discoverer.load(archive, rigc)
    frozen = engine.relations
    results = {
        arm: evaluate(engine if arm == "reuse" else Discoverer(rigc), tasks, private, arm, budget)
        for arm in ("pipeline", "passive", "active", "reuse")
    }
    assert engine.relations == frozen
    return {
        "seed": seed,
        "budget": budget,
        "audit_cases": len(private),
        "audit_sha256": digest(private),
        "compiler": engine.compiler,
        "training": receipts,
        "relations": frozen,
        "results": results,
    }


def dynamics(rigc, budget):
    engine = Discoverer(rigc)
    records = []
    for seed in (98731, 581122, 94872, 771663):
        private = hidden(seed + 112)
        for label, ask in random_recurrences(seed).items():
            examples = {x: ask(x) for x in (WITNESS, CROSS_CHECK)}
            observed = set()

            def teacher(rows, answer=ask, seen=observed):
                seen.add(rows)
                return answer(rows)

            checked = engine.solve(teacher, budget=budget)
            assert observed.isdisjoint(private)
            plans = {
                "broad": induce(examples, budget=budget, deep=False).plan,
                "deep": induce(examples, budget=budget).plan,
                "checked": checked.plan,
            }
            truth = tuple(ask(x) for x in private)
            row = {
                "seed": seed,
                "label": label,
                "queries": checked.questions,
                "attempts": checked.attempts,
                "truth_sha256": digest(truth),
            }
            for arm, plan in plans.items():
                row[arm] = (
                    "abstain"
                    if plan is None
                    else ("correct" if execute(plan, private, rigc) == truth else "wrong")
                )
            records.append(row)
    summary = {k: dict(Counter(row[k] for row in records)) for k in plans}
    print(summary)
    return {"compiler": engine.compiler, "budget": budget, "summary": summary, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--seed", type=int, default=793403)
    parser.add_argument("--budget", type=int, default=12000)
    parser.add_argument(
        "--dynamics", action="store_true", help="Run the independent fixed-seed recurrence ablation"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.dynamics:
        report = dynamics(args.rigc, args.budget)
        path = args.out / "dynamics.json.gz"
    else:
        report = benchmark(args.rigc, args.seed, args.budget, args.out / "archive.json")
        path = args.out / "report.json.gz"
    path.write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
