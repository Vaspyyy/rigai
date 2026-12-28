"""Learn which combinations of lessons pay off on other practice accounts.

The teacher can plan textbooks. Only the original student can fill notebook slots.
The planner sees paired transactions on practice products, never exam feedback.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from . import bank_practice as bank
from . import bank_products as products
from . import bank_search as search
from . import state_search
from .packed_search import Lanes
from .state_ir import evaluate
from .verified_library import digest

BOOKS = 32
CLIENTS = 384
WINDOW = 4
# Two transactions per distinct account. Include signed overflow and both
# orderings. This is a forecast only. Admission always runs the real solver.
# A square near 2**64 wraps negative and separates two otherwise
# indistinguishable signed minima.
GRID = (*itertools.product(products.GRID, repeat=2), (2**32 - 1, 2), (2, 2**32 - 1))
ROWS = tuple((index, amount) for index, pair in enumerate(GRID) for amount in pair)
LANES = Lanes(len(GRID))


def _observe(formula):
    return LANES.pack(products.Product(formula).answer(ROWS)[1::2])


@dataclass(frozen=True)
class Index:
    skills: dict
    needs: dict


@lru_cache(maxsize=1)
def _index():
    """For each behavior, find alternative sets of zero, one or two needed skills."""
    skills = {}
    for i, expr in enumerate(search.vocabulary()):
        skills[_observe(expr)] = 1 << i
    terms = dict(skills)
    for expr in ("s", "x", 0, *state_search._updates()):
        if search.size(expr) <= 1:
            terms[LANES.pack(evaluate(expr, {"s": s, "x": x}) for s, x in GRID)] = 0
    needs = defaultdict(set)
    for a, left in terms.items():
        for b, right in terms.items():
            for name, op in LANES.ops.items():
                if name != "sub" and a > b:
                    continue
                target = op(a, b)
                needs[target].add(left | right)
    # Drop supersets. Both requirements in an alternative are necessary.
    minimal = {}
    for target, masks in needs.items():
        if 0 in masks:
            minimal[target] = (0,)
        else:
            singles = {m for m in masks if m.bit_count() == 1}
            minimal[target] = tuple(
                sorted(m for m in masks if m in singles or not any(m & bit for bit in singles))
            )
    return Index(skills, minimal)


def customers(seed, count, *, validation=False, exclude=()):
    """Make practice-only demand. Reserve one fifth for comparing teachers."""
    rng = random.Random(seed)
    seen = set(exclude)
    ops = tuple(products.ARITHMETIC)

    def adjustment():
        if rng.randrange(3):
            return products._adjustment(rng)
        base = rng.choice(("s", "x"))
        return (rng.choice(ops), base, (rng.choice(ops), "s", "x"))

    for _ in range(count * 1000):
        first = adjustment()
        second = adjustment() if rng.randrange(3) == 0 else (rng.choice(ops), "s", "x")
        expr = (rng.choice(ops), first, second)
        key = products.signature(expr)
        bucket, role = divmod(int(key, 16), len(products.ROLES))
        if role != products.ROLES.index("practice") or (bucket % 5 == 0) != validation:
            continue
        if key in seen or key in products._simple() or not products._interesting(expr):
            continue
        seen.add(key)
        if validation:
            yield products.Product(
                expr,
                rng.choice(("b", "i", "spread")),
                rng.randint(2, 8),
                rng.choice(("add", "xor", "sub")),
                rng.choice((0, 3, 7)),
            )
        else:
            yield products.Product(expr)
        count -= 1
        if not count:
            return
    raise RuntimeError("Insufficient independent practice products")


@dataclass(frozen=True)
class Model:
    demand: Counter
    frequency: Counter
    pair_weight: int = 1
    scores: tuple = ()

    def fingerprint(self):
        return digest(
            [sorted(self.demand.items()), sorted(self.frequency.items()), self.pair_weight, self.scores]
        )


@lru_cache(maxsize=10)
def _batch(seed):
    index = _index()
    demand = Counter()
    frequency = Counter()
    for product in customers(seed, CLIENTS):
        # Record all ways to help, including substitutes and complementary
        # lessons. Do not copy the inventor's decomposition into the student.
        options = index.needs.get(_observe(product.update))
        if options and options != (0,):
            demand[options] += 1
        for part in product.update[1:]:
            skill = index.skills.get(_observe(part))
            if skill:
                frequency[skill] += 1
    return Model(demand, frequency)


def learn(seeds):
    if len(seeds) > WINDOW or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError("Invalid teaching history")
    return _fit(tuple(seeds))


WEIGHTS = (1, 0, 2, 4)


@lru_cache(maxsize=6)
def _fit(seeds):
    demand, frequency = Counter(), Counter()
    for seed in seeds:
        batch = _batch(seed)
        demand.update(batch.demand)
        frequency.update(batch.frequency)
    if not demand:
        return Model(demand, frequency)
    # Keep every occurrence of the same bundle of alternatives in one fold.
    # Select a rule by what a simulated class can solve on the omitted fold.
    totals = Counter()
    rng = random.Random(digest(seeds))
    folds = {key: int(digest(key), 16) % 4 for key in demand}
    for fold in range(4):
        train = Model(Counter({k: n for k, n in demand.items() if folds[k] != fold}), Counter())
        test = Model(demand - train.demand, Counter())
        for size in (0, 6, 12):
            skills = search.random_skills(rng.getrandbits(63), size)
            start = _known(skills)
            offers = [forecast(rng.getrandbits(63), skills, calibrating=True) for _ in range(10)]
            values = [_gains(train, start, extra) for extra in offers]
            for weight in WEIGHTS:
                winner = max(range(len(offers)), key=lambda i, w=weight, v=values: v[i][0] + w * v[i][1])
                totals[weight] += utility(test, start, offers[winner])
    return Model(demand, frequency, max(WEIGHTS, key=totals.get), tuple(totals[w] for w in WEIGHTS))


def _known(skills):
    return sum(_index().skills[_observe(s)] for s in search.decode(skills))


def _covered(options, mask):
    return any(required & mask == required for required in options)


def forecast(seed, skills, *, seen=None, calibrating=False):
    """Predict which lessons a student can acquire, in order, at the usual limits."""
    index = _index()
    start = mask = _known(skills)
    for problem in products.products(seed, "practice", bank.LESSONS, learned=skills):
        key = products.signature(problem.update)
        if calibrating and int(key, 16) // len(products.ROLES) % 5 == 0:
            continue
        if seen is not None:
            seen.add(key)
        options = index.needs.get(_observe(problem.update), ())
        if _covered(options, mask):
            continue
        proposed = mask | index.skills.get(_observe(problem.update[1]), 0)
        if _covered(options, proposed):
            mask = proposed
        if (mask ^ start).bit_count() >= bank.ADDITIONS or mask.bit_count() >= search.CAPACITY:
            break
    return mask ^ start


def _gains(model, start, extra):
    """Count customers once, by the cheapest newly available way to help."""
    singles = pairs = 0
    for options, count in model.demand.items():
        if _covered(options, start):
            continue
        need = min(
            ((mask & ~start).bit_count() for mask in options if not mask & ~(start | extra)), default=0
        )
        if need == 1:
            singles += count
        if need == 2:
            pairs += count
    return singles, pairs


def utility(model, start, extra):
    singles, pairs = _gains(model, start, extra)
    return singles + model.pair_weight * pairs


def choose(model, seed, skills, *, controls=False, seen=None):
    """Return only textbook seeds. Exam seeds are drawn elsewhere, after teaching."""
    rng = random.Random(seed)
    seeds = [rng.getrandbits(63) for _ in range(BOOKS)]
    choices = {"original": seeds[0]}
    if not model.demand:
        return choices
    start = _known(skills)
    extra = {s: forecast(s, skills, seen=seen) for s in seeds}
    choices["teacher"] = max(seeds, key=lambda s: utility(model, start, extra[s]))
    if controls:
        choices["frequency"] = max(
            seeds, key=lambda s: sum(n for bit, n in model.frequency.items() if extra[s] & bit)
        )
        # Misassign the same learned values among the still teachable terms.
        possible = sorted(bit for bit in _index().skills.values() if not bit & start)
        mapping = dict(zip(possible, rng.sample(possible, len(possible)), strict=True))

        def scrambled(s):
            bits = sum(value for bit, value in mapping.items() if extra[s] & bit)
            return utility(model, start, bits)

        choices["shuffled"] = max(seeds, key=scrambled)
    return choices
