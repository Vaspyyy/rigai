"""Public training task generator and separate, imperative reference implementation."""

from __future__ import annotations

import random
from dataclasses import dataclass

from rigquality_cases import EXPRESSIONS, i64, reference, split

from rigai.rigtrain.behavior import Plan
from rigai.rigtrain.pipeline import OPS, ROOTS, Pipeline

# A mixture of workloads with recurring idioms and free composition. Only the
# generator knows these frequencies. The search must learn patterns from successes.
IDIOMS = (
    ("reverse", "sum", "reverse"),
    ("delta", "abs"),
    ("reverse", "max", "reverse"),
    ("adjacent", "sum"),
    ("xor", "reverse"),
    ("exclusive", "neg"),
    ("min", "delta"),
    ("sum", "max"),
)

WORDS = {
    "sum": ("running sum", "inclusive prefix total", "add everything through this point"),
    "exclusive": (
        "exclusive prefix sum",
        "sum of preceding entries, initially zero",
        "total strictly before each item, initially zero",
    ),
    "xor": ("running bitwise XOR", "inclusive prefix XOR", "accumulate bits with exclusive or"),
    "min": ("running minimum", "inclusive prefix min", "lowest reading seen up to now"),
    "max": ("running maximum", "inclusive prefix max", "highest reading seen up to now"),
    "delta": (
        "current minus previous, starting from zero",
        "first differences with predecessor zero",
        "subtract yesterday from today, using zero before day one",
    ),
    "adjacent": (
        "current plus previous, starting from zero",
        "adjacent sums with predecessor zero",
        "add yesterday to today, using zero before day one",
    ),
    "reverse": ("reverse order", "reverse the sequence", "read from back to front"),
    "neg": ("negate each entry", "change each sign", "multiply every reading by minus one"),
    "abs": ("absolute values", "take magnitudes", "discard the sign of each reading"),
}


@dataclass(frozen=True)
class Task:
    plan: Pipeline
    style: int

    @property
    def split(self):
        return split(Plan(self.plan.gate, self.plan.value, "copy"))

    @property
    def prompt(self):
        s = self.style
        p = self.plan
        lhs, rhs = (("first", "second"), ("x", "y"), ("left", "right"))[s]
        tests = {
            "gt": ("positive", "> 0", "above zero"),
            "ge": ("nonnegative", ">= 0", "zero or higher"),
            "lt": ("negative", "< 0", "below zero"),
            "ne": ("nonzero", "!= 0", "anything except zero"),
        }
        if p.gate == "all":
            keep = ("all pairs", "every row", "each day")[s]
        else:
            col, op = p.gate.split(".")
            keep = f"rows where {lhs if col == 'a' else rhs} is {tests[op][s]}"
        value = EXPRESSIONS[p.value][s]
        steps = [WORDS[op][s] for op in p.steps]
        if s == 0:
            return f"Pack {keep} in order. Take {value}. Apply in order: " + " then ".join(steps) + "."
        if s == 1:
            return f"From aligned (x,y) use {keep}. Map to {value}. Pipeline: " + " -> ".join(steps) + "."
        return (
            f"Process daily pairs (left,right). Keep {keep}. Start from {value}. On the resulting list, "
            + "; next, ".join(steps)
            + "."
        )

    def answer(self, rows):
        p = self.plan
        xs = reference(Plan(p.gate, p.value, "copy"), rows)
        for op in p.steps:
            if op == "reverse":
                xs = tuple(reversed(xs))
                continue
            out = []
            total = prev = 0
            for x in xs:
                if op in ("exclusive", "sum"):
                    total = i64(total + x)
                    v = i64(total - x) if op == "exclusive" else total
                elif op == "xor":
                    total ^= x
                    v = total
                elif op == "min":
                    v = min(out[-1], x) if out else x
                elif op == "max":
                    v = max(out[-1], x) if out else x
                elif op == "delta":
                    v = x - prev
                elif op == "adjacent":
                    v = x + prev
                elif op == "neg":
                    v = -x
                elif op == "abs":
                    v = x if x >= 0 else -x
                else:
                    raise ValueError(op)
                prev = x
                out.append(i64(v))
            xs = tuple(out)
        return xs


def generate(seed, count, partition, depths, *, regime="mixed", exclude=()):
    rng = random.Random(seed)
    roots = [r for r in ROOTS if split(Plan(*r, "copy")) == partition]
    seen = set(exclude)
    tasks = []
    for _ in range(500 * count):
        depth = rng.choice(depths)
        ops = [rng.choice(OPS) for _ in range(depth)]
        if depth >= 2 and (regime == "recurring" or (regime == "mixed" and rng.random() < 0.65)):
            chunk = rng.choice([m for m in IDIOMS if len(m) <= depth])
            start = rng.randint(0, depth - len(chunk))
            ops[start : start + len(chunk)] = chunk
        p = Pipeline(*rng.choice(roots), tuple(ops))
        if p in seen or any(x == y for x, y in zip(p.steps, p.steps[1:])):
            continue
        if regime == "novel" and any(p.steps[i : i + len(m)] == m for m in IDIOMS for i in range(depth)):
            continue
        seen.add(p)
        tasks.append(Task(p, rng.randrange(2)))
        if len(tasks) == count:
            return tasks
    raise ValueError("Generator exhausted its distinct task space")


def heldout():
    # Keep both renderings of an algorithm paired, separate from the training inventory.
    result = {}
    for i, regime in enumerate(("recurring", "novel")):
        tasks = generate(9221 + i, 54, "test", (2, 3, 4), regime=regime)
        result[regime] = tasks
        result[regime + "_rewrite"] = [Task(t.plan, 2) for t in tasks]
    return result
