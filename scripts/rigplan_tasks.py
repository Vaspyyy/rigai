"""Contracts for the RigPlan experiment. Only train roots get augmentation."""

from __future__ import annotations

import hashlib
import json
import random

from rigloop_tasks import WORDS, Task, generate, heldout
from rigquality_cases import EXPRESSIONS

from rigai.rigtrain.behavior import VALUES
from rigai.rigtrain.pipeline import OPS

INDEXED = ("atlas2", "guided2", "atlas3", "guided3")
ROUTED = ("direct2", "select2", "select3", "direct3")

# Common ceilings for hypotheses and native invocations, including all failures.
ARMS = {
    "retries": ("fast", "retries", False),
    "latent": ("control", "retries", False),
    "planned": ("plan", "retries", False),
    "compiled": ("plan", "compile", False),
    "adaptive": ("plan", "compile", True),
    "interpreted": ("plan", "simulate", True),
}

# New phrasings for training only. Do not reuse the daily-pair column.
STAGES = {
    "sum": "accumulate a total including the current element",
    "exclusive": "emit the subtotal before adding each element, from 0",
    "xor": "cumulative bitwise exclusive-or",
    "min": "smallest number so far",
    "max": "largest number so far",
    "delta": "subtract the predecessor, with implicit predecessor 0",
    "adjacent": "add the prior element, treating a missing one as 0",
    "reverse": "flip the array end for end",
    "neg": "multiply by negative one",
    "abs": "replace each element with its magnitude",
}
MAPS = dict(
    zip(
        VALUES,
        (
            "the left operand",
            "the right operand",
            "add both operands",
            "subtract right from left",
            "subtract left from right",
            "multiply both numbers",
            "whichever is less",
            "whichever is greater",
        ),
        strict=True,
    )
)


def augment(task, rng):
    p = task.plan
    keep = "every tuple"
    if p.gate != "all":
        col, op = p.gate.split(".")
        comparison = {
            "gt": "greater than 0",
            "ge": "at least zero",
            "lt": "less than 0",
            "ne": "different from 0",
        }
        keep = f"tuples whose {'left' if col == 'a' else 'right'} operand is {comparison[op]}"
    separator = rng.choice((", then ", ". Next ", " followed by ", " -> "))
    return (
        f"Retain {keep}. Compute {MAPS[p.value]}. In sequence, "
        + separator.join(rng.choice((*WORDS[s][:2], STAGES[s])) for s in p.steps)
        + "."
    )


def corpus():
    assert set(STAGES) == set(OPS) and set(MAPS) == set(EXPRESSIONS)
    rng = random.Random(331)
    tasks = generate(308, 3072, "train", (1, 2, 3, 4), regime="free")
    return [(t.prompt if i % 2 else augment(t, rng), t.plan) for i, t in enumerate(tasks)]


def groups():
    dev = generate(642, 128, "dev", (2, 3, 4), regime="free")
    evaluation = heldout()
    used = {task.plan for group in evaluation.values() for task in group}
    fresh = generate(91135, 108, "test", (2, 3, 4), regime="free", exclude=used)
    return {"dev": dev, **evaluation, "fresh": fresh, "fresh_rewrite": [Task(t.plan, 2) for t in fresh]}


def fingerprint(prompts):
    return hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
