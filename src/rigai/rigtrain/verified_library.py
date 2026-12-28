"""Train-only archive of checked implementations. Persist data, never executable code."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .behavior import execute
from .induction import _observe
from .pipeline import MAX, MIN, OPS, Pipeline, apply_stage


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checks(seed):
    rng = random.Random(seed)
    edge = (MIN, MAX, -1, 0, 1, 1, -1, 0)
    return (
        (),
        ((0, 0),),
        tuple(zip(edge, reversed(edge))),
        ((-3, 4),) * 5,
        ((3, 2), (-5, 0), (0, 9), (1, -1), (-1, 4), (1, 3)),
    ) + tuple(
        tuple((rng.randint(-128, 128), rng.randint(-128, 128)) for _ in range(length))
        for length in (1, 2, 4, 8, 13, 16, 31, 57)
    )


def _signature(steps):
    # Reject trivial macros and duplicates on varied values, including wraparound.
    examples = ((3, -4, -1, 5, 0, 1, 1), (MIN, MAX, -1, 0, 4), (0,), (-3, 1, 7, -9))
    for op in steps:
        examples = tuple(apply_stage(op, row) for row in examples)
    return examples


def discover(ask, *, cycle, allowed=None, known=None, seed=431):
    """Train-time synthesis only. All queries go to a trusted executable specification."""
    from .behavior import WITNESS
    from .induction import counterexample, from_examples

    examples = {WITNESS: _observe(ask, WITNESS)}
    if known:
        examples[known.probe] = known.expected
    trace = []
    for _ in range(32):
        found = from_examples(examples, roots=allowed)
        if found.plan is None:
            return None, tuple(trace)
        p = found.plan
        failure = counterexample(p, ask, seed=381 + cycle, limit=24)
        extra = (
            failure.probe
            if failure
            else next((x for x in checks(seed + cycle) if p.run(x) != _observe(ask, x)), None)
        )
        trace.append(
            {"proposal": p.key, "evaluated": found.evaluated, "merged": found.merged, "counterexample": extra}
        )
        if extra is None:
            return p, tuple(trace)
        if extra in examples:
            raise RuntimeError("Recovery repeated an already falsified program")
        examples[extra] = _observe(ask, extra)
    return None, tuple(trace)


class Library:
    """A reconstructed pipeline must pass a native replay before it can teach or expand."""

    def __init__(self, rigc: Path, seed=431):
        self.rigc = rigc.resolve()
        self.compiler = hashlib.sha256(self.rigc.read_bytes()).hexdigest()
        self.seed = seed
        self.entries = {}

    def learn(self, logits, teacher, *, split, round_id):
        """One online training request. Existing macros rank the first guess.
        A failed guess yields a counterexample and starts bounded recovery.
        Never mutate the library in inference or evaluation.
        """
        from .induction import counterexample, rank

        if split != "train":
            raise ValueError("Only training requests may grow the library")
        guess = next(rank(logits, macros=self.macros(), limit=1))
        failure = counterexample(guess, teacher, seed=self.seed + round_id)
        if failure is None and self.admit(guess, teacher, split=split, round_id=round_id):
            return guess, None, ()
        plan, trace = discover(teacher, cycle=round_id, known=failure, seed=self.seed)
        if plan is not None and not self.admit(plan, teacher, split=split, round_id=round_id):
            raise ValueError("Native validation failed after discovery")
        return plan, failure, trace

    def admit(self, plan: Pipeline, teacher, *, split, round_id):
        if split != "train":
            raise ValueError("Only training solutions can enter the library")
        if type(plan) is not Pipeline or type(round_id) is not int or round_id < 0:
            raise ValueError("Invalid training solution")
        probes = checks(self.seed + round_id)
        answers = tuple(_observe(teacher, r) for r in probes)
        if tuple(plan.run(r) for r in probes) != answers:
            return False
        actual = execute(plan, probes, self.rigc)
        if actual != answers:
            return False
        self.entries.setdefault(plan, {"round": round_id, "receipt": digest([plan.source(), probes, actual])})
        return True

    def macros(self, limit=8, minimum=3):
        # A reusable pattern needs independent contexts. Repeating paraphrases
        # of the same (gate, expression) pair cannot inflate support.
        support = defaultdict(set)
        for plan in self.entries:
            for n in (2, 3):
                for i in range(len(plan.steps) - n + 1):
                    support[plan.steps[i : i + n]].add((plan.gate, plan.value))
        known = {_signature(())} | {_signature((op,)) for op in OPS}
        stats = {}
        for steps in sorted(support, key=lambda m: (-len(support[m]) * (len(m) - 1), m)):
            if len(stats) >= limit:
                break
            signature = _signature(steps)
            if len(support[steps]) >= minimum and signature not in known:
                known.add(signature)
                stats[steps] = len(support[steps])
        return stats

    def save(self, path: Path):
        data = {
            "version": 1,
            "compiler": self.compiler,
            "seed": self.seed,
            "solutions": {p.key: v for p, v in sorted(self.entries.items())},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps({**data, "checksum": digest(data)}, indent=2) + "\n")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, rigc: Path):
        return cls.restore(json.loads(path.read_text()), rigc)

    @classmethod
    def restore(cls, record, rigc: Path):
        data = dict(record)
        if data.pop("checksum") != digest(data) or data["version"] != 1:
            raise ValueError("Invalid library format or checksum")
        library = cls(rigc, data["seed"])
        if library.compiler != data["compiler"]:
            raise ValueError("Compiler changed. Reverify against the training teacher.")
        for key, entry in data["solutions"].items():
            plan = Pipeline.parse(key)
            rows = checks(library.seed + entry["round"])
            actual = execute(plan, rows, library.rigc)
            if digest([plan.source(), rows, actual]) != entry["receipt"] or actual != tuple(
                plan.run(r) for r in rows
            ):
                raise ValueError(f"Native replay failed for {key}")
            library.entries[plan] = entry
        return library
