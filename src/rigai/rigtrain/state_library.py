"""Save verified memory controllers independently of a request's row transform."""

from __future__ import annotations

import json
import random
from dataclasses import replace

from . import autonomy
from .behavior import execute
from .discovery_library import _tree
from .induction import _observe
from .state_ir import Machine, Memory
from .state_search import solve
from .verified_library import checks, digest


def decode(key):
    try:
        value, fields = _tree(key)
        return Machine(value, Memory(*fields))
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid memory program") from exc


def admission(seed):
    rng = random.Random(seed)
    yield from checks(seed)
    for flip in (False, True):
        pairs = tuple((rng.choice((-7, 13, 49)), rng.randint(-256, 256)) for _ in range(237))
        yield tuple((y, x) if flip else (x, y) for x, y in pairs)


class Library:
    def __init__(self, rigc):
        self.rigc = rigc.resolve()
        self.compiler = autonomy.compiler_id(self.rigc)
        self._entries = {}

    @property
    def controllers(self):
        # The next request receives only the memory law. It must rediscover
        # its own deposit and may refute a stored controller at any point.
        return tuple(self._entries)

    def solve(self, ask, *, budget=80000, strategy="adaptive", question_budget=None):
        return solve(
            ask,
            self.rigc,
            known=self.controllers,
            budget=budget,
            strategy=strategy,
            question_budget=question_budget,
        )

    def _receipt(self, plan, index, teacher=None):
        probes = tuple(admission(58391 + index))
        observed = execute(plan, probes, self.rigc)
        if observed != tuple(plan.run(rows) for rows in probes):
            raise ValueError("Invalid memory lowering")
        if teacher and observed != tuple(teacher(rows) for rows in probes):
            return None
        return digest((plan.source(), probes, observed))

    def learn(self, ask, *, split, budget=80000, question_budget=None):
        if split != "train":
            raise ValueError("Memory admission requires a training task")
        seen = {}

        def teacher(rows):
            if rows not in seen:
                seen[rows] = _observe(ask, rows)
            return seen[rows]

        result = self.solve(teacher, budget=budget, question_budget=question_budget)
        plan = result.plan
        if plan:
            if (
                question_budget is not None
                and len(set(seen).union(admission(58391 + len(self._entries)))) > question_budget
            ):
                return replace(
                    result, plan=None, reason="admission question budget exhausted", questions=len(seen)
                )
            receipt = self._receipt(plan, len(self._entries), teacher)
            if receipt is None:
                return replace(result, plan=None, reason="admission mismatch", questions=len(seen))
            if plan.memory not in self._entries:
                if len(self._entries) >= 64:
                    raise ValueError("Memory library is full")
                self._entries[plan.memory] = (plan.key, receipt)
        return replace(result, questions=len(seen))

    def save(self, path):
        data = {"format": "rig-state-1", "compiler": self.compiler, "entries": list(self._entries.values())}
        autonomy._atomic(path, (json.dumps(dict(data, checksum=digest(data)), indent=2) + "\n").encode())

    @classmethod
    def load(cls, path, rigc):
        library = cls(rigc)
        data = json.loads(path.read_bytes())
        if (
            data.pop("checksum", None) != digest(data)
            or data.get("format") != "rig-state-1"
            or data.get("compiler") != library.compiler
            or len(data["entries"]) > 64
        ):
            raise ValueError("Invalid memory archive or compiler")
        for i, (key, receipt) in enumerate(data["entries"]):
            plan = decode(key)
            if plan.memory in library._entries or library._receipt(plan, i) != receipt:
                raise ValueError("Invalid memory archive replay")
            library._entries[plan.memory] = (plan.key, receipt)
        return library
