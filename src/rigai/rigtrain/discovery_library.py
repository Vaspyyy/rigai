"""Replayable training evidence for open stream discovery.

Only relations and reduction terms from checked programs cross requests. No task labels,
answers, executable Python or Rig source are loaded from this archive.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from .behavior import execute
from .discovery import discover
from .induction import _observe
from .relational import Program
from .verified_library import checks, digest


def _tree(value):
    if type(value) is list:
        return tuple(_tree(x) for x in value)
    return value


class Discoverer:
    def __init__(self, rigc: Path):
        self.rigc = rigc.resolve()
        self.compiler = hashlib.sha256(self.rigc.read_bytes()).hexdigest()
        self._entries = {}

    @property
    def relations(self):
        support = {}
        for plan in self._entries:
            for mask in dict.fromkeys(plan.relations()):
                support[mask] = support.get(mask, 0) + 1
        return tuple(sorted(support, key=lambda x: -support[x]))

    @property
    def terms(self):
        return tuple(dict.fromkeys(f[3] for p in self._entries for f in p.folds() if isinstance(f[3], tuple)))

    def solve(self, ask, **options):
        return discover(ask, self.rigc, relations=self.relations, terms=self.terms, **options)

    def _receipt(self, plan, index, teacher=None):
        probes = checks(seed=76839 + index)
        outputs = execute(plan, probes, self.rigc)
        if outputs != tuple(plan.run(x) for x in probes):
            raise ValueError("Invalid native replay")
        if teacher is not None and outputs != tuple(_observe(teacher, x) for x in probes):
            raise ValueError("Training solution failed fresh admission probes")
        return digest([plan.source(), probes, outputs])

    def learn(self, ask, *, split, **options):
        if split != "train":
            raise ValueError("Only training requests may grow the archive")
        seen = {}

        def teacher(rows):
            if rows not in seen:
                seen[rows] = _observe(ask, rows)
            return seen[rows]

        result = self.solve(teacher, **options)
        plan = result.plan
        if isinstance(plan, Program) and any(plan.relations()) and plan not in self._entries:
            self._entries[plan] = self._receipt(plan, len(self._entries), teacher)
        return replace(result, questions=len(seen))

    def save(self, path: Path):
        entries = [(p.key, receipt) for p, receipt in self._entries.items()]
        data = {"version": 1, "compiler": self.compiler, "entries": entries}
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
            json.dump({**data, "checksum": digest(data)}, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(path)

    @classmethod
    def load(cls, path: Path, rigc: Path):
        instance = cls(rigc)
        data = json.loads(path.read_text())
        if data.pop("checksum", None) != digest(data) or data["version"] != 1:
            raise ValueError("Invalid discovery archive")
        if data["compiler"] != instance.compiler:
            raise ValueError("Compiler changed. Rebuild the archive from training teachers.")
        for i, (key, receipt) in enumerate(data["entries"]):
            plan = Program(*_tree(key))
            if plan in instance._entries or instance._receipt(plan, i) != receipt:
                raise ValueError("Invalid discovery replay")
            instance._entries[plan] = receipt
        return instance
