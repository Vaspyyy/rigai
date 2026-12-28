"""Measure a frozen bank on previously unseen streams using the full discovery defaults."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from bench_rig_discovery import random_recurrences

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.autonomy import compiler_id, home, idle, load_policy, unpack
from rigai.rigtrain.behavior import execute
from rigai.rigtrain.discovery_library import _tree
from rigai.rigtrain.laboratory import (
    FINGERPRINT,
    attempt,
    audit_probes,
    generate,
    reserved,
)
from rigai.rigtrain.pipeline import Pipeline
from rigai.rigtrain.relational import Program
from rigai.rigtrain.verified_library import digest


@dataclass
class External:
    answer: object
    fingerprint: str
    family: str = "independent"


def test_set(seed, exclude, count=24):
    """Two different expression generators. No training or gate feedback."""
    tasks = generate(seed, count, holdout=True, exclude=exclude)
    used = set(exclude) | {x.fingerprint for x in tasks}
    for index in range(100):
        for teacher in random_recurrences(seed + index + 1).values():
            key = digest(teacher(FINGERPRINT))
            if reserved(key) and key not in used:
                used.add(key)
                tasks.append(External(teacher, key))
                if len(tasks) == 2 * count:
                    return tasks
    raise ValueError("Insufficient independent tasks")


def benchmark(rigc, policy, seed, exclude):
    idle()
    audit = audit_probes(seed + 591)
    arms = {"original": None, "empty": (), "learned": policy}
    records = []
    tasks = test_set(seed, exclude)
    for i, task in enumerate(tasks):
        if i % 6 == 0:
            idle()
        record = {"task": task.fingerprint, "family": task.family}
        order = list(arms)
        order = order[i % 3 :] + order[: i % 3]
        for repeat in range(2):
            for name in order[:: (-1 if repeat else 1)]:
                score, _ = attempt(task, arms[name], rigc, audit=audit, budget=12000, full=True)
                if repeat == 0:
                    record[name] = score
                    score["samples"] = [score["ns"]]
                else:
                    prior = record[name]
                    if any(prior[k] != score[k] for k in ("plan", "queries", "status")):
                        raise ValueError("Non-deterministic solver result")
                    prior["samples"].append(score["ns"])
                    prior["ns"] = sum(prior["samples"]) // 2
        records.append(record)
        if i % 6 == 5:
            print("Audited", len(records), "of", len(tasks), flush=True)
    idle()
    common = [r for r in records if all(r[a]["status"] == "correct" for a in arms)]
    summary = {}
    for name in arms:
        summary[name] = {
            "correct": sum(r[name]["status"] == "correct" for r in records),
            "wrong": sum(r[name]["status"] == "wrong" for r in records),
            "queries": sum(r[name]["queries"] for r in records),
            "ms": round(sum(r[name]["ns"] for r in records) / 1e6, 3),
            "common_ms": round(sum(r[name]["ns"] for r in common) / 1e6, 3),
        }
    print(json.dumps({"common": len(common), "summary": summary}, indent=2))
    return {
        "seed": seed,
        "bank": policy,
        "compiler": compiler_id(rigc),
        "common": len(common),
        "summary": summary,
        "excluded": sorted(exclude),
        "records": records,
    }


def replay(rigc, report):
    """Regenerate the independent tasks and recompile every recorded solution."""
    if compiler_id(rigc) != report["compiler"]:
        raise ValueError("Compiler differs from the recorded benchmark")
    unpack(report["bank"])
    tasks = test_set(report["seed"], report["excluded"])
    probes = audit_probes(report["seed"] + 591)
    checked = 0
    for task, record in zip(tasks, report["records"], strict=True):
        if task.fingerprint != record["task"]:
            raise ValueError("Task generator changed")
        expected = tuple(task.answer(x) for x in probes)
        for arm in ("original", "empty", "learned"):
            key = record[arm]["plan"]
            status = "abstain"
            if key is not None:
                program = Pipeline.parse(key) if isinstance(key, str) else Program(*_tree(key))
                status = "correct" if execute(program, probes, rigc) == expected else "wrong"
                checked += 1
            if record[arm]["status"] != status:
                raise ValueError(f"{arm} replay disagrees for {task.fingerprint}")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--state", type=Path, default=home())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path, help="Verify all programs in a recorded audit")
    parser.add_argument("--seed", type=int, default=981073)
    args = parser.parse_args()
    if args.replay:
        report = json.loads(gzip.decompress(args.replay.read_bytes()))
        print("Replayed", replay(args.rigc, report), "native programs")
        raise SystemExit(0)
    bank = load_policy(args.state, compiler_id(args.rigc))
    if not bank:
        parser.error("No promoted bank")
    excluded = set()
    for path in (args.state / "rounds").glob("*.json.gz"):
        cycle = json.loads(gzip.decompress(path.read_bytes()))
        for gate in (cycle["gate"], cycle.get("confirmation")):
            if gate:
                excluded.update(row["task"] for row in gate["pairs"])
    report = benchmark(args.rigc, bank, args.seed, excluded)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
