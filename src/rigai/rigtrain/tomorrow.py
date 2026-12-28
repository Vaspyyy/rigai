"""Frozen-policy matches for autonomous practice. An exam cannot promote a policy."""

from __future__ import annotations

import gzip
import inspect
import json
import random
import secrets
from datetime import UTC, datetime
from time import perf_counter_ns

from . import (
    autonomy,
    behavior,
    discovery,
    induction,
    laboratory,
    packed_search,
    pipeline,
    primitives,
    relational,
    tomorrow_tasks,
    transfer,
    transfer_bank,
)
from .behavior import execute
from .discovery_library import _tree
from .transfer_bank import balanced, portfolio, static_bank
from .verified_library import digest


def now():
    return datetime.now(UTC).isoformat()


def version():
    return digest(
        [
            inspect.getsource(m)
            for m in (
                primitives,
                packed_search,
                transfer,
                tomorrow_tasks,
                behavior,
                discovery,
                induction,
                pipeline,
                relational,
            )
        ]
    )


def protocol():
    return digest([inspect.getsource(m) for m in (laboratory, transfer_bank, _trial, _run, summarize)])


def save(path, data):
    payload = dict(data, checksum=digest(data))
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    autonomy._atomic(path, gzip.compress(blob, mtime=0))


def read(path):
    with gzip.open(path) as f:
        data = json.load(f)
    if data.pop("checksum", None) != digest(data):
        raise ValueError(f"Corrupt snapshot {path.name}")
    return data


def exclusions(paths):
    """Exclude prior exams, including gates and the earlier standalone autonomy audit."""
    ids = set()
    for path in paths:
        if path.is_dir():
            for stage in ("start", "end"):
                ids.update(read(path / (stage + ".gz"))["excluded"])
            ids.update(row["id"] for row in read(path / "submissions.gz")["rows"])
        else:
            with gzip.open(path) as f:
                prior = json.load(f)
            ids.update(prior["excluded"])
            ids.update(row["task"] for row in prior["records"])
    return ids


def _policies(start, end):
    policies = {
        "cold": [],
        "static": static_bank(),
        **{f"gen{x['generation']}": x["bank"] for x in start["history"] if x["bank"]},
        "frozen": start["bank"],
        "practiced": end["bank"],
    }
    if start.get("balanced"):
        for name in ("frozen", "practiced"):
            policies["balanced_" + name] = balanced(autonomy.unpack(policies[name]))
    if start.get("portfolio"):
        policies["two_static"] = {"banks": [policies["static"], static_bank(21317)]}
        for name in ("frozen", "practiced"):
            policies["portfolio_" + name] = {"banks": [policies["static"], policies[name]]}
    if start.get("deployment"):
        policies["three_static"] = {"banks": [*transfer_bank.deployment(), static_bank(39019)]}
        for name in ("frozen", "practiced"):
            policies["deployed_" + name] = {
                "banks": transfer_bank.deployment(autonomy.unpack(policies[name]))
            }
    return policies


def _validate_pair(start, end):
    if "protocol" in start and start["protocol"] != protocol():
        raise ValueError("Changed evaluation protocol")
    if start["compiler"] != end["compiler"] or start["version"] != end["version"]:
        raise ValueError("Mismatched implementation")
    current = digest(start["bank"])
    cycle, generation = start["cycle"], start["generation"]
    for step in end["steps"]:
        cycle += 1
        if step["cycle"] != cycle or step["parent"] != current:
            raise ValueError("Practice fork or rollback between snapshots")
        if step["accepted"]:
            current = step["proposal"]
            generation = cycle
    if current != digest(end["bank"]) or cycle != end["cycle"] or generation != end["generation"]:
        raise ValueError("Practice and final bank disagree")
    if digest(end["policies"]) != digest(_policies(start, end)):
        raise ValueError("Policy substitution")


def _snapshot(root, rigc, *, since=None):
    compiler = autonomy.compiler_id(rigc)
    with autonomy._lock(root):
        data = autonomy._load(root, compiler)
        first = max(1, data["cycles"] - autonomy.KEEP_REPORTS + 1) if since is None else since + 1
        if data["cycles"] < first - 1 or data["cycles"] - first >= autonomy.KEEP_REPORTS:
            raise ValueError("Practice history is discontinuous")
        exclude = set()
        steps = []
        for i in range(first, data["cycles"] + 1):
            with gzip.open(root / "rounds" / f"{i:08d}.json.gz") as f:
                report = json.load(f)
            if report["cycle"] != i or report["compiler"] != compiler:
                raise ValueError("Invalid cycle or compiler")
            for panel in [report["gate"], report.get("confirmation")]:
                if panel:
                    exclude.update(x["task"] for x in panel["pairs"])
            verdict = report["gate"]["summary"]
            steps.append(
                {
                    "cycle": i,
                    "parent": digest(report["parent"]["primitives"]),
                    "proposal": digest(report["proposal"]),
                    "accepted": verdict["accepted"],
                    "reason": verdict["reason"],
                    "practice": report["practice"],
                    "elapsed_ns": report.get("elapsed_ns"),
                }
            )
        exclude.update(x["task"] for x in data["active"]["retained"])
        return {
            "timestamp": now(),
            "compiler": compiler,
            "version": version(),
            "cycle": data["cycles"],
            "generation": data["active"]["generation"],
            "bank": data["active"]["primitives"],
            "history": [{"generation": p["generation"], "bank": p["primitives"]} for p in data["previous"]],
            "excluded": sorted(exclude),
            "steps": steps,
        }


def freeze(root, rigc, folder, *, unit=6, exclude=()):
    if not 1 <= unit <= 64:
        raise ValueError("Invalid cohort size")
    with autonomy._lock(folder):
        path = folder / "start.gz"
        if path.exists():
            raise FileExistsError("This match already has a frozen baseline")
        base = _snapshot(root, rigc)
        base["excluded"] = sorted(set(base["excluded"]) | set(exclude))
        base["unit"] = unit
        base["balanced"] = True
        base["portfolio"] = True
        base["deployment"] = True
        base["protocol"] = protocol()
        # A maximum of twelve distinct DAGs, all resident during measurement.
        base["history"] = base["history"][-4:]
        save(path, base)
        return base


def finish(root, rigc, folder):
    """Persist both sides before drawing the seed. Retries reuse sealed inputs."""
    start = read(folder / "start.gz")
    if start["compiler"] != autonomy.compiler_id(rigc) or start["version"] != version():
        raise ValueError("Code or compiler changed since freeze")
    end_path = folder / "end.gz"
    if not end_path.exists():
        end = _snapshot(root, rigc, since=start["cycle"])
        end["origin"] = digest(start)
        end["policies"] = _policies(start, end)
        _validate_pair(start, end)
        save(end_path, end)
    end = read(end_path)
    if end["origin"] != digest(start):
        raise ValueError("Mismatched snapshots")
    _validate_pair(start, end)
    path = folder / "exam.gz"
    if not path.exists():
        save(path, {"timestamp": now(), "after": digest(end), "seed": secrets.randbits(63)})
    exam = read(path)
    if exam["after"] != digest(end):
        raise ValueError("Exam identity changed")
    return start, end, exam


def cohort(start, end, exam):
    return tomorrow_tasks.generate(
        exam["seed"], set(start["excluded"]) | set(end["excluded"]), unit=start["unit"]
    )


def _unique(policies):
    banks = {}
    copy = {}
    for name in sorted(policies):
        spec = policies[name]
        bank = tuple(autonomy.unpack(x) for x in (spec["banks"] if isinstance(spec, dict) else [spec]))
        if bank in banks:
            copy[name] = banks[bank]
        else:
            banks[bank] = name
    return {name: bank for bank, name in banks.items()}, copy


def _trial(task, banks, rigc):
    queries = []

    def answer(rows):
        queries.append(rows)
        return task.answer(rows)

    start = perf_counter_ns()
    run = portfolio(answer, rigc, banks) if len(banks) > 1 else transfer.solve(answer, rigc, bank=banks[0])
    elapsed = perf_counter_ns() - start
    return {
        "plan": run.plan.key if run.plan else None,
        "queries": len(queries),
        "observations": [digest(x) for x in queries],
        "joined": run.attempts[-1]["joined"],
        "rounds": len(run.attempts),
        "expressions": sum(x["expressions"] for x in run.attempts),
        "samples": [elapsed],
    }


def _run(tasks, policies, rigc, seed):
    banks, aliases = _unique(policies)
    # Equal warm start. Eviction from the small shared DAG cache must not
    # depend on whether we measured four or five historical generations.
    primitives._expand.cache_clear()
    setup = {}
    for name, sequence in banks.items():
        start = perf_counter_ns()
        for bank in sequence:
            primitives._expand(bank)
        setup[name] = perf_counter_ns() - start
    results = []
    order = list(banks)
    rng = random.Random(seed)
    for i, task in enumerate(tasks):
        if i % 6 == 0:
            autonomy.idle()
        rng.shuffle(order)
        trials = {}
        for name in order + order[::-1]:
            row = _trial(task, banks[name], rigc)
            if name in trials:
                prior = trials[name]
                if any(row[k] != prior[k] for k in row if k != "samples"):
                    raise RuntimeError("Non-deterministic synthesis")
                prior["samples"].extend(row["samples"])
            else:
                trials[name] = row
        results.append(
            {"id": task.fingerprint, "suite": task.suite, "level": len(task.cascade), "arms": trials}
        )
    autonomy.idle()
    return {"rows": results, "aliases": aliases, "setup_ns": setup}


def match(root, rigc, folder):
    with autonomy._lock(folder):
        start, end, exam = finish(root, rigc, folder)
        path = folder / "submissions.gz"
        if not path.exists():
            tasks = cohort(start, end, exam)
            result = _run(tasks, end["policies"], rigc, exam["seed"])
            if autonomy.compiler_id(rigc) != start["compiler"]:
                raise ValueError("Compiler changed during evaluation")
            save(path, dict(result, exam=digest(exam), timestamp=now()))
        data = read(path)
        key = folder / "audit.gz"
        if not key.exists():
            save(key, {"submissions": digest(data), "seed": secrets.randbits(63), "timestamp": now()})
        return replay(folder, rigc)


def replay(folder, rigc):
    """Read-only audit. Use fresh native executions, including the hidden checks."""
    start, end, exam, data, audit = [
        read(folder / (name + ".gz")) for name in ("start", "end", "exam", "submissions", "audit")
    ]
    if (
        autonomy.compiler_id(rigc) != start["compiler"]
        or start["version"] != version()
        or end["origin"] != digest(start)
        or exam["after"] != digest(end)
        or data["exam"] != digest(exam)
        or audit["submissions"] != digest(data)
    ):
        raise ValueError("Broken exam chain")
    _validate_pair(start, end)
    tasks = cohort(start, end, exam)
    banks, aliases = _unique(end["policies"])
    if aliases != data["aliases"]:
        raise ValueError("Invalid shared arm")
    probes = tuple(tomorrow_tasks.private_probes(audit["seed"]))
    private = {digest(x) for x in probes}
    for task, row in zip(tasks, data["rows"], strict=True):
        if (
            row["id"] != task.fingerprint
            or row["suite"] != task.suite
            or row["level"] != len(task.cascade)
            or banks.keys() != row["arms"].keys()
        ):
            raise ValueError("Exam composition changed")
        expected = tuple(task.answer(x) for x in probes)
        for sample in row["arms"].values():
            if len(sample["samples"]) != 2 or any(type(n) is not int or n <= 0 for n in sample["samples"]):
                raise ValueError("Invalid timing")
            if (
                private.intersection(sample["observations"])
                or len(sample["observations"]) != sample["queries"]
                or len(set(sample["observations"])) != sample["queries"]
            ):
                raise ValueError("Invalid or overlapping public queries")
            sample["status"] = "abstain"
            if sample["plan"] is not None:
                candidate = transfer.Circuit(*_tree(sample["plan"]))
                observed = execute(candidate, probes, rigc)
                sample["status"] = "correct" if observed == expected else "wrong"
        row["arms"].update({k: row["arms"][v] for k, v in aliases.items()})
    return summarize(start, end, data, probes)


def _score(rows, name):
    arr = [x["arms"][name] for x in rows]
    return {
        "correct": sum(x["status"] == "correct" for x in arr),
        "wrong": sum(x["status"] == "wrong" for x in arr),
        "abstained": sum(x["status"] == "abstain" for x in arr),
        "queries": sum(x["queries"] for x in arr),
        "expressions": sum(x["expressions"] for x in arr),
        "joined_correct": sum(x["joined"] and x["status"] == "correct" for x in arr),
        "seconds": round(sum(sum(x["samples"]) / 2 for x in arr) / 1e9, 6),
    }


def paired(rows, a, b):
    def wins(row, arm):
        return row["arms"][arm]["status"] == "correct"

    common = [x for x in rows if wins(x, a) and wins(x, b)]
    return {
        "gained": [x["id"] for x in rows if wins(x, b) and not wins(x, a)],
        "lost": [x["id"] for x in rows if wins(x, a) and not wins(x, b)],
        "common": len(common),
        "common_seconds": [_score(common, k)["seconds"] for k in (a, b)],
    }


def summarize(start, end, data, probes):
    rows = data["rows"]
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["suite"], []).append(row)
        if row["suite"] == "scale":
            groups.setdefault("depth" + str(row["level"]), []).append(row)
    summaries = {}
    for label, selected in groups.items():
        summaries[label] = {
            "size": len(selected),
            "scores": {k: _score(selected, k) for k in sorted(end["policies"])},
            "practice": paired(selected, "frozen", "practiced"),
            "vs_static": paired(selected, "static", "practiced"),
        }
        if start.get("balanced"):
            summaries[label].update(
                balanced_practice=paired(selected, "balanced_frozen", "balanced_practiced"),
                balanced_vs_static=paired(selected, "static", "balanced_practiced"),
                balanced_vs_raw=paired(selected, "practiced", "balanced_practiced"),
            )
        if start.get("portfolio"):
            summaries[label].update(
                portfolio_practice=paired(selected, "portfolio_frozen", "portfolio_practiced"),
                portfolio_vs_two_static=paired(selected, "two_static", "portfolio_practiced"),
                portfolio_vs_static=paired(selected, "static", "portfolio_practiced"),
            )
        if start.get("deployment"):
            summaries[label].update(
                deployed_practice=paired(selected, "deployed_frozen", "deployed_practiced"),
                deployed_vs_three_static=paired(selected, "three_static", "deployed_practiced"),
                deployed_vs_two_static=paired(selected, "two_static", "deployed_practiced"),
            )
    steps = end["steps"]
    unchanged = start["bank"] == end["bank"]
    delta = summaries["all"]["practice"]
    verdict = "unchanged" if unchanged else "mixed"
    if (
        not unchanged
        and not delta["lost"]
        and delta["gained"]
        and not summaries["all"]["scores"]["practiced"]["wrong"]
    ):
        verdict = "coverage gain"
    return {
        "from": start["generation"],
        "to": end["generation"],
        "cycles": len(steps),
        "practice_queries": sum(x["practice"]["training_queries"] for x in steps),
        "practice_seconds": round(sum(x["elapsed_ns"] for x in steps) / 1e9, 3)
        if all(x["elapsed_ns"] is not None for x in steps)
        else None,
        "verdict": verdict,
        "shared_trials": data["aliases"],
        "audit_probes": digest(probes),
        "panel": summaries,
    }
