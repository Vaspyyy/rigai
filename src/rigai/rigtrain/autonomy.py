"""One bounded practice-and-promotion cycle. Persistent state contains only data."""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import secrets
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

from .laboratory import attempt, audit_probes, compare, generate, study
from .primitives import MAX_PRIMITIVES, decode
from .verified_library import digest

VERSION = 1
GATE_SIZE = 24
GATE_BUDGET = 2400
KEEP_REPORTS = 48


class Deferred(RuntimeError):
    """No new policy may go live while timing or locking is unreliable."""


def home():
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "rigai" / "autonomy"


def idle():
    try:
        load = subprocess.run(["pulse", "load"], capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Deferred("Cannot establish host load") from exc
    if "busy:" in load.stdout or "quiet:" not in load.stdout:
        raise Deferred(load.stdout.strip() or "Host load unknown")


def _atomic(path, blob):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(blob)
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(path)


def _save(root, data):
    payload = {**data, "checksum": digest(data)}
    _atomic(root / "state.json", json.dumps(payload, indent=2).encode() + b"\n")


def unpack(trees):
    if not isinstance(trees, list) or len(trees) > MAX_PRIMITIVES:
        raise ValueError("Invalid primitive bank")
    policy = tuple(decode(x) for x in trees)
    if len(set(policy)) != len(policy):
        raise ValueError("Duplicate primitives")
    return policy


def _load(root, compiler):
    path = root / "state.json"
    if not path.exists():
        return {
            "version": VERSION,
            "compiler": compiler,
            "cycles": 0,
            "loss": {},
            "previous": [],
            "active": {"generation": 0, "primitives": [], "retained": []},
            "last": None,
        }
    data = json.loads(path.read_bytes())
    if data.pop("checksum", None) != digest(data) or data["version"] != VERSION:
        raise ValueError("Invalid autonomy state or checksum")
    if data["compiler"] != compiler:
        raise ValueError("Compiler changed. The previous policy is inactive until revalidated.")
    for version in [data["active"], *data["previous"]]:
        unpack(version["primitives"])
    return data


def load_policy(root, compiler):
    version = _load(root, compiler)["active"]
    return unpack(version["primitives"]) or None


@contextmanager
def _lock(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "cycle.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Deferred("A cycle is already running") from exc
        yield


def status(root, compiler):
    data = _load(root, compiler)
    return {
        "state": str(root),
        "paused": (root / "paused").exists(),
        "cycles": data["cycles"],
        "generation": data["active"]["generation"],
        "primitives": len(data["active"]["primitives"]),
        "previous": [x["generation"] for x in data["previous"]],
        "last": data["last"],
    }


def pause(root):
    _atomic(root / "paused", b"Paused by operator\n")


def resume(root):
    (root / "paused").unlink(missing_ok=True)


def rollback(root, compiler):
    pause(root)
    with _lock(root):
        data = _load(root, compiler)
        if not data["previous"]:
            raise ValueError("No previous policy")
        data["active"] = data["previous"].pop()
        data["last"] = {"reason": "operator rollback", "accepted": False}
        _save(root, data)


def _retention(rigc, policy, retained, seed):
    audit = audit_probes(seed)
    for entry in retained:
        task = generate(entry["seed"], GATE_SIZE, holdout=True)[entry["index"]]
        if task.fingerprint != entry["task"]:
            raise ValueError("Retention challenge generator changed")
        score, _ = attempt(task, policy, rigc, audit=audit, budget=GATE_BUDGET)
        if score["status"] != "correct":
            return False
    return True


def compiler_id(rigc):
    return hashlib.sha256(rigc.read_bytes()).hexdigest()


def cycle(root, rigc, *, seed=None):
    """Only a successful transaction can replace state.json. Never write into source."""

    def checkpoint():
        if (root / "paused").exists():
            raise Deferred("Practice is paused")
        idle()

    with _lock(root):
        checkpoint()
        started = perf_counter_ns()
        compiler = compiler_id(rigc)
        state = _load(root, compiler)
        champion = state["active"]
        policy = unpack(champion["primitives"])
        train_seed = secrets.randbits(63) if seed is None else seed
        candidate, used, lesson = study(rigc, policy, train_seed, state["loss"])
        checkpoint()
        # Draw the evaluation after the candidate has been frozen.
        test_seed = secrets.randbits(63) if seed is None else seed + 1000003
        tasks = generate(test_seed, GATE_SIZE, holdout=True)
        if used.intersection(x.fingerprint for x in tasks):
            raise RuntimeError("Training overlap")
        result = compare(
            rigc, policy, candidate, tasks, test_seed + 1, budget=GATE_BUDGET, checkpoint=checkpoint
        )
        verdict = result["summary"]
        retained = list(champion["retained"])
        if policy == candidate:
            verdict.update(accepted=False, reason="unchanged")
        if verdict["accepted"] and not _retention(rigc, candidate, retained, test_seed + 2):
            verdict.update(accepted=False, reason="lost a retained challenge")
        confirmation = None
        if verdict["accepted"]:
            # The fast gate must transfer to the actual default search. The
            # second panel has never participated in proposing this bank.
            exclude = {x.fingerprint for x in tasks}
            extra = generate(test_seed + 3, 12, holdout=True, exclude=exclude)
            confirmation = compare(
                rigc, policy, candidate, extra, test_seed + 4, budget=12000, full=True, checkpoint=checkpoint
            )
            proof = confirmation["summary"]
            verdict["confirmation"] = proof
            if (
                proof["after"]["wrong"]
                or proof["common"] != proof["before"]["correct"]
                or proof["common"] < 4
                or proof["speedup"] < 1
                or proof["common_speedup"] < 1
            ):
                verdict.update(accepted=False, reason="failed default-budget confirmation")
        checkpoint()
        if compiler_id(rigc) != compiler:
            raise Deferred("Compiler changed during a cycle")
        number = state["cycles"] + 1
        report = {
            "cycle": number,
            "timestamp": datetime.now(UTC).isoformat(),
            "compiler": compiler,
            "train_seed": train_seed,
            "test_seed": test_seed,
            "parent": champion,
            "proposal": candidate,
            "practice": lesson,
            "gate": result,
            "confirmation": confirmation,
            "elapsed_ns": perf_counter_ns() - started,
        }
        history = root / "rounds"
        _atomic(
            history / f"{number:08d}.json.gz",
            gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0),
        )
        if verdict["accepted"]:
            retained.extend(
                {"seed": test_seed, "index": i, "task": pair["task"]}
                for i, pair in enumerate(result["pairs"])
                if pair["before"]["status"] != "correct" and pair["after"]["status"] == "correct"
            )
            state["previous"] = (state["previous"] + [champion])[-6:]
            state["active"] = {"generation": number, "primitives": candidate, "retained": retained[-16:]}
        state.update(
            cycles=number,
            loss=lesson["loss"],
            last={"timestamp": report["timestamp"], "practice": lesson, **verdict},
        )
        _save(root, state)
        for old in sorted(history.glob("[0-9]" * 8 + ".json.gz"))[:-KEEP_REPORTS]:
            old.unlink(missing_ok=True)
        return status(root, compiler)
