"""Differential checks for learned operations and fault injection for promotions."""

import itertools
import json
import random
import subprocess

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.discovery import discover
from rigai.rigtrain.laboratory import (
    Challenge,
    audit_probes,
    decision,
    generate,
    reserved,
)
from rigai.rigtrain.packed_search import Lanes
from rigai.rigtrain.pipeline import MAX, MIN, wrap
from rigai.rigtrain.primitives import decode, match, mine, propose
from rigai.rigtrain.relational import OPS, Program

TREE = ["sub", ["mul", None, None], None]
BANK = (decode(TREE),)


def test_packed_matches_scalar():
    rng = random.Random(813)
    values = [MIN, MIN + 1, -(2**32), -2, -1, 0, 1, 2, 2**32, MAX - 1, MAX]
    pairs = list(itertools.product(values, repeat=2))
    pairs += [(rng.randint(MIN, MAX), rng.randint(MIN, MAX)) for _ in range(300)]
    lanes = Lanes(len(pairs))
    left, right = map(lanes.pack, zip(*pairs))
    for op, impl in OPS.items():
        expected = tuple(wrap(impl(a, b)) for a, b in pairs)
        result = lanes.ops[op](left, right)
        assert tuple(map(wrap, lanes.unpack(result))) == expected
        expr = lanes.join({left: "a", right: "b"}, result)
        assert expr and Program(expr).run(pairs) == expected


def test_primitives_generalize_and_validate():
    # The source fragment has a repeated argument. The new use changes both
    # arguments and adds a running state that was absent from the source.
    source = Program(("sub", ("mul", "a", "a"), "b"))
    assert propose((), [source]) == BANK
    assert not mine(Program("a", order=511))
    target = Program(("max", ("sub", ("mul", "a", "prev"), "b"), "a"))
    examples = {x: target.run(x) for x in (WITNESS, CROSS_CHECK)}
    assert match((), examples)[0] is None
    candidate, _ = match(BANK, examples)
    assert candidate and all(candidate.run(x) == target.run(x) for x in audit_probes(71))
    for malformed in (
        None,
        True,
        ["call", None, None],
        ["add", None, None],
        ["mul", TREE, "prev"],
        ["sub", TREE, TREE],
    ):
        with pytest.raises(ValueError):
            decode(malformed)
    with pytest.raises(ValueError):
        autonomy.unpack([TREE, TREE])


def test_failure_teaching_and_permanent_split():
    for seed in range(8):
        training = generate(seed, 20)
        heldout = generate(seed, 20, holdout=True)
        assert not any(reserved(x.fingerprint) for x in training)
        assert all(reserved(x.fingerprint) for x in heldout)
        assert [x.fingerprint for x in training] == [x.fingerprint for x in generate(seed, 20)]
    task = Challenge("mixed", (max, (min, 0, (OPS["mul"], 1, 2)), 2))
    assert len(list(task.parts())) == 1


def test_overflow_refutes_appealing_alias():
    rigc = default_rigc_bin()
    if not rigc.is_file():
        pytest.skip("Set RIGC_BIN")

    def teacher(rows):
        last = 0
        out = []
        for a, b in rows:
            last = max(a, wrap(b * b), min(last, 0))
            out.append(last)
        return tuple(out)

    alias = Program(("max", "a", ("mul", "b", "b")))
    assert all(teacher(r) == alias.run(r) for r in (WITNESS, CROSS_CHECK))
    run = discover(teacher, rigc, primitives=BANK, budget=60, fallback=False, active=False)
    assert "counterexample" in run.attempts[0]
    if run.plan:
        probes = audit_probes(572)
        assert execute(run.plan, probes, rigc) == tuple(teacher(x) for x in probes)


def scores(correct, duration, *, total=6, wrong=False):
    return [
        {
            "status": "correct" if i < correct else "wrong" if wrong else "abstain",
            "ns": duration,
            "queries": 2,
            "fast": False,
        }
        for i in range(total)
    ]


def pairs(before, after):
    return [{"before": x, "after": y} for x, y in zip(before, after, strict=True)]


def test_speed_and_quality_vetoes():
    base = scores(4, 100)
    assert decision(pairs(base, scores(5, 98)))["reason"] == "coverage"
    assert decision(pairs(base, scores(4, 80)))["reason"] == "speed"
    slow_failures = scores(4, 70)
    slow_failures[-1]["ns"] = 1000
    dropped = scores(5, 70)
    dropped[0], dropped[-1] = dropped[-1], dropped[0]
    for after in (slow_failures, dropped, scores(5, 110), scores(4, 99), scores(5, 25, wrong=True)):
        assert not decision(pairs(base, after))["accepted"]


def test_busy_and_exclusive(monkeypatch, tmp_path):
    monkeypatch.setattr(
        autonomy.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, "busy: gaming")
    )
    with pytest.raises(autonomy.Deferred):
        autonomy.idle()
    with autonomy._lock(tmp_path), pytest.raises(autonomy.Deferred):
        autonomy.cycle(tmp_path, tmp_path / "unused")


def test_atomic_rollback_and_checksum(tmp_path, monkeypatch):
    rigc = tmp_path / "rigc"
    rigc.write_bytes(b"fixture")
    compiler = autonomy.compiler_id(rigc)
    monkeypatch.setattr(autonomy, "idle", lambda: None)

    def lesson(*args):
        return BANK, set(), {"loss": {"mixed": 1.0}}

    monkeypatch.setattr(autonomy, "study", lesson)

    def contest(*args, **kwargs):
        rows = pairs(scores(5, 100), scores(5, 80))
        return {"summary": decision(rows), "pairs": rows}

    monkeypatch.setattr(autonomy, "compare", contest)
    assert autonomy.cycle(tmp_path, rigc, seed=555)["generation"] == 1
    assert autonomy.load_policy(tmp_path, compiler) == BANK
    old = (tmp_path / "state.json").read_bytes()
    with pytest.raises(ValueError, match="Compiler"):
        autonomy.load_policy(tmp_path, "stale")
    with monkeypatch.context() as mp:

        def fail(*args):
            raise OSError("no space")

        mp.setattr(autonomy, "_save", fail)
        with pytest.raises(OSError):
            autonomy.cycle(tmp_path, rigc, seed=556)
    assert old == (tmp_path / "state.json").read_bytes()
    autonomy.rollback(tmp_path, compiler)
    assert autonomy.load_policy(tmp_path, compiler) is None
    with pytest.raises(autonomy.Deferred):
        autonomy.cycle(tmp_path, rigc)
    autonomy.resume(tmp_path)
    data = json.loads((tmp_path / "state.json").read_text())
    data["active"]["primitives"] = [TREE]
    (tmp_path / "state.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        autonomy.load_policy(tmp_path, compiler)


def test_confirmation_can_block_promotion(monkeypatch, tmp_path):
    rigc = tmp_path / "rigc"
    rigc.write_bytes(b"fixture")
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(autonomy, "study", lambda *args: (BANK, set(), {"loss": {}}))

    def contest(*args, full=False, **kw):
        rows = pairs(scores(5, 100), scores(4 if full else 5, 60))
        return {"summary": decision(rows), "pairs": rows}

    monkeypatch.setattr(autonomy, "compare", contest)
    state = autonomy.cycle(tmp_path, rigc, seed=777)
    assert state["generation"] == 0 and state["cycles"] == 1
    assert state["last"]["reason"] == "failed default-budget confirmation"
