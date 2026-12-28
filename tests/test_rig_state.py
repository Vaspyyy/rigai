"""Semantic, negative and native tests for Rig's inferred event memory."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import state_library, state_search, tomorrow
from rigai.rigtrain.behavior import execute
from rigai.rigtrain.pipeline import MAX, MIN, wrap
from rigai.rigtrain.state_ir import LIMIT, Machine, Memory
from rigai.rigtrain.verified_library import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import bench_rig_state as bench
    import rig_state_cases as cases
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_reject_invalid_state_programs():
    update = ("add", "x", "s")
    invalid = [
        ("a", 1, None, 0, update),
        ("a", 2, None, LIMIT + 1, update),
        ("a", False, None, 0, update),
        ("a", 0, None, 1, update),
        ("a", 0, ("b", "ge", 33), 0, update),
        ("a", 0, ("b", "%0", 1), 0, update),
        ("a", 0, None, 0, ("rank", ())),
        ("a", 0, None, 2, ("rank", (0, 2))),
        ("a", 0, None, 2, ("rank", (0, -1))),
        ("a", 0, None, 2, ("rank", (0, True))),
        ("a", 0, None, 2, ("rank", (0,))),
        (("call", "a", "b"), 2, None, 0, update),
        ("a", 0, None, 0, ("add", "a", "x")),
        ("a", 0, None, 0, ("add", "s", ("sub", "x", ("mul", "s", ("xor", "x", "s"))))),
    ]
    for spec in invalid:
        with pytest.raises(ValueError):
            Memory(*spec)
    m = Memory("a", 0, None, 0, update)
    for x in ("i", "%addr", True, 19, ("fold", "a", "b")):
        with pytest.raises(ValueError):
            Machine(x, m)
    with pytest.raises(ValueError):
        Machine("a", m).source(("bad", "names"))


@pytest.mark.parametrize("address, modulus", [(0, 0), ("a", 0), ("b", 7), ("i", 8), (("xor", "a", "b"), 32)])
@pytest.mark.parametrize("capacity", [0, 2, 7, 32])
def test_native_equivalence(rigc, address, modulus, capacity):
    rng = random.Random(437)
    edges = (MIN, MAX, -65, 0, 12, 65)
    rows = tuple((rng.choice(edges), rng.choice(edges)) for _ in range(161))
    probes = ((), ((0, 0),), rows, ((12, 65),) * 259, (), rows, *cases.private(4231))
    steps = [("max", "x", ("add", "s", "x"))]
    if capacity:
        steps.append(("rank", tuple(rng.randrange(i) for i in range(1, capacity + 1))))
    for step in steps:
        memory = Memory(address, modulus, ("b", "lt", 0), capacity, step)
        plan = Machine(("sub", "a", "b"), memory)
        assert execute(plan, probes, rigc) == tuple(plan.run(x) for x in probes)


def test_separate_interleaved_accounts_and_resets():
    plan = Machine("b", Memory("a", 0, ("b", "lt", 0), 3, ("add", "s", "x")))
    rows = ((7, 3), (-7, 1), (7, 6), (7, 12), (-7, 6), (7, 2), (-7, -3), (-7, 7), (7, 4))
    assert plan.run(rows) == (3, 1, 9, 21, 7, 20, -3, 4, 18)
    assert plan.run(rows[:1]) == (3,)


def test_learn_a_read_table_not_a_formula(rigc):
    ranks = (0, 0, 2, 1, 0, 5, 4, 6, 2)
    oracle = cases.Contract("order", 0, 0, 0, None, len(ranks), ranks)
    result = state_search.solve(oracle.answer, rigc)
    assert result.plan and result.plan.memory.update == ("rank", ranks)
    probes = tuple(cases.private(754))
    assert execute(result.plan, probes, rigc) == tuple(oracle.answer(p) for p in probes)


def test_masked_eviction_is_refuted(rigc):
    # Many zero deposits make a finite queue appear to remember a total forever.
    oracle = cases.Contract("buckets", 12, 4, 13, -12, 10, (), True)
    result = state_search.solve(oracle.answer, rigc)
    assert result.plan and result.plan.memory.retention == 10
    assert result.attempts[0]["proposal"][1][3] == 0
    assert result.attempts[0]["counterexample_length"] > 10
    assert all(result.plan.run(p) == oracle.answer(p) for p in cases.private(584392))


@pytest.mark.parametrize(
    "oracle",
    [
        cases.Contract("buckets", 22, 3, 10, 11, 7, (), True),
        cases.Contract("sessions", 16, 3, 0, 14, 8, ()),
    ],
)
def test_threshold_probes_hit_the_same_cell(oracle, rigc):
    result = state_search.solve(oracle.answer, rigc)
    assert result.plan and result.plan.memory.reset[2] == oracle.clear_at
    probes = tuple(cases.private(2904))
    assert execute(result.plan, probes, rigc) == tuple(oracle.answer(p) for p in probes)


def test_refuse_and_native_veto(rigc, monkeypatch):
    assert not state_search.solve(lambda rows: (), rigc).plan
    assert not state_search.solve(lambda rows: tuple(range(len(rows))), rigc).plan
    assert not state_search.solve(lambda rows: tuple(x for x, y in reversed(rows)), rigc).plan
    with pytest.raises(ValueError):
        state_search.solve(lambda rows: (MAX + 1,), rigc)
    with pytest.raises(ValueError):
        state_search.solve(lambda rows: (), rigc, budget=0)
    monkeypatch.setattr(state_search, "execute", lambda *a: ())
    result = state_search.solve(balance, rigc)
    assert not result.plan and result.reason == "native mismatch"


def balance(rows):
    ledgers = {}
    for customer, amount in rows:
        ledgers[customer] = wrap(ledgers.get(customer, 0) + amount)
        yield ledgers[customer]


def test_archive_replay_and_transfer(rigc, tmp_path):
    library = state_library.Library(rigc)
    with pytest.raises(ValueError, match="training"):
        library.learn(balance, split="test")
    first = library.learn(balance, split="train")
    assert first.plan
    file = tmp_path / "bank.json"
    library.save(file)
    restored = state_library.Library.load(file, rigc)

    def weighted(rows):
        return balance((a, a * b) for a, b in rows)

    assert not state_search.solve(weighted, rigc, budget=1).plan
    result = restored.solve(weighted, budget=1)
    assert result.plan and result.attempts[0]["reuse_hit"]
    assert result.plan.value != first.plan.value
    assert result.plan.memory == first.plan.memory
    assert len(restored.controllers) == 1
    data = json.loads(file.read_bytes())
    del data["checksum"]
    data["entries"][0][1] = "changed"
    file.write_text(json.dumps({**data, "checksum": digest(data)}))
    with pytest.raises(ValueError, match="replay"):
        state_library.Library.load(file, rigc)


def test_change_key_deposit_reset_and_horizon_keep_only_update(rigc):
    library = state_library.Library(rigc)
    first = cases.Contract("ledger", 0, 3, 0, None, 0, ())
    second = cases.Contract("sessions", 13, 3, 0, -8, 5, (), True)
    base = library.learn(first.answer, split="train").plan
    assert base and base.memory.address == "a"
    for strategy in ("whole", "simple", "parts"):
        result = state_search.solve(
            second.answer, rigc, budget=128, known=library.controllers, strategy=strategy
        )
        assert sum(a["transitions"] for a in result.attempts) <= 128
        if strategy != "parts":
            assert not result.plan
            continue
        assert result.plan and result.attempts[-1]["priority_hit"] and not result.attempts[-1]["reuse_hit"]
        m = result.plan.memory
        assert m.update == base.memory.update and m.address == "b" and m.retention == 5
        assert m.reset == ("a", "lt", -8) and result.plan.value != base.value
        assert all(result.plan.run(p) == second.answer(p) for p in cases.private(61539))


def test_priorities_only_reorder_and_never_repeat_trials():
    seen = Memory("a", 0, None, 0, ("add", "x", ("mul", "s", "x")))
    groups = [[(1, 0, 1, 1), (3, 2, 2, 3), (4, -1, 2, 2), (4, 7, 3, 5)]]
    all_updates = set(state_search._updates())
    by_strategy = {}
    for strategy in ("whole", "simple", "parts"):
        priorities = state_search._priorities([seen], strategy)
        trials = {}
        for reset, _, rank, updates in state_search._schedule(groups, priorities):
            assert rank == (reset not in trials)
            prior = trials.setdefault(reset, set())
            assert not prior.intersection(updates)
            prior.update(updates)
        assert len(trials) > 1 and all(v == all_updates for v in trials.values())
        by_strategy[strategy] = trials
    assert by_strategy["parts"] == by_strategy["whole"] == by_strategy["simple"]
    with pytest.raises(ValueError):
        state_search._priorities([seen], "unknown")


def test_admission_rechecks_the_teacher(rigc):
    library = state_library.Library(rigc)
    hidden = next(rows for rows in state_library.admission(58391) if len(rows) == 237)

    def deceptive(rows):
        return (0,) * len(rows) if rows == hidden else balance(rows)

    result = library.learn(deceptive, split="train")
    assert not result.plan and not library.controllers and result.reason == "admission mismatch"


def test_reject_audit_overlap():
    probe = ((1, 2),)
    record = {"arms": {"state": {"public": [digest(probe)]}}}
    with pytest.raises(ValueError, match="leaked"):
        bench.verify(record, cases.curriculum(23)[0], (probe,), {digest(probe)}, None)


def test_exam_requires_sealed_answers_and_excludes_previous_draws(tmp_path):
    frozen = {"excluded": ["pilot"]}
    exam = {"freeze": digest(frozen)}
    responses = {
        "exam": digest(exam),
        "records": [{"suite": "regression", "id": "seen"}, {"suite": "fresh", "id": "unseen"}],
    }
    for name, obj in [
        ("freeze", frozen),
        ("exam", exam),
        ("submissions", responses),
        ("audit", {"submissions": digest(responses)}),
    ]:
        tomorrow.save(tmp_path / (name + ".gz"), obj)
    assert bench.exclusions(tmp_path) == {"pilot", "unseen"}
    responses["records"].reverse()
    tomorrow.save(tmp_path / "submissions.gz", responses)
    with pytest.raises(ValueError, match="audit chain"):
        bench.replay(tmp_path, None)


def test_control_must_be_separate_and_size_matched(tmp_path, rigc):
    library = state_library.Library(rigc)
    assert library.learn(balance, split="train").plan
    control = state_library.Library(rigc)
    archive = tmp_path / "memory.json"
    alternative = tmp_path / "control.json"
    library.save(archive)
    control.save(alternative)
    frozen = {
        "version": bench.version(),
        "compiler": library.compiler,
        "library": digest(json.loads(archive.read_bytes())),
        "control": digest(json.loads(alternative.read_bytes())),
    }
    with pytest.raises(ValueError, match="Unequal library"):
        bench.check(frozen, archive, rigc)
    library.save(alternative)
    with pytest.raises(ValueError, match="Changed control"):
        bench.check(frozen, archive, rigc)
    used = {cases._signature(t) for t in cases.curriculum(77)}
    independent = bench.independent_tasks(92, used)
    sample = {cases._signature(next(independent)) for _ in range(25)}
    assert len(sample) == 25 and not used.intersection(sample)


def test_control_and_practice_scored_per_request():
    def row(key, correct):
        arms = {
            name: {
                "status": "correct" if name in correct else "abstain",
                "ns": 1,
                "public": [1],
                "transitions": 1,
                "reused": False,
                "priority": False,
                "refinements": 0,
            }
            for name in bench.arms_for("new_contract")
        }
        return {"id": key, "arms": arms}

    scores = bench.summary([row("a", ["limited_practiced"]), row("b", ["limited_control"]), row("c", [])])
    assert scores["paired"]["limited_control_to_limited_practiced"] == {"gained": ["a"], "lost": ["b"]}
    assert scores["scores"]["limited_practiced"]["queries"] == 3


def test_cli_native_output(tmp_path, rigc):
    (tmp_path / "teachers.py").write_text("""
def totals(rows):
    d={}
    for a,b in rows:
        d[a]=(d.get(a,0)+b+2**63)%2**64-2**63
        yield d[a]
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [ROOT / "src", tmp_path])))
    cmd = [
        sys.executable,
        str(ROOT / "scripts/rig_stream.py"),
        "--discover",
        "teachers:totals",
        "--rigc",
        str(rigc),
    ]
    for extra in [
        ["--transfer", "--no-practice"],
        ["--stateful", "--archive", str(tmp_path / "bank.json"), "--learn"],
    ]:
        run = subprocess.run(cmd + extra, env=env, capture_output=True, text=True, check=True)
        assert run.stdout.startswith("fn stream(") and "seek(" in run.stdout
        assert json.loads(run.stderr)["result"] == "native match"
    assert len(state_library.Library.load(tmp_path / "bank.json", rigc).controllers) == 1
