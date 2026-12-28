"""Semantic, negative and native tests for Rig's inferred event memory."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import state_evidence, state_library, state_search, tomorrow
from rigai.rigtrain.behavior import execute
from rigai.rigtrain.pipeline import MAX, MIN, wrap
from rigai.rigtrain.state_ir import LIMIT, Machine, Memory, evaluate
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
                "abandoned": 0,
                "index_trials": 0,
                "route": None,
                "public_rows": 2,
            }
            for name in bench.arms_for("new_contract")
        }
        return {"id": key, "arms": arms}

    scores = bench.summary([row("a", ["limited_practiced"]), row("b", ["limited_control"]), row("c", [])])
    assert scores["paired"]["limited_control_to_limited_practiced"] == {"gained": ["a"], "lost": ["b"]}
    assert scores["scores"]["limited_practiced"]["queries"] == 3


def test_unchanged_second_deposits_can_be_resets():
    groups = [
        [(5, 0, 8, 8), (5, -1, 7, 7)],  # Outside the bounds, may have reset.
        [(5, 0, 7, 7), (5, 2, 7, 7)],  # Inside, no plausible reset.
        [(5, 0, 1, 1), (5, 1, 2, 3), (5, 3, 7, 9)],
    ]
    facts = state_evidence.witnesses(groups)
    assert (8, 7, 7) not in facts
    assert (7, 7, 7) in facts and (1, 2, 3) in facts
    assert state_evidence.third_writes(groups, lambda s, x: s + x)
    assert not state_evidence.third_writes(groups, lambda s, x: s * x)
    assert not state_evidence.possible_rank(groups)
    assert not state_evidence.witnesses(groups[:2])


def test_backward_join_preserves_every_valid_expression():
    rng = random.Random(822)
    edges = (MIN, MAX, -13, -2, -1, 0, 1, 7, 18)
    pairs = [(rng.choice(edges), rng.choice(edges)) for _ in range(32)]
    updates = state_search._updates()
    for expr in updates:
        facts = tuple((s, x, evaluate(expr, {"s": s, "x": x})) for s, x in pairs)
        charges = []
        result = tuple(state_evidence.explore(updates, facts, charges.append))
        assert expr in result
        assert len(set(result)) == len(result)
        assert set(charges) == {"index_terms", "root_queries"}


def test_evidence_permits_real_reset_and_expiration():
    rng = random.Random(491)
    rows = tuple((rng.randrange(4), rng.randint(-15, 16)) for _ in range(160))
    for update in state_search._updates():
        memory = Memory("a", 0, ("b", "ge", 7), 2, update)
        replies = Machine("b", memory).run(rows)
        events = [(a, b, b, y) for (a, b), y in zip(rows, replies, strict=True)]
        groups = state_search._groups([events], "a", 0)
        assert state_evidence.third_writes(groups, memory.step)
        assert all(memory.step(s, x) == y for s, x, y in state_evidence.witnesses(groups))


def test_switch_to_unfamiliar_arithmetic_with_accounted_budget(rigc):
    bank = state_library.Library(rigc)
    assert bank.learn(balance, split="train").plan
    oracle = cases.Contract("ledger", 13, 5, 0, None, 0, (), True)
    result = bank.solve(oracle.answer, budget=128, question_budget=64)
    assert result.plan and result.questions <= 64
    last = result.attempts[-1]
    assert last["route"] == "explore" and last["abandoned"] and last["skipped_controllers"]
    assert last["root_queries"] and last["index_terms"] and last["contradictions"]
    total = 0
    for attempt in result.attempts:
        charges = sum(
            attempt.get(k, 0)
            for k in ("reuse_trials", "screens", "rank_trials", "extra_cuts", "index_terms", "root_queries")
        )
        assert charges == attempt["transitions"]
        total += charges
    assert total <= 128
    small = bank.solve(oracle.answer, budget=total - 1)
    assert not small.plan and sum(r["transitions"] for r in small.attempts) == total - 1
    assert all(result.plan.run(p) == oracle.answer(p) for p in cases.private(711))


def test_bank_changes_its_bonus_and_the_next_problem_reuses_it(rigc, tmp_path):
    def bonus(rows):
        totals = {}
        for account, amount in rows:
            value = totals[account] + 2 * amount if account in totals else amount
            totals[account] = wrap(value)
            yield totals[account]

    def adjusted_bonus(rows):
        return bonus((key, key * amount) for key, amount in rows)

    library = state_library.Library(rigc)
    assert library.learn(balance, split="train").plan
    before = library.solve(adjusted_bonus, budget=128, question_budget=64)
    assert before.plan and before.attempts[-1]["abandoned"]
    new = library.learn(bonus, split="train")
    assert new.plan and new.plan.run(((1, 5), (2, 7), (1, 7))) == (5, 7, 19)
    path = tmp_path / "bank.json"
    library.save(path)
    restored = state_library.Library.load(path, rigc)
    after = restored.solve(adjusted_bonus, budget=2, question_budget=64)
    assert after.plan == before.plan and after.questions == before.questions
    assert after.attempts[-1]["route"] == "whole" and before.attempts[-1]["transitions"] > 2
    assert len(restored.controllers) == 2
    # The bonus offer must not overwrite normal accounts.
    assert restored.solve(balance, budget=1).plan.memory == library.controllers[0]


def test_budget_protects_teacher_and_archive(rigc):
    bank = state_library.Library(rigc)
    calls = []

    def logged(rows):
        calls.append(rows)
        return balance(rows)

    for invalid in (False, 0, -1, 1.5):
        with pytest.raises(ValueError):
            bank.solve(logged, question_budget=invalid)
    assert not calls
    assert not bank.solve(logged, question_budget=3).plan
    assert len(calls) == 3
    calls.clear()
    unrestricted = bank.solve(balance).questions
    r = bank.learn(logged, split="train", question_budget=unrestricted)
    assert not r.plan and r.reason == "admission question budget exhausted"
    assert len(calls) == r.questions == unrestricted and not bank.controllers


def test_held_out_updates_have_independent_signatures():
    rng = random.Random(2221)
    probes = [(rng.randint(MIN, MAX), rng.randint(MIN, MAX)) for _ in range(80)]

    def signature(code):
        return tuple(cases.merge(code, s, x) for s, x in probes)

    generated = list(cases.unseen_updates(random.Random(99)))
    assert generated == list(cases.unseen_updates(random.Random(99)))
    signatures = set(map(signature, generated))
    assert len(signatures) == 64 and signatures.isdisjoint(map(signature, range(9)))


def test_replay_rejects_budget_overruns():
    task = cases.Contract("ledger", 0, 0, 0, None, 0, ())
    for calls, trials, work in [(65, 1, 0), (1, 129, 0), (1, 4, 5)]:
        record = {
            "arms": {
                "limited_adaptive": {
                    "public": list(range(calls)),
                    "transitions": trials,
                    "index_trials": work,
                }
            }
        }
        with pytest.raises(ValueError, match="budget"):
            bench.verify(record, task, (), set(), None)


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
    short = subprocess.run(
        cmd + ["--stateful", "--question-budget", "2"], check=False, env=env, capture_output=True, text=True
    )
    assert short.returncode == 1 and not short.stdout
    assert json.loads(short.stderr.splitlines()[0])["queries"] == 2
