"""Teaching must help independent students without changing the existing solver."""

import itertools
import random
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, tomorrow
from rigai.rigtrain import bank_practice as bank
from rigai.rigtrain import bank_products as products
from rigai.rigtrain import bank_school as school
from rigai.rigtrain import bank_search as search
from rigai.rigtrain import bank_teacher as teacher
from rigai.rigtrain.verified_library import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import bench_rig_curriculum as bench
finally:
    sys.path.pop(0)


@pytest.fixture()
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_observation_index_has_all_distinct_lesson_terms():
    index = teacher._index()
    assert len(index.skills) == len(search.vocabulary())
    for i, skill in enumerate(search.vocabulary()):
        assert index.skills[teacher._observe(skill)] == 1 << i
    assert teacher._known(search.vocabulary()[: search.CAPACITY]) == (1 << search.CAPACITY) - 1
    # The table must recognize different legal ways to make an update.
    for left, right in itertools.product(search.vocabulary()[19:32], repeat=2):
        for op in products.ARITHMETIC:
            key = teacher._observe((op, left, right))
            skills = tuple(dict.fromkeys((left, right)))
            assert teacher._covered(index.needs[key], teacher._known(skills))


def test_marginal_demand_accounts_for_alternatives_and_complements():
    # The first client requires A or B. The second needs A and C.
    demand = {(1, 2): 7, (5,): 3}
    model = teacher.Model(demand, {})
    assert teacher.utility(model, 0, 3) == 7
    assert teacher.utility(model, 0, 5) == 10
    assert teacher.utility(model, 2, 1) == 0
    assert teacher.utility(model, 2, 5) == 3
    assert teacher.utility(model, 1, 4) == 3
    assert teacher.utility(teacher.Model(demand, {}, 4), 0, 5) == 19


def test_teacher_only_uses_practice_products(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("teacher touched exam generator")

    monkeypatch.setattr(products, "_exam", forbidden)
    train = list(teacher.customers(53, 50))
    seen = set()
    teacher.forecast(13, (), seen=seen, calibrating=True)
    check = list(teacher.customers(53, 50, validation=True))
    keys = {products.signature(p.update) for p in train}
    reserved = {products.signature(p.update) for p in check}
    assert len(keys) == len(reserved) == 50 and reserved.isdisjoint(keys | seen)
    for k in keys | seen | reserved:
        bucket, index = divmod(int(k, 16), len(products.ROLES))
        assert products.ROLES[index] == "practice"
        assert (bucket % 5 == 0) == (k in reserved)
    again = teacher.customers(53, 3, validation=True, exclude=reserved)
    assert all(products.signature(p.update) not in reserved for p in again)


def test_same_catalog_for_each_policy_and_cold_start(monkeypatch):
    books = [1, 2, 4, 8]
    monkeypatch.setattr(teacher, "BOOKS", len(books))
    rng = random.Random(13)
    offers = {rng.getrandbits(63): bits for bits in books}
    monkeypatch.setattr(teacher, "forecast", lambda seed, *a, **kw: offers[seed])
    model = teacher.Model({(1,): 1, (4,): 4}, {2: 8})
    assert teacher.choose(teacher.learn([]), 13, ()) == {"original": next(iter(offers))}
    result = teacher.choose(model, 13, (), controls=True)
    assert set(result.values()) <= offers.keys()
    assert offers[result["teacher"]] == 4 and offers[result["frequency"]] == 2
    assert result == teacher.choose(model, 13, (), controls=True)


def test_bad_teacher_records_rejected():
    for invalid in [[1] * (teacher.WINDOW + 1), [True], [2**63], [-1], ["x"]]:
        with pytest.raises(ValueError):
            teacher.learn(invalid)
    with pytest.raises(ValueError, match="changed"):
        school.elect(dict(school._initial(), version="bad"), (), None, None, None)


def _class(gained, lost=0, wrong=0):
    def score(status):
        return {"status": status, "questions": 1, "transitions": 1, "joins": 0, "fits": 0}

    def pair(a, b):
        return {"scores": {"before": score(a), "after": score(b)}}

    return {
        "pairs": (
            [pair("abstain", "correct")] * gained
            + [pair("correct", "abstain")] * lost
            + [pair("abstain", "wrong")] * wrong
            + [pair("correct", "correct")]
        )
    }


def test_teacher_majority_margin_and_wrong_veto():
    assert school.decide([_class(4), _class(3), _class(0, 4)])["accepted"]
    assert not school.decide([_class(8), _class(0), _class(0)])["accepted"]
    assert not school.decide([_class(2), _class(2), _class(0, 2)])["accepted"]
    assert not school.decide([_class(6), _class(3), _class(0, wrong=1)])["accepted"]


def test_rejected_teacher_cannot_set_the_live_book(monkeypatch):
    original = school._initial()
    proposed = dict(original, batches=[113], last={"accepted": False})
    monkeypatch.setattr(school, "elect", lambda *a: (proposed, {}))
    elected, advice = school.advise(original, (), None, lambda: 211, lambda: None)
    assert not elected["champion"]
    assert advice["seed"] == random.Random(211).getrandbits(63)


def test_pause_contention_and_interruption(tmp_path, rigc, monkeypatch):
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    with autonomy._lock(tmp_path), pytest.raises(autonomy.Deferred):
        school.cycle(tmp_path, rigc)

    def cancel(*args):
        autonomy.pause(tmp_path)
        return school._initial(), {}, {"cycle": 1}, []

    monkeypatch.setattr(school, "_run", cancel)
    with pytest.raises(autonomy.Deferred):
        school.cycle(tmp_path, rigc)
    assert not (tmp_path / "state.gz").exists()


def test_native_teacher_student_and_replay(tmp_path, rigc, monkeypatch):
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(teacher, "CLIENTS", 16)
    monkeypatch.setattr(teacher, "BOOKS", 3)
    monkeypatch.setattr(bank, "LESSONS", 3)
    monkeypatch.setattr(bank, "ADDITIONS", 2)
    monkeypatch.setattr(bank, "PANEL", 3)
    monkeypatch.setattr(school, "CLASS_SIZE", 2)
    monkeypatch.setattr(school.secrets, "randbits", random.Random(21912).getrandbits)
    receipt = school.cycle(tmp_path, rigc)
    student = tomorrow.read(tmp_path / "rounds/00000001.gz")
    info = tomorrow.read(tmp_path / "school/00000001.gz")
    assert digest(receipt) == digest(info)
    assert student["practice_seed"] == info["advice"]["seed"]
    assert student["gate"]["seed"] != student["practice_seed"]
    assert info["elected"]["batches"] == info["seeds"][:2]
    assert school.replay(info, student, rigc)["verified"]
    assert bench._check_path([{"rounds": student, "school": info}]) == info["elected"]
    info["advice"]["seed"] += 1
    with pytest.raises(ValueError, match="drift"):
        school.replay(info, student, rigc)
    info["tested"].append("different")
    with pytest.raises(ValueError, match="lineage"):
        bench._check_path([{"rounds": student, "school": info}])
    preserved = bank.policy(tmp_path, rigc)
    school.reset(tmp_path, rigc)
    assert school.status(tmp_path, rigc)["paused"] and not school.status(tmp_path, rigc)["teacher"]["batches"]
    assert bank.policy(tmp_path, rigc) == preserved
    teacher._fit.cache_clear()
    teacher._batch.cache_clear()


def _history_case(width):
    skill = ("sub", "s", ("max", "s", "x"))
    return products.Product(("max", skill, ("sub", "s", ("add", "x", "s"))), "spread", 9, "xor", width, 1), (
        skill,
    )


@pytest.mark.parametrize("width", [0, 2, 8, 11, 24, 32])
def test_deployed_bank_distinguishes_expiration(rigc, width):
    from rigai.rigtrain import bank_guard

    task, skills = _history_case(width)
    seen = set()

    def observe(rows):
        assert rows not in seen
        seen.add(rows)
        return task.answer(rows)

    result = bank_guard.solve(observe, rigc, skills=skills)
    assert result.questions == len(seen) <= 64
    assert result.plan and result.plan.memory.retention == width
    if width >= 8:
        assert result.attempts[-1]["window_checks"] == 31
    probes = products.private_probes(81)
    assert bank.behavior.execute(result.plan, probes, rigc) == tuple(task.answer(rows) for rows in probes)


def test_ambiguous_or_unverified_windows_abstain(rigc, monkeypatch):
    from rigai.rigtrain import bank_guard

    task, skills = _history_case(8)
    limited = bank_guard.solve(task.answer, rigc, skills=skills, question_budget=62)
    assert limited.questions <= 62 and not limited.plan and limited.reason == "question budget exhausted"
    monkeypatch.setattr(bank_guard, "execute", lambda *a: ())
    result = bank_guard.solve(task.answer, rigc, skills=skills)
    assert not result.plan and result.reason == "native mismatch"


def test_published_exams_are_disjoint_and_match_their_notebooks():
    import json

    original = ROOT / "results/rig_curriculum"
    _, prior = bench._reference()
    seen = set(prior)
    for folder in (original, original / "confirmation"):
        frozen = tomorrow.read(folder / "freeze.gz")
        audit = tomorrow.read(folder / "audit.gz")
        report = json.loads((folder / "report.json").read_text())
        assert digest(frozen) == report["freeze"] and digest(audit["graded"]) == report["audit"]
        assert seen == set(frozen["excluded"])
        assert bench._check_path(frozen["records"])["revision"] == report["active_revision"]
        assert len(frozen["groups"]) == len(audit["graded"]) == 12
        cases = []
        for room, group in zip(frozen["groups"], audit["graded"], strict=True):
            for student in room["students"].values():
                assert student["skills"][: len(room["start"])] == room["start"]
                assert len(student["practice"]) <= bank.LESSONS
                assert len(student["skills"]) <= len(room["start"]) + bank.ADDITIONS
            for name, count in bench.PANELS.items():
                assert len(group[name]) == count
                for item in group[name]:
                    key = item["signature"]
                    assert key == products.signature(bank._restore(item["problem"]).update)
                    assert products.ROLES[int(key, 16) % len(products.ROLES)] == "audit"
                    assert key not in seen
                    seen.add(key)
                    cases.append(item)
        assert bank.totals(cases) == report["totals"]
