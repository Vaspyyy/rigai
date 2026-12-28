"""RigBank memory pressure, pair recall and promotion boundaries."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, tomorrow
from rigai.rigtrain import bank_consolidation as cycle
from rigai.rigtrain import bank_memory as memory
from rigai.rigtrain import bank_memory_audit as audit
from rigai.rigtrain import bank_practice as bank
from rigai.rigtrain import bank_products as products
from rigai.rigtrain import bank_recall as recall
from rigai.rigtrain import bank_school as school
from rigai.rigtrain import bank_search as search
from rigai.rigtrain import bank_teacher as teacher
from rigai.rigtrain.verified_library import digest

ROOT = Path(__file__).resolve().parents[1]
DESK = search.random_skills(123, search.CAPACITY)
PAIR = (("xor", "x", ("sub", "s", "x")), ("min", "x", ("mul", "s", "x")))
PRODUCT = products.Product(("mul", *PAIR), "i", 5, "xor")


@pytest.fixture()
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_archive_is_canonical_bounded_and_disjoint():
    vocabulary = search.vocabulary()
    assert len(vocabulary) == 192 and len(memory.repertoire()) == 138
    assert len(bytes.fromhex(recall.encode(vocabulary))) == 24
    assert recall.decode(recall.encode(reversed(vocabulary))) == vocabulary
    assert recall.Notebook.load({"skills": DESK}).known == DESK
    book = recall.Notebook(DESK, PAIR)
    assert recall.Notebook.load(json.loads(json.dumps(book.data))) == book
    for raw in ("", "FF" * 24, "zz" * 24, "0" * 47, "-1".zfill(48), None):
        with pytest.raises(ValueError):
            recall.decode(raw)
    for desk, archive in [(DESK, DESK[:1]), (DESK, PAIR[::-1]), (DESK, PAIR * 2), (DESK[1:], PAIR)]:
        with pytest.raises(ValueError):
            recall.Notebook(desk, archive)


def test_changes_in_marginal_demand_protect_complements():
    a, b, c, d = search.vocabulary()[:4]
    # Customers require A or B, B plus C, and D alone. A can be
    # removed without cost. Losing B after that would cost 17.
    model = teacher.Model({(1, 2): 14, (6,): 3, (8,): 5}, {})
    kept, costs = memory.arrange(model, (a, b, c, d), 2)
    assert kept == (b, d) and costs == [(a, 0), (c, 3)]
    kept, costs = memory.arrange(teacher.Model({(3,): 12}, {}), (a, b), 1)
    assert costs == [(b, 12)] and kept == (a,)


def test_exam_split_and_no_reteaching():
    seen = set()
    for role in ("gate", "confirm", "audit"):
        for problem in memory.challenges(37, role, 48):
            key = products.signature(problem.update)
            assert int(key, 16) % 4 == products.ROLES.index(role)
            assert key not in seen
            seen.add(key)
    assert not {products.signature(p.update) for p in memory.challenges(37, "audit", 48, seen)} & seen
    known = DESK + PAIR
    lessons = list(memory._book(79, known))
    assert len(lessons) == bank.LESSONS
    for task in lessons:
        assert task.update[1] not in known
        assert int(products.signature(task.update), 16) % 4 == 0
    assert not list(memory._book(79, memory.repertoire()))


@pytest.mark.parametrize("op", products.ARITHMETIC)
def test_screen_retains_pair_on_wrapping_values(op):
    task = products.Product((op, *PAIR))
    facts = []
    for i, x in enumerate(products.GRID):
        s = products.GRID[-1 - i]
        facts.append((s, x, task.answer(((0, s), (0, x)))[-1]))
    book = recall.Notebook(DESK, PAIR)
    assert set(PAIR) <= recall._supports(facts, book)
    assert len(recall.select(book, [facts])) == search.CAPACITY


def test_both_factors_must_return_to_solve_native_product(rigc):
    for missing in ((), PAIR[:1], PAIR[1:]):
        assert memory.attempt(PRODUCT, recall.Notebook(DESK, missing), rigc, 211)["status"] == "abstain"
    book = recall.Notebook(DESK, PAIR)
    seen = set()

    def ask(rows):
        assert rows not in seen
        seen.add(rows)
        return PRODUCT.answer(rows)

    result = recall.solve(ask, rigc, notebook=book)
    assert result.plan and len(seen) == result.questions <= search.QUESTIONS
    assert result.attempts[0]["restored"] == list(PAIR)
    assert result.attempts[0]["working"] == search.CAPACITY
    score = memory.attempt(PRODUCT, book, rigc, 211)
    assert score["status"] == "correct" and score["joins"] <= search.MAX_JOINS
    assert score["transitions"] <= search.TRIALS and score["fits"] <= search.MAX_FITS
    seen.clear()
    result = recall.solve(ask, rigc, notebook=book, question_budget=3)
    assert not result.plan and len(seen) == result.questions == 3


def test_untrusted_oracle_cannot_bypass_veto(rigc, monkeypatch):
    book = recall.Notebook(DESK, PAIR)
    assert recall.solve(lambda rows: (), rigc, notebook=book).questions == 1
    monkeypatch.setattr(memory.behavior, "execute", lambda *args: ())
    assert memory.attempt(PRODUCT, book, rigc, 7)["status"] == "wrong"


def _full(root, rigc):
    state = bank._load(root, bank.identity(rigc))
    state["active"]["skills"] = DESK
    tomorrow.save(root / "state.gz", state)
    return state


def test_promotion_stream_archive_and_rollback(tmp_path, rigc):
    state = _full(tmp_path, rigc)
    student = {
        "summary": {"accepted": True},
        "cycle": 1,
        "memory": cycle.version(),
        "proposal": recall.Notebook(DESK, PAIR).data,
    }
    cycle._commit(tmp_path, state, {"elected": school._initial()}, student, [])
    assert cycle.status(tmp_path, rigc)["known"] == 30
    (tmp_path / "archived_case.py").write_text(
        f"from rigai.rigtrain.bank_products import Product\nask={PRODUCT!r}.answer\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (tmp_path, ROOT / "src", os.environ.get("PYTHONPATH", "")))),
    )
    cmd = [
        sys.executable,
        str(ROOT / "scripts/rig_stream.py"),
        "--discover",
        "archived_case:ask",
        "--bank",
        "--rigc",
        str(rigc),
        "--practice-state",
        str(tmp_path),
    ]
    run = subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    assert json.loads(run.stderr)["archived"] == 2 and "stream" in run.stdout
    bank.rollback(tmp_path, rigc)
    assert cycle.status(tmp_path, rigc)["paused"] and cycle.policy(tmp_path, rigc).known == DESK


def test_pause_abort_and_implementation_drift(tmp_path, rigc, monkeypatch):
    state = _full(tmp_path, rigc)
    monkeypatch.setattr(autonomy, "idle", lambda: None)

    def cancel(*args):
        raise autonomy.Deferred("stop")

    monkeypatch.setattr(cycle, "_run", cancel)
    with pytest.raises(autonomy.Deferred, match="stop"):
        cycle.cycle(tmp_path, rigc)
    assert digest(state) == digest(tomorrow.read(tmp_path / "state.gz"))
    autonomy.pause(tmp_path)
    with pytest.raises(autonomy.Deferred, match="paused"):
        cycle.cycle(tmp_path, rigc)
    state["active"]["archive"] = recall.encode(PAIR)
    tomorrow.save(tmp_path / "state.gz", state)
    with pytest.raises(ValueError, match="Unversioned"):
        cycle.policy(tmp_path, rigc)
    state["memory"] = "different"
    tomorrow.save(tmp_path / "state.gz", state)
    with pytest.raises(ValueError, match="changed"):
        cycle.policy(tmp_path, rigc)


def test_native_saturated_cycle_and_replay(tmp_path, rigc, monkeypatch):
    _full(tmp_path, rigc)
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(teacher, "CLIENTS", 16)
    monkeypatch.setattr(teacher, "BOOKS", 2)
    monkeypatch.setattr(school, "CLASS_SIZE", 2)
    monkeypatch.setattr(bank, "LESSONS", 3)
    monkeypatch.setattr(bank, "ADDITIONS", 2)
    monkeypatch.setattr(memory, "PANEL", 1)
    monkeypatch.setattr(cycle.secrets, "randbits", random.Random(937).getrandbits)
    receipt = cycle.cycle(tmp_path, rigc)
    student = tomorrow.read(tmp_path / "rounds/00000001.gz")
    info = tomorrow.read(tmp_path / "school/00000001.gz")
    assert digest(receipt) == digest(info)
    assert student["summary"]["acquired"] and not student["summary"]["accepted"]
    assert cycle.policy(tmp_path, rigc).known == DESK
    assert cycle.status(tmp_path, rigc)["stalls"] == 1
    assert len(cycle._load(tmp_path, rigc)["tested"]) == 1
    assert cycle.replay(info, student, rigc)["verified"]
    info["advice"]["seed"] += 1
    with pytest.raises(ValueError, match="drift"):
        cycle.replay(info, student, rigc)
    teacher._fit.cache_clear()
    teacher._batch.cache_clear()


def test_old_win_can_veto_two_successful_panels(monkeypatch):
    book = recall.Notebook(DESK, PAIR)
    active = {"skills": DESK, "retain": [{"problem": {"update": PRODUCT.update}}]}
    monkeypatch.setattr(memory, "practice", lambda *args: (book, [], []))

    def compare(tasks, policies, *args):
        score = {"questions": 1, "transitions": 1, "joins": 1, "fits": 1, "status": "abstain"}
        if "before" not in policies:
            return [{"scores": {"after": score}}]
        return [
            {
                "signature": str(i),
                "problem": {},
                "scores": {"before": score, "after": dict(score, status="correct")},
            }
            for i in range(2)
        ]

    monkeypatch.setattr(memory, "compare", compare)
    _, verdict, _ = memory.experiment(active, None, 12, None, lambda: 13, lambda: None, [])
    assert verdict["gate"]["accepted"] and verdict["confirm"]["accepted"]
    assert not verdict["accepted"] and verdict["reason"] == "lost an earlier win"


def test_published_memory_experiment_and_controls():
    out = ROOT / "results/rig_memory"
    report = json.loads((out / "report.json").read_text())
    frozen = tomorrow.read(out / "freeze.gz")
    exam = tomorrow.read(out / "audit.gz")
    assert report["freeze"] == digest(frozen)
    assert frozen["excluded"] == audit.exclusions(ROOT / "results/rig_curriculum/confirmation")
    pairs = exam["pairs"]
    assert report["pairs"] == digest(pairs)
    books = audit.policies(frozen)
    assert all(len(b.desk) == search.CAPACITY for b in books.values())
    assert set(books["recall"].known) == set(books["fifo_recall"].known)
    assert books["desk"].desk == books["recall"].desk
    assert books["fifo"].desk == books["fifo_recall"].desk
    assert set(books["frozen"].known) < set(books["recall"].known)
    assert not set(frozen["excluded"]) & {p["signature"] for p in pairs}
    tasks = memory.challenges(exam["seed"], "audit", audit.TASKS, frozen["excluded"])
    assert [products.signature(p.update) for p in tasks] == [p["signature"] for p in pairs]
    for name, row in bank.totals(pairs).items():
        assert all(report["scores"][name][k] == v for k, v in row.items())
        for pair in pairs:
            score = pair["scores"][name]
            assert score["questions"] <= search.QUESTIONS and score["transitions"] <= search.TRIALS
            assert score["fits"] <= search.MAX_FITS and score["joins"] <= search.MAX_JOINS
    assert report["rescued"] == sum(bank.wins(p, "desk", "recall") for p in pairs)
    frozen["state"]["active"]["archive"] = "0" * 48
    with pytest.raises(ValueError, match="Unmatched"):
        audit.policies(frozen)


def test_published_memory_rechecks_every_retained_win(rigc):
    frozen = tomorrow.read(ROOT / "results/rig_memory/freeze.gz")
    active = frozen["state"]["active"]
    book = recall.Notebook.load(active)
    assert len(active["retain"]) == 68
    for i, case in enumerate(active["retain"]):
        task = bank._restore(case["problem"])
        assert case["signature"] == products.signature(task.update)
        assert memory.attempt(task, book, rigc, 20261228 + i)["status"] == "correct"
