"""RigBank teacher separation, native solving, lifecycle and audit replay."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, bank_audit, state_search, tomorrow
from rigai.rigtrain import bank_practice as bank
from rigai.rigtrain import bank_products as products
from rigai.rigtrain import bank_search as search
from rigai.rigtrain.pipeline import MAX, MIN
from rigai.rigtrain.state_ir import Machine, Memory

ROOT = Path(__file__).resolve().parents[1]
SKILL = ("add", "s", ("add", "x", "x"))
COMBINED = ("add", SKILL, ("mul", "s", "x"))


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_product_oracle_and_native_ir_agree():
    alice = products.Product(SKILL)
    assert alice.answer(((9, 5), (10, 100), (9, 7))) == (5, 100, 19)
    assert alice.answer(((9, MAX), (9, 1))) == (MAX, MIN + 1)
    for task in products.products(821, "confirm", 17):
        address = ("sub", "a", "b") if task.account == "spread" else task.account
        reset = None if task.reset is None else ("b", "lt", task.reset)
        machine = Machine(
            (task.deposit, "a", "b"), Memory(address, task.modulus, reset, task.window, task.update)
        )
        assert all(machine.run(rows) == task.answer(rows) for rows in products.private_probes(14))


def test_split_by_full_update_before_changing_account():
    used = set()
    for role in products.ROLES:
        generated = list(products.products(812, role, 27))
        assert generated == list(products.products(812, role, 27))
        laws = {products.signature(p.update) for p in generated}
        assert len(laws) == 27 and laws.isdisjoint(used | products._simple())
        assert all((p.account == "a") == (role == "practice") for p in generated)
        used.update(laws)
        assert not any(
            products.signature(p.update) in used for p in products.products(812, role, 5, exclude=used)
        )
    with pytest.raises(ValueError):
        list(products.products(812, "audit", 1, learned=(SKILL,)))
    extended = list(products.products(42, "practice", 15, learned=(SKILL,)))
    assert any(p.update[2] == SKILL for p in extended)
    assert all(products.signature(p.update[1]) != products.signature(SKILL) for p in extended)


def test_skills_are_small_validated_data():
    assert search.decode(json.loads(json.dumps([SKILL]))) == (SKILL,)
    for raw in [
        [SKILL, SKILL],
        [("add", "s", "x")],
        [COMBINED],
        [["call", "s", "x"]],
        [("add", "s", ("add", "x", False))],
        [SKILL] * (search.CAPACITY + 1),
    ]:
        with pytest.raises(ValueError):
            search.decode(raw)
    for pool in (search.random_skills(912, search.CAPACITY), bank_audit._prior(321, search.CAPACITY)):
        assert search.decode(pool) == pool


@pytest.mark.parametrize(
    ("key", "mod", "deposit", "window", "reset"),
    [("b", 0, "add", 0, None), ("i", 4, "xor", 5, None), ("spread", 7, "add", 3, -2)],
)
def test_composition_transfers_to_new_bank(rigc, key, mod, deposit, window, reset):
    p = products.Product(COMBINED, key, mod, deposit, window, reset)
    empty = bank.attempt(p, (), rigc, 81)
    trained = bank.attempt(p, (SKILL,), rigc, 81)
    assert empty["status"] == "abstain" and trained["status"] == "correct"
    for score in (empty, trained):
        assert score["questions"] <= search.QUESTIONS and score["transitions"] <= search.TRIALS
        assert 0 < score["joins"] <= search.MAX_JOINS and score["fits"] <= search.MAX_FITS


def test_base_answer_unchanged_and_questions_shared(rigc):
    ask = products.Product(SKILL).answer
    base = state_search.solve(ask, rigc, budget=search.TRIALS, question_budget=search.QUESTIONS)
    assert base.plan and search.solve(ask, rigc, skills=(SKILL,)) == base
    calls = []

    def teacher(rows):
        calls.append(rows)
        return products.Product(COMBINED).answer(rows)

    for limit in (1, 48):
        calls.clear()
        result = search.solve(teacher, rigc, skills=(SKILL,), question_budget=limit)
        assert result.plan is None and result.reason == "question budget exhausted"
        assert result.questions == len(calls) == len(set(calls)) == limit
    assert search.solve(lambda rows: (), rigc, skills=(SKILL,)).reason == "not row preserving"


def test_failed_native_check_vetoes_join(monkeypatch, rigc):
    monkeypatch.setattr(search, "execute", lambda *a: ())
    result = search.solve(products.Product(COMBINED).answer, rigc, skills=(SKILL,))
    assert result.plan is None and result.reason == "native mismatch"


def test_private_audit_is_a_separate_veto(monkeypatch, rigc):
    monkeypatch.setattr(bank.behavior, "execute", lambda *a: ())
    assert bank.attempt(products.Product(COMBINED), (SKILL,), rigc, 5)["status"] == "wrong"


def _pair(before, after):
    def score(status):
        return {"status": status, "transitions": 0, "questions": 1, "joins": 1, "fits": 1}

    return {"scores": {"before": score(before), "after": score(after)}}


def test_promotions_require_gains_no_loss_no_wrong():
    win = _pair("abstain", "correct")
    assert bank.verdict([win, win], 2)["accepted"]
    assert not bank.verdict([win], 2)["accepted"]
    for bad in [_pair("correct", "abstain"), _pair("abstain", "wrong")]:
        assert not bank.verdict([win, win, bad], 2)["accepted"]


def test_promotion_is_atomic_and_rollback_pauses(tmp_path, monkeypatch, rigc):
    monkeypatch.setattr(autonomy, "idle", lambda: None)

    def experiment(*args, **kwargs):
        return {"proposal": (SKILL,)}, {"accepted": True}, []

    monkeypatch.setattr(bank, "experiment", experiment)
    with autonomy._lock(tmp_path), pytest.raises(autonomy.Deferred):
        bank.cycle(tmp_path, rigc)
    bank.cycle(tmp_path, rigc)
    assert bank.policy(tmp_path, rigc) == (SKILL,)
    original = (tmp_path / "state.gz").read_bytes()

    def interrupted(*args, **kwargs):
        autonomy.pause(tmp_path)
        return experiment()

    monkeypatch.setattr(bank, "experiment", interrupted)
    with pytest.raises(autonomy.Deferred):
        bank.cycle(tmp_path, rigc)
    assert (tmp_path / "state.gz").read_bytes() == original
    bank.rollback(tmp_path, rigc)
    assert bank.policy(tmp_path, rigc) == () and bank.status(tmp_path, rigc)["paused"]
    wrong = tmp_path / "compiler"
    wrong.write_bytes(b"changed")
    with pytest.raises(ValueError, match="compiler"):
        bank.policy(tmp_path, wrong)
    snapshot = tomorrow.read(tmp_path / "state.gz")
    snapshot["active"]["skills"] = [["call", "s", "x"]]
    tomorrow.save(tmp_path / "state.gz", snapshot)
    with pytest.raises(ValueError):
        bank.policy(tmp_path, rigc)


def test_native_practice_freeze_and_replay(tmp_path, monkeypatch, rigc):
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(bank, "PANEL", 4)
    monkeypatch.setattr(bank, "LESSONS", 3)
    monkeypatch.setattr(bank_audit, "PANELS", {"related": 2, "distant": 1})
    monkeypatch.setattr(bank.secrets, "randbits", lambda _: 132)
    root = tmp_path / "state"
    output = tmp_path / "audit"
    summary = bank.cycle(root, rigc)
    assert summary["acquired"] and summary["lessons"]
    initial = (root / "state.gz").read_bytes()
    bank_audit.audit(root, rigc, output)
    assert bank_audit.replay(rigc, output)["tasks"] == 3
    assert initial == (root / "state.gz").read_bytes()
    report = output / "report.json"
    changed = json.loads(report.read_text())
    changed["freeze"] = "modified"
    report.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="freeze"):
        bank_audit.replay(rigc, output)


def test_stream_bank_uses_only_active_state(tmp_path, rigc):
    state = bank._load(tmp_path, bank.identity(rigc))
    state["active"]["skills"] = [SKILL]
    tomorrow.save(tmp_path / "state.gz", state)
    (tmp_path / "example_bank.py").write_text(
        f"from rigai.rigtrain.bank_products import Product\nask=Product({COMBINED!r}).answer\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (tmp_path, ROOT / "src", os.environ.get("PYTHONPATH", "")))),
    )
    cmd = [
        sys.executable,
        str(ROOT / "scripts/rig_stream.py"),
        "--discover",
        "example_bank:ask",
        "--bank",
        "--rigc",
        str(rigc),
    ]
    run = subprocess.run(
        [*cmd, "--practice-state", str(tmp_path)], check=True, env=env, text=True, capture_output=True
    )
    assert run.returncode == 0 and json.loads(run.stderr)["skills"] == 1, run.stderr
    assert "stream" in run.stdout
    baseline = subprocess.run([*cmd, "--no-practice"], check=False, env=env, text=True, capture_output=True)
    assert baseline.returncode == 1 and not baseline.stdout


def test_rejection_despite_two_successful_panels(tmp_path, monkeypatch, rigc):
    from dataclasses import asdict

    task = products.Product(COMBINED)
    sample = {"problem": asdict(task), "signature": products.signature(task.update)}
    state = bank._load(tmp_path, bank.identity(rigc))
    state["active"]["retain"] = [sample]
    tomorrow.save(tmp_path / "state.gz", state)
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(bank, "practice", lambda *a: ((SKILL,), []))

    def panel(tasks, policies, *args):
        if "before" in policies:
            return [dict(sample, **_pair("abstain", "correct")) for _ in range(2)]
        return [dict(sample, **_pair("correct", "abstain"))]

    monkeypatch.setattr(bank, "compare", panel)
    summary = bank.cycle(tmp_path, rigc)
    assert summary["gate"]["accepted"] and summary["confirm"]["accepted"]
    assert not summary["accepted"] and summary["reason"] == "lost an earlier win"
    assert bank.policy(tmp_path, rigc) == ()
    assert bank.status(tmp_path, rigc)["stalls"] == 1


def test_installed_application_and_timer_are_isolated(tmp_path, rigc):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import rig_practice_service as service
    finally:
        sys.path.pop(0)
    bundle = tmp_path / "bank.pyz"
    bundle.write_bytes(service.snapshot("rig_bank.py"))
    main, timer = service.units(bundle, rigc, Path("/bin/pulse"), tmp_path, name="rigai-bank")
    assert "Unit=rigai-bank.service" in timer and "Unit=rigai-practice.service" not in timer
    assert "CUDA_VISIBLE_DEVICES=" in main and str(bundle) in main
    assert "Unit=rigai-practice.service" in service.units(bundle, rigc, Path("/bin/pulse"), tmp_path)[1]
    state = bank._load(tmp_path, bank.identity(rigc))
    state["active"]["skills"] = [SKILL]
    tomorrow.save(tmp_path / "state.gz", state)
    cmd = [sys.executable, "-I", str(bundle), "status", "--state", str(tmp_path), "--rigc", str(rigc)]
    process = subprocess.run(cmd, text=True, capture_output=True, check=True)
    assert json.loads(process.stdout)["skills"] == 1
