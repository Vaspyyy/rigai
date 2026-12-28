"""Language induction, grammar guards, real compiled transfer and independent audits."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import (
    autonomy,
    bank_products,
    bank_recall,
    bank_search,
    behavior,
    lex_audit,
    lex_practice,
    lex_search,
    lex_world,
    lexicon,
    state_ir,
    tomorrow,
)
from rigai.rigtrain import bank_practice as bank
from rigai.rigtrain.verified_library import digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rig_language"
LEFT = ("mul", "s", "x")
RIGHT = ("max", "s", "x")
FIRST = ("sub", LEFT, RIGHT)
SECOND = (0, RIGHT, LEFT)
THIRD = (1, ("add", "s", "s"), ("min", "s", "x"))


@pytest.fixture()
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


@pytest.mark.parametrize(
    "bad",
    [
        [(0, LEFT, RIGHT)],
        [FIRST, (1, RIGHT, LEFT)],
        [FIRST, (False, RIGHT, LEFT)],
        [FIRST, (-1, LEFT, RIGHT)],
        [("call", LEFT, RIGHT)],
        [("add", ("mul", "s", "y"), RIGHT)],
        [FIRST, FIRST],
        [FIRST] * 25,
        [("add", "s", "x")],
        [(1,)],
        [("add", LEFT, ("add", "s", False))],
    ],
)
def test_bad_language_fails_closed(bad):
    with pytest.raises(ValueError):
        lexicon.decode(bad)


def test_dag_expands_with_simultaneous_binding_and_strict_bounds():
    words, bodies = lexicon.decode(json.loads(json.dumps([FIRST, SECOND, THIRD])))
    assert words == (FIRST, SECOND, THIRD)
    assert [bank_search.size(b) for b in bodies] == [3, 7, 15]
    assert bodies[1] == ("sub", ("mul", RIGHT, LEFT), ("max", RIGHT, LEFT))
    expr = lexicon.apply(bodies[2], RIGHT, LEFT)
    assert bank_search.size(expr) == 31
    with pytest.raises(ValueError):
        state_ir.Memory("i", 7, None, 0, expr)
    memory = lexicon.Transition("i", 7, None, 0, expr)
    for s, x in lexicon.GRID:
        assert memory.step(s, x) == bank_products._compute(expr, s, x)
    with pytest.raises(ValueError):
        lexicon.Transition("i", 1, None, 0, expr)
    with pytest.raises(ValueError):
        lexicon.Transition("a", 0, None, 0, ("add", expr, ("mul", expr, expr)))
    with pytest.raises(ValueError):
        lexicon.Transition("a", 0, None, 0, ("rank", (0, 1)))


def test_single_example_or_rejected_execution_never_earns_a_word(monkeypatch, rigc):
    ask = bank_products.Product(("xor", FIRST, "x")).answer
    other = bank_products.Product(("add", FIRST, "s")).answer
    assert lexicon.invent([ask, ask], (), rigc, lambda: None, limit=1) == ((), [])
    monkeypatch.setattr(behavior, "execute", lambda *args: ())
    assert lexicon.invent([ask, other], (), rigc, lambda: None, limit=1) == ((), [])


def test_public_programs_induce_and_reuse_a_word_without_labels(rigc):
    def learn(expr, known):
        teachers = [
            bank_products.Product((op, expr, extra)).answer
            for op, extra in (("xor", "x"), ("sub", "s"), ("add", LEFT))
        ]
        return lexicon.invent(teachers, known, rigc, lambda: None, limit=1)

    words, proofs = learn(FIRST, ())
    assert len(words) == 1 and len(proofs[0]["solutions"]) == 3
    target = lexicon.apply(FIRST, RIGHT, LEFT)
    assert not learn(target, ())[0]
    more, proofs = learn(target, words)
    assert len(more) == 2 and more[-1][0] == 0
    assert lexicon.column(lexicon.decode(more)[1][-1]) == lexicon.column(target)


def test_language_only_extends_misses_and_obeys_question_budget(rigc, monkeypatch):
    book = bank_recall.Notebook(())
    words, bodies = lexicon.decode([FIRST, SECOND, THIRD])
    expr = lexicon.apply(bodies[-1], ("sub", "x", "s"), ("add", "s", "x"))
    task = bank_products.Product(expr, "i", 6, "sub")
    seen = set()

    def ask(rows):
        assert rows not in seen
        seen.add(rows)
        return task.answer(rows)

    prefix = lex_search.start(ask, rigc, book)
    assert prefix[0].reason == "no join"
    result = lex_search.extend(ask, rigc, prefix, words)
    assert result.plan and len(seen) == result.questions <= 64
    assert result.attempts[-1]["call"][0] == 2
    probes = bank_products.private_probes(123)
    assert behavior.execute(result.plan, probes, rigc) == tuple(task.answer(p) for p in probes)
    seen.clear()
    result = lex_search.solve(ask, rigc, notebook=book, definitions=words, question_budget=3)
    assert not result.plan and result.questions == len(seen) == 3
    assert (
        lex_search.extend(task.answer, rigc, prefix, words, prefix[0].questions).reason
        == "question budget exhausted"
    )
    monkeypatch.setattr(behavior, "execute", lambda *args: ())
    assert lex_search.extend(task.answer, rigc, prefix, words).reason == "native mismatch"


def test_exams_do_not_read_the_language(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("exam asked for policy")

    monkeypatch.setattr(lexicon, "decode", forbidden)
    known = set()
    for i, role in enumerate(bank_products.ROLES):
        tasks = lex_world.exercises(4838, 2, 47) if not i else lex_world.exam(4838, 2, 47, role, 16)
        for task in tasks:
            key = bank_products.signature(task.update)
            assert int(key, 16) % 4 == i and key not in known
            known.add(key)


def test_loss_or_wrong_vetoes_gain():
    def pair(a, b):
        return {"scores": {"before": {"status": a}, "after": {"status": b}}}

    wins = [pair("abstain", "correct")] * 3
    assert lex_practice.verdict(wins, 3)["accepted"]
    assert not lex_practice.verdict(wins, 4)["accepted"]
    assert not lex_practice.verdict([*wins, pair("correct", "abstain")], 3)["accepted"]
    assert not lex_practice.verdict([*wins, pair("abstain", "wrong")], 3)["accepted"]


def test_replay_rollback_and_interrupted_cycle(tmp_path, rigc, monkeypatch):
    root, bank_root = tmp_path / "words", tmp_path / "base"
    base = bank._load(bank_root, bank.identity(rigc))
    tomorrow.save(bank_root / "state.gz", base)
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(lex_practice, "PANEL", 4)
    draws = iter([98234, 92812, 123, 798, 938])
    monkeypatch.setattr(lex_practice.secrets, "randbits", lambda _: next(draws))
    outcome = lex_practice.cycle(root, rigc, bank_root)
    assert outcome["summary"]["accepted"]
    before = lex_practice.load(root, rigc)
    assert before["active"]["definitions"]
    lex_practice.replay(before, rigc)

    def cancel(*args):
        raise autonomy.Deferred("stop")

    monkeypatch.setattr(lex_practice, "experiment", cancel)
    with pytest.raises(autonomy.Deferred, match="stop"):
        lex_practice.cycle(root, rigc, bank_root)
    assert lex_practice.load(root, rigc) == before
    lex_practice.rollback(root, rigc)
    assert not lex_practice.policy(root, rigc)[1]
    with pytest.raises(autonomy.Deferred, match="paused"):
        lex_practice.cycle(root, rigc, bank_root)
    before["version"]["language"] = "changed"
    tomorrow.save(root / "state.gz", before)
    with pytest.raises(ValueError, match="changed"):
        lex_practice.load(root, rigc)


def test_stored_audit_is_disjoint_reproducible_and_paired():
    frozen = tomorrow.read(OUT / "freeze.gz")
    report = json.loads((OUT / "report.json").read_text())
    audit = tomorrow.read(OUT / "audit.gz")
    assert report["freeze"] == digest(frozen) and report["audit"] == digest(audit["panels"])
    assert digest(lex_audit._policies(frozen["state"], frozen["control"])) == digest(frozen["policies"])
    never = lex_audit._excluded(frozen)
    for label, pairs in audit["panels"].items():
        assert report["scores"][label] == lex_audit._summarize(pairs)
        for pair in pairs:
            key = pair["signature"]
            assert key not in never and int(key, 16) % 4 == 3
            never.add(key)
            assert set(pair["scores"]) == set(frozen["policies"])
            assert all(v["questions"] <= 64 for v in pair["scores"].values())
    words = frozen["policies"]["learned"]
    assert len(words) == len(frozen["policies"]["scrambled"])
    assert [w[0] for w in words] == [w[0] for w in frozen["policies"]["scrambled"]]


def test_bundled_language_and_real_discovery(tmp_path, rigc):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import rig_practice_service as service
    finally:
        sys.path.pop(0)
    state = tomorrow.read(OUT / "freeze.gz")["state"]
    state["version"] = lex_practice.version(rigc)
    tomorrow.save(tmp_path / "state.gz", state)
    bundle = tmp_path / "practice.pyz"
    bundle.write_bytes(service.snapshot("rig_language.py"))
    main, timer = service.units(bundle, rigc, Path("/bin/pulse"), tmp_path, name="rigai-language")
    assert "Unit=rigai-language.service" in timer and "CUDA_VISIBLE_DEVICES=" in main
    cmd = [sys.executable, "-I", str(bundle), "status", "--state", str(tmp_path), "--rigc", str(rigc)]
    info = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert json.loads(info.stdout)["derived"] == 8
    task = bank._restore(tomorrow.read(OUT / "audit.gz")["panels"]["round_3"][20]["problem"])
    (tmp_path / "customer.py").write_text(
        f"from rigai.rigtrain.bank_products import Product\nask={task!r}.answer\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (tmp_path, ROOT / "src", os.environ.get("PYTHONPATH", "")))),
    )
    cmd = [
        sys.executable,
        str(ROOT / "scripts/rig_stream.py"),
        "--discover",
        "customer:ask",
        "--language",
        "--practice-state",
        str(tmp_path),
        "--rigc",
        str(rigc),
    ]
    good = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    assert json.loads(good.stderr)["words"] == 12 and "stream" in good.stdout
    baseline = subprocess.run([*cmd, "--no-practice"], check=False, env=env, capture_output=True, text=True)
    assert baseline.returncode == 1 and not baseline.stdout


def test_adaptation_compares_the_same_student_on_fresh_tasks():
    out = OUT / "adaptation"
    original = tomorrow.read(OUT / "freeze.gz")
    adapted = tomorrow.read(out / "freeze.gz")
    exam = tomorrow.read(out / "audit.gz")
    report = json.loads((out / "report.json").read_text())
    assert digest(adapted) == report["freeze"] and digest(exam["pairs"]) == report["audit"]
    assert digest(original) == adapted["parent"]
    assert original["policies"]["learned"] == adapted["policies"]["frozen"]
    assert original["state"]["base"] == adapted["state"]["base"]
    assert adapted["policies"]["adapted"] == adapted["state"]["active"]["definitions"]
    previous = tomorrow.read(OUT / "audit.gz")
    never = {p["signature"] for panel in previous["panels"].values() for p in panel}
    never.update(lex_audit._excluded(original))
    never.update(lex_audit._excluded(adapted))
    assert not never & {p["signature"] for p in exam["pairs"]}
    assert report["scores"] == lex_audit._summarize(exam["pairs"])


def test_failed_proposal_keeps_language_and_marks_exam_as_used():
    initial = {"generation": 0, "skills": [], "retain": []}
    state = lex_practice.initial(initial, {})
    report = {"summary": {"accepted": False}, "gate": [{"signature": "rejected"}], "proposal": [FIRST]}
    lex_practice._advance(state, report, [], [123])
    assert state["tested"] == ["rejected"] and state["stalls"] == 1
    assert not state["active"]["definitions"] and not state["previous"]


def test_recheck_all_protected_live_programs(rigc):
    state = tomorrow.read(OUT / "freeze.gz")["state"]
    book = bank_recall.Notebook.load(state["base"])
    words = lexicon.decode(state["active"]["definitions"])[0]
    cases = [*state["base"]["retain"], *state["active"]["retain"]]
    tasks = [bank._restore(r["problem"]) for r in cases]
    pairs = lex_practice.compare(tasks, book, {"live": words}, rigc, 20261229, lambda: None)
    assert len(pairs) == 159
    assert all(p["scores"]["live"]["status"] == "correct" for p in pairs)
