"""CPU checks for archive migration, typed discovery, independent exams and timers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import (
    autonomy,
    bank_practice,
    behavior,
    growth,
    lexicon,
    procedure,
    procedure_exam,
    tomorrow,
    word_memory,
    word_service,
)
from rigai.rigtrain.verified_library import digest
from scripts import rig_bank, rig_growth, rig_practice_service

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rig_growth"


@pytest.fixture
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_unbounded_archive_closes_parents_and_preserves_every_body():
    frozen = tomorrow.read(OUT / "memory/freeze.gz")
    original = word_service._book(frozen["state"]["active"])
    assert len(original.words) > lexicon.MAX_WORDS
    assert word_memory.Archive.unpack(original.encoded) == original
    assert len(original.encoded) < len(json.dumps(original.words))
    with pytest.raises(ValueError):
        lexicon.decode(original.words)
    for i, body in enumerate(original.bodies):
        window, indices = original.window([i])
        assert indices[-1] == i and lexicon.decode(window)[1][-1] == body
    for damaged in (original.encoded[:-1], "AA==", "AAAA", "gA==", "/wAA", "!"):
        with pytest.raises(ValueError):
            word_memory.Archive.unpack(damaged)
    with pytest.raises(ValueError):
        word_memory.Archive.build([original.words[0], original.words[0]])
    with pytest.raises(ValueError):
        word_memory.Archive.build([(0, *original.words[0][1:])])


def test_archive_retrieves_late_word_from_public_facts():
    state = tomorrow.read(OUT / "memory/freeze.gz")["state"]
    book = word_service._book(state["active"])
    i = len(book.words) - 1
    args = lexicon.BINDINGS[10]
    expr = lexicon.apply(book.bodies[i], *args)
    expected = lexicon.LANES.unpack(lexicon.column(expr))

    def signed(x):
        return (x + 2**63) % 2**64 - 2**63

    facts = [(*xy, signed(v)) for xy, v in zip(lexicon.GRID, expected, strict=True)]
    assert i in book.ranking([facts])
    assert book.ranking([[*facts, (facts[0][0], facts[0][1], facts[0][2] + 1)]]) == []


def test_audit_freeze_and_pairing():
    path = OUT / "memory"
    result = json.loads((path / "report.json").read_text())
    pairs = tomorrow.read(path / "audit.gz")["pairs"]
    assert result["audit"] == digest(pairs)
    assert result["freeze"] == digest(tomorrow.read(path / "freeze.gz"))
    assert len({p["signature"] for p in pairs}) == len(pairs) == result["tasks"]
    assert result["scores"]["archive"]["losses"] == result["scores"]["archive"]["wrong"] == 0
    assert result["scores"]["archive"]["gains"] > 0
    assert result["max_selected"] <= lexicon.MAX_WORDS


def test_second_audit_filters_previously_seen_laws():
    from scripts.rig_language import rescore

    result = rescore(OUT / "expanded", [OUT / "memory"])
    assert result == json.loads((OUT / "expanded/fresh.json").read_text())
    assert result["tasks"] + result["excluded"] == 240
    with pytest.raises(ValueError, match="No unseen laws"):
        rescore(OUT / "expanded", [OUT / "expanded"])


def test_partial_retention_resumes_without_promoting(monkeypatch, tmp_path, rigc):
    frozen = tomorrow.read(OUT / "memory/freeze.gz")
    state = {**frozen["state"], "version": word_service.version(rigc)}
    tomorrow.save(tmp_path / "memory.gz", state)
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    seed = state["cycles"]
    calls = []

    def propose(*args):
        calls.append("study")
        return {"summary": {"accepted": False}, "retention": []}

    def retain(data, report, *args):
        if not report["retention"]:
            report["retention"].append("checkpoint")
            raise autonomy.Deferred("busy")
        assert report["retention"] == ["checkpoint"]
        report["summary"].update(reason="failed retention")

    monkeypatch.setattr(word_service, "propose", propose)
    monkeypatch.setattr(word_service, "retain", retain)
    with pytest.raises(autonomy.Deferred):
        word_service.cycle(tmp_path, rigc, None)
    assert word_service.load(tmp_path, rigc) == state
    word_service.cycle(tmp_path, rigc, None)
    assert calls == ["study"]
    loaded = word_service.load(tmp_path, rigc)
    assert loaded["cycles"] == seed + 1 and loaded["active"] == state["active"]
    assert not (tmp_path / "pending.gz").exists()
    word_service.rollback(tmp_path, rigc)
    assert (tmp_path / "paused").is_file()
    assert word_service.load(tmp_path, rigc)["active"] == state["previous"][-1]


def test_procedure_uses_hidden_state_and_both_registers(rigc):
    policy = procedure.Interview(*tomorrow.read(OUT / "study/state.gz")["active"]["policy"])
    task = procedure_exam.generate(5051801107418129439, "delayed", 4)
    assert procedure.infer(task.answer) is None
    plan = procedure.discover(task.answer, rigc, policy)
    assert task.equivalent(plan) and task.native(plan, rigc)
    assert plan.source() == (OUT / "example.rig").read_text()
    assert len(plan.edges) == 8
    for op in range(6):
        candidate = procedure.Procedure((((op, 0), ((op + 1) % 6, 0)),))
        case = procedure_exam.Case("test", candidate.edges, op)
        assert case.native(candidate, rigc)
        assert case.answer(behavior.CROSS_CHECK) == candidate.answer(behavior.CROSS_CHECK)


def test_discovery_rejects_malformed_and_unsupported_teachers():
    for graph in ((), (((0, 0),),), (((0, 1), (3, 0)),), (((False, 0), (0, 0)),), (((0, 0), (0, 0)),) * 2):
        with pytest.raises(ValueError):
            procedure.Procedure(graph)
    assert procedure.infer(lambda rows: ()) is None
    assert procedure.infer(lambda rows: [0] * len(rows)) is None
    with pytest.raises(ValueError):
        procedure.infer(lambda rows: [2**63] * len(rows))
    with pytest.raises(ValueError):
        procedure.Interview("00", "10", "01")
    with pytest.raises(ValueError):
        growth.Budget(candidates=2049)


def test_permanent_panel_split_and_equal_query_cost():
    keys = set()
    budget = growth.Budget()
    for role in ("practice", "gate", "exam", "transfer", "switching"):
        for t in procedure_exam.panel(11, 10, budget.depth, role):
            assert digest(t.graph) not in keys
            keys.add(digest(t.graph))
            for interview in (procedure.FIXED, procedure.Interview("1111", "0111", "0101", True)):
                queries = []

                def ask(rows, task=t, seen=queries):
                    seen.append(rows)
                    return task.answer(rows)

                p = procedure.infer(ask, interview)
                assert p is None or t.equivalent(p)
                assert len(set(queries)) == len(queries) == budget.cost()["calls"]
                assert sum(map(len, queries)) == budget.cost()["rows"]


def test_gate_and_replay_reject_tampering(tmp_path, monkeypatch, rigc):
    assert not growth._passes({"wrong": 0, "gains": 4, "losses": 0})
    assert not growth._passes({"wrong": 1, "gains": 50, "losses": 0})
    assert growth._passes({"wrong": 0, "gains": 5, "losses": 0})
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    growth.cycle(tmp_path, rigc, growth.Budget(2, 2, 2, 2, 3))
    assert growth.replay(tmp_path, rigc)["verified"]
    path = tmp_path / "rounds/00000001.gz"
    record = tomorrow.read(path)
    record["evidence"]["exam"] = "tampered"
    tomorrow.save(path, record)
    with pytest.raises(ValueError, match="replay drift"):
        growth.replay(tmp_path, rigc)


def test_growth_report_and_cli(tmp_path, rigc):
    path = OUT / "study"
    state = tomorrow.read(path / "state.gz")
    if state["version"] == growth.version(rigc):
        assert rig_growth.report(path, rigc) == json.loads((path / "report.json").read_text())
    # Exercise the CLI with the fixture policy on other compiler builds too.
    local = growth.load(tmp_path, rigc)
    local["active"]["policy"] = state["active"]["policy"]
    tomorrow.save(tmp_path / "state.gz", local)
    (tmp_path / "trusted.py").write_text(
        "from rigai.rigtrain.procedure_exam import generate\nask=generate(5051801107418129439,'delayed',4).answer\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tmp_path, ROOT / "src", ROOT))))
    cmd = [
        sys.executable,
        str(ROOT / "scripts/rig_stream.py"),
        "--invent",
        "--discover",
        "trusted:ask",
        "--practice-state",
        str(tmp_path),
        "--rigc",
        str(rigc),
    ]
    out = subprocess.run(cmd, capture_output=True, env=env, text=True, check=True)
    assert out.stdout == (OUT / "example.rig").read_text()
    assert json.loads(out.stderr) == {"states": 8, "queries": 66}
    out = subprocess.run(
        [*cmd, "--question-budget", "65"], check=False, capture_output=True, env=env, text=True
    )
    assert out.returncode != 0 and not out.stdout


def test_fast_timers_and_stall_recovery(tmp_path, monkeypatch):
    for name in ("rigai-bank", "rigai-language", "rigai-growth", "rigai-practice"):
        service, timer = rig_practice_service.units(*([tmp_path] * 4), name=name)
        assert "MemoryMax=768M" in service and "CUDA_VISIBLE_DEVICES=" in service
        expected = "30min" if name == "rigai-practice" else "15s"
        assert "OnUnitInactiveSec=" + expected in timer
    state = {"stalls": bank_practice.STALL_LIMIT, "cycles": 6, "tested": ["keep"]}
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    monkeypatch.setattr(rig_bank.bank_consolidation, "_load", lambda *a: state.copy())
    monkeypatch.setattr(rig_bank.bank_consolidation, "cycle", lambda *a: "resumed")
    first = tmp_path / "rounds/00000001.gz"
    path = tmp_path / "state.gz"
    tomorrow.save(first, {})
    tomorrow.save(path, state)
    os.utime(first, (100, 100))
    os.utime(path, (200, 200))
    monkeypatch.setattr(rig_bank.time, "time", lambda: 220)
    with pytest.raises(autonomy.Deferred, match="Cooling"):
        rig_bank.practice(tmp_path, None)
    monkeypatch.setattr(rig_bank.time, "time", lambda: 301)
    assert rig_bank.practice(tmp_path, None) == "resumed"
    assert tomorrow.read(path) == {**state, "stalls": 0}


def test_length_comparison_uses_the_same_calls_and_more_rows():
    from rigai.rigtrain.interview_length import resize

    report = json.loads((OUT / "study" / "lengths.json").read_text())
    t = procedure_exam.generate(5051801107418129439, "delayed", 4)
    for n in (4, 8, 16):
        policy = resize(procedure.Interview(**report["policy"]), n)
        seen = {}
        p = procedure.infer(t.answer, policy, observations=seen)
        assert t.equivalent(p)
        assert len(seen) == report["calls"]
        assert sum(map(len, seen)) == report["rows"][str(n)]
    with pytest.raises(ValueError):
        resize(procedure.FIXED, 0)


def test_growth_rollback_pauses_and_replays(tmp_path, monkeypatch, rigc):
    monkeypatch.setattr(autonomy, "idle", lambda: None)

    def experiment(parent, number, budget, rigc, draw, checkpoint):
        child = {**parent, "generation": number}
        return child, {"accepted": True}, {"gate": number}

    monkeypatch.setattr(growth, "experiment", experiment)
    growth.cycle(tmp_path, rigc)
    growth.cycle(tmp_path, rigc)
    growth.rollback(tmp_path, rigc)
    with pytest.raises(autonomy.Deferred):
        growth.cycle(tmp_path, rigc)
    assert growth.status(tmp_path, rigc)["generation"] == 1
    assert growth.replay(tmp_path, rigc)["verified"]
    autonomy.resume(tmp_path)
    growth.cycle(tmp_path, rigc)
    assert growth.replay(tmp_path, rigc)["verified"]


def test_held_out_scores_cannot_elect_an_interview(monkeypatch, rigc):
    # Put a failed proposal on perfect exam scores. Only the gate can elect it.
    monkeypatch.setattr(
        growth.probe_search, "train", lambda *a, **kw: (procedure.Interview("0000", "1111", "1111"), [])
    )
    calls = []

    def grade(tasks, policies, *args):
        calls.append(tuple(policies))
        return [
            {"scores": {k: "correct" if k == "warm" and len(calls) > 1 else "abstain" for k in policies}}
            for _ in tasks
        ]

    monkeypatch.setattr(growth, "grade", grade)
    parent = growth.initial()
    child, summary, _ = growth.experiment(
        parent, 1, growth.Budget(2, 2, 2, 2, 3), rigc, iter(range(6)).__next__, lambda: None
    )
    assert child is parent and not summary["accepted"]
    assert summary["exam"]["scores"]["warm"]["correct"] == 2
