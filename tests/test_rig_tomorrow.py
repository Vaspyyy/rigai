"""Cross-check transfer, sealed task generation and the local practice match."""

import gzip
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import (
    autonomy,
    primitives,
    tomorrow,
    tomorrow_tasks,
    transfer,
    transfer_bank,
)
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.laboratory import reserved
from rigai.rigtrain.pipeline import MAX, MIN, apply_stage
from rigai.rigtrain.verified_library import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import bench_rig_efficiency as efficiency
    import rig_tomorrow_service as service
    from rig_practice_service import snapshot
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_invalid_circuit():
    for args in [
        ("other", "a"),
        ("lag_a", "%i"),
        ("add_a", ("call", "a", "b")),
        ("max_a", "prev", ("sum",) * 4),
        ("feedback", ("add", "a", 0)),
        ("xor_b", "a", ("a",)),
    ]:
        with pytest.raises(ValueError):
            transfer.Circuit(*args)
    with pytest.raises(ValueError):
        transfer.fit((), {WITNESS: ()}, 0)
    assert transfer.fit((), {WITNESS: ()}) == (None, 0, False)
    for op in transfer.STAGES:
        xs = (MIN, MIN, 0, 1, -1, MAX, MAX)
        assert transfer._undo(op, apply_stage(op, xs)) == xs


@pytest.mark.parametrize("context", transfer.CONTEXTS)
def test_fused_registers_and_native(context, rigc):
    probe = ((), ((3, -8),), WITNESS, CROSS_CHECK, *tomorrow_tasks.private_probes(81))
    plan = transfer.Circuit(context, ("sub", ("mul", "a", "prev"), "b"), ("xor", "sum", "delta"))
    assert execute(plan, probe, rigc) == tuple(plan.run(x) for x in probe)
    assert plan.source().count("store.i64") == 1


def test_solver_from_observations_and_native_veto(rigc, monkeypatch):
    circuit = transfer.Circuit("add_b", ("xor", ("mul", "prev", "b"), "a"), ("sum", "xor", "sum"))
    bank = tuple(transfer_bank.static_bank())
    asked = []

    def oracle(rows):
        asked.append(rows)
        return circuit.run(rows)

    result = transfer.solve(oracle, rigc, bank=bank)
    assert result.plan and len(set(asked)) == len(asked) == result.questions
    probes = tuple(tomorrow_tasks.private_probes(7))
    assert execute(result.plan, probes, rigc) == tuple(circuit.run(p) for p in probes)
    monkeypatch.setattr(transfer, "execute", lambda *a: ())
    assert transfer.solve(oracle, rigc, bank=bank).reason == "native mismatch"


def test_balance_matches_control_capacity_and_prefix():
    baseline = tuple(transfer_bank.static_bank())
    assert transfer_bank.balanced(()) == baseline
    bank = transfer_bank.balanced(tuple(reversed(baseline)))
    assert bank[:42] == baseline[:42] and bank != baseline
    assert all(primitives.size(x) == 2 for x in bank[:42])
    assert len(set(bank)) == primitives.MAX_PRIMITIVES == len(bank)


def test_separated_families_and_scale():
    first = tomorrow_tasks.generate(22, unit=6)
    assert first == tomorrow_tasks.generate(22, unit=6)
    ids = {x.fingerprint for x in first}
    assert len(ids) == len(first) == 108 and all(reserved(k) for k in ids)
    another = tomorrow_tasks.generate(22, ids, unit=1)
    assert not ids.intersection(x.fingerprint for x in another)
    assert {x.kind for x in first if x.suite == "frontier"} == set(tomorrow_tasks.FRONTIER)
    assert {x.kind for x in first if x.suite == "transfer"} == set(tomorrow_tasks.HISTORY)
    scale = [x for x in first if x.suite == "scale"]
    for i in range(0, len(scale), 4):
        group = scale[i : i + 4]
        assert [len(x.cascade) for x in group] == [0, 1, 2, 3]
        assert all(x.instructions == group[0].instructions and x.kind == group[0].kind for x in group)
        assert all(group[-1].cascade[: len(x.cascade)] == x.cascade for x in group)


def test_freeze_is_immutable_and_fails_closed(tmp_path):
    root, folder, rigc = tmp_path / "active", tmp_path / "audit", tmp_path / "rigc"
    rigc.write_bytes(b"fixture")
    start = tomorrow.freeze(root, rigc, folder, unit=1, exclude=["test"])
    with pytest.raises(FileExistsError):
        tomorrow.freeze(root, rigc, folder)
    rigc.write_bytes(b"other")
    with pytest.raises(ValueError, match="compiler"):
        tomorrow.finish(root, rigc, folder)
    rigc.write_bytes(b"fixture")
    state = autonomy._load(root, autonomy.compiler_id(rigc))
    state["active"]["generation"] = 8
    autonomy._save(root, state)
    with pytest.raises(ValueError, match="disagree"):
        tomorrow.finish(root, rigc, folder)
    assert not (folder / "exam.gz").exists()
    assert start["excluded"] == ["test"]
    with gzip.open(folder / "start.gz", "wt") as f:
        json.dump({**start, "checksum": "corrupted"}, f)
    with pytest.raises(ValueError, match="Corrupt"):
        tomorrow.read(folder / "start.gz")


def test_paired_regressions():
    def item(i, x, y):
        return {
            "id": i,
            "arms": {
                arm: {
                    "status": status,
                    "samples": [1000, 3000],
                    "joined": False,
                    "queries": 2,
                    "expressions": 17,
                }
                for arm, status in (("x", x), ("y", y))
            },
        }

    rows = [
        item("first", "correct", "abstain"),
        item("second", "wrong", "correct"),
        item("third", "correct", "correct"),
    ]
    delta = tomorrow.paired(rows, "x", "y")
    assert delta == {"common": 1, "gained": ["second"], "lost": ["first"], "common_seconds": [0.000002] * 2}
    assert tomorrow._score(rows, "x")["wrong"] == 1


def test_read_only_native_replay_and_commit_order(tmp_path, rigc, monkeypatch):
    monkeypatch.setattr(autonomy, "idle", lambda: None)
    root, folder = tmp_path / "practice", tmp_path / "match"
    tomorrow.freeze(root, rigc, folder, unit=1)
    report = tomorrow.match(root, rigc, folder)
    assert report["verdict"] == "unchanged" and report["cycles"] == 0
    assert report["panel"]["all"]["size"] == 18
    assert report["panel"]["all"]["practice"]["lost"] == []
    assert report["panel"]["all"]["scores"]["practiced"] == report["panel"]["all"]["scores"]["frozen"]
    assert tomorrow.match(root, rigc, folder) == report
    assert not (root / "state.json").exists()
    file = folder / "submissions.gz"
    data = tomorrow.read(file)
    probes = tomorrow_tasks.private_probes(tomorrow.read(folder / "audit.gz")["seed"])
    record = next(iter(data["rows"][0]["arms"].values()))
    record["observations"][0] = digest(next(probes))
    tomorrow.save(file, data)
    with pytest.raises(ValueError, match="Broken exam"):
        tomorrow.replay(folder, rigc)
    audit = tomorrow.read(folder / "audit.gz")
    tomorrow.save(folder / "audit.gz", dict(audit, submissions=digest(data)))
    with pytest.raises(ValueError, match="overlapping"):
        tomorrow.replay(folder, rigc)


def test_service_uses_pinned_app(tmp_path, rigc):
    app = tmp_path / "audit.pyz"
    app.write_bytes(snapshot("rig_tomorrow.py"))
    root = tmp_path / "practice"
    folder = tmp_path / "test"
    cmd = [
        sys.executable,
        "-I",
        str(app),
        "freeze",
        "--rigc",
        str(rigc),
        "--state",
        str(root),
        "--match",
        str(folder),
    ]
    subprocess.run(cmd, check=True)
    assert tomorrow.read(folder / "start.gz")["version"] == tomorrow.version()
    name, unit, timer = service.units(datetime(2031, 5, 14, 7, 30), folder, rigc, Path("/bin/pulse"), root)
    assert "RestartForceExitStatus=75" in unit and "report.json" in unit and " -I " in unit
    assert "OnCalendar=2031-05-14 07:30:00" in timer and name + ".service" in timer


@pytest.mark.parametrize("name", efficiency.LOOPS)
def test_efficiency_references(rigc, name):
    def oracle(rows):
        return efficiency.reference(name, rows)

    result = transfer.solve(oracle, rigc, bank=tuple(transfer_bank.static_bank()))
    assert result.plan
    probes = tuple(tomorrow_tasks.private_probes(355))
    assert execute(result.plan, probes, rigc) == tuple(oracle(p) for p in probes)


def test_portfolio_uses_only_public_evidence(rigc):
    bank = tuple(transfer_bank.static_bank())
    source = transfer.Circuit("add_b", ("xor", ("mul", "prev", "b"), "a"), ("sum", "xor", "sum"))
    asked = []

    def oracle(rows):
        asked.append(rows)
        return source.run(rows)

    result = transfer_bank.portfolio(oracle, rigc, [(), bank])
    assert result.plan and {x["policy"] for x in result.attempts} == {0, 1}
    assert len(asked) == len(set(asked)) == result.questions
    first = transfer_bank.portfolio(oracle, rigc, [bank, ()])
    assert first.plan == result.plan and all(x["policy"] == 0 for x in first.attempts)


def test_one_frozen_update_and_substitution(tmp_path):
    root, folder, rigc = tmp_path / "active", tmp_path / "audit", tmp_path / "rigc"
    rigc.write_bytes(b"fixture")
    before = tomorrow.freeze(root, rigc, folder, unit=1)
    after = dict(before, bank=[["mul", ["add", None, None], None]], generation=1, cycle=1)
    after["steps"] = [{"parent": digest([]), "proposal": digest(after["bank"]), "accepted": True, "cycle": 1}]
    after["policies"] = tomorrow._policies(before, after)
    tomorrow._validate_pair(before, after)
    after["policies"]["practiced"] = []
    with pytest.raises(ValueError, match="substitution"):
        tomorrow._validate_pair(before, after)
    after["steps"][0]["parent"] = "stale"
    with pytest.raises(ValueError, match="fork"):
        tomorrow._validate_pair(before, after)
