"""Blind induction, rank certification, archive isolation and native differential tests."""

import itertools
import json
import random
import sys
from functools import partial
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.discovery import _orders, discover, induce, inverse_fold
from rigai.rigtrain.discovery_library import Discoverer
from rigai.rigtrain.pipeline import MAX, MIN, wrap
from rigai.rigtrain.relational import ALL, Program, strict_order
from rigai.rigtrain.verified_library import checks, digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from bench_rig_discovery import concept, hidden, interactions, transition, weighted
    from rigquality_cases import OUTSIDE, reference
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN for native verification")
    return path


def test_reject_invalid_ir():
    for value in (
        True,
        MAX + 1,
        "a\n  ret 0:i64",
        ("call", "a", "b"),
        "outer_b",
        ("fold", "sub", ALL, 1),
        ("fold", "add", ALL, "prev"),
        ("fold", "add", ALL, ("fold", "max", 0, "b")),
    ):
        with pytest.raises(ValueError):
            Program(value)
    with pytest.raises(ValueError):
        Program("prev", ("gt", "a", "b"))
    with pytest.raises(ValueError):
        Program("a").source(("bad", "b"))
    for mask in (-1, 0, ALL, 1 << 27, True):
        with pytest.raises(ValueError):
            Program("a", order=mask)
    with pytest.raises(ValueError):
        induce({WITNESS: [True]})


def test_strict_orders_exhaustive():
    # Independently enumerate all lexicographic orders ending with an
    # index tie-break and verify that the certificate admits exactly these.
    states = list(itertools.product((-1, 0, 1), repeat=3))
    expected = set()
    for length in range(3):
        for prefix in itertools.permutations((1, 2), length):
            for signs in itertools.product((-1, 1), repeat=length + 1):

                def before(row, keys=prefix + (0,), directions=signs):
                    return next((row[k] * s for k, s in zip(keys, directions) if row[k]), 0) < 0

                expected.add(sum(1 << i for i, row in enumerate(states) if row[0] and before(row)))
    assert set(_orders()) == expected
    for left in range(512):
        mask = left + sum(1 << (26 - i) for i in range(9) if not (left >> i & 1))
        assert strict_order(mask) == (mask in expected)
        assert not strict_order(mask | 1 << 13)


def test_native_rank_and_fold(rigc):
    rng = random.Random(217)
    probes = checks(71)
    for k, order in enumerate(_orders()):
        mask = rng.randrange(1 << 27)
        term = ("mul", ("sub", "outer_a", "b"), ("xor", "a", "outer_b"))
        p = Program(("fold", ("add", "max", "min", "xor")[k % 4], mask, term), ("ne", "a", 0), order)
        assert execute(p, probes, rigc, names=("left", "right")) == tuple(p.run(x) for x in probes)


def test_inverse_fold_wrap():
    columns = {1: (MAX, 3), 2: (1, 0), 4: (MIN, 1)}
    assert inverse_fold(columns, (MIN, 3), "add") == 3
    assert inverse_fold(columns, (-1, 2), "xor") == 5
    assert inverse_fold(columns, (1, 99), "add") is None


def test_original_misses_and_history(rigc):
    for name in OUTSIDE:
        ask = partial(reference, name)
        run = discover(ask, rigc, fallback=False)
        assert run.plan is not None, name
        assert execute(run.plan, hidden(71), rigc) == tuple(ask(x) for x in hidden(71))
    teacher = partial(transition, lambda s, a, b: s * a + b)
    p = discover(teacher, rigc, fallback=False).plan
    assert p is not None and "%prev" in p.source()
    assert p.run(CROSS_CHECK) == teacher(CROSS_CHECK)


def test_refutation_budget_and_native_veto(rigc, monkeypatch):
    queries = []

    def switching(rows):
        queries.append(rows)
        return tuple(a if len(rows) < 100 else b for a, b in rows)

    run = discover(switching, rigc, rounds=1, budget=2)
    assert run.plan is None and run.reason == "refinement limit"
    assert len(queries) == len(set(queries)) == run.questions
    assert len(run.attempts[0]["counterexample"]) >= 100
    monkeypatch.setattr("rigai.rigtrain.discovery.execute", lambda *args: ())
    bad = discover(lambda x: tuple(a for a, b in x), rigc)
    assert bad.plan is None and bad.reason == "native mismatch"


def test_replay_and_transfer(rigc, tmp_path):
    rule = concept(591043)
    engine = Discoverer(rigc)
    with pytest.raises(ValueError):
        engine.learn(lambda _: pytest.fail("evaluation queried"), split="test")
    train = partial(interactions, rule, 0)
    result = engine.learn(train, split="train")
    assert result.plan and engine.relations
    path = tmp_path / "proof.json"
    engine.save(path)
    restored = Discoverer.load(path, rigc)
    frozen = restored.relations
    task = partial(interactions, rule, 2)
    opts = {"budget": 5, "fallback": False}
    assert discover(task, rigc, active=False, **opts).plan is None
    cold = discover(task, rigc, **opts)
    warm = restored.solve(task, active=False, **opts)
    assert cold.plan and warm.plan and warm.questions < cold.questions
    assert not any("intervention" in r for r in warm.attempts)
    assert restored.relations == frozen
    assert execute(warm.plan, hidden(127), rigc) == tuple(task(x) for x in hidden(127))
    data = json.loads(path.read_text())
    data["entries"][0][1] = "forged"
    data.pop("checksum")
    path.write_text(json.dumps({**data, "checksum": digest(data)}))
    with pytest.raises(ValueError, match="replay"):
        Discoverer.load(path, rigc)


def test_learned_numeric_term_changes_context(rigc, tmp_path):
    train = partial(weighted, lambda x, y, u, v: x * v - y * u)
    engine = Discoverer(rigc)
    assert engine.learn(train, split="train", fallback=False).plan
    archive = tmp_path / "weights.json"
    engine.save(archive)
    engine = Discoverer.load(archive, rigc)
    assert engine.terms

    def new_teacher(rows):
        return tuple(wrap(sum(x * v - y * u for u, v in rows[:i])) for i, (x, y) in enumerate(rows))

    run = engine.solve(new_teacher, budget=1, active=False, fallback=False)
    assert run.plan
    assert execute(run.plan, hidden(132), rigc) == tuple(new_teacher(x) for x in hidden(132))


def test_teacher_cli(monkeypatch, tmp_path, capsys, rigc):
    import runpy
    import types

    mod = types.ModuleType("test_teacher")

    def noisy(rows):
        print("diagnostic")
        return sorted(x for x, _ in rows)

    mod.solve = noisy
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    path = tmp_path / "learned.json"
    script = str(ROOT / "scripts" / "rig_stream.py")
    args = [script, "--discover", "test_teacher:solve", "--archive", str(path), "--rigc", str(rigc)]
    monkeypatch.setattr(sys, "argv", args + ["--learn"])
    runpy.run_path(script, run_name="__main__")
    out, err = capsys.readouterr()
    assert "diagnostic" in err and "diagnostic" not in out
    assert out.startswith("fn stream(") and path.is_file()
    before = path.read_bytes()
    mod.solve = lambda rows: [True]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        runpy.run_path(script, run_name="__main__")
    assert capsys.readouterr().out == "" and path.read_bytes() == before
