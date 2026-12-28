"""Finite search, train-only admission, leakage barriers, and native composition."""

import json
import random
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.atlas import Atlas, unpack
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, execute
from rigai.rigtrain.induction import VOCABS, counterexample, from_examples, rank, solve
from rigai.rigtrain.pipeline import OPS, ROOTS, SPACE, Pipeline
from rigai.rigtrain.verified_library import Library, checks, digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from bench_rigloop import read, suite
    from bench_rigloop_atlas import workloads
    from fit_rigloop import evaluation_prompts, target
    from rigloop_curriculum import Lesson, expand, recover
    from rigloop_tasks import Task, generate, heldout
finally:
    sys.path.pop(0)


def logits(p):
    return [
        [5.0 if i == idx else 0.0 for i in range(len(v))] for v, idx in zip(VOCABS, target(p), strict=True)
    ]


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN for native verification")
    return path


def test_native_lowering(rigc):
    inputs = checks(62) + suite(833)
    for i, op in enumerate(OPS):
        for other in OPS:
            p = Pipeline(*ROOTS[i], (op, op, other, "reverse"))
            expected = tuple(Task(p, 0).answer(q) for q in inputs)
            assert tuple(p.run(q) for q in inputs) == expected == execute(p, inputs, rigc)
            assert Pipeline.parse(p.key) == p


def test_invalid_programs():
    for k in ("all/a/load", "all/a/" + "/".join(OPS), "all/a/neg\nret", "foo/a", "all/xxxx"):
        with pytest.raises(ValueError):
            Pipeline.parse(k)
    with pytest.raises(ValueError):
        list(rank([[1]], limit=1))
    with pytest.raises(ValueError):
        list(rank(logits(Pipeline("all", "a")), macros=[("invalid", "sum")]))


def test_best_first_order_and_macro_bonus():
    rng = random.Random(301)
    scores = [[rng.normalvariate() for _ in v] for v in VOCABS]
    plans = list(rank(scores, limit=8000))
    assert len(set(plans)) == 8000
    values = [sum(s[j] for s, j in zip(scores, target(p), strict=True)) for p in plans]
    assert all(x >= y for x, y in pairwise(values))
    pair = Pipeline("all", "a", ("delta", "abs"))
    s = logits(pair)
    s[2][1] = 5.5
    assert next(rank(s)).steps == ("sum", "abs")
    assert next(rank(s, macros=[pair.steps])) == pair
    assert SPACE == 799992
    assert unpack(SPACE - 1) == Pipeline(*ROOTS[-1], (OPS[-1],) * 4)


def test_one_step_and_filtered_queries():
    p = Pipeline("all", "a", ("sum",))
    other = Pipeline("all", "a", ("reverse",))
    calls = []

    def ask(r):
        calls.append(r)
        return p.run(r)

    path = solve([other, p], ask, budget=2)
    assert next(path).plan == other and not calls
    assert [d.plan for d in path] == [p, p]
    assert len(set(calls)) == 2
    assert list(solve([p], lambda r: [1234], budget=2))[-1].plan is None
    with pytest.raises(ValueError):
        list(solve([p], lambda r: [True], budget=1))


def test_counterexample_is_concrete_and_bounded():
    p = Pipeline("b.ge", "min", ("sum", "max", "delta", "min"))
    other = Pipeline("b.ge", "min", ("max", "delta", "min"))
    seen = []

    def ask(r):
        seen.append(r)
        return p.run(r)

    fail = counterexample(other, ask, limit=96)
    assert fail.calls == len(seen) <= 96
    assert len(fail.probe) <= 3
    assert fail.observed == other.run(fail.probe) != p.run(fail.probe) == fail.expected
    assert counterexample(p, p.run, limit=6) is None


def test_synthesis_from_io_without_names():
    p = Pipeline("all", "a", ("reverse", "sum", "reverse"))
    examples = {r: Task(p, 1).answer(r) for r in (WITNESS, CROSS_CHECK)}
    assert from_examples(examples, max_depth=2).plan is None
    found = from_examples(examples)
    assert found.plan == p and found.merged > 0
    assert from_examples({WITNESS: (1,)}).plan is None


def test_library_is_checked_and_train_only(rigc, tmp_path):
    lib = Library(rigc)
    scores = logits(Pipeline("all", "a"))

    def forbidden(_):
        pytest.fail("No evaluation calls allowed")

    with pytest.raises(ValueError):
        lib.learn(scores, forbidden, split="test", round_id=1)
    wrong = Pipeline("all", "b")
    assert not lib.admit(wrong, lambda r: (), split="train", round_id=0)
    assert not lib.entries
    for i, (gate, value) in enumerate((("all", "a"), ("all", "add"), ("b.ge", "rsub"))):
        p = Pipeline(gate, value, ("delta", "abs"))
        got, failure, trace = lib.learn(scores, Task(p, 0).answer, split="train", round_id=i)
        assert failure and got is not None and trace[-1]["counterexample"] is None
        # Absolute differences allow either order of the subtraction.
        assert all(got.run(rows) == Task(p, 0).answer(rows) for rows in suite(673))
    assert lib.macros() == {("delta", "abs"): 3}
    path = tmp_path / "library.json"
    lib.save(path)
    assert Library.load(path, rigc).entries == lib.entries
    record = json.loads(path.read_text())
    record.pop("checksum")
    next(iter(record["solutions"].values()))["receipt"] = "wrong"
    record["checksum"] = digest(record)
    with pytest.raises(ValueError, match="replay"):
        Library.restore(record, rigc)


def test_balanced_expansion_and_holdout():
    tasks = generate(1201, 176, "train", (2,))
    scores = [logits(Pipeline("all", "b", ("reverse",))) for _ in tasks]
    batch = expand(tasks, scores, set(), directed=True, seed=8, pairs=12)
    for lesson, twin in batch:
        t = lesson.task
        assert t.split == twin.split == "train"
        assert sum(a != b for a, b in zip(target(t.plan), target(twin.plan), strict=True)) == 1
        assert twin.answer(lesson.failure.probe) != lesson.failure.expected
    with pytest.raises(ValueError):
        recover(Lesson(heldout()["recurring"][0]), 1)
    groups = workloads()
    all_plans = [fn.__self__.plan for g in ("original", "fresh", "confirmation") for fn in groups[g]]
    assert len(set(all_plans)) == 540


def test_frozen_labels_and_negatives():
    data = read(ROOT / "results/rigloop/frozen.json.gz")
    assert data["scores"]["prompts_sha256"] == digest(evaluation_prompts())
    assert len(data["logs"]) == 3
    for name, log in data["logs"].items():
        assert len(log) == len({r["teacher"] for r in log}) == 576
        for row in log:
            p = Pipeline.parse(row["positive"])
            t = Task(Pipeline.parse(row["teacher"]), 0)
            assert t.split == Task(p, 0).split == "train"
            if row["negative"]:
                f = row["counterexample"]
                x = tuple(map(tuple, f["probe"]))
                assert tuple(f["expected"]) == p.run(x) == t.answer(x)
                assert tuple(f["observed"]) == Pipeline.parse(row["negative"]).run(x) != t.answer(x)
            if name == "recovered" and row["round"]:
                assert row["recovery"][-1]["proposal"] == p.key
                assert row["recovery"][-1]["counterexample"] is None
                assert all(p.run(x) == t.answer(x) for x in suite(516043))


def test_full_index_rechecks_aliases_and_long_only_behavior():
    a = Atlas()
    assert a.size == SPACE
    task = Pipeline("b.ge", "min", ("sum", "max", "delta", "min"))
    path = list(a.query(task.run, seed=547, stress=True, challenge=True))
    assert all(path[-1].plan.run(r) == task.run(r) for r in suite(7621))
    assert path[-1].remaining <= path[0].remaining and len(path[-1].questions) <= 6
    wrong = list(a.query(lambda rows: tuple(x for x, _ in rows[:20]), stress=True))
    assert wrong[0].plan is not None and wrong[-1].plan is None
