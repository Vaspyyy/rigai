"""RigPlan leakage, decoder, compiler, budget and replay checks. No fitting."""

import importlib.util
import json
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.behavior import GATES
from rigai.rigtrain.induction import VOCABS, rank
from rigai.rigtrain.pipeline import OPS, Pipeline
from rigai.rigtrain.reasoning import (
    FILTERS,
    PROBES,
    calibrate,
    dispute,
    reason,
    resolve,
    simulate,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from bench_rigplan import check, read
    from rigplan_tasks import Task, corpus, groups
finally:
    sys.path.pop(0)


def scores(plan):
    tokens = (plan.gate, plan.value, *plan.steps, "end", "end", "end", "end")
    return [[5.0 if key == tokens[i] else 0.0 for key in v] for i, v in enumerate(VOCABS)]


def forbidden(*args):
    pytest.fail("Unexpected neural call")


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN")
    return path


def test_training_roots_and_paired_fresh_cases():
    train = corpus()
    tasks = groups()
    assert len({p for _, p in train}) == len(train) == 3072
    assert {Task(p, 0).split for _, p in train} == {"train"}
    assert {t.split for t in tasks["dev"]} == {"dev"}
    assert all(t.split == "test" for k, v in tasks.items() if k != "dev" for t in v)
    assert [t.plan for t in tasks["fresh"]] == [t.plan for t in tasks["fresh_rewrite"]]
    old = {t.plan for k in ("recurring", "novel") for t in tasks[k]}
    assert not old.intersection(t.plan for t in tasks["fresh"])
    assert all(t.style == 2 for t in tasks["fresh_rewrite"])


def test_properties_and_hard_mask():
    # Keep torch out of the parent process for the verifier's lazy-import tests.
    if importlib.util.find_spec("torch") is None:
        pytest.skip("Optional PyTorch decoder")
    child = multiprocessing.get_context("spawn").Process(target=_check_head)
    child.start()
    child.join()
    assert child.exitcode == 0


def _check_head():
    import torch

    from rigai.rigtrain.planner import Planner, decode, single
    from rigai.rigtrain.reasoning import EFFECTS, effects, targets

    for op in OPS:
        p = Pipeline("b.ge", "sub", (op,))
        assert effects(p) == decode(targets(p)[1])
        assert effects(p)[:2] == ("nonnegative", "ordered")
        assert effects(p)[3:] == ("done",) * 3
    with torch.inference_mode():
        head = Planner(16, width=16).eval()
        fast, context = head.begin(torch.randn(2, 7, 16), torch.zeros(2, 7, dtype=torch.bool))
        assert isinstance(next(rank(single(fast), limit=1)), Pipeline)
        for refiner in (head.plan, head.control):
            logits, props = refiner(*context)
            assert torch.isfinite(logits).all()
            assert [sum(row) for row in torch.isfinite(props[0]).tolist()] == list(map(len, EFFECTS))
            assert len(decode(props[0].argmax(-1).tolist())) == 6


def test_native_gate_repair(rigc):
    assert set(FILTERS.values()) == set(GATES)
    for gate in GATES:
        gold = Pipeline(gate, "mul", ("delta", "abs"))
        guess = Pipeline("all", "mul", gold.steps)
        logits = scores(guess)
        result = reason(logits, lambda x=logits: (x, ("symmetric",)), gold.run, rigc)
        assert result.plan == gold and result.corrected == (gate != "all")
        assert result.native[0] == "all/mul" and result.native[-1] == gold.key
        assert len(result.native) <= 3


def test_conditional_refinement_and_failed_confidence(rigc):
    target = Pipeline("b.lt", "add", ("xor",))
    other = Pipeline("all", "b", ("sum",))
    fast = scores(target)
    threshold = calibrate([fast] * 4)
    seen = []

    def ask(p):
        seen.append(p)
        return target.run(p)

    r = reason(fast, forbidden, ask, rigc, threshold=threshold)
    assert seen == list(PROBES) and r.shortcut and r.native == (target.key,)
    for strategy in ("compile", "simulate", "retries"):
        r = reason(
            scores(other), lambda: (fast, ("test",)), target.run, rigc, strategy=strategy, threshold=threshold
        )
        assert r.plan == target and not r.shortcut and r.refined and r.symbols == ("test",)
        assert r.tested == 2 and r.native[0] == other.key
    r = reason(fast, lambda: (fast, ()), target.run, rigc, threshold=threshold + 1)
    assert r.refined and not r.shortcut


def test_native_and_candidate_budgets_are_hard(rigc):
    fast = scores(Pipeline("a.gt", "max", ("neg",)))
    gold = Pipeline("b.lt", "b", ("exclusive", "sum"))
    r = reason(fast, forbidden, gold.run, rigc, threshold=0, native_limit=1)
    assert r.plan is None and len(r.native) == 1 and r.tested == 1
    for strategy in ("compile", "retries", "simulate"):
        r = reason(fast, None, gold.run, rigc, limit=3, native_limit=2, strategy=strategy)
        assert r.plan is None and len(r.native) <= 2 and r.tested <= 3
    for answer in ([False], [2**63], [0] * 10):
        with pytest.raises(ValueError):
            reason(fast, forbidden, lambda _, a=answer: a, rigc)
    with pytest.raises(ValueError):
        calibrate([])
    with pytest.raises(ValueError):
        reason(fast, forbidden, gold.run, rigc, threshold=float("nan"))


def test_selective_index_and_contradiction(rigc):
    p = Pipeline("all", "a")
    alt = Pipeline("all", "a", ("reverse", "reverse"))

    def atlas(choices):
        return SimpleNamespace(initial=PROBES, candidates=lambda _: choices)

    assert not dispute([p, alt])
    r = resolve(atlas([p, alt]), p.run, rigc, predict=forbidden, selective=True)
    assert r.plan == p and not r.refined
    assert resolve(atlas([]), p.run, rigc, predict=forbidden).plan is None
    assert resolve(atlas([alt]), lambda _: (), rigc, predict=forbidden).plan is None
    # An ambiguous public signature can hide a counterexample on a novel input.
    x = Pipeline("b.ne", "rsub", ("exclusive", "max", "sum", "max"))
    y = Pipeline("b.ne", "rsub", ("sum", "max", "exclusive", "max"))
    assert simulate(x) == simulate(y)
    r = resolve(atlas([x, y]), y.run, rigc, predict=lambda: (scores(y), ("plan",)))
    assert r.plan == y and r.refined
    questions = []

    def ask(rows):
        questions.append(rows)
        return y.run(rows)

    r = resolve(atlas([x, y]), ask, rigc, challenge=True, predict=forbidden)
    assert len(questions) == 3 and r.plan == y


def test_native_audit_preserves_earlier_failure(rigc):
    from rigai.rigtrain.behavior import execute

    report = json.loads((ROOT / "results/rigplan/report.json").read_text())
    key = "a.gt/sub/max/neg vs a.gt/sub/max/neg/min"
    probe = tuple(map(tuple, report["extra_counterexamples"][key]))
    x, y = map(Pipeline.parse, key.split(" vs "))
    assert simulate(x) == simulate(y)
    assert execute(x, (probe,), rigc) != execute(y, (probe,), rigc)
    assert len(report["indexed"]["arms"]["atlas3"]["wrong"]) >= 2


def test_frozen_calibration_and_archive_integrity(rigc):
    scores_dir = ROOT / "results/rigplan"
    data = read(scores_dir / "scores.json.gz")
    tasks = groups()
    check(data, tasks)
    predictions = data["runs"]["17"]["predictions"]
    threshold = calibrate(predictions["dev"]["fast"])
    assert threshold == read(scores_dir / "live.json.gz")["threshold"]
    fast = predictions["fresh"]["fast"][0]
    plan = predictions["fresh"]["plan"][0]
    task = tasks["fresh"][0]
    decision = reason(fast, lambda: (plan, ()), task.answer, rigc, threshold=threshold)
    assert decision.plan == task.plan
    predictions["fresh"]["plan"].pop()
    with pytest.raises(ValueError, match="Incomplete prediction"):
        check(data, tasks)
