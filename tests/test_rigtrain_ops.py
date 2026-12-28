"""Finite Rig instruction prediction. No GPU or training loop needed."""

import random
from pathlib import Path

import pytest

from rigai.rigtrain.operations import (
    TypedDraft,
    mask,
    parse_site,
    program_tree,
    visible,
)

BODY = """entry:
  %z: f32 = sub.f32 %x, %a
  %d: f32 = mul.f32 %b, %z
  %ok: bool = gt.f32 %a, %x
  %w: i64 = select.i64 %ok, %n, %i
  ret %w"""


@pytest.mark.parametrize(
    ("text", "expected", "action"),
    [
        ("%z: f32 = sub.f32 %x, %a", "%z: f32 = sub.f32 %x, %a", "sub~"),
        ("%z: f32 = add.f32 %x, %a", "%z: f32 = add.f32 %a, %x", "add"),
        ("%ok: bool = gt.f32 %a, %x", "%ok: bool = lt.f32 %x, %a", "lt~"),
        ("%ok: bool = ne.i64 %x, 0:i64", "%ok: bool = ne.i64 %x, 0:i64", "ne"),
        ("%b: i64 = select.i64 %ok, %x, %a", "%b: i64 = select.i64 %ok, %x, %a", "select~"),
    ],
)
def test_lowering(text, expected, action):
    site, label = parse_site(9, text)
    assert action == label
    assert site.render(label) == expected
    assert parse_site(9, site.render()) is None
    with pytest.raises(ValueError):
        site.render("ret")


def test_only_finite_actions():
    for line in (
        "%k: i64 = add.i64 %i, 1:i64",
        "%test: bool = lt.i64 %a, %b",
        "%x: f32 = load.f32 %p",
        "%r: f32 = mul.f32 %a, %b\n  ret %r",
    ):
        assert not parse_site(0, line)
    assert mask("entry:\n  ret", "", random.Random(0)) is None


def test_hidden_choices_do_not_reach_draft():
    body = "\n".join(BODY.splitlines()[:3])
    changed = body.replace("sub.f32 %x, %a", "div.f32 %a, %x").replace("mul.f32", "add.f32")
    a, labels = mask(body, "", random.Random(0))
    b, others = mask(changed, "", random.Random(0))
    assert a == b and labels != others and not visible(a)
    draft = TypedDraft()
    with pytest.raises(ValueError):
        draft.observe(a, labels, split="val")
    draft.observe(a, labels, split="train")
    assert program_tree(draft.rank(b), 1) == [labels]
    assert len(set(program_tree(draft.rank(b), 49))) == 49
    with pytest.raises(ValueError):
        a.lower(labels[:1])


def test_program_tree_global_order_unique_and_capped():
    rows = [{"a": 8, "b": 7}, {"c": 2, "d": -1}]
    assert program_tree(rows, 3) == [("a", "c"), ("b", "c"), ("a", "d")]
    assert program_tree(rows, 2, ("b", "c")) == [("b", "c"), ("a", "c")]
    with pytest.raises(ValueError):
        program_tree(rows, 0)


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_rigtrain_ops

    return bench_rigtrain_ops


def test_disjoint_sets_and_ranking_modes(bench):
    sets, _ = bench.fixtures(4)
    families = [{e.record["family"] for e in es} for es in sets.values()]
    assert all(families) and len(set.union(*families)) == sum(map(len, families))
    draft = TypedDraft()
    for ex in sets["train"]:
        draft.observe(ex.puzzle, ex.gold, split="train")
    for ex in sets["val"]:
        scores = draft.rank(ex.puzzle)
        for mode in ("typed", "first", "blend", "off"):
            ranked = bench.rank(scores, scores, mode, 49)
            assert ex.gold in ranked and len(ranked) == len(set(ranked))
    assert bench.choose([{"solved": 1, "attempts": a, "budget": 4} for a in [4, 2, 3]])["attempts"] == 2


def test_readouts_and_supervision():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from rigai.rigtrain.op_policy import OpPolicy, extract, predict, training_rows

    class Model:
        device = "cpu"

        def __call__(self, input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=torch.stack([input_ids, input_ids.cumsum(1)], dim=-1))

    def tokenizer(texts, add_special_tokens):
        return {"input_ids": [list(map(ord, text)) for text in texts]}

    a, gold = mask(BODY, "contract", random.Random(1))
    b, _ = mask(BODY, "longer contract", random.Random(2))
    h, _ = extract(Model(), tokenizer, [a, b])
    torch.testing.assert_close(h, extract(Model(), tokenizer, [a])[0])
    assert h.shape == (4, 4)
    for decisions, n in [(True, 2), (False, 4)]:
        x, y = training_rows([a], [gold], [h], decisions)
        assert len(y) == len(x) == n
        for joint in (True, False):
            head = OpPolicy(4, joint)
            assert torch.isfinite(head.loss(x, y))
            scores = predict([head], [a], [h])[0]
            assert [list(r) for r in scores] == [list(s.legal) for s in a.holes]


def test_repair_from_damaged_body_stops_on_verification(tmp_path):
    from rigai.rigtrain.operations import mask_sites

    draft = TypedDraft()
    p, labels = mask_sites(BODY, "", [1, 2])
    draft.observe(p, labels, split="train")
    index = tmp_path / "typed.json"
    draft.save(index)
    restored = TypedDraft.load(index)
    damaged = BODY.replace("sub.f32", "mul.f32").replace("mul.f32 %b", "add.f32 %b")
    attempts = []

    def accept(candidate):
        attempts.append(candidate)
        return candidate == BODY

    assert restored.repair(damaged, "", [1, 2], accept) == BODY
    assert len(attempts) == 1
    assert restored.repair(damaged, "", [1, 2], lambda _: False, budget=2) is None
    for indices in ([0, 1], [1, 1], [-1, 1], [1, 100]):
        with pytest.raises(ValueError):
            mask_sites(damaged, "", indices)


def test_confirm_filters_old_programs_and_rebinds_references(bench):
    from confirm_rigtrain_ops import fresh, rename

    sets, _ = bench.fixtures(4)
    examples = sets["val"]
    assert not fresh(sets, examples)
    x = examples[0]
    assert fresh({}, [x, x]) == [x]
    rebound = rename(x)
    assert rebound.record == x.record and rebound.puzzle != x.puzzle
    assert "%anon" in rebound.puzzle.lower(rebound.gold)
    assert [s.line for s in x.puzzle.holes] == [s.line for s in rebound.puzzle.holes]


def test_program_sweep_counts_real_attempts(bench, monkeypatch):
    from types import SimpleNamespace

    examples = bench.fixtures(4)[0]["val"][:3]
    calls = []

    def check(ex, path, _):
        calls.append((ex.record["prob_id"], path))
        return SimpleNamespace(
            compile_ok=True, oracle_ok=path == ex.gold, cases_passed=int(path == ex.gold), cases_total=1
        )

    monkeypatch.setattr(bench, "check", check)
    scores = [TypedDraft().rank(e.puzzle) for e in examples]
    rows, _ = bench.sweep(examples, {"test": scores}, scores, None)
    assert len(calls) == len(set(calls))
    assert len(rows) == 19 and sum(r["attempts"] for r in rows) > len(calls)
    for row in rows:
        assert row["solved"] == row["exact"]
        assert len(examples) <= row["attempts"] <= len(examples) * row["budget"]


def test_inference_loads_unchanged_trajectory_flags(bench):
    from sweep_rigtrain_rl import flags

    assert flags(
        {
            "exclude_families": "",
            "grad_accum": 1,
            "rigtrain": True,
            "no_grad_ckpt": False,
            "eval_draft_tokens": None,
        }
    ) == ["--exclude-families", "", "--grad-accum", "1", "--rigtrain"]
