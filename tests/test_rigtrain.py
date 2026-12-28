"""Numerical and behavioral controls for RigTrain. All tests run on CPU."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

from rigai.constrained_decode import RigConstrainedDecoder, VocabConstraintIndex
from rigai.hf_constrained import generate_constrained_rollouts


@pytest.fixture(scope="module")
def torch():
    # Keep test collection usable in the torch-free verifier environment.
    lib = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    return lib


def tiny():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(100)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=1,
        pad_token_id=0,
        bos_token_id=2,
        attn_implementation="sdpa",
        tie_word_embeddings=False,
    )
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False
    )
    m = get_peft_model(Qwen2ForCausalLM(config), lora)
    m.add_adapter("sft_ref", lora)
    m.set_adapter("default")
    return m


def gradients(m):
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def test_streamed_sft(torch):
    from rigai.rigtrain.loss import sft_batch

    m = tiny().train()
    batch = [([2, 4, 16, 5, 6, 8], 2), ([2, 5, 7, 11], 3)]
    y = torch.tensor([[-100, -100, 16, 5, 6, 8], [-100, -100, -100, 11, -100, -100]])
    manual = m(input_ids=torch.tensor([batch[0][0], batch[1][0] + [0, 0]]), labels=y, use_cache=False).loss
    (manual / 3).backward()
    expected = gradients(m)
    m.zero_grad()
    loss, n = sft_batch(m, batch, 0, accumulation=3, chunk=2)
    assert n == 5
    torch.testing.assert_close(loss, manual)
    torch.testing.assert_close(gradients(m), expected, atol=1e-6, rtol=2e-5)


def test_group_matches_scalar_loss_and_kl(torch, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_v73_multiturn_rlvr import TurnRollout, _backward_prompt_group

    from rigai.rigtrain.grammar import MaskBank

    m = tiny()
    m.enable_input_require_grads()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    args = SimpleNamespace(
        beta_kl=0.07, clip_eps=0.2, max_new_tokens=8, max_turns=2, group_size=3, backward_tokens=20
    )
    trajs = []
    for i, ids in enumerate(([3, 5], [2, 6, 5, 9], [44, 42, 3])):
        masks = [frozenset({ids[0], 4}), frozenset(range(59)), frozenset({7})]
        trajs.append([TurnRollout(1, torch.tensor([[2, 5, 9]]), list(ids), masks, "c1", i / 3, False, i > 0)])
    for i in (0, 2):
        trajs[i].append(
            TurnRollout(2, torch.tensor([[2, 4, 5, 7, 3]]), [6, 9], None, "c2", i / 5, False, True)
        )

    def run(bank):
        m.zero_grad()
        kls = []
        active = _backward_prompt_group(
            m, trajs, args=args, n_groups_total=2, mask_cache=OrderedDict(), step_kls=kls, bank=bank
        )
        assert active == 1
        assert all("sft_ref" not in name for name in gradients(m))
        return sorted(kls), gradients(m)

    kls, grad = run(None)
    actual_kls, actual = run(MaskBank(64, "cpu"))
    assert actual_kls == pytest.approx(kls, abs=1e-6)
    assert grad and any(t.abs().sum() for t in grad.values())
    torch.testing.assert_close(actual, grad, atol=2e-7, rtol=2e-5)


def test_eviction_and_illegal_target(torch):
    from rigai.rigtrain.grammar import MaskBank
    from rigai.rigtrain.loss import logprobs

    bank = MaskBank(8, "cpu", slots=2)
    a, b, c = map(frozenset, ([1, 2], [6], [3, 4]))
    bank.lookup([a, b])
    x = torch.randn(2, 8, requires_grad=True)
    raw, pg = logprobs(x, torch.tensor([2, 0]), [a, c], bank)
    bank.lookup([b, None])
    torch.testing.assert_close(pg[1], raw[1])
    torch.testing.assert_close(pg[0], x[0, 1:3].log_softmax(0)[1])
    pg.sum().backward()
    assert x.grad[0, 3:].eq(0).all()


@pytest.mark.usefixtures("torch")
def test_incremental_grammar_rewind_and_bpe_boundaries():
    from rigai.rigtrain.grammar import IncrementalDecoder, IndexedVocabulary

    texts = list("abcdefghijklmnopqrstuvwxyz_0123456789\n %:,.()=") + [
        "entry:",
        " add",
        "i64 ",
        " %x:",
        "x:",
        "add.i64 ",
        "):",
        "\nloop(",
        "\n  %x:",
        " :",
    ]
    v = VocabConstraintIndex(dict(enumerate(texts, 2)), 1)
    hdr = "fn f(%a: i64) -> i64"
    orig = RigConstrainedDecoder(v, hdr)
    fast = IncrementalDecoder(IndexedVocabulary(v), hdr)
    for text in (
        "entry:\n  %x: i64 = add.i64 %a, 1:i64\n  br loop(%x)\nloop(%y: i64):\n  ret %y",
        "```rig\nentry:\n  %z: i64 = sub.i64 %a, 1:i64\n  ret %z\n```",
    ):
        for i in range(len(text) + 1):
            assert fast.allowed_tokens(text[:i]) == orig.allowed_tokens(text[:i])


def test_decode_reuses_storage_without_stale_kv(torch):
    from rigai.rigtrain.decode import RolloutEngine

    m = tiny().eval()
    v = VocabConstraintIndex({i: "x" for i in range(2, 64)}, 1)
    v.id_to_text[4] = "```rig\n"
    engine = RolloutEngine(m, v)
    kw = {"pad_id": 0, "eos_id": 1, "temperature": 0.8, "top_p": 0.9, "record_masks": True}
    for prompts, budgets, sample in [
        ([[2, 3], [2, 3], [2, 8, 4]], [6, 3, 5], False),
        ([[2, 8, 5, 7]], [9], False),
        ([[2], [2, 9]], [4, 5], True),
    ]:
        headers = ["fn f() -> void"] * len(prompts)
        modes = ["opcode_type_ssa"] + ["none"] * (len(prompts) - 1)
        torch.manual_seed(63)
        baseline = generate_constrained_rollouts(
            m,
            prompts,
            headers=headers,
            vocab=v,
            row_modes=modes,
            row_max_new_tokens=budgets,
            do_sample=sample,
            **kw,
        )
        torch.manual_seed(63)
        fast = engine.generate(prompts, headers, modes, budgets, do_sample=sample, **kw)
        assert baseline == fast


def test_lookup_draft_commits_only_verified_tokens(torch):
    from rigai.rigtrain.decode import RolloutEngine

    m = tiny().eval()
    v = VocabConstraintIndex({i: "x" for i in range(2, 64)}, 1)
    args = {
        "pad_id": 0,
        "eos_id": 1,
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 1.0,
        "record_masks": True,
    }
    prompts = [[3, 5, 6, 3, 5, 6], [3, 4], [3, 4]]
    headers = ["fn f() -> void"] * 3
    modes = ["none", "opcode_type_ssa", "none"]
    m.generation_config.repetition_penalty = 1.1
    draft = RolloutEngine(m, v, block=4)
    baseline = RolloutEngine(m, v)
    for count in (3, 2, 3):
        data = (prompts[:count], headers[:count], modes[:count], [22, 16, 8][:count])
        expected = baseline.generate(*data, **args)
        assert draft.generate(*data, **args) == expected
        # The second forward can propose from the earlier answer.
        before = draft.blocks
        assert draft.generate(*data, **args) == expected
        assert draft.blocks - before < max(len(x.comp_ids) for x in expected) - 1
        with torch.no_grad():
            m.lm_head.weight.normal_()


def test_templates_rebind_ssa_and_reject_val(tmp_path):
    from rigai.rigtrain.templates import RigTemplates

    body = "entry:\n  %row: ptr = elem_ptr.f32 %x, %i\n  %value: f32 = load.f32 %row\n  ret %value"
    templates = RigTemplates([body], None)
    score, tail = templates.continuation("entry:\n  %dst: ptr = elem_ptr.f32 %src, %index\n", 24)
    assert score > 10
    assert "load.f32 %dst" in tail and "%row" not in tail
    path = tmp_path / "examples.jsonl"
    path.write_text('{"split": "val"}\n')
    with pytest.raises(ValueError, match="training split"):
        RigTemplates.load(path, None)


@pytest.mark.usefixtures("torch")
def test_discarded_block_cannot_pollute_grammar():
    from rigai.rigtrain.grammar import IndexedVocabulary, Processor

    vocab = IndexedVocabulary(
        VocabConstraintIndex(
            {
                2: "```rig\nentry:\n",
                3: "  %bad: i64 = add.i64 %x, 1:i64\n",
                4: "  %good: i64 = add.i64 %x, 1:i64\n",
                5: "  ret %",
                6: "bad",
                7: "good",
                8: "\n```",
                9: "x",
                10: "ret",
                11: "  ",
            },
            1,
        )
    )
    header = "fn f(%x: i64) -> i64"
    proc = Processor(vocab, [header], prompt_len=0, record_masks=True)
    proc.advance([2])
    proc.preview([3, 5, 6, 8])
    assert not proc.all_done and proc.step_masks == [[]]
    assert proc.texts == [vocab.id_to_text[2]]
    proc.advance([4])
    proc.advance([5])
    expected = RigConstrainedDecoder(vocab, header).allowed_tokens(proc.texts[0])
    assert proc.next_masks() == [expected]
    assert 7 in expected and 6 not in expected


def test_separate_eval_blocks_leave_training_path_unchanged(torch):
    from rigai.rigtrain.decode import RolloutEngine

    m = tiny().eval()
    v = VocabConstraintIndex({i: "x" for i in range(2, 64)}, 1)
    engine = RolloutEngine(m, v, block=1, eval_block=16)
    prompts = [[3, 5, 9], [3, 9]]
    data = (prompts, ["fn f() -> void"] * 2, ["none", "none"], [15, 6])
    kw = {"pad_id": 0, "eos_id": 1, "temperature": 0.9, "top_p": 0.95, "record_masks": True}
    engine.generate(*data, do_sample=False, **kw)
    torch.manual_seed(173)
    actual = engine.generate(*data, do_sample=True, **kw)
    torch.manual_seed(173)
    assert actual == RolloutEngine(m, v).generate(*data, do_sample=True, **kw)
    assert engine.draft_stats["sample"]["blocks"] == 0
    assert engine.draft_stats["greedy"]["blocks"] > 0


def test_comparison_catches_missing_work_and_zero_updates(tmp_path, monkeypatch):
    import json
    from shutil import copytree

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from bench_rigtrain import compare

    copytree(Path(__file__).resolve().parents[1] / "results/rigtrain/t4", tmp_path, dirs_exist_ok=True)
    measured = compare(tmp_path)
    assert not measured["work_mismatches"] and "process_ratio" not in measured
    assert measured["ref"]["completion_tokens"] == measured["fast"]["completion_tokens"] == 8348
    path = tmp_path / "rl-fast/v73_rlvr_metrics.json"
    metrics = json.loads(path.read_text())
    assert not measured["matched_trajectories"]  # counts alone in archived logs
    metrics["steps"][0]["trajectory_sha256"] = "a" * 64
    path.write_text(json.dumps(metrics))
    assert compare(tmp_path)["work_mismatches"] == ["trajectories"]
    del metrics["steps"][0]["trajectory_sha256"]
    for step in metrics["steps"]:
        step["active_groups"] = 0
    metrics["steps"][0]["completion_tokens"] -= 1
    path.write_text(json.dumps(metrics))
    assert compare(tmp_path)["work_mismatches"] == ["work", "no optimizer signal"]


def test_forced_draft_is_transactional(torch):
    from rigai.rigtrain.grammar import IndexedVocabulary, Processor

    vocab = IndexedVocabulary(VocabConstraintIndex({2: "x", 3: "y"}, 1))
    proc = Processor(
        vocab, ["fn f() -> void"], prompt_len=0, row_modes=["none"], row_max_new_tokens=[1], record_masks=True
    )
    tokens, masks = proc.propose([2, 3, 2])
    assert tokens == [2, 1, 1]
    assert masks == [None, frozenset({1}), frozenset({1}), frozenset({1})]
    assert proc.texts == [""] and proc.step_masks == [[]]
    assert not proc.all_done and proc.budget_truncated == [False]


def test_parallel_sampling_keeps_only_the_accepted_prefix(torch, monkeypatch):
    from rigai.rigtrain.decode import RolloutEngine

    torch.manual_seed(843)
    m = tiny().eval()
    v = VocabConstraintIndex({i: "x" for i in range(2, 64)}, 1)
    m.generation_config.repetition_penalty = 1.1
    # Argmax gives a deterministic coupling, even when rejections discard draws.
    monkeypatch.setattr(torch, "multinomial", lambda probs, n: probs.argmax(-1, keepdim=True))
    args = ([[4, 5, 6, 4, 5, 6], [9, 10]], ["fn f() -> void"] * 2, ["none", "opcode_type_ssa"], [12, 7])
    options = {
        "pad_id": 0,
        "eos_id": 1,
        "do_sample": True,
        "record_masks": True,
        "top_p": 0.93,
        "temperature": 0.9,
    }
    ref = RolloutEngine(m, v, block=4)
    fast = RolloutEngine(m, v, block=4, parallel_drafts=True, compiler_drafts=True)
    assert fast.generate(*args, **options) == ref.generate(*args, **options)
    assert fast.draft_stats["sample"]["checked"] > 0
