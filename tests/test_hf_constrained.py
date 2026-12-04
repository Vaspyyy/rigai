"""Tests for HuggingFace `RigConstrainedLogitsProcessor` and `build_vocab_index_from_hf_tokenizer`."""

from __future__ import annotations

from rigai.constrained_decode import VocabConstraintIndex
from rigai.hf_constrained import (
    FenceCloseStoppingCriteria,
    RigConstrainedLogitsProcessor,
    _fast_decode_byte_bpe_token,
    build_vocab_index_from_hf_tokenizer,
)


class _FakeHFTok:
    def __init__(self, vocab: dict[str, int], eos_id: int = 0) -> None:
        self._vocab = vocab
        self.eos_token_id = eos_id
        self.all_special_ids = [eos_id]
        self._inv = {v: k for k, v in vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(
            self._inv.get(i, "")
            for i in ids
            if not (skip_special_tokens and i in self.all_special_ids)
        )


def test_fast_decode_byte_bpe_handles_spaces_and_newlines() -> None:
    # GPT-2 byte BPE uses Ġ (U+0120) for space and Ċ (U+010A) for newline
    assert _fast_decode_byte_bpe_token("Ġadd.f32") == " add.f32"
    assert _fast_decode_byte_bpe_token("Ċ") == "\n"
    assert _fast_decode_byte_bpe_token("entry:") == "entry:"


def test_build_vocab_index_from_fake_hf_tokenizer() -> None:
    tok = _FakeHFTok(
        {
            "<|im_end|>": 0,
            "```": 1,
            "rig": 2,
            "Ċ": 3,
            "Ġ": 4,
            "ĠĠ": 5,
            "entry:": 6,
            "ret": 7,
            "%": 8,
            "group_shared": 9,
        },
        eos_id=0,
    )
    vidx = build_vocab_index_from_hf_tokenizer(tok)
    assert isinstance(vidx, VocabConstraintIndex)
    assert vidx.eos_token_id == 0
    assert vidx.id_to_text[3] == "\n"
    assert vidx.id_to_text[5] == "  "
    assert 0 not in vidx.id_to_text


def test_logits_processor_masks_invalid_ops_records_masks_and_stops_on_fence() -> None:
    # Pure-stdlib test when torch isn't installed in core .venv; runs real torch path if available.
    import pytest

    torch = pytest.importorskip("torch")

    tok = _FakeHFTok(
        {
            "<|im_end|>": 0,
            "```": 1,
            "rig": 2,
            "Ċ": 3,
            "Ġ": 4,
            "ĠĠ": 5,
            "entry:": 6,
            "ret": 7,
            "%": 8,
            "group_shared": 9,
            "x": 10,
            ":": 11,
        },
        eos_id=0,
    )
    vidx = build_vocab_index_from_hf_tokenizer(tok)
    hdr = "fn f(%x: i64) -> void"
    proc = RigConstrainedLogitsProcessor(
        vidx, [hdr], prompt_len=2, mode="opcode_type_ssa", record_masks=True
    )
    stopper = FenceCloseStoppingCriteria(proc)

    # Simulate prompt + "```rig\nentry:\n  "
    seq = [99, 99, 1, 2, 3, 6, 3, 5]
    input_ids = torch.tensor([seq], dtype=torch.long)
    scores = torch.zeros((1, 12), dtype=torch.float32)
    out = proc(input_ids, scores)
    assert out[0, 7].item() == 0.0  # `ret` allowed
    assert out[0, 8].item() == 0.0  # `%` allowed
    assert out[0, 9].item() == float("-inf")  # `group_shared` blocked!
    assert len(proc.step_masks[0]) == 1 and proc.step_masks[0][0] is not None
    assert not stopper(input_ids)

    # Emit "ret\n```" -> fence closes -> next step forces EOS only and stopper fires!
    seq2 = seq + [7, 3, 1]
    input_ids2 = torch.tensor([seq2], dtype=torch.long)
    out2 = proc(input_ids2, torch.zeros((1, 12), dtype=torch.float32))
    assert proc.all_done
    assert stopper(input_ids2)
    assert out2[0, 0].item() == 0.0
    assert out2[0, 7].item() == float("-inf")


# ---------------------------------------------------------------------------
# Batched multi-prompt rollouts (P prompts x G samples, different prompt lengths)
# ---------------------------------------------------------------------------

import sys
from pathlib import Path

from rigai.constrained_decode import RigConstrainedDecoder
from rigai.hf_constrained import (
    generate_constrained_rollouts,
    left_pad_prompt_batch,
    split_batched_generation,
)

_ROOT = Path(__file__).resolve().parents[1]

# Byte-level BPE spellings (Ġ = space, Ċ = newline). Ids 0/1 are EOS/PAD (PAD != EOS on purpose,
# like Qwen2's <|im_end|> vs <|endoftext|>).
_RIG_TOY_VOCAB: dict[str, int] = {
    "<|im_end|>": 0,
    "<|endoftext|>": 1,
    "```rigĊ": 2,
    "```": 3,
    "Ċ": 4,
    "ĠĠ": 5,
    "Ġ": 6,
    "entry:": 7,
    "entry": 8,
    ":": 9,
    "ret": 10,
    "Ġ%": 11,
    "%": 12,
    "x": 13,
    "y": 14,
    "n": 15,
    "s": 16,
    "Ġ=": 17,
    "Ġadd.i64": 18,
    "Ġsub.i64": 19,
    "Ġmul.i64": 20,
    ",": 21,
    "Ġ%x": 22,
    "Ġ%y": 23,
    "Ġ%n": 24,
    "Ġ0:i64": 25,
    "Ġ1:i64": 26,
    ":Ġi64": 27,
    "Ġi64": 28,
    "group_shared": 29,
    "foo": 30,
    "{": 31,
    "}": 32,
    "Ġret": 33,
    "%s": 34,
    "%x": 35,
    "Ġ%s": 36,
    "add.i64": 37,
    "i64": 38,
    "Ġ:": 39,
}
_TOY_HEADERS = ("fn f(%x: i64, %y: i64) -> i64", "fn g(%n: i64) -> i64")


def test_left_pad_and_split_keep_rows_aligned_without_torch() -> None:
    ids, att, width = left_pad_prompt_batch([[5, 6], [7, 8, 9, 10], [11]], pad_id=1)
    assert width == 4
    assert ids == [[1, 1, 5, 6], [7, 8, 9, 10], [1, 1, 1, 11]]
    assert att == [[0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 0, 1]]

    m_a, m_b, m_c = frozenset({3}), frozenset({4, 0}), frozenset({0})
    gen = [
        ids[0] + [3, 4, 0, 1, 1],  # natural EOS, then HF pad fill
        ids[1] + [3, 3, 3, 3, 3],  # ran out of the shared budget: no EOS
        ids[2] + [3, 3, 0, 1, 1],  # processor forced EOS at its own budget (2 tokens)
    ]
    masks = [[m_a, m_b, m_c, m_c, m_c], [None] * 5, [m_a, m_a, m_c, m_c, m_c]]
    out = split_batched_generation(
        gen,
        prompt_len=width,
        eos_id=0,
        pad_id=1,
        step_masks=masks,
        budget_truncated=[False, False, True],
        row_max_new_tokens=[5, 5, 2],
    )
    assert out[0] == ([3, 4, 0], [m_a, m_b, m_c])
    assert out[1] == ([3, 3, 3, 3, 3], [None] * 5)
    assert out[2] == ([3, 3], [m_a, m_a])  # forced EOS dropped => same as max_new_tokens=2


def _toy_tiny_qwen2(vocab_size: int):
    torch = __import__("torch")
    transformers = __import__("transformers")
    torch.manual_seed(1234)
    cfg = transformers.Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=1,
    )
    model = transformers.Qwen2ForCausalLM(cfg)
    model.eval()
    return model


class _ForceFirstToken:
    """Test-only processor: force the fence-open token at generation step 0 (random model)."""

    def __init__(self, start_len: int, token_id: int) -> None:
        self.start_len = start_len
        self.token_id = token_id

    def __call__(self, input_ids, scores):
        if int(input_ids.shape[1]) == self.start_len:
            keep = scores[:, self.token_id].clone()
            scores.fill_(float("-inf"))
            scores[:, self.token_id] = keep
        return scores


class _LogitsSpy:
    """Wrap a HF model so the masked-logprob helper's forward exposes `.logits.grad`."""

    def __init__(self, model) -> None:
        self.model = model
        self.config = model.config
        self.last_logits = None

    def __call__(self, **kw):
        out = self.model(**kw)
        out.logits.retain_grad()
        self.last_logits = out.logits
        return out


def _replay_expected_masks(vidx, header: str, comp: list[int]) -> list[frozenset[int] | None]:
    """Independently recompute, token by token, the mask the processor should have applied."""
    dec = RigConstrainedDecoder(vidx, header, mode="opcode_type_ssa")
    text, done = "", False
    eos_only = frozenset({vidx.eos_token_id})
    expected: list[frozenset[int] | None] = []
    for tid in comp:
        expected.append(eos_only if done else dec.allowed_tokens(text))
        if tid == vidx.eos_token_id:
            done = True
            continue
        text += vidx.id_to_text.get(tid, "")
        i = text.find("```")
        if i != -1:
            nl = text.find("\n", i)
            if nl != -1 and "```" in text[nl + 1 :]:
                done = True
    return expected


def test_batched_multi_prompt_rollout_masks_align_and_illegal_grad_is_exactly_zero() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    if str(_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(_ROOT / "scripts"))
    from colab_rlvr_v71_kernel import sequence_token_logprobs

    tok = _FakeHFTok(_RIG_TOY_VOCAB, eos_id=0)
    tok.all_special_ids = [0, 1]
    vidx = build_vocab_index_from_hf_tokenizer(tok)
    V = len(_RIG_TOY_VOCAB)
    model = _toy_tiny_qwen2(V)

    # P=2 prompts with DIFFERENT lengths (5 vs 11 tokens), G=2 samples each => 4 rows, interleaved
    # exactly like the trainer flattens (prompt-major).
    prompt_a = [30, 31, 32, 30, 4]
    prompt_b = [31, 30, 32, 4, 30, 31, 32, 30, 31, 32, 4]
    G = 2
    prompts = [prompt_a] * G + [prompt_b] * G
    headers = [_TOY_HEADERS[0]] * G + [_TOY_HEADERS[1]] * G
    width = max(len(p) for p in prompts)

    torch.manual_seed(7)
    rows = generate_constrained_rollouts(
        model,
        prompts,
        headers=headers,
        vocab=vidx,
        eos_id=0,
        pad_id=1,
        max_new_tokens=24,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        record_masks=True,
        extra_logits_processors=[_ForceFirstToken(width, 2)],
        keep_step_logits=True,
    )
    assert len(rows) == 4
    n_checked_masked_steps = 0
    for r_idx, (row, hdr, p) in enumerate(zip(rows, headers, prompts)):
        # Unpadded prompt ids come back unchanged (no left-pad waste in backward).
        assert row.prompt_ids == p
        assert row.step_masks is not None and len(row.step_masks) == len(row.comp_ids)
        assert row.comp_ids[0] == 2  # forced fence-open

        # (1) Exact mask alignment: recorded mask k == independently replayed mask for token k,
        #     and every sampled token is legal under the mask applied at its step.
        expected = _replay_expected_masks(vidx, hdr, row.comp_ids)
        assert row.step_masks == expected, f"row {r_idx}: recorded masks drifted from replay"
        for k, (tid, m) in enumerate(zip(row.comp_ids, row.step_masks)):
            if m is not None:
                assert m, f"row {r_idx} step {k}: empty mask"
                assert tid in m, f"row {r_idx} step {k}: illegal token {tid} sampled"

        # (2) Exact positional alignment of left padding: the batched step logits equal the logits
        #     of the UNPADDED prompt+completion forward at the same completion position.
        full = torch.tensor([p + row.comp_ids], dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(input_ids=full).logits[0]
        c_len = len(row.comp_ids)
        unpadded = ref_logits[len(p) - 1 : len(p) - 1 + c_len]
        assert row.step_logits.shape == unpadded.shape
        # HF hands the processors the same tensor it returns as `logits`, and the processors mask
        # in place (-inf), so compare the entries they left untouched (always incl. the sampled id).
        kept = torch.isfinite(row.step_logits)
        assert bool(kept.gather(1, torch.tensor(row.comp_ids).unsqueeze(1)).all())
        assert int(kept.sum()) >= 2 * c_len
        assert torch.allclose(
            row.step_logits[kept].float(), unpadded[kept].float(), atol=1e-4, rtol=1e-4
        ), f"row {r_idx}: padded vs unpadded logits differ (left-pad misalignment)"

        # (3) Constrained-policy PG gradient: d(sum masked logprob)/d(logit of an illegal token)
        #     is EXACTLY zero at every masked step, while raw logprobs do leak onto them.
        model.zero_grad(set_to_none=True)
        spy = _LogitsSpy(model)
        lp_raw, lp_masked = sequence_token_logprobs(
            spy, full, len(p), c_len, step_masks=row.step_masks
        )
        lp_masked.sum().backward()
        g = spy.last_logits.grad[0]  # [c_len + 1, V]; row k <-> completion token k
        logits_k = spy.last_logits.detach()[0]
        for k, m in enumerate(row.step_masks):
            if m is None or len(m) >= V:
                continue
            illegal = torch.tensor([t for t in range(V) if t not in m], dtype=torch.long)
            assert torch.count_nonzero(g[k, illegal]).item() == 0, f"row {r_idx} step {k}: illegal grad leak"
            legal = torch.tensor(sorted(m), dtype=torch.long)
            want = torch.log_softmax(logits_k[k, legal].float(), dim=0)[sorted(m).index(row.comp_ids[k])]
            assert torch.allclose(lp_masked[0, k], want, atol=1e-5)
            if len(m) > 1:
                assert torch.count_nonzero(g[k, legal]).item() > 0
            n_checked_masked_steps += 1

        spy_raw = _LogitsSpy(model)
        lp_raw2, _ = sequence_token_logprobs(spy_raw, full, len(p), c_len, step_masks=None)
        lp_raw2.sum().backward()
        g_raw = spy_raw.last_logits.grad[0]
        masked_steps = [k for k, m in enumerate(row.step_masks) if m is not None and len(m) < V]
        if masked_steps:
            k0 = masked_steps[0]
            illegal0 = [t for t in range(V) if t not in row.step_masks[k0]]
            assert torch.count_nonzero(g_raw[k0, illegal0]).item() > 0  # contrast: raw policy leaks

    # Real constrained work happened (not just EOS-only steps).
    assert n_checked_masked_steps >= 8


def test_batched_rollout_per_row_modes_and_budgets() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    tok = _FakeHFTok(_RIG_TOY_VOCAB, eos_id=0)
    tok.all_special_ids = [0, 1]
    vidx = build_vocab_index_from_hf_tokenizer(tok)
    model = _toy_tiny_qwen2(len(_RIG_TOY_VOCAB))
    prompts = [[30, 31, 4], [30, 31, 4], [31, 30, 32, 4, 30, 31, 4], [31, 30, 32, 4, 30, 31, 4]]
    headers = [_TOY_HEADERS[0], _TOY_HEADERS[0], _TOY_HEADERS[1], _TOY_HEADERS[1]]
    width = max(len(p) for p in prompts)
    torch.manual_seed(11)
    rows = generate_constrained_rollouts(
        model,
        prompts,
        headers=headers,
        vocab=vidx,
        eos_id=0,
        pad_id=1,
        row_modes=["opcode_type_ssa", "opcode_type_ssa", "none", "none"],
        row_max_new_tokens=[16, 16, 3, 3],
        do_sample=True,
        record_masks=True,
        extra_logits_processors=[_ForceFirstToken(width, 2)],
        max_rows_per_generate=3,  # exercise chunking across a prompt boundary
    )
    for row in rows[2:]:
        assert len(row.comp_ids) <= 3
        if row.budget_truncated:
            assert len(row.comp_ids) == 3 and 0 not in row.comp_ids
        # Unconstrained rows never get a grammar mask before they finish.
        assert all(m is None for m, t in zip(row.step_masks, row.comp_ids) if t != 0)
    for row, hdr in zip(rows[:2], headers[:2]):
        assert len(row.comp_ids) <= 16 + 1
        assert row.step_masks == _replay_expected_masks(vidx, hdr, row.comp_ids)
