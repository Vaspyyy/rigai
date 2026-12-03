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
