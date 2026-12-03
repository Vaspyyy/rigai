"""HuggingFace `transformers` LogitsProcessor & StoppingCriteria wrapping RigAI's compiler-derived Constrained Decoding v2.

Enables exact `opcode_type_ssa` constrained rollouts inside PyTorch / HF `model.generate()`
for on-policy Constrained-Policy Dr. GRPO RLVR, with zero full-sequence re-decoding per step
and GPU-cached index masks.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Sequence

from rigai.constrained_decode import (
    ConstrainedMode,
    RigConstrainedDecoder,
    VocabConstraintIndex,
)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_GPT2_UNICODE_TO_BYTE: dict[str, int] = {v: k for k, v in _gpt2_bytes_to_unicode().items()}


def _fast_decode_byte_bpe_token(tok_str: str) -> str | None:
    """Fast pure-Python decode of a single GPT-2/Qwen2 byte-level BPE token."""
    buf = bytearray()
    u2b = _GPT2_UNICODE_TO_BYTE
    for ch in tok_str:
        b = u2b.get(ch)
        if b is None:
            return None
        buf.append(b)
    try:
        return buf.decode("utf-8")
    except UnicodeDecodeError:
        return None


def build_vocab_index_from_hf_tokenizer(hf_tok: Any) -> VocabConstraintIndex:
    """Build a `VocabConstraintIndex` directly from a HuggingFace `PreTrainedTokenizerBase` (~0.1s for 152k vocab)."""
    cached = getattr(hf_tok, "_rig_constraint_index", None)
    if isinstance(cached, VocabConstraintIndex):
        return cached

    vocab: dict[str, int] = hf_tok.get_vocab()
    special_ids: set[int] = set(int(i) for i in getattr(hf_tok, "all_special_ids", ()) or ())
    eos_id = getattr(hf_tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0])
    elif eos_id is None:
        eos_id = int(vocab.get("<|im_end|>", vocab.get("<|endoftext|>", 0)))
    else:
        eos_id = int(eos_id)

    id_to_text: dict[int, str] = {}
    for tok_str, raw_tid in vocab.items():
        tid = int(raw_tid)
        if tid in special_ids:
            continue
        piece = _fast_decode_byte_bpe_token(tok_str)
        if piece is None:
            # Fallback for non-byte-level special/added tokens
            piece = hf_tok.decode([tid], skip_special_tokens=True)
        if piece:
            id_to_text[tid] = piece

    idx = VocabConstraintIndex(id_to_text, eos_token_id=eos_id)
    try:
        setattr(hf_tok, "_rig_constraint_index", idx)
    except Exception:
        pass
    return idx


class RigConstrainedLogitsProcessor:
    """Batched HuggingFace `LogitsProcessor` enforcing `RigConstrainedDecoder` per sequence.

    Optionally records each step's exact `frozenset[int] | None` mask in `self.step_masks[b]`
    so Constrained-Policy Dr. GRPO can compute exact masked log-probabilities during backward
    without re-parsing prefixes.
    """

    def __init__(
        self,
        vocab: VocabConstraintIndex,
        headers: Sequence[str],
        *,
        prompt_len: int,
        mode: ConstrainedMode = "opcode_type_ssa",
        record_masks: bool = False,
        stop_on_fence_close: bool = True,
        tensor_cache_max: int = 2048,
    ) -> None:
        self.vocab = vocab
        self.mode: ConstrainedMode = mode
        self.prompt_len = int(prompt_len)
        self.record_masks = bool(record_masks)
        self.stop_on_fence_close = bool(stop_on_fence_close)
        self._batch_size = len(headers)
        self._decoders: list[RigConstrainedDecoder] = [
            RigConstrainedDecoder(vocab, hdr, mode=mode) for hdr in headers
        ]
        self._texts: list[str] = ["" for _ in headers]
        self._done: list[bool] = [False for _ in headers]
        self._processed_gen_steps: int = 0
        self.step_masks: list[list[frozenset[int] | None]] = [[] for _ in headers]
        self._id_to_text = vocab.id_to_text
        self._eos_id = vocab.eos_token_id
        self._eos_only: frozenset[int] = frozenset({self._eos_id})
        self._tensor_cache_max = int(tensor_cache_max)
        self._tensor_cache: OrderedDict[tuple[str, frozenset[int]], Any] = OrderedDict()

    @property
    def all_done(self) -> bool:
        return all(self._done)

    @property
    def texts(self) -> list[str]:
        return list(self._texts)

    def _get_index_tensor(self, allowed: frozenset[int], device: Any, torch_mod: Any) -> Any:
        dev_key = str(device)
        key = (dev_key, allowed)
        hit = self._tensor_cache.get(key)
        if hit is not None:
            self._tensor_cache.move_to_end(key)
            return hit
        t = torch_mod.tensor(sorted(allowed), dtype=torch_mod.long, device=device)
        self._tensor_cache[key] = t
        if len(self._tensor_cache) > self._tensor_cache_max:
            self._tensor_cache.popitem(last=False)
        return t

    def _is_fence_closed(self, txt: str) -> bool:
        idx = txt.find("```")
        if idx == -1:
            return False
        nl = txt.find("\n", idx)
        if nl == -1:
            return False
        return "```" in txt[nl + 1 :]

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        bsz = input_ids.shape[0]
        if bsz != self._batch_size:
            raise ValueError(f"Batch size mismatch: expected {self._batch_size}, got {bsz}")

        cur_gen = int(input_ids.shape[1]) - self.prompt_len
        if cur_gen > self._processed_gen_steps:
            # Append newly emitted tokens (normally exactly 1 step)
            for pos in range(self.prompt_len + self._processed_gen_steps, int(input_ids.shape[1])):
                col = input_ids[:, pos].tolist()
                for b, tid in enumerate(col):
                    if self._done[b]:
                        continue
                    itid = int(tid)
                    if itid == self._eos_id:
                        self._done[b] = True
                        continue
                    piece = self._id_to_text.get(itid, "")
                    if piece:
                        self._texts[b] += piece
                        if self.stop_on_fence_close and self._is_fence_closed(self._texts[b]):
                            self._done[b] = True
            self._processed_gen_steps = cur_gen

        if self.mode == "none" and not self.stop_on_fence_close:
            if self.record_masks:
                for b in range(bsz):
                    self.step_masks[b].append(None)
            return scores

        vocab_dim = int(scores.shape[-1])
        neg_inf = float("-inf")
        for b in range(bsz):
            if self._done[b]:
                allowed: frozenset[int] | None = self._eos_only
            elif self.mode != "none":
                allowed = self._decoders[b].allowed_tokens(self._texts[b])
            else:
                allowed = None

            if self.record_masks:
                self.step_masks[b].append(allowed)

            if allowed is not None and allowed:
                idx_t = self._get_index_tensor(allowed, scores.device, torch)
                if vocab_dim < int(idx_t[-1].item()) + 1:
                    idx_t = idx_t[idx_t < vocab_dim]
                if idx_t.numel() > 0:
                    keep = scores[b].index_select(0, idx_t).clone()
                    scores[b].fill_(neg_inf)
                    scores[b].index_copy_(0, idx_t, keep)
        return scores


class FenceCloseStoppingCriteria:
    """Stop HF `model.generate()` early once every sequence in the batch emitted EOS or closed its ``` fence."""

    def __init__(self, processor: RigConstrainedLogitsProcessor) -> None:
        self.processor = processor

    def __call__(self, input_ids: Any, scores: Any = None, **kwargs: Any) -> bool:
        return self.processor.all_done
