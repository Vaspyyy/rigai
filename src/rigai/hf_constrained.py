"""HuggingFace `transformers` LogitsProcessor & StoppingCriteria wrapping RigAI's compiler-derived Constrained Decoding v2.

Enables exact `opcode_type_ssa` constrained rollouts inside PyTorch / HF `model.generate()`
for on-policy Constrained-Policy Dr. GRPO RLVR, with zero full-sequence re-decoding per step
and GPU-cached index masks.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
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

    Batched multi-prompt rollouts:
    - `prompt_len` is the (left-padded) prompt width shared by every row, so generated token
      `k` of row `b` always sits at column `prompt_len + k` and `step_masks[b][k]` is the mask
      that was applied when choosing it, independent of each row's own unpadded prompt length.
    - `row_modes` lets rows of one `generate()` call use different modes (e.g. constrained
      full-body rows next to unconstrained ```rigpatch``` rows); `None` means `mode` for all.
    - `row_max_new_tokens` gives each row its own completion budget: once row `b` has emitted
      that many tokens it is forced to EOS and flagged in `budget_truncated[b]`, so callers can
      cut the forced EOS and reproduce exactly the old per-call `max_new_tokens` truncation.
    """

    decoder_type = RigConstrainedDecoder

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
        row_modes: Sequence[ConstrainedMode] | None = None,
        row_max_new_tokens: Sequence[int] | None = None,
    ) -> None:
        self.vocab = vocab
        self.mode: ConstrainedMode = mode
        self.prompt_len = int(prompt_len)
        self.record_masks = bool(record_masks)
        self.stop_on_fence_close = bool(stop_on_fence_close)
        self._batch_size = len(headers)
        if row_modes is not None and len(row_modes) != self._batch_size:
            raise ValueError(f"row_modes has {len(row_modes)} entries for {self._batch_size} rows")
        if row_max_new_tokens is not None and len(row_max_new_tokens) != self._batch_size:
            raise ValueError(
                f"row_max_new_tokens has {len(row_max_new_tokens)} entries for {self._batch_size} rows"
            )
        self.row_modes: list[ConstrainedMode] = (
            list(row_modes) if row_modes is not None else [mode] * self._batch_size
        )
        self.row_max_new_tokens: list[int] | None = (
            [int(x) for x in row_max_new_tokens] if row_max_new_tokens is not None else None
        )
        self._decoders: list[RigConstrainedDecoder | None] = [
            (self.decoder_type(vocab, hdr, mode=rm) if rm != "none" else None)
            for hdr, rm in zip(headers, self.row_modes)
        ]
        self._all_unconstrained = all(rm == "none" for rm in self.row_modes)
        self._texts: list[str] = ["" for _ in headers]
        self._done: list[bool] = [False for _ in headers]
        self.budget_truncated: list[bool] = [False for _ in headers]
        self._processed_gen_steps: int = 0
        self.step_masks: list[list[frozenset[int] | None]] = [[] for _ in headers]
        self._id_to_text = vocab.id_to_text
        self._eos_id = vocab.eos_token_id
        self._eos_only: frozenset[int] = frozenset({self._eos_id})
        self._tensor_cache_max = int(tensor_cache_max)
        self._tensor_cache: OrderedDict[tuple[str, int, frozenset[int]], tuple[bool, Any]] = OrderedDict()
        self._vocab_range_cache: dict[int, frozenset[int]] = {}

    @property
    def all_done(self) -> bool:
        return all(self._done)

    @property
    def texts(self) -> list[str]:
        return list(self._texts)

    def _get_mask_tensor(
        self, allowed: frozenset[int], vocab_dim: int, device: Any, torch_mod: Any
    ) -> tuple[bool, Any]:
        """Return `(is_complement, idx_tensor)` using tiny blocked indices for large exclusion masks."""
        dev_key = str(device)
        key = (dev_key, vocab_dim, allowed)
        hit = self._tensor_cache.get(key)
        if hit is not None:
            self._tensor_cache.move_to_end(key)
            return hit
        if len(allowed) > vocab_dim // 2:
            full = self._vocab_range_cache.get(vocab_dim)
            if full is None:
                full = frozenset(range(vocab_dim))
                self._vocab_range_cache[vocab_dim] = full
            entry = (True, torch_mod.tensor(sorted(full - allowed), dtype=torch_mod.long, device=device))
        else:
            valid = sorted(tid for tid in allowed if 0 <= tid < vocab_dim)
            entry = (False, torch_mod.tensor(valid, dtype=torch_mod.long, device=device))
        self._tensor_cache[key] = entry
        if len(self._tensor_cache) > self._tensor_cache_max:
            self._tensor_cache.popitem(last=False)
        return entry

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

        for pos in range(self.prompt_len + self._processed_gen_steps, int(input_ids.shape[1])):
            self.advance(input_ids[:, pos].tolist())
        masks = self.next_masks()
        vocab_dim = int(scores.shape[-1])
        neg_inf = float("-inf")
        for b, allowed in enumerate(masks):
            if allowed is not None and allowed:
                is_comp, idx_t = self._get_mask_tensor(allowed, vocab_dim, scores.device, torch)
                if is_comp:
                    if 0 < idx_t.numel() < vocab_dim:
                        scores[b].index_fill_(0, idx_t, neg_inf)
                elif idx_t.numel() > 0:
                    keep = scores[b].index_select(0, idx_t).clone()
                    scores[b].fill_(neg_inf)
                    scores[b].index_copy_(0, idx_t, keep)
        return scores

    def advance(self, col: Sequence[int]) -> None:
        """Consume one sampled column, already on the host."""
        self._processed_gen_steps += 1
        for b, tid in enumerate(col):
            if self._done[b]:
                continue
            if int(tid) == self._eos_id:
                self._done[b] = True
                continue
            piece = self._id_to_text.get(int(tid), "")
            if piece:
                self._texts[b] += piece
                if self.stop_on_fence_close and self._is_fence_closed(self._texts[b]):
                    self._done[b] = True

    def next_masks(self) -> list[frozenset[int] | None]:
        cur_gen = self._processed_gen_steps

        # Per-row completion budget: row `b` already emitted `cur_gen` tokens.
        if self.row_max_new_tokens is not None:
            for b in range(self._batch_size):
                if not self._done[b] and cur_gen >= self.row_max_new_tokens[b]:
                    self._done[b] = True
                    self.budget_truncated[b] = True

        if self._all_unconstrained and not self.stop_on_fence_close and self.row_max_new_tokens is None:
            if self.record_masks:
                for history in self.step_masks:
                    history.append(None)
            return [None] * self._batch_size

        masks = []
        for b, dec in enumerate(self._decoders):
            if self._done[b]:
                allowed: frozenset[int] | None = self._eos_only
            elif dec is not None:
                allowed = dec.allowed_tokens(self._texts[b])
            else:
                allowed = None

            if self.record_masks:
                self.step_masks[b].append(allowed)
            masks.append(allowed)
        return masks


class FenceCloseStoppingCriteria:
    """Stop HF `model.generate()` early once every sequence in the batch emitted EOS or closed its ``` fence."""

    def __init__(self, processor: RigConstrainedLogitsProcessor) -> None:
        self.processor = processor

    def __call__(self, input_ids: Any, scores: Any = None, **kwargs: Any) -> bool:
        return self.processor.all_done


# ---------------------------------------------------------------------------
# Batched multi-prompt rollouts (P prompts x G samples in ONE left-padded generate())
# ---------------------------------------------------------------------------


@dataclass
class BatchedRolloutRow:
    """One row of a batched rollout, split back out of the padded `generate()` output.

    `prompt_ids` is the row's own UNPADDED prompt (exactly the ids that were left-padded into
    the batch), so a later per-row backward over `prompt_ids + comp_ids` sees the same tokens
    at the same relative positions as generation did. `step_masks[k]` is the mask applied when
    `comp_ids[k]` was chosen (`None` = unconstrained step).
    """

    prompt_ids: list[int]
    comp_ids: list[int]
    step_masks: list[frozenset[int] | None] | None
    budget_truncated: bool = False
    step_logits: Any | None = None  # [len(comp_ids), V] raw logits when `keep_step_logits=True`


def left_pad_prompt_batch(
    prompt_ids: Sequence[Sequence[int]], pad_id: int
) -> tuple[list[list[int]], list[list[int]], int]:
    """Left-pad token-id lists to a common width.

    Returns `(input_ids, attention_mask, padded_len)`. Left padding keeps the last prompt token
    of every row in the same column, so generated token `k` of every row lands at column
    `padded_len + k`; that is the invariant `RigConstrainedLogitsProcessor.prompt_len` relies on.
    """
    if not prompt_ids:
        raise ValueError("empty prompt batch")
    width = max(len(p) for p in prompt_ids)
    if width == 0:
        raise ValueError("every prompt is empty")
    ids: list[list[int]] = []
    mask: list[list[int]] = []
    for p in prompt_ids:
        if not p:
            raise ValueError("empty prompt in batch")
        pad = width - len(p)
        ids.append([int(pad_id)] * pad + [int(t) for t in p])
        mask.append([0] * pad + [1] * len(p))
    return ids, mask, width


def split_batched_generation(
    gen_rows: Sequence[Sequence[int]],
    *,
    prompt_len: int,
    eos_id: int,
    pad_id: int,
    step_masks: Sequence[Sequence[frozenset[int] | None]] | None = None,
    budget_truncated: Sequence[bool] | None = None,
    row_max_new_tokens: Sequence[int] | None = None,
) -> list[tuple[list[int], list[frozenset[int] | None] | None]]:
    """Split padded `generate()` rows into `(comp_ids, step_masks)` per row.

    A completion ends at its first EOS (kept) or at the first PAD when PAD != EOS (dropped;
    HF fills finished rows with PAD). Rows the processor force-stopped at their own budget are
    cut to exactly `row_max_new_tokens[b]` tokens, i.e. the forced EOS is dropped, matching an
    un-batched `generate(max_new_tokens=budget)` that simply runs out of tokens.
    """
    out: list[tuple[list[int], list[frozenset[int] | None] | None]] = []
    for b, row in enumerate(gen_rows):
        comp: list[int] = []
        for tid in list(row)[prompt_len:]:
            itid = int(tid)
            if itid == pad_id and itid != eos_id:
                break
            comp.append(itid)
            if itid == eos_id:
                break
        if budget_truncated is not None and row_max_new_tokens is not None and budget_truncated[b]:
            comp = comp[: int(row_max_new_tokens[b])]
        if not comp:
            comp = [int(eos_id)]
        masks: list[frozenset[int] | None] | None = None
        if step_masks is not None:
            rec = list(step_masks[b])
            masks = rec[: len(comp)]
            if len(masks) < len(comp):  # defensive: never mis-align, pad with "unconstrained"
                masks = masks + [None] * (len(comp) - len(masks))
        out.append((comp, masks))
    return out


def generate_constrained_rollouts(
    model: Any,
    prompt_ids: Sequence[Sequence[int]],
    *,
    headers: Sequence[str],
    vocab: VocabConstraintIndex | None,
    eos_id: int,
    pad_id: int,
    mode: ConstrainedMode = "opcode_type_ssa",
    row_modes: Sequence[ConstrainedMode] | None = None,
    row_max_new_tokens: Sequence[int] | None = None,
    max_new_tokens: int = 512,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    record_masks: bool = False,
    stop_on_fence_close: bool = True,
    extra_logits_processors: Sequence[Any] = (),
    keep_step_logits: bool = False,
    max_rows_per_generate: int = 0,
) -> list[BatchedRolloutRow]:
    """Generate completions for many prompts at once and split them back per row.

    `prompt_ids` holds each row's unpadded prompt ids (P prompts x G samples flattened in any
    order); rows are left-padded here (no dependence on the tokenizer's `padding_side`), run
    through ONE `model.generate()` call (or chunks of `max_rows_per_generate` rows), and
    returned in input order. Each row may have its own header, constrained mode and token
    budget. With `vocab=None` generation is plain (no masks, no fence stop, shared budget).
    """
    import torch

    n = len(prompt_ids)
    if len(headers) != n:
        raise ValueError(f"{len(headers)} headers for {n} prompts")
    modes = list(row_modes) if row_modes is not None else None
    budgets = [int(x) for x in row_max_new_tokens] if row_max_new_tokens is not None else [int(max_new_tokens)] * n
    if len(budgets) != n or (modes is not None and len(modes) != n):
        raise ValueError("row_modes / row_max_new_tokens must have one entry per prompt")

    chunk = n if max_rows_per_generate <= 0 else max(1, int(max_rows_per_generate))
    try:
        device = model.device
    except AttributeError:
        device = next(model.parameters()).device

    from transformers import LogitsProcessorList, StoppingCriteriaList

    rows: list[BatchedRolloutRow] = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sub_prompts = [list(map(int, p)) for p in prompt_ids[s:e]]
        sub_budgets = budgets[s:e]
        ids, att, p_len = left_pad_prompt_batch(sub_prompts, pad_id)
        input_ids = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask = torch.tensor(att, dtype=torch.long, device=device)
        uniform_budget = len(set(sub_budgets)) == 1
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=max(sub_budgets),
            do_sample=do_sample,
            eos_token_id=int(eos_id),
            pad_token_id=int(pad_id),
            use_cache=True,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        if keep_step_logits:
            gen_kwargs["return_dict_in_generate"] = True
            gen_kwargs["output_logits"] = True

        procs: list[Any] = list(extra_logits_processors)
        proc: RigConstrainedLogitsProcessor | None = None
        if vocab is not None:
            proc = RigConstrainedLogitsProcessor(
                vocab,
                list(headers[s:e]),
                prompt_len=p_len,
                mode=mode,
                record_masks=record_masks,
                stop_on_fence_close=stop_on_fence_close,
                row_modes=(modes[s:e] if modes is not None else None),
                row_max_new_tokens=(None if uniform_budget else sub_budgets),
            )
            procs.append(proc)
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([FenceCloseStoppingCriteria(proc)])
        if procs:
            gen_kwargs["logits_processor"] = LogitsProcessorList(procs)

        with torch.no_grad():
            out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        seqs = out.sequences if keep_step_logits else out
        split = split_batched_generation(
            seqs.tolist(),
            prompt_len=p_len,
            eos_id=int(eos_id),
            pad_id=int(pad_id),
            step_masks=(proc.step_masks if (proc is not None and record_masks) else None),
            budget_truncated=(proc.budget_truncated if proc is not None else None),
            row_max_new_tokens=sub_budgets,
        )
        step_logits_all = None
        if keep_step_logits:
            step_logits_all = torch.stack([lg.detach() for lg in out.logits], dim=1)  # [B, T, V]
        for j, (comp, masks) in enumerate(split):
            rows.append(
                BatchedRolloutRow(
                    prompt_ids=sub_prompts[j],
                    comp_ids=comp,
                    step_masks=masks,
                    budget_truncated=bool(proc.budget_truncated[j]) if proc is not None else False,
                    step_logits=(step_logits_all[j, : len(comp)] if step_logits_all is not None else None),
                )
            )
    return rows
