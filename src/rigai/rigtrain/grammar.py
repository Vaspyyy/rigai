"""Incremental CFG analysis and bounded, reusable Rig grammar masks."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from copy import copy
from functools import lru_cache

import numpy as np
import torch

from rigai.constrained_decode import (
    RigConstrainedDecoder,
    VocabConstraintIndex,
    _append_lines,
)
from rigai.hf_constrained import RigConstrainedLogitsProcessor

Mask = frozenset[int] | None


class IndexedVocabulary(VocabConstraintIndex):
    """Reuse the tokenizer index, including its canonical delimiter semantics."""

    def __init__(self, source: VocabConstraintIndex):
        # The source's token tables are immutable after construction.
        self.__dict__.update(vars(source))
        self._keyword_cache = {}
        self._exact = defaultdict(list)
        self._terminated = defaultdict(list)
        # Index just the delimiters the Rig grammar uses. Keep all duplicate BPE ids.
        for tid, text in self.id_to_text.items():
            if not text:
                continue
            self._exact[text].append(tid)
            for i, char in enumerate(text):
                if char in " \n,()=" and (not text[i:].strip() or "\n" not in text[i:-1]):
                    self._terminated[text[: i + 1]].append(tid)
        self._extend = lru_cache(maxsize=64)(self._with_delimiters)
        self.subtract = lru_cache(maxsize=32)(frozenset.difference)

    def match_keyword_continuations(
        self, cache_tag, prefix, valid_words, *, delims, allow_leading_space=False, extra_chars_if_empty=""
    ):
        if extra_chars_if_empty or set(delims) - set(" \n,()=") or any(c in delims for c in prefix):
            return super().match_keyword_continuations(
                cache_tag,
                prefix,
                valid_words,
                delims=delims,
                allow_leading_space=allow_leading_space,
                extra_chars_if_empty=extra_chars_if_empty,
            )
        key = (cache_tag, prefix)
        if key in self._keyword_cache:
            return self._keyword_cache[key]
        leading = allow_leading_space and not prefix
        ids = set(self._exact.get(" ", ())) if leading else set()
        for word in valid_words:
            if not word.startswith(prefix):
                continue
            suffix = word[len(prefix) :]
            for space in ("", " ") if leading else ("",):
                for i in range(1, len(suffix) + 1):
                    ids.update(self._exact.get(space + suffix[:i], ()))
                for d in delims:
                    ids.update(self._terminated.get(space + suffix + d, ()))
        self._keyword_cache[key] = frozenset(ids)
        return self._keyword_cache[key]

    def _with_delimiters(self, ids, delims):
        return ids.union(*(self.delim_only.get(d, ()) for d in delims))

    def match_ssa_var_continuations(self, cur_var_prefix, allowed_vars, *, delims=" ,\n)"):
        # Completing an SSA name admits tens of thousands of tokens beginning with
        # whitespace. Intern by the small continuation set, independent of the name.
        ids = super().match_ssa_var_continuations(cur_var_prefix, allowed_vars, delims="")
        return self._extend(ids, delims) if cur_var_prefix in allowed_vars else ids


class IncrementalDecoder(RigConstrainedDecoder):
    def _context(self, completed):
        prev = self._cached_completed
        if prev is None or self._cached_ctx is None or not completed.startswith(prev):
            return super()._context(completed)
        if prev != completed:
            _append_lines(self._cached_ctx, completed[len(prev) :], self.header_params)
            self._cached_completed = completed
        return self._cached_ctx

    def _exclude(self, allowed, blocked):
        if blocked and allowed is not None:
            return self.vocab.subtract(allowed, frozenset(blocked))
        return super()._exclude(allowed, blocked)


class Processor(RigConstrainedLogitsProcessor):
    decoder_type = IncrementalDecoder

    def preview(self, proposal):
        """Mask for each tentative prefix without committing a single token."""
        return self.propose(proposal, force=False)[1]

    def propose(self, proposal, *, force=True):
        """Substitute compiler-forced tokens before the target verifies the block."""
        branch = copy(self)
        branch._texts = self._texts.copy()
        branch._done = self._done.copy()
        branch.budget_truncated = self.budget_truncated.copy()
        branch.record_masks = False
        # The decoder context cache can rewind on a prefix mismatch. Only the
        # processor owns the committed text, stop flags and policy mask history.
        masks = [branch.next_masks()[0]]
        tokens = []
        for tid in proposal:
            legal = masks[-1]
            if force and legal and len(legal) == 1:
                tid = next(iter(legal))
            tokens.append(tid)
            branch.advance([tid])
            masks.append(branch.next_masks()[0])
        return tokens, masks


class MaskBank:
    """Dense bool rows on device. One row id per token instead of a Python kernel per token.

    Slot 0 means unmasked. A lookup protects all rows in that request from eviction.
    Returned indices are valid until the next lookup, in stream order.
    """

    def __init__(self, vocab_size, device, slots=512):
        self.rows = torch.empty((slots + 1, vocab_size), device=device, dtype=torch.bool)
        self.rows[0].fill_(True)
        self.cache = OrderedDict()
        self.slots = slots

    def lookup(self, masks: list[Mask]) -> torch.Tensor:
        if len(masks) > self.slots:
            raise ValueError("MaskBank request exceeds capacity")
        unique = dict.fromkeys(m for m in masks if m)
        for mask in unique:
            if mask in self.cache:
                self.cache.move_to_end(mask)
        missing = [m for m in unique if m not in self.cache]
        if missing:
            dirty = []
            values = np.zeros((len(missing), self.rows.shape[1]), dtype=np.bool_)
            for row, mask in zip(values, missing):
                slot = len(self.cache) + 1
                if len(self.cache) == self.slots:
                    _, slot = self.cache.popitem(last=False)
                self.cache[mask] = slot
                dirty.append(slot)
                ids = np.fromiter(mask, dtype=np.int64, count=len(mask))
                row[ids[(ids >= 0) & (ids < len(row))]] = True
                if not row.any():  # same empty-index fallback as the HF processor
                    row.fill(True)
            device = self.rows.device
            self.rows.index_copy_(0, torch.tensor(dirty, device=device), torch.from_numpy(values).to(device))
        return torch.tensor(
            [self.cache[m] if m else 0 for m in masks], dtype=torch.long, device=self.rows.device
        )
