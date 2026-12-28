"""Prompt lookup proposals. Only the target model chooses actual output tokens."""

from __future__ import annotations

import torch

from rigai.hf_constrained import BatchedRolloutRow

from .grammar import Processor


class Lookup:
    """Most recent continuation of a matching suffix, scoped to one row."""

    def __init__(self, prompt, prior):
        self.ids = []
        self.end = {}
        self.extend(prior)
        # A previous greedy answer is proposal data only, never attention context.
        self.extend(prompt)
        self.prior = prior
        self.start = len(self.ids)

    def extend(self, tokens):
        for token in tokens:
            for n in (3, 5, 8):
                if len(self.ids) >= n:
                    self.end[tuple(self.ids[-n:])] = len(self.ids)
            self.ids.append(token)

    def guess(self, count, fallback, templates=None, text=""):
        used = len(self.ids) - self.start
        if used < len(self.prior) and self.ids[self.start :] == self.prior[:used]:
            guess = self.prior[used : used + count]
            return guess + [fallback] * (count - len(guess))
        guess = []
        score = 0
        for n in (8, 5, 3):
            if len(self.ids) >= n:
                pos = self.end.get(tuple(self.ids[-n:]))
                if pos is not None:
                    guess = self.ids[pos : pos + count]
                    score = n
                    break
        if templates is not None and score < 8:
            strength, template = templates.guess(text, count)
            if strength > score:
                guess = template
        return guess + [fallback] * (count - len(guess))


def _parallel(engine, scores, states, guesses, histories, processors, masks, sample):
    """Check all tentative positions in one GPU operation per processor and one host read."""
    n, block, vocab = scores.shape
    if masks is None:
        masks = [m for state, guess in zip(states, guesses) for m in state.preview(guess)]
    slots = engine.bank.lookup(masks)
    selected = scores.reshape(n * block, vocab)
    selected.masked_fill_(~engine.bank.rows.index_select(0, slots), -torch.inf)
    if processors:
        # Row j has seen only the first j guesses. Duplicate a prefix id as
        # filler so the repetition penalty sees exactly the right token set.
        draft = histories.new_tensor(guesses)[:, None, :]
        cols = torch.arange(block, device=scores.device)
        past = torch.where(cols[:-1] < cols[:, None], draft, histories[:, None, :1])
        ids = torch.cat((histories[:, None, :].expand(-1, block, -1), past), dim=-1)
        selected = processors(ids.flatten(0, 1), selected)
    # Every row samples independently. Rejected suffixes consume random numbers
    # but never contribute to a trajectory or its policy gradient.
    ids = torch.multinomial(selected.softmax(-1), 1) if sample else selected.argmax(-1)
    return ids.view(n, block).tolist(), masks


def verify_blocks(
    engine, scores, prefix, prompts, headers, modes, budgets, pad_id, eos_id, sample, record, processors
):
    """Advance rows independently. Discard every prediction after the first mismatch.

    A deterministic proposal is accepted iff it equals a sample from the real
    target distribution. The first mismatch is itself a valid target sample.
    Never apply a grammar step or emit a token based on a rejected prefix.
    """
    from transformers import RepetitionPenaltyLogitsProcessor
    from transformers.generation.logits_process import (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    supported = (
        RepetitionPenaltyLogitsProcessor,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )
    if any(not isinstance(p, supported) for p in processors):
        raise ValueError("Unsupported generation processors for draft decoding. Set --draft-tokens 1.")
    k = engine.buffer.block
    stats = engine.draft_stats["sample" if sample else "greedy"]
    n, width = prefix.shape
    out = [[] for _ in prompts]
    states = [
        Processor(engine.vocab, [h], prompt_len=width, row_modes=[mode], record_masks=record)
        for h, mode in zip(headers, modes)
    ]
    prior = engine.previous
    lookups = [Lookup(p, prior.get(tuple(p), ()) if not sample else ()) for p in prompts]
    seq = prefix.new_empty((n, width + max(budgets)))
    seq[:, :width] = prefix
    # Inactive history suffixes repeat an existing id. HF's repetition penalty
    # is presence-based. No extra token may be introduced by padding.
    seq[:, width:] = prefix[:, :1]
    finished = set()
    guesses = [[] for _ in prompts]
    scores = scores[:, None, :]
    proposed_masks = None
    while True:
        live = [i for i in range(n) if i not in finished]
        parallel = (not sample or engine.parallel_drafts) and n * scores.size(1) <= min(
            256, engine.bank.slots
        )
        if parallel:
            predictions, preview = _parallel(
                engine, scores, states, guesses, seq, processors, proposed_masks, sample
            )
            committed = []
        for j in range(scores.size(1)):
            if not live:
                break
            if parallel:
                chosen = [predictions[i][j] for i in live]
                for i, tid in zip(live, chosen):
                    committed.append((i, width + len(out[i]), tid))
                    if record:
                        states[i].step_masks[0].append(preview[i * scores.size(1) + j])
            else:
                masks = [states[i].next_masks()[0] for i in live]
                slots = engine.bank.lookup(masks)
                rows = torch.tensor(live, device=scores.device)
                selected = scores[:, j].index_select(0, rows)
                # Grammar masks commute with repetition penalty (only sets -inf).
                selected.masked_fill_(~engine.bank.rows.index_select(0, slots), -torch.inf)
                logits = processors(seq.index_select(0, rows), selected)
                ids = torch.multinomial(logits.softmax(-1), 1).flatten() if sample else logits.argmax(-1)
                cols = torch.tensor([width + len(out[i]) for i in live], device=seq.device)
                seq[rows, cols] = ids
                chosen = ids.tolist()
            continuing = []
            for i, tid in zip(live, chosen):
                out[i].append(tid)
                stats["tokens"] += 1
                if j < len(guesses[i]):
                    stats["checked"] += 1
                    stats["accepted"] += int(guesses[i][j] == tid)
                lookups[i].extend([tid])
                states[i].advance([tid])
                if tid == eos_id or len(out[i]) == budgets[i]:
                    finished.add(i)
                elif j < len(guesses[i]) and guesses[i][j] == tid:
                    continuing.append(i)
            live = continuing
        if len(finished) == n:
            break
        if parallel:
            rows, cols, ids = torch.tensor(committed, device=seq.device).T
            seq[rows, cols] = ids
        guesses = [
            lookup.guess(k - 1, eos_id, engine.templates if modes[i] != "none" else None, states[i].texts[0])
            if i not in finished
            else [eos_id] * (k - 1)
            for i, lookup in enumerate(lookups)
        ]
        if engine.compiler_drafts:
            proposed_masks = []
            for i, guess in enumerate(guesses):
                tokens, masks = states[i].propose(guess)
                if i not in finished:
                    changes = sum(t != g for t, g in zip(tokens, guess))
                    stats["compiler_changes"] = stats.get("compiler_changes", 0) + changes
                guesses[i] = tokens
                proposed_masks.extend(masks)
        stats["blocks"] += 1
        stats["row_blocks"] += n - len(finished)
        tokens = [[ids[-1], *guess] for ids, guess in zip(out, guesses)]
        starts = [width + len(ids) - 1 for ids in out]
        scores = engine.buffer.block_step(tokens, starts)
        engine.blocks += 1
    result = []
    for i, (p, ids) in enumerate(zip(prompts, out)):
        if not sample:
            prior[tuple(p)] = ids.copy()
            if len(prior) > 64:
                prior.pop(next(iter(prior)))
        cut = len(ids) < max(budgets) and len(ids) == budgets[i] and not states[i].all_done
        if pad_id != eos_id and pad_id in ids:
            ids = ids[: ids.index(pad_id)] or [eos_id]
        masks = states[i].step_masks[0][: len(ids)] if record else None
        result.append(BatchedRolloutRow(p, ids, masks, cut))
    return result
