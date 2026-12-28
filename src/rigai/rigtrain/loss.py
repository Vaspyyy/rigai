"""Completion-only projection with bounded logit memory for SFT and Dr. GRPO."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .grammar import MaskBank


def _amp(model):
    if model.device.type == "cuda":
        return torch.autocast(
            "cuda", dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        )
    return nullcontext()


def _projector(model):
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    if lm.config.model_type != "qwen2" or any(p.requires_grad for p in lm.lm_head.parameters()):
        raise ValueError("RigTrain requires Qwen2 LoRA with a frozen lm_head")
    return lm


def _states(lm, ids, attention, rows, cols):
    # Right padding is invisible to every selected position under causal attention.
    # Avoid a dense 4-D attention mask. Each example occupies a separate sequence.
    out = lm.model(input_ids=ids, attention_mask=attention, use_cache=False)
    return out.last_hidden_state[rows, cols]


def logprobs(logits, targets, masks, bank: MaskBank):
    """Match the scalar trainer's raw fallback for missing or out-of-mask targets."""
    scores = logits.float()
    raw = -F.cross_entropy(scores, targets, reduction="none")
    if not any(masks):
        return raw, raw
    legal = bank.rows.index_select(0, bank.lookup(masks))
    valid = legal.gather(1, targets[:, None])
    # Never differentiate a row with an all -inf normalization.
    restricted = scores.masked_fill(~legal & valid, -torch.inf)
    return raw, -F.cross_entropy(restricted, targets, reduction="none")


def _stream(hidden, head, chunk, objective):
    """Backprop one chunk at a time through the frozen head, then once through the body.

    Keep only dL/dhidden between chunks. This avoids retaining all FP32 scores
    and softmax activations or recomputing the output projection in backward.
    """
    grad = torch.empty_like(hidden) if torch.is_grad_enabled() else None
    loss = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, len(hidden), chunk):
        sl = slice(start, start + chunk)
        x = hidden[sl].detach().requires_grad_(grad is not None)
        part = objective(sl, head(x))
        loss += part.detach()
        if grad is not None:
            grad[sl] = torch.autograd.grad(part, x)[0]
    if grad is not None:
        hidden.backward(grad)
    return loss


def sft_batch(model, batch, pad_id, *, accumulation=1, chunk=256):
    """Compute mean assistant CE and, in grad mode, accumulate its scaled gradient."""
    lm = _projector(model)
    width = max(len(ids) for ids, _ in batch)
    padded, rows, cols = [], [], []
    for row, (ids, prompt) in enumerate(batch):
        if not 0 < prompt < len(ids):
            raise ValueError("Each example needs both a prompt and a completion")
        padded.append(ids + [pad_id] * (width - len(ids)))
        rows.extend([row] * (len(ids) - prompt))
        cols.extend(range(prompt - 1, len(ids) - 1))
    ids = torch.tensor(padded, device=model.device)
    r, c = torch.tensor([rows, cols], device=model.device)
    targets = ids[r, c + 1]

    def objective(sl, logits):
        return F.cross_entropy(logits.float(), targets[sl], reduction="sum") / (len(rows) * accumulation)

    with _amp(model):
        h = _states(lm, ids, None, r, c)
        return _stream(h, lm.lm_head, chunk, objective) * accumulation, len(rows)


def batches(weighted, max_tokens):
    """Greedy length buckets. A single oversized trajectory always runs intact."""

    def length(pair):
        t = pair[0]
        return t.prompt_ids.size(1) + len(t.comp_ids)

    result = []
    for pair in sorted(weighted, key=length):
        if result and (len(result) + 1) * length(pair) > max_tokens:
            yield result
            result = []
        result.append(pair)
    if result:
        yield result


def backward_batch(model, weighted, args, denominator, bank, chunk=256):
    """Right-pad independent trajectories. Preserve per-turn advantages and raw KL."""
    lm = _projector(model)
    lengths = [len(t.comp_ids) for t, _ in weighted]
    width = max(t.prompt_ids.size(1) + len(t.comp_ids) for t, _ in weighted)
    ids = torch.zeros(len(weighted), width, dtype=torch.long, device=model.device)
    rows, cols, masks, advantages, targets = [], [], [], [], []
    for row, (t, adv) in enumerate(weighted):
        p = t.prompt_ids.size(1)
        n = len(t.comp_ids)
        ids[row, :p].copy_(t.prompt_ids[0])
        targets.extend(t.comp_ids)
        rows.extend([row] * n)
        cols.extend(range(p - 1, p + n - 1))
        m = (t.step_masks or [])[:n]
        masks.extend(m + [None] * (n - len(m)))
        advantages.extend([adv] * n)
    targets = torch.tensor(targets, device=model.device)
    r, c = torch.tensor([rows, cols], device=model.device)
    ids[r, c + 1] = targets
    adv = torch.tensor(advantages, device=model.device)
    with torch.no_grad(), _amp(model):
        model.eval()
        model.set_adapter("sft_ref")
        ref = _states(lm, ids, None, r, c)
        ref_lp = torch.cat(
            [
                -F.cross_entropy(lm.lm_head(x).float(), y, reduction="none")
                for x, y in zip(ref.split(chunk), targets.split(chunk))
            ]
        )
        del ref
    model.train()
    model.set_adapter("default")
    kls = []

    def objective(sl, logits):
        raw, constrained = logprobs(logits, targets[sl], masks[sl], bank)
        # One on-policy epoch: ratio is one in value, with the original PG derivative.
        ratio = (constrained - constrained.detach()).clamp(-10, 10).exp()
        clipped = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps)
        pg = torch.minimum(ratio * adv[sl], clipped * adv[sl])
        log_ratio = (ref_lp[sl] - raw).clamp(-10, 10)
        kl = torch.expm1(log_ratio) - log_ratio
        kls.append(kl.detach())
        return (args.beta_kl * kl - pg).sum() / denominator

    with _amp(model):
        hidden = _states(lm, ids, None, r, c)
        _stream(hidden, lm.lm_head, chunk, objective)
    return torch.stack([x.mean() for x in torch.cat(kls).split(lengths)])
