"""Small, optional reasoning head on top of frozen Rig token states.

The six slots predict a filter, a map and up to four passes. A second
attention pass can condition each slot on an explicit sequence of effects.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .induction import VOCABS
from .reasoning import EFFECTS


def split_slots(scores, vocabs=VOCABS):
    return tuple(scores[:, i, : len(v)] for i, v in enumerate(vocabs))


def objective(scores, labels, vocabs=VOCABS):
    return sum(F.cross_entropy(s, labels[:, i]) for i, s in enumerate(split_slots(scores, vocabs)))


class Read(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True, dropout=0.05)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, slots, tokens, padding):
        x = slots + self.attend(slots, tokens, tokens, key_padding_mask=padding, need_weights=False)[0]
        return self.norm(x + self.ff(x))


class Refine(nn.Module):
    """The control has identical capacity and computation, with unsupervised symbols."""

    def __init__(self, width):
        super().__init__()
        self.properties = nn.Linear(width, max(map(len, EFFECTS)))
        self.symbol = nn.Linear(max(map(len, EFFECTS)), width, bias=False)
        self.mix = nn.MultiheadAttention(width, 4, batch_first=True)
        self.read = Read(width)
        self.emit = nn.Linear(width, max(map(len, VOCABS)))
        self.register_buffer(
            "invalid", torch.arange(max(map(len, EFFECTS))) >= torch.tensor(list(map(len, EFFECTS)))[:, None]
        )

    def forward(self, slots, tokens, padding):
        scores = self.properties(slots).masked_fill(self.invalid, -torch.inf)
        soft = scores.softmax(-1)
        hard = torch.zeros_like(soft).scatter_(-1, scores.argmax(-1, keepdim=True), 1)
        # Straight-through discrete tokens, free-running even during fitting.
        q = slots + self.symbol(hard + (soft - soft.detach()))
        q = q + self.mix(q, q, q, need_weights=False)[0]
        return self.emit(self.read(q, tokens, padding)), scores


class Planner(nn.Module):
    def __init__(self, features, width=128):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, width), nn.LayerNorm(width))
        self.slots = nn.Parameter(torch.randn(len(VOCABS), width))
        self.read = Read(width)
        self.fast = nn.Linear(width, max(map(len, VOCABS)))
        self.control = Refine(width)
        self.plan = Refine(width)

    def begin(self, states, padding):
        tokens = self.project(states.float())
        slots = self.read(self.slots.expand(len(tokens), -1, -1), tokens, padding)
        return self.fast(slots), (slots, tokens, padding)


def encode(model, tokenizer, prompts):
    """Expose word-level context. Use the same frozen layer at fit and inference."""
    batch = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
    if batch.input_ids.shape[1] > 256:
        raise ValueError("Stream contract exceeds 256 tokens")
    output = model(**batch, use_cache=False, output_hidden_states=True)
    return output.hidden_states[len(output.hidden_states) // 2], ~batch.attention_mask.bool()


def unpack(scores):
    return tuple(s.cpu().tolist() for s in split_slots(scores))


def load_backbone(base, adapters):
    import peft
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(base, padding_side="right")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    )
    for path in adapters:
        model = peft.PeftModel.from_pretrained(model, str(path)).merge_and_unload()
    return model.requires_grad_(False).eval().model, tok


def load_head(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    head = Planner(checkpoint["features"]).to(device)
    head.load_state_dict(checkpoint["params"])
    return head.eval()


def single(scores):
    return [s[: len(v)] for s, v in zip(scores[0].tolist(), VOCABS, strict=True)]


def decode(ids):
    return tuple(v[n] for n, v in zip(ids, EFFECTS, strict=True))


@torch.inference_mode()
def solve(model, tokenizer, head, prompt, ask, rigc, *, branch="plan", **options):
    """Live inference. A successful shortcut never runs the reasoning head."""
    from .reasoning import reason

    if branch not in ("fast", "plan", "control"):
        raise ValueError("Invalid decoder")
    fast, context = head.begin(*encode(model, tokenizer, [prompt]))

    def refine():
        output, properties = getattr(head, branch)(*context)
        symbols = decode(properties[0].argmax(-1).tolist()) if branch == "plan" else ()
        return single(output), symbols

    return reason(single(fast), None if branch == "fast" else refine, ask, rigc, **options)


@torch.inference_mode()
def predict_plan(model, tokenizer, head, prompt, *, direct=False):
    fast, context = head.begin(*encode(model, tokenizer, [prompt]))
    if direct:
        return single(fast), ()
    output, properties = head.plan(*context)
    return single(output), decode(properties[0].argmax(-1).tolist())
