"""Small parallel instruction heads over a frozen Qwen2 backbone."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .operations import ACTIONS, OPCODES, visible


def encode(tokenizer, puzzle):
    """Keep token boundaries at line ends. All sites share one causal prefill."""
    parts = tokenizer(
        [puzzle.contract + "\n", *(line + "\n" for line in puzzle.lines)], add_special_tokens=False
    )["input_ids"]
    positions, tokens = {}, parts[0].copy()
    for i, ids in enumerate(parts[1:]):
        tokens.extend(ids)
        positions[i] = len(tokens) - 1
    return tokens, positions


@torch.no_grad()
def extract(backbone, tokenizer, puzzles, batch_tokens=4096):
    """A local readout and a shared end-of-program readout give access to later uses."""
    data = [encode(tokenizer, p) for p in puzzles]
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]), reverse=True)
    result = [None] * len(data)
    start = 0
    while start < len(order):
        width = len(data[order[start]][0])
        batch = order[start : start + max(1, batch_tokens // width)]
        start += len(batch)
        padded, positions = [], []
        for i in batch:
            tokens, offsets = data[i]
            sites = list(puzzles[i].holes) + [s for s, _ in visible(puzzles[i])]
            positions.append([offsets[s.line] for s in sites] + [len(tokens) - 1])
            padded.append(tokens + [0] * (width - len(tokens)))
        ids = torch.tensor(padded, device=backbone.device)
        # Right padding cannot affect earlier positions under causal attention.
        states = backbone(input_ids=ids, use_cache=False).last_hidden_state
        for i, row, pos in zip(batch, states, positions):
            h = row[pos].float()
            result[i] = F.normalize(torch.cat((h[:-1], h[-1:].expand_as(h[:-1])), dim=1))
        del row, states
    return result


class OpPolicy(nn.Module):
    """Joint operation or independent opcode and operand-order logits."""

    def __init__(self, features, joint):
        super().__init__()
        self.joint = joint
        self.net = nn.Sequential(
            nn.LayerNorm(features, elementwise_affine=False),
            nn.Linear(features, 128),
            nn.GELU(),
            nn.Linear(128, len(ACTIONS) if joint else len(OPCODES) + 2),
        )
        self.register_buffer("op", torch.tensor([OPCODES.index(a.rstrip("~")) for a in ACTIONS]))
        self.register_buffer("order", torch.tensor([int(a.endswith("~")) for a in ACTIONS]))

    def forward(self, x):
        z = self.net(x)
        if self.joint:
            return z
        return z[:, self.op] + z[:, len(OPCODES) + self.order]

    def loss(self, x, labels):
        z = self.net(x)
        if self.joint:
            return F.cross_entropy(z, labels)
        return F.cross_entropy(z[:, : len(OPCODES)], self.op[labels]) + F.cross_entropy(
            z[:, len(OPCODES) :], self.order[labels]
        )


def training_rows(puzzles, gold, embeddings, decisions):
    xs, ys = [], []
    for puzzle, targets, h in zip(puzzles, gold, embeddings, strict=True):
        actions = list(targets)
        if not decisions:
            actions.extend(a for _, a in visible(puzzle))
        xs.append(h[: len(actions)])
        ys.extend(ACTIONS.index(a) for a in actions)
    return torch.cat(xs), torch.tensor(ys, device=xs[0].device)


@torch.no_grad()
def predict(policies, puzzles, embeddings):
    """Average seed logits and discard illegal actions before tree expansion."""
    x = torch.cat([h[:2] for h in embeddings])
    logits = torch.stack([head(x) for head in policies]).mean(0).reshape(len(puzzles), 2, -1).tolist()
    return [
        [{a: row[ACTIONS.index(a)] for a in site.legal} for site, row in zip(p.holes, rows)]
        for p, rows in zip(puzzles, logits, strict=True)
    ]
