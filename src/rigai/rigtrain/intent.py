"""Constrain an instruction model to choices whose implementations we can emit."""

from __future__ import annotations

from dataclasses import dataclass

from .behavior import GATES, SCANS, VALUES, Plan
from .scan_lowering import lower

# Vocabulary ordered by operator, not by the labels of the integration fixture.
CHOICES = {
    "pair": (
        "two smallest indices by value, smallest first",
        "two largest indices by value, largest first",
        "two smallest by value in runner-up first order",
        "two largest by value in runner-up first order",
    ),
    "scalar": (
        "largest value",
        "second largest value",
        "largest minus second largest (gap)",
        "smallest value",
    ),
    "mask": (
        "copy values at zero bytes",
        "write indices at nonzero bytes",
        "copy values at nonzero bytes",
        "write indices at zero bytes",
    ),
    "threshold": (
        "keep values less than threshold",
        "keep values greater than or equal to threshold",
        "keep values less than or equal to threshold",
        "keep values greater than threshold",
    ),
    "index": (
        "list indices of nonzero bytes",
        "list indices of zero bytes",
        "list indices of bytes equal to one",
        "list indices of bytes greater than one",
    ),
    "inplace": (
        "keep positive values and clear tail",
        "keep negative values and clear tail",
        "keep nonzero values and clear tail",
        "keep zero values and clear tail",
    ),
}


def pooled(rows):
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected aligned choice logits")
    return [sum(col) / len(col) for col in zip(*rows, strict=True)]


def choose(rows):
    score = pooled(rows)
    return max(range(len(score)), key=score.__getitem__)


@dataclass(frozen=True)
class Question:
    prompt: str
    alternatives: tuple[str, ...]

    def render(self, contract, shift):
        choices = self.alternatives[shift:] + self.alternatives[:shift]
        menu = "\n".join(f"{chr(65 + i)}. {s}" for i, s in enumerate(choices))
        return [
            {
                "role": "system",
                "content": "You are a compiler. Read the specification carefully. Answer only with the letter of the matching option.",
            },
            {"role": "user", "content": f"{contract}\n\n{self.prompt}\n{menu}\nWhich letter is correct?"},
        ]


def question(kind):
    return Question("Which operation satisfies this request?", CHOICES[kind])


def stream_questions():
    predicates = {
        "gt": "strictly positive (> 0)",
        "ge": "zero or positive (>= 0)",
        "lt": "negative (< 0)",
        "ne": "nonzero (!= 0)",
    }
    names = {"a": "first (left)", "b": "second (right)"}
    keep = tuple("all pairs" if g == "all" else f"{names[g[0]]} input is {predicates[g[2:]]}" for g in GATES)
    expr = {
        "a": "left alone",
        "b": "right alone",
        "add": "left + right (sum)",
        "sub": "left minus right",
        "rsub": "right minus left",
        "mul": "left times right (product)",
        "min": "smaller of left and right",
        "max": "larger of left and right",
    }
    out = {
        "copy": "output the current value directly",
        "sum": "sum up to and including this value",
        "exclusive": "sum up to but excluding this value",
        "xor": "cumulative bitwise exclusive-or",
        "min": "lowest value so far",
        "max": "highest value so far",
    }
    return (
        Question("Which rows are kept?", keep),
        Question(
            "Before accumulating anything, what is the value for each retained pair?",
            tuple(expr[x] for x in VALUES),
        ),
        Question("How is the sequence of values emitted?", tuple(out[x] for x in SCANS)),
    )


def score_questions(model, tokenizer, requests, *, rotations, batch_tokens=4096):
    """Return per-order answer logits mapped back to the original option order."""
    import torch

    requests = list(requests)
    encoded = []
    results = [[] for _ in requests]
    for i, (contract, q) in enumerate(requests):
        n = len(q.alternatives)
        if not 1 <= rotations <= n <= 26:
            raise ValueError("Invalid option count or rotation count")
        for r in range(rotations):
            shift = r * n // rotations
            prompt = tokenizer.apply_chat_template(
                q.render(contract, shift), add_generation_prompt=True, tokenize=False
            )
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            encoded.append((i, r, shift, n, ids))
            results[i].append(None)
    letters = [tokenizer.encode(chr(65 + i), add_special_tokens=False) for i in range(26)]
    if not all(len(x) == 1 for x in letters):
        raise ValueError("Expected single-token capital letters")
    encoded.sort(key=lambda t: len(t[-1]), reverse=True)
    start = 0
    with torch.inference_mode():
        while start < len(encoded):
            width = len(encoded[start][-1])
            rows = encoded[start : start + max(1, batch_tokens // width)]
            start += len(rows)
            ids = torch.tensor(
                [x + [tokenizer.pad_token_id] * (width - len(x)) for *_, x in rows], device=model.device
            )
            last = torch.tensor([len(row[-1]) - 1 for row in rows], device=model.device)
            # Right padding is outside each answer's causal prefix.
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[torch.arange(len(rows), device=model.device), last])
            scores = logits[:, [x[0] for x in letters]].float().cpu().tolist()
            for (i, r, shift, n, _), row in zip(rows, scores, strict=True):
                values = row[:n]
                results[i][r] = values[-shift:] + values[:-shift]
    return results


def propose_scan(model, tokenizer, contract, *, layout, params, ret, rotations=4):
    """Return one candidate body. The caller must supply the buffer layout and verify it."""
    [scores] = score_questions(model, tokenizer, [(contract, question(layout[0]))], rotations=rotations)
    return lower(layout, params, ret, choose(scores))


def propose_stream(model, tokenizer, contract, *, rotations=2):
    """Rank the finite stream grammar from text alone, without a teacher."""
    scores = score_questions(
        model, tokenizer, [(contract, q) for q in stream_questions()], rotations=rotations
    )
    return Plan(*(vocab[choose(rows)] for vocab, rows in zip((GATES, VALUES, SCANS), scores, strict=True)))
