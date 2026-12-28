"""Colab-only, paired feedback experiment. Test answers never enter the training loop."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from fit_rigquality import digest, encode
from rigloop_curriculum import Lesson, expand, mistake, recover
from rigloop_tasks import generate, heldout
from rigquality_cases import prompts

from rigai.rigtrain.behavior import execute
from rigai.rigtrain.induction import STOP, VOCABS, rank
from rigai.rigtrain.verified_library import Library, checks

WIDTHS = tuple(map(len, VOCABS))
ROUNDS = 3
PAIRS = 64
NSEED = 192
STEPS = 96


def target(plan):
    tokens = (plan.gate, plan.value, *plan.steps)
    return [v.index(tokens[i] if i < len(tokens) else STOP) for i, v in enumerate(VOCABS)]


def verify(batch, lib, cycle):
    """The teacher supplies an executable task. Neither label nor negative is trusted blindly."""
    records = []
    for lesson in batch:
        t = lesson.task
        if not lib.admit(lesson.positive, t.answer, split=t.split, round_id=cycle):
            raise ValueError(f"Native teacher disagreement: {t.plan}")
        if lesson.failure:
            f = lesson.failure
            expected, observed = (
                execute(p, (f.probe,), lib.rigc)[0] for p in (lesson.positive, lesson.guess)
            )
            if expected == observed or expected != f.expected or observed != f.observed:
                raise ValueError("Non-reproducible contrast")
        records.append(
            {
                "prompt": t.prompt,
                "positive": lesson.positive.key,
                "teacher": t.plan.key,
                "recovery": lesson.search,
                "round": cycle,
                "negative": lesson.guess.key if lesson.failure else None,
                "counterexample": asdict(lesson.failure) if lesson.failure else None,
            }
        )
    return records


class Features:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.data = {}

    def __call__(self, texts):
        import torch

        pending = list(dict.fromkeys(t for t in texts if t not in self.data))
        if pending:
            values = encode(self.model, self.tok, pending)
            self.data.update(zip(pending, values, strict=True))
        return torch.stack([self.data[t] for t in texts])


def train(features, lessons):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not lessons or any(l.task.split != "train" for l in lessons):
        raise ValueError("Train split required")
    x = features([l.task.prompt for l in lessons])
    std, mean = torch.std_mean(x, dim=0)
    scale = std.clamp_min(1e-4)
    x = (x - mean) / scale
    y = torch.tensor([target(l.positive) for l in lessons], device=x.device)
    negatives = torch.tensor([target(l.guess if l.failure else l.positive) for l in lessons], device=x.device)
    torch.manual_seed(508)
    layer = nn.Linear(x.size(-1), sum(WIDTHS), device=x.device)
    optim = torch.optim.AdamW(layer.parameters(), lr=0.0015)
    for _ in range(STEPS):
        optim.zero_grad(set_to_none=True)
        scores = layer(F.dropout(x, p=0.15)).split(WIDTHS, 1)
        loss = 0
        for i, s in enumerate(scores):
            good, bad = y[:, i : i + 1], negatives[:, i : i + 1]
            margin = s.gather(1, good) - s.gather(1, bad)
            loss = (
                loss
                + F.cross_entropy(s, good[:, 0])
                + 0.25 * ((good != bad) * F.softplus(1.0 - margin)).mean()
            )
        loss.backward()
        optim.step()
    return {"mean": mean, "scale": scale, "weight": layer.weight.detach(), "bias": layer.bias.detach()}


def scores(features, head, texts):
    from torch.nn.functional import linear

    x = (features(texts) - head["mean"]) / head["scale"]
    outputs = linear(x, head["weight"], head["bias"]).split(WIDTHS, 1)
    return list(zip(*(s.tolist() for s in outputs), strict=True))


def evaluation_prompts():
    return {**{k: [t.prompt for t in ts] for k, ts in heldout().items()}, "legacy": prompts()["outside"]}


def fit(args, features):
    import torch

    from rigai.rigtrain.verified_library import digest as data_hash

    dev = generate(937, 64, "dev", (2, 3, 4))
    seed = [Lesson(t) for t in generate(720, NSEED, "train", (1, 2))]
    pools = [generate(1200 + r, 176, "train", (r + 1,)) for r in range(1, ROUNDS + 1)]
    heads = {}
    history = {}
    for arm in ("random", "directed", "recovered"):
        lib = Library(args.rigc)
        lessons = list(seed)
        records = verify(lessons, lib, 0)
        trace = []
        head = None
        for cycle in range(ROUNDS + 1):
            label = "seed" if cycle == 0 else f"{arm}_{cycle}"
            if cycle:
                pool = pools[cycle - 1]
                before = scores(features, head, [t.prompt for t in pool])
                pairs = expand(
                    pool,
                    before,
                    {l.task.plan for l in lessons},
                    directed=arm != "random",
                    prioritize=arm == "directed",
                    seed=342 + cycle,
                    pairs=PAIRS,
                )
                twins = scores(features, head, [t.prompt for _, t in pairs])
                added = []
                for (parent, twin), s in zip(pairs, twins, strict=True):
                    added.extend([parent, mistake(twin, s)])
                if arm == "recovered":
                    added = [recover(l, cycle) for l in added]
                records.extend(verify(added, lib, cycle))
                lessons.extend(added)
            if label not in heads:
                heads[label] = train(features, lessons)
            head = heads[label]
            # Gate on development behaviors only. The test prompts are encoded
            # after both histories, candidate libraries and selections are frozen.
            raw = scores(features, head, [t.prompt for t in dev])
            predictions = [next(rank(row, limit=1)) for row in raw]
            cases = checks(4481)
            correct = sum(
                all(p.run(r) == t.answer(r) for r in cases) for p, t in zip(predictions, dev, strict=True)
            )
            stats = {
                "name": label,
                "training_examples": len(lessons),
                "dev_correct": correct,
                "new_failures": sum(bool(l.failure) for l in lessons[-2 * PAIRS :]) if cycle else 0,
                "macros": {"/".join(m): n for m, n in lib.macros().items()},
            }
            trace.append(stats)
            print(
                label,
                len(lessons),
                "dev",
                correct,
                "failures",
                stats["new_failures"],
                "macros",
                len(stats["macros"]),
                flush=True,
            )
            lib.save(args.out / f"{label}.library.json")
            (args.out / f"{arm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        history[arm] = {"rounds": trace, "selected": max(trace, key=lambda r: r["dev_correct"])["name"]}
    torch.save({k: {n: v.cpu() for n, v in h.items()} for k, h in heads.items()}, args.out / "heads.pt")
    groups = evaluation_prompts()
    archive = {
        "history": history,
        "prompts_sha256": data_hash(groups),
        "steps": STEPS,
        "dev_size": len(dev),
        "readout_sha256": digest(args.out / "heads.pt"),
        "seed_tasks": NSEED,
        "policy": {},
    }
    for name, h in heads.items():
        archive["policy"][name] = {}
        for group, texts in groups.items():
            raw = scores(features, h, texts)
            archive["policy"][name][group] = [[[round(x * 100) for x in part] for part in row] for row in raw]
    return archive


def main():
    import peft
    import torch
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rigc", type=Path, required=True)
    args = parser.parse_args()
    if not (torch.cuda.is_available() and Path("/content").is_dir()):
        parser.error("Use a Colab GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.base, padding_side="right")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    )
    for path in args.adapters:
        model = peft.PeftModel.from_pretrained(model, str(path)).merge_and_unload()
    model.requires_grad_(False)
    result = fit(args, Features(model.eval().model, tok))
    result["runtime"] = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "compiler": digest(args.rigc),
        "model": [digest(p) for p in sorted(args.base.glob("*.safetensors"))],
        "adapters": [digest(p / "adapter_model.safetensors") for p in args.adapters],
    }
    (args.out / "predictions.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print("SCORES FROZEN", flush=True)


if __name__ == "__main__":
    main()
