"""Fit RigPlan and its controls on Colab. Export predictions before any native evaluation."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import torch
from fit_rigquality import digest
from rigplan_tasks import corpus, fingerprint, groups
from torch.nn.functional import pad

from rigai.rigtrain.planner import (
    Planner,
    encode,
    load_backbone,
    objective,
    unpack,
)
from rigai.rigtrain.reasoning import EFFECTS, targets


def cache_states(model, tok, texts):
    batches = []
    for start in range(0, len(texts), 32):
        states, mask = encode(model, tok, texts[start : start + 32])
        batches.append((states, mask))
        if start % 1024 == 0:
            print("Encoded", start, len(texts), flush=True)
    length = max(m.shape[1] for _, m in batches)
    return (
        torch.cat([pad(s, (0, 0, 0, length - s.shape[1])) for s, _ in batches]),
        torch.cat([pad(m, (0, length - m.shape[1]), value=True) for _, m in batches]),
    )


def fit(states, mask, labels, seed, epochs=32):
    torch.manual_seed(seed)
    head = Planner(states.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0015, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    for epoch in range(epochs):
        for ix in torch.randperm(len(labels), device="cuda").split(64):
            y, props = labels[ix].unbind(1)
            fast, memory = head.begin(states[ix], mask[ix])
            # Both refinements see identical features. Detach to keep their
            # losses from backpropagating through the first read.
            memory = tuple(x.detach() for x in memory)
            control, _ = head.control(*memory)
            planned, symbols = head.plan(*memory)
            loss = (
                objective(fast, y)
                + objective(control, y)
                + objective(planned, y)
                + 0.5 * objective(symbols, props, EFFECTS)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        if (epoch + 1) % 8 == 0:
            print(seed, epoch + 1, loss.item(), flush=True)
    return head.eval()


def freeze(head, memory):
    # Transfer all six decision slots in a single synchronization.
    def rows(t):
        return list(zip(*unpack(t), strict=True))

    fast, context = head.begin(*memory)
    control, _ = head.control(*context)
    planned, symbols = head.plan(*context)
    return {
        "fast": rows(fast),
        "control": rows(control),
        "plan": rows(planned),
        "effects": symbols.argmax(-1).cpu().tolist(),
    }


def main():
    import peft
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapters", type=Path, required=True, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 47, 83])
    args = p.parse_args()
    if not (torch.cuda.is_available() and Path("/content").is_dir()):
        p.error("Use a Colab GPU")
    args.out.mkdir(exist_ok=True, parents=True)
    runtime = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "base": [digest(f) for f in sorted(args.base.glob("*.safetensors"))],
        "adapters": [digest(a / "adapter_model.safetensors") for a in args.adapters],
    }
    print(runtime, flush=True)
    model, tok = load_backbone(args.base, args.adapters)
    train = corpus()
    labels = torch.tensor([targets(plan) for _, plan in train], device="cuda")
    training_sha = fingerprint([(t, p.key) for t, p in train])
    data = {"training": training_sha, "runtime": runtime, "runs": {}}
    with torch.no_grad():
        states, mask = cache_states(model, tok, [t for t, _ in train])
    for seed in args.seeds:
        torch.cuda.synchronize()
        start = perf_counter()
        head = fit(states, mask, labels, seed)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        checkpoint = args.out / f"{seed}.pt"
        torch.save(
            {
                "params": head.state_dict(),
                "features": states.shape[-1],
                "training": training_sha,
                "runtime": runtime,
            },
            checkpoint,
        )
        print("Saved", seed, elapsed, flush=True)
        data["runs"][seed] = {"weights": digest(checkpoint), "fit_seconds": elapsed}
    # Fit is closed before reading the first evaluation prompt.
    del states, mask
    prompts = {k: [t.prompt for t in tasks] for k, tasks in groups().items()}
    data["prompts"] = fingerprint(prompts)
    with torch.inference_mode():
        inputs = {k: cache_states(model, tok, v) for k, v in prompts.items()}
        for seed, run in data["runs"].items():
            head.load_state_dict(torch.load(args.out / f"{seed}.pt", weights_only=True)["params"])
            run["predictions"] = {k: freeze(head, x) for k, x in inputs.items()}
    with gzip.open(args.out / "scores.json.gz", "wt") as f:
        json.dump(data, f, separators=(",", ":"))
    print("Predictions frozen", flush=True)


if __name__ == "__main__":
    main()
