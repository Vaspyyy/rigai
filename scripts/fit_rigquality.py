"""Fit three plan readouts on Colab. Export predictions for offline replay."""

import argparse
import hashlib
import json
from pathlib import Path

from rigquality_cases import prompts, train_targets

from rigai.rigtrain.behavior import GATES, SCANS, VALUES


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(model, tokenizer, texts):
    import torch

    features = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = tokenizer(texts[i : i + 32], return_tensors="pt", padding=True).to("cuda")
            hidden = model(**batch, use_cache=False).last_hidden_state.float()
            mask = batch.attention_mask
            count = mask.sum(1)
            final = hidden[torch.arange(len(count), device="cuda"), count - 1]
            mean = (hidden * mask[..., None]).sum(1) / count[:, None]
            features.append(torch.cat([mean, final], dim=1))
    return torch.cat(features)


def fit(x, y, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    sizes = [len(GATES), len(VALUES), len(SCANS)]
    layer = nn.Linear(x.size(-1), sum(sizes), device=x.device)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.002)
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        scores = layer(x).split(sizes, dim=1)
        loss = sum(nn.functional.cross_entropy(t, y[:, i]) for i, t in enumerate(scores))
        loss.backward()
        opt.step()
    return layer.eval()


def readouts(model, tokenizer, out):
    import torch

    groups = prompts()
    y = torch.tensor(train_targets(), device="cuda")
    train = encode(model, tokenizer, groups.pop("train"))
    std, mean = torch.std_mean(train, dim=0)
    scale = std.clamp_min(1e-4)
    layers = [fit((train - mean) / scale, y, seed) for seed in (17, 47, 83)]
    torch.save(
        {"mean": mean.cpu(), "scale": scale.cpu(), "layers": [layer.cpu().state_dict() for layer in layers]},
        out,
    )
    for layer in layers:
        layer.cuda()
    predictions = {}
    with torch.no_grad():
        for group, texts in groups.items():
            features = (encode(model, tokenizer, texts) - mean) / scale
            logits = torch.stack([head(features) for head in layers]).mean(0)
            predictions[group] = (logits * 100).round().int().cpu().tolist()
    return predictions


def main():
    import peft
    import torch
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapters", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not (torch.cuda.is_available() and Path("/content").is_dir()):
        p.error("Use a Colab GPU runtime")
    tok = transformers.AutoTokenizer.from_pretrained(args.base, padding_side="right")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    result = {
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "base_sha256": [digest(w) for w in sorted(args.base.glob("*.safetensors"))],
        "adapter_sha256": [digest(a / "adapter_model.safetensors") for a in args.adapters],
        "prompts_sha256": hashlib.sha256(json.dumps(prompts()).encode()).hexdigest(),
    }
    for arm in ("base", "rig"):
        if arm == "rig":
            for path in args.adapters:
                model = peft.PeftModel.from_pretrained(model, str(path)).merge_and_unload()
        model.requires_grad_(False)
        model.eval()
        result[arm] = readouts(model.model, tok, args.out / f"{arm}.pt")
        print(arm, result["gpu"], {k: len(v) for k, v in result[arm].items()}, flush=True)
    (args.out / "predictions.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
