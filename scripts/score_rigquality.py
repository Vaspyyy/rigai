"""Run frozen multiple-choice inference on Colab. No examples or fine-tuning."""

import argparse
import hashlib
import json
from pathlib import Path

from rigquality_cases import prompts
from rigquality_transfer import controls, transfer_requests

from rigai.rigtrain.intent import question, score_questions, stream_questions


def requests(*, controls_only=False):
    if controls_only:
        return {"controls": [(text, question(kind)) for kind, _, text in controls()]}
    content = prompts()
    return {
        "transfer": transfer_requests(),
        **{g: [(text, q) for text in content[g] for q in stream_questions()] for g in ("shift", "test")},
    }


def fingerprint(groups):
    return hashlib.sha256(
        json.dumps({k: [q.render(text, 0) for text, q in rows] for k, rows in groups.items()}).encode()
    ).hexdigest()


def main():
    import peft
    import torch
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapters", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--controls-only", action="store_true")
    args = p.parse_args()
    groups = requests(controls_only=args.controls_only)
    result = {"sha256": fingerprint(groups)}
    tok = transformers.AutoTokenizer.from_pretrained(args.base)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    for arm in ("base", "rig"):
        if arm == "rig":
            for path in args.adapters:
                model = peft.PeftModel.from_pretrained(model, str(path)).merge_and_unload()
        model.eval()
        result[arm] = {}
        for group, rows in groups.items():
            logits = score_questions(
                model, tok, rows, rotations=4 if group in ("transfer", "controls") else 2
            )
            result[arm][group] = [[[round(100 * t) for t in s] for s in x] for x in logits]
            print(arm, group, len(logits), flush=True)
            args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
