"""Use the fitted readout on a live Qwen backbone. No weight updates here."""

from bench_rigloop import K, read
from fit_rigloop import scores
from fit_rigquality import digest, encode

from rigai.rigtrain.induction import rank, solve
from rigai.rigtrain.verified_library import Library


class StreamPolicy:
    def __init__(self, model, tokenizer, *, data, heads, rigc, arm="random"):
        import torch

        if tokenizer.padding_side != "right":
            raise ValueError("Expected right padding")
        archive = read(data)
        frozen = archive["scores"]
        if digest(heads) != frozen["readout_sha256"]:
            raise ValueError("Readout checkpoint and benchmark archive disagree")
        self.name = frozen["history"][arm]["selected"]
        self.head = torch.load(heads, map_location="cpu", weights_only=True)[self.name]
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.library = Library.restore(archive["libraries"][self.name], rigc)

    def logits(self, contract):
        def features(texts):
            return encode(self.model, self.tokenizer, texts).cpu()

        [row] = scores(features, self.head, [contract])
        return [[round(value * 100) / 100 for value in part] for part in row]

    def propose(self, contract, *, ask=None, budget=2, reuse=True):
        """One proposal with optional public observations. Always verify before use."""
        macros = self.library.macros() if reuse else ()
        options = rank(self.logits(contract), macros=macros, limit=K)
        return list(solve(options, ask, budget=budget if ask is not None else 0))[-1]


def smoke(policy, archive, rigc, output):
    """Live end-to-end check on fresh, unscored training requests only."""
    import json

    from rigloop_tasks import generate

    from rigai.rigtrain.behavior import execute
    from rigai.rigtrain.pipeline import Pipeline
    from rigai.rigtrain.verified_library import checks

    seen = {
        Pipeline.parse(row[key])
        for log in archive["logs"].values()
        for row in log
        for key in ("positive", "teacher")
    }
    tasks = generate(84917, 12, "train", (2, 3, 4), exclude=seen)
    rows = checks(420912)
    results = {"checkpoint": policy.name, "initial": len(policy.library.entries), "cases": []}
    for task in tasks:
        expected = tuple(task.answer(x) for x in rows)
        proposal = policy.propose(task.prompt, ask=task.answer).plan
        passes = proposal is not None and execute(proposal, rows, rigc) == expected
        learned, fail, trace = policy.library.learn(
            policy.logits(task.prompt), task.answer, split=task.split, round_id=4
        )
        verified = learned is not None and execute(learned, rows, rigc) == expected
        results["cases"].append(
            {
                "request": task.prompt,
                "limited": proposal.key if proposal else None,
                "limited_correct": passes,
                "learned": learned.key if learned else None,
                "verified": verified,
                "refuted_initial": fail is not None,
                "searches": len(trace),
            }
        )
    output.mkdir(exist_ok=True, parents=True)
    path = output / "smoke.library.json"
    policy.library.save(path)
    restored = Library.load(path, rigc)
    if restored.entries != policy.library.entries:
        raise RuntimeError("Library did not survive native replay")
    results["restored"] = len(restored.entries)
    (output / "smoke.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        policy.name,
        results["initial"],
        results["restored"],
        sum(x["limited_correct"] for x in results["cases"]),
        sum(x["verified"] for x in results["cases"]),
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import peft
    import torch
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapters", type=Path, nargs="+", required=True)
    p.add_argument("--rigc", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    archive = read(args.data)
    expected = archive["scores"]["runtime"]
    if [digest(path / "adapter_model.safetensors") for path in args.adapters] != expected["adapters"] or [
        digest(path) for path in sorted(args.base.glob("*.safetensors"))
    ] != expected["model"]:
        p.error("Unexpected backbone or adapter weights")
    tok = transformers.AutoTokenizer.from_pretrained(args.base, padding_side="right")
    network = transformers.AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    )
    for path in args.adapters:
        network = peft.PeftModel.from_pretrained(network, str(path)).merge_and_unload()
    policy = StreamPolicy(network.model, tok, data=args.data, heads=args.heads, rigc=args.rigc)
    smoke(policy, archive, args.rigc, args.out)
