"""Confirm frozen infill rankings on fresh v7.1 programs, then permute their local SSA names."""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

from bench_rigtrain_ops import Example, check, choose, fixtures, key, live, sweep

from rigai.rigtrain.operations import TypedDraft, mask_sites


def fresh(previous, candidates):
    seen = {e.puzzle.lines for es in previous.values() for e in es}
    bodies = {e.puzzle.lower(e.gold) for es in previous.values() for e in es}
    result = []
    for ex in candidates:
        body = ex.puzzle.lower(ex.gold)
        if body not in bodies and ex.puzzle.lines not in seen:
            bodies.add(body)
            seen.add(ex.puzzle.lines)
            result.append(ex)
    return result


def rename(ex):
    body = ex.puzzle.lower(ex.gold)
    params = {name for name, _ in ex.record["params"]}
    names = sorted(set(re.findall(r"%\w+", body)) - params)
    random.Random(ex.record["prob_id"]).shuffle(names)
    mapping = {name: f"%anon{i}" for i, name in enumerate(names)}
    if params.intersection(mapping.values()):
        raise ValueError("Parameter name collision")
    body = re.sub(r"%\w+", lambda m: mapping.get(m[0], m[0]), body)
    puzzle, labels = mask_sites(body, ex.puzzle.contract, [site.line for site in ex.puzzle.holes])
    return Example(puzzle, labels, ex.record)


def audit(examples, rigc):
    """Test every legal leaf, including those after the first success. No model or training."""
    stats = Counter()
    alternatives = []
    digest = hashlib.sha256()
    for ex in examples:
        digest.update(json.dumps(ex.record["oracle_payload"], sort_keys=True).encode())
        for path in itertools.product(*(site.legal for site in ex.puzzle.holes)):
            result = check(ex, path, rigc)
            stats["candidates"] += 1
            stats["compiled"] += result.compile_ok
            if path == ex.gold:
                if not result.oracle_ok:
                    raise RuntimeError(f"Reference failure on {ex.record['prob_id']}: {result.reason}")
                stats["references"] += 1
            elif result.oracle_ok:
                alternatives.append([ex.record["prob_id"], ex.gold, path])
            else:
                stats["rejected"] += 1
    return {**stats, "alternatives": alternatives, "oracle_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--base-model")
    parser.add_argument("--audit-only", action="store_true", help="Enumerate all legal substitutions on CPU")
    parser.add_argument("--rigc-bin", type=Path, required=True)
    parser.add_argument(
        "--quality-only",
        action="store_true",
        help="Rescore the frozen settings after a driver change, preserving earlier timings",
    )
    args = parser.parse_args()
    root = args.results
    destination = root / ("rescore.json" if args.quality_only else "confirmation.json")
    previous = json.loads((root / "report.json").read_text())
    config = previous["args"]
    original, _ = fixtures(config["per_family"], config["seed"])
    candidates, _ = fixtures(64, config["seed"] + 1)
    examples = fresh(original, candidates["val"])
    if args.audit_only:
        rigc = args.rigc_bin.resolve()
        results = {
            "rigc_sha256": hashlib.sha256(rigc.read_bytes()).hexdigest(),
            "val": audit(original["val"], rigc),
            "fresh": audit(examples, rigc),
        }
        (root / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
        return
    if not args.base_model:
        parser.error("Provide --base-model for neural scoring")
    import torch
    from transformers import AutoModel, AutoTokenizer

    from rigai.rigtrain.op_policy import OpPolicy, extract, predict

    # The validation leader is exploratory. Freeze it before looking at confirmation outcomes.
    dev = previous["selected"][0]
    val = key(choose(previous["val"].values()))
    selected = list(dict.fromkeys([dev, val, "rules/typed/16", "fields-dense/off/1"]))
    report = {
        "dev_pick": dev,
        "val_pick": val,
        "seed": config["seed"] + 1,
        "families": Counter(e.record["family"] for e in examples),
    }
    draft = TypedDraft()
    for e in original["train"]:
        draft.observe(e.puzzle, e.gold, split=e.record["split"])
    draft.save(root / "typed.json")
    draft = TypedDraft.load(root / "typed.json")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModel.from_pretrained(
        args.base_model, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    policies = {}
    for kind in ("fields", "joint"):
        for targets in ("holes", "dense"):
            name = f"{kind}-{targets}"
            policies[name] = []
            for state in torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True):
                head = OpPolicy(model.config.hidden_size * 2, kind == "joint")
                head.load_state_dict(state)
                policies[name].append(head.to(model.device).eval())
    policies["ensemble"] = [h for group in policies.values() for h in group]
    # Recheck the original puzzles against the current native drivers with
    # frozen heads. Keep the two previous picks fixed even if their ranks move.
    for condition, batch in [
        ("recheck", original["val"]),
        ("fresh", examples),
        ("renamed", list(map(rename, examples))),
    ]:
        puzzles = [e.puzzle for e in batch]
        states = extract(model, tok, puzzles)
        scores = {
            k: predict(heads, puzzles, states)
            for k, heads in policies.items()
            if condition == "recheck" or k in {previous["val"][s]["policy"] for s in selected}
        }
        rows, _ = sweep(batch, scores, [draft.rank(p) for p in puzzles], args.rigc_bin.resolve())
        report[condition] = {key(r): r for r in rows if condition == "recheck" or key(r) in selected}
        print(condition, [(key(r), r["solved"], r["exact"]) for r in rows if key(r) in selected], flush=True)
        destination.write_text(json.dumps(report, indent=2) + "\n")
    if args.quality_only:
        return

    # New drivers can change both acceptance and early exit. Time fresh
    # searches, without reusing the score or verification caches above.
    # The overall winner can itself be a rule. The neural controls always
    # use the development winner among unassisted heads.
    neural = next(previous["val"][k] for k in previous["selected"] if previous["val"][k]["mode"] == "off")
    settings = [
        {"mode": "typed", "policy": None, "budget": 49},
        {"mode": "shuffle", "policy": None, "budget": 49},
        {**neural, "budget": 49},
        {**neural, "mode": "first", "budget": 49},
        previous["val"][val],
    ]
    report["live"] = {key(s): [] for s in settings}
    for repeat in range(config["repeats"]):
        random.Random(repeat).shuffle(settings)
        for setting in settings:
            r = live(original["val"], setting, draft, policies, model, tok, args.rigc_bin.resolve(), repeat)
            name = key(setting)
            (root / f"recheck-{repeat}-{name.replace('/', '-')}.json").write_text(
                json.dumps(r.pop("accepted"))
            )
            report["live"][name].append(r)
            print(repeat, name, r, flush=True)
            destination.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
