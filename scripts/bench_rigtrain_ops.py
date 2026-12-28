"""Colab factorial on two-instruction infill. Uses v7.1 CPU kernels and their native oracles."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ablate_v73_iterative import evaluate_task_candidate

from rigai.iterative_engineer import BudgetCap
from rigai.kernel_curriculum_v71 import TRAIN_FAMILIES, VAL_FAMILIES, generate_v71_specs
from rigai.rigtrain.operations import (
    Puzzle,
    TypedDraft,
    mask,
    program_tree,
)

# Reserve complete families before fitting any policy or indexing training answers.
DEV = {"norm_layer_var", "cache_rope_pairs", "cache_causal_attn"}


@dataclass
class Example:
    puzzle: Puzzle
    gold: tuple
    record: dict


def fixtures(per_family, seed=20261228):
    sets = {"train": [], "dev": [], "val": []}
    skipped = Counter()
    seen = set()
    for spec in generate_v71_specs(
        seed=seed, per_family=per_family, families=tuple(sorted(TRAIN_FAMILIES | VAL_FAMILIES))
    ):
        if spec.is_kernel:
            skipped["gpu"] += 1
            continue
        rec = spec.to_rlvr_record()
        rec.pop("reference_body", None)
        task = mask(spec.reference_body, rec["contract"], random.Random(rec["prob_id"]))
        if task is None:
            skipped["fewer_than_two"] += 1
            continue
        puzzle, labels = task
        if puzzle.lines in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(puzzle.lines)
        split = "dev" if spec.family in DEV else spec.split
        sets[split].append(Example(puzzle, labels, rec))
    return sets, skipped


def check(ex, path, rigc):
    result, _ = evaluate_task_candidate(
        ex.record,
        ex.puzzle.lower(path),
        rigc_bin=rigc,
        spirv_val_bin=None,
        budget=BudgetCap(max_iterations=1),
        measure_perf_if_parity=False,
        run_timeout_s=0.5,
    )
    return result


def fit(examples, embeddings, steps, seeds, out):
    import torch

    from rigai.rigtrain.op_policy import OpPolicy, training_rows

    policies, metrics = {}, {}
    puzzles = [e.puzzle for e in examples]
    programs = [e.gold for e in examples]
    for joint, decisions in itertools.product((False, True), repeat=2):
        name = ("joint" if joint else "fields") + ("-holes" if decisions else "-dense")
        x, y = training_rows(puzzles, programs, embeddings, decisions)
        policies[name] = []
        metrics[name] = {"targets": len(y), "runs": []}
        for seed in seeds:
            torch.manual_seed(seed)
            policy = OpPolicy(x.size(1), joint).to(x.device)
            optim = torch.optim.AdamW(policy.parameters(), lr=0.001)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(steps):
                optim.zero_grad(set_to_none=True)
                loss = policy.loss(x, y)
                loss.backward()
                optim.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            metrics[name]["runs"].append({"seed": seed, "loss": loss.item(), "fit_s": elapsed})
            policies[name].append(policy.eval())
        torch.save([m.state_dict() for m in policies[name]], out / f"{name}.pt")
    policies["ensemble"] = list(itertools.chain.from_iterable(policies.values()))
    return policies, metrics


def rank(scores, drafts, mode, budget):
    if mode == "typed":
        return program_tree(drafts, budget)
    if mode == "blend":
        # Unit-variance scores let each source contribute without a learned calibration.
        def standardize(row):
            mean = sum(row.values()) / len(row)
            std = (sum((v - mean) ** 2 for v in row.values()) / len(row)) ** 0.5
            return {k: (v - mean) / max(std, 1e-6) for k, v in row.items()}

        mixed = []
        for model, prior in zip(scores, drafts):
            a, b = standardize(model), standardize(prior)
            mixed.append({k: a[k] + b[k] for k in a})
        return program_tree(mixed, budget)
    if mode not in ("first", "off"):
        raise ValueError(mode)
    draft = program_tree(drafts, 1)[0] if mode == "first" else None
    return program_tree(scores, budget, draft)


def sweep(examples, predictions, drafts, rigc):
    """Cache only for quality comparisons. Never use these timings for throughput."""
    cache = {}

    def verify(i, path):
        if (i, path) not in cache:
            r = check(examples[i], path, rigc)
            cache[i, path] = (r.oracle_ok, r.compile_ok, r.cases_passed, r.cases_total)
        return cache[i, path][0]

    if (
        not examples
        or len(drafts) != len(examples)
        or any(len(v) != len(examples) for v in predictions.values())
    ):
        raise ValueError("Expected one draft and prediction per example")
    for i, ex in enumerate(examples):
        if not verify(i, ex.gold):
            raise RuntimeError(f"Broken gold control: {ex.record['prob_id']}")
    rows = []
    settings = [(None, "typed")] + list(itertools.product(predictions, ("off", "first", "blend")))
    for policy, mode in settings:
        paths = [rank(predictions[policy][i] if policy else None, d, mode, 16) for i, d in enumerate(drafts)]
        for budget in (1, 2, 4, 8, 16):
            if budget == 1 and mode == "first":  # identical to typed-only
                continue
            hits, attempts, exact = Counter(), 0, 0
            for i, options in enumerate(paths):
                for path in options[:budget]:
                    attempts += 1
                    if verify(i, path):
                        hits[examples[i].record["family"]] += 1
                        exact += path == examples[i].gold
                        break
            rows.append(
                {
                    "policy": policy,
                    "mode": mode,
                    "budget": budget,
                    "solved": hits.total(),
                    "exact": exact,
                    "attempts": attempts,
                    "by_family": hits,
                }
            )
    return rows, cache


def choose(rows):
    # Predeclared selection on dev only. Minimize actual oracle calls at equal coverage.
    return min(rows, key=lambda row: (-row["solved"], row["attempts"], row["budget"]))


def live(examples, setting, draft, policies, model, tok, rigc, repeat):
    """Re-run without memoization, including tokenization, compilation and execution."""
    import torch

    from rigai.rigtrain.op_policy import extract, predict

    mode, budget = setting["mode"], setting["budget"]
    puzzles = [ex.puzzle for ex in examples]
    solved, attempts, exact, compiled = 0, 0, 0, 0
    accepted = {}

    def test(i, options):
        nonlocal solved, attempts, exact, compiled
        for path in options:
            attempts += 1
            r = check(examples[i], path, rigc)
            compiled += r.compile_ok
            if r.oracle_ok:
                accepted[examples[i].record["prob_id"]] = path
                solved += 1
                exact += path == examples[i].gold
                return True
        return False

    torch.cuda.synchronize()
    start = time.perf_counter()
    pending, drafts = [], {}
    for i, puzzle in enumerate(puzzles):
        if mode == "shuffle":
            options = list(itertools.product(*(s.legal for s in puzzle.holes)))
            random.Random(f"{repeat}/{i}").shuffle(options)
            test(i, options[:budget])
            continue
        if mode != "off":
            drafts[i] = draft.rank(puzzle)
        if mode == "typed":
            test(i, program_tree(drafts[i], budget))
        elif mode != "first" or not test(i, program_tree(drafts[i], 1)):
            pending.append(i)
    encode_s = 0
    if pending:
        t = time.perf_counter()
        batch = [puzzles[i] for i in pending]
        scores = predict(policies[setting["policy"]], batch, extract(model, tok, batch))
        encode_s = time.perf_counter() - t
        for i, s in zip(pending, scores):
            paths = rank(s, drafts.get(i), mode, budget)
            test(i, paths[1:] if mode == "first" else paths)
    torch.cuda.synchronize()
    return {
        "seconds": time.perf_counter() - start,
        "solved": solved,
        "exact": exact,
        "attempts": attempts,
        "compiled": compiled,
        "prefills": len(pending),
        "model_s": encode_s,
        "accepted": accepted,
    }


def key(row):
    return f"{row['policy'] or 'rules'}/{row['mode']}/{row['budget']}"


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    from rigai.rigtrain.op_policy import extract, predict

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--rigc-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--per-family", type=int, default=32)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()
    if not torch.cuda.is_available() or min(args.per_family, args.steps, args.repeats) < 1:
        ap.error("Use a Colab GPU and positive budgets")
    out, rigc = args.out_dir, args.rigc_bin.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sets, skipped = fixtures(args.per_family, args.seed)
    report = {
        "args": vars(args),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "skipped": skipped,
        "rigc_sha256": hashlib.sha256(rigc.read_bytes()).hexdigest(),
        "families": {k: Counter(e.record["family"] for e in es) for k, es in sets.items()},
    }

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    print(report["families"], flush=True)
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModel.from_pretrained(
        args.base_model, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    model.requires_grad_(False)
    torch.cuda.synchronize()
    report["load_s"] = time.perf_counter() - start
    start = time.perf_counter()
    draft = TypedDraft()
    for e in sets["train"]:
        draft.observe(e.puzzle, e.gold, split=e.record["split"])
    report["draft_index_s"] = time.perf_counter() - start
    draft.save(out / "typed.json")
    start = time.perf_counter()
    train_x = extract(model, tok, [e.puzzle for e in sets["train"]])
    torch.cuda.synchronize()
    report["train_extract_s"] = time.perf_counter() - start
    policies, report["fit"] = fit(sets["train"], train_x, args.steps, range(3), out)
    save()
    for split in ("dev", "val"):
        examples = sets[split]
        puzzles = [e.puzzle for e in examples]
        embeddings = extract(model, tok, puzzles)
        predictions = {k: predict(heads, puzzles, embeddings) for k, heads in policies.items()}
        rows, cache = sweep(examples, predictions, [draft.rank(p) for p in puzzles], rigc)
        report[split] = {key(r): r for r in rows}
        with (out / f"{split}.jsonl").open("w") as f:
            for (i, path), stats in cache.items():
                print(json.dumps([examples[i].record["prob_id"], path, *stats]), file=f)
        if split == "dev":
            shortlist = [choose(rows)] + [
                choose([r for r in rows if r["mode"] == m]) for m in ("typed", "off", "first", "blend")
            ]
            shortlist.append(next(r for r in rows if key(r) == "fields-dense/off/1"))
            report["selected"] = list(dict.fromkeys(map(key, shortlist)))
        save()
        print(split, [(k, report[split][k]["solved"]) for k in report["selected"]], flush=True)

    # Separately measure the exhaustive ceiling with identical program spaces.
    finals = {k: report["dev"][k] for k in report["selected"]}
    for m in ("typed", "off", "first", "blend"):
        best = next(r for r in finals.values() if r["mode"] == m)
        full = {**best, "budget": 49}
        finals[key(full)] = full
    finals["rules/shuffle/49"] = {"mode": "shuffle", "budget": 49}
    report["live"] = {k: [] for k in finals}
    for repeat in range(args.repeats):
        order = list(finals)
        random.Random(repeat).shuffle(order)
        for k in order:
            r = live(sets["val"], finals[k], draft, policies, model, tok, rigc, repeat)
            (out / f"accepted-{repeat}-{k.replace('/', '-')}.json").write_text(json.dumps(r.pop("accepted")))
            report["live"][k].append(r)
            save()
            print(repeat, k, r, flush=True)
    report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save()


if __name__ == "__main__":
    main()
