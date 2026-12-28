"""Test whether longer questions help a frozen interview at fixed teacher calls."""

import argparse
import json
import secrets
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, growth, procedure_exam
from rigai.rigtrain.interview_length import resize
from rigai.rigtrain.verified_library import digest


def measure(root, rigc, seeds):
    policy = growth.policy(root, rigc)
    budget = growth.Budget()
    sizes = (4, 8, 16)
    variants = {str(n): resize(policy, n) for n in sizes}
    cost = budget.cost()
    rows = {str(n): cost["rows"] + (cost["calls"] - 2) * (n - len(policy.first)) for n in sizes}
    result = {
        "version": growth.version(rigc),
        "policy": vars(policy),
        "seeds": seeds,
        "calls": cost["calls"],
        "rows": rows,
    }
    for role, seed in seeds.items():
        autonomy.idle()
        tasks = procedure_exam.panel(seed, 128, budget.depth, role)
        pairs = growth.grade(tasks, variants, budget.depth, rigc, lambda: None)
        scores = {name: growth.compare(pairs, "4", name) for name in variants}
        result[role] = {"n": len(pairs), "scores": scores, "pairs": digest(pairs)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    output = args.state / "lengths.json"
    if args.replay:
        report = json.loads(output.read_text())
        seeds = report["seeds"]
    else:
        seeds = {role: secrets.randbits(63) for role in ("exam", "transfer", "switching")}
    result = measure(args.state, args.rigc, seeds)
    if args.replay:
        if result != report:
            raise ValueError("Interview replay drift")
        print("Verified", digest(report))
    else:
        with output.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
        print(result)


if __name__ == "__main__":
    main()
