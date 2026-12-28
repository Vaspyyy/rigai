"""Practice procedure discovery, summarize equal-budget growth or replay a study."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, growth, tomorrow
from rigai.rigtrain.verified_library import digest


def report(root, rigc):
    state = growth.load(root, rigc)
    groups = {}
    for i in range(1, state["cycles"] + 1):
        receipt = tomorrow.read(root / "rounds" / f"{i:08d}.gz")
        if receipt["number"] != i or receipt["version"] != state["version"]:
            raise ValueError("Mismatched round")
        budget = receipt["budget"]
        group = groups.setdefault(digest(budget), {"budget": budget, "rounds": [], "totals": {}})
        s = receipt["summary"]
        row = {"cycle": i, "accepted": s["accepted"], "generation": receipt["elected"]["generation"]}
        group["rounds"].append(row)
        for role in ("exam", "transfer", "switching"):
            data = s[role]
            scores = data["scores"]
            fields = {k: v["correct"] for k, v in scores.items()}
            fields.update({key: data[key] for key in ("n", "warm_gain", "cold_gain", "gain_difference")})
            fields.update(
                wrong=scores["active"]["wrong"],
                gains=scores["active"]["gains"],
                losses=scores["active"]["losses"],
            )
            row[role] = fields
            totals = group["totals"].setdefault(role, {})
            for key, n in fields.items():
                totals[key] = totals.get(key, 0) + n
    return {"cycles": state["cycles"], "groups": list(groups.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "status", "report", "replay", "rollback", "pause", "resume")
    )
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--state", type=Path, default=growth.home())
    parser.add_argument("--rounds", type=int)
    defaults = asdict(growth.Budget())
    for name, value in defaults.items():
        parser.add_argument("--" + name, type=int, help=f"Practice budget (default {value})")
    args = parser.parse_args()
    root, rigc = args.state, args.rigc
    overrides = {key: getattr(args, key) for key in defaults if getattr(args, key) is not None}
    if args.command != "run" and (overrides or args.rounds is not None):
        parser.error("Budget options require run")
    if args.rounds is not None and args.rounds < 1:
        parser.error("Positive round count required")
    try:
        if args.command == "report":
            result = report(root, rigc)
        elif args.command == "replay":
            result = growth.replay(root, rigc)
        else:
            if args.command == "pause":
                autonomy.pause(root)
            if args.command == "resume":
                autonomy.resume(root)
            if args.command == "rollback":
                growth.rollback(root, rigc)
            if args.command == "run":
                for _ in range(args.rounds or 1):
                    growth.cycle(root, rigc, growth.Budget(**overrides))
            result = growth.status(root, rigc)
    except autonomy.Deferred as exc:
        if args.command != "run":
            parser.error(str(exc))
        result = {"deferred": str(exc)}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
