"""Freeze an incumbent, close a practice window, or independently recheck the native submissions."""

import argparse
import json
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, tomorrow


def describe(report):
    scores = report["panel"]["all"]
    delta = scores["practice"]
    summary = {
        "result": report["verdict"],
        "completed_cycles": report["cycles"],
        "generations": [report["from"], report["to"]],
        "challenges": scores["size"],
        "correct": [scores["scores"][s]["correct"] for s in ("frozen", "practiced")],
        "wrong": scores["scores"]["practiced"]["wrong"],
        "gained": len(delta["gained"]),
        "lost": len(delta["lost"]),
        "transfer": report["panel"]["transfer"]["scores"]["practiced"]["correct"],
        "practice_seconds": report["practice_seconds"],
    }
    if "deployed_practice" in scores:
        paired = scores["deployed_practice"]
        names = ("deployed_frozen", "deployed_practiced", "two_static", "three_static")
        summary["transfer_search"] = {
            "correct": {k: scores["scores"][k]["correct"] for k in names},
            "seconds": {k: scores["scores"][k]["seconds"] for k in names},
            "wrong": scores["scores"]["deployed_practiced"]["wrong"],
            "gained": len(paired["gained"]),
            "lost": len(paired["lost"]),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "close", "replay", "status"))
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--state", type=Path, default=autonomy.home())
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--unit", type=int, default=12, help="Groups of 18 challenges at freeze time")
    parser.add_argument(
        "--exclude", type=Path, action="append", default=[], help="Earlier match or autonomy audit"
    )
    parser.add_argument("--out", type=Path, help="Output for a read-only replay")
    args = parser.parse_args()
    folder = args.match
    try:
        if args.command == "freeze":
            start = tomorrow.freeze(
                args.state, args.rigc, folder, unit=args.unit, exclude=tomorrow.exclusions(args.exclude)
            )
            print(
                json.dumps(
                    {
                        "generation": start["generation"],
                        "cycle": start["cycle"],
                        "timestamp": start["timestamp"],
                        "match": str(folder),
                    }
                )
            )
            return
        if args.command == "status":
            if (folder / "report.json").is_file():
                summary = describe(json.loads((folder / "report.json").read_bytes()))
            else:
                start = tomorrow.read(folder / "start.gz")
                summary = {
                    "frozen": start["timestamp"],
                    "generation": start["generation"],
                    "cycle": start["cycle"],
                    "closed": (folder / "end.gz").is_file(),
                }
            print(json.dumps(summary, indent=2))
            return
        if args.command == "close":
            autonomy.idle()
            report = tomorrow.match(args.state, args.rigc, folder)
            out = folder / "report.json"
        else:
            report = tomorrow.replay(folder, args.rigc)
            expected = folder / "report.json"
            if expected.is_file() and json.loads(expected.read_bytes()) != report:
                raise ValueError("Published report differs from the native audit")
            out = args.out
        if out:
            autonomy._atomic(out, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
        print(json.dumps(describe(report), indent=2))
    except autonomy.Deferred as exc:
        parser.exit(75, f"Deferred. {exc}\n")


if __name__ == "__main__":
    main()
