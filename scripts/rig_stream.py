"""Print distinguishing inputs, or lower a trusted implementation's observed outputs to Rig."""

import argparse
import json
import sys
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, StreamCatalog


def packed(value):
    try:
        result = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a JSON array") from exc
    if not isinstance(result, list):
        raise argparse.ArgumentTypeError("Expected a JSON array")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--answer", type=packed, help="packed output on the nine input pairs")
    parser.add_argument("--check", type=packed, help="packed output on the additional stress input")
    args = parser.parse_args()
    if args.answer is None:
        if args.check is not None:
            parser.error("--check requires --answer")
        print(json.dumps({"answer": WITNESS, "check": CROSS_CHECK}, indent=2))
        return
    try:
        plan = StreamCatalog(args.rigc).identify(args.answer, args.check)
    except ValueError as exc:
        parser.error(str(exc))
    if plan is None:
        parser.exit(1, "No matching stream program. No code generated.\n")
    print(f"Unique within the stream grammar only. {plan}", file=sys.stderr)
    print(plan.source(), end="")


if __name__ == "__main__":
    main()
