"""Print distinguishing inputs, or lower a trusted implementation's observed outputs to Rig."""

import argparse
import json
import sys
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.atlas import Atlas
from rigai.rigtrain.behavior import CROSS_CHECK, WITNESS, StreamCatalog, execute
from rigai.rigtrain.induction import from_examples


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compose", action="store_true", help="Search all pipelines up to depth four")
    mode.add_argument(
        "--interview", action="store_true", help="Read JSON array replies on stdin. Queries go to stderr."
    )
    args = parser.parse_args()
    if args.interview:
        if args.answer is not None or args.check is not None:
            parser.error("--interview reads all answers from stdin")
        observed = {}

        def ask(rows):
            print(json.dumps({"input": rows}), file=sys.stderr, flush=True)
            observed[rows] = packed(input())
            return observed[rows]

        try:
            decision = list(Atlas().query(ask, stress=True, challenge=True))[-1]
        except (ValueError, EOFError, argparse.ArgumentTypeError) as exc:
            parser.error(f"Invalid observation: {exc}")
        emit(parser, args.rigc, decision.plan, observed)
        return
    if args.answer is None:
        if args.check is not None:
            parser.error("--check requires --answer")
        print(json.dumps({"answer": WITNESS, "check": CROSS_CHECK}, indent=2))
        return
    if args.compose:
        if args.check is None:
            parser.error("--compose requires both --answer and --check")
        observed = {WITNESS: args.answer, CROSS_CHECK: args.check}
        try:
            result = from_examples(observed)
        except ValueError as exc:
            parser.error(str(exc))
        emit(parser, args.rigc, result.plan, observed)
        return
    try:
        plan = StreamCatalog(args.rigc).identify(args.answer, args.check)
    except ValueError as exc:
        parser.error(str(exc))
    if plan is None:
        parser.exit(1, "No matching stream program. No code generated.\n")
    print(f"Unique within the stream grammar only. {plan}", file=sys.stderr)
    print(plan.source(), end="")


def emit(parser, rigc, plan, observed):
    if plan is None:
        parser.exit(1, "No matching pipeline. No code generated.\n")
    actual = execute(plan, tuple(observed), rigc)
    if actual != tuple(map(tuple, observed.values())):
        parser.exit(1, "Native observations disagree. No code generated.\n")
    print(f"Candidate {plan.key} matched {len(observed)} examples. Verify on fresh inputs.", file=sys.stderr)
    print(plan.source(), end="")


if __name__ == "__main__":
    main()
