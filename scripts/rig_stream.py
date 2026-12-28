"""Print distinguishing inputs, or lower a trusted implementation's observed outputs to Rig."""

import argparse
import importlib
import json
import sys
from contextlib import redirect_stdout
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
    mode.add_argument(
        "--discover",
        metavar="MODULE:CALLABLE",
        help="Run an explicitly trusted Python teacher in this process and synthesize a Rig program",
    )
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Try coupled scans with a broad library, then learned fragments, before regular discovery",
    )
    parser.add_argument("--archive", type=Path, help="Reuse a replay-checked discovery archive")
    practice = parser.add_mutually_exclusive_group()
    practice.add_argument("--no-practice", action="store_true", help="Ignore autonomous search primitives")
    practice.add_argument("--practice-state", type=Path, help="Use a particular autonomous state directory")
    parser.add_argument("--learn", action="store_true", help="Admit this training task to --archive")
    parser.add_argument(
        "--budget",
        type=int,
        default=12000,
        help="Expansions for regular discovery, including fallback after --transfer",
    )
    args = parser.parse_args()
    if args.discover is not None:
        from rigai.rigtrain import autonomy
        from rigai.rigtrain.discovery_library import Discoverer

        if args.answer is not None or args.check is not None:
            parser.error("--discover obtains observations from the teacher")
        if args.learn and args.transfer:
            parser.error("--learn archives relational traces only and cannot be combined with --transfer")
        if args.learn and args.archive is None:
            parser.error("--learn requires --archive")
        module, sep, name = args.discover.partition(":")
        if not (sep and name.isidentifier() and all(x.isidentifier() for x in module.split("."))):
            parser.error("Provide a trusted Python module:callable")
        try:
            # A teacher that prints diagnostics must not corrupt generated Rig.
            with redirect_stdout(sys.stderr):
                ask = getattr(importlib.import_module(module), name)
                if not callable(ask):
                    parser.error("Expected a callable teacher")
                if args.archive and (args.archive.exists() or not args.learn):
                    engine = Discoverer.load(args.archive, args.rigc)
                else:
                    engine = Discoverer(args.rigc)
                bank = None
                if not args.no_practice:
                    try:
                        bank = autonomy.load_policy(args.practice_state or autonomy.home(), engine.compiler)
                    except (ValueError, TypeError, KeyError, OSError) as exc:
                        print(f"Practice inactive. {exc}", file=sys.stderr)
                result = None
                observations = {}
                if args.transfer:
                    from rigai.rigtrain.induction import _observe
                    from rigai.rigtrain.transfer_bank import deployment, portfolio

                    teacher = ask

                    def ask(rows):
                        if rows not in observations:
                            observations[rows] = _observe(teacher, rows)
                        return observations[rows]

                    result = portfolio(ask, args.rigc, deployment(bank))
                    if result.plan is None:
                        print(
                            json.dumps({"transfer_miss": result.reason, "queries": result.questions}),
                            file=sys.stderr,
                        )
                if result is None or result.plan is None:
                    if args.learn:
                        result = engine.learn(ask, split="train", budget=args.budget, primitives=bank)
                        if result.plan is not None:
                            engine.save(args.archive)
                    else:
                        result = engine.solve(ask, budget=args.budget, primitives=bank)
        except (ValueError, TypeError, ImportError, AttributeError, OSError) as exc:
            parser.error(str(exc))
        print(
            json.dumps(
                {
                    "result": result.reason,
                    "queries": len(observations) if args.transfer else result.questions,
                    "trace": result.attempts,
                    "relations": len(engine.relations),
                    "primitives": len(bank or ()),
                }
            ),
            file=sys.stderr,
        )
        if result.plan is None:
            parser.exit(1, "No verified candidate. No code generated.\n")
        print(result.plan.source(), end="")
        return
    if args.archive or args.learn or args.practice_state or args.no_practice or args.transfer:
        parser.error("Archive and practice options require --discover")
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
