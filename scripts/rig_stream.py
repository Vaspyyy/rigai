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
    search = parser.add_mutually_exclusive_group()
    search.add_argument(
        "--transfer",
        action="store_true",
        help="Try coupled scans and inferred memory before regular discovery",
    )
    search.add_argument(
        "--stateful",
        action="store_true",
        help="Infer memory only. Use a separate --archive for reusable memory rules",
    )
    search.add_argument(
        "--bank",
        action="store_true",
        help="Try inferred memory and combine promoted balance skills on a miss (128 trials, 64 questions)",
    )
    search.add_argument(
        "--language",
        action="store_true",
        help="Try a frozen bank followed by its independently promoted macro language",
    )
    search.add_argument(
        "--invent",
        action="store_true",
        help="Infer a two-register procedure and its branches from a trusted teacher",
    )
    parser.add_argument("--invent-depth", type=int, help="Access tree depth for --invent (default 4)")
    parser.add_argument("--invent-length", type=int, help="Diagnostic suffix length for --invent (default 8)")
    parser.add_argument("--archive", type=Path, help="Reuse a replay-checked discovery archive")
    parser.add_argument(
        "--no-practice",
        action="store_true",
        help="Disable practice, or just learned words in --language mode",
    )
    parser.add_argument("--practice-state", type=Path, help="Use a particular autonomous state directory")
    parser.add_argument("--learn", action="store_true", help="Admit this training task to --archive")
    parser.add_argument(
        "--budget",
        type=int,
        help="Regular discovery expansions (12,000) or --stateful transition trials (80,000)",
    )
    parser.add_argument(
        "--question-budget", type=int, help="Cap distinct --stateful teacher calls, including admission"
    )
    args = parser.parse_args()
    if (args.invent_depth is not None or args.invent_length is not None) and not args.invent:
        parser.error("Procedure settings require --invent")
    if args.invent and (not args.discover or args.learn or args.archive or args.budget is not None):
        parser.error("--invent requires --discover and uses its own practice state and --invent-depth")
    if args.no_practice and args.practice_state and not (args.language or args.invent):
        parser.error("--no-practice with --practice-state requires --language or --invent")
    if args.bank or args.language:
        from rigai.rigtrain import (
            bank_consolidation,
            bank_practice,
            bank_recall,
            bank_search,
        )

        if args.learn or args.archive:
            parser.error("Bank and language discovery use their own practice states")
        args.stateful = True
        if args.budget is None:
            args.budget = bank_search.TRIALS
        if args.question_budget is None:
            args.question_budget = bank_search.QUESTIONS
    if args.question_budget is not None and not (args.stateful or args.invent):
        parser.error("--question-budget requires --stateful")
    if args.discover is not None:
        from rigai.rigtrain import autonomy
        from rigai.rigtrain.discovery_library import Discoverer

        if args.answer is not None or args.check is not None:
            parser.error("--discover obtains observations from the teacher")
        if args.learn and args.transfer:
            parser.error("Choose --stateful or regular discovery to train an archive")
        if args.stateful and not (args.bank or args.language) and (args.no_practice or args.practice_state):
            parser.error("--stateful uses its own --archive, independent of arithmetic practice")
        backend = Discoverer
        if args.stateful:
            from rigai.rigtrain.state_library import Library

            backend = Library
        if args.budget is None:
            args.budget = 80000 if args.stateful else 12000
        if args.learn and args.archive is None:
            parser.error("--learn requires --archive")
        module, sep, name = args.discover.partition(":")
        if not (sep and name.isidentifier() and all(x.isidentifier() for x in module.split("."))):
            parser.error("Provide a trusted Python module:callable")
        try:
            # A teacher that prints diagnostics must not corrupt generated Rig.
            output = sys.stdout
            with redirect_stdout(sys.stderr):
                ask = getattr(importlib.import_module(module), name)
                if not callable(ask):
                    parser.error("Expected a callable teacher")
                if args.invent:
                    from rigai.rigtrain import growth, procedure
                    from rigai.rigtrain.interview_length import resize

                    depth = 4 if args.invent_depth is None else args.invent_depth
                    length = 8 if args.invent_length is None else args.invent_length
                    if min(depth, length) < 1 or depth + length > 30:
                        parser.error("Use positive depth and length with sum at most 30 for signed probes")
                    # Two continuations per history plus calibration and native admission.
                    calls = 2 * (2 ** (depth + 1) - 1) + len(procedure.CALIBRATION) + 2
                    if args.question_budget is not None and args.question_budget < calls:
                        parser.error(f"This depth requires up to {calls} calls including native admission")
                    policy = (
                        procedure.FIXED
                        if args.no_practice
                        else growth.policy(args.practice_state or growth.home(), args.rigc)
                    )
                    policy = resize(policy, length)
                    program = procedure.discover(ask, args.rigc, policy, depth=depth)
                    if program is None:
                        parser.exit(1, "No verified procedure. No code generated.\n")
                    print(json.dumps({"states": len(program.edges), "queries": calls}), file=sys.stderr)
                    print(program.source(), file=output, end="")
                    return
                if args.archive and (args.archive.exists() or not args.learn):
                    engine = backend.load(args.archive, args.rigc)
                else:
                    engine = backend(args.rigc)
                bank = None
                if not args.no_practice and not args.stateful:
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
                        from rigai.rigtrain.state_search import solve

                        result = solve(ask, args.rigc)
                        if result.plan is None:
                            print(
                                json.dumps({"memory_miss": result.reason, "queries": len(observations)}),
                                file=sys.stderr,
                            )
                if result is None or result.plan is None:
                    options = {"budget": args.budget}
                    if args.stateful:
                        options["question_budget"] = args.question_budget
                    else:
                        options["primitives"] = bank
                    if args.language:
                        from rigai.rigtrain import (
                            lex_practice,
                            lex_search,
                            word_memory,
                            word_service,
                        )

                        root = args.practice_state or lex_practice.home()
                        if (root / "memory.gz").exists():
                            notebook, archive = word_service.policy(root, args.rigc)
                            words = archive.words
                            result = word_service.solve(
                                ask,
                                args.rigc,
                                notebook=notebook,
                                archive=word_memory.Archive.build(()) if args.no_practice else archive,
                                **options,
                            )
                        else:
                            notebook, words = lex_practice.policy(root, args.rigc)
                            result = lex_search.solve(
                                ask,
                                args.rigc,
                                notebook=notebook,
                                definitions=() if args.no_practice else words,
                                **options,
                            )
                    elif args.bank:
                        notebook = bank_recall.Notebook(())
                        if not args.no_practice:
                            notebook = bank_consolidation.policy(
                                args.practice_state or bank_practice.home(), args.rigc
                            )
                        result = bank_recall.solve(ask, args.rigc, notebook=notebook, **options)
                    elif args.learn:
                        result = engine.learn(ask, split="train", **options)
                        if result.plan is not None:
                            engine.save(args.archive)
                    else:
                        result = engine.solve(ask, **options)
        except (ValueError, TypeError, KeyError, ImportError, AttributeError, OSError) as exc:
            parser.error(str(exc))
        print(
            json.dumps(
                {
                    "result": result.reason,
                    "queries": len(observations) if args.transfer else result.questions,
                    "trace": result.attempts,
                    **(
                        {"words": 0 if args.no_practice else len(words), "frozen_skills": len(notebook.known)}
                        if args.language
                        else {"skills": len(notebook.desk), "archived": len(notebook.archive)}
                        if args.bank
                        else {"controllers": len(engine.controllers)}
                        if args.stateful
                        else {"relations": len(engine.relations), "primitives": len(bank or ())}
                    ),
                }
            ),
            file=sys.stderr,
        )
        if result.plan is None:
            parser.exit(1, "No verified candidate. No code generated.\n")
        print(result.plan.source(), end="")
        return
    if (
        args.archive
        or args.learn
        or args.practice_state
        or args.no_practice
        or args.transfer
        or args.stateful
    ):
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
