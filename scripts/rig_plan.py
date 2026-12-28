"""Query a trusted stream implementation over stdin and emit a checked candidate on stdout."""

import argparse
import gzip
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.atlas import Atlas
from rigai.rigtrain.reasoning import calibrate, resolve


def interview(rows):
    print(json.dumps({"input": rows}), file=sys.stderr, flush=True)
    answer = json.loads(input())
    if not isinstance(answer, list):
        raise TypeError("Expected a JSON array")
    return answer


def propose(args, ask):
    if args.mode == "atlas":
        return resolve(Atlas(), ask, args.rigc, challenge=args.challenge)

    from fit_rigquality import digest

    from rigai.rigtrain.planner import load_backbone, load_head, predict_plan, solve

    with gzip.open(args.scores) as f:
        scores = json.load(f)
    digest_head = digest(args.head)
    run = next((x for x in scores["runs"].values() if x["weights"] == digest_head), None)
    if (
        run is None
        or scores["runtime"]["base"] != [digest(f) for f in sorted(args.base.glob("*.safetensors"))]
        or scores["runtime"]["adapters"] != [digest(f / "adapter_model.safetensors") for f in args.adapters]
    ):
        raise ValueError("Model weights do not match the calibration archive")
    model, tok = load_backbone(args.base, args.adapters)
    head = load_head(args.head, model.device)
    if args.mode in ("compile", "simulate", "retries"):
        return solve(
            model,
            tok,
            head,
            args.prompt,
            ask,
            args.rigc,
            branch="fast" if args.mode == "retries" else "plan",
            strategy=args.mode,
            threshold=None if args.mode == "retries" else calibrate(run["predictions"]["dev"]["fast"]),
        )
    return resolve(
        Atlas(),
        ask,
        args.rigc,
        challenge=args.challenge,
        selective=args.mode == "select",
        predict=lambda: predict_plan(model, tok, head, args.prompt, direct=args.mode == "direct"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument(
        "--mode",
        choices=("atlas", "direct", "guided", "select", "compile", "simulate", "retries"),
        default="atlas",
    )
    parser.add_argument(
        "--challenge",
        action=argparse.BooleanOptionalAction,
        help="Ask a third question on ambiguous index matches (default for atlas)",
    )
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapters", type=Path, nargs="+")
    parser.add_argument("--head", type=Path)
    parser.add_argument("--scores", type=Path, default=Path("results/rigplan/scores.json.gz"))
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if args.challenge is None:
        args.challenge = args.mode == "atlas"
    neural = (args.base, args.adapters, args.head, args.prompt)
    if args.mode == "atlas" and any(neural):
        parser.error("Choose a neural mode to use a model or prompt")
    if args.mode != "atlas" and not all(neural):
        parser.error("Neural modes require --base, --adapters, --head and --prompt")
    if args.challenge and args.mode in ("compile", "simulate", "retries"):
        parser.error("Only indexed modes support --challenge")
    try:
        with redirect_stdout(sys.stderr):
            result = propose(args, interview)
    except (ValueError, TypeError, EOFError, OSError) as exc:
        parser.error(str(exc))
    if result.plan is None:
        parser.exit(1, "No matching program. No code generated.\n")
    print(
        json.dumps(
            {
                "candidate": result.plan.key,
                "predicted_effects": result.symbols,
                "native": result.native,
                "matched_examples_only": True,
            }
        ),
        file=sys.stderr,
    )
    print(result.plan.source(), end="")


if __name__ == "__main__":
    main()
