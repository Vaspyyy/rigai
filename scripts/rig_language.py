"""Manage autonomous macro induction for a frozen RigBank."""

import argparse
import json
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, bank_practice, lex_practice, tomorrow, word_service


def rescore(output, exclude):
    """Report within-panel comparisons on update laws absent from earlier exams."""
    from rigai.rigtrain import bank_products, lex_audit
    from rigai.rigtrain.verified_library import digest

    def checked(folder):
        report = json.loads((folder / "report.json").read_text())
        pairs = tomorrow.read(folder / "audit.gz")["pairs"]
        if report["audit"] != digest(pairs) or report["tasks"] != len(pairs):
            raise ValueError("Audit mismatch")
        if len({p["signature"] for p in pairs}) != len(pairs) or any(
            p["signature"] != bank_products.signature(bank_practice._restore(p["problem"]).update)
            for p in pairs
        ):
            raise ValueError("Invalid audit signatures")
        return pairs

    seen = {p["signature"] for folder in exclude for p in checked(folder)}
    pairs = checked(output)
    fresh = [p for p in pairs if p["signature"] not in seen]
    if not fresh:
        raise ValueError("No unseen laws")
    return {
        "audit": digest(pairs),
        "excluded": len(pairs) - len(fresh),
        "tasks": len(fresh),
        "fresh": digest(fresh),
        "scores": lex_audit._summarize(fresh),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "status", "audit", "replay", "rescore", "pause", "resume", "rollback")
    )
    parser.add_argument("--state", type=Path, default=lex_practice.home())
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument(
        "--bank-state", type=Path, default=bank_practice.home(), help="Notebook frozen at initialization"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--exclude", type=Path, action="append", help="Exclude prior word audits when rescoring"
    )
    args = parser.parse_args()
    if args.exclude and args.command != "rescore":
        parser.error("--exclude requires rescore")
    root, rigc = args.state, args.rigc
    try:
        if args.command == "rescore":
            if not (args.output and args.exclude):
                parser.error("Provide --output and --exclude with rescore")
            result = rescore(args.output, args.exclude)
        elif args.command in ("audit", "replay"):
            from rigai.rigtrain import lex_audit, word_audit

            if not args.output:
                parser.error("Provide --output for audit or replay")
            if args.command == "audit":
                module = word_audit if (root / "memory.gz").exists() else lex_audit
                result = module.audit(root, rigc, args.output)
            else:
                module = word_audit if "storage" in tomorrow.read(args.output / "freeze.gz") else lex_audit
                result = module.replay(rigc, args.output)
        else:
            if args.output:
                parser.error("--output requires audit or replay")
            if args.command == "run":
                word_service.cycle(root, rigc, args.bank_state)
            if args.command == "pause":
                autonomy.pause(root)
            if args.command == "resume":
                autonomy.resume(root)
            if args.command == "rollback":
                word_service.rollback(root, rigc)
            result = word_service.status(root, rigc)
    except autonomy.Deferred as exc:
        if args.command != "run":
            parser.error(str(exc))
        result = {"deferred": str(exc)}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
