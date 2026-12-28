"""Manage autonomous macro induction for a frozen RigBank."""

import argparse
import json
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, bank_practice, lex_practice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "status", "audit", "replay", "pause", "resume", "rollback")
    )
    parser.add_argument("--state", type=Path, default=lex_practice.home())
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument(
        "--bank-state", type=Path, default=bank_practice.home(), help="Notebook frozen at initialization"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root, rigc = args.state, args.rigc
    try:
        if args.command in ("audit", "replay"):
            from rigai.rigtrain import lex_audit

            if not args.output:
                parser.error("Provide --output for audit or replay")
            if args.command == "audit":
                result = lex_audit.audit(root, rigc, args.output)
            else:
                result = lex_audit.replay(rigc, args.output)
        else:
            if args.output:
                parser.error("--output requires audit or replay")
            if args.command == "run":
                lex_practice.cycle(root, rigc, args.bank_state)
            if args.command == "pause":
                autonomy.pause(root)
            if args.command == "resume":
                autonomy.resume(root)
            if args.command == "rollback":
                lex_practice.rollback(root, rigc)
            result = lex_practice.status(root, rigc)
    except autonomy.Deferred as exc:
        if args.command != "run":
            parser.error(str(exc))
        result = {"deferred": str(exc)}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
