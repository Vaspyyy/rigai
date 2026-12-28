"""Manage isolated CPU practice for stateful arithmetic and replay a frozen audit."""

import argparse
import json
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy
from rigai.rigtrain import bank_practice as bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "status", "pause", "resume", "rollback", "audit", "replay")
    )
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--state", type=Path, default=bank.home())
    parser.add_argument("--output", type=Path, help="Fresh audit directory, or existing directory to replay")
    args = parser.parse_args()
    root, rigc = args.state, args.rigc
    try:
        if args.command in ("audit", "replay"):
            from rigai.rigtrain import bank_audit

            if not args.output:
                parser.error("Provide --output for audit or replay")
            if args.command == "audit":
                result = bank_audit.audit(root, rigc, args.output)
            else:
                result = bank_audit.replay(rigc, args.output)
        else:
            if args.output:
                parser.error("--output requires audit or replay")
            if args.command == "pause":
                autonomy.pause(root)
            if args.command == "resume":
                autonomy.resume(root)
            if args.command == "rollback":
                bank.rollback(root, rigc)
            if args.command == "run":
                bank.cycle(root, rigc)
            result = bank.status(root, rigc)
    except autonomy.Deferred as exc:
        if args.command != "run":
            parser.error(str(exc))
        result = {"deferred": str(exc)}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
