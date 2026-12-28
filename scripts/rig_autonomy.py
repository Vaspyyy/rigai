"""Run finite CPU practice cycles. The timer invokes one cycle at a time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status", "pause", "resume", "rollback"))
    parser.add_argument("--state", type=Path, default=autonomy.home())
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    root = args.state
    try:
        if args.command == "run":
            if not 1 <= args.cycles <= 32:
                parser.error("--cycles must be between 1 and 32")
            for _ in range(args.cycles):
                print(json.dumps(autonomy.cycle(root, args.rigc)), flush=True)
            return
        if args.command == "pause":
            autonomy.pause(root)
        elif args.command == "resume":
            autonomy.resume(root)
        elif args.command == "rollback":
            autonomy.rollback(root, autonomy.compiler_id(args.rigc))
        print(json.dumps(autonomy.status(root, autonomy.compiler_id(args.rigc)), indent=2))
    except autonomy.Deferred as exc:
        print(json.dumps({"deferred": str(exc)}))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
