"""Manage isolated CPU practice for stateful arithmetic and replay a frozen audit."""

import argparse
import json
import time
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, bank_consolidation, tomorrow
from rigai.rigtrain import bank_practice as bank
from rigai.rigtrain import bank_school as school


def practice(root, rigc):
    """Retry a stalled curriculum after a rest proportional to the failed batch."""
    with autonomy._lock(root):
        if (root / "paused").exists():
            raise autonomy.Deferred("Bank practice paused")
        state = bank_consolidation._load(root, rigc)
        if state["stalls"] >= bank.STALL_LIMIT:
            path = root / "state.gz"
            first = root / "rounds" / f"{state['cycles'] - state['stalls'] + 1:08d}.gz"
            last = path.stat().st_mtime
            rest = max(0, last - first.stat().st_mtime) if first.exists() else 0
            if time.time() < last + rest:
                raise autonomy.Deferred("Cooling down after unsuccessful practice")
            autonomy.idle()
            state["stalls"] = 0
            tomorrow.save(path, state)
    return bank_consolidation.cycle(root, rigc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "run",
            "status",
            "pause",
            "resume",
            "rollback",
            "reset-teacher",
            "replay-teacher",
            "audit",
            "replay",
        ),
    )
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--state", type=Path, default=bank.home())
    parser.add_argument("--output", type=Path, help="Fresh audit directory, or existing directory to replay")
    args = parser.parse_args()
    root, rigc = args.state, args.rigc
    try:
        if args.command in ("audit", "replay"):
            from rigai.rigtrain import bank_audit, bank_memory_audit

            if not args.output:
                parser.error("Provide --output for audit or replay")
            if args.command == "audit":
                if "memory" in bank_consolidation._load(root, rigc):
                    prior = Path(__file__).resolve().parents[1] / "results/rig_curriculum/confirmation"
                    exclude = bank_memory_audit.exclusions(prior) if prior.is_dir() else ()
                    result = bank_memory_audit.audit(root, rigc, args.output, exclude)
                else:
                    result = bank_audit.audit(root, rigc, args.output)
            else:
                version = tomorrow.read(args.output / "freeze.gz")["version"]
                audit = bank_memory_audit if "memory" in version else bank_audit
                result = audit.replay(rigc, args.output)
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
                practice(root, rigc)
            if args.command == "reset-teacher":
                school.reset(root, rigc)
            result = bank_consolidation.status(root, rigc)
            if args.command == "replay-teacher":
                autonomy.idle()
                filename = f"{result['cycles']:08d}.gz"
                result = bank_consolidation.replay(
                    tomorrow.read(root / "school" / filename), tomorrow.read(root / "rounds" / filename), rigc
                )
    except autonomy.Deferred as exc:
        if args.command != "run":
            parser.error(str(exc))
        result = {"deferred": str(exc)}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
