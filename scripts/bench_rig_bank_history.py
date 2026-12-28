"""Score earlier proposals on the same frozen audit. This never updates the live policy."""

import argparse
import json
from functools import cache
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, bank_audit, bank_practice, bank_search, tomorrow
from rigai.rigtrain.verified_library import digest


def history(root, rigc):
    frozen = tomorrow.read(root / "freeze.gz")
    report = json.loads((root / "report.json").read_text())
    audit = tomorrow.read(root / "audit.gz")
    if (
        frozen["version"] != bank_audit._version(rigc)
        or digest(frozen) != report["freeze"]
        or digest(audit["panels"]) != report["pairs"]
        or audit["seed"] != report["seed"]
    ):
        raise ValueError("Check the original bank experiment and compiler")
    practiced = bank_search.decode(frozen["policies"]["practiced"])

    @cache
    def score(name, j, policy):
        case = audit["panels"][name][j]
        if not policy:
            return case["scores"]["empty"]
        if policy == practiced:
            return case["scores"]["practiced"]
        trial = report["seed"] + 1000 * (list(bank_audit.PANELS).index(name) + 1) + j
        return bank_practice.attempt(bank_practice._restore(case["problem"]), policy, rigc, trial)

    rows = []
    for record in frozen["practice"]:
        skills = bank_search.decode(record["proposal"])
        parent = bank_search.decode(record["parent"]["skills"])
        scores = {}
        for name in bank_audit.PANELS:
            autonomy.idle()
            pairs = [
                {"scores": {"before": score(name, j, parent), "after": score(name, j, skills)}}
                for j in range(len(audit["panels"][name]))
            ]
            totals = bank_practice.totals(pairs)["after"]
            scores[name] = {
                "solved": totals["correct"],
                "wrong": totals["wrong"],
                "gains": sum(bank_practice.wins(p) for p in pairs),
                "losses": sum(bank_practice.wins(p, "after", "before") for p in pairs),
            }
        rows.append(
            {
                "cycle": record["cycle"],
                "parent": record["parent"]["generation"],
                "accepted": record["summary"]["accepted"],
                "proposed_size": len(skills),
                "reused_in_lessons": sum(
                    "acquired" in p and p["problem"]["update"][2] in record["parent"]["skills"]
                    for p in record["practice"]
                ),
                "panels": scores,
            }
        )
    return {"freeze": report["freeze"], "history": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    print(json.dumps(history(args.root, args.rigc), indent=2))
