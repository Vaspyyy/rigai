"""Can an isolated student learn the market that defeated zero-shot transfer?"""

from __future__ import annotations

import argparse
import copy
import json
import random
import secrets
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import (
    autonomy,
    bank_recall,
    lex_audit,
    lex_practice,
    lex_world,
    lexicon,
    tomorrow,
)
from rigai.rigtrain.verified_library import digest


def adapt(original, world, rigc, seed):
    """The learner gets only new practice oracles. No old problems or scores."""
    state = copy.deepcopy(original)
    rng = random.Random(seed)
    reports = []
    for _ in range(lex_world.LEVELS):
        autonomy.idle()
        if len(state["active"]["definitions"]) >= lexicon.MAX_WORDS:
            break
        draws = []

        def draw(draws=draws):
            # Only the first market is specified. The normal service chooses
            # the next lesson level or moves on after a rejection.
            value = world if not reports and not draws else rng.getrandbits(63)
            draws.append(value)
            return value

        report, retain = lex_practice.experiment(state, rigc, draw, lambda: None)
        lex_practice._advance(state, report, retain, draws)
        reports.append(report)
    return state, reports


def confirm(root, rigc, replay=False):
    autonomy.idle()
    folder = root / "adaptation"
    original = tomorrow.read(root / "freeze.gz")
    previous = tomorrow.read(root / "audit.gz")
    report = json.loads((root / "report.json").read_text())
    lex_audit._verify(original, rigc)
    if (
        digest(original) != report["freeze"]
        or digest(previous["panels"]) != report["audit"]
        or previous["seed"] != report["seed"]
    ):
        raise ValueError("Invalid parent audit")
    # The first draw of the old audit identified the unrelated market.
    world = random.Random(report["seed"]).getrandbits(63)
    if replay:
        saved = tomorrow.read(folder / "freeze.gz")
        seed = saved["practice_seed"]
    else:
        if folder.exists():
            raise ValueError("Adaptation already exists")
        seed = secrets.randbits(63)
    state, receipts = adapt(original["state"], world, rigc, seed)
    before = original["policies"]["learned"]
    after = lexicon.decode(state["active"]["definitions"])[0]
    policies = {"frozen": before, "adapted": after}
    frozen = {
        "parent": report["freeze"],
        "original_exam": report["audit"],
        "practice_seed": seed,
        "source": digest(Path(__file__).read_text()),
        "state": state,
        "reports": receipts,
        "policies": policies,
    }
    if replay:
        if digest(saved) != digest(frozen):
            raise ValueError("Adaptation drift")
        exam = tomorrow.read(folder / "audit.gz")
        exam_seed = exam["seed"]
    else:
        folder.mkdir(parents=True, exist_ok=False)
        tomorrow.save(folder / "freeze.gz", frozen)
        exam_seed = secrets.randbits(63)
    exclude = lex_audit._excluded(original) | lex_audit._excluded(frozen)
    exclude.update(p["signature"] for panel in previous["panels"].values() for p in panel)
    autonomy.idle()
    notebook = bank_recall.Notebook.load(state["base"])
    tasks = lex_world.exam(world, lex_world.LEVELS, exam_seed, "audit", lex_audit.TASKS, exclude)
    pairs = lex_practice.compare(tasks, notebook, policies, rigc, exam_seed + 1000, lambda: None)
    scores = lex_audit._summarize(pairs)
    result = {
        "freeze": digest(frozen),
        "audit": digest(pairs),
        "seed": exam_seed,
        "scores": scores,
        "words": [len(before), len(after)],
        "attempts": [r["summary"] for r in receipts],
    }
    if replay:
        if digest(pairs) != digest(exam["pairs"]) or result != json.loads(
            (folder / "report.json").read_text()
        ):
            raise ValueError("Different adaptation results")
        return {"verified": True, "audit": digest(pairs)}
    tomorrow.save(folder / "audit.gz", {"seed": exam_seed, "pairs": pairs})
    autonomy._atomic(folder / "report.json", json.dumps(result, indent=2).encode() + b"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    print(json.dumps(confirm(args.root, args.rigc, args.replay), indent=2))
