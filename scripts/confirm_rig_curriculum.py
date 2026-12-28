"""Repeat the frozen teacher comparison on new classrooms and unused update laws."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bench_rig_curriculum as trial

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy, tomorrow
from rigai.rigtrain.verified_library import digest


def confirm(root, rigc, workers, *, replay):
    autonomy.idle()
    folder = root / "confirmation"
    base = tomorrow.read(root / "freeze.gz")
    previous = tomorrow.read(root / "audit.gz")
    earlier = json.loads((root / "report.json").read_text())
    if (
        digest(base) != earlier["freeze"]
        or digest(previous["graded"]) != earlier["audit"]
        or base["version"] != trial.version(rigc)
    ):
        raise ValueError("Invalid parent experiment")
    exclude = set(base["excluded"])
    exclude.update(p["signature"] for group in previous["graded"] for panel in group.values() for p in panel)
    if replay:
        original = tomorrow.read(folder / "freeze.gz")
        seed = original["catalog_seed"]
    else:
        if folder.exists():
            raise ValueError("Confirmation already exists")
        seed = secrets.randbits(63)
    groups = trial._prepare(base["records"], base["starts"], seed, rigc, workers)
    frozen = {
        "parent": earlier["freeze"],
        "excluded": sorted(exclude),
        "records": base["records"],
        "catalog_seed": seed,
        "groups": groups,
        "protocol": digest(Path(__file__).read_text()),
    }
    if replay:
        if digest(original) != digest(frozen):
            raise ValueError("Different confirmation notebooks")
        audit = tomorrow.read(folder / "audit.gz")
        exam = audit["seed"]
    else:
        folder.mkdir()
        tomorrow.save(folder / "freeze.gz", frozen)
        exam = secrets.randbits(63)
    autonomy.idle()
    graded = trial._exam(frozen, exam, rigc, workers)
    report = trial.summarize(frozen, exam, graded)
    # The first audit suggested using equal weights. Test that hypothesis
    # here, counting it as a new comparison on these classrooms only.
    classes = [
        [
            {
                **p,
                "scores": {
                    **p["scores"],
                    "teacher": p["scores"]["fixed_weight"],
                    "calibrated": p["scores"]["teacher"],
                },
            }
            for name in trial.PANELS
            for p in group[name]
        ]
        for group in graded
    ]
    report["equal_weight_against"] = {
        name: trial._paired(classes, name) for name in ("calibrated", "original", "frequency")
    }
    if replay:
        if digest(graded) != digest(audit["graded"]) or digest(report) != digest(
            json.loads((folder / "report.json").read_text())
        ):
            raise ValueError("Confirmation replay diverged")
    else:
        tomorrow.save(folder / "audit.gz", {"seed": exam, "graded": graded})
        autonomy._atomic(folder / "report.json", json.dumps(report, indent=2).encode() + b"\n")
    return {"verified": replay, "tasks": report["tasks"], "audit": report["audit"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        print(json.dumps(confirm(args.root, args.rigc, pool, replay=args.replay)))
