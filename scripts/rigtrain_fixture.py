"""Small family-disjoint Colab integration workload. Not the historical v7.4 corpus."""

import argparse
import json
from pathlib import Path

from ablate_v73_iterative import build_base_user_prompt

from rigai.kernel_curriculum_v71 import generate_v71_specs
from rigai.workers import system_prompt_for_version


def build(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    specs = generate_v71_specs(
        per_family=4, families=("scan_argsel", "scan_prefix", "scan_mask_compact", "scan_top2")
    )
    groups = {"train": [], "val": [], "bank": []}
    for spec in specs:
        rec = spec.to_rlvr_record()
        rec.pop("reference_body", None)
        groups["bank"].append(rec)
        messages = [
            {"role": "system", "content": system_prompt_for_version("v3_compact")},
            {"role": "user", "content": build_base_user_prompt(rec, rec["stub_body"])},
            {"role": "assistant", "content": "```rig\n" + spec.reference_body.strip() + "\n```"},
        ]
        groups[spec.split].append({"messages": messages})
    for name, rows in groups.items():
        (path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
