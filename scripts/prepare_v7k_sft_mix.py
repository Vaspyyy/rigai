#!/usr/bin/env python3
"""Prepare eval-guarded `v7-Kernel` + General Rig Replay SFT mixes for P2 Nano specialization.

Mixes 100% of verified `v7-Kernel` records (~70%) with a stratified, strictly `eval_guard`-clean
replay sample (~30%) from prior general Rig SFT corpora (`v6` for `v4_wire`, `v5.2` for `v3_compact`)
to prevent catastrophic forgetting on general Rig / Stage-1 tasks while strictly guaranteeing ZERO
eval leakage (`FORBIDDEN_EVAL_NAMES_V4` + non-`riginfer_*` + non-engine-kernels).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rigai.kernel_curriculum import guard_curriculum_fn_name


def _load_and_guard(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        fn = rec.get("fn_name", "")
        if fn:
            guard_curriculum_fn_name(fn)
        rows.append(rec)
    return rows


def _sample_stratified_replay(path: Path, n_target: int, seed: int) -> list[dict[str, Any]]:
    """Reservoir-free deterministic stratified sampling across `family` with strict eval guarding."""
    rng = random.Random(seed)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_eval = 0
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            fn = rec.get("fn_name", "")
            if fn:
                try:
                    guard_curriculum_fn_name(fn)
                except ValueError:
                    skipped_eval += 1
                    continue
            fam = str(rec.get("family", "general"))
            by_fam[fam].append(rec)

    fams = sorted(by_fam.keys())
    for fam in fams:
        rng.shuffle(by_fam[fam])

    chosen: list[dict[str, Any]] = []
    idx = 0
    while len(chosen) < n_target:
        progressed = False
        for fam in fams:
            bucket = by_fam[fam]
            if idx < len(bucket):
                chosen.append(bucket[idx])
                progressed = True
                if len(chosen) >= n_target:
                    break
        if not progressed:
            break
        idx += 1

    print(
        f"  Replay from {path.name}: sampled {len(chosen)} across {len(fams)} families "
        f"(blocked_eval={skipped_eval})",
        flush=True,
    )
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser(description="Build eval-guarded v7-Kernel + replay SFT mixes")
    ap.add_argument("--replay-n", type=int, default=320, help="General Rig replay examples per mix (~30 pct)")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--v7k-v4", type=Path, default=Path("data/rig_sft_v7_kernel_v4.jsonl"))
    ap.add_argument("--v7k-v3", type=Path, default=Path("data/rig_sft_v7_kernel_v3.jsonl"))
    ap.add_argument(
        "--replay-v4",
        type=Path,
        default=Path("/home/ransom/.t3/projects/rigai/data/rig_sft_v6.jsonl"),
    )
    ap.add_argument(
        "--replay-v3",
        type=Path,
        default=Path("/home/ransom/.t3/projects/rigai/data/rig_sft_v5.2_stage2.jsonl"),
    )
    ap.add_argument("--out-v4", type=Path, default=Path("data/rig_sft_v7k_mix_v4.jsonl"))
    ap.add_argument("--out-v3", type=Path, default=Path("data/rig_sft_v7k_mix_v3.jsonl"))
    args = ap.parse_args()

    for label, v7_p, rep_p, out_p in [
        ("v4_wire", args.v7k_v4, args.replay_v4, args.out_v4),
        ("v3_compact", args.v7k_v3, args.replay_v3, args.out_v3),
    ]:
        print(f"[{label}] Loading & guarding {v7_p} ...", flush=True)
        v7_rows = _load_and_guard(v7_p)
        rep_rows = _sample_stratified_replay(rep_p, args.replay_n, args.seed + (0 if label == "v4_wire" else 17))
        # Normalize records to consistent keys and shuffle deterministically
        combined: list[dict[str, Any]] = []
        for r in v7_rows:
            combined.append(
                {
                    "source": "v7_kernel",
                    "family": r.get("family", ""),
                    "subkind": r.get("subkind", ""),
                    "fn_name": r.get("fn_name", ""),
                    "messages": r["messages"],
                }
            )
        for r in rep_rows:
            combined.append(
                {
                    "source": "general_replay",
                    "family": r.get("family", ""),
                    "subkind": r.get("subkind", ""),
                    "fn_name": r.get("fn_name", ""),
                    "messages": r["messages"],
                }
            )
        rng = random.Random(args.seed + (101 if label == "v4_wire" else 202))
        rng.shuffle(combined)

        # Final verification pass over EVERY single output row
        for row in combined:
            if row["fn_name"]:
                guard_curriculum_fn_name(row["fn_name"])

        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for row in combined:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        src_counts = Counter(r["source"] for r in combined)
        print(f"[{label}] Wrote {len(combined)} guarded records to {out_p} ({dict(src_counts)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
