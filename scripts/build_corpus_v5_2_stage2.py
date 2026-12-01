#!/usr/bin/env python3
"""Assemble Stage-2 `data/rig_sft_v5.2_stage2.jsonl` (high-density RLEF + v5_hard + clarify-balanced mix).

Combines (all strictly verified against `FORBIDDEN_EVAL_NAMES_V3`, 0% eval overlap):
  1. `data/rig_sft_v5_hard.jsonl` (~11,865 hard int_bit/cfg_loop/mem_ptr/float_std + Upgrade-1 repairs)
  2. Mined On-Policy Student RLEF Attempt-2 repair trajectories (`rig_rlef_7b_v5.jsonl` + `rig_rlef_1.5b_v5.jsonl`, upweighted 4x!)
  3. Mined On-Policy Verified RFT solutions (`rig_rft_7b_v5.jsonl` + `rig_rft_1.5b_v5.jsonl`, upweighted 2x!)
  4. Stratified base `data/rig_sft_v5.jsonl` (12,000 diverse GPU kernel / SIMD / std / repair / clarify records, with ALL clarify + clear contrast pairs preserved 2x!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    recs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            fn = r.get("fn_name", "")
            assert fn not in FORBIDDEN_EVAL_NAMES_V3, f"Eval leak blocked: {fn}"
            recs.append(r)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rig_sft_v5.2_stage2.jsonl")
    ap.add_argument("--base-sample", type=int, default=12000)
    ap.add_argument("--rlef-repeat", type=int, default=4)
    ap.add_argument("--rft-repeat", type=int, default=2)
    ap.add_argument("--clarify-repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base_all = _load_jsonl(ROOT / "data" / "rig_sft_v5.jsonl")
    hard_all = _load_jsonl(ROOT / "data" / "rig_sft_v5_hard.jsonl")
    rft_7b = _load_jsonl(ROOT / "data" / "rig_rft_7b_v5.jsonl")
    rlef_7b = _load_jsonl(ROOT / "data" / "rig_rlef_7b_v5.jsonl")
    rft_15b = _load_jsonl(ROOT / "data" / "rig_rft_1.5b_v5.jsonl")
    rlef_15b = _load_jsonl(ROOT / "data" / "rig_rlef_1.5b_v5.jsonl")

    # Preserve ALL clarify + clear-twin contrast records from base, and sample general base records cleanly
    clar_recs = [r for r in base_all if r.get("subkind") == "clarify" or "clar" in r.get("family", "")]
    other_base = [r for r in base_all if r.get("subkind") != "clarify" and "clar" not in r.get("family", "")]
    rng.shuffle(other_base)
    base_keep = other_base[: args.base_sample]

    combined: list[dict[str, Any]] = []
    combined.extend(base_keep)
    for _ in range(args.clarify_repeat):
        combined.extend(clar_recs)
    combined.extend(hard_all)

    # Deduplicate RFT by fn_name (prefer 7B)
    rft_by_fn: dict[str, dict[str, Any]] = {}
    for r in rft_15b + rft_7b:
        rft_by_fn[r["fn_name"]] = r
    rft_uniq = list(rft_by_fn.values())
    for _ in range(args.rft_repeat):
        combined.extend(rft_uniq)

    rlef_all = rlef_7b + rlef_15b
    for _ in range(args.rlef_repeat):
        combined.extend(rlef_all)

    rng.shuffle(combined)
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in combined:
            assert r.get("fn_name", "") not in FORBIDDEN_EVAL_NAMES_V3
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    subs = Counter(r.get("subkind", "?") for r in combined)
    print(
        f"[v5.2_stage2 DONE] total={len(combined)} -> {out_p}\n"
        f"  base={len(base_keep)} clarify_x{args.clarify_repeat}={len(clar_recs)*args.clarify_repeat} "
        f"hard={len(hard_all)} rft_uniq={len(rft_uniq)}x{args.rft_repeat} rlef={len(rlef_all)}x{args.rlef_repeat}\n"
        f"  subkinds={dict(subs)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
