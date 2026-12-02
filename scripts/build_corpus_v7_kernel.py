#!/usr/bin/env python3
"""Build & Verify Corpus v7-Kernel (SFT `v3_compact` + `v4_wire`) & RLVR Bank v7-Kernel.

100% CPU-verifiable — ZERO GPU usage! Every problem is independently verified against:
  - Unified Wave 2 `rigc` compilation (`--stack-guard`),
  - `spirv-val --target-env vulkan1.2` (for every GPU `kernel fn`),
  - Exact multi-case native / `std/kcpu.rig` `cpu_dispatch` numerical oracle,
  - Lossless `Rig-Wire` (`v4_wire`) round-trip execution,
  - Stub-failure check (for fresh tasks) / slow-baseline equivalence check (for optimization pairs),
  - Strict anti-leakage guard (`FORBIDDEN_EVAL_NAMES_V4` + zero `riginfer_*` + zero engine kernel names).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rigai.kernel_curriculum import (
    KernelProblemSpec,
    build_sft_records_for_spec,
    generate_kernel_curriculum_specs,
    guard_curriculum_fn_name,
    verify_kernel_problem_spec,
)

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")


def _verify_worker(item: tuple[KernelProblemSpec, str]) -> tuple[KernelProblemSpec, dict[str, Any]]:
    spec, rigc_s = item
    res = verify_kernel_problem_spec(spec, rigc_bin=Path(rigc_s), verify_stub_fails=True)
    return spec, res


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & verify v7-Kernel specialized GPU/inference curriculum (CPU-only)")
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--per-archetype", type=int, default=18, help="Instances per archetype (11 generators -> 11*N problems)")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--workers", type=int, default=4, help="CPU workers (keep gentle if other agents run)")
    ap.add_argument("--out-sft-v3", type=Path, default=Path("data/rig_sft_v7_kernel_v3.jsonl"))
    ap.add_argument("--out-sft-v4", type=Path, default=Path("data/rig_sft_v7_kernel_v4.jsonl"))
    ap.add_argument("--out-rlvr", type=Path, default=Path("data/rig_rlvr_bank_v7_kernel.jsonl"))
    ap.add_argument("--manifest", type=Path, default=Path("results/rsi/v7_kernel_curriculum_manifest.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    specs = generate_kernel_curriculum_specs(seed=args.seed, per_archetype=args.per_archetype)
    print(f"[v7-kernel] Generated {len(specs)} candidate specs across 5 families; verifying on {args.rigc_bin} ...", flush=True)

    verified_specs: list[KernelProblemSpec] = []
    failures: list[dict[str, Any]] = []
    spirv_validated = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for spec, res in ex.map(_verify_worker, [(s, str(args.rigc_bin)) for s in specs]):
            if res["ok"]:
                verified_specs.append(spec)
                if res.get("spirv_val_ok"):
                    spirv_validated += 1
            else:
                failures.append(res)

    if failures:
        print(f"[v7-kernel] ERROR: {len(failures)}/{len(specs)} failed verification!", file=sys.stderr)
        for f in failures[:10]:
            print("  FAIL:", f, file=sys.stderr)
        return 1

    # Export SFT v3_compact, SFT v4_wire, and RLVR executable bank
    sft_v3: list[dict[str, Any]] = []
    sft_v4: list[dict[str, Any]] = []
    rlvr_recs: list[dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    sub_v3_counts: Counter[str] = Counter()
    sub_v4_counts: Counter[str] = Counter()

    for spec in verified_specs:
        guard_curriculum_fn_name(spec.fn_name)
        fam_counts[spec.family] += 1
        arch_counts[spec.archetype] += 1
        rlvr_recs.append(spec.to_rlvr_record())
        r3 = build_sft_records_for_spec(spec, prompt_version="v3_compact", rigc_bin=args.rigc_bin)
        r4 = build_sft_records_for_spec(spec, prompt_version="v4_wire", rigc_bin=args.rigc_bin)
        for rec in r3:
            sub_v3_counts[rec["subkind"]] += 1
        for rec in r4:
            sub_v4_counts[rec["subkind"]] += 1
        sft_v3.extend(r3)
        sft_v4.extend(r4)

    for p, rows in ((args.out_sft_v3, sft_v3), (args.out_sft_v4, sft_v4), (args.out_rlvr, rlvr_recs)):
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "curriculum": "v7-Kernel (Specialized GPU Subgroups, FP16 Storage, Q4/AVX2/GA104 GEMV, Flash-Decoding & HW Opt Rewrites)",
        "rigc_bin": str(args.rigc_bin),
        "seed": args.seed,
        "verified_problems": len(verified_specs),
        "total_candidates": len(specs),
        "pass_rate": 1.0,
        "spirv_val_verified_kernels": spirv_validated,
        "wire_roundtrip_verified": len(verified_specs),
        "families": dict(fam_counts),
        "archetypes": dict(arch_counts),
        "sft_v3_compact_records": len(sft_v3),
        "sft_v3_subkinds": dict(sub_v3_counts),
        "sft_v4_wire_records": len(sft_v4),
        "sft_v4_subkinds": dict(sub_v4_counts),
        "rlvr_bank_records": len(rlvr_recs),
        "outputs": {
            "sft_v3_compact": str(args.out_sft_v3),
            "sft_v4_wire": str(args.out_sft_v4),
            "rlvr_bank": str(args.out_rlvr),
        },
        "eval_guard": "FORBIDDEN_EVAL_NAMES_V4 + non-riginfer_* + non-engine-kernels (0% overlap verified)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
