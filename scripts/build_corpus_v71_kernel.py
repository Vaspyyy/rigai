#!/usr/bin/env python3
"""Build and verify Corpus v7.1-Kernel: SFT in three formats plus the executable RLVR bank.

CPU only, no GPU. With `--verify` (the default) every generated problem is checked with:
  - the eval guard (`FORBIDDEN_EVAL_NAMES_V4`, `riginfer_*`, engine kernel names) and a
    structural comparison with the 18 RigInfer references and the Split-KV kernel,
  - `rigc --stack-guard` and its multi-case native / `cpu_dispatch` oracle (reference passes,
    stub fails),
  - `spirv-val --target-env vulkan1.2` for every `kernel fn`,
  - a lossless `v4_wire` and `v4_wire_v2` round trip that is compiled and run again.

The split is by whole algorithmic family: the validation files contain only families that
never appear in the training files.

Outputs (`data/` is gitignored, the manifest under `results/rsi/` is tracked):
  data/rig_sft_v71_kernel_{v3,v4,v4w2}_{train,val}.jsonl
  data/rig_rlvr_bank_v71_kernel.jsonl
  results/rsi/v71_kernel_curriculum_manifest.json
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

from rigai.compiler import get_rigc_git_revision
from rigai.kernel_curriculum_v71 import (
    ALL_FAMILIES,
    CATEGORIES,
    EVAL_SIMILARITY_LIMIT,
    PROMPT_VERSIONS,
    TRAIN_FAMILIES,
    VAL_FAMILIES,
    WAVE2_RIGC,
    KernelProblemSpecV71,
    build_v71_sft_records,
    family_summary,
    generate_v71_specs,
    mutation_audit_spec,
    split_specs,
    summarize_mutation_audit,
    verify_v71_problem_spec,
)
from rigai.rig_wire_v2 import measure_wire_v2_compression

DEFAULT_TOKENIZER = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
_FMT_TAG = {"v3_compact": "v3", "v4_wire": "v4", "v4_wire_v2": "v4w2"}


def _verify_worker(item: tuple[KernelProblemSpecV71, str]) -> dict[str, Any]:
    spec, rigc_s = item
    return verify_v71_problem_spec(spec, rigc_bin=Path(rigc_s), verify_stub_fails=True)


def _audit_worker(item: tuple[KernelProblemSpecV71, str]) -> dict[str, Any]:
    spec, rigc_s = item
    return mutation_audit_spec(spec, rigc_bin=Path(rigc_s))


def _sft_worker(item: tuple[KernelProblemSpecV71, str]) -> dict[str, list[dict[str, Any]]]:
    spec, rigc_s = item
    return {pv: build_v71_sft_records(spec, prompt_version=pv, rigc_bin=Path(rigc_s)) for pv in PROMPT_VERSIONS}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and verify the v7.1-Kernel family-disjoint curriculum (CPU only)")
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--per-family", type=int, default=16, help="Problems per family (25 families)")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=4, help="CPU workers (keep gentle: other jobs share the machine)")
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True,
                    help="Compile and oracle-verify every problem (and spirv-val every kernel)")
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-rlvr", type=Path, default=Path("data/rig_rlvr_bank_v71_kernel.jsonl"))
    ap.add_argument("--manifest", type=Path, default=Path("results/rsi/v71_kernel_curriculum_manifest.json"))
    ap.add_argument("--audit-per-family", type=int, default=4,
                    help="Problems per family in the oracle mutation audit (0 disables it)")
    ap.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOKENIZER,
                    help="Optional HF tokenizer.json for exact BPE counts (a deterministic proxy is always reported)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    specs = generate_v71_specs(seed=args.seed, per_family=args.per_family)
    train, val = split_specs(specs)
    print(
        f"[v7.1-kernel] {len(specs)} problems in {len(ALL_FAMILIES)} families "
        f"({len(TRAIN_FAMILIES)} train / {len(VAL_FAMILIES)} val); rigc = {args.rigc_bin}",
        flush=True,
    )

    results: dict[str, dict[str, Any]] = {}
    if args.verify:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for res in ex.map(_verify_worker, [(s, str(args.rigc_bin)) for s in specs]):
                results[res["prob_id"]] = res
        failures = [r for r in results.values() if not r["ok"]]
        if failures:
            print(f"[v7.1-kernel] ERROR: {len(failures)}/{len(specs)} problems failed verification", file=sys.stderr)
            for f in failures[:20]:
                print("  FAIL:", f["prob_id"], "|", f["error"][:300], file=sys.stderr)
            return 1
        print(f"[v7.1-kernel] verified {len(specs)}/{len(specs)} in {time.perf_counter() - t0:.1f}s", flush=True)

    # How hard is it to pass an oracle with a wrong body? Mutate the references and count.
    audit: dict[str, Any] | None = None
    if args.verify and args.audit_per_family > 0:
        seen: dict[str, int] = {}
        sample = []
        for s in specs:
            if seen.get(s.family, 0) < args.audit_per_family:
                seen[s.family] = seen.get(s.family, 0) + 1
                sample.append(s)
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            audit = summarize_mutation_audit(list(ex.map(_audit_worker, [(s, str(args.rigc_bin)) for s in sample])))
        print(f"[v7.1-kernel] oracle mutation audit: {audit['killed']}/{audit['mutants']} mutants killed "
              f"({audit['kill_rate']:.1%}) on {audit['problems']} problems", flush=True)

    # SFT in three formats, split by family, plus the RLVR bank (no reference bodies).
    sft: dict[tuple[str, str], list[dict[str, Any]]] = {(pv, sp): [] for pv in PROMPT_VERSIONS for sp in ("train", "val")}
    subkinds: dict[str, Counter[str]] = {pv: Counter() for pv in PROMPT_VERSIONS}
    bug_kinds: dict[str, Counter[str]] = {pv: Counter() for pv in PROMPT_VERSIONS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for spec, by_pv in zip(specs, ex.map(_sft_worker, [(s, str(args.rigc_bin)) for s in specs])):
            for pv, recs in by_pv.items():
                sft[(pv, spec.split)].extend(recs)
                for rec in recs:
                    subkinds[pv][rec["subkind"]] += 1
                    if rec.get("bug_kind"):
                        bug_kinds[pv][rec["bug_kind"]] += 1

    outputs: dict[str, str] = {}
    for (pv, sp), rows in sft.items():
        path = args.out_dir / f"rig_sft_v71_kernel_{_FMT_TAG[pv]}_{sp}.jsonl"
        _write_jsonl(path, rows)
        outputs[f"sft_{pv}_{sp}"] = str(path)
    rlvr = [s.to_rlvr_record() for s in specs]
    _write_jsonl(args.out_rlvr, rlvr)
    outputs["rlvr_bank"] = str(args.out_rlvr)

    # Leak check on what was actually written: no val family in a train file and vice versa.
    for (pv, sp), rows in sft.items():
        fams = {r["family"] for r in rows}
        wrong = fams & (VAL_FAMILIES if sp == "train" else TRAIN_FAMILIES)
        if wrong:
            print(f"[v7.1-kernel] ERROR: {pv}/{sp} contains families of the other split: {sorted(wrong)}", file=sys.stderr)
            return 1

    bodies = [(s.reference_body, s.header_text()) for s in specs]
    compression = {"bpe_proxy": measure_wire_v2_compression(bodies)}
    if args.tokenizer_json and args.tokenizer_json.is_file():
        from rigai.riginfer_backend import Qwen2BPETokenizer

        compression["qwen2_bpe"] = measure_wire_v2_compression(bodies, Qwen2BPETokenizer(args.tokenizer_json))

    fam_table = family_summary(specs)
    for fam, row in fam_table.items():
        sims = [results[s.prob_id]["eval_similarity"] for s in specs if s.family == fam and s.prob_id in results]
        row["max_eval_similarity"] = max(sims) if sims else None
    lines = [r["body_lines"] for r in rlvr]
    kernels = [s for s in specs if s.is_kernel]

    manifest = {
        "curriculum": "v7.1-Kernel (diverse family-disjoint: sub-byte quantisation, descriptor structs, stable reductions, FP16 strided caches, tree/scan control flow, Vulkan 1.2 kernels)",
        "rigc_bin": str(args.rigc_bin),
        "rigc_revision": get_rigc_git_revision(args.rigc_bin),
        "seed": args.seed,
        "per_family": args.per_family,
        "verified": bool(args.verify),
        "total_candidates": len(specs),
        "verified_problems": len(results) if args.verify else 0,
        "pass_rate": 1.0 if args.verify else None,
        "families": len(ALL_FAMILIES),
        "train_families": sorted(TRAIN_FAMILIES),
        "val_families": sorted(VAL_FAMILIES),
        "train_val_family_overlap": sorted(TRAIN_FAMILIES & VAL_FAMILIES),
        "train_problems": len(train),
        "val_problems": len(val),
        "categories": {c: sorted(f.family for f in ALL_FAMILIES if f.category == c) for c in CATEGORIES},
        "family_table": fam_table,
        "phrasing_styles": dict(Counter(s.phrasing for s in specs)),
        "body_lines": {"min": min(lines), "max": max(lines), "mean": round(sum(lines) / len(lines), 1)},
        "kernel_problems": len(kernels),
        "spirv_val_verified_kernels": sum(1 for s in kernels if results.get(s.prob_id, {}).get("spirv_val_ok")),
        "wire_v1_roundtrip_verified": sum(1 for r in results.values() if r.get("roundtrip_v1_ok")),
        "wire_v2_roundtrip_verified": sum(1 for r in results.values() if r.get("roundtrip_v2_ok")),
        "eval_guard": {
            "name_guard": "FORBIDDEN_EVAL_NAMES_V4 + riginfer_* + engine kernel names: 0 violations",
            "structure_guard": f"opcode-sequence similarity to the 18 RigInfer references and the Split-KV kernel must stay below {EVAL_SIMILARITY_LIMIT}",
            "max_eval_similarity": max((r["eval_similarity"] for r in results.values()), default=None),
        },
        "oracle_mutation_audit": audit,
        "sft_records": {pv: {sp: len(sft[(pv, sp)]) for sp in ("train", "val")} for pv in PROMPT_VERSIONS},
        "sft_subkinds": {pv: dict(subkinds[pv]) for pv in PROMPT_VERSIONS},
        "repair_bug_kinds": {pv: dict(sorted(bug_kinds[pv].items())) for pv in PROMPT_VERSIONS},
        "rlvr_bank_records": len(rlvr),
        "rlvr_bank_by_split": dict(Counter(r["split"] for r in rlvr)),
        "wire_v2_compression": compression,
        "outputs": outputs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    brief = {k: manifest[k] for k in (
        "verified", "total_candidates", "verified_problems", "families", "train_problems", "val_problems",
        "kernel_problems", "spirv_val_verified_kernels", "wire_v2_roundtrip_verified", "body_lines",
        "sft_records", "rlvr_bank_records", "elapsed_s",
    )}
    print(json.dumps(brief, indent=2))
    print(f"[v7.1-kernel] manifest written to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
