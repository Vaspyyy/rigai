#!/usr/bin/env python3
"""Priority 0 (§8.1 RigMutant): Audit all 9 RigInfer unit + Outer E2E oracles
and a stratified 20-task eval_dev_v3 sample for Weak Oracle Trap blind spots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rigai.compiler import default_rigc_bin
from rigai.rig_mutant import audit_oracle_with_rigmutant
from rigai.rig_source import replace_function_body
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    register_riginfer_oracles,
    run_riginfer_outer_oracle,
)
from rigai.tasks_v3_dev import build_dev_v3_suite


def _assemble_riginfer_reference() -> str:
    src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    for spec in RIGINFER_NODE_SPECS:
        src, _ = replace_function_body(src, spec.fn_name, RIGINFER_REFERENCE_BODIES[spec.fn_name])
    return src


def _select_stratified_dev_v3(n_total: int = 20) -> list[Any]:
    suite = build_dev_v3_suite("eval_dev_v3_rigmutant")
    by_stratum: dict[str, list[Any]] = {}
    for t in suite:
        if not t.reference_body or t.reference_body.strip() == "":
            continue
        # Only code-generation / repair / gpu tasks with executable oracles
        if t.category == "qa":
            continue
        by_stratum.setdefault(t.stratum, []).append(t)

    # Round-robin across strata in deterministic order
    strata = sorted(by_stratum.keys())
    selected: list[Any] = []
    idx = 0
    while len(selected) < n_total:
        added_any = False
        for s in strata:
            if len(selected) >= n_total:
                break
            items = by_stratum[s]
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="Run §8.1 RigMutant oracle integrity audit.")
    ap.add_argument("--out", default="results/phase35/exp205_rigmutant_audit.json")
    ap.add_argument("--max-mutants", type=int, default=64)
    ap.add_argument("--min-kill-rate", type=float, default=0.90)
    ap.add_argument("--dev-sample", type=int, default=20)
    ap.add_argument("--riginfer-only", action="store_true")
    args = ap.parse_args()

    register_riginfer_oracles()
    rb = default_rigc_bin()
    full_riginfer_src = _assemble_riginfer_reference()

    print("=== §8.1 RigMutant Audit: 9 RigInfer Unit Oracles ===", flush=True)
    riginfer_unit_reports: list[dict[str, Any]] = []
    for spec in RIGINFER_NODE_SPECS:
        rep = audit_oracle_with_rigmutant(
            original_source=full_riginfer_src,
            fn_name=spec.fn_name,
            verified_body=RIGINFER_REFERENCE_BODIES[spec.fn_name],
            check_name=spec.check_name,
            target_filename="riginfer_block.rig",
            rigc_bin=rb,
            max_mutants=args.max_mutants,
            min_kill_rate=args.min_kill_rate,
        )
        riginfer_unit_reports.append(rep.to_dict())
        flag = "PASS" if rep.passed_gate else "FAIL"
        print(
            f"  [{flag}] {spec.fn_name:30s} comp={rep.mutants_compiled:2d} "
            f"kill={rep.mutants_killed:2d} eq={rep.survivors_equivalent:2d} "
            f"non_eq={rep.survivors_non_equivalent:2d} uncl={rep.survivors_unclassified:2d} "
            f"raw={rep.raw_kill_rate*100:5.1f}% true={rep.true_kill_rate*100:5.1f}% ({rep.elapsed_ms:.0f}ms)",
            flush=True,
        )
        for s in rep.survivors:
            if s.classification != "likely_equivalent":
                print(f"      ! [{s.classification}] {s.disambiguation_ping}", flush=True)

    print("\n=== §8.1 RigMutant Audit: RigInfer Outer E2E Oracle (Per-Node Injection) ===", flush=True)
    riginfer_outer_reports: list[dict[str, Any]] = []

    def _outer_oracle_cb(rigc_bin_p: Path, mod_file: Path) -> bool:
        res = run_riginfer_outer_oracle(rigc_bin_p, mod_file, timeout_s=0.15)
        return bool(res.get("passed", False))

    for spec in RIGINFER_NODE_SPECS:
        rep = audit_oracle_with_rigmutant(
            original_source=full_riginfer_src,
            fn_name=spec.fn_name,
            verified_body=RIGINFER_REFERENCE_BODIES[spec.fn_name],
            check_name="riginfer-outer-e2e",
            target_filename="riginfer_block.rig",
            rigc_bin=rb,
            custom_oracle_fn=_outer_oracle_cb,
            max_mutants=min(args.max_mutants, 32),
            min_kill_rate=args.min_kill_rate,
        )
        riginfer_outer_reports.append(rep.to_dict())
        flag = "PASS" if rep.passed_gate else "FAIL"
        print(
            f"  [{flag}] outer<-{spec.fn_name:24s} comp={rep.mutants_compiled:2d} "
            f"kill={rep.mutants_killed:2d} eq={rep.survivors_equivalent:2d} "
            f"non_eq={rep.survivors_non_equivalent:2d} uncl={rep.survivors_unclassified:2d} "
            f"raw={rep.raw_kill_rate*100:5.1f}% true={rep.true_kill_rate*100:5.1f}% ({rep.elapsed_ms:.0f}ms)",
            flush=True,
        )
        for s in rep.survivors:
            if s.classification != "likely_equivalent":
                print(f"      ! [{s.classification}] {s.disambiguation_ping}", flush=True)

    dev_reports: list[dict[str, Any]] = []
    if not args.riginfer_only and args.dev_sample > 0:
        print(f"\n=== §8.1 RigMutant Audit: Stratified {args.dev_sample}-Task eval_dev_v3 Sample ===", flush=True)
        tasks = _select_stratified_dev_v3(args.dev_sample)
        for t in tasks:
            target_p = Path(t.order.source.target_file)
            src_text = target_p.read_text(encoding="utf-8")
            rep = audit_oracle_with_rigmutant(
                original_source=src_text,
                fn_name=t.order.scope.function_name,
                verified_body=t.reference_body,
                check_name=t.order.acceptance.check_name,
                target_filename=target_p.name,
                rigc_bin=rb,
                max_mutants=args.max_mutants,
                min_kill_rate=args.min_kill_rate,
            )
            d = rep.to_dict()
            d["task_id"] = t.task_id
            d["stratum"] = t.stratum
            dev_reports.append(d)
            flag = "PASS" if rep.passed_gate else "FAIL"
            print(
                f"  [{flag}] {t.task_id:28s} [{t.stratum:15s}] comp={rep.mutants_compiled:2d} "
                f"kill={rep.mutants_killed:2d} eq={rep.survivors_equivalent:2d} "
                f"non_eq={rep.survivors_non_equivalent:2d} uncl={rep.survivors_unclassified:2d} "
                f"true={rep.true_kill_rate*100:5.1f}% ({rep.elapsed_ms:.0f}ms)",
                flush=True,
            )
            for s in rep.survivors:
                if s.classification != "likely_equivalent":
                    print(f"      ! [{s.classification}] {s.disambiguation_ping}", flush=True)

    def _agg(reps: list[dict[str, Any]]) -> dict[str, Any]:
        tot_comp = sum(r["mutants_compiled"] for r in reps)
        tot_kill = sum(r["mutants_killed"] for r in reps)
        tot_eq = sum(r["survivors_equivalent"] for r in reps)
        tot_neq = sum(r["survivors_non_equivalent"] for r in reps)
        tot_uncl = sum(r["survivors_unclassified"] for r in reps)
        denom = tot_kill + tot_neq + tot_uncl
        return {
            "count": len(reps),
            "passed_gate": sum(1 for r in reps if r["passed_gate"]),
            "mutants_compiled": tot_comp,
            "mutants_killed": tot_kill,
            "survivors_equivalent": tot_eq,
            "survivors_non_equivalent": tot_neq,
            "survivors_unclassified": tot_uncl,
            "raw_kill_rate": round(tot_kill / tot_comp, 4) if tot_comp else 1.0,
            "true_kill_rate": round(tot_kill / denom, 4) if denom else 1.0,
            "total_elapsed_ms": round(sum(r["elapsed_ms"] for r in reps), 1),
        }

    payload = {
        "summary": {
            "riginfer_unit": _agg(riginfer_unit_reports),
            "riginfer_outer": _agg(riginfer_outer_reports),
            "dev_v3_sample": _agg(dev_reports) if dev_reports else None,
        },
        "riginfer_unit": riginfer_unit_reports,
        "riginfer_outer": riginfer_outer_reports,
        "dev_v3_sample": dev_reports,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== AGGREGATE SUMMARY ===", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
