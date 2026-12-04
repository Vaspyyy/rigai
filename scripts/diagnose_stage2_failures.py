#!/usr/bin/env python3
"""P1a — Diagnose All 9 `RigInfer` Stage-2 Functions on Live `RigInfer` `v3_gpu_splitkv`.

Runs Tier 1 (`Rai3-1.5B-v6-RLVR`, `v4_wire`) and Tier 2 (`Rai2-7B-v5.2`, `v3_compact`) on our
promoted `v3_gpu_splitkv` engine (ZERO `llama-server`) and captures an exact failure taxonomy for
every Stage-2 function:
  - Raw model text + decoded body,
  - Exact compiler diagnostic (`rigc` JSON error / unknown opcode / type mismatch / syntax),
  - `spirv-val` diagnostic (for GPU kernel `riginfer_k_rwt_q4_gemv`),
  - Exact numerical oracle failure summary (for compiling bodies that fail semantics),
  - Categorized root cause bucket (`unknown_isa_op`, `type_mismatch`, `ssa_or_cfg_error`,
    `semantic_numerical_mismatch`, `truncation_or_format`, `passed`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rigai.compiler import VerifierInfraError, compile_rig
from rigai.oracles import run_oracle
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.puny import FeatureSpec, NodeBrief, PunyOrchestrator
from rigai.rig_source import replace_function_body
from rigai.riginfer_backend import Qwen2BPETokenizer, RigInferWorker
from rigai.riginfer_stage2 import (
    RIGINFER_STAGE2_FIXTURE,
    RIGINFER_STAGE2_NODE_SPECS,
    RIGINFER_STAGE2_REFERENCE_BODIES,
    validate_rig_spirv,
)
from rigai.rsi_promote import RuntimeRegistry, check_pulse_quiet

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")
WAVE2_RIGVK = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigvk")
DEFAULT_TOK = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
DEFAULT_15B = Path("checkpoints/rwtm/rai3_1.5b_v6_rlvr.rwtm")
DEFAULT_7B = Path("checkpoints/rwtm/rai2_7b_v73_wiseft.rwtm")
DEFAULT_REG = Path("checkpoints/riginfer_registry")


def _classify_error(comp_ok: bool, comp_err: str, oracle_ok: bool, oracle_sum: str, raw_text: str) -> str:
    if comp_ok and oracle_ok:
        return "passed"
    if not raw_text.strip() or comp_err == "empty_parsed_body":
        return "truncation_or_format"
    if comp_err.startswith("splice_error:"):
        return "wire_decode_or_format"
    if not comp_ok:
        low = comp_err.lower()
        if any(k in low for k in ("unknown_op", "unknown op", "undef_op", "not_in_kernel", "kernel_only", "unknown_type", "unknown type", "undef_fn")):
            return "unknown_isa_op_or_type"
        if any(k in low for k in ("type_mismatch", "bad_type", "expected type", "got_type", "expected_type", "sig_mismatch")):
            return "type_mismatch"
        if any(k in low for k in ("redefined_value", "undef_value", "undef_block", "dominat", "kernel_cfg", "syntax", "spirv", "expected_", "missing_terminator")):
            return "ssa_or_cfg_error"
        return "compile_other"
    return "semantic_numerical_mismatch"


def _diagnose_one(
    worker: RigInferWorker,
    tier_label: str,
    spec_node: Any,
    feature_spec: FeatureSpec,
    puny: PunyOrchestrator,
    assembled_deps_src: str,
    rigc_bin: Path,
) -> dict[str, Any]:
    m = re.search(rf"((?:kernel )?fn {spec_node.fn_name}\(.*?\n\}})", assembled_deps_src, flags=re.DOTALL)
    assert m is not None
    fsrc = m.group(1)
    hdr = fsrc.split("{", 1)[0].strip()
    dep_sigs = []
    for d in spec_node.deps:
        dm = re.search(rf"((?:kernel )?fn {d}\([^\n]+)", assembled_deps_src)
        if dm:
            dep_sigs.append(dm.group(1).rstrip("{").strip())
    nb = NodeBrief(
        spec_node.fn_name,
        spec_node.concise_brief,
        spec_node.check_name,
        spec_node.deps,
        spec_node.acceptance_desc,
    )
    contract = puny.compile_contract_for_node(feature_spec, nb, hdr, tuple(dep_sigs))
    wo = WorkOrder(
        order_id=f"diag_{tier_label}_{spec_node.fn_name}",
        source=SourceIdentity("dev", "7af3215", RIGINFER_STAGE2_FIXTURE.name, spec_node.fn_name, "0" * 64),
        scope=ScopeSpec(
            spec_node.fn_name,
            spec_node.params,
            spec_node.ret,
            spec_node.effects,
            is_kernel=spec_node.is_kernel,
        ),
        contract=contract,
        acceptance=AcceptanceSpec(spec_node.check_name, spec_node.acceptance_desc),
        budget=BudgetSpec(1, 60.0),
    )
    ctx = WorkerContext(wo, hdr, fsrc, tuple(dep_sigs), (), 1)
    cand = worker.propose(ctx)
    body = cand.body.strip() if cand.body else ""

    comp_ok = False
    comp_err = ""
    spv_ok: bool | None = None
    oracle_ok = False
    oracle_sum = ""

    if not body:
        comp_err = "empty_parsed_body"
    else:
        try:
            patched, _ = replace_function_body(assembled_deps_src, spec_node.fn_name, body)
        except Exception as exc:
            comp_err = f"splice_error: {exc}"
            patched = ""
        if patched:
            with tempfile.TemporaryDirectory(prefix=f"diag_{spec_node.fn_name}_") as td:
                p = Path(td) / RIGINFER_STAGE2_FIXTURE.name
                p.write_text(patched, encoding="utf-8")
                if spec_node.is_kernel:
                    spv = validate_rig_spirv(patched, rigc_bin=rigc_bin, stem=spec_node.fn_name)
                    spv_ok = spv.compile_ok and spv.spirv_val_ok
                    comp_ok = spv_ok
                    comp_err = "" if spv_ok else str(spv.error)[:400]
                else:
                    c = compile_rig(rigc_bin, p, Path(td) / "bin", stack_guard=True, timeout_s=5.0)
                    # Note: module has no main; check oracle directly which wraps main!
                    err_low = c.stderr_raw.lower()
                    comp_ok = c.ok or ("no main" in err_low or "no_main" in err_low or "missing_main" in err_low)
                    if not comp_ok:
                        comp_err = c.stderr_raw.strip()[:400]
                # Run actual unit oracle when compile/spirv passed (or catch compile errors raised by driver)
                if comp_ok:
                    try:
                        ores = run_oracle(spec_node.check_name, rigc_bin, p, p.name, timeout_s=8.0)
                        oracle_ok = ores.passed
                        oracle_sum = ores.summary[:400]
                        if not oracle_ok and not comp_err and ("compile" in oracle_sum.lower() or '{"err":' in oracle_sum):
                            comp_ok = False
                            comp_err = oracle_sum
                        elif oracle_ok:
                            comp_ok = True
                    except VerifierInfraError as exc:
                        comp_ok = False
                        oracle_ok = False
                        comp_err = str(exc)[:400]
                    except Exception as exc:
                        oracle_ok = False
                        oracle_sum = f"oracle_exception: {exc}"[:400]

    bucket = _classify_error(comp_ok, comp_err, oracle_ok, oracle_sum, cand.raw_text)
    return {
        "fn_name": spec_node.fn_name,
        "tier": tier_label,
        "is_kernel": spec_node.is_kernel,
        "bucket": bucket,
        "compile_ok": comp_ok,
        "spirv_ok": spv_ok,
        "oracle_ok": oracle_ok,
        "compile_err": comp_err,
        "oracle_summary": oracle_sum,
        "prompt_tokens": cand.usage.prompt_tokens,
        "completion_tokens": cand.usage.completion_tokens,
        "decode_tok_s": cand.usage.decode_tok_s,
        "raw_text_preview": cand.raw_text[:500],
        "parsed_body_preview": body[:500],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Diagnose all 9 RigInfer Stage-2 nodes on promoted RigInfer GPU")
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--rigvk-bin", type=Path, default=WAVE2_RIGVK)
    ap.add_argument("--registry-dir", type=Path, default=DEFAULT_REG)
    ap.add_argument("--model-15b", type=Path, default=DEFAULT_15B)
    ap.add_argument("--model-7b", type=Path, default=DEFAULT_7B)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--out", type=Path, default=Path("results/rsi/stage2_failure_taxonomy.json"))
    args = ap.parse_args()

    quiet, msg = check_pulse_quiet()
    if not quiet:
        print(f"GPU/CPU currently busy ({msg}); run when VRAM is available.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    reg = RuntimeRegistry(args.registry_dir)
    tok = Qwen2BPETokenizer(args.tokenizer)
    puny = PunyOrchestrator(rigc_bin=args.rigc_bin)
    fspec = FeatureSpec(
        feature_id="riginfer_stage2_diag",
        goal="RigInfer Stage-2 diagnostic",
        module_path=RIGINFER_STAGE2_FIXTURE,
        nodes=tuple(
            NodeBrief(s.fn_name, s.concise_brief, s.check_name, s.deps, s.acceptance_desc)
            for s in RIGINFER_STAGE2_NODE_SPECS
        ),
    )

    # Assemble reference deps so downstream nodes (Layer 1) are diagnosed cleanly on their own bodies!
    base_src = RIGINFER_STAGE2_FIXTURE.read_text(encoding="utf-8")
    ref_full = base_src
    for s in RIGINFER_STAGE2_NODE_SPECS:
        ref_full, _ = replace_function_body(ref_full, s.fn_name, RIGINFER_STAGE2_REFERENCE_BODIES[s.fn_name])

    tier1_results: list[dict[str, Any]] = []
    tier2_results: list[dict[str, Any]] = []

    with RigInferWorker(
        model_path=args.model_15b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=320,
        max_seq_len=3072,
        prompt_version="v4_wire",
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    ) as w15:
        for s in RIGINFER_STAGE2_NODE_SPECS:
            # Replace target function with stub while keeping upstream helpers valid
            stub_src, _ = replace_function_body(ref_full, s.fn_name, "entry:\n  ret 0:i64" if s.ret == "i64" else ("entry:\n  ret 0.0:f32" if s.ret == "f32" else "entry:\n  ret"))
            rec = _diagnose_one(w15, "tier1_rai3_1.5b_v4wire", s, fspec, puny, stub_src, args.rigc_bin)
            tier1_results.append(rec)
            print(f"[T1 1.5B] {s.fn_name:32s} bucket={rec['bucket']:28s} err={rec['compile_err'][:80] or rec['oracle_summary'][:80]}", flush=True)

    with RigInferWorker(
        model_path=args.model_7b,
        tokenizer=tok,
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=512,
        max_seq_len=3072,
        prompt_version="v3_compact",
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
    ) as w7:
        for s in RIGINFER_STAGE2_NODE_SPECS:
            stub_src, _ = replace_function_body(ref_full, s.fn_name, "entry:\n  ret 0:i64" if s.ret == "i64" else ("entry:\n  ret 0.0:f32" if s.ret == "f32" else "entry:\n  ret"))
            rec = _diagnose_one(w7, "tier2_rai2_7b_v3compact", s, fspec, puny, stub_src, args.rigc_bin)
            tier2_results.append(rec)
            print(f"[T2  7B ] {s.fn_name:32s} bucket={rec['bucket']:28s} err={rec['compile_err'][:80] or rec['oracle_summary'][:80]}", flush=True)

    payload = {
        "active_engine_rev": reg.active_rev,
        "tier1_summary": dict(Counter(r["bucket"] for r in tier1_results)),
        "tier2_summary": dict(Counter(r["bucket"] for r in tier2_results)),
        "tier1_results": tier1_results,
        "tier2_results": tier2_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage-2 failure taxonomy to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
