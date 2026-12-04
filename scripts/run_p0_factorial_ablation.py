#!/usr/bin/env python3
"""P0 Controlled Factorial Ablation + Compiler-Derived Constrained Decoding on Unseen Stage-2.

Measures exact causal lift across 6 arms on all 9 unseen RigInfer Stage-2 functions
running 100% locally on our pure-Rig `RigInfer` GPU engine (`v3_gpu_step`, ZERO llama-server):

  Arm        | Sampling (Shared KV) | Constrained Mask | RigTrace | RigSolver / RigSketch
  -----------|----------------------|------------------|----------|----------------------
  A          | Greedy (1)           | Off              | Off      | Off
  A_const    | Greedy (1)           | On (op+ty+SSA)   | Off      | Off
  B          | 8 samples (T=0.65)   | Off              | Off      | Off
  C          | Greedy repair (<=8)  | Off              | On       | Off
  D          | 2x4 waves + repair   | Off              | On       | On (120ms budget)
  E          | 2x4 waves + repair   | On (op+ty+SSA)   | On       | On (120ms budget)

Tracks compilation rate, oracle pass rate (direct + solver/sketch rescued), unique candidate
count, tokens consumed (prompt, cached, completion), mask hits, and wall time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.rsi_promote import check_pulse_quiet
from rigai.compiler import compile_rig, ensure_entry_wrapper, inspect_map
from rigai.constrained_decode import ConstrainedMode
from rigai.harness import verify_map_scope
from rigai.oracles import run_oracle
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerCandidate,
    WorkerContext,
)
from rigai.repair_slice import extract_ssa_backward_slice, file_line_to_body_line
from rigai.rig_sketch import run_rig_sketch
from rigai.rig_solver import (
    RigSolverConfig,
    solve_compile_failure,
    solve_semantic_failure,
)
from rigai.rig_source import (
    RigSourceError,
    parse_functions,
    replace_function_body,
    validate_candidate_body,
)
from rigai.rig_trace import (
    capture_buffer_oracle_trace,
    capture_compile_scope_trace,
    capture_concrete_trace,
)
from rigai.riginfer_backend import Qwen2BPETokenizer, RigInferWorker, build_v3_gpu_source
from rigai.riginfer_stage2 import RIGINFER_STAGE2_FIXTURE, RIGINFER_STAGE2_NODE_SPECS

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")
WAVE2_RIGVK = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigvk")
DEFAULT_TOK = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
DEFAULT_STEP_BIN = ROOT / "checkpoints" / "riginfer_registry" / "bin_v3_gpu_step"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class CandidateEval:
    body: str
    compile_ok: bool
    oracle_ok: bool
    rescued_by: str | None  # None | "rigsolver_compile" | "rigsolver_semantic" | "rigsketch"
    feedback: RepairFeedback | None
    summary: str
    eval_ms: float


def _strip_unclosed_fence(body: str) -> str:
    s = body.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1 :]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


def _evaluate_candidate(
    cand: WorkerCandidate,
    *,
    wo: WorkOrder,
    fn_header: str,
    helper_sigs: tuple[str, ...],
    original_source: str,
    baseline_fn_names: set[str],
    rigc_bin: Path,
    enable_rig_trace: bool,
    enable_solver: bool,
    solver_cfg: RigSolverConfig,
) -> CandidateEval:
    t0 = time.perf_counter()
    fn_name = wo.scope.function_name
    raw_body = _strip_unclosed_fence(cand.body or "")
    if not raw_body:
        fb = RepairFeedback(kind="format_error", summary="Empty replacement body")
        return CandidateEval("", False, False, None, fb, fb.summary, (time.perf_counter() - t0) * 1000.0)

    try:
        norm_body = validate_candidate_body(raw_body)
        patched_source, _ = replace_function_body(original_source, fn_name, norm_body)
    except RigSourceError as exc:
        fb = RepairFeedback(kind="format_error", summary=str(exc), failed_body=raw_body)
        return CandidateEval(raw_body, False, False, None, fb, str(exc), (time.perf_counter() - t0) * 1000.0)

    with tempfile.TemporaryDirectory(prefix="p0_eval_") as td:
        tdir = Path(td)
        p_src = tdir / RIGINFER_STAGE2_FIXTURE.name
        p_bin = tdir / "cand_bin"
        p_src.write_text(patched_source, encoding="utf-8")
        entry_path = ensure_entry_wrapper(tdir, p_src)
        comp = compile_rig(rigc_bin, entry_path, p_bin, stack_guard=True)
        if not comp.ok:
            diag = comp.diagnostic
            if enable_solver:
                s_out = solve_compile_failure(
                    rigc_bin=rigc_bin,
                    order=wo,
                    original_source=original_source,
                    failed_body=norm_body,
                    diagnostic=diag,
                    fn_header=fn_header,
                    helper_sigs=helper_sigs,
                    target_filename=p_src.name,
                    baseline_fn_names=baseline_fn_names,
                    compiler_revision="wave2",
                    cfg=solver_cfg,
                )
                if s_out.rescued and s_out.verified_body:
                    return CandidateEval(
                        s_out.verified_body,
                        True,
                        True,
                        "rigsolver_compile",
                        None,
                        f"rescued by rigsolver_compile ({s_out.elapsed_ms:.1f}ms)",
                        (time.perf_counter() - t0) * 1000.0,
                    )
            summary = (
                f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}"
                if diag
                else f"rigc failed: {comp.stderr_raw.strip()[:220]}"
            )
            err_slice: str | None = None
            if diag and isinstance(diag.get("line"), int):
                body_line = file_line_to_body_line(patched_source, fn_name, diag["line"])
                err_slice = extract_ssa_backward_slice(norm_body, body_line, hops=2)
            rt_trace: str | None = None
            if enable_rig_trace:
                ctr = capture_compile_scope_trace(fn_header, norm_body, diag)
                if ctr.ok and ctr.trace_text:
                    rt_trace = ctr.trace_text
            fb = RepairFeedback(
                kind="compile_error",
                summary=summary,
                diagnostic=diag,
                source_excerpt=comp.source_excerpt,
                failed_body=norm_body,
                error_slice=err_slice,
                runtime_trace=rt_trace,
            )
            return CandidateEval(norm_body, False, False, None, fb, summary, (time.perf_counter() - t0) * 1000.0)

        patched_map = inspect_map(rigc_bin, entry_path)
        scope_err = verify_map_scope(patched_map, wo.scope, baseline_fn_names)
        if scope_err is not None:
            fb = RepairFeedback(kind="scope_error", summary=scope_err, failed_body=norm_body)
            return CandidateEval(norm_body, False, False, None, fb, scope_err, (time.perf_counter() - t0) * 1000.0)

        oracle_res = run_oracle(
            wo.acceptance.check_name,
            rigc_bin,
            p_src,
            p_src.name,
            timeout_s=wo.acceptance.timeout_s,
        )

    if oracle_res.passed:
        return CandidateEval(
            norm_body,
            True,
            True,
            None,
            None,
            oracle_res.summary,
            (time.perf_counter() - t0) * 1000.0,
        )

    # Compiled cleanly, failed semantic oracle -> try RigSolver & RigSketch if enabled!
    if enable_solver:
        s_out = solve_semantic_failure(
            rigc_bin=rigc_bin,
            order=wo,
            original_source=original_source,
            failed_body=norm_body,
            fn_header=fn_header,
            target_filename=RIGINFER_STAGE2_FIXTURE.name,
            baseline_fn_names=baseline_fn_names,
            failing_oracle=oracle_res,
            compiler_revision="wave2",
            cfg=solver_cfg,
        )
        if s_out.rescued and s_out.verified_body:
            return CandidateEval(
                s_out.verified_body,
                True,
                True,
                "rigsolver_semantic",
                None,
                f"rescued by rigsolver_semantic ({s_out.elapsed_ms:.1f}ms)",
                (time.perf_counter() - t0) * 1000.0,
            )
        sk_out = run_rig_sketch(
            original_source=original_source,
            fn_name=fn_name,
            failing_body=norm_body,
            failing_oracle=oracle_res,
            check_name=wo.acceptance.check_name,
            target_filename=RIGINFER_STAGE2_FIXTURE.name,
            raw_text=cand.raw_text or "",
            rigc_bin=rigc_bin,
            budget_ms=solver_cfg.budget_ms,
        )
        if sk_out.rescued and sk_out.verified_body:
            return CandidateEval(
                sk_out.verified_body,
                True,
                True,
                "rigsketch",
                None,
                f"rescued by rigsketch ({sk_out.elapsed_ms:.1f}ms)",
                (time.perf_counter() - t0) * 1000.0,
            )

    rt_trace = None
    if enable_rig_trace:
        p_args = None
        if isinstance(oracle_res.failing_input, dict) and isinstance(
            oracle_res.failing_input.get("args"), (list, tuple)
        ):
            p_args = list(oracle_res.failing_input["args"])
        if p_args is not None:
            tr = capture_concrete_trace(fn_header, norm_body, p_args, expected=oracle_res.expected)
            if tr.ok and tr.trace_text:
                rt_trace = tr.trace_text
        if rt_trace is None:
            btr = capture_buffer_oracle_trace(
                fn_header,
                norm_body,
                failing_input=oracle_res.failing_input,
                expected=oracle_res.expected,
                actual=oracle_res.actual,
                summary=oracle_res.summary,
            )
            if btr.ok and btr.trace_text:
                rt_trace = btr.trace_text

    fb = RepairFeedback(
        kind="runtime_error" if oracle_res.failure_kind == "runtime_error" else "oracle_mismatch",
        summary=oracle_res.summary,
        failing_input=oracle_res.failing_input,
        expected=oracle_res.expected,
        actual=oracle_res.actual,
        failed_body=norm_body,
        runtime_trace=rt_trace,
    )
    return CandidateEval(
        norm_body,
        True,
        False,
        None,
        fb,
        oracle_res.summary,
        (time.perf_counter() - t0) * 1000.0,
    )


def _pick_best_feedback(evals: list[CandidateEval]) -> RepairFeedback | None:
    """Prefer a compiling semantic failure for Wave-2 repair; else first compile error with feedback."""
    for ev in evals:
        if ev.compile_ok and ev.feedback is not None:
            return ev.feedback
    for ev in evals:
        if ev.feedback is not None and ev.feedback.kind == "compile_error":
            return ev.feedback
    for ev in evals:
        if ev.feedback is not None:
            return ev.feedback
    return None


def _run_arm_on_node(
    arm: str,
    worker: RigInferWorker,
    *,
    wo: WorkOrder,
    fn_header: str,
    fn_full: str,
    helper_sigs: tuple[str, ...],
    original_source: str,
    baseline_fn_names: set[str],
    rigc_bin: Path,
    samples_k: int,
    temperature: float,
    rep_penalty: float,
    solver_cfg: RigSolverConfig,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cmode: ConstrainedMode = "opcode_type_ssa" if arm in ("A_const", "E") else "none"
    enable_trace = arm in ("C", "D", "E")
    enable_solver = arm in ("D", "E")

    worker.constrained_mode = cmode
    worker.temperature = 0.0
    worker.repetition_penalty = 1.0 if arm in ("A", "A_const", "C") else rep_penalty

    prompt_toks = 0
    cached_toks = 0
    comp_toks = 0
    mask_hits = 0
    decode_speeds: list[float] = []
    unique_bodies: set[str] = set()
    any_compile = False
    passed = False
    rescued_by: str | None = None
    candidates_tried = 0
    last_summary = ""
    eval_ms_total = 0.0

    def _record_cand(c: WorkerCandidate, ev: CandidateEval) -> None:
        nonlocal prompt_toks, cached_toks, comp_toks, mask_hits, any_compile, passed, rescued_by, candidates_tried, last_summary, eval_ms_total
        candidates_tried += 1
        prompt_toks += c.usage.prompt_tokens
        cached_toks += c.usage.cached_tokens
        comp_toks += c.usage.completion_tokens
        mask_hits += worker.last_mask_hits
        if c.usage.decode_tok_s:
            decode_speeds.append(c.usage.decode_tok_s)
        if ev.body:
            unique_bodies.add(ev.body)
        any_compile = any_compile or ev.compile_ok
        eval_ms_total += ev.eval_ms
        last_summary = ev.summary
        if ev.oracle_ok:
            passed = True
            rescued_by = ev.rescued_by

    if arm in ("A", "A_const"):
        ctx = WorkerContext(wo, fn_header, fn_full, helper_sigs, (), 1, None)
        cand = worker.propose(ctx)
        ev = _evaluate_candidate(
            cand,
            wo=wo,
            fn_header=fn_header,
            helper_sigs=helper_sigs,
            original_source=original_source,
            baseline_fn_names=baseline_fn_names,
            rigc_bin=rigc_bin,
            enable_rig_trace=False,
            enable_solver=False,
            solver_cfg=solver_cfg,
        )
        _record_cand(cand, ev)

    elif arm == "B":
        ctx = WorkerContext(wo, fn_header, fn_full, helper_sigs, (), 1, None)
        def _check_b(c: WorkerCandidate) -> bool:
            ev = _evaluate_candidate(
                c,
                wo=wo,
                fn_header=fn_header,
                helper_sigs=helper_sigs,
                original_source=original_source,
                baseline_fn_names=baseline_fn_names,
                rigc_bin=rigc_bin,
                enable_rig_trace=False,
                enable_solver=False,
                solver_cfg=solver_cfg,
            )
            _record_cand(c, ev)
            return ev.oracle_ok

        worker.propose_batch(
            ctx,
            n=samples_k,
            temperature=temperature,
            top_p=0.95,
            top_k=50,
            base_seed=100,
            repetition_penalty=rep_penalty,
            constrained_mode="none",
            include_greedy_first=True,
            early_stop_fn=_check_b,
        )

    elif arm == "C":
        fb: RepairFeedback | None = None
        seen_states: set[tuple[str, str]] = set()
        for att in range(1, samples_k + 1):
            ctx = WorkerContext(wo, fn_header, fn_full, helper_sigs, (), att, fb)
            cand = worker.propose(ctx)
            ev = _evaluate_candidate(
                cand,
                wo=wo,
                fn_header=fn_header,
                helper_sigs=helper_sigs,
                original_source=original_source,
                baseline_fn_names=baseline_fn_names,
                rigc_bin=rigc_bin,
                enable_rig_trace=True,
                enable_solver=False,
                solver_cfg=solver_cfg,
            )
            _record_cand(cand, ev)
            if ev.oracle_ok:
                break
            fb = ev.feedback
            state_key = (ev.body, fb.summary if fb else "")
            if state_key in seen_states:
                # Greedy T=0 with identical feedback will repeat identically forever
                break
            seen_states.add(state_key)

    elif arm in ("D", "E"):
        wave1_n = max(1, samples_k // 2)
        wave2_n = max(1, samples_k - wave1_n)
        wave1_evals: list[CandidateEval] = []

        ctx1 = WorkerContext(wo, fn_header, fn_full, helper_sigs, (), 1, None)
        def _check_w1(c: WorkerCandidate) -> bool:
            ev = _evaluate_candidate(
                c,
                wo=wo,
                fn_header=fn_header,
                helper_sigs=helper_sigs,
                original_source=original_source,
                baseline_fn_names=baseline_fn_names,
                rigc_bin=rigc_bin,
                enable_rig_trace=enable_trace,
                enable_solver=enable_solver,
                solver_cfg=solver_cfg,
            )
            wave1_evals.append(ev)
            _record_cand(c, ev)
            return ev.oracle_ok

        worker.propose_batch(
            ctx1,
            n=wave1_n,
            temperature=temperature,
            top_p=0.95,
            top_k=50,
            base_seed=200,
            repetition_penalty=rep_penalty,
            constrained_mode=cmode,
            include_greedy_first=True,
            early_stop_fn=_check_w1,
        )

        if not passed and wave2_n > 0:
            best_fb = _pick_best_feedback(wave1_evals)
            ctx2 = WorkerContext(wo, fn_header, fn_full, helper_sigs, (), 2, best_fb)
            def _check_w2(c: WorkerCandidate) -> bool:
                ev = _evaluate_candidate(
                    c,
                    wo=wo,
                    fn_header=fn_header,
                    helper_sigs=helper_sigs,
                    original_source=original_source,
                    baseline_fn_names=baseline_fn_names,
                    rigc_bin=rigc_bin,
                    enable_rig_trace=enable_trace,
                    enable_solver=enable_solver,
                    solver_cfg=solver_cfg,
                )
                _record_cand(c, ev)
                return ev.oracle_ok

            worker.propose_batch(
                ctx2,
                n=wave2_n,
                temperature=temperature,
                top_p=0.95,
                top_k=50,
                base_seed=300,
                repetition_penalty=rep_penalty,
                constrained_mode=cmode,
                include_greedy_first=True,
                early_stop_fn=_check_w2,
            )

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "fn_name": wo.scope.function_name,
        "compile_ok": any_compile,
        "oracle_passed": passed,
        "rescued_by": rescued_by,
        "candidates_tried": candidates_tried,
        "unique_candidates": len(unique_bodies),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "total_tokens": (prompt_toks - cached_toks) + comp_toks,
        "mask_hits": mask_hits,
        "mean_decode_tok_s": round(sum(decode_speeds) / len(decode_speeds), 2) if decode_speeds else None,
        "eval_ms": round(eval_ms_total, 2),
        "wall_ms": round(wall_ms, 2),
        "last_summary": last_summary[:240],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P0 Factorial Ablation + Constrained Decoding on Stage-2")
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints" / "rwtm" / "rai2_7b_v7k_true_s80.rwtm")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--rigc-bin", type=Path, default=WAVE2_RIGC)
    ap.add_argument("--rigvk-bin", type=Path, default=WAVE2_RIGVK)
    ap.add_argument("--step-bin", type=Path, default=DEFAULT_STEP_BIN)
    ap.add_argument("--arms", default="A,A_const,B,C,D,E")
    ap.add_argument("--only-fns", default="", help="Optional comma-separated subset of Stage-2 function names")
    ap.add_argument("--resume", action="store_true", help="Preserve existing completed arms/nodes in --out")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--rep-penalty", type=float, default=1.05)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--solver-budget-ms", type=float, default=120.0)
    ap.add_argument("--prompt-version", choices=("v3_compact", "v3_wave3"), default="v3_compact")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rsi" / "p0_factorial_ablation_stage2.json")
    args = ap.parse_args()

    quiet, pulse_msg = check_pulse_quiet()
    if not quiet:
        print(f"GPU/CPU busy ({pulse_msg}); refusing live benchmark.", file=sys.stderr)
        return 2

    # Ensure `bin_v3_gpu_step` is compiled fresh from current `build_v3_gpu_source()`
    args.step_bin.parent.mkdir(parents=True, exist_ok=True)
    src_path = args.step_bin.parent / "v3_gpu_step.rig"
    src_path.write_text(build_v3_gpu_source(), encoding="utf-8")
    comp_eng = compile_rig(args.rigc_bin, src_path, args.step_bin, stack_guard=True)
    if not comp_eng.ok:
        print(f"Failed to compile v3_gpu_step: {comp_eng.stderr_raw}", file=sys.stderr)
        return 1

    tok = Qwen2BPETokenizer(args.tokenizer)
    orig_src = RIGINFER_STAGE2_FIXTURE.read_text(encoding="utf-8")
    orig_sha = hashlib.sha256(orig_src.encode("utf-8")).hexdigest()
    parsed_fns = parse_functions(orig_src)
    with tempfile.TemporaryDirectory(prefix="p0_basemap_") as btd:
        btdir = Path(btd)
        bp = btdir / RIGINFER_STAGE2_FIXTURE.name
        bp.write_text(orig_src, encoding="utf-8")
        bentry = ensure_entry_wrapper(btdir, bp)
        base_map = inspect_map(args.rigc_bin, bentry)
    baseline_fn_names = {f["name"] for f in base_map.get("fns", [])}

    work_items: list[tuple[WorkOrder, str, str, tuple[str, ...]]] = []
    for spec in RIGINFER_STAGE2_NODE_SPECS:
        fn = parsed_fns[spec.fn_name]
        helper_sigs = tuple(
            other.header for oname, other in parsed_fns.items() if oname != spec.fn_name
        )
        wo = WorkOrder(
            order_id=f"p0_stage2_{spec.fn_name}",
            source=SourceIdentity("dev", "HEAD", str(RIGINFER_STAGE2_FIXTURE), spec.fn_name, orig_sha),
            scope=ScopeSpec(spec.fn_name, fn.params, fn.ret, fn.effects, is_kernel=fn.is_kernel),
            contract=spec.concise_brief,
            acceptance=AcceptanceSpec(spec.check_name, spec.acceptance_desc),
            budget=BudgetSpec(args.samples, 180.0),
        )
        work_items.append((wo, fn.header, fn.full_text, helper_sigs))

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    only_fns = {f.strip() for f in args.only_fns.split(",") if f.strip()}
    solver_cfg = RigSolverConfig(enabled=True, budget_ms=args.solver_budget_ms, max_workers=8)
    if args.resume and args.out.is_file():
        payload: dict[str, Any] = json.loads(args.out.read_text(encoding="utf-8"))
        payload.setdefault("arms", {})
        payload["updated_utc"] = _utc_now()
    else:
        payload = {
            "generated_utc": _utc_now(),
            "model": str(args.model),
            "engine_bin": str(args.step_bin),
            "samples_k": args.samples,
            "temperature": args.temperature,
            "rep_penalty": args.rep_penalty,
            "max_new_tokens": args.max_new,
            "prompt_version": args.prompt_version,
            "zero_llama_server": True,
            "arms": {},
        }

    def _summarize_and_save_arm(arm_name: str, rows: list[dict[str, Any]], elapsed_base: float) -> dict[str, Any]:
        n_comp = sum(1 for r in rows if r["compile_ok"])
        n_pass = sum(1 for r in rows if r["oracle_passed"])
        n_direct = sum(1 for r in rows if r["oracle_passed"] and r["rescued_by"] is None)
        n_rescued = sum(1 for r in rows if r["oracle_passed"] and r["rescued_by"] is not None)
        tot_uniq = sum(r["unique_candidates"] for r in rows)
        tot_prompt = sum(r.get("prompt_tokens", 0) for r in rows)
        tot_cached = sum(r.get("cached_tokens", 0) for r in rows)
        tot_comp = sum(r["completion_tokens"] for r in rows)
        arm_wall_s = round(sum(r.get("wall_ms", 0.0) for r in rows) / 1000.0, 2)
        summary = {
            "arm": arm_name,
            "compile_ok": n_comp,
            "oracle_passed": n_pass,
            "direct_passed": n_direct,
            "solver_or_sketch_rescued": n_rescued,
            "total_functions": len(rows),
            "total_unique_candidates": tot_uniq,
            "mean_unique_candidates": round(tot_uniq / max(1, len(rows)), 2),
            "prompt_tokens_raw": tot_prompt,
            "cached_prompt_tokens": tot_cached,
            "effective_prompt_tokens": tot_prompt - tot_cached,
            "completion_tokens": tot_comp,
            "total_effective_tokens": (tot_prompt - tot_cached) + tot_comp,
            "wall_s": arm_wall_s,
            "nodes": rows,
        }
        payload["arms"][arm_name] = summary
        payload["elapsed_s"] = round(elapsed_base + (time.perf_counter() - t_all), 2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return summary

    prev_elapsed = float(payload.get("elapsed_s", 0.0)) if args.resume else 0.0
    t_all = time.perf_counter()
    with RigInferWorker(
        model_path=args.model,
        tokenizer=tok,
        engine_bin=args.step_bin,
        max_new_tokens=args.max_new,
        max_seq_len=3072,
        prompt_version=args.prompt_version,
        persistent=True,
        extra_args=(str(args.rigvk_bin),),
        stop_on_fence_close=True,
    ) as worker:
        for arm_idx, arm in enumerate(arms, start=1):
            existing_by_fn = {
                r["fn_name"]: r
                for r in payload["arms"].get(arm, {}).get("nodes", [])
                if isinstance(r, dict) and "fn_name" in r
            } if args.resume else {}
            print(f"\n[P0 Arm {arm_idx}/{len(arms)}: {arm}] Starting on {len(work_items)} unseen Stage-2 functions ...", flush=True)
            node_rows: list[dict[str, Any]] = []
            for ni, (wo, hdr, full_txt, helper_sigs) in enumerate(work_items, start=1):
                fn_nm = wo.scope.function_name
                if only_fns and fn_nm not in only_fns:
                    if fn_nm in existing_by_fn:
                        node_rows.append(existing_by_fn[fn_nm])
                    continue
                if args.resume and fn_nm in existing_by_fn and not only_fns:
                    node_rows.append(existing_by_fn[fn_nm])
                    continue
                row = _run_arm_on_node(
                    arm,
                    worker,
                    wo=wo,
                    fn_header=hdr,
                    fn_full=full_txt,
                    helper_sigs=helper_sigs,
                    original_source=orig_src,
                    baseline_fn_names=baseline_fn_names,
                    rigc_bin=args.rigc_bin,
                    samples_k=args.samples,
                    temperature=args.temperature,
                    rep_penalty=args.rep_penalty,
                    solver_cfg=solver_cfg,
                )
                node_rows.append(row)
                status_tag = (
                    f"PASS({row['rescued_by'] or 'direct'})"
                    if row["oracle_passed"]
                    else ("COMPILE" if row["compile_ok"] else "FAIL")
                )
                print(
                    f"  [P0 {arm} {ni}/9] {row['fn_name']:32s} {status_tag:22s} "
                    f"tried={row['candidates_tried']} uniq={row['unique_candidates']} "
                    f"tok={row['completion_tokens']:4d} mask={row['mask_hits']:4d} "
                    f"wall={row['wall_ms']/1000:.1f}s",
                    flush=True,
                )
                _summarize_and_save_arm(arm, node_rows, prev_elapsed)

            arm_summary = _summarize_and_save_arm(arm, node_rows, prev_elapsed)
            print(
                f"[P0 Arm {arm} DONE] compile={arm_summary['compile_ok']}/{arm_summary['total_functions']} "
                f"pass={arm_summary['oracle_passed']}/{arm_summary['total_functions']} "
                f"(direct={arm_summary['direct_passed']}, rescued={arm_summary['solver_or_sketch_rescued']}) "
                f"uniq={arm_summary['total_unique_candidates']} "
                f"comp_tok={arm_summary['completion_tokens']} cached_prompt={arm_summary['cached_prompt_tokens']} "
                f"wall={arm_summary['wall_s']:.1f}s",
                flush=True,
            )

    print(f"\nSaved P0 Factorial Ablation report to {args.out} ({payload['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
