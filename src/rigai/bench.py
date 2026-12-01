"""Benchmark runner for the Milestone 1 held-out Rig task suite."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any

from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import Status, WorkResult
from rigai.tasks import BenchmarkTask
from rigai.workers import WorkerBackend


@dataclass(frozen=True)
class TaskRunSummary:
    task_id: str
    category: str
    expected_status: str
    actual_status: str
    matched_expectation: bool
    passed_first_attempt: bool
    attempts: int
    elapsed_ms: float
    compile_errors: int
    scope_errors: int
    oracle_mismatches: int
    runtime_errors: int
    ttft_ms_list: list[float]
    decode_tok_s_list: list[float]
    prompt_tokens_total: int
    completion_tokens_total: int
    cached_tokens_total: int
    error_detail: str | None = None
    clarification: str | None = None
    stratum: str = ""
    rig_solver_rescued: bool = False
    rig_solver_ms: float = 0.0
    rig_solver_phase: str | None = None
    rig_solver_ops: list[str] | None = None
    rig_solver_stage1_tested: int = 0
    rig_solver_stage1_survivors: int = 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(len(s) - 1, lo + 1)
    frac = k - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_benchmark_suite(
    tasks: list[BenchmarkTask],
    worker: WorkerBackend,
    *,
    config: HarnessConfig | None = None,
    label: str = "run",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[TaskRunSummary] = []
    raw_results: list[WorkResult] = []

    for task in tasks:
        res = run_work_order(task.order, worker, config=config)
        raw_results.append(res)

        compile_errs = sum(1 for a in res.attempts if a.outcome == "compile_error")
        scope_errs = sum(1 for a in res.attempts if a.outcome == "scope_error")
        oracle_errs = sum(1 for a in res.attempts if a.outcome == "oracle_mismatch")
        runtime_errs = sum(1 for a in res.attempts if a.outcome == "runtime_error")
        ttfts = [a.tokens.ttft_ms for a in res.attempts if a.tokens.ttft_ms is not None]
        decodes = [a.tokens.decode_tok_s for a in res.attempts if a.tokens.decode_tok_s is not None]

        matched = res.status == task.expected_status
        passed_first = (
            matched
            and len(res.attempts) == 1
            and res.status == Status.PASSED
        )
        rs_rescued_att = next((a for a in res.attempts if a.rig_solver_rescued), None)
        rs_ms_tot = sum(a.rig_solver_ms for a in res.attempts)
        rs_s1_t = sum(a.rig_solver_stage1_tested for a in res.attempts)
        rs_s1_s = sum(a.rig_solver_stage1_survivors for a in res.attempts)

        results.append(
            TaskRunSummary(
                task_id=task.task_id,
                category=task.category,
                expected_status=task.expected_status.value,
                actual_status=res.status.value,
                matched_expectation=matched,
                passed_first_attempt=passed_first,
                attempts=len(res.attempts),
                elapsed_ms=res.elapsed_ms,
                compile_errors=compile_errs,
                scope_errors=scope_errs,
                oracle_mismatches=oracle_errs,
                runtime_errors=runtime_errs,
                ttft_ms_list=ttfts,
                decode_tok_s_list=decodes,
                prompt_tokens_total=sum(a.tokens.prompt_tokens for a in res.attempts),
                completion_tokens_total=sum(a.tokens.completion_tokens for a in res.attempts),
                cached_tokens_total=sum(a.tokens.cached_tokens for a in res.attempts),
                error_detail=res.error_detail,
                clarification=res.clarification,
                stratum=task.stratum or task.category,
                rig_solver_rescued=(rs_rescued_att is not None),
                rig_solver_ms=round(rs_ms_tot, 2),
                rig_solver_phase=rs_rescued_att.rig_solver_phase if rs_rescued_att else None,
                rig_solver_ops=list(rs_rescued_att.rig_solver_ops) if rs_rescued_att else None,
                rig_solver_stage1_tested=rs_s1_t,
                rig_solver_stage1_survivors=rs_s1_s,
            )
        )

    total_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    code_tasks = [r for r in results if r.category in ("implement", "repair")]
    impl_tasks = [r for r in results if r.category == "implement"]
    repair_tasks = [r for r in results if r.category == "repair"]
    clarify_tasks = [r for r in results if r.category == "clarify"]

    stratum_pass: dict[str, str] = {}
    strata_seen: list[str] = []
    for r in results:
        if r.stratum and r.stratum not in strata_seen:
            strata_seen.append(r.stratum)
    for st in strata_seen:
        st_rows = [r for r in results if r.stratum == st]
        st_ok = sum(1 for r in st_rows if r.matched_expectation)
        stratum_pass[st] = f"{st_ok}/{len(st_rows)}"

    all_latencies = [r.elapsed_ms for r in results]
    all_decodes = [d for r in results for d in r.decode_tok_s_list]
    all_ttfts = [t for r in results for t in r.ttft_ms_list]

    code_passed = sum(1 for r in code_tasks if r.matched_expectation)
    code_passed_1 = sum(1 for r in code_tasks if r.passed_first_attempt)
    impl_passed = sum(1 for r in impl_tasks if r.matched_expectation)
    repair_passed = sum(1 for r in repair_tasks if r.matched_expectation)
    clarify_correct = sum(1 for r in clarify_tasks if r.matched_expectation)
    false_clarify = sum(
        1 for r in code_tasks if r.actual_status == Status.NEEDS_CLARIFICATION.value
    )
    total_attempts = sum(r.attempts for r in results)

    code_elapsed_s = sum(r.elapsed_ms for r in code_tasks) / 1000.0
    total_elapsed_s = total_elapsed_ms / 1000.0
    all_matched = sum(1 for r in results if r.matched_expectation)

    neural_pass_1 = sum(1 for r in code_tasks if r.passed_first_attempt and not r.rig_solver_rescued)
    rs_rescues = sum(1 for r in code_tasks if r.rig_solver_rescued)
    rs_rescues_att1 = sum(1 for r in code_tasks if r.rig_solver_rescued and r.attempts == 1)
    rs_rescues_att2 = sum(1 for r in code_tasks if r.rig_solver_rescued and r.attempts >= 2)
    rs_by_phase: dict[str, int] = {}
    for r in code_tasks:
        if r.rig_solver_rescued and r.rig_solver_phase:
            rs_by_phase[r.rig_solver_phase] = rs_by_phase.get(r.rig_solver_phase, 0) + 1
    rs_total_ms = sum(r.rig_solver_ms for r in results)
    rs_s1_tested = sum(r.rig_solver_stage1_tested for r in results)
    rs_s1_surv = sum(r.rig_solver_stage1_survivors for r in results)
    rs_s1_rej = round(1.0 - (rs_s1_surv / rs_s1_tested), 4) if rs_s1_tested > 0 else None

    summary = {
        "label": label,
        "compiler_revision": raw_results[0].compiler_revision if raw_results else "",
        "total_tasks": len(results),
        "code_tasks": len(code_tasks),
        "code_pass_at_1": f"{code_passed_1}/{len(code_tasks)}",
        "neural_pass_at_1": f"{neural_pass_1}/{len(code_tasks)}",
        "code_pass_at_budget": f"{code_passed}/{len(code_tasks)}",
        "code_pass_rate": round(code_passed / len(code_tasks), 4) if code_tasks else 0.0,
        "implement_pass": f"{impl_passed}/{len(impl_tasks)}",
        "repair_pass": f"{repair_passed}/{len(repair_tasks)}",
        "clarify_accuracy": f"{clarify_correct}/{len(clarify_tasks)}",
        "false_clarify_on_clear_tasks": false_clarify,
        "verified_code_orders_per_sec": round(code_passed / code_elapsed_s, 4) if code_elapsed_s > 0 else 0.0,
        "verified_all_orders_per_sec": round(all_matched / total_elapsed_s, 4) if total_elapsed_s > 0 else 0.0,
        "total_attempts": total_attempts,
        "compile_error_attempts": sum(r.compile_errors for r in results),
        "scope_error_attempts": sum(r.scope_errors for r in results),
        "oracle_mismatch_attempts": sum(r.oracle_mismatches for r in results),
        "runtime_error_attempts": sum(r.runtime_errors for r in results),
        "median_task_ms": round(statistics.median(all_latencies), 2) if all_latencies else 0.0,
        "p95_task_ms": round(_percentile(all_latencies, 95.0), 2),
        "mean_decode_tok_s": round(statistics.mean(all_decodes), 2) if all_decodes else None,
        "median_ttft_ms": round(statistics.median(all_ttfts), 2) if all_ttfts else None,
        "total_elapsed_ms": round(total_elapsed_ms, 2),
        "stratum_pass_rates": stratum_pass,
        "rig_solver_rescues": rs_rescues,
        "rig_solver_rescues_att1": rs_rescues_att1,
        "rig_solver_rescues_att2": rs_rescues_att2,
        "rig_solver_by_phase": rs_by_phase,
        "rig_solver_total_ms": round(rs_total_ms, 2),
        "rig_solver_stage1_tested": rs_s1_tested,
        "rig_solver_stage1_survivors": rs_s1_surv,
        "rig_solver_stage1_reject_rate": rs_s1_rej,
    }

    return {
        "summary": summary,
        "tasks": [asdict(r) for r in results],
    }
