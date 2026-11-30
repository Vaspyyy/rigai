"""Verify all 24 eval_dev_v2 and 16 sealed eval_holdout_v2 tasks against real rigc + oracles."""

from __future__ import annotations

from pathlib import Path

from rigai.bench import run_benchmark_suite
from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import Status, WorkerCandidate, WorkerContext
from rigai.rig_source import parse_functions
from rigai.tasks_v2 import build_dev_v2_suite, build_holdout_v2_suite
from rigai.workers import ScriptedWorker


def test_dev_v2_all_24_reference_solutions_pass() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = build_dev_v2_suite(rev, max_attempts=1)
    assert len(tasks) == 24
    by_id = {t.task_id: t for t in tasks}

    def ref_worker(ctx: WorkerContext) -> WorkerCandidate:
        task = by_id[ctx.work_order.order_id]
        if task.expected_status == Status.NEEDS_CLARIFICATION:
            return WorkerCandidate(kind="clarify", question=task.reference_clarification)
        assert task.reference_body is not None
        return WorkerCandidate(kind="patch", body=task.reference_body)

    report = run_benchmark_suite(
        tasks, ScriptedWorker(ref_worker), config=HarnessConfig(rigc_bin=rigc), label="dev-v2-ref"
    )
    s = report["summary"]
    assert s["code_pass_at_1"] == "20/20", [t for t in report["tasks"] if not t["matched_expectation"]]
    assert s["clarify_accuracy"] == "4/4"
    assert s["verified_code_orders_per_sec"] > 10.0


def test_holdout_v2_all_16_reference_solutions_pass_including_gpu_kernels() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = build_holdout_v2_suite(rev, max_attempts=1)
    assert len(tasks) == 16
    by_id = {t.task_id: t for t in tasks}

    def ref_worker(ctx: WorkerContext) -> WorkerCandidate:
        task = by_id[ctx.work_order.order_id]
        if task.expected_status == Status.NEEDS_CLARIFICATION:
            return WorkerCandidate(kind="clarify", question=task.reference_clarification)
        assert task.reference_body is not None
        return WorkerCandidate(kind="patch", body=task.reference_body)

    report = run_benchmark_suite(
        tasks, ScriptedWorker(ref_worker), config=HarnessConfig(rigc_bin=rigc), label="holdout-v2-ref"
    )
    s = report["summary"]
    assert s["code_pass_at_1"] == "14/14", [t for t in report["tasks"] if not t["matched_expectation"]]
    assert s["clarify_accuracy"] == "2/2"


def test_dev_and_holdout_unmodified_stubs_all_fail() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    all_code = [
        t
        for t in (build_dev_v2_suite(rev, max_attempts=1) + build_holdout_v2_suite(rev, max_attempts=1))
        if t.category != "clarify"
    ]
    for task in all_code:
        src = Path(task.order.source.target_file).read_text(encoding="utf-8")
        orig_body = parse_functions(src)[task.order.scope.function_name].body
        res = run_work_order(
            task.order,
            ScriptedWorker([WorkerCandidate(kind="patch", body=orig_body)]),
            config=HarnessConfig(rigc_bin=rigc),
        )
        assert res.status == Status.CANDIDATE_FAILED, f"{task.task_id} passed unmodified!"


def test_dev_and_holdout_task_ids_and_fixtures_are_disjoint() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    dev = build_dev_v2_suite(rev)
    holdout = build_holdout_v2_suite(rev)
    assert set(t.task_id for t in dev).isdisjoint(set(t.task_id for t in holdout))
    assert set(t.order.source.target_file for t in dev).isdisjoint(
        set(t.order.source.target_file for t in holdout)
    )
