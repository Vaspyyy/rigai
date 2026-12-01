"""Verify all 160 eval_dev_v3 and 160 SEALED eval_holdout_v3 tasks against real rigc + oracles."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from rigai.bench import run_benchmark_suite
from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, assert_no_eval_leakage
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import Status, WorkerCandidate, WorkerContext
from rigai.rig_source import parse_functions
from rigai.tasks_v2 import build_dev_v2_suite, build_holdout_v2_suite
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.tasks_v3_holdout import build_holdout_v3_suite
from rigai.workers import ScriptedWorker

EXPECTED_STRATA = {
    "int_bit": 24,
    "cfg_loop": 24,
    "mem_ptr": 24,
    "float_simd": 20,
    "multi_std": 16,
    "repair_compile": 12,
    "repair_semantic": 12,
    "gpu_kernel": 12,
    "clarify": 16,
}


def _run_ref_suite(tasks, rigc: Path, label: str) -> dict:
    by_id = {t.task_id: t for t in tasks}

    def ref_worker(ctx: WorkerContext) -> WorkerCandidate:
        task = by_id[ctx.work_order.order_id]
        if task.expected_status == Status.NEEDS_CLARIFICATION:
            return WorkerCandidate(kind="clarify", question=task.reference_clarification)
        assert task.reference_body is not None
        return WorkerCandidate(kind="patch", body=task.reference_body)

    return run_benchmark_suite(
        tasks, ScriptedWorker(ref_worker), config=HarnessConfig(rigc_bin=rigc), label=label
    )


def test_dev_v3_all_160_reference_solutions_pass() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = build_dev_v3_suite(rev, max_attempts=1)
    assert len(tasks) == 160
    assert dict(Counter(t.stratum for t in tasks)) == EXPECTED_STRATA
    report = _run_ref_suite(tasks, rigc, "dev-v3-ref")
    s = report["summary"]
    fails = [t for t in report["tasks"] if not t["matched_expectation"]]
    assert s["code_pass_at_1"] == "144/144", fails[:10]
    assert s["clarify_accuracy"] == "16/16", fails[:10]
    assert s["false_clarify_on_clear_tasks"] == 0


def test_holdout_v3_all_160_reference_solutions_pass() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = build_holdout_v3_suite(rev, max_attempts=1)
    assert len(tasks) == 160
    assert dict(Counter(t.stratum for t in tasks)) == EXPECTED_STRATA
    report = _run_ref_suite(tasks, rigc, "holdout-v3-ref")
    s = report["summary"]
    fails = [t for t in report["tasks"] if not t["matched_expectation"]]
    assert s["code_pass_at_1"] == "144/144", fails[:10]
    assert s["clarify_accuracy"] == "16/16", fails[:10]
    assert s["false_clarify_on_clear_tasks"] == 0


def test_v3_unmodified_stubs_and_broken_repairs_all_fail() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    all_code = [
        t
        for t in (build_dev_v3_suite(rev, max_attempts=1) + build_holdout_v3_suite(rev, max_attempts=1))
        if t.category != "clarify"
    ]
    assert len(all_code) == 288
    for task in all_code:
        src = Path(task.order.source.target_file).read_text(encoding="utf-8")
        orig_body = parse_functions(src)[task.order.scope.function_name].body
        res = run_work_order(
            task.order,
            ScriptedWorker([WorkerCandidate(kind="patch", body=orig_body)]),
            config=HarnessConfig(rigc_bin=rigc),
        )
        assert res.status == Status.CANDIDATE_FAILED, f"{task.task_id} passed unmodified!"


def test_v3_disjointness_and_anti_leakage_guard() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    v2 = build_dev_v2_suite(rev) + build_holdout_v2_suite(rev)
    dev3 = build_dev_v3_suite(rev)
    hold3 = build_holdout_v3_suite(rev)

    dev3_ids = {t.task_id for t in dev3}
    hold3_ids = {t.task_id for t in hold3}
    v2_ids = {t.task_id for t in v2}
    assert dev3_ids.isdisjoint(hold3_ids)
    assert dev3_ids.isdisjoint(v2_ids)
    assert hold3_ids.isdisjoint(v2_ids)

    dev3_fns = {t.order.scope.function_name for t in dev3}
    hold3_fns = {t.order.scope.function_name for t in hold3}
    v2_fns = {t.order.scope.function_name for t in v2}
    assert dev3_fns.isdisjoint(hold3_fns)
    assert dev3_fns.isdisjoint(v2_fns)
    assert hold3_fns.isdisjoint(v2_fns)

    assert len(FORBIDDEN_EVAL_NAMES_V3) > 350
    for fn in dev3_fns | hold3_fns | v2_fns:
        assert fn in FORBIDDEN_EVAL_NAMES_V3
        with pytest.raises(ValueError):
            assert_no_eval_leakage(fn)
    # Valid non-eval training name passes guard
    assert_no_eval_leakage("synth_poly_eval_42")
