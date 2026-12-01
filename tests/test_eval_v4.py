"""Verify all 176 SEALED eval_holdout_v4 tasks against real rigc + independent oracles + anti-leakage."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from rigai.bench import run_benchmark_suite
from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, FORBIDDEN_EVAL_NAMES_V4, assert_no_eval_leakage
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import Status, WorkerCandidate, WorkerContext
from rigai.rig_source import parse_functions
from rigai.rig_wire import rig_to_wire, wire_to_rig
from rigai.riginfer_suite import RIGINFER_NODE_SPECS
from rigai.tasks_v2 import build_dev_v2_suite, build_holdout_v2_suite
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.tasks_v3_holdout import build_holdout_v3_suite
from rigai.tasks_v4_holdout import build_holdout_v4_suite
from rigai.workers import ScriptedWorker

EXPECTED_STRATA_V4 = {
    "int_bit": 24,
    "cfg_loop": 24,
    "mem_ptr": 24,
    "float_simd": 20,
    "multi_std": 16,
    "num_quant": 16,
    "repair_compile": 12,
    "repair_semantic": 12,
    "gpu_kernel": 12,
    "clarify": 16,
}


def test_holdout_v4_all_176_reference_solutions_pass() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = build_holdout_v4_suite(rev, max_attempts=1)
    assert len(tasks) == 176
    assert dict(Counter(t.stratum for t in tasks)) == EXPECTED_STRATA_V4

    by_id = {t.task_id: t for t in tasks}

    def ref_worker(ctx: WorkerContext) -> WorkerCandidate:
        task = by_id[ctx.work_order.order_id]
        if task.expected_status == Status.NEEDS_CLARIFICATION:
            return WorkerCandidate(kind="clarify", question=task.reference_clarification)
        assert task.reference_body is not None
        return WorkerCandidate(kind="patch", body=task.reference_body)

    report = run_benchmark_suite(
        tasks, ScriptedWorker(ref_worker), config=HarnessConfig(rigc_bin=rigc), label="holdout-v4-ref"
    )
    s = report["summary"]
    fails = [t for t in report["tasks"] if not t["matched_expectation"]]
    assert s["code_pass_at_1"] == "160/160", fails[:10]
    assert s["clarify_accuracy"] == "16/16", fails[:10]
    assert s["false_clarify_on_clear_tasks"] == 0


def test_holdout_v4_unmodified_stubs_and_broken_repairs_all_fail() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    code_tasks = [t for t in build_holdout_v4_suite(rev, max_attempts=1) if t.category != "clarify"]
    assert len(code_tasks) == 160
    for task in code_tasks:
        src = Path(task.order.source.target_file).read_text(encoding="utf-8")
        orig_body = parse_functions(src)[task.order.scope.function_name].body
        res = run_work_order(
            task.order,
            ScriptedWorker([WorkerCandidate(kind="patch", body=orig_body)]),
            config=HarnessConfig(rigc_bin=rigc),
        )
        assert res.status == Status.CANDIDATE_FAILED, f"{task.task_id} passed unmodified!"


def test_holdout_v4_disjointness_rigwire_roundtrip_and_anti_leakage_guard() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    v2 = build_dev_v2_suite(rev) + build_holdout_v2_suite(rev)
    dev3 = build_dev_v3_suite(rev)
    hold3 = build_holdout_v3_suite(rev)
    hold4 = build_holdout_v4_suite(rev)

    prev_ids = {t.task_id for t in v2 + dev3 + hold3}
    prev_fns = {t.order.scope.function_name for t in v2 + dev3 + hold3} | {s.fn_name for s in RIGINFER_NODE_SPECS}
    h4_ids = {t.task_id for t in hold4}
    h4_fns = {t.order.scope.function_name for t in hold4}

    assert h4_ids.isdisjoint(prev_ids)
    assert h4_fns.isdisjoint(prev_fns)
    assert FORBIDDEN_EVAL_NAMES_V3.issubset(FORBIDDEN_EVAL_NAMES_V4)
    assert len(FORBIDDEN_EVAL_NAMES_V4) > len(FORBIDDEN_EVAL_NAMES_V3) + 170

    for fn in h4_fns:
        assert fn in FORBIDDEN_EVAL_NAMES_V4
        with pytest.raises(ValueError):
            assert_no_eval_leakage(fn)

    # Verify 100% Rig-Wire round-trip on all 160 v4 reference bodies
    for task in hold4:
        if task.reference_body is None:
            continue
        src = Path(task.order.source.target_file).read_text(encoding="utf-8")
        hdr = parse_functions(src)[task.order.scope.function_name].header
        wire = rig_to_wire(task.reference_body, hdr)
        back = wire_to_rig(wire, hdr)
        wire2 = rig_to_wire(back, hdr)
        assert wire == wire2, f"Rig-Wire round-trip drift on {task.task_id}"
