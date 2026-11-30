"""Verify all 12 Milestone 1 benchmark tasks, oracles, broken baselines, and Rig GBNF grammar."""

from __future__ import annotations

from pathlib import Path

from rigai.bench import run_benchmark_suite
from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.grammar import build_rig_body_grammar
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import Status, WorkerCandidate, WorkerContext
from rigai.rig_source import parse_functions
from rigai.tasks import build_milestone1_suite
from rigai.workers import ScriptedWorker


def test_all_12_milestone1_reference_solutions_pass_real_rigc() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = build_milestone1_suite(rev, max_attempts=1)
    assert len(tasks) == 12

    by_id = {t.task_id: t for t in tasks}

    def ref_worker(ctx: WorkerContext) -> WorkerCandidate:
        task = by_id[ctx.work_order.order_id]
        if task.expected_status == Status.NEEDS_CLARIFICATION:
            return WorkerCandidate(kind="clarify", question=task.reference_clarification)
        assert task.reference_body is not None
        return WorkerCandidate(kind="patch", body=task.reference_body)

    report = run_benchmark_suite(
        tasks,
        ScriptedWorker(ref_worker),
        config=HarnessConfig(rigc_bin=rigc),
        label="reference-solutions",
    )
    summary = report["summary"]
    assert summary["code_pass_at_1"] == "10/10", report
    assert summary["code_pass_at_budget"] == "10/10", report
    assert summary["implement_pass"] == "6/6", report
    assert summary["repair_pass"] == "4/4", report
    assert summary["clarify_accuracy"] == "2/2", report
    assert summary["false_clarify_on_clear_tasks"] == 0


def test_unmodified_stubs_and_broken_repair_fixtures_actually_fail() -> None:
    """Every implement/repair fixture must fail if the worker returns its existing body unchanged."""
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    tasks = [t for t in build_milestone1_suite(rev, max_attempts=1) if t.category != "clarify"]

    for task in tasks:
        src = Path(task.order.source.target_file).read_text(encoding="utf-8")
        orig_body = parse_functions(src)[task.order.scope.function_name].body
        res = run_work_order(
            task.order,
            ScriptedWorker([WorkerCandidate(kind="patch", body=orig_body)]),
            config=HarnessConfig(rigc_bin=rigc),
        )
        assert res.status == Status.CANDIDATE_FAILED, (
            f"Fixture {task.task_id} unexpectedly passed without modification!"
        )


def test_gbnf_grammar_builder_modes() -> None:
    g_both = build_rig_body_grammar(ret_type="i64", allow_clarify=True)
    assert "root ::= clarify | body" in g_both
    assert '"ret " opnd' in g_both

    g_body_void = build_rig_body_grammar(ret_type="void", allow_clarify=False)
    assert "root ::= body" in g_body_void
    assert '"ret" | br-uncond' in g_body_void
