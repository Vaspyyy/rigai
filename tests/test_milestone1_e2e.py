"""End-to-end Milestone 1 vertical slice tests against real `rigc`."""

from __future__ import annotations

import time
from pathlib import Path

from rigai.cli import make_chunk_index_order
from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    Status,
    TokenUsage,
    WorkOrder,
    WorkerCandidate,
    WorkerContext,
)
from rigai.rig_source import sha256_text
from rigai.workers import ScriptedWorker, build_worker_messages, parse_worker_text

FIXTURE_CHUNK = Path(__file__).resolve().parents[1] / "fixtures" / "voxel" / "chunk.rig"

CORRECT_BODY = (
    "entry:\n"
    "  %z256: i64 = mul.i64 %z, 256:i64\n"
    "  %y16: i64 = mul.i64 %y, 16:i64\n"
    "  %zy: i64 = add.i64 %z256, %y16\n"
    "  %idx: i64 = add.i64 %zy, %x\n"
    "  ret %idx"
)

SWAPPED_AXES_BODY = (
    "entry:\n"
    "  %x256: i64 = mul.i64 %x, 256:i64\n"
    "  %y16: i64 = mul.i64 %y, 16:i64\n"
    "  %xy: i64 = add.i64 %x256, %y16\n"
    "  %idx: i64 = add.i64 %xy, %z\n"
    "  ret %idx"
)

UNDEF_VALUE_BODY = (
    "entry:\n"
    "  %z256: i64 = mul.i64 %zz, 256:i64\n"
    "  ret %z256"
)

INFINITE_LOOP_BODY = "entry:\n  br loop\nloop:\n  br loop"


def _rigc_cfg() -> tuple[HarnessConfig, str]:
    rigc = default_rigc_bin()
    return HarnessConfig(rigc_bin=rigc), get_rigc_git_revision(rigc)


def test_first_attempt_pass_and_checkout_untouched() -> None:
    cfg, rev = _rigc_cfg()
    original_disk = FIXTURE_CHUNK.read_text(encoding="utf-8")
    order = make_chunk_index_order(FIXTURE_CHUNK, rev)
    worker = ScriptedWorker([WorkerCandidate(kind="patch", body=CORRECT_BODY)])

    res = run_work_order(order, worker, config=cfg)

    assert res.status == Status.PASSED
    assert len(res.attempts) == 1
    assert res.attempts[0].outcome == "passed"
    assert "oracle:chunk-index-16" in res.checks_run
    assert res.unified_diff is not None and "+  %z256: i64 = mul.i64 %z, 256:i64" in res.unified_diff
    # Working checkout must never be mutated by the harness.
    assert FIXTURE_CHUNK.read_text(encoding="utf-8") == original_disk


def test_swapped_axis_caught_by_exhaustive_oracle_then_repaired() -> None:
    cfg, rev = _rigc_cfg()
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=2)
    seen_contexts: list[WorkerContext] = []

    def respond(ctx: WorkerContext) -> WorkerCandidate:
        seen_contexts.append(ctx)
        if ctx.attempt == 1:
            return WorkerCandidate(kind="patch", body=SWAPPED_AXES_BODY)
        # Attempt 2 must receive the exact failing input, expected, and actual from the oracle,
        # keep current_function_source immutable for KV prefix caching, and receive attempt 1's
        # failing body in feedback.failed_body at the prompt tail (Upgrade 1).
        assert ctx.feedback is not None
        assert ctx.feedback.kind == "oracle_mismatch"
        assert ctx.feedback.failing_input == {"x": 1, "y": 0, "z": 0}
        assert ctx.feedback.expected == 1
        assert ctx.feedback.actual == 256
        assert ctx.current_function_source == seen_contexts[0].current_function_source
        assert ctx.feedback.failed_body is not None
        assert "mul.i64 %x, 256:i64" in ctx.feedback.failed_body
        return WorkerCandidate(kind="patch", body=CORRECT_BODY)

    res = run_work_order(order, ScriptedWorker(respond), config=cfg)

    assert res.status == Status.PASSED
    assert len(res.attempts) == 2
    assert res.attempts[0].outcome == "oracle_mismatch"
    assert res.attempts[1].outcome == "passed"
    assert len(seen_contexts) == 2


def test_compile_error_repaired_with_diagnostic_and_excerpt() -> None:
    cfg, rev = _rigc_cfg()
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=2)

    def respond(ctx: WorkerContext) -> WorkerCandidate:
        if ctx.attempt == 1:
            return WorkerCandidate(kind="patch", body=UNDEF_VALUE_BODY)
        assert ctx.feedback is not None
        assert ctx.feedback.kind == "compile_error"
        assert ctx.feedback.diagnostic is not None
        assert ctx.feedback.diagnostic["err"] == "undef_value"
        assert ctx.feedback.source_excerpt is not None
        assert "%zz" in ctx.feedback.source_excerpt
        return WorkerCandidate(kind="patch", body=CORRECT_BODY)

    res = run_work_order(order, ScriptedWorker(respond), config=cfg)

    assert res.status == Status.PASSED
    assert len(res.attempts) == 2
    assert res.attempts[0].outcome == "compile_error"
    assert res.attempts[1].outcome == "passed"


def test_scope_violation_rejected_and_repaired() -> None:
    cfg, rev = _rigc_cfg()
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=2)
    bad_scope = "entry:\n  ret 0:i64\n}\nfn injected() -> i64 {\nentry:\n  ret 1:i64"

    worker = ScriptedWorker(
        [
            WorkerCandidate(kind="patch", body=bad_scope),
            WorkerCandidate(kind="patch", body=CORRECT_BODY),
        ]
    )
    res = run_work_order(order, worker, config=cfg)
    assert res.status == Status.PASSED
    assert res.attempts[0].outcome == "scope_error"
    assert res.attempts[1].outcome == "passed"


def test_stale_digest_rejected_before_calling_worker() -> None:
    cfg, rev = _rigc_cfg()
    called = False

    def should_not_run(_ctx: WorkerContext) -> WorkerCandidate:
        nonlocal called
        called = True
        return WorkerCandidate(kind="patch", body=CORRECT_BODY)

    stale_order = make_chunk_index_order(FIXTURE_CHUNK, rev, digest_override="deadbeef" * 8)
    res = run_work_order(stale_order, ScriptedWorker(should_not_run), config=cfg)

    assert res.status == Status.STALE_DIGEST
    assert not called
    assert len(res.attempts) == 0


def test_compiler_revision_mismatch_rejected() -> None:
    cfg, _rev = _rigc_cfg()
    order = make_chunk_index_order(FIXTURE_CHUNK, "0000000deadbeef")
    res = run_work_order(order, ScriptedWorker([]), config=cfg)
    assert res.status == Status.COMPILER_MISMATCH


def test_ambiguous_contract_returns_clarification() -> None:
    cfg, rev = _rigc_cfg()
    order = make_chunk_index_order(
        FIXTURE_CHUNK,
        rev,
        contract="Coordinates are in 0..15. Return the linear index.",
    )
    worker = ScriptedWorker(
        [
            WorkerCandidate(
                kind="clarify",
                question="Which axis order is required (e.g., x contiguous then y then z)?",
            )
        ]
    )
    res = run_work_order(order, worker, config=cfg)
    assert res.status == Status.NEEDS_CLARIFICATION
    assert "axis order" in (res.clarification or "")
    assert res.patched_body is None


def test_unknown_oracle_is_verifier_failed_not_candidate_failed() -> None:
    cfg, rev = _rigc_cfg()
    src = FIXTURE_CHUNK.read_text(encoding="utf-8")
    order = WorkOrder(
        order_id="bad-oracle",
        source=SourceIdentity(
            repo_revision="local",
            compiler_revision=rev,
            target_file=str(FIXTURE_CHUNK),
            function_name="chunk_index",
            source_digest=sha256_text(src),
        ),
        scope=ScopeSpec("chunk_index", ("i64", "i64", "i64"), "i64", ("pure",)),
        contract="...",
        acceptance=AcceptanceSpec(check_name="nonexistent-check"),
    )
    res = run_work_order(order, ScriptedWorker([]), config=cfg)
    assert res.status == Status.VERIFIER_FAILED


def test_infinite_loop_candidate_caught_by_sandbox_timeout() -> None:
    cfg, rev = _rigc_cfg()
    src = FIXTURE_CHUNK.read_text(encoding="utf-8")
    order = WorkOrder(
        order_id="timeout-test",
        source=SourceIdentity(
            repo_revision="local",
            compiler_revision=rev,
            target_file=str(FIXTURE_CHUNK),
            function_name="chunk_index",
            source_digest=sha256_text(src),
        ),
        scope=ScopeSpec("chunk_index", ("i64", "i64", "i64"), "i64", ("pure",)),
        contract="x contiguous, then y, then z",
        acceptance=AcceptanceSpec(check_name="chunk-index-16", timeout_s=0.3),
        budget=BudgetSpec(max_attempts=1, wall_clock_s=10.0),
    )
    worker = ScriptedWorker([WorkerCandidate(kind="patch", body=INFINITE_LOOP_BODY)])
    res = run_work_order(order, worker, config=cfg)
    assert res.status == Status.CANDIDATE_FAILED
    assert res.attempts[0].outcome == "runtime_error"
    assert "timed out" in (res.error_detail or "").lower()


def test_wall_clock_budget_exceeded() -> None:
    cfg, rev = _rigc_cfg()
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=2, wall_clock_s=0.05)

    def slow_worker(_ctx: WorkerContext) -> WorkerCandidate:
        time.sleep(0.08)
        return WorkerCandidate(kind="patch", body=SWAPPED_AXES_BODY)

    res = run_work_order(order, ScriptedWorker(slow_worker), config=cfg)
    assert res.status == Status.BUDGET_EXCEEDED
    assert len(res.attempts) == 1


def test_worker_prompt_and_response_parser() -> None:
    cfg, rev = _rigc_cfg()
    order = make_chunk_index_order(FIXTURE_CHUNK, rev)
    ctx = WorkerContext(
        work_order=order,
        target_header="fn chunk_index(%x: i64, %y: i64, %z: i64) -> i64\n  effects [pure]\n{",
        current_function_source="fn chunk_index(...) {\nentry:\n  ret 0:i64\n}",
        neighbor_sources=("fn chunk_in_bounds(...) { ... }",),
        helper_signatures=("fn chunk_in_bounds(i64, i64, i64) -> bool effects [pure]",),
        attempt=1,
    )
    msgs = build_worker_messages(ctx)
    assert len(msgs) == 2
    assert "chunk_in_bounds" in msgs[1]["content"]

    parsed_patch = parse_worker_text(f"```rig\n{CORRECT_BODY}\n```", TokenUsage(10, 20))
    assert parsed_patch.kind == "patch"
    assert parsed_patch.body is not None and "mul.i64 %z, 256:i64" in parsed_patch.body

    parsed_clarify = parse_worker_text(
        "CLARIFY: Please specify axis order (x-major vs z-major).", TokenUsage(10, 12)
    )
    assert parsed_clarify.kind == "clarify"
    assert "axis order" in (parsed_clarify.question or "")
