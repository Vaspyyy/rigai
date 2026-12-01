"""Unit tests for Phase 2 Upgrades 1 (prefix-preserving backward-slice repair) and 2 (cascade pre-routing)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.harness import HarnessConfig, run_work_order
from rigai.oracles import ORACLE_REGISTRY
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
    WorkerCandidate,
    WorkerContext,
)
from rigai.repair_slice import (
    extract_ssa_backward_slice,
    file_line_to_body_line,
    format_compact_repair_tail,
)
from rigai.rig_source import sha256_text
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.workers import (
    CascadedWorker,
    ScriptedWorker,
    build_worker_messages,
    make_cascade_pre_router,
)


def test_ssa_backward_slice_extracts_block_header_and_upstream_defs() -> None:
    body = "\n".join([
        "entry:",
        "  %e: bool = le.i64 %n, 0:i64",
        "  br %e, done(0:i64), loop(0:i64, 0:i64)",
        "loop(%i: i64, %acc: i64):",
        "  %off: i64 = mul.i64 %i, 8:i64",
        "  %p: ptr = ptradd.ptr %a, %off",
        "  %v: i64 = load.i64 %p",
        "  %bad: i32 = add.i64 %acc, %v",
        "  br done(%bad)",
        "done(%r: i64):",
        "  ret %r",
    ])
    sl = extract_ssa_backward_slice(body, 8, hops=2)
    assert sl is not None
    # Enclosing block header + failing line marked + upstream defs (%v, %p, %acc in header)
    assert "L4: loop(%i: i64, %acc: i64):" in sl
    assert "L7:   %v: i64 = load.i64 %p" in sl
    assert "L6:   %p: ptr = ptradd.ptr %a, %off" in sl
    assert "L8:   %bad: i32 = add.i64 %acc, %v  <-- ERROR" in sl
    # Unrelated done block must NOT appear in slice
    assert "done(%r: i64):" not in sl


def test_ssa_backward_slice_captures_prior_def_on_redefined_value() -> None:
    body = "\n".join([
        "entry:",
        "  %x: i64 = add.i64 %a, 1:i64",
        "  %y: i64 = mul.i64 %b, 2:i64",
        "  %x: i64 = add.i64 %x, %y",
        "  ret %x",
    ])
    sl = extract_ssa_backward_slice(body, 4, hops=1)
    assert sl is not None
    assert "L2:   %x: i64 = add.i64 %a, 1:i64" in sl
    assert "L3:   %y: i64 = mul.i64 %b, 2:i64" in sl
    assert "L4:   %x: i64 = add.i64 %x, %y  <-- ERROR" in sl


def test_file_line_to_body_line_mapping() -> None:
    src = (
        'import "std/str.rig"\n\n'
        "fn helper(%x: i64) -> i64\n  effects [pure]\n{\nentry:\n  ret %x\n}\n\n"
        "fn target(%a: i64) -> i64\n  effects [pure, leaf]\n{\n"
        "entry:\n"
        "  %t: i64 = add.i64 %a, 1:i64\n"
        "  ret %t\n"
        "}\n"
    )
    # Line 13 is 'entry:', Line 14 is '%t: i64 = ...'
    assert file_line_to_body_line(src, "target", 13) == 1
    assert file_line_to_body_line(src, "target", 14) == 2
    assert file_line_to_body_line(src, "target", 15) == 3


def test_harness_attempt2_and_attempt3_preserve_exact_prompt_prefix_and_no_stacking() -> None:
    rigc_bin = default_rigc_bin()
    rev = get_rigc_git_revision(rigc_bin)
    tasks = build_dev_v3_suite(rev, max_attempts=3)
    # Pick a simple pure i64 task from dev_v3
    task = next(
        t for t in tasks
        if t.stratum == "int_bit" and t.category == "implement" and t.order.scope.expected_ret == "i64"
    )
    assert task.order.acceptance.check_name in ORACLE_REGISTRY

    captured_prompts: list[str] = []
    captured_ctxs: list[WorkerContext] = []

    def _responder(ctx: WorkerContext) -> WorkerCandidate:
        captured_ctxs.append(ctx)
        msgs = build_worker_messages(ctx, raw_output=False, prompt_version="v3_compact")
        captured_prompts.append(msgs[1]["content"])
        if ctx.attempt == 1:
            # Attempt 1: compile error (redefined_value)
            return WorkerCandidate(
                kind="patch",
                body="entry:\n  %z: i64 = add.i64 1:i64, 2:i64\n  %z: i64 = add.i64 %z, 3:i64\n  ret %z",
            )
        if ctx.attempt == 2:
            # Attempt 2: compiles cleanly, fails semantic oracle
            return WorkerCandidate(kind="patch", body="entry:\n  ret 999999999:i64")
        # Attempt 3: valid reference solution
        return WorkerCandidate(kind="patch", body=task.reference_body)

    res = run_work_order(
        task.order,
        ScriptedWorker(_responder),
        config=HarnessConfig(rigc_bin=rigc_bin),
    )
    assert res.status == Status.PASSED
    assert len(captured_prompts) == 3

    p1, p2, p3 = captured_prompts
    # CRITICAL UPGRADE 1 INVARIANT: Attempt 1's entire user prompt is a strict byte-identical prefix of Attempt 2 & 3!
    assert p2.startswith(p1), "Attempt 2 broke KV-cache prompt prefix identity!"
    assert p3.startswith(p1), "Attempt 3 broke KV-cache prompt prefix identity!"
    assert captured_ctxs[0].current_function_source == captured_ctxs[1].current_function_source
    assert captured_ctxs[0].current_function_source == captured_ctxs[2].current_function_source

    # Attempt 2 tail must contain compact compile error + SSA backward slice + failed body (no raw JSON dump)
    tail2 = p2[len(p1) :]
    assert "err=" in tail2
    assert "SSA error slice:" in tail2
    assert "<-- ERROR" in tail2
    assert "Previous attempt body:" in tail2
    assert '{"err":' not in tail2

    # Attempt 3 tail must contain ONLY Attempt 2's failed body (never stack Attempt 1!)
    tail3 = p3[len(p1) :]
    assert "999999999:i64" in tail3
    assert "%z: i64 = add.i64 %z, 3:i64" not in tail3


def test_cascaded_worker_pre_routing_and_smart_attempt2() -> None:
    def _mk_ctx(
        fn_name: str,
        params: tuple[str, ...],
        ret: str,
        *,
        is_kernel: bool = False,
        helpers: tuple[str, ...] = (),
        attempt: int = 1,
        fb: RepairFeedback | None = None,
    ) -> WorkerContext:
        wo = WorkOrder(
            order_id=f"ord_{fn_name}",
            source=SourceIdentity("rev", "comp", f"{fn_name}.rig", fn_name, "deadbeef"),
            scope=ScopeSpec(fn_name, params, ret, (), is_kernel=is_kernel),
            contract="Test contract.",
            acceptance=AcceptanceSpec("chk"),
            budget=BudgetSpec(max_attempts=2),
            helper_signatures=helpers,
        )
        hdr = f"{'kernel fn' if is_kernel else 'fn'} {fn_name}(...) -> {ret}"
        return WorkerContext(wo, hdr, hdr + " {\nentry:\n  ret\n}", (), helpers, attempt, fb)

    fast_calls: list[WorkerContext] = []
    strong_calls: list[WorkerContext] = []

    fast = ScriptedWorker(lambda c: (fast_calls.append(c) or WorkerCandidate(kind="patch", body="entry:\n  ret")))
    strong = ScriptedWorker(lambda c: (strong_calls.append(c) or WorkerCandidate(kind="patch", body="entry:\n  ret")))

    # 1. `kernel` pre-route skips Tier-1 on kernel fn, keeps feedback on Attempt 2!
    cw_kern = CascadedWorker(fast, strong, clean_escalate=True, pre_route_strong=make_cascade_pre_router("kernel"))
    k1 = _mk_ctx("k_add", ("ptr", "i64"), "void", is_kernel=True, attempt=1)
    k_fb = RepairFeedback(kind="compile_error", summary="err", failed_body="entry:\n  ret")
    k2 = _mk_ctx("k_add", ("ptr", "i64"), "void", is_kernel=True, attempt=2, fb=k_fb)
    cw_kern.propose(k1)
    cw_kern.propose(k2)
    assert len(fast_calls) == 0
    assert len(strong_calls) == 2
    assert strong_calls[1].attempt == 2 and strong_calls[1].feedback is k_fb

    # Regular i64 task goes to fast on Attempt 1, then clean-escalates (no feedback) to strong on Attempt 2
    s1 = _mk_ctx("add_i64", ("i64", "i64"), "i64", is_kernel=False, attempt=1)
    s2 = _mk_ctx("add_i64", ("i64", "i64"), "i64", is_kernel=False, attempt=2, fb=k_fb)
    cw_kern.propose(s1)
    cw_kern.propose(s2)
    assert len(fast_calls) == 1
    assert len(strong_calls) == 3
    assert strong_calls[2].attempt == 1 and strong_calls[2].feedback is None
    assert cw_kern.total_orders == 2
    assert cw_kern.pre_routed_orders == 1
    assert cw_kern.escalated_orders == 1

    # 2. `heavy` pre-route also pre-routes SIMD f32x4 and multi-helper signatures
    r_heavy = make_cascade_pre_router("heavy")
    assert r_heavy is not None
    assert r_heavy(_mk_ctx("v_dot", ("f32x4", "f32x4"), "f32")) is True
    assert r_heavy(_mk_ctx("m_std", ("ptr",), "i64", helpers=("fn a()->i64", "fn b()->i64"))) is True
    assert r_heavy(_mk_ctx("plain", ("i64",), "i64")) is False


def test_format_compact_repair_tail_renders_expected_got_and_coevolution_hints() -> None:
    # 1. Pinned rigc @ f51bb95 diagnostic (expected + got, no got_type/hint)
    fb_base = RepairFeedback(
        kind="compile_error",
        summary="type_mismatch",
        diagnostic={
            "err": "type_mismatch",
            "line": 7,
            "expected": "i64",
            "got": "%x",
        },
        failed_body="entry:\n  ret %x",
    )
    tail_base = format_compact_repair_tail(fb_base)
    assert "err=type_mismatch line=7 | expected=i64 | got=%x" in tail_base
    assert "got_type=" not in tail_base
    assert "Hint:" not in tail_base

    # 2. Co-Evolution Wave 1 rigc @ 562dc91 diagnostic (additive got_type + hint)
    fb_coevo = RepairFeedback(
        kind="compile_error",
        summary="type_mismatch",
        diagnostic={
            "err": "type_mismatch",
            "line": 7,
            "expected": "i64",
            "got": "%x",
            "got_type": "i32",
            "hint": "%x has type i32; convert with sext.i64 or zext.i64",
        },
        failed_body="entry:\n  ret %x",
    )
    tail_coevo = format_compact_repair_tail(fb_coevo)
    assert "expected=i64 | got=%x (got_type=i32)" in tail_coevo
    assert "Hint: %x has type i32; convert with sext.i64 or zext.i64" in tail_coevo


def test_cascaded_worker_verifies_tier1_clarify_with_strong_model() -> None:
    wo = WorkOrder(
        order_id="ord_fp",
        source=SourceIdentity("rev", "comp", "fp.rig", "clear_fn", "deadbeef"),
        scope=ScopeSpec("clear_fn", ("i64",), "i64", ()),
        contract="Return x + 1.",
        acceptance=AcceptanceSpec("chk"),
        budget=BudgetSpec(max_attempts=2),
    )
    ctx = WorkerContext(wo, "fn clear_fn(%x: i64) -> i64", "fn clear_fn(%x: i64) -> i64 {\nentry:\n  ret 0:i64\n}", (), (), 1, None)

    fast_fp = ScriptedWorker(lambda _c: WorkerCandidate(kind="clarify", question="False alarm"))
    strong_ok = ScriptedWorker(lambda _c: WorkerCandidate(kind="patch", body="entry:\n  %r: i64 = add.i64 %x, 1:i64\n  ret %r"))

    cw = CascadedWorker(fast_fp, strong_ok, verify_tier1_clarify=True)
    out = cw.propose(ctx)
    assert out.kind == "patch"
    assert cw.clarify_verified_orders == 1
