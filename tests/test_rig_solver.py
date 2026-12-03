"""Comprehensive unit & real-`rigc` integration tests for RigSolver (Phase 1 + 2-Stage Phase 2)."""

from __future__ import annotations

import json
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
    WorkOrder,
    WorkerCandidate,
)
from rigai.rig_solver import (
    RigSolverConfig,
    export_rlef_egca_records,
    generate_semantic_mutations,
    sanitize_candidate_body,
)
from rigai.rig_source import sha256_text
from rigai.tasks import build_milestone1_suite
from rigai.workers import ScriptedWorker

FIXTURE_CHUNK = Path(__file__).resolve().parents[1] / "fixtures" / "voxel" / "chunk.rig"
WAVE1_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-llm-diagnos-cc930707efc270ef/build/rigc")


def _order_by_id(task_id: str, rigc_bin: Path | None = None) -> WorkOrder:
    rb = rigc_bin or default_rigc_bin()
    rev = get_rigc_git_revision(rb)
    suite = build_milestone1_suite(rev, max_attempts=1, wall_clock_s=15.0)
    for t in suite:
        if t.task_id == task_id:
            return t.order
    raise KeyError(task_id)


def test_sanitize_strips_unclosed_fence_and_rejects_injected_fn() -> None:
    raw = "```rig\nentry:\n  %r: i64 = add.i64 %a, %b  ; sum\n  ret %r"
    cleaned = sanitize_candidate_body(raw, "foo")
    assert len(cleaned) == 1
    desc, body = cleaned[0]
    assert "strip_fence" in desc
    assert "```" not in body
    assert ";" not in body
    assert "entry:" in body

    # Scope safety: multi-function injection MUST still be rejected!
    malicious = "entry:\n  ret 0:i64\n}\nfn injected() -> i64 {\nentry:\n  ret 1:i64"
    assert sanitize_candidate_body(malicious, "foo") == []


def test_rigsolver_phase1_scope_unclosed_fence_rescues_att1(tmp_path: Path) -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=1)
    unclosed_body = (
        "```rig\n"
        "entry:\n"
        "  %z256: i64 = mul.i64 %z, 256:i64\n"
        "  %y16: i64 = mul.i64 %y, 16:i64\n"
        "  %zy: i64 = add.i64 %z256, %y16\n"
        "  %idx: i64 = add.i64 %zy, %x\n"
        "  ret %idx"
    )
    harvest = tmp_path / "harvest.jsonl"
    cfg = HarnessConfig(
        rigc_bin=rigc,
        rig_solver=RigSolverConfig(enabled=True, budget_ms=100.0, harvest_path=str(harvest)),
    )
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=unclosed_body)]), config=cfg)
    assert res.status == Status.PASSED
    assert len(res.attempts) == 1
    assert res.attempts[0].rig_solver_rescued
    assert res.attempts[0].rig_solver_phase == "scope_clean"
    records = [json.loads(ln) for ln in harvest.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["repair_phase"] == "scope_clean"


def test_rigsolver_phase1_compile_fixes_lower_min_max_and_redefined_value() -> None:
    rigc = default_rigc_bin()
    order = _order_by_id("impl_clamp_i64", rigc)
    # Uses hallucinated `max.i64` and `min.i64` AND redefines `%t`!
    buggy_body = (
        "entry:\n"
        "  %t: i64 = max.i64 %v, %lo\n"
        "  %t: i64 = min.i64 %t, %hi\n"
        "  ret %t"
    )
    cfg = HarnessConfig(
        rigc_bin=rigc,
        rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0),
    )
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=buggy_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued
    assert res.attempts[0].rig_solver_phase == "compile_fix"


def test_rigsolver_phase1_compile_fix_undef_value_and_bare_literal() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=1)
    # Typo `%zz` instead of `%z` AND bare literal `16` missing `:i64`!
    buggy_body = (
        "entry:\n"
        "  %z256: i64 = mul.i64 %zz, 256:i64\n"
        "  %y16: i64 = mul.i64 %y, 16\n"
        "  %zy: i64 = add.i64 %z256, %y16\n"
        "  %idx: i64 = add.i64 %zy, %x\n"
        "  ret %idx"
    )
    cfg = HarnessConfig(rigc_bin=rigc, rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0))
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=buggy_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued


def test_rigsolver_phase1_cast_insertion_on_bool_to_i64() -> None:
    rigc = default_rigc_bin()
    order = _order_by_id("repair_bool_cast", rigc)
    # Passes `bool` directly to `add.i64` instead of `zext.i64`
    buggy_body = (
        "entry:\n"
        "  %pa: bool = gt.i64 %a, 0:i64\n"
        "  %pb: bool = gt.i64 %b, 0:i64\n"
        "  %pc: bool = gt.i64 %c, 0:i64\n"
        "  %s1: i64 = add.i64 %pa, %pb\n"
        "  %s2: i64 = add.i64 %s1, %pc\n"
        "  ret %s2"
    )
    cfg = HarnessConfig(rigc_bin=rigc, rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0))
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=buggy_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued
    assert res.attempts[0].rig_solver_phase == "compile_fix"


def test_rigsolver_phase2_cmp_flip_and_harvest_minimal_diff(tmp_path: Path) -> None:
    rigc = default_rigc_bin()
    order = _order_by_id("impl_sum_range", rigc)
    # Classic off-by-one loop bound bug: `lt.i64 %i2, %hi` instead of `le.i64 %i2, %hi`!
    buggy_body = (
        "entry:\n"
        "  %empty: bool = gt.i64 %lo, %hi\n"
        "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
        "loop(%i: i64, %acc: i64):\n"
        "  %acc2: i64 = add.i64 %acc, %i\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %hi\n"
        "  br %more, loop(%i2, %acc2), done(%acc2)\n"
        "done(%r: i64):\n"
        "  ret %r"
    )
    harvest = tmp_path / "rlef.jsonl"
    cfg = HarnessConfig(
        rigc_bin=rigc,
        rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0, harvest_path=str(harvest)),
    )
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=buggy_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued
    assert res.attempts[0].rig_solver_phase == "semantic_mutation"
    assert res.attempts[0].rig_solver_stage1_tested >= 1
    assert "le.i64 %i2, %hi" in (res.patched_body or "")

    recs = [json.loads(ln) for ln in harvest.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 1
    r = recs[0]
    assert r["guilty_lines"] == [7]
    assert "-  %more: bool = lt.i64 %i2, %hi" in r["minimal_patch_diff"]
    assert "+  %more: bool = le.i64 %i2, %hi" in r["minimal_patch_diff"]
    assert r["counterexample"] is not None


def test_rigsolver_phase2_stride_4_to_8_on_dot_i64() -> None:
    rigc = default_rigc_bin()
    order = _order_by_id("impl_dot_i64", rigc)
    # Wrong element stride `4:i64` instead of `8:i64` for i64 pointer indexing!
    buggy_body = (
        "entry:\n"
        "  %empty: bool = le.i64 %n, 0:i64\n"
        "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
        "loop(%i: i64, %acc: i64):\n"
        "  %off: i64 = mul.i64 %i, 4:i64\n"
        "  %pa: ptr = ptradd.ptr %a, %off\n"
        "  %pb: ptr = ptradd.ptr %b, %off\n"
        "  %va: i64 = load.i64 %pa\n"
        "  %vb: i64 = load.i64 %pb\n"
        "  %p: i64 = mul.i64 %va, %vb\n"
        "  %acc2: i64 = add.i64 %acc, %p\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %n\n"
        "  br %more, loop(%i2, %acc2), done(%acc2)\n"
        "done(%r: i64):\n"
        "  ret %r"
    )
    cfg = HarnessConfig(rigc_bin=rigc, rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0))
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=buggy_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued
    assert "mul.i64 %i, 8:i64" in (res.patched_body or "")


def test_rigsolver_phase2_coupled_param_swap_on_chunk_index() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=1)
    swapped_axes = (
        "entry:\n"
        "  %x256: i64 = mul.i64 %x, 256:i64\n"
        "  %y16: i64 = mul.i64 %y, 16:i64\n"
        "  %xy: i64 = add.i64 %x256, %y16\n"
        "  %idx: i64 = add.i64 %xy, %z\n"
        "  ret %idx"
    )
    cfg = HarnessConfig(rigc_bin=rigc, rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0))
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=swapped_axes)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued
    assert any("swap_params" in op for op in res.attempts[0].rig_solver_ops)


def test_rigsolver_phase2_infinite_loop_rescued_via_br_swap() -> None:
    rigc = default_rigc_bin()
    order = _order_by_id("impl_sum_range", rigc)
    # Inverted branch targets on loop backedge -> infinite loop on valid inputs!
    # Use short acceptance timeout so test finishes quickly.
    fast_order = WorkOrder(
        order_id=order.order_id,
        source=order.source,
        scope=order.scope,
        contract=order.contract,
        acceptance=AcceptanceSpec(check_name=order.acceptance.check_name, timeout_s=0.15),
        budget=BudgetSpec(max_attempts=1, wall_clock_s=10.0),
    )
    inf_body = (
        "entry:\n"
        "  %empty: bool = gt.i64 %lo, %hi\n"
        "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
        "loop(%i: i64, %acc: i64):\n"
        "  %acc2: i64 = add.i64 %acc, %i\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = le.i64 %i2, %hi\n"
        "  br %more, done(%acc2), loop(%i2, %acc2)\n"
        "done(%r: i64):\n"
        "  ret %r"
    )
    cfg = HarnessConfig(rigc_bin=rigc, rig_solver=RigSolverConfig(enabled=True, budget_ms=250.0))
    res = run_work_order(fast_order, ScriptedWorker([WorkerCandidate(kind="patch", body=inf_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued
    assert any("br_swap" in op for op in res.attempts[0].rig_solver_ops)


def test_rigsolver_stage2_rejects_stage1_only_overfit() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    order = make_chunk_index_order(FIXTURE_CHUNK, rev, max_attempts=1)
    # Constant body `ret 0:i64`: mutating `0:i64 -> 1:i64` passes the failing counterexample (1,0,0)->1
    # in Stage 1, but MUST be rejected by Stage 2 full 4,096-case oracle!
    const_body = "entry:\n  %r: i64 = add.i64 0:i64, 0:i64\n  ret %r"
    cfg = HarnessConfig(rigc_bin=rigc, rig_solver=RigSolverConfig(enabled=True, budget_ms=100.0))
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=const_body)]), config=cfg)
    assert res.status == Status.CANDIDATE_FAILED
    assert not res.attempts[0].rig_solver_rescued
    assert res.attempts[0].rig_solver_stage1_tested > 0
    assert res.attempts[0].rig_solver_stage1_survivors >= 1  # `0->1` survived Stage 1, rejected by Stage 2!


def test_rigsolver_wave1_rigc_diagnostics_integration() -> None:
    if not WAVE1_RIGC.is_file():
        return
    order = _order_by_id("repair_bool_cast", WAVE1_RIGC)
    buggy_body = (
        "entry:\n"
        "  %pa: bool = gt.i64 %a, 0:i64\n"
        "  %pb: bool = gt.i64 %b, 0:i64\n"
        "  %pc: bool = gt.i64 %c, 0:i64\n"
        "  %s1: i64 = add.i64 %pa, %pb\n"
        "  %s2: i64 = add.i64 %s1, %pc\n"
        "  ret %s2"
    )
    cfg = HarnessConfig(rigc_bin=WAVE1_RIGC, rig_solver=RigSolverConfig(enabled=True, budget_ms=150.0))
    res = run_work_order(order, ScriptedWorker([WorkerCandidate(kind="patch", body=buggy_body)]), config=cfg)
    assert res.status == Status.PASSED, res.error_detail
    assert res.attempts[0].rig_solver_rescued


def test_generate_semantic_mutations_coupled_rotate() -> None:
    body = (
        "entry:\n"
        "  %k: i32 = and.i32 %n, 31:i32\n"
        "  %r1: i32 = shl.i32 %x, %k\n"
        "  %rem: i32 = sub.i32 32:i32, %k\n"
        "  %r2: i32 = shr.i32 %x, %rem\n"
        "  %res: i32 = or.i32 %r1, %r2\n"
        "  ret %res"
    )
    cands = generate_semantic_mutations(body, "fn rotr32(%x: i32, %n: i32) -> i32 effects [pure] {")
    coupled = [c for c in cands if c.op_desc == "coupled:shl<->shr"]
    assert len(coupled) == 1
    assert "shr.i32 %x, %k" in coupled[0].body
    assert "shl.i32 %x, %rem" in coupled[0].body


def test_export_rlef_egca_enforces_eval_guard(tmp_path: Path) -> None:
    harvest = tmp_path / "harvest.jsonl"
    out = tmp_path / "rlef_egca.jsonl"
    rows = [
        {
            "order_id": "d3_rotr32",
            "function_name": "d3_rotr32",
            "failure_kind": "oracle_mismatch",
            "repair_phase": "semantic_mutation",
            "mutation_ops": ["coupled:shl<->shr"],
            "guilty_lines": [2, 4],
            "original_body": "entry:\n  ret %x",
            "verified_body": "entry:\n  ret %x",
            "minimal_patch_diff": "",
            "counterexample": {"args": [1, 1]},
            "expected": 2,
            "actual": 1,
        },
        {
            "order_id": "riginfer_rmsnorm_v1",
            "function_name": "riginfer_rmsnorm_v1",
            "failure_kind": "oracle_mismatch",
            "repair_phase": "semantic_mutation",
            "mutation_ops": ["cmp_flip:lt->le@L5"],
            "guilty_lines": [5],
            "original_body": "entry:\n  %c: bool = lt.i64 %i, %n\n  ret %i",
            "verified_body": "entry:\n  %c: bool = le.i64 %i, %n\n  ret %i",
            "minimal_patch_diff": "--- a\n+++ b\n",
            "counterexample": {"args": [4]},
            "expected": 4,
            "actual": 3,
        },
    ]
    harvest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    stats = export_rlef_egca_records([harvest], out, enforce_eval_guard=True)
    assert stats == {"exported": 1, "blocked_eval": 1}
    exported = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert len(exported) == 1
    assert exported[0]["fn_name"] == "riginfer_rmsnorm_v1"
    assert exported[0]["egca_guilty_lines"] == [5]


def test_redefined_block_retargets_only_matching_arity() -> None:
    from rigai.rig_solver import _propose_compile_fixes

    body = "entry:\n  br %flag, end, end(3:i64)\nend:\n  ret 0:i64\nend(%end: i64):\n  ret %end"
    repairs = _propose_compile_fixes(body, {"err": "redefined_block"}, 5,
                                     "fn f(%flag: bool) -> i64", "i64", ())
    assert any("br %flag, end, end_r1(3:i64)" in fixed and
               "end_r1(%end: i64):\n  ret %end" in fixed for _, fixed in repairs)


def test_coupled_halfword_stride_is_literal_specific() -> None:
    body = ("entry:\n  %a: i64 = mul.i64 %n, 2:i64\n  %b: i64 = mul.i64 2:i64, %a\n"
            "  %c: i64 = mul.i64 %b, 32:i64\n  ret %c")
    mutations = generate_semantic_mutations(body, "fn f(%n: i64) -> i64")
    candidate = next(c for c in mutations if c.op_desc == "coupled:stride_2->4")
    assert candidate.guilty_lines == (2, 3)
    assert "mul.i64 %n, 4:i64" in candidate.body and "mul.i64 4:i64, %a" in candidate.body
    assert "mul.i64 %b, 32:i64" in candidate.body


def test_alpha_rename_repeated_block_parameter() -> None:
    from rigai.rig_solver import _propose_compile_fixes

    body = "entry:\n  br join(3:i64, 4:i64)\njoin(%x: i64, %x: i64):\n  ret %x"
    fixes = _propose_compile_fixes(body, {"err": "redefined_value", "got": "%x"}, 3,
                                   "fn f() -> i64", "i64", ())
    assert any("join(%x: i64, %x_b1: i64):\n  ret %x_b1" in b for _, b in fixes)
