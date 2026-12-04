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


# ---------------------------------------------------------------------------
# Failure-signature-guided general rescue operators (crash / zero output / ratio / NaN)
# ---------------------------------------------------------------------------

WAVE3_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave3-overnight/build/rigc")

_ACC_LOOP_HDR = "fn s(%x: ptr, %n: i64) -> f32"
_ACC_LOOP_BODY = """\
entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, loop(0:i64, 0.0:f32)
zero:
  ret 0.0:f32
loop(%i: i64, %acc: f32):
  %p: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %p
  %acc2: f32 = add.f32 %acc, %v
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %acc), done(%acc)
done(%r: f32):
  ret %r"""

_SMASH_HDR = "fn fill_sum(%k: i64) -> i64"
_SMASH_BODY = """\
entry:
  %buf: ptr = alloca 64:i64
  br loop(0:i64)
loop(%i: i64):
  %p: ptr = elem_ptr.i32 %buf, %i
  %v: i64 = add.i64 %i, %k
  store32.i64 %p, %v
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = le.i64 %i2, 16:i64
  br %c, loop(%i2), sum(0:i64, 0:i64)
sum(%j: i64, %acc: i64):
  %q: ptr = elem_ptr.i32 %buf, %j
  %x: i64 = load32.i64 %q
  %acc2: i64 = add.i64 %acc, %x
  %j2: i64 = add.i64 %j, 1:i64
  %c2: bool = lt.i64 %j2, 16:i64
  br %c2, sum(%j2, %acc2), done(%acc2)
done(%r: i64):
  ret %r"""
_SMASH_JSON = '{"err":"stack_smash","fn":"fill_sum","alloca":"%buf","base_ptr":"0x7ffd4309e880","buf_size":64,"smash_offset":64,"wrote_u32":"0x11"}'


def test_parse_runtime_guard_diagnostic_and_failure_signature() -> None:
    from rigai.rig_solver import classify_failure_signature, parse_runtime_guard_diagnostic

    d = parse_runtime_guard_diagnostic(f"Generated binary exited with code 134: {_SMASH_JSON}")
    assert d is not None and d["err"] == "stack_smash" and d["buf_size"] == 64 and d["smash_offset"] == 64
    seg = parse_runtime_guard_diagnostic("Runtime exit=139 (SIGSEGV) [segfault fault_addr=0x405000 rip=0x404574]; stdout_bytes=0")
    assert seg == {"err": "segfault", "fault_addr": "0x405000", "rip": "0x404574"}
    br = parse_runtime_guard_diagnostic("[stack_smash fn=f alloca=%buf buf_size=32 smash_offset=36 (+4B past end) wrote_u32=0x1]")
    assert br is not None and br["buf_size"] == 32 and br["smash_offset"] == 36
    assert parse_runtime_guard_diagnostic("mismatch_1/4") is None

    s = classify_failure_signature("runtime_error", None, None, f"exited with code 134: {_SMASH_JSON}")
    assert s.crash and s.stack_smash and not s.segfault and s.overrun_bytes == 0
    assert classify_failure_signature("runtime_error", summary="Runtime exit=-11 (SIGSEGV ...)").segfault
    assert classify_failure_signature("x", 3.5, 0.0).zero_output
    assert classify_failure_signature("x", 0.0, -0.09).expected_zero
    assert classify_failure_signature("x", 1.0, "nan").nan_output
    assert classify_failure_signature("x", -7.952415, -15.904829).ratio == 2.0
    assert classify_failure_signature("x", 1.25, -1.25).ratio == -1.0
    assert classify_failure_signature("x", 0.133, 0.425).ratio is None  # 3.19x is not a simple ratio
    assert classify_failure_signature("runtime_error", summary="timed out after 0.02s").timeout


def test_dead_accumulator_fix_is_top_candidate_on_zero_output() -> None:
    cands = generate_semantic_mutations(_ACC_LOOP_BODY, _ACC_LOOP_HDR, expected=6.5, actual=0.0)
    top = cands[0]
    assert top.op_desc.startswith("dead_acc:%acc->%acc2") and top.priority == 1
    assert "br %c, loop(%i2, %acc2), done(%acc2)" in top.body
    assert "%acc2: f32 = add.f32 %acc, %v" in top.body  # the update itself is untouched


def test_stack_smash_prioritizes_loop_bound_tightening_not_entry_guards() -> None:
    cands = generate_semantic_mutations(
        _SMASH_BODY, _SMASH_HDR, failure_kind="runtime_error", summary=f"exited with code 134: {_SMASH_JSON}"
    )
    assert cands[0].op_desc == "oob_tighten:le->lt@L9" and cands[0].priority == 1
    assert "%c: bool = lt.i64 %i2, 16:i64" in cands[0].body
    # Non-loop guards are never tightened by the OOB operator.
    guard_body = "entry:\n  %g: bool = le.i64 %k, 0:i64\n  br %g, bad, ok\nbad:\n  ret 0:i64\nok:\n  ret %k"
    g = generate_semantic_mutations(guard_body, _SMASH_HDR, failure_kind="runtime_error", summary=_SMASH_JSON)
    assert not any(c.op_desc.startswith("oob_tighten") for c in g)


def test_simd_store_loop_upper_bound_masking_on_crash() -> None:
    body = """\
entry:
  br loop(0:i64)
loop(%i: i64):
  %off: i64 = shl.i64 %i, 2:i64
  %sp: ptr = ptradd.ptr %src, %off
  %dp: ptr = ptradd.ptr %dst, %off
  %v: f32x4 = loadu.f32x4 %sp
  storeu.f32x4 %dp, %v
  %i2: i64 = add.i64 %i, 4:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2), done
done:
  ret"""
    smash = '{"err":"stack_smash","fn":"cp","alloca":"%buf","buf_size":40,"smash_offset":40,"wrote_u32":"0x3f800000"}'
    cands = generate_semantic_mutations(body, "fn cp(%dst: ptr, %src: ptr, %n: i64) -> void",
                                        failure_kind="runtime_error", summary=smash)
    top = {c.op_desc: c for c in cands if c.priority <= 2}
    mask = top["simd_bound_mask:%n&-4@L10"]
    assert mask.priority == 1
    assert "  %__rs1: i64 = and.i64 %n, -4:i64\n  %c: bool = lt.i64 %i2, %__rs1" in mask.body
    look = next(c for c in cands if c.op_desc.startswith("simd_bound_lookahead"))
    assert "add.i64 %i2, 4:i64" in look.body and "le.i64 %__rs" in look.body
    assert any(c.op_desc == "byte_stride_halve:shl2->1@L4" for c in cands if c.priority <= 3)


def test_zero_output_inverted_entry_guard_swap_and_loop_continue_flip() -> None:
    inverted = _ACC_LOOP_BODY.replace("br %empty, zero, loop(0:i64, 0.0:f32)", "br %empty, loop(0:i64, 0.0:f32), zero")
    inverted = inverted.replace("loop(%i2, %acc), done(%acc)", "loop(%i2, %acc2), done(%acc2)")
    cands = generate_semantic_mutations(inverted, _ACC_LOOP_HDR, expected=6.5, actual=0.0)
    assert cands[0].op_desc == "br_swap:entry_guard@L3" and cands[0].priority == 2
    assert "br %empty, zero, loop(0:i64, 0.0:f32)" in cands[0].body
    flip = next(c for c in cands if c.op_desc.startswith("br_swap:loop_continue"))
    assert flip.priority == 3 and "br %c, done(%acc2), loop(%i2, %acc2)" in flip.body


def test_ratio_guided_sub_swap_shift_and_duplicate_accumulation() -> None:
    hdr = "fn d(%a: i64, %b: i64) -> i64"
    neg = generate_semantic_mutations("entry:\n  %d: i64 = sub.i64 %b, %a\n  ret %d", hdr, expected=1.5, actual=-1.5)
    assert neg[0].op_desc == "ratio_sub_swap@L2" and neg[0].priority == 2 and "sub.i64 %a, %b" in neg[0].body

    body = "entry:\n  %o: i64 = shl.i64 %a, 3:i64\n  %r: i64 = add.i64 %o, %b\n  ret %r"
    two = generate_semantic_mutations(body, hdr, expected=-7.9, actual=-15.8)
    shift = {c.op_desc: c.priority for c in two}
    assert shift["ratio_shift:shl3->2@L2"] == 3 and shift["ratio_shift:shl3->4@L2"] == 7

    # Twin accumulators summed instead of the running accumulator (actual == 2 * expected).
    dup = _ACC_LOOP_BODY.replace(
        "loop(%i: i64, %acc: f32):", "loop(%i: i64, %acc: f32, %b2: f32):"
    ).replace("loop(0:i64, 0.0:f32)", "loop(0:i64, 0.0:f32, 0.0:f32)").replace(
        "br %c, loop(%i2, %acc), done(%acc)", "br %c, loop(%i2, %acc2, %acc2), done(%acc2)"
    )
    dup = dup.replace("done(%r: f32):\n  ret %r", "done(%r: f32):\n  %r2: f32 = add.f32 %r, %r\n  ret %r2")
    cands = generate_semantic_mutations(dup, _ACC_LOOP_HDR, expected=3.0, actual=6.0)
    assert any(c.op_desc.startswith("dup_acc_subst:%r->") and c.priority == 5 for c in cands)


def test_nan_guards_and_expected_zero_vector_relu_clamp() -> None:
    body = "entry:\n  %d: f32 = sub.f32 %a, %b\n  %s: f32 = sqrt.f32 %d\n  %q: f32 = div.f32 %s, %b\n  ret %q"
    cands = generate_semantic_mutations(body, "fn f(%a: f32, %b: f32) -> f32", expected=0.5, actual="nan")
    by = {c.op_desc: c for c in cands}
    g = by["nan_sqrt_domain_guard@L3"]
    assert g.priority == 2 and "%__rs1: f32 = max.f32 %d, 0.0:f32\n  %s: f32 = sqrt.f32 %__rs1" in g.body
    assert by["nan_div_eps_guard@L4"].priority == 2 and by["nan_sub_swap_before_sqrt@L2"].priority == 3
    assert not any("ret 0.0:f32" in c.body for c in cands)  # never hacks the return to a constant

    relu = """\
entry:
  %v: f32x4 = load.f32x4 %src
  %bv: f32x4 = splat.f32x4 %b
  %t: f32x4 = add.f32x4 %v, %bv
  %r: f32x4 = max.f32x4 %t, %bv
  store.f32x4 %out, %r
  ret"""
    rc = generate_semantic_mutations(relu, "fn k(%out: ptr, %src: ptr, %b: f32) -> void", expected=0.0, actual=-0.09)
    assert rc[0].op_desc == "zero_clamp:max_arg1->0@L5" and rc[0].priority == 3
    assert "%__rs1: f32x4 = splat.f32x4 0.0:f32\n  %r: f32x4 = max.f32x4 %t, %__rs1" in rc[0].body


def test_signature_tier_never_demotes_generic_priorities() -> None:
    # Pure oracle mismatch with no signature: the generic tiers keep their exact old priorities.
    old_style = generate_semantic_mutations(_ACC_LOOP_BODY, _ACC_LOOP_HDR, expected=5, actual=4)
    prios = {c.op_desc: c.priority for c in old_style}
    assert prios["cmp_flip:lt->le@L11"] == 11 - 5  # off-by-one boost (6) still applies
    # Same body from two operators: the best priority wins (here a timeout boosts the br swap to 4).
    t = generate_semantic_mutations(_ACC_LOOP_BODY, _ACC_LOOP_HDR, failure_kind="runtime_error", summary="timed out")
    swap = next(c for c in t if "br %c, done(%acc), loop(%i2, %acc)" in c.body)
    assert swap.priority == 3


def _wave3_or_skip() -> Path:
    import pytest

    if not WAVE3_RIGC.is_file():
        pytest.skip("Wave-3 rigc not available")
    return WAVE3_RIGC


def _run_fill_sum(rigc: Path, body: str, tmp: Path) -> tuple[int, str]:
    import subprocess

    src = (
        f"{_SMASH_HDR} {{\n{body.strip()}\n}}\n"
        "fn main() -> i64 {\nentry:\n  %r: i64 = call fill_sum(1:i64)\n  %m: i64 = sub.i64 %r, 100:i64\n  ret %m\n}\n"
    )
    (tmp / "m.rig").write_text(src)
    cp = subprocess.run([str(rigc), "m.rig", "-o", "m", "--stack-guard"], cwd=tmp, capture_output=True, timeout=20)
    if cp.returncode != 0:
        return -999, cp.stderr.decode(errors="replace")
    rr = subprocess.run(["./m"], cwd=tmp, capture_output=True, timeout=5)
    return rr.returncode, rr.stderr.decode(errors="replace")


def test_real_wave3_stack_smash_json_drives_bound_tightening_rescue(tmp_path: Path) -> None:
    from rigai.rig_solver import parse_runtime_guard_diagnostic, rescue_with_evaluator

    rigc = _wave3_or_skip()
    rc, err = _run_fill_sum(rigc, _SMASH_BODY, tmp_path)
    assert rc == 134  # REAL Wave-3 stack guard trap
    diag = parse_runtime_guard_diagnostic(err)
    assert diag and diag["err"] == "stack_smash" and diag["fn"] == "fill_sum" and diag["buf_size"] == 64
    assert diag["smash_offset"] == 64

    calls: list[str] = []

    def ev(body: str) -> bool:
        calls.append(body)
        d = tmp_path / f"c{len(calls)}"
        d.mkdir()
        return _run_fill_sum(rigc, body, d)[0] == 36  # sum(i + 1 for i < 16) - 100

    res = rescue_with_evaluator(_SMASH_BODY, _SMASH_HDR, ev, failure_kind="runtime_error",
                                summary=f"exited with code {rc}: {err}", max_workers=2, budget_s=20.0)
    assert res.rescued and res.op_desc == "oob_tighten:le->lt@L9"
    assert res.tested <= 2  # found in the very first wave
    assert "lt.i64 %i2, 16:i64" in res.verified_body


def _v7x_task(family: str) -> dict:
    from rigai.v73_trajectory_dataset import load_v7x_train_reference_tasks

    tasks = load_v7x_train_reference_tasks(families=(family,), per_family=1, include_kernels=True)
    assert len(tasks) == 1 and tasks[0]["split"] == "train"
    return tasks[0]


def _task_evaluator(rigc: Path):
    import sys

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import ablate_v73_iterative as ab
    from rigai.iterative_engineer import BudgetCap

    def ev(rec: dict, body: str):
        return ab.evaluate_task_candidate(rec, body, rigc_bin=rigc, spirv_val_bin=None, budget=BudgetCap(),
                                          measure_perf_if_parity=False, run_timeout_s=1.0)[0]

    return ev


def test_real_rigc_dead_accumulator_and_raw_index_ptradd_rescues() -> None:
    from rigai.rig_solver import rescue_with_evaluator
    from rigai.v73_trajectory_dataset import render_task_header

    rigc = _wave3_or_skip()
    ev = _task_evaluator(rigc)

    # 1) Dead accumulator (`%acc2` computed, `%acc` passed on) -> zero output -> dead_acc fix.
    rec = _v7x_task("meta_view_reduce")
    ref = rec["reference_body"].strip("\n")
    acc_line = next(ln for ln in ref.splitlines() if " = add.f32 " in ln)
    new_v, old_v = acc_line.split(":")[0].strip(), acc_line.split("add.f32 ")[1].split(",")[0].strip()
    buggy = "\n".join(
        ln.replace(new_v, old_v) if ln.strip().startswith("br ") else ln for ln in ref.splitlines()
    )
    assert buggy != ref
    o = ev(rec, buggy)
    assert o.compile_ok and not o.oracle_ok and o.first_failure is not None
    ff = o.first_failure
    res = rescue_with_evaluator(buggy, render_task_header(rec), lambda b: ev(rec, b).oracle_ok,
                                expected=ff.expected, actual=ff.actual, summary=o.reason, max_workers=2, budget_s=20.0)
    assert res.rescued and res.op_desc.startswith("dead_acc:"), res
    assert ev(rec, res.verified_body).oracle_ok

    # 2) Element index used as a raw ptradd byte offset in a SIMD kernel -> real crash -> scaled index.
    rec = _v7x_task("opt_gpu_vec4_affine")
    ref = rec["reference_body"].strip("\n")
    off_line = next(ln for ln in ref.splitlines() if "shl.i64" in ln and "%off" in ln.split("=")[0])
    base_v = off_line.split("shl.i64 ")[1].split(",")[0].strip()
    buggy = "\n".join(ln.replace("%off", base_v) for ln in ref.splitlines() if ln != off_line)
    o = ev(rec, buggy)
    assert o.compile_ok and o.reason.startswith("run_fail"), o.reason  # real SIGSEGV / guard trap
    assert "segfault" in (o.compile_error or "") or "stack_smash" in (o.compile_error or "")
    res = rescue_with_evaluator(buggy, render_task_header(rec), lambda b: ev(rec, b).oracle_ok,
                                failure_kind="runtime_error", summary=f"{o.compile_error} {o.reason}",
                                max_workers=2, budget_s=20.0)
    assert res.rescued and res.op_desc.startswith("ptradd_scale_index:"), res
    assert res.tested <= 8
