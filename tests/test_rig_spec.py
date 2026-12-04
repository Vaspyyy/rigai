"""Tests for RigSpec non-English formal agent protocol, executable interpreter, and Puny integration."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest

from rigai.protocol import (
    AcceptanceSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    TokenUsage,
    WorkOrder,
    WorkerCandidate,
    WorkerContext,
)
from rigai.puny import FeatureSpec, PunyOrchestrator
from rigai.repair_slice import format_compact_repair_tail
from rigai.rig_build import RigBuildCache
from rigai.rig_spec import (
    RigSpecError,
    compile_rig_spec_to_abi_contract,
    compile_rig_spec_to_formal_ir,
    eval_rig_spec,
    eval_rig_spec_kernel,
    format_rig_spec_module,
    parse_rig_spec,
    parse_rig_spec_module,
)
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    RIGINFER_RIGSPEC_DELTA_MODULE,
    RIGINFER_RIGSPEC_MODULE,
    _outer_test_problem,
    run_riginfer_outer_oracle,
)
from rigai.workers import (
    ScriptedWorker,
    build_worker_messages,
    is_formal_prompt_version,
    is_wire_prompt_version,
    parse_worker_text,
)


def test_rigspec_module_parse_roundtrip_and_dag() -> None:
    mod = parse_rig_spec_module(RIGINFER_RIGSPEC_MODULE)
    assert len(mod.functions) == 9

    # Canonical formatting must be 100% lossless and idempotent
    canon1 = format_rig_spec_module(mod)
    mod2 = parse_rig_spec_module(canon1)
    assert format_rig_spec_module(mod2) == canon1

    # Compact header-delta form bound against the `.rig` skeleton must match standalone AST identically!
    skeleton_src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    mod_delta = parse_rig_spec_module(RIGINFER_RIGSPEC_DELTA_MODULE, rig_source=skeleton_src)
    assert format_rig_spec_module(mod_delta) == canon1
    assert format_rig_spec_module(parse_rig_spec_module(mod.delta_text(), rig_source=skeleton_src)) == canon1

    # Dependency graph extracted strictly from AST must match declared RigInfer DAG
    dep_graph = mod.dependency_graph()
    for spec in RIGINFER_NODE_SPECS:
        assert set(dep_graph[spec.fn_name]) == set(spec.deps)

    # AST wrapper classification: riginfer_q8_gemv_row is a pure helper wrapper; others are not
    assert mod.by_name["riginfer_q8_gemv_row"].is_pure_wrapper is True
    assert mod.by_name["riginfer_rmsnorm_f32"].is_pure_wrapper is False
    assert mod.by_name["riginfer_q8_gemv_mat"].is_pure_wrapper is False
    assert mod.by_name["riginfer_q8_gemv_mat"].uses_alloca is True
    assert mod.by_name["riginfer_k_residual_add_f32"].is_kernel is True
    assert mod.by_name["riginfer_k_residual_add_f32"].uses_gid is True
    assert "i8" in mod.by_name["riginfer_dequant_q8_vec"].ptr_elem_types


def test_rigspec_rejects_malformed_inputs() -> None:
    with pytest.raises(RigSpecError):
        parse_rig_spec("not a header\n  ret")
    with pytest.raises(RigSpecError):
        parse_rig_spec("@fn bad(x:bogus) -> void\n  ret")
    with pytest.raises(RigSpecError):
        parse_rig_spec("@fn empty(x:i64) -> void")
    with pytest.raises(RigSpecError):
        parse_rig_spec("@fn bad_stmt(x:i64) -> void\n  ???")


def test_rigspec_executable_semantics_match_all_9_riginfer_oracles_and_outer_e2e() -> None:
    mod = parse_rig_spec_module(RIGINFER_RIGSPEC_MODULE)

    # 1. dequant_q8_vec: signed i8 two's complement + n<=0 guard
    dst = [-777.25] * 4
    eval_rig_spec(mod.by_name["riginfer_dequant_q8_vec"], [dst, [0, 127, 255, 128], 0.25, 4], module=mod)
    assert dst == pytest.approx([0.0, 31.75, -0.25, -32.0], abs=1e-6)
    sentinel = [-777.25] * 2
    eval_rig_spec(mod.by_name["riginfer_dequant_q8_vec"], [sentinel, [10, 20], 0.5, 0], module=mod)
    assert sentinel == [-777.25, -777.25]

    # 2. vec_dot_f32
    dot = eval_rig_spec(
        mod.by_name["riginfer_vec_dot_f32"], [[1.0, -2.0, 3.0, 4.0], [0.5, 1.5, -2.0, 0.25], 4], module=mod
    )
    assert dot == pytest.approx(-7.5, abs=1e-6)
    assert eval_rig_spec(mod.by_name["riginfer_vec_dot_f32"], [[1.0], [2.0], 0], module=mod) == 0.0

    # 3. rms_inv_scale
    inv = eval_rig_spec(mod.by_name["riginfer_rms_inv_scale"], [[1.0, -2.0, 3.0, -4.0], 4, 1e-5], module=mod)
    assert inv == pytest.approx(1.0 / math.sqrt(30.0 / 4.0 + 1e-5), abs=1e-6)

    # 4. Full composed Outer E2E transformer forward step via RigSpec interpreter!
    prob = _outer_test_problem()
    dim = prob["dim"]
    hidden = prob["hidden"]
    h = [0.0] * dim
    eval_rig_spec(
        mod.by_name["riginfer_rmsnorm_f32"],
        [h, list(prob["x"]), list(prob["norm_w"]), dim, prob["eps"]],
        module=mod,
    )
    eval_rig_spec(
        mod.by_name["riginfer_rope_apply_pair"],
        [h, list(prob["cos_t"]), list(prob["sin_t"]), dim // 2],
        module=mod,
    )
    gate = [0.0] * hidden
    up = [0.0] * hidden
    eval_rig_spec(
        mod.by_name["riginfer_q8_gemv_mat"],
        [gate, list(prob["w_gate_u8"]), list(prob["s_gate"]), h, hidden, dim],
        module=mod,
    )
    eval_rig_spec(
        mod.by_name["riginfer_q8_gemv_mat"],
        [up, list(prob["w_up_u8"]), list(prob["s_up"]), h, hidden, dim],
        module=mod,
    )
    ffn_h = [0.0] * hidden
    eval_rig_spec(
        mod.by_name["riginfer_relu2_gate_f32"],
        [ffn_h, gate, up, hidden],
        module=mod,
    )
    ffn = [0.0] * dim
    eval_rig_spec(
        mod.by_name["riginfer_q8_gemv_mat"],
        [ffn, list(prob["w_down_u8"]), list(prob["s_down"]), ffn_h, dim, hidden],
        module=mod,
    )
    out = [-999.5] * (dim + 2)
    eval_rig_spec_kernel(
        mod.by_name["riginfer_k_residual_add_f32"],
        [out, list(prob["x"]), ffn, dim],
        grid_x=dim + 2,
        module=mod,
    )
    assert out[:dim] == pytest.approx(prob["expected_out"], abs=1e-5)
    assert out[dim:] == [-999.5, -999.5]


def test_rigspec_ast_compilers_avoid_wrapper_stride_leakage() -> None:
    mod = parse_rig_spec_module(RIGINFER_RIGSPEC_MODULE)

    # Pure helper wrapper must NOT receive spurious loop/stride/sitofp hints
    row_fn = mod.by_name["riginfer_q8_gemv_row"]
    dep_sigs = ("fn riginfer_dequant_q8_vec(%dst: ptr, %qs: ptr, %scale: f32, %n: i64) -> void",)
    compiled_row = compile_rig_spec_to_abi_contract(row_fn, dep_sigs)
    assert "elem_ptr.f32" not in compiled_row
    assert "load8.i64" not in compiled_row
    assert "call <fn>" in compiled_row

    formal_row = compile_rig_spec_to_formal_ir(row_fn, dep_sigs)
    assert "@abi calls={" in formal_row
    assert "f32*=4B" not in formal_row

    # Leaf i8* dequant kernel MUST receive i8 sign-extension + f32 stride lowering from AST
    # and MUST NOT leak non-Rig `i8*` header types into the lowered contract!
    dq_fn = mod.by_name["riginfer_dequant_q8_vec"]
    compiled_dq = compile_rig_spec_to_abi_contract(dq_fn)
    assert "i8*" not in compiled_dq
    assert "load8.i64" in compiled_dq
    assert "sitofp.f32" in compiled_dq
    assert "elem_ptr.f32" in compiled_dq

    formal_dq = compile_rig_spec_to_formal_ir(dq_fn)
    assert "@abi " in formal_dq
    assert "i8*(%qs)=1B(load8.i64,shl.i64 56,sar.i64 56,sitofp.f32)" in formal_dq
    assert "f32*(%dst)=4B" in formal_dq


def test_formal_worker_prompts_repair_tail_and_clarify_tags() -> None:
    assert is_wire_prompt_version("v4_wire_formal")
    assert is_formal_prompt_version("v4_wire_formal")
    assert is_formal_prompt_version("v3_compact_formal")
    assert not is_formal_prompt_version("v4_wire")

    wo = WorkOrder(
        order_id="o1",
        source=SourceIdentity("r", "c", "f.rig", "foo", "deadbeef"),
        scope=ScopeSpec("foo", ("i64",), "i64", ("pure",)),
        contract="@fn foo(x:i64) -> i64 [pure]\n  ret x + 1",
        acceptance=AcceptanceSpec("check-foo", "foo(1)==2"),
    )
    fb = RepairFeedback(
        kind="oracle_mismatch",
        summary="mismatch",
        failing_input={"x": 1},
        expected=2,
        actual=0,
        failed_body="entry:\n  ret 0:i64",
    )
    ctx = WorkerContext(
        work_order=wo,
        target_header="fn foo(%x: i64) -> i64",
        current_function_source="fn foo(%x: i64) -> i64 {\nentry:\n  ret 0:i64\n}",
        neighbor_sources=(),
        helper_signatures=(),
        attempt=2,
        feedback=fb,
    )
    msgs = build_worker_messages(ctx, prompt_version="v4_wire_formal")
    assert msgs[0]["content"].startswith("@role rig-wire-ssa-worker")
    assert "@fn foo" in msgs[1]["content"]
    assert "@spec\n@fn foo(x:i64)" in msgs[1]["content"]
    assert "@fail oracle_mismatch" in msgs[1]["content"]
    assert "@ce in=" in msgs[1]["content"]
    assert "Previous attempt failed" not in msgs[1]["content"]

    tail = format_compact_repair_tail(fb, wire_mode=True, target_header=ctx.target_header, formal_mode=True)
    assert "@fix ```rigwire" in tail

    # Structured CLARIFY[tag]: ... parsing
    c_tagged = parse_worker_text("CLARIFY[rounding]: floor vs trunc for negative x", TokenUsage())
    assert c_tagged.kind == "clarify"
    assert c_tagged.reason == "rounding"
    assert c_tagged.question == "floor vs trunc for negative x"

    c_plain = parse_worker_text("CLARIFY: what is axis order?", TokenUsage())
    assert c_plain.kind == "clarify"
    assert c_plain.reason is None
    assert c_plain.question == "what is axis order?"


def test_puny_end_to_end_from_rig_spec_module() -> None:
    fspec = FeatureSpec.from_rig_spec_module(
        feature_id="riginfer_rigspec_test",
        module_path=RIGINFER_FIXTURE,
        rig_spec_text=RIGINFER_RIGSPEC_MODULE,
        check_names={s.fn_name: s.check_name for s in RIGINFER_NODE_SPECS},
    )
    assert fspec.goal == ""
    assert len(fspec.nodes) == 9

    worker = ScriptedWorker(
        lambda ctx: WorkerCandidate(
            kind="patch",
            body=RIGINFER_REFERENCE_BODIES[ctx.work_order.scope.function_name],
        )
    )
    with tempfile.TemporaryDirectory(prefix="test_rigspec_puny_") as td:
        cache = RigBuildCache(Path(td) / "manifest.json")
        puny = PunyOrchestrator(build_cache=cache, spec_compile_mode="rigspec_formal")
        rep = puny.build(fspec, worker, outer_oracle_fn=run_riginfer_outer_oracle)
        assert rep.nodes_passed == 9
        assert rep.nano_verified == 9
        assert rep.outer_oracle is not None and rep.outer_oracle["passed"] is True

        # Warm rebuild must hit 9/9 Merkle cache entries
        rep_warm = puny.build(fspec, worker, outer_oracle_fn=run_riginfer_outer_oracle)
        assert rep_warm.cache_hits == 9
        assert rep_warm.outer_oracle is not None and rep_warm.outer_oracle["passed"] is True
