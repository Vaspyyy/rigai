"""Unit tests for v7-Kernel specialized GPU/FP16/Q4/Flash-Attn/Opt curriculum & Rig-Wire subgroup ops.

100% CPU-verifiable (`rigc` + `spirv-val` + `std/kcpu.rig` `cpu_dispatch`) — ZERO GPU usage.
"""

from __future__ import annotations

import pytest

from rigai.compiler import default_rigc_bin
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4
from rigai.kernel_curriculum import (
    FORBIDDEN_ENGINE_KERNEL_NAMES,
    build_sft_records_for_spec,
    generate_kernel_curriculum_specs,
    guard_curriculum_fn_name,
    verify_kernel_problem_spec,
)
from rigai.rig_wire import rig_to_wire, wire_to_rig
from rigai.riginfer_stage2 import validate_rig_spirv


def test_rig_wire_roundtrip_vulkan_subgroup_and_fp16_ops() -> None:
    """Verify `rig_to_wire` / `wire_to_rig` handles all dotless Vulkan subgroup, LDS, and FP16 ops."""
    header = "kernel fn k_demo(%in: ptr, %out: ptr, %n: i64) -> void workgroup [32, 1, 1] shared [256]"
    body = """entry:
  %ln: i32 = sg_lane
  %sg: i32 = sg_id
  %ss: i32 = sg_size
  %el: bool = sg_elect
  %any: bool = sg_any %el
  %all: bool = sg_all %el
  %ln64: i64 = zext.i64 %ln
  %byte: i64 = shl.i64 %ln64, 3:i64
  %p: ptr = ptradd.ptr %in, %byte
  %v: f32x4 = load16.f32x4 %p
  %v0: f32 = extract.f32 %v, 0:i64
  %s: f32 = sg_add.f32 %v0
  %sh: i32 = sg_shuffle.i32 %ln, 1:i32
  %bc: i32 = sg_bcast.i32 %sg
  %so: i32 = shl.i32 %ln, 2:i32
  lds_store.f32 %so, %s
  barrier
  %lv: f32 = lds_load.f32 %so
  %s2: i32 = add.i32 %sh, %bc
  %s3: i32 = add.i32 %s2, %ss
  %cond: bool = and.bool %any, %all
  br %cond, write, done
write:
  %q: ptr = ptradd.ptr %out, %byte
  store16.f32x4 %q, %v
  %sf: f32 = sitofp.f32 %s3
  %sum: f32 = add.f32 %lv, %sf
  store.f32 %out, %sum
  br done
done:
  ret"""

    wire = rig_to_wire(body, header)
    rt = wire_to_rig(wire, header)
    assert "sg_lane" in rt and ": i32 = sg_lane" in rt
    assert ": i32 = sg_id" in rt
    assert ": i32 = sg_size" in rt
    assert ": bool = sg_elect" in rt
    assert ": bool = sg_any" in rt
    assert ": bool = sg_all" in rt
    assert "sg_shuffle.i32" in rt and ", 1:i32" in rt
    assert "load16.f32x4" in rt and "store16.f32x4" in rt
    assert "lds_store.f32" in rt and "lds_load.f32" in rt and "barrier" in rt

    spv = validate_rig_spirv(f"{header} {{\n{rt}\n}}\n", rigc_bin=default_rigc_bin(), stem="wire_sg_demo")
    assert spv.compile_ok and spv.spirv_val_ok, f"Round-tripped kernel failed SPIR-V validation: {spv.error}"


def test_eval_guard_blocks_all_eval_and_engine_names() -> None:
    """Curriculum generator MUST reject all v4 eval tasks, `riginfer_*`, and `riginfer_engine_gpu` kernels."""
    for forbidden in list(FORBIDDEN_EVAL_NAMES_V4)[:12]:
        with pytest.raises(ValueError):
            guard_curriculum_fn_name(forbidden)
    for engine_k in FORBIDDEN_ENGINE_KERNEL_NAMES:
        with pytest.raises(ValueError):
            guard_curriculum_fn_name(engine_k)
    for stage_fn in ("riginfer_rwt_q4_gemv_row", "riginfer_k_rwt_q4_gemv", "riginfer_gqa_attn_step"):
        with pytest.raises(ValueError):
            guard_curriculum_fn_name(stage_fn)
    # Valid independent kernel curriculum name passes cleanly
    guard_curriculum_fn_name("kc_vk_sg_row_add_0")


def test_kernel_curriculum_all_generators_verify_and_emit_sft_rlvr() -> None:
    """Generate verified instances from all 12 kernel-curriculum generators (all 5 families + Stage-2 CPU targets)
    and verify `rigc` + `spirv-val` + `cpu_dispatch`/CPU oracle + `Rig-Wire` round-trip + clean compile-repair SFT/RLVR."""
    specs = generate_kernel_curriculum_specs(seed=42, per_archetype=3)
    assert len(specs) == 36
    families = {s.family for s in specs}
    assert families == {
        "vk_subgroup_lds",
        "fp16_storage_kv",
        "quant_bitpack_gemv",
        "flash_attn_softmax",
        "hw_kernel_opt_pairs",
    }

    rigc = default_rigc_bin()
    v3_total = 0
    v4_total = 0
    compile_repairs = 0

    for spec in specs:
        res = verify_kernel_problem_spec(spec, rigc_bin=rigc, verify_stub_fails=True)
        assert res["ok"], f"{spec.prob_id} ({spec.archetype}) failed verification: {res.get('error')}"
        assert res["roundtrip_ok"] is True
        if spec.is_kernel:
            assert res["spirv_val_ok"] is True

        rlvr = spec.to_rlvr_record()
        assert "reference_body" not in rlvr
        assert rlvr["fn_name"] == spec.fn_name
        assert rlvr["family"] == spec.family

        recs_v3 = build_sft_records_for_spec(spec, prompt_version="v3_compact", rigc_bin=rigc)
        recs_v4 = build_sft_records_for_spec(spec, prompt_version="v4_wire", rigc_bin=rigc)
        assert len(recs_v3) >= 1 and len(recs_v4) >= 1
        assert recs_v3[0]["messages"][-1]["content"].startswith("```rig\n")
        assert recs_v4[0]["messages"][-1]["content"].startswith("```rigwire\n")
        for r in recs_v3 + recs_v4:
            if r["subkind"] == "kernel_compile_repair":
                assert "no_main" not in r["messages"][-2]["content"], (
                    f"Spurious no_main diagnostic in {spec.prob_id} compile-repair!"
                )
        v3_total += len(recs_v3)
        v4_total += len(recs_v4)
        compile_repairs += sum(1 for r in recs_v3 if r["subkind"] == "kernel_compile_repair")

    assert v3_total > 36 and v4_total > 36
    assert compile_repairs >= 18
