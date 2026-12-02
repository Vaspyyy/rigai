"""Tests for Track 1: `.rwt` Q4_S64 weight format, RigInfer Stage-2 kernels & oracles,
RigTwin 3-way differential verification, RigMutant oracle hardening, RigInfer-JIT static
shape SPIR-V emission, and §8.8 22-node Branching Tree-N-Gram speculation simulator.

100% CPU-verifiable — ZERO GPU usage.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest

from rigai.compiler import compile_rig, default_rigc_bin
from rigai.oracles import run_oracle
from rigai.rig_mutant import audit_oracle_with_rigmutant
from rigai.riginfer_jit import (
    RAI_MODEL_SHAPES,
    RigInferJIT,
    TreeNGramDrafter,
    simulate_tree_vs_linear_speculation,
    verify_tree_against_ground_truth,
)
from rigai.riginfer_stage2 import (
    RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY,
    RIGINFER_STAGE2_FIXTURE,
    RIGINFER_STAGE2_NODE_MAP,
    RIGINFER_STAGE2_NODE_SPECS,
    RIGINFER_STAGE2_REFERENCE_BODIES,
    assemble_stage2_reference_source,
    run_riginfer_stage2_outer_oracle,
    run_rwt_q4_rigtwin_differential,
)
from rigai.rwt_format import (
    RWT_BPW,
    compact_dead_ffn_channels,
    dequant_q4_s64_row,
    estimate_rwt_gemv_bytes,
    pack_q4_s64,
    read_rwt_file,
    rwt_q4_gemv_mat_ref,
    write_rwt_file,
)


def test_rwt_q4_s64_pack_roundtrip_and_container(tmp_path: Path) -> None:
    # Include hidden=896 (0.5B — previously broken by 256-elem GGUF super-blocks!)
    weights = [
        [math.sin(r * 13.0 + c * 0.17) * 1.5 for c in range(896)]
        for r in range(3)
    ]
    mat = pack_q4_s64("q_proj_05b", weights)
    assert mat.rows == 3 and mat.cols == 896
    assert mat.effective_bpw == pytest.approx(RWT_BPW, abs=1e-6)

    # Check quantization accuracy against original floats
    for r in range(3):
        deq = dequant_q4_s64_row(mat, r)
        assert len(deq) == 896
        max_q_err = max(abs(a - b) for a, b in zip(deq, weights[r]))
        assert max_q_err < 0.15

    # Binary `.rwt` container round-trip + SHA-256 verification
    rwt_path = tmp_path / "layer0.rwt"
    info = write_rwt_file(rwt_path, [mat], metadata={"model": "rai3-0.5b"})
    assert info["n_tensors"] == 1
    hdr, loaded = read_rwt_file(rwt_path)
    assert hdr["format"] == "Q4_S64"
    assert hdr["bpw"] == RWT_BPW
    assert loaded["q_proj_05b"] == mat

    # Corrupt one payload byte -> SHA-256 integrity MUST reject!
    corrupted = bytearray(rwt_path.read_bytes())
    corrupted[-1] ^= 0xFF
    bad_path = tmp_path / "corrupt.rwt"
    bad_path.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_rwt_file(bad_path)


def test_rwt_offline_dead_ffn_channel_compaction() -> None:
    # 128 FFN channels -> prune 50 dead channels -> compacts to 128 (or prune 70 -> compacts to 64!)
    hidden = 64
    inter = 128
    w_gate = [[float((i + h) % 7 - 3) * 0.25 for h in range(hidden)] for i in range(inter)]
    w_up = [[float((i * 3 + h) % 5 - 2) * 0.25 for h in range(hidden)] for i in range(inter)]
    w_down = [[float((h * 2 + i) % 9 - 4) * 0.2 for i in range(inter)] for h in range(hidden)]
    active = [i < 50 for i in range(inter)]  # 50 active -> pads cleanly to 64 (1 tile)!

    ng, nu, nd, kept = compact_dead_ffn_channels(w_gate, w_up, w_down, active)
    assert len(ng) == 64 and len(nu) == 64 and len(nd) == hidden and len(nd[0]) == 64
    assert len(kept) == 64

    # Verify exact mathematical equivalence of compacted ReLU^2 FFN output
    x = [0.1 * (h - 32) for h in range(hidden)]

    def _ffn(wg: list[list[float]], wu: list[list[float]], wd: list[list[float]], mask: list[bool] | None) -> list[float]:
        mid = []
        for i in range(len(wg)):
            if mask is not None and not mask[i]:
                mid.append(0.0)
                continue
            g = sum(a * b for a, b in zip(wg[i], x))
            u = sum(a * b for a, b in zip(wu[i], x))
            mid.append((max(0.0, g) ** 2) * u)
        return [sum(a * b for a, b in zip(row, mid)) for row in wd]

    ref = _ffn(w_gate, w_up, w_down, active)
    comp = _ffn(ng, nu, nd, None)
    assert max(abs(a - b) for a, b in zip(ref, comp)) < 1e-6


def test_stage2_all_9_unit_oracles_and_outer_e2e_oracle() -> None:
    rb = default_rigc_bin()
    src = assemble_stage2_reference_source()
    with tempfile.TemporaryDirectory(prefix="test_s2_") as tmp:
        p = Path(tmp) / RIGINFER_STAGE2_FIXTURE.name
        p.write_text(src, encoding="utf-8")
        for spec in RIGINFER_STAGE2_NODE_SPECS:
            res = run_oracle(spec.check_name, rb, p, p.name, timeout_s=5.0)
            assert res.passed, f"{spec.fn_name} failed: {res.summary}"
        outer = run_riginfer_stage2_outer_oracle(rb, p, timeout_s=10.0)
        assert outer["passed"], f"Outer Stage-2 oracle failed: {outer}"
        assert outer["max_abs_err"] < 1e-4
        assert outer["max_q_gpu_err"] < 1e-4
        assert outer["top_token_got"] == outer["top_token_exp"]
        assert outer["tree_accepted_got"] == outer["tree_accepted_exp"]


def test_stage2_rigtwin_3way_differential_and_negative_control() -> None:
    rb = default_rigc_bin()
    # Positive control: scalar vs AVX2 f32x8 + cpu_dispatch Vulkan subgroup kernel + spirv-val
    rep = run_rwt_q4_rigtwin_differential(rigc_bin=rb, fuzz_iters=256)
    assert rep["passed"], f"RigTwin Stage-2 failed: {rep}"
    assert rep["spirv"]["compile_ok"] and rep["spirv"]["spirv_val_ok"]

    # Negative control: inject offset-8 bug (8 -> 7) in AVX2 twin -> MUST be caught!
    buggy_avx2 = RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY.replace("splat.i32x8 8:i64", "splat.i32x8 7:i64")
    neg = run_rwt_q4_rigtwin_differential(rigc_bin=rb, avx2_body=buggy_avx2, fuzz_iters=64)
    assert not neg["passed"]
    assert neg["exit_code"] == 42


def test_stage2_rigmutant_oracle_integrity_sample() -> None:
    rb = default_rigc_bin()
    src = assemble_stage2_reference_source()
    # Audit representative Stage-2 non-kernel unit oracles (gentle 2-worker CPU mode)
    for fn_name in (
        "riginfer_rwt_q4_gemv_row",
        "riginfer_softmax_inplace_f32",
        "riginfer_argmax_f32",
        "riginfer_rwt_q4_gemv_mat",
    ):
        spec = RIGINFER_STAGE2_NODE_MAP[fn_name]
        rep = audit_oracle_with_rigmutant(
            original_source=src,
            fn_name=fn_name,
            verified_body=RIGINFER_STAGE2_REFERENCE_BODIES[fn_name],
            check_name=spec.check_name,
            target_filename=RIGINFER_STAGE2_FIXTURE.name,
            rigc_bin=rb,
            max_mutants=24,
            max_workers=2,
            min_kill_rate=0.90,
        )
        assert rep.passed_gate, f"RigMutant failed on {fn_name}: true={rep.true_kill_rate:.3f}"


def test_riginfer_jit_presets_spirv_and_gpu_bench_compile() -> None:
    rb = default_rigc_bin()
    for name, spec in RAI_MODEL_SHAPES.items():
        spec.validate_rwt_alignment()
        assert spec.total_rwt_weight_bytes() > 0

    # Verify 0.5B hidden=896 AND 2x-unrolled 512 with cpu_dispatch + spirv-val
    r896 = RigInferJIT.verify_static_kernel_cpu_and_spirv(
        "k_test_8x896", 8, 896, verify_cpu_dispatch=True, rigc_bin=rb
    )
    assert r896["spirv"]["compile_ok"] and r896["spirv"]["spirv_val_ok"]
    assert r896["cpu_dispatch_passed"] and r896["max_abs_err"] < 1e-4

    r512 = RigInferJIT.verify_static_kernel_cpu_and_spirv(
        "k_test_12x512", 12, 512, unroll_words=2, verify_cpu_dispatch=True, rigc_bin=rb
    )
    assert r512["spirv"]["compile_ok"] and r512["spirv"]["spirv_val_ok"]
    assert r512["cpu_dispatch_passed"] and r512["max_abs_err"] < 1e-4

    # Verify 3584x3584 std/gpu.rig RTX 3070 gate program compiles cleanly (ZERO GPU run!)
    gpu_src = RigInferJIT.emit_gpu_gemv_benchmark_program(
        3584, 3584, rigvk_helper_path=str(rb.parent / "rigvk")
    )
    with tempfile.TemporaryDirectory(prefix="test_gpu_compile_") as tmp:
        td = Path(tmp)
        sp = td / "bench_3584.rig"
        sp.write_text(gpu_src, encoding="utf-8")
        comp = compile_rig(rb, sp, td / "bench_3584_bin", stack_guard=True)
        assert comp.ok, f"std/gpu.rig 3584x3584 failed to compile: {comp.stderr_raw}"
    assert estimate_rwt_gemv_bytes(3584, 3584)["bpw"] == RWT_BPW


def test_tree_ngram_beats_linear_on_branching_rig_patterns() -> None:
    # Distinct branching Rig SSA idioms: each prefix has 3 equiprobable continuations
    train = []
    for base in (100, 200, 300, 400):
        for br in (10, 20, 30):
            train.append([base, base + 1, base + 2, base + br, base + br + 1, base + br + 2, base + br + 3, base + br + 4])
    train = train * 4
    # Unseen combinations picking non-top-1 branches at each prefix
    eval_seqs = [
        [100, 101, 102, 120, 121, 122, 123, 124, 200, 201, 202, 230, 231, 232, 233, 234],
        [300, 301, 302, 320, 321, 322, 323, 324, 400, 401, 402, 430, 431, 432, 433, 434],
    ]
    res = simulate_tree_vs_linear_speculation(
        train, eval_seqs, prompt_prefix_len=3, linear_m=16, tree_nodes=22, tree_branch=3
    )
    assert res["tree_over_linear_step_speedup"] > 1.2
    assert res["tree_tokens_per_step"] > res["linear_tokens_per_step"]
    # Also test verify_tree_against_ground_truth directly
    drafter = TreeNGramDrafter(max_order=4)
    drafter.fit(train)
    dt = drafter.draft_tree([100, 101, 102], [100, 101, 102], max_nodes=22, max_branch=3)
    assert dt.n_nodes <= 22
    assert verify_tree_against_ground_truth(dt, [120, 121, 122, 123, 124]) >= 4
