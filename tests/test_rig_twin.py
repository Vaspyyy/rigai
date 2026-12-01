"""Tests for §8.5 RigTwin dual-backend native differential self-oracle & AVX2 speedup."""

from __future__ import annotations

from rigai.compiler import default_rigc_bin
from rigai.rig_twin import (
    RIGINFER_RELU2_GATE_F32_AVX2_BODY,
    RIGINFER_VEC_DOT_F32_AVX2_BODY,
    run_dot_f32_rigtwin,
    run_kernel_cpu_dispatch_rigtwin,
    run_relu2_gate_f32_rigtwin,
)


def test_rigtwin_vec_dot_avx2_passes_10k_fuzz_and_3x_speedup() -> None:
    rb = default_rigc_bin()
    rep = run_dot_f32_rigtwin(n_inputs=10000, vec_len=2048, iters=5000, rigc_bin=rb)
    assert rep.fuzz_passed, rep.error
    assert rep.passed_10ms_fuzz_gate
    assert rep.speedup_x > 3.0
    assert rep.passed_3x_gate


def test_rigtwin_relu2_gate_avx2_passes_10k_fuzz_and_3x_speedup() -> None:
    rb = default_rigc_bin()
    rep = run_relu2_gate_f32_rigtwin(n_inputs=10000, vec_len=2048, iters=5000, rigc_bin=rb)
    assert rep.fuzz_passed, rep.error
    assert rep.passed_10ms_fuzz_gate
    assert rep.speedup_x > 3.0
    assert rep.passed_3x_gate


def test_rigtwin_catches_tail_bug_and_verifies_kernel_cpu_dispatch() -> None:
    rb = default_rigc_bin()
    buggy_dot = RIGINFER_VEC_DOT_F32_AVX2_BODY.replace(
        "br %has_tail, tail(%it, %hsum), done(%hsum)",
        "br done(%hsum)",
    )
    neg = run_dot_f32_rigtwin(twin_body=buggy_dot, n_inputs=1000, vec_len=64, iters=10, rigc_bin=rb)
    assert not neg.fuzz_passed
    assert neg.fuzz_exit_code == 42

    buggy_relu = RIGINFER_RELU2_GATE_F32_AVX2_BODY.replace(
        "br %has_tail, tail(%it), done",
        "br done",
    )
    neg_r = run_relu2_gate_f32_rigtwin(twin_body=buggy_relu, n_inputs=1000, vec_len=64, iters=10, rigc_bin=rb)
    assert not neg_r.fuzz_passed
    assert neg_r.fuzz_exit_code == 42

    k_rep = run_kernel_cpu_dispatch_rigtwin(n_cases=128, rigc_bin=rb)
    assert k_rep["passed"], k_rep.get("error")
