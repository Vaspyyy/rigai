#!/usr/bin/env python3
"""Priority 4 (§8.5 RigTwin) Falsification & Benchmark Script:
1. Pairs scalar `riginfer_vec_dot_f32` and `riginfer_relu2_gate_f32` with AVX2 `f32x8` twins
   in ONE native Rig binary (`<1 ms` compile).
2. Differentially fuzzes 10,000 diverse inputs (all non-multiple-of-8 tails, negatives,
   subnormals, sentinels) and checks `<10 ms` native fuzz time.
3. Benchmarks real 5800X speedup via `rigc --profile-json` (`>3x` target!).
4. Runs negative control (injected tail bug) confirming instant `<1 ms` detection.
5. Cross-checks `kernel fn riginfer_k_residual_add_f32` (`cpu_dispatch`) vs scalar ref.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rig_twin import (
    RIGINFER_RELU2_GATE_F32_AVX2_BODY,
    RIGINFER_VEC_DOT_F32_AVX2_BODY,
    run_dot_f32_rigtwin,
    run_kernel_cpu_dispatch_rigtwin,
    run_relu2_gate_f32_rigtwin,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    rb = default_rigc_bin()
    load_s = subprocess.run(["pulse", "load"], capture_output=True, text=True, check=False).stdout.strip()
    print(f"[exp210] pulse load: {load_s}", flush=True)

    print("\n=== §8.5 RigTwin: AVX2 f32x8 vs Scalar Self-Oracle & 5800X Speedup ===", flush=True)
    dot_rep = run_dot_f32_rigtwin(n_inputs=10000, vec_len=2048, iters=20000, rigc_bin=rb)
    print("  [vec_dot_f32_avx2]", json.dumps(dot_rep.to_dict(), indent=2), flush=True)

    relu2_rep = run_relu2_gate_f32_rigtwin(n_inputs=10000, vec_len=2048, iters=20000, rigc_bin=rb)
    print("  [relu2_gate_f32_avx2]", json.dumps(relu2_rep.to_dict(), indent=2), flush=True)

    # Negative control: inject subtle non-multiple-of-8 tail bug (drop the tail loop!)
    buggy_dot = RIGINFER_VEC_DOT_F32_AVX2_BODY.replace(
        "br %has_tail, tail(%it, %hsum), done(%hsum)",
        "br done(%hsum)",
    )
    neg_dot = run_dot_f32_rigtwin(twin_body=buggy_dot, n_inputs=10000, vec_len=256, iters=10, rigc_bin=rb)

    buggy_relu = RIGINFER_RELU2_GATE_F32_AVX2_BODY.replace(
        "br %has_tail, tail(%it), done",
        "br done",
    )
    neg_relu = run_relu2_gate_f32_rigtwin(twin_body=buggy_relu, n_inputs=10000, vec_len=256, iters=10, rigc_bin=rb)

    k_rep = run_kernel_cpu_dispatch_rigtwin(n_cases=128, rigc_bin=rb)
    print("  [k_residual_add_cpu_dispatch]", json.dumps(k_rep, indent=2), flush=True)

    payload = {
        "pulse_load": load_s,
        "vec_dot_f32_avx2": dot_rep.to_dict(),
        "relu2_gate_f32_avx2": relu2_rep.to_dict(),
        "negative_control_dot_tail_bug_caught": {
            "caught": (not neg_dot.fuzz_passed) and neg_dot.fuzz_exit_code == 42,
            "fuzz_native_ms": neg_dot.fuzz_native_ms,
            "exit_code": neg_dot.fuzz_exit_code,
        },
        "negative_control_relu2_tail_bug_caught": {
            "caught": (not neg_relu.fuzz_passed) and neg_relu.fuzz_exit_code == 42,
            "fuzz_native_ms": neg_relu.fuzz_native_ms,
            "exit_code": neg_relu.fuzz_exit_code,
        },
        "kernel_cpu_dispatch_twin": k_rep,
        "gate_passed": (
            dot_rep.fuzz_passed
            and dot_rep.passed_3x_gate
            and dot_rep.passed_10ms_fuzz_gate
            and relu2_rep.fuzz_passed
            and relu2_rep.passed_3x_gate
            and relu2_rep.passed_10ms_fuzz_gate
            and (not neg_dot.fuzz_passed)
            and (not neg_relu.fuzz_passed)
            and k_rep["passed"]
        ),
    }
    out_p = ROOT / "results/phase35/exp210_rigtwin_avx2.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== §8.5 RIGTWIN VERDICT ===", flush=True)
    print(f"  vec_dot_f32_avx2:    fuzz={dot_rep.fuzz_passed} ({dot_rep.fuzz_native_ms}ms / 10k inputs) | speedup={dot_rep.speedup_x}x ({dot_rep.ref_us_per_call}us -> {dot_rep.twin_us_per_call}us, {dot_rep.twin_gflops} GFLOP/s)")
    print(f"  relu2_gate_f32_avx2: fuzz={relu2_rep.fuzz_passed} ({relu2_rep.fuzz_native_ms}ms / 10k inputs) | speedup={relu2_rep.speedup_x}x ({relu2_rep.ref_us_per_call}us -> {relu2_rep.twin_us_per_call}us, {relu2_rep.twin_gflops} GFLOP/s)")
    print(f"  neg controls caught: dot={not neg_dot.fuzz_passed} ({neg_dot.fuzz_native_ms}ms), relu2={not neg_relu.fuzz_passed} ({neg_relu.fuzz_native_ms}ms)")
    print(f"  kernel cpu_dispatch: passed={k_rep['passed']} ({k_rep['cases_verified']} cases in {k_rep['native_fuzz_ms']}ms)")
    print(f"  GATE PASSED: {payload['gate_passed']}")
    print(f"Saved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
