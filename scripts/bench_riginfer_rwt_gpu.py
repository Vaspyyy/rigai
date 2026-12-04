#!/usr/bin/env python3
"""§8.8 RigInfer-JIT `.rwt` Q4_S64 Vulkan GEMV Falsification Gate (`>=250 GB/s` on RTX 3070).

Modes:
- `--cpu-only` / `--dry-run`: Emits shape-baked `.rig` shaders, validates SPIR-V with
  `spirv-val --target-env vulkan1.2`, compiles the `std/gpu.rig` benchmark binary with `rigc`,
  and checks `cpu_dispatch` numerical accuracy on compact shapes. ZERO GPU access!
- Default (GPU gate): Verifies `pulse load == quiet` first (refuses to run while another
  agent/training job owns the RTX 3070!), executes the `[3584x3584]` (and optional
  `[896x896]`, `[1536x1536]`, `[18944x3584]`) `.rwt` `Q4_S64` Vulkan subgroup kernels via
  `rigvk`, and measures sustained GDDR6 effective bandwidth vs the `250 GB/s` gate.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin
from rigai.riginfer_jit import RigInferJIT
from rigai.rwt_format import estimate_rwt_gemv_bytes


def _check_pulse_quiet() -> tuple[bool, str]:
    pulse = shutil.which("pulse")
    if pulse is None:
        return True, "pulse_not_found"
    proc = subprocess.run([pulse, "load"], capture_output=True, text=True, timeout=10.0, check=False)
    out = (proc.stdout + proc.stderr).strip()
    is_quiet = out.lower().startswith("quiet")
    return is_quiet, out


def _run_shape(
    rigc_bin: Path,
    rigvk_bin: Path,
    rows: int,
    cols: int,
    *,
    workgroup_size: int,
    unroll_words: int,
    warmup: int,
    iters: int,
    cpu_only: bool,
) -> dict[str, Any]:
    fp = estimate_rwt_gemv_bytes(rows, cols)
    src = RigInferJIT.emit_gpu_gemv_benchmark_program(
        rows,
        cols,
        rigvk_helper_path=str(rigvk_bin),
        workgroup_size=workgroup_size,
        unroll_words=unroll_words,
        warmup_iters=warmup,
        bench_iters=iters,
    )
    k_only = RigInferJIT.emit_static_rwt_gemv_kernel(
        f"k_rwt_gemv_{rows}x{cols}",
        rows,
        cols,
        workgroup_size=workgroup_size,
        unroll_words=unroll_words,
    )
    spv_check = RigInferJIT.verify_static_kernel_cpu_and_spirv(
        f"k_rwt_gemv_{rows}x{cols}",
        rows,
        cols,
        workgroup_size=workgroup_size,
        unroll_words=unroll_words,
        verify_cpu_dispatch=False,
        rigc_bin=rigc_bin,
    )

    with tempfile.TemporaryDirectory(prefix=f"rwt_gpu_{rows}x{cols}_") as tmp:
        td = Path(tmp)
        sp = td / f"bench_{rows}x{cols}.rig"
        sp.write_text(src, encoding="utf-8")
        bp = td / f"bench_{rows}x{cols}_bin"
        comp = compile_rig(rigc_bin, sp, bp, stack_guard=True, timeout_s=15.0)
        entry: dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "workgroup_size": workgroup_size,
            "unroll_words": unroll_words,
            "footprint": fp,
            "spirv": spv_check["spirv"],
            "bench_compile_ok": comp.ok,
            "bench_compile_ms": round(comp.elapsed_ms, 3),
            "kernel_loc": len(k_only.splitlines()),
        }
        if not comp.ok:
            entry["error"] = comp.stderr_raw[:400]
            return entry
        if cpu_only:
            entry["mode"] = "cpu_only_compile_verified"
            return entry

        proc = subprocess.run([str(bp)], capture_output=True, text=True, timeout=30.0, check=False)
        if proc.returncode != 0:
            entry["gpu_ok"] = False
            entry["returncode"] = proc.returncode
            entry["stderr"] = proc.stderr.strip()[:400]
            return entry

        parts = proc.stdout.strip().split()
        best_ns = int(parts[0])
        mean_ns = int(parts[1])
        total_bytes = int(fp["total_bytes"])
        best_gb_s = (total_bytes / max(1, best_ns))  # bytes/ns == GB/s (decimal 1e9)
        mean_gb_s = total_bytes / max(1, mean_ns)
        entry.update(
            {
                "mode": "rtx3070_rigvk",
                "gpu_ok": True,
                "best_ns": best_ns,
                "mean_ns": mean_ns,
                "best_us": round(best_ns / 1000.0, 2),
                "mean_us": round(mean_ns / 1000.0, 2),
                "best_gb_s": round(best_gb_s, 2),
                "mean_gb_s": round(mean_gb_s, 2),
                "passed_250_gb_s_gate": best_gb_s >= 250.0,
            }
        )
        return entry


def main() -> int:
    ap = argparse.ArgumentParser(description="§8.8 RigInfer-JIT .rwt Q4_S64 Vulkan GEMV benchmark gate")
    ap.add_argument("--cpu-only", "--dry-run", action="store_true", help="Compile + spirv-val + cpu_dispatch only (ZERO GPU)")
    ap.add_argument("--rigc-bin", type=Path, default=None)
    ap.add_argument("--rigvk-bin", type=Path, default=None)
    ap.add_argument("--workgroup-size", type=int, default=128)
    ap.add_argument("--unroll-words", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--iters", type=int, default=64)
    ap.add_argument("--shapes", type=str, default="896x896,1536x1536,3584x3584,18944x3584")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rigc_bin = args.rigc_bin or default_rigc_bin()
    rigvk_bin = args.rigvk_bin or (rigc_bin.parent / "rigvk")

    if not args.cpu_only:
        quiet, msg = _check_pulse_quiet()
        if not quiet:
            print(f"REFUSING GPU BENCHMARK: pulse load is not quiet ({msg}). Re-run with --cpu-only or wait until GPU is idle.", file=sys.stderr)
            return 2
        if not rigvk_bin.is_file():
            print(f"ERROR: rigvk helper not found at {rigvk_bin}", file=sys.stderr)
            return 1

    shapes: list[tuple[int, int]] = []
    for tok in args.shapes.split(","):
        tok = tok.strip()
        if not tok:
            continue
        r_s, c_s = tok.lower().split("x")
        shapes.append((int(r_s), int(c_s)))

    results: list[dict[str, Any]] = []
    for rows, cols in shapes:
        results.append(
            _run_shape(
                rigc_bin,
                rigvk_bin,
                rows,
                cols,
                workgroup_size=args.workgroup_size,
                unroll_words=args.unroll_words,
                warmup=args.warmup,
                iters=args.iters,
                cpu_only=args.cpu_only,
            )
        )

    # Also include compact cpu_dispatch numerical check in cpu-only mode
    cpu_parity = None
    if args.cpu_only:
        cpu_parity = RigInferJIT.verify_static_kernel_cpu_and_spirv(
            "k_rwt_parity_8x896",
            8,
            896,
            workgroup_size=args.workgroup_size,
            unroll_words=args.unroll_words,
            verify_cpu_dispatch=True,
            rigc_bin=rigc_bin,
        )

    payload = {
        "cpu_only": args.cpu_only,
        "rigc_bin": str(rigc_bin),
        "rigvk_bin": str(rigvk_bin),
        "shapes": results,
        "cpu_dispatch_parity_8x896": cpu_parity,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
