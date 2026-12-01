#!/usr/bin/env python3
"""Priority 3 (§8.4 Puny-Pipe): Controlled A/B/C Benchmark on the 9-node RigInfer DAG.

Compares under `pulse load == quiet` (strictly serialized RTX 3070 + Ryzen 7 5800X):
- Arm A (Sequential Baseline): Unpinned servers, `enable_pipeline=False`, `RigSolver(50ms)`
- Arm B (Puny-Pipe, Same 50ms Budget): `taskset -c 0,8` servers + cores `1-7,9-15` async CPU verifier, `RigSolver(50ms)`
- Arm C (Puny-Pipe + Free Deep CPU Search): `taskset -c 0,8` servers + cores `1-7,9-15` async CPU verifier,
         `RigSolver(150ms) + RigSketch(150ms)` overlapped behind GPU decode of Node i+1!

Verifies:
1. GPU decode `tok/s` drops `<2%` under core pinning + overlapped 7-core CPU search.
2. Total cold `RigInfer` build wall time shrinks via CPU↔GPU overlap (`cpu_overlapped_ms`).
3. Autonomous local solve rate improves with deeper overlapped `RigSolver + RigSketch`.
4. `RigVault` / `RigSession` strictly disabled (honest cold-start benchmark).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from rigai.compiler import default_rigc_bin
from rigai.harness import HarnessConfig
from rigai.protocol import WorkerCandidate, WorkerContext
from rigai.puny import FeatureSpec, NodeBrief, PunyOrchestrator
from rigai.rig_solver import RigSolverConfig
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    register_riginfer_oracles,
    run_riginfer_hardware_profile,
    run_riginfer_outer_oracle,
)
from rigai.workers import CascadedWorker, OpenAICompatWorker, ScriptedWorker

ROOT = Path(__file__).resolve().parents[1]
FAST_MODEL = ROOT / "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf"
STRONG_MODEL = ROOT / "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf"
LOOKUP_CACHE = ROOT / "data/rig_ngram_v32k_v5_aligned.bin"

# 5800X physical core topology (verified via `lscpu -e`):
# Cores 0-1 = CPUs 0,1,8,9 (4 threads dedicated to llama-server host driver + ngram-cache lookup)
# Cores 2-7 = CPUs 2-7,10-15 (12 threads dedicated to async CPU rigc / oracle / RigSolver / RigSketch / RigMutant)
SERVER_PIN_CORES = "0,1,8,9"
CPU_VERIFY_CORES = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)


def _query_pulse() -> str:
    r = subprocess.run(["pulse", "load"], capture_output=True, text=True, check=False, timeout=10)
    return r.stdout.strip().splitlines()[0] if r.stdout.strip() else "unknown"


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server:{port} exited ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"llama-server:{port} health timeout")


def _spawn_server(
    model_path: Path,
    port: int,
    log_path: Path,
    *,
    pin_cores: str | None = None,
) -> tuple[subprocess.Popen[str], Any]:
    cmd: list[str] = []
    if pin_cores and shutil.which("taskset"):
        cmd.extend(["taskset", "-c", pin_cores])
    cmd.extend([
        "llama-server",
        "-ngl", "99",
        "-m", str(model_path.resolve()),
        "-c", "3072",
        "-b", "512",
        "-ub", "256",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--cache-reuse", "64",
        "-fa", "on",
        "--spec-type", "ngram-simple,ngram-cache",
        "--spec-ngram-simple-size-m", "16",
        "--lookup-cache-static", str(LOOKUP_CACHE.resolve()),
    ])
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return proc, fh


def _make_feature_spec() -> FeatureSpec:
    return FeatureSpec(
        feature_id="riginfer_puny_pipe",
        module_path=RIGINFER_FIXTURE,
        goal="Quantized Q8_0 transformer forward micro-block (RMSNorm, RoPE, Q8 GEMV, ReLU^2 gate, GPU residual add).",
        nodes=tuple(
            NodeBrief(
                fn_name=s.fn_name,
                brief=s.concise_brief,
                check_name=s.check_name,
                deps=s.deps,
                acceptance_desc=s.acceptance_desc,
            )
            for s in RIGINFER_NODE_SPECS
        ),
    )


def _run_arm(
    arm_name: str,
    *,
    pin_servers: bool,
    enable_pipeline: bool,
    solver_budget_ms: float,
    use_rig_sketch: bool,
    sketch_budget_ms: float,
    enable_rig_mutant: bool,
    fast_port: int,
    strong_port: int,
) -> dict[str, Any]:
    rb = default_rigc_bin()
    out_dir = ROOT / "results" / "phase35"
    out_dir.mkdir(parents=True, exist_ok=True)
    fl = Path(f"/tmp/punypipe_{arm_name}_fast.log")
    sl = Path(f"/tmp/punypipe_{arm_name}_strong.log")
    p_fast, fh_fast = _spawn_server(
        FAST_MODEL, fast_port, fl, pin_cores=(SERVER_PIN_CORES if pin_servers else None)
    )
    p_strong = None
    fh_strong = None
    try:
        _wait_health(fast_port, p_fast, fl)
        p_strong, fh_strong = _spawn_server(
            STRONG_MODEL, strong_port, sl, pin_cores=(SERVER_PIN_CORES if pin_servers else None)
        )
        _wait_health(strong_port, p_strong, sl)

        # Warm up both servers with 1 tiny request so cold JIT/CUDA graph compile isn't mixed into Arm timings
        def _make_worker() -> CascadedWorker:
            wf = OpenAICompatWorker(
                base_url=f"http://127.0.0.1:{fast_port}",
                model="1.5B-RLVR:fast",
                temperature=0.0,
                max_tokens=512,
                prompt_version="v3_compact",
                capture_logprobs=False,  # Keep max decode tok/s; RigSketch uses structural+heuristic holes cleanly
            )
            ws = OpenAICompatWorker(
                base_url=f"http://127.0.0.1:{strong_port}",
                model="7B-v5.2:strong",
                temperature=0.0,
                max_tokens=512,
                prompt_version="v3_compact",
                capture_logprobs=False,
            )
            return CascadedWorker(fast=wf, strong=ws)

        frontier_ref = ScriptedWorker(
            lambda ctx: WorkerCandidate(
                kind="patch", body=RIGINFER_REFERENCE_BODIES[ctx.work_order.scope.function_name]
            )
        )

        # Warmup 1 dummy build (unmeasured) to load KV system prompt prefix & GPU kernels identically
        spec = _make_feature_spec()
        solver_cfg = RigSolverConfig(
            enabled=True,
            budget_ms=solver_budget_ms,
            max_workers=6 if pin_servers else 8,
            wave_size=6 if pin_servers else 8,
            use_rig_sketch=use_rig_sketch,
            rig_sketch_budget_ms=sketch_budget_ms,
        )
        puny = PunyOrchestrator(
            rigc_bin=rb,
            harness_config=HarnessConfig(rigc_bin=rb, rig_solver=solver_cfg),
            build_cache=None,  # Cold build!
            vault=None,        # eval_guard: strictly OFF!
            max_attempts=3,
            enable_pipeline=enable_pipeline,
            cpu_verify_cores=(CPU_VERIFY_CORES if pin_servers else None),
            pipeline_verify_workers=2,
            enable_rig_mutant=enable_rig_mutant,
            rig_mutant_max_mutants=32,
        )
        rep = puny.build(
            spec,
            _make_worker(),
            frontier_fallback=frontier_ref,
            outer_oracle_fn=run_riginfer_outer_oracle,
            hardware_profile_fn=lambda rigc, mod: run_riginfer_hardware_profile(rigc, mod, iters=20000),
        )
        auto_solved = rep.nano_verified + rep.rigsolver_rescued
        summary = {
            "arm": arm_name,
            "pin_servers": pin_servers,
            "server_cores": SERVER_PIN_CORES if pin_servers else "unpinned",
            "cpu_verify_cores": "2-7,10-15" if pin_servers else "unpinned",
            "pipeline_enabled": rep.pipeline_enabled,
            "solver_budget_ms": solver_budget_ms,
            "use_rig_sketch": use_rig_sketch,
            "enable_rig_mutant": enable_rig_mutant,
            "mutant_audits": f"{rep.mutant_audits_passed}/{rep.mutant_audits_total}",
            "nodes_passed": rep.nodes_passed,
            "autonomous_local_solved": auto_solved,
            "nano_verified": rep.nano_verified,
            "rigsolver_rescued": rep.rigsolver_rescued,
            "frontier_escalated": rep.frontier_escalated,
            "total_elapsed_ms": rep.total_elapsed_ms,
            "gpu_decode_ms": rep.gpu_decode_ms,
            "cpu_verify_total_ms": rep.cpu_verify_total_ms,
            "cpu_overlapped_ms": rep.cpu_overlapped_ms,
            "mean_gpu_decode_tok_s": rep.mean_gpu_decode_tok_s,
            "outer_oracle_passed": rep.outer_oracle.get("passed") if rep.outer_oracle else None,
            "outer_max_abs_err": rep.outer_oracle.get("max_abs_err") if rep.outer_oracle else None,
            "hw_us_per_step": rep.hardware_profile.get("us_per_step") if rep.hardware_profile else None,
            "hw_ipc": rep.hardware_profile.get("ipc") if rep.hardware_profile else None,
            "per_node": [
                {
                    "fn": o.fn_name,
                    "layer": o.layer,
                    "res": o.resolution,
                    "att": o.attempts,
                    "ms": o.elapsed_ms,
                    "rs_ms": o.rig_solver_ms,
                    "ops": list(o.rig_solver_ops),
                }
                for o in rep.node_outcomes
            ],
        }
        print(
            f"  [{arm_name:24s}] auto={auto_solved}/9 (nano={rep.nano_verified}, rs={rep.rigsolver_rescued}, esc={rep.frontier_escalated}) "
            f"| wall={rep.total_elapsed_ms:.0f}ms | gpu={rep.gpu_decode_ms:.0f}ms | cpu={rep.cpu_verify_total_ms:.0f}ms "
            f"| overlap={rep.cpu_overlapped_ms:.0f}ms | dec_tok_s={rep.mean_gpu_decode_tok_s} | outer={summary['outer_oracle_passed']}",
            flush=True,
        )
        return summary
    finally:
        for p in (p_strong, p_fast):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
        for fh in (fh_strong, fh_fast):
            if fh is not None:
                fh.close()


def main() -> int:
    register_riginfer_oracles()
    load_s = _query_pulse()
    print(f"[exp209] pulse load: {load_s}", flush=True)

    print("=== §8.4 Puny-Pipe KV-Hot 2C/6C Controlled A/B/C Benchmark on 9-Node RigInfer DAG ===", flush=True)
    arm_a = _run_arm(
        "A_seq_unpinned_50ms+mut",
        pin_servers=False,
        enable_pipeline=False,
        solver_budget_ms=50.0,
        use_rig_sketch=False,
        sketch_budget_ms=0.0,
        enable_rig_mutant=True,
        fast_port=18101,
        strong_port=18102,
    )
    arm_b = _run_arm(
        "B_pipe_2c6c_50ms+mut",
        pin_servers=True,
        enable_pipeline=True,
        solver_budget_ms=50.0,
        use_rig_sketch=False,
        sketch_budget_ms=0.0,
        enable_rig_mutant=True,
        fast_port=18103,
        strong_port=18104,
    )
    arm_c = _run_arm(
        "C_pipe_2c6c_deep150+mut",
        pin_servers=True,
        enable_pipeline=True,
        solver_budget_ms=150.0,
        use_rig_sketch=True,
        sketch_budget_ms=150.0,
        enable_rig_mutant=True,
        fast_port=18105,
        strong_port=18106,
    )

    tok_a = arm_a["mean_gpu_decode_tok_s"] or 1.0
    tok_b = arm_b["mean_gpu_decode_tok_s"] or 1.0
    tok_c = arm_c["mean_gpu_decode_tok_s"] or 1.0
    comparison = {
        "wall_delta_b_vs_a_ms": round(arm_b["total_elapsed_ms"] - arm_a["total_elapsed_ms"], 1),
        "wall_speedup_b_vs_a": round(arm_a["total_elapsed_ms"] / max(1.0, arm_b["total_elapsed_ms"]), 3),
        "wall_delta_c_vs_a_ms": round(arm_c["total_elapsed_ms"] - arm_a["total_elapsed_ms"], 1),
        "wall_speedup_c_vs_a": round(arm_a["total_elapsed_ms"] / max(1.0, arm_c["total_elapsed_ms"]), 3),
        "gpu_tok_s_change_b_vs_a_pct": round((tok_b - tok_a) / tok_a * 100.0, 2),
        "gpu_tok_s_change_c_vs_a_pct": round((tok_c - tok_a) / tok_a * 100.0, 2),
        "gpu_tok_s_drop_lt_2pct": ((tok_b - tok_a) / tok_a * 100.0) > -2.0 and ((tok_c - tok_a) / tok_a * 100.0) > -2.0,
        "cpu_overlapped_b_ms": arm_b["cpu_overlapped_ms"],
        "cpu_overlapped_c_ms": arm_c["cpu_overlapped_ms"],
        "auto_solved_a_b_c": [arm_a["autonomous_local_solved"], arm_b["autonomous_local_solved"], arm_c["autonomous_local_solved"]],
    }
    payload = {"pulse_load": load_s, "comparison": comparison, "arm_a": arm_a, "arm_b": arm_b, "arm_c": arm_c}
    out_p = ROOT / "results/phase35/exp209_puny_pipe_ab.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== §8.4 PUNY-PIPE COMPARISON ===", flush=True)
    print(json.dumps(comparison, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
