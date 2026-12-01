#!/usr/bin/env python3
"""Benchmark a compiler-verified two-tier model cascade resident simultaneously on RTX 3070 8 GB."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.bench import run_benchmark_suite  # noqa: E402
from rigai.compiler import default_rigc_bin, get_rigc_git_revision  # noqa: E402
from rigai.harness import HarnessConfig  # noqa: E402
from rigai.rig_solver import RigSolverConfig  # noqa: E402
from rigai.ledger import LedgerEntry, append_ledger, utc_now_iso  # noqa: E402
from rigai.tasks import build_milestone1_suite  # noqa: E402
from rigai.tasks_v2 import build_dev_v2_suite, build_holdout_v2_suite  # noqa: E402
from rigai.tasks_v3_dev import build_dev_v3_suite  # noqa: E402
from rigai.tasks_v3_holdout import build_holdout_v3_suite  # noqa: E402
from rigai.tasks_v4_holdout import build_holdout_v4_suite  # noqa: E402
from rigai.workers import CascadedWorker, OpenAICompatWorker, make_cascade_pre_router  # noqa: E402


def _query_pulse() -> str:
    try:
        r = subprocess.run(["pulse", "load"], capture_output=True, text=True, check=False, timeout=10)
        return r.stdout.strip().splitlines()[0] if r.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def _query_vram() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        return r.stdout.strip()
    except Exception:
        return "unknown"


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server:{port} exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"llama-server:{port} failed health within {timeout_s}s")


def _spawn_server(
    model_path: str,
    port: int,
    ctx: int,
    ctk: str,
    ctv: str,
    spec_type: str,
    lookup_cache: str,
    draft_max: int,
    log_path: Path,
    no_think: bool = False,
    ngl: int = 99,
    threads: int = 0,
) -> tuple[subprocess.Popen[str], object]:
    cmd = [
        "llama-server",
        "-ngl", str(ngl),
        "-m", str(Path(model_path).resolve()),
        "-c", str(ctx),
        "-b", "512",
        "-ub", "256",
        "-ctk", ctk,
        "-ctv", ctv,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--cache-reuse", "64",
        "-fa", "on",
    ]
    if threads > 0:
        cmd.extend(["-t", str(threads)])
    if spec_type != "none":
        cmd.extend(["--spec-type", spec_type])
        stypes = [s.strip() for s in spec_type.split(",")]
        if "ngram-simple" in stypes:
            cmd.extend(["--spec-ngram-simple-size-m", str(draft_max)])
    if lookup_cache:
        cmd.extend(["--lookup-cache-static", str(Path(lookup_cache).resolve())])
    if no_think:
        cmd.extend(["--reasoning", "off", "--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}'])
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return proc, fh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--suite", choices=("milestone1", "dev", "holdout", "dev_v3", "holdout_v3", "holdout_v4"), default="dev")
    ap.add_argument("--fast-model", required=True)
    ap.add_argument("--strong-model", required=True)
    ap.add_argument("--fast-prompt", choices=("v1", "v2", "nano", "v3_compact", "v4_wire"), default="nano")
    ap.add_argument("--strong-prompt", choices=("v1", "v2", "nano", "v3_compact", "v4_wire"), default="v2")
    ap.add_argument("--fast-ctx", type=int, default=2048)
    ap.add_argument("--strong-ctx", type=int, default=3072)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--spec-type", default="ngram-simple,ngram-cache")
    ap.add_argument("--lookup-cache-static", default="data/rig_ngram_v32k.bin")
    ap.add_argument("--fast-lookup-cache", default="")
    ap.add_argument("--strong-lookup-cache", default="")
    ap.add_argument("--fast-no-think", action="store_true")
    ap.add_argument("--strong-no-think", action="store_true")
    ap.add_argument("--pre-route", choices=("none", "kernel", "heavy"), default="none")
    ap.add_argument("--draft-max", type=int, default=16)
    ap.add_argument("--fast-port", type=int, default=8081)
    ap.add_argument("--strong-port", type=int, default=8082)
    ap.add_argument("--fast-ngl", type=int, default=99, help="GPU layers for fast tier (0 = 5800X CPU heterogeneous tier!)")
    ap.add_argument("--strong-ngl", type=int, default=99)
    ap.add_argument("--fast-threads", type=int, default=0, help="Optional CPU threads for fast tier (e.g. 8 on 5800X when fast-ngl=0)")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--rigc-bin", default="", help="Optional override path to rigc binary")
    ap.add_argument("--rig-solver", action="store_true", help="Enable RigSolver 2-stage SSA repair engine")
    ap.add_argument("--rig-solver-budget-ms", type=float, default=50.0)
    ap.add_argument("--rig-solver-workers", type=int, default=8)
    ap.add_argument("--rig-solver-harvest", default="")
    ap.add_argument("--rig-solver-no-compile", action="store_true")
    ap.add_argument("--rig-solver-no-semantic", action="store_true")
    ap.add_argument("--rig-sketch", action="store_true", help="Enable §8.2 RigSketch Single-ELF multi-hole search")
    ap.add_argument("--rig-sketch-budget-ms", type=float, default=100.0)
    ap.add_argument("--rig-trace", action="store_true", help="Enable §8.6a RigTrace concrete value traces on Attempt-2 repair")
    args = ap.parse_args()

    load_str = _query_pulse()
    print(f"[{args.exp_id}] pulse load: {load_str}", flush=True)

    out_dir = ROOT / "results" / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.exp_id}.json"
    fast_log = out_dir / f"{args.exp_id}.fast.log"
    strong_log = out_dir / f"{args.exp_id}.strong.log"

    fast_cache = args.fast_lookup_cache or args.lookup_cache_static
    strong_cache = args.strong_lookup_cache or args.lookup_cache_static
    p_fast, fh_fast = _spawn_server(
        args.fast_model, args.fast_port, args.fast_ctx, args.kv_type, args.kv_type,
        args.spec_type, fast_cache, args.draft_max, fast_log,
        no_think=args.fast_no_think, ngl=args.fast_ngl, threads=args.fast_threads,
    )
    p_strong = None
    fh_strong = None
    try:
        _wait_health(args.fast_port, p_fast, fast_log)
        p_strong, fh_strong = _spawn_server(
            args.strong_model, args.strong_port, args.strong_ctx, args.kv_type, args.kv_type,
            args.spec_type, strong_cache, args.draft_max, strong_log, no_think=args.strong_no_think,
        )
        _wait_health(args.strong_port, p_strong, strong_log)
        vram = _query_vram()
        print(f"[{args.exp_id}] BOTH servers ready | Combined VRAM: {vram}", flush=True)

        rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
        rev = get_rigc_git_revision(rigc_bin)
        if args.suite == "milestone1":
            tasks = build_milestone1_suite(rev, max_attempts=2, wall_clock_s=30.0)
        elif args.suite == "dev":
            tasks = build_dev_v2_suite(rev, max_attempts=2, wall_clock_s=30.0)
        elif args.suite == "holdout":
            tasks = build_holdout_v2_suite(rev, max_attempts=2, wall_clock_s=30.0)
        elif args.suite == "dev_v3":
            tasks = build_dev_v3_suite(rev, max_attempts=2, wall_clock_s=30.0)
        elif args.suite == "holdout_v4":
            tasks = build_holdout_v4_suite(rev, max_attempts=2, wall_clock_s=30.0)
        else:
            tasks = build_holdout_v3_suite(rev, max_attempts=2, wall_clock_s=30.0)

        w_fast = OpenAICompatWorker(
            base_url=f"http://127.0.0.1:{args.fast_port}",
            model=f"{args.label}:fast",
            temperature=0.0,
            max_tokens=512,
            prompt_version=args.fast_prompt,
            capture_logprobs=bool(args.rig_sketch),
            top_logprobs=5,
        )
        w_strong = OpenAICompatWorker(
            base_url=f"http://127.0.0.1:{args.strong_port}",
            model=f"{args.label}:strong",
            temperature=0.0,
            max_tokens=512,
            prompt_version=args.strong_prompt,
            capture_logprobs=bool(args.rig_sketch),
            top_logprobs=5,
        )
        worker = CascadedWorker(
            fast=w_fast,
            strong=w_strong,
            pre_route_strong=make_cascade_pre_router(args.pre_route),
        )
        solver_cfg = (
            RigSolverConfig(
                enabled=True,
                budget_ms=args.rig_solver_budget_ms,
                max_workers=args.rig_solver_workers,
                wave_size=args.rig_solver_workers,
                enable_compile_repair=not args.rig_solver_no_compile,
                enable_semantic_search=not args.rig_solver_no_semantic,
                use_rig_sketch=bool(args.rig_sketch),
                rig_sketch_budget_ms=args.rig_sketch_budget_ms,
                harvest_path=args.rig_solver_harvest or None,
            )
            if (args.rig_solver or args.rig_sketch)
            else None
        )
        report = run_benchmark_suite(
            tasks,
            worker,
            config=HarnessConfig(rigc_bin=rigc_bin, rig_solver=solver_cfg, enable_rig_trace=bool(args.rig_trace)),
            label=args.label,
        )
        skip_rate = worker.pre_routed_orders / max(1, worker.total_orders)
        report["cascade_routing"] = {
            "pre_route": args.pre_route,
            "total_orders": worker.total_orders,
            "pre_routed_orders": worker.pre_routed_orders,
            "tier1_skip_rate": round(skip_rate, 4),
            "escalated_orders": worker.escalated_orders,
        }
        out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        s = report["summary"]
        print(
            f"[{args.exp_id}] {args.label} | "
            f"pass@1={s['code_pass_at_1']} pass@B={s['code_pass_at_budget']} "
            f"impl={s['implement_pass']} repair={s['repair_pass']} "
            f"clarify={s['clarify_accuracy']} (FP={s['false_clarify_on_clear_tasks']}) | "
            f"verified/s={s['verified_code_orders_per_sec']} | "
            f"tok/s={s['mean_decode_tok_s']} | ttft={s['median_ttft_ms']}ms | "
            f"med={s['median_task_ms']}ms | pre_route={args.pre_route} "
            f"(skip={worker.pre_routed_orders}/{worker.total_orders}={100*skip_rate:.1f}%, esc={worker.escalated_orders}) | VRAM={vram}",
            flush=True,
        )
        if s.get("stratum_pass_rates"):
            print(f"[{args.exp_id}] strata: {json.dumps(s['stratum_pass_rates'])}", flush=True)
        if args.rig_solver:
            print(
                f"[{args.exp_id}] RigSolver: rescues={s.get('rig_solver_rescues', 0)} "
                f"(att1={s.get('rig_solver_rescues_att1', 0)}, att2={s.get('rig_solver_rescues_att2', 0)}, "
                f"neural_pass@1={s.get('neural_pass_at_1')}) | phases={json.dumps(s.get('rig_solver_by_phase', {}))} "
                f"| total_ms={s.get('rig_solver_total_ms', 0)} | s1={s.get('rig_solver_stage1_tested', 0)}->"
                f"{s.get('rig_solver_stage1_survivors', 0)} (rej={s.get('rig_solver_stage1_reject_rate')})",
                flush=True,
            )

        if not args.no_ledger:
            git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
            entry = LedgerEntry(
                exp_id=args.exp_id,
                timestamp_utc=utc_now_iso(),
                hypothesis=args.hypothesis,
                suite=args.suite,
                model=args.label,
                config={
                    "fast_model": args.fast_model,
                    "strong_model": args.strong_model,
                    "fast_prompt": args.fast_prompt,
                    "strong_prompt": args.strong_prompt,
                    "pre_route": args.pre_route,
                    "spec_type": args.spec_type,
                    "fast_ctx": args.fast_ctx,
                    "strong_ctx": args.strong_ctx,
                    "kv": f"{args.kv_type}/{args.kv_type}",
                    "max_attempts": 2,
                    "rig_solver": args.rig_solver,
                    "rig_solver_budget_ms": args.rig_solver_budget_ms if args.rig_solver else 0,
                    "rig_solver_rescues": s.get("rig_solver_rescues", 0),
                },
                git_commit=git_rev,
                compiler_rev=s["compiler_revision"],
                hardware_load=load_str,
                vram_mib=vram,
                code_pass_at_1=s["code_pass_at_1"],
                code_pass_at_budget=s["code_pass_at_budget"],
                clarify_accuracy=s["clarify_accuracy"],
                false_clarify=s["false_clarify_on_clear_tasks"],
                verified_code_orders_per_sec=s["verified_code_orders_per_sec"],
                mean_decode_tok_s=s["mean_decode_tok_s"],
                median_ttft_ms=s["median_ttft_ms"],
                median_task_ms=s["median_task_ms"],
                verdict="measured",
                analysis=(
                    f"pre_route={args.pre_route} skip={worker.pre_routed_orders}/{worker.total_orders} "
                    f"esc={worker.escalated_orders}; "
                    f"compile_errs={s['compile_error_attempts']}, "
                    f"oracle_errs={s['oracle_mismatch_attempts']}, "
                    f"scope_errs={s['scope_error_attempts']}, "
                    f"runtime_errs={s['runtime_error_attempts']}."
                ),
                next_lead="",
                artifact_path=str(out_file.relative_to(ROOT)),
            )
            append_ledger(entry, ROOT)
        return 0
    finally:
        for p in (p_strong, p_fast):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        for fh in (fh_strong, fh_fast):
            if fh is not None:
                fh.close()
        for lp in (fast_log, strong_log):
            if lp.exists():
                lp.unlink()
        time.sleep(2.5)


if __name__ == "__main__":
    sys.exit(main())
