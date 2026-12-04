#!/usr/bin/env python3
"""Standardized, serialized RTX 3070 benchmark & ledger logger for any GGUF or HF model."""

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

from rigai.ledger import LedgerEntry, append_ledger, utc_now_iso  # noqa: E402


def wait_for_health(port: int, srv: subprocess.Popen[str], log_path: Path, timeout_s: float = 300.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if srv.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.is_file() else ""
            raise RuntimeError(f"llama-server exited early ({srv.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def query_vram() -> str:
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return p.stdout.strip()


def query_pulse() -> str:
    p = subprocess.run(["pulse", "load"], capture_output=True, text=True, check=False)
    return p.stdout.strip() or "unknown"


def git_short_rev() -> str:
    p = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return p.stdout.strip() or "dirty"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--suite", choices=("milestone1", "dev", "holdout", "dev_v3", "holdout_v3", "holdout_v4"), default="dev")
    ap.add_argument("--hf", default=None, help="HF GGUF repo:quant for llama-server -hf")
    ap.add_argument("--model-path", default=None, help="Local GGUF path for llama-server -m")
    ap.add_argument("--draft-model", default=None, help="Draft GGUF path for --model-draft")
    ap.add_argument("--draft-ngl", type=int, default=99)
    ap.add_argument("--spec-type", default="none")
    ap.add_argument("--draft-max", type=int, default=8)
    ap.add_argument("--spec-ngram-n", type=int, default=0, help="Optional lookup ngram size-n override")
    ap.add_argument("--lookup-cache-static", default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--cache-reuse", type=int, default=64)
    ap.add_argument(
        "--prompt-version",
        choices=("v1", "v2", "nano", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        default="v2",
    )
    ap.add_argument(
        "--repair-prompt-version",
        choices=("", "v1", "v2", "nano", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        default="",
    )
    ap.add_argument("--grammar", choices=("none", "body", "body-or-clarify"), default="none")
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=448)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--no-think", action="store_true", help="Disable reasoning/thinking for Qwen3 models")
    ap.add_argument("--parallel-k", type=int, default=1)
    ap.add_argument("--adaptive-k", action="store_true")
    ap.add_argument("--sample-temp", type=float, default=0.4)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--verdict", default="measured")
    ap.add_argument("--analysis", default="")
    ap.add_argument("--next-lead", default="")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--rigc-bin", default="", help="Optional override path to rigc binary (e.g. co-evolution A/B)")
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

    if not args.hf and not args.model_path:
        raise SystemExit("Provide either --hf or --model-path")

    load_str = query_pulse()
    print(f"[{args.exp_id}] pulse load: {load_str}", flush=True)

    cmd = [
        "llama-server",
        "-ngl", "99",
        "-c", str(args.ctx),
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--cache-reuse", str(args.cache_reuse),
        "-fa", "on",
    ]
    if args.hf:
        cmd.extend(["-hf", args.hf])
    else:
        cmd.extend(["-m", str(Path(args.model_path).resolve())])
    if args.parallel_k > 1:
        cmd.extend(["-np", str(args.parallel_k)])
    if args.spec_type != "none":
        cmd.extend(["--spec-type", args.spec_type])
        stypes = [s.strip() for s in args.spec_type.split(",")]
        if any(s.startswith("draft-") for s in stypes):
            cmd.extend(["--spec-draft-n-max", str(args.draft_max)])
        if "ngram-mod" in stypes:
            cmd.extend(["--spec-ngram-mod-n-max", str(args.draft_max)])
        if "ngram-simple" in stypes:
            cmd.extend(["--spec-ngram-simple-size-m", str(args.draft_max)])
            if args.spec_ngram_n > 0:
                cmd.extend(["--spec-ngram-simple-size-n", str(args.spec_ngram_n)])
        if "ngram-map-k" in stypes:
            cmd.extend(["--spec-ngram-map-k-size-m", str(args.draft_max)])
            if args.spec_ngram_n > 0:
                cmd.extend(["--spec-ngram-map-k-size-n", str(args.spec_ngram_n)])
        if "ngram-map-k4v" in stypes:
            cmd.extend(["--spec-ngram-map-k4v-size-m", str(args.draft_max)])
            if args.spec_ngram_n > 0:
                cmd.extend(["--spec-ngram-map-k4v-size-n", str(args.spec_ngram_n)])
    if args.lookup_cache_static:
        cmd.extend(["--lookup-cache-static", str(Path(args.lookup_cache_static).resolve())])
    if args.draft_model:
        cmd.extend(["--spec-draft-model", str(Path(args.draft_model).resolve()), "-ngld", str(args.draft_ngl)])
    if args.no_think:
        cmd.extend(["--reasoning", "off", "--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}'])

    out_dir = ROOT / "results" / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.exp_id}.json"
    srv_log = out_dir / f"{args.exp_id}.server.log"

    log_fh = srv_log.open("w", encoding="utf-8")
    srv = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    try:
        wait_for_health(args.port, srv, srv_log)
        vram = query_vram()
        print(f"[{args.exp_id}] Server ready | VRAM: {vram}", flush=True)

        bench_cmd = [
            "uv", "run", "rigai", "bench",
            "--suite", args.suite,
            "--base-url", f"http://127.0.0.1:{args.port}",
            "--model", args.label,
            "--prompt-version", args.prompt_version,
            "--repair-prompt-version", args.repair_prompt_version,
            "--grammar", args.grammar,
            "--max-attempts", str(args.max_attempts),
            "--max-tokens", str(args.max_tokens),
            "--temperature", str(args.temp),
            "--parallel-k", str(args.parallel_k),
            "--sample-temp", str(args.sample_temp),
            "--label", args.label,
            "--out", str(out_file),
        ]
        if args.adaptive_k:
            bench_cmd.append("--adaptive-k")
        if args.rigc_bin:
            bench_cmd.extend(["--rigc-bin", args.rigc_bin])
        if args.rig_solver:
            bench_cmd.extend([
                "--rig-solver",
                "--rig-solver-budget-ms", str(args.rig_solver_budget_ms),
                "--rig-solver-workers", str(args.rig_solver_workers),
            ])
            if args.rig_solver_harvest:
                bench_cmd.extend(["--rig-solver-harvest", args.rig_solver_harvest])
            if args.rig_solver_no_compile:
                bench_cmd.append("--rig-solver-no-compile")
            if args.rig_solver_no_semantic:
                bench_cmd.append("--rig-solver-no-semantic")
        if args.rig_sketch:
            bench_cmd.extend(["--rig-sketch", "--rig-sketch-budget-ms", str(args.rig_sketch_budget_ms)])
        if args.rig_trace:
            bench_cmd.append("--rig-trace")
        p = subprocess.run(
            bench_cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode != 0:
            print(f"[{args.exp_id}] BENCH ERROR ({p.returncode}):\n{p.stderr[-1500:]}", flush=True)
            return p.returncode

        data = json.loads(out_file.read_text(encoding="utf-8"))
        s = data["summary"]
        print(
            f"[{args.exp_id}] {args.label} | pass@1={s['code_pass_at_1']} pass@B={s['code_pass_at_budget']} "
            f"impl={s['implement_pass']} repair={s['repair_pass']} clarify={s['clarify_accuracy']} "
            f"(FP={s['false_clarify_on_clear_tasks']}) | verified/s={s['verified_code_orders_per_sec']} "
            f"| tok/s={s['mean_decode_tok_s']} | ttft={s['median_ttft_ms']}ms | med={s['median_task_ms']}ms | VRAM={vram}",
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
            append_ledger(
                LedgerEntry(
                    exp_id=args.exp_id,
                    timestamp_utc=utc_now_iso(),
                    hypothesis=args.hypothesis,
                    suite=args.suite,
                    model=args.label,
                    config={
                        "hf": args.hf,
                        "model_path": args.model_path,
                        "draft_model": args.draft_model,
                        "spec_type": args.spec_type,
                        "ctx": args.ctx,
                        "kv": f"{args.ctk}/{args.ctv}",
                        "prompt": args.prompt_version,
                        "grammar": args.grammar,
                        "max_attempts": args.max_attempts,
                        "temp": args.temp,
                        "rig_solver": args.rig_solver,
                        "rig_solver_budget_ms": args.rig_solver_budget_ms if args.rig_solver else 0,
                        "rig_solver_rescues": s.get("rig_solver_rescues", 0),
                    },
                    git_commit=git_short_rev(),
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
                    verdict=args.verdict,
                    analysis=args.analysis or f"compile_errs={s['compile_error_attempts']}, oracle_errs={s['oracle_mismatch_attempts']}, scope_errs={s['scope_error_attempts']}, runtime_errs={s['runtime_error_attempts']}.",
                    next_lead=args.next_lead,
                    artifact_path=str(out_file.relative_to(ROOT)),
                ),
                ROOT,
            )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        log_fh.close()
        srv_log.unlink(missing_ok=True)
        time.sleep(2.5)

    return 0


if __name__ == "__main__":
    sys.exit(main())
