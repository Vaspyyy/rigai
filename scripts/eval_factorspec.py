#!/usr/bin/env python3
"""Milestone D / Upgrade 3: Standardized A/B evaluator for `bin/rigai_factorspec_server`.

Benchmarks our 5800X CPU stateful incremental Rig SSA masker + FactorSpec forced-token
injection + zero-VRAM static Rig n-gram cache on RTX 3070 and logs exact end-to-end
accuracy, throughput, VRAM, and CPU masker µs/step telemetry to the ledger.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.bench import run_benchmark_suite  # noqa: E402
from rigai.compiler import default_rigc_bin, get_rigc_git_revision  # noqa: E402
from rigai.harness import HarnessConfig  # noqa: E402
from rigai.ledger import LedgerEntry, append_ledger, utc_now_iso  # noqa: E402
from rigai.protocol import TokenUsage, WorkerCandidate, WorkerContext  # noqa: E402
from rigai.tasks_v2 import build_dev_v2_suite  # noqa: E402
from rigai.tasks_v3_dev import build_dev_v3_suite  # noqa: E402
from rigai.tasks_v3_holdout import build_holdout_v3_suite  # noqa: E402
from rigai.workers import build_worker_messages, parse_worker_text  # noqa: E402


class FactorSpecWorker:
    """HTTP client for `bin/rigai_factorspec_server` that also collects CPU masker & FactorSpec telemetry."""

    def __init__(self, base_url: str, model: str, prompt_version: str = "v3_compact", max_tokens: int = 512) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.prompt_version = prompt_version
        self.max_tokens = max_tokens
        self.mask_us_samples: list[float] = []
        self.total_interventions: int = 0
        self.total_factorspec_forced: int = 0
        self.total_draft_proposed: int = 0
        self.total_draft_accepted: int = 0

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        messages = build_worker_messages(context, raw_output=False, prompt_version=self.prompt_version)  # type: ignore[arg-type]
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text = raw["choices"][0]["message"]["content"]
        u = raw.get("usage") or {}
        t = raw.get("timings") or {}
        if "mask_cpu_us_per_step" in t:
            self.mask_us_samples.append(float(t["mask_cpu_us_per_step"]))
        self.total_interventions += int(t.get("mask_interventions", 0))
        self.total_factorspec_forced += int(t.get("factorspec_forced", 0))
        self.total_draft_proposed += int(t.get("draft_proposed", 0))
        self.total_draft_accepted += int(t.get("draft_accepted", 0))
        usage = TokenUsage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            cached_tokens=int(t.get("cache_n", 0)),
            decode_ms=float(t.get("predicted_ms", elapsed_ms)),
            ttft_ms=float(t["prompt_ms"]) if "prompt_ms" in t else None,
            prompt_tok_s=float(t["prompt_per_second"]) if "prompt_per_second" in t else None,
            decode_tok_s=float(t["predicted_per_second"]) if "predicted_per_second" in t else None,
        )
        return parse_worker_text(text, usage)


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.is_file() else ""
            raise RuntimeError(f"rigai_factorspec_server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise TimeoutError("rigai_factorspec_server health timeout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--suite", choices=("dev", "dev_v3", "holdout_v3"), default="dev_v3")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ngram-corpus", default="data/rig_ngram_corpus_v5.txt")
    ap.add_argument("--prompt-version", default="v3_compact")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--draft-max", type=int, default=16)
    ap.add_argument("--mask", choices=("on", "off"), default="on")
    ap.add_argument("--factorspec", choices=("on", "off"), default="on")
    ap.add_argument("--spec", choices=("on", "off"), default="on")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    load_str = subprocess.run(["pulse", "load"], capture_output=True, text=True, check=False).stdout.strip()
    print(f"[{args.exp_id}] pulse load: {load_str}", flush=True)

    srv_bin = ROOT / "bin" / "rigai_factorspec_server"
    assert srv_bin.is_file(), f"Missing {srv_bin}"
    cmd = [
        str(srv_bin),
        "-m", str(Path(args.model_path).resolve()),
        "-c", str(args.ctx),
        "--port", str(args.port),
        "--draft-max", str(args.draft_max),
        "--mask", args.mask,
        "--factorspec", args.factorspec,
        "--spec", args.spec,
    ]
    if args.ngram_corpus and Path(args.ngram_corpus).is_file():
        cmd.extend(["--ngram-corpus", str(Path(args.ngram_corpus).resolve())])
    if args.no_think:
        cmd.append("--no-think")

    out_dir = ROOT / "results" / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.exp_id}.json"
    srv_log = out_dir / f"{args.exp_id}.factorspec.log"

    fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_health(args.port, proc, srv_log)
        vram = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        print(f"[{args.exp_id}] FactorSpec server ready | VRAM: {vram}", flush=True)

        rigc_bin = default_rigc_bin()
        rev = get_rigc_git_revision(rigc_bin)
        if args.suite == "dev":
            tasks = build_dev_v2_suite(rev, max_attempts=2, wall_clock_s=30.0)
        elif args.suite == "dev_v3":
            tasks = build_dev_v3_suite(rev, max_attempts=2, wall_clock_s=30.0)
        else:
            tasks = build_holdout_v3_suite(rev, max_attempts=2, wall_clock_s=30.0)

        worker = FactorSpecWorker(f"http://127.0.0.1:{args.port}", args.label, prompt_version=args.prompt_version)
        report = run_benchmark_suite(tasks, worker, config=HarnessConfig(rigc_bin=rigc_bin), label=args.label)
        mean_mask_us = sum(worker.mask_us_samples) / max(1, len(worker.mask_us_samples))
        draft_acc_rate = worker.total_draft_accepted / max(1, worker.total_draft_proposed)
        report["factorspec_telemetry"] = {
            "mask": args.mask,
            "factorspec": args.factorspec,
            "spec": args.spec,
            "mean_mask_cpu_us_per_step": round(mean_mask_us, 2),
            "total_mask_interventions": worker.total_interventions,
            "total_factorspec_forced_tokens": worker.total_factorspec_forced,
            "total_draft_proposed": worker.total_draft_proposed,
            "total_draft_accepted": worker.total_draft_accepted,
            "draft_accept_rate": round(draft_acc_rate, 4),
        }
        out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        s = report["summary"]
        print(
            f"[{args.exp_id}] {args.label} | pass@1={s['code_pass_at_1']} pass@B={s['code_pass_at_budget']} "
            f"impl={s['implement_pass']} repair={s['repair_pass']} clarify={s['clarify_accuracy']} "
            f"(FP={s['false_clarify_on_clear_tasks']}) | verified/s={s['verified_code_orders_per_sec']} "
            f"| tok/s={s['mean_decode_tok_s']} | ttft={s['median_ttft_ms']}ms | med={s['median_task_ms']}ms "
            f"| mask={mean_mask_us:.1f}us/step interv={worker.total_interventions} forced={worker.total_factorspec_forced} "
            f"draft_acc={100*draft_acc_rate:.1f}% | VRAM={vram}",
            flush=True,
        )
        if s.get("stratum_pass_rates"):
            print(f"[{args.exp_id}] strata: {json.dumps(s['stratum_pass_rates'])}", flush=True)

        if not args.no_ledger:
            git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
            append_ledger(
                LedgerEntry(
                    exp_id=args.exp_id,
                    timestamp_utc=utc_now_iso(),
                    hypothesis=args.hypothesis,
                    suite=args.suite,
                    model=args.label,
                    config={
                        "model_path": args.model_path,
                        "mask": args.mask,
                        "factorspec": args.factorspec,
                        "spec": args.spec,
                        "draft_max": args.draft_max,
                        "prompt": args.prompt_version,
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
                        f"mask_us={mean_mask_us:.1f}us/step interv={worker.total_interventions} "
                        f"forced={worker.total_factorspec_forced} draft_acc={100*draft_acc_rate:.1f}%; "
                        f"compile_errs={s['compile_error_attempts']}, oracle_errs={s['oracle_mismatch_attempts']}."
                    ),
                    next_lead="",
                    artifact_path=str(out_file.relative_to(ROOT)),
                ),
                ROOT,
            )
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        fh.close()
        srv_log.unlink(missing_ok=True)
        time.sleep(2.0)


if __name__ == "__main__":
    sys.exit(main())
