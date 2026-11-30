#!/usr/bin/env python3
"""Run the Milestone 1 4-way RTX 3070 baseline matrix (1.5B vs 3B x Unconstrained vs Rig GBNF)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "milestone1_baseline"

MODELS = [
    ("qwen2.5-coder-1.5b-q4km", "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M"),
    ("qwen2.5-coder-3b-q4km", "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M"),
]
GRAMMARS = ["none", "body-or-clarify"]


def wait_for_health(port: int, srv: subprocess.Popen[str], timeout_s: float = 300.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if srv.poll() is not None:
            tail = (srv.stdout.read() if srv.stdout else "")[-2000:]
            raise RuntimeError(f"llama-server exited early ({srv.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def query_vram() -> str:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    port = 18080
    summaries: list[dict[str, object]] = []

    for slug, hf_spec in MODELS:
        print(f"\n>>> Starting llama-server for {hf_spec} ...", flush=True)
        srv = subprocess.Popen(
            [
                "llama-server",
                "-hf",
                hf_spec,
                "-ngl",
                "99",
                "-c",
                "4096",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--cache-reuse",
                "64",
                "-fa",
                "on",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            wait_for_health(port, srv)
            vram = query_vram()
            print(f"    Loaded ({slug}) | VRAM: {vram}", flush=True)

            for gmode in GRAMMARS:
                out_file = OUT_DIR / f"{slug}__grammar_{gmode}.json"
                label = f"{slug}[grammar={gmode}]"
                print(f"    Running 12-task suite: {label} ...", flush=True)
                proc = subprocess.run(
                    [
                        "uv",
                        "run",
                        "rigai",
                        "bench",
                        "--base-url",
                        f"http://127.0.0.1:{port}",
                        "--model",
                        slug,
                        "--grammar",
                        gmode,
                        "--max-attempts",
                        "2",
                        "--max-tokens",
                        "384",
                        "--label",
                        label,
                        "--out",
                        str(out_file),
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    print(f"    ERROR ({proc.returncode}): {proc.stderr[-1000:]}", flush=True)
                    return proc.returncode
                data = json.loads(out_file.read_text(encoding="utf-8"))
                s = dict(data["summary"])
                s["vram_used_total"] = vram
                summaries.append(s)
                print(
                    f"    -> pass@1={s['code_pass_at_1']} pass@2={s['code_pass_at_budget']} "
                    f"impl={s['implement_pass']} repair={s['repair_pass']} "
                    f"clarify={s['clarify_accuracy']} false_clarify={s['false_clarify_on_clear_tasks']} "
                    f"comp_err={s['compile_error_attempts']} scope_err={s['scope_error_attempts']} "
                    f"tok/s={s['mean_decode_tok_s']} med_ms={s['median_task_ms']}",
                    flush=True,
                )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()

    combined = OUT_DIR / "summary.json"
    combined.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print("\n=== MATRIX SUMMARY ===")
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
