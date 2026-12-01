#!/usr/bin/env python3
"""Measure real concurrent multi-agent orchestrator fan-out throughput, VRAM, and host RAM.

Dispatches independent Rig work orders concurrently (`ThreadPoolExecutor(max_workers=C)`)
against a single resident `llama-server -np C` (or two-tier cascade of resident servers)
and verifies every rollout with real `rigc --stack-guard` + native ELF execution oracles.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import default_rigc_bin, get_rigc_git_revision  # noqa: E402
from rigai.harness import HarnessConfig, run_work_order  # noqa: E402
from rigai.tasks_v2 import build_dev_v2_suite  # noqa: E402
from rigai.workers import CascadedWorker, OpenAICompatWorker  # noqa: E402


def _query_vram_mib() -> tuple[int, int]:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5,
    )
    used, total = [int(x.strip()) for x in r.stdout.strip().split(",")]
    return used, total


def _rss_mib(pids: list[int]) -> float:
    tot_kb = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    tot_kb += int(line.split()[1])
                    break
        except Exception:
            pass
    return round(tot_kb / 1024.0, 1)


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 90.0) -> None:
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
            time.sleep(0.3)
    raise TimeoutError(f"llama-server:{port} failed health")


def _spawn(
    model_path: str,
    port: int,
    slots: int,
    ctx_per_slot: int,
    kv_type: str,
    lookup_cache: str,
    log_path: Path,
) -> tuple[subprocess.Popen[str], object]:
    total_ctx = slots * ctx_per_slot
    cmd = [
        "llama-server",
        "-ngl", "99",
        "-m", str(Path(model_path).resolve()),
        "-np", str(slots),
        "-c", str(total_ctx),
        "-b", "512",
        "-ub", "256",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--cache-reuse", "64",
        "-fa", "on",
        "--spec-type", "ngram-simple,ngram-cache",
        "--spec-ngram-simple-size-m", "16",
        "--lookup-cache-static", str(Path(lookup_cache).resolve()),
    ]
    fh = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True), fh


def bench_one(
    label: str,
    *,
    fast_model: str,
    strong_model: str | None,
    fast_prompt: str,
    strong_prompt: str,
    concurrency: int,
    ctx_per_slot: int,
    kv_type: str,
    lookup_cache: str,
) -> dict[str, object]:
    base_vram, total_vram = _query_vram_mib()
    tmp_dir = ROOT / "results" / "concurrent"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    l1 = tmp_dir / "s1.log"
    l2 = tmp_dir / "s2.log"

    p1, fh1 = _spawn(fast_model, 18091, concurrency, ctx_per_slot, kv_type, lookup_cache, l1)
    p2, fh2 = None, None
    try:
        _wait_health(18091, p1, l1)
        pids = [p1.pid]
        if strong_model:
            p2, fh2 = _spawn(strong_model, 18092, concurrency, ctx_per_slot, kv_type, lookup_cache, l2)
            _wait_health(18092, p2, l2)
            pids.append(p2.pid)

        used_vram, _ = _query_vram_mib()
        ram_mib = _rss_mib(pids)
        rigc_bin = default_rigc_bin()
        rev = get_rigc_git_revision(rigc_bin)
        tasks = build_dev_v2_suite(rev, max_attempts=2, wall_clock_s=45.0)
        cfg = HarnessConfig(rigc_bin=rigc_bin)

        def _make_worker():
            w1 = OpenAICompatWorker("http://127.0.0.1:18091", f"{label}:fast", temperature=0.0, max_tokens=512, prompt_version=fast_prompt)  # type: ignore[arg-type]
            if not strong_model:
                return w1
            w2 = OpenAICompatWorker("http://127.0.0.1:18092", f"{label}:strong", temperature=0.0, max_tokens=512, prompt_version=strong_prompt)  # type: ignore[arg-type]
            return CascadedWorker(w1, w2, clean_escalate=True)

        # Warmup 1 tiny prefix so KV prefix cache is populated like steady-state orchestrator bursts
        t0 = time.perf_counter()
        code_pass = 0
        clarify_pass = 0
        false_clarify = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(run_work_order, t.order, _make_worker(), config=cfg) for t in tasks]
            for t, fut in zip(tasks, futs):
                res = fut.result()
                st = res.status.value
                if t.category == "clarify":
                    if st == "needs_clarification":
                        clarify_pass += 1
                else:
                    if st == "passed":
                        code_pass += 1
                    elif st == "needs_clarification":
                        false_clarify += 1
        wall_s = time.perf_counter() - t0
        peak_vram, _ = _query_vram_mib()
        vram_used = max(used_vram, peak_vram)
        delta_vram = max(0, vram_used - base_vram)

        rec = {
            "label": label,
            "concurrency": concurrency,
            "ctx_per_slot": ctx_per_slot,
            "kv_type": kv_type,
            "code_pass": f"{code_pass}/20",
            "clarify": f"{clarify_pass}/4",
            "false_clarify": false_clarify,
            "wall_s": round(wall_s, 3),
            "agg_verified_code_per_sec": round(code_pass / wall_s, 4),
            "agg_verified_all_per_sec": round((code_pass + clarify_pass) / wall_s, 4),
            "vram_total_mib": vram_used,
            "vram_delta_mib": delta_vram,
            "vram_free_mib": total_vram - vram_used,
            "host_ram_rss_mib": ram_mib,
        }
        print(
            f"[C={concurrency}] {label:44s} | code={code_pass:2d}/20 clar={clarify_pass}/4(fp={false_clarify}) | "
            f"wall={wall_s:5.2f}s | AGG_VERIFIED/s={rec['agg_verified_code_per_sec']:.3f} "
            f"(all={rec['agg_verified_all_per_sec']:.3f}) | VRAM={vram_used}/{total_vram} MiB "
            f"(+{delta_vram} MiB, free={total_vram - vram_used} MiB) | RAM={ram_mib:.0f} MiB",
            flush=True,
        )
        return rec
    finally:
        for p in (p2, p1):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        for fh in (fh2, fh1):
            if fh is not None:
                fh.close()
        for lp in (l1, l2):
            if lp.exists():
                lp.unlink()
        time.sleep(2.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/dev/exp017_concurrent_orchestrator_fanout.json")
    args = ap.parse_args()

    cache = "data/rig_ngram_v32k.bin"
    m05 = "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf"
    m15 = "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf"
    m3b = "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf"
    m7b = "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf"

    configs = [
        ("WSP-0.5B-MLP64 Q4_K_M", m05, None, "nano", "nano", 4, 1536, "q8_0"),
        ("WSP-1.5B-v32k Rig-imatrix IQ4_XS", m15, None, "nano", "nano", 4, 1536, "q8_0"),
        ("WSP-1.5B-v32k Rig-imatrix IQ4_XS", m15, None, "nano", "nano", 8, 1536, "q8_0"),
        ("Rai-3B-RLVR Q4_K_M", m3b, None, "nano", "nano", 4, 1536, "q8_0"),
        ("Clean-Cascade: 0.5B-WSP -> 3B-RLVR", m05, m3b, "nano", "nano", 4, 1536, "q8_0"),
        ("Clean-Cascade: 0.5B-WSP -> 1.5B-IQ4XS", m05, m15, "nano", "nano", 4, 1536, "q8_0"),
        ("Rai-7B-Compact Q4_K_M (prompt-v2)", m7b, None, "v2", "v2", 2, 2048, "q8_0"),
    ]

    results = []
    for label, fm, sm, fp, sp, c, ctx, kv in configs:
        try:
            results.append(
                bench_one(
                    label, fast_model=fm, strong_model=sm, fast_prompt=fp, strong_prompt=sp,
                    concurrency=c, ctx_per_slot=ctx, kv_type=kv, lookup_cache=cache,
                )
            )
        except Exception as e:
            print(f"[ERROR] {label} C={c}: {e}", flush=True)
            results.append({"label": label, "concurrency": c, "error": str(e)})

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved concurrent fan-out report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
