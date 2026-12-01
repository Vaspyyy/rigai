#!/usr/bin/env python3
"""Colab L4 #2 Queue: Flagship 7B / Next-Gen Qwen3-8B / 14B-Compact SFT Matrix."""

import os, subprocess, sys, tarfile, time
from pathlib import Path

os.chdir("/content/rigai")
os.makedirs("/content/runs", exist_ok=True)

JOBS = [
    ("rai2_7b_v5", "Qwen/Qwen2.5-Coder-7B-Instruct", "lora-bf16", ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--lr", "2.2e-4", "--grad-ckpt", "--save-every", "125"]),
    ("rai2_qwen3_8b_v5", "Qwen/Qwen3-8B", "lora-bf16", ["--no-think", "--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--lr", "2.2e-4", "--grad-ckpt", "--save-every", "125"]),
    ("rai2_14b_v5", "Qwen/Qwen2.5-Coder-14B-Instruct", "qlora-4bit", ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "220", "--lr", "1.8e-4", "--grad-ckpt", "--save-every", "110"]),
]

env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
for slug, base_model, mode, extra in JOBS:
    out_dir = f"/content/runs/{slug}"
    ad_tar = f"/content/runs/{slug}_adapter.tar.gz"
    if os.path.isfile(ad_tar):
        print(f"[SKIP] {slug} already done: {ad_tar}", flush=True)
        continue
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-u", "scripts/train_sft_fast.py",
        "--base-model", base_model,
        "--dataset", "data/rig_sft_v5.jsonl",
        "--sample-limit", "10000",
        "--out-dir", out_dir,
        "--slug", slug.replace("_", "-"),
        "--mode", mode,
        "--lora-r", "32", "--lora-alpha", "64",
        "--max-seq-len", "1792",
        "--skip-export",
    ] + extra
    print(f"\n=== [{slug}] START {base_model} ({mode}) ===", flush=True)
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        print(f"!!! [{slug}] FAILED rc={rc} !!!", flush=True)
        continue
    with tarfile.open(ad_tar, "w:gz") as tf:
        tf.add(f"{out_dir}/adapter", arcname="adapter")
        tf.add(f"{out_dir}/train_summary.json", arcname="train_summary.json")
    sz_mb = Path(ad_tar).stat().st_size / 1e6
    print(f"=== [{slug}] DONE in {time.perf_counter()-t0:.1f}s | adapter={ad_tar} ({sz_mb:.1f} MB) ===", flush=True)

print("\nL4 #2 QUEUE COMPLETE!", flush=True)
