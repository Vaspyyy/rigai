#!/usr/bin/env python3
"""Colab L4 #1 Queue: Fast Small/Medium + Next-Gen 4B SFT Matrix (zero-sync BF16-LoRA r=32)."""

import os, subprocess, sys, tarfile, time
from pathlib import Path

os.chdir("/content/rigai")
os.makedirs("/content/runs", exist_ok=True)

JOBS = [
    ("rai2_1.5b_v5", "Qwen/Qwen2.5-Coder-1.5B-Instruct", ["--micro-batch", "4", "--grad-accum", "2", "--max-steps", "450", "--lr", "3e-4", "--grad-ckpt"]),
    ("rai2_0.5b_v5", "Qwen/Qwen2.5-Coder-0.5B-Instruct", ["--micro-batch", "4", "--grad-accum", "2", "--max-steps", "500", "--lr", "3.5e-4"]),
    ("rai2_3b_v5", "Qwen/Qwen2.5-Coder-3B-Instruct", ["--micro-batch", "2", "--grad-accum", "4", "--max-steps", "450", "--lr", "2.5e-4", "--grad-ckpt"]),
    ("rai2_qwen3_4b_v5", "Qwen/Qwen3-4B", ["--no-think", "--micro-batch", "2", "--grad-accum", "4", "--max-steps", "450", "--lr", "2.5e-4", "--grad-ckpt"]),
]

env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
for slug, base_model, extra in JOBS:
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
        "--mode", "lora-bf16",
        "--lora-r", "32", "--lora-alpha", "64",
        "--max-seq-len", "1792",
        "--save-every", "225",
        "--skip-export",
    ] + extra
    print(f"\n=== [{slug}] START {base_model} ===", flush=True)
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        print(f"!!! [{slug}] FAILED rc={rc} !!!", flush=True)
        continue
    with tarfile.open(ad_tar, "w:gz") as tf:
        tf.add(f"{out_dir}/adapter", arcname="adapter")
        tf.add(f"{out_dir}/train_summary.json", arcname="train_summary.json")
    sz_mb = Path(ad_tar).stat().st_size / 1e6
    print(f"=== [{slug}] DONE in {time.perf_counter()-t0:.1f}s | adapter={ad_tar} ({sz_mb:.1f} MB) ===", flush=True)

print("\nL4 #1 QUEUE COMPLETE!", flush=True)
