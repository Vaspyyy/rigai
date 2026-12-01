#!/usr/bin/env python3
"""Colab Mid-Tier Queue: Rai2-3B-v5 + Rai2-Qwen3-4B-v5 (auto-adapts to A100/G4/L4)."""

import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

os.chdir("/content/rigai")
os.makedirs("/content/runs", exist_ok=True)

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"[queue_mid] GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB)", flush=True)

if vram_gb >= 35.0:
    JOBS = [
        ("rai2_qwen3_4b_v5", "Qwen/Qwen3-4B",
         ["--no-think", "--micro-batch", "2", "--grad-accum", "4", "--max-steps", "350", "--sample-limit", "16000", "--lr", "2.5e-4", "--grad-ckpt", "--save-every", "175"]),
        ("rai2_3b_v5", "Qwen/Qwen2.5-Coder-3B-Instruct",
         ["--micro-batch", "2", "--grad-accum", "4", "--max-steps", "350", "--sample-limit", "16000", "--lr", "2.5e-4", "--grad-ckpt", "--save-every", "175"]),
    ]
else:
    JOBS = [
        ("rai2_qwen3_4b_v5", "Qwen/Qwen3-4B",
         ["--no-think", "--micro-batch", "1", "--grad-accum", "8", "--max-steps", "300", "--sample-limit", "12000", "--lr", "2.5e-4", "--grad-ckpt", "--save-every", "150"]),
        ("rai2_3b_v5", "Qwen/Qwen2.5-Coder-3B-Instruct",
         ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "300", "--sample-limit", "12000", "--lr", "2.5e-4", "--grad-ckpt", "--save-every", "150"]),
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
        "--out-dir", out_dir,
        "--slug", slug.replace("_", "-"),
        "--mode", "lora-bf16",
        "--lora-r", "32", "--lora-alpha", "64",
        "--max-seq-len", "1792",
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

print("\nMID QUEUE COMPLETE!", flush=True)
