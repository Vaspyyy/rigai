#!/usr/bin/env python3
"""Colab Flagship Remaining Queue: Rai2-Qwen3-8B-v5 + Rai2-14B-v5 (auto-adapts G4 96GB / A100 40GB / L4 24GB)."""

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
print(f"[queue_flagship] GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB)", flush=True)

if vram_gb >= 60.0:
    # G4 RTX PRO 6000 Blackwell 96GB / H100 80GB / A100 80GB
    JOBS = [
        ("rai2_qwen3_8b_v5", "Qwen/Qwen3-8B", "lora-bf16",
         ["--no-think", "--micro-batch", "4", "--grad-accum", "4", "--max-steps", "350", "--sample-limit", "20000", "--lr", "2.2e-4", "--save-every", "175"]),
        ("rai2_14b_v5", "Qwen/Qwen2.5-Coder-14B-Instruct", "lora-bf16",
         ["--micro-batch", "2", "--grad-accum", "8", "--max-steps", "300", "--sample-limit", "20000", "--lr", "1.6e-4", "--grad-ckpt", "--save-every", "150"]),
    ]
elif vram_gb >= 35.0:
    # A100-SXM4-40GB
    JOBS = [
        ("rai2_qwen3_8b_v5", "Qwen/Qwen3-8B", "lora-bf16",
         ["--no-think", "--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--sample-limit", "14000", "--lr", "2.2e-4", "--grad-ckpt", "--save-every", "125"]),
        ("rai2_14b_v5", "Qwen/Qwen2.5-Coder-14B-Instruct", "qlora-4bit",
         ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "220", "--sample-limit", "14000", "--lr", "1.8e-4", "--grad-ckpt", "--save-every", "110"]),
    ]
else:
    # L4 24GB
    JOBS = [
        ("rai2_qwen3_8b_v5", "Qwen/Qwen3-8B", "lora-bf16",
         ["--no-think", "--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--sample-limit", "12000", "--lr", "2.2e-4", "--grad-ckpt", "--save-every", "125"]),
        ("rai2_14b_v5", "Qwen/Qwen2.5-Coder-14B-Instruct", "qlora-4bit",
         ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "220", "--sample-limit", "12000", "--lr", "1.8e-4", "--grad-ckpt", "--save-every", "110"]),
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

print("\nFLAGSHIP REM QUEUE COMPLETE!", flush=True)
