#!/usr/bin/env python3
"""Colab Flagship GPU Queue (auto-adapts to H100 80GB / G4 96GB / A100 80GB / L4 24GB)."""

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
gpu_name = torch.cuda.get_device_name(0)
print(f"[queue_big] GPU: {gpu_name} ({vram_gb:.1f} GiB)", flush=True)

if vram_gb >= 60.0:
    # H100 80GB / G4 RTX PRO 6000 96GB / A100 80GB — full-speed BF16 LoRA, deep 8k-10k examples!
    JOBS = [
        ("rai2_7b_v5", "Qwen/Qwen2.5-Coder-7B-Instruct", "lora-bf16",
         ["--micro-batch", "4", "--grad-accum", "4", "--max-steps", "500", "--sample-limit", "24000", "--lr", "2e-4", "--save-every", "250"]),
        ("rai2_qwen3_8b_v5", "Qwen/Qwen3-8B", "lora-bf16",
         ["--no-think", "--micro-batch", "4", "--grad-accum", "4", "--max-steps", "500", "--sample-limit", "24000", "--lr", "2e-4", "--save-every", "250"]),
        ("rai2_qwen3_4b_v5", "Qwen/Qwen3-4B", "lora-bf16",
         ["--no-think", "--micro-batch", "8", "--grad-accum", "2", "--max-steps", "600", "--sample-limit", "24000", "--lr", "2.5e-4", "--save-every", "300"]),
        ("rai2_3b_v5", "Qwen/Qwen2.5-Coder-3B-Instruct", "lora-bf16",
         ["--micro-batch", "8", "--grad-accum", "2", "--max-steps", "600", "--sample-limit", "24000", "--lr", "2.5e-4", "--save-every", "300"]),
        ("rai2_14b_v5", "Qwen/Qwen2.5-Coder-14B-Instruct", "lora-bf16",
         ["--micro-batch", "2", "--grad-accum", "8", "--max-steps", "450", "--sample-limit", "24000", "--lr", "1.5e-4", "--grad-ckpt", "--save-every", "225"]),
    ]
else:
    # 24 GB L4 fallback (micro-batch 1 -> pure FlashAttention2 zero-pad!)
    JOBS = [
        ("rai2_7b_v5", "Qwen/Qwen2.5-Coder-7B-Instruct", "lora-bf16",
         ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--sample-limit", "12000", "--lr", "2.2e-4", "--grad-ckpt", "--save-every", "125"]),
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

print("\nFLAGSHIP QUEUE COMPLETE!", flush=True)
