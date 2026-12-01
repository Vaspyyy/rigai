#!/usr/bin/env python3
"""Phase 2 Flagship Wave 2 on Colab A100:
  1. Rai2-14B-v5.2 (Stage-2 RLEF + v5_hard QLoRA-4bit resuming rai2_14b_v5 122/144 -> targeting 90%+!)
  2. Rai2-7B-v5.2-RLVR (AZR Dr. GRPO + EGCA + OG-OPSD on merged 7B v5+v5.2 118/144 -> targeting 86-90%!)
"""

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

os.chdir("/content/rigai")
os.makedirs("/content/runs", exist_ok=True)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def _pack_adapter(out_dir: str, ad_tar: str, summary_name: str) -> None:
    with tarfile.open(ad_tar, "w:gz") as tf:
        tf.add(f"{out_dir}/adapter", arcname="adapter")
        sf = Path(out_dir) / summary_name
        if sf.is_file():
            tf.add(str(sf), arcname=summary_name)
    print(f"  [PACKED] {ad_tar} ({Path(ad_tar).stat().st_size / 1e6:.1f} MB)", flush=True)


def run_14b_v52() -> None:
    slug = "rai2_14b_v52"
    out_dir = f"/content/runs/{slug}"
    ad_tar = f"/content/runs/{slug}_adapter.tar.gz"
    if os.path.isfile(ad_tar) and os.path.getsize(ad_tar) > 1000:
        print(f"[SKIP] {slug} already done: {ad_tar}", flush=True)
        return
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-u", "scripts/train_sft_fast.py",
        "--base-model", "Qwen/Qwen2.5-Coder-14B-Instruct",
        "--init-adapter", "/content/runs/rai2_14b_v5/adapter",
        "--dataset", "data/rig_sft_v5.2_stage2.jsonl",
        "--out-dir", out_dir,
        "--slug", "rai2-14b-v52",
        "--mode", "qlora-4bit",
        "--lora-r", "32", "--lora-alpha", "64",
        "--micro-batch", "1", "--grad-accum", "8",
        "--max-steps", "220", "--lr", "1.0e-4",
        "--max-seq-len", "1792", "--grad-ckpt",
        "--save-every", "110",
        "--skip-export",
    ]
    print(f"\n=== [SFT-v5.2: {slug}] START Qwen2.5-Coder-14B-Instruct (resuming rai2_14b_v5) ===", flush=True)
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        print(f"!!! [{slug}] FAILED rc={rc} !!!", flush=True)
        return
    _pack_adapter(out_dir, ad_tar, "train_summary.json")
    shutil.rmtree(f"{out_dir}/merged_hf", ignore_errors=True)
    print(f"=== [{slug}] DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


def run_7b_v52_rlvr() -> None:
    slug = "rai2_7b_v52_rlvr"
    out_dir = f"/content/runs/{slug}"
    ad_tar = f"/content/runs/{slug}_adapter.tar.gz"
    if os.path.isfile(ad_tar) and os.path.getsize(ad_tar) > 1000:
        print(f"[SKIP] {slug} already done: {ad_tar}", flush=True)
        return

    merged_dir = "/content/runs/rai2_7b_v52_merged_for_rlvr"
    if not os.path.isdir(merged_dir):
        print("\n=== Merging Qwen2.5-Coder-7B + rai2_7b_v5 + rai2_7b_v52 for RLVR ===", flush=True)
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
        base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", dtype=torch.bfloat16, device_map="cpu")
        m = PeftModel.from_pretrained(base, "/content/init_adapters/rai2_7b_v5/adapter").merge_and_unload()
        m = PeftModel.from_pretrained(m, "/content/runs/rai2_7b_v52/adapter").merge_and_unload()
        m.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        del m, base

    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-u", "scripts/colab_rlvr_v5.py",
        "--mode", "rlvr",
        "--model", merged_dir,
        "--bank", "data/rig_rft_problem_bank.jsonl",
        "--ref-rft", "data/rig_rft_7b_v5.jsonl",
        "--clarify-anchor-jsonl", "data/rig_sft_v5.2_stage2.jsonl",
        "--rigc-bin", "/content/rigc/build/rigc",
        "--out-dir", out_dir,
        "--steps", "120",
        "--group-size", "6",
        "--lr", "1.2e-5",
        "--lora-r", "32", "--lora-alpha", "64",
        "--grad-ckpt", "--skip-merge",
        "--use-egca", "--use-opsd-rescue",
    ]
    print(f"\n=== [RLVR-v5.2: {slug}] START (steps=120, G=6) ===", flush=True)
    rc = subprocess.run(cmd, env=env, check=False).returncode
    shutil.rmtree(merged_dir, ignore_errors=True)
    if rc != 0:
        print(f"!!! [{slug}] FAILED rc={rc} !!!", flush=True)
        return
    _pack_adapter(out_dir, ad_tar, "rlvr_summary.json")
    print(f"=== [{slug}] DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    run_14b_v52()
    run_7b_v52_rlvr()
    print("\nFLAGSHIP WAVE 2 COMPLETE!", flush=True)
