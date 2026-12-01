#!/usr/bin/env python3
"""Phase 2 Stage-2/3 Colab Queue: RLEF + v5_hard Refinement + Direct v5.2 Mid-Tier + AZR Dr.GRPO/EGCA/OG-OPSD RLVR."""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.chdir("/content/rigai")
os.makedirs("/content/runs", exist_ok=True)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def _pack_adapter(out_dir: str, ad_tar: str, summary_name: str = "train_summary.json") -> None:
    with tarfile.open(ad_tar, "w:gz") as tf:
        tf.add(f"{out_dir}/adapter", arcname="adapter")
        sf = Path(out_dir) / summary_name
        if sf.is_file():
            tf.add(str(sf), arcname=summary_name)
    print(f"  [PACKED] {ad_tar} ({Path(ad_tar).stat().st_size / 1e6:.1f} MB)", flush=True)


def run_sft_job(slug: str, base_model: str, extra: list[str], init_adapter: str = "") -> str | None:
    out_dir = f"/content/runs/{slug}"
    ad_tar = f"/content/runs/{slug}_adapter.tar.gz"
    if os.path.isfile(ad_tar) and os.path.getsize(ad_tar) > 1000:
        print(f"[SKIP] {slug} already done: {ad_tar}", flush=True)
        return f"{out_dir}/merged_hf"
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-u", "scripts/train_sft_fast.py",
        "--base-model", base_model,
        "--dataset", "data/rig_sft_v5.2_stage2.jsonl",
        "--out-dir", out_dir,
        "--slug", slug.replace("_", "-"),
        "--mode", "lora-bf16",
        "--lora-r", "32", "--lora-alpha", "64",
        "--max-seq-len", "1792",
        "--skip-export",
    ] + extra
    if init_adapter and os.path.isdir(init_adapter):
        cmd.extend(["--init-adapter", init_adapter])
    print(f"\n=== [SFT-v5.2: {slug}] START {base_model} (init={init_adapter or 'base'}) ===", flush=True)
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        print(f"!!! [{slug}] FAILED rc={rc} !!!", flush=True)
        return None
    _pack_adapter(out_dir, ad_tar, "train_summary.json")
    print(f"=== [{slug}] DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)
    return f"{out_dir}/merged_hf"


def run_rlvr_job(slug: str, merged_model: str, no_think: bool = False, steps: int = 120, group_size: int = 6, lr: float = 1.5e-5) -> None:
    out_dir = f"/content/runs/{slug}"
    ad_tar = f"/content/runs/{slug}_adapter.tar.gz"
    if os.path.isfile(ad_tar) and os.path.getsize(ad_tar) > 1000:
        print(f"[SKIP] {slug} already done: {ad_tar}", flush=True)
        return
    if not os.path.isdir(merged_model):
        print(f"!!! [{slug}] Missing merged_model={merged_model} !!!", flush=True)
        return
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-u", "scripts/colab_rlvr_v5.py",
        "--mode", "rlvr",
        "--model", merged_model,
        "--bank", "data/rig_rft_problem_bank.jsonl",
        "--ref-rft", "data/rig_rft_7b_v5.jsonl",
        "--clarify-anchor-jsonl", "data/rig_sft_v5.2_stage2.jsonl",
        "--rigc-bin", "/content/rigc/build/rigc",
        "--out-dir", out_dir,
        "--steps", str(steps),
        "--group-size", str(group_size),
        "--lr", str(lr),
        "--lora-r", "32", "--lora-alpha", "64",
        "--grad-ckpt", "--skip-merge",
        "--use-egca", "--use-opsd-rescue",
    ]
    if no_think:
        cmd.append("--no-think")
    print(f"\n=== [RLVR-v5.2: {slug}] START {merged_model} (steps={steps}, G={group_size}) ===", flush=True)
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        print(f"!!! [{slug}] RLVR FAILED rc={rc} !!!", flush=True)
        return
    _pack_adapter(out_dir, ad_tar, "rlvr_summary.json")
    print(f"=== [{slug}] RLVR DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=("flagship", "mid", "all"), default="all")
    args = ap.parse_args()

    if args.track in ("flagship", "all"):
        # 1. Stage-2 RLEF + v5_hard refinement on 7B -> then AZR Dr.GRPO + EGCA + OG-OPSD RLVR!
        m7 = run_sft_job(
            "rai2_7b_v52", "Qwen/Qwen2.5-Coder-7B-Instruct",
            ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--lr", "1.2e-4", "--grad-ckpt", "--save-every", "125"],
            init_adapter="/content/init_adapters/rai2_7b_v5/adapter",
        )
        if m7:
            run_rlvr_job("rai2_7b_v52_rlvr", m7, no_think=False, steps=120, group_size=6, lr=1.2e-5)
            shutil.rmtree(m7, ignore_errors=True)

        # 2. Stage-2 RLEF + v5_hard refinement on Qwen3-8B -> then RLVR!
        m8 = run_sft_job(
            "rai2_qwen3_8b_v52", "Qwen/Qwen3-8B",
            ["--no-think", "--micro-batch", "1", "--grad-accum", "8", "--max-steps", "250", "--lr", "1.2e-4", "--grad-ckpt", "--save-every", "125"],
            init_adapter="/content/init_adapters/rai2_qwen3_8b_v5/adapter",
        )
        if m8:
            run_rlvr_job("rai2_qwen3_8b_v52_rlvr", m8, no_think=True, steps=120, group_size=6, lr=1.2e-5)
            shutil.rmtree(m8, ignore_errors=True)

    if args.track in ("mid", "all"):
        # 3. Stage-2 RLEF + v5_hard refinement on 1.5B -> then RLVR!
        m15 = run_sft_job(
            "rai2_1.5b_v52", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            ["--micro-batch", "2", "--grad-accum", "4", "--max-steps", "300", "--lr", "1.4e-4", "--grad-ckpt", "--save-every", "150"],
            init_adapter="/content/init_adapters/rai2_1.5b_v5/adapter",
        )
        if m15:
            run_rlvr_job("rai2_1.5b_v52_rlvr", m15, no_think=False, steps=140, group_size=6, lr=1.5e-5)
            shutil.rmtree(m15, ignore_errors=True)

        # 4. Direct v5.2 Qwen3-4B (--no-think) -> then RLVR!
        m4 = run_sft_job(
            "rai2_qwen3_4b_v52", "Qwen/Qwen3-4B",
            ["--no-think", "--micro-batch", "1", "--grad-accum", "8", "--max-steps", "350", "--lr", "2.4e-4", "--grad-ckpt", "--save-every", "175"],
        )
        if m4:
            run_rlvr_job("rai2_qwen3_4b_v52_rlvr", m4, no_think=True, steps=120, group_size=6, lr=1.5e-5)
            shutil.rmtree(m4, ignore_errors=True)

        # 5. Direct v5.2 3B -> then RLVR!
        m3 = run_sft_job(
            "rai2_3b_v52", "Qwen/Qwen2.5-Coder-3B-Instruct",
            ["--micro-batch", "1", "--grad-accum", "8", "--max-steps", "350", "--lr", "2.4e-4", "--grad-ckpt", "--save-every", "175"],
        )
        if m3:
            run_rlvr_job("rai2_3b_v52_rlvr", m3, no_think=False, steps=120, group_size=6, lr=1.5e-5)
            shutil.rmtree(m3, ignore_errors=True)

    print("\nSTAGE-2/3 QUEUE COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
