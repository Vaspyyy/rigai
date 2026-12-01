#!/usr/bin/env python3
"""Merge a downloaded Colab LoRA adapter into a locally cached HF BF16 base model,
prune dead vocab via COMPACT-32k, convert to GGUF, and quantize locally on 5800X!

Saves ~10-20x Colab download bandwidth (only ~150 MB adapter vs 4-15 GB weights) and
keeps Colab GPU 100% busy with training/RLVR instead of CPU quantization.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_sft_fast import export_gguf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--extra-adapters", nargs="*", default=[], help="Optional subsequent LoRA adapters to merge in order (e.g. Stage-2 RLEF, Stage-3 RLVR)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--prune-vocab", type=int, default=32768)
    ap.add_argument("--prune-corpus", default="data/rig_ngram_corpus_v5.txt")
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--imatrix", default="", help="Optional precomputed imatrix.dat for IQ4_XS/IQ3_XS/IQ3_XXS")
    ap.add_argument("--force-pre-tokenizer", default="qwen2")
    ap.add_argument("--keep-f16", action="store_true")
    ap.add_argument("--keep-merged-hf", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"

    print(f"[merge] Loading {args.base_model} on CPU BF16 and merging {args.adapter_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, args.adapter_dir).merge_and_unload()
    for extra_ad in args.extra_adapters:
        if extra_ad:
            print(f"[merge] Chaining adapter {extra_ad} ...", flush=True)
            merged = PeftModel.from_pretrained(merged, extra_ad).merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del merged, base

    src_for_gguf = merged_dir
    slug = args.slug
    force_pre: str | None = None
    if args.prune_vocab > 0:
        pruned_dir = out_dir / f"pruned_v{args.prune_vocab}_hf"
        subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "prune_vocab.py"),
                "--src", str(merged_dir), "--dst", str(pruned_dir),
                "--target-vocab", str(args.prune_vocab),
                "--corpus", str(ROOT / args.prune_corpus),
            ],
            check=True,
        )
        src_for_gguf = pruned_dir
        slug = f"{args.slug}-v{args.prune_vocab // 1024}k"
        force_pre = args.force_pre_tokenizer

    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    # Convert to f16 first
    f16_path = gguf_dir / f"{slug}-f16.gguf"
    conv_cmd = [sys.executable, str(ROOT / "scripts" / "convert_to_gguf.py")]
    if force_pre:
        conv_cmd.extend(["--force-pre-tokenizer", force_pre])
    conv_cmd.extend([str(src_for_gguf), "--outfile", str(f16_path), "--outtype", "f16"])
    subprocess.run(conv_cmd, check=True)

    ggufs: dict[str, str] = {"f16": str(f16_path)}
    for q in quants:
        qp = gguf_dir / f"{slug}-{q.lower()}.gguf"
        qcmd = ["llama-quantize"]
        if args.imatrix and Path(args.imatrix).is_file():
            qcmd.extend(["--imatrix", str(Path(args.imatrix).resolve())])
        qcmd.extend([str(f16_path), str(qp), q])
        print(f"[quant] {' '.join(qcmd)}", flush=True)
        subprocess.run(qcmd, check=True)
        ggufs[q] = str(qp)

    if not args.keep_f16 and f16_path.is_file():
        f16_path.unlink()
        del ggufs["f16"]

    if not args.keep_merged_hf:
        import shutil
        if merged_dir.is_dir():
            shutil.rmtree(merged_dir)

    info = {
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir,
        "slug": slug,
        "ggufs": ggufs,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "export_summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LOCAL MERGE & QUANT DONE:", json.dumps(info, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
