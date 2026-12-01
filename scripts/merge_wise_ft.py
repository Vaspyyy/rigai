#!/usr/bin/env python3
"""WiSE-FT / LoRA Model Soup merger: merges one or more LoRA adapters into a base HF model
with configurable scaling weights, optionally pruning vocab via COMPACT and exporting GGUF.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument(
        "--adapters",
        nargs="+",
        required=True,
        help="List of path:weight pairs (e.g. checkpoints/a/adapter:0.5 checkpoints/b/adapter:0.5)",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--prune-vocab", type=int, default=32768)
    ap.add_argument("--prune-corpus", default="data/rig_sft_v4_complete.jsonl")
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--imatrix", default="", help="Optional precomputed imatrix.dat for IQ3_XS/IQ4_XS quantization")
    ap.add_argument("--quantize-bin", default="llama-quantize")
    ap.add_argument("--keep-hf", action="store_true", help="Keep intermediate merged_hf / pruned HF directories")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, float]] = []
    for item in args.adapters:
        p_str, w_str = item.rsplit(":", 1)
        pairs.append((p_str, float(w_str)))

    print(f"Loading base {args.base_model} on CPU ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")

    # Apply each adapter scaled by its weight sequentially: W <- W + w_i * (B_i @ A_i) * (alpha_i / r_i)
    for idx, (ap_path, w) in enumerate(pairs):
        print(f"  Applying adapter [{idx}] {ap_path} with weight {w:.3f} ...", flush=True)
        peft_m = PeftModel.from_pretrained(base, ap_path)
        for mod in peft_m.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                for k in list(mod.scaling.keys()):
                    mod.scaling[k] = mod.scaling[k] * w
        base = peft_m.merge_and_unload()

    merged_dir = out_dir / "merged_hf"
    base.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del base

    src_for_gguf = merged_dir
    slug = args.slug
    force_pre: str | None = None
    if args.prune_vocab > 0:
        pruned_dir = out_dir / f"pruned_v{args.prune_vocab}_hf"
        subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "prune_vocab.py"),
                "--src", str(merged_dir),
                "--dst", str(pruned_dir),
                "--target-vocab", str(args.prune_vocab),
                "--corpus", args.prune_corpus,
            ],
            check=True,
        )
        src_for_gguf = pruned_dir
        slug = f"{args.slug}-v{args.prune_vocab // 1024}k"
        force_pre = "qwen2"

    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_dir / f"{slug}-f16.gguf"
    conv_cmd = [sys.executable, str(ROOT / "scripts" / "convert_to_gguf.py")]
    if force_pre:
        conv_cmd.extend(["--force-pre-tokenizer", force_pre])
    conv_cmd.extend([str(src_for_gguf), "--outfile", str(f16_path), "--outtype", "f16"])
    subprocess.run(conv_cmd, check=True)

    if not args.keep_hf:
        import shutil
        if merged_dir.is_dir():
            shutil.rmtree(merged_dir)
        if args.prune_vocab > 0 and (out_dir / f"pruned_v{args.prune_vocab}_hf").is_dir():
            shutil.rmtree(out_dir / f"pruned_v{args.prune_vocab}_hf")

    ggufs: dict[str, str] = {}
    for q in quants:
        qp = gguf_dir / f"{slug}-{q.lower()}.gguf"
        qcmd = [args.quantize_bin]
        if args.imatrix and Path(args.imatrix).is_file():
            qcmd.extend(["--imatrix", str(Path(args.imatrix).resolve())])
        qcmd.extend([str(f16_path), str(qp), q])
        print(f"[quant] {' '.join(qcmd)}", flush=True)
        subprocess.run(qcmd, check=True)
        ggufs[q] = str(qp)

    if f16_path.is_file():
        f16_path.unlink()
    print("MERGE DONE:", ggufs, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
