#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into BF16 HF weights on CPU (0 GPU VRAM) and convert directly to `.rwtm` `Q4_S64`.

Also supports optional WiSE-FT LoRA scaling (`--lora-scale`, e.g. 0.5) before merging.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rigai.rwt_model import convert_hf_safetensors_to_rwtm
from rigai.weight_fingerprint import verify_adapter_base_fingerprint


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-merge PEFT LoRA adapter and convert to .rwtm Q4_S64")
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument(
        "--blend-adapter",
        action="append",
        default=[],
        help="Optional repeatable PATH:WEIGHT pair for fingerprint-verified multi-adapter WiSE-FT LoRA soup",
    )
    ap.add_argument("--out-rwtm", type=Path, required=True)
    ap.add_argument("--save-merged-hf", type=Path, default=None, help="Optional dir to keep merged BF16 HF weights")
    ap.add_argument("--lora-scale", type=float, default=1.0, help="Optional WiSE-FT scale multiplier on --adapter-dir delta")
    ap.add_argument("--allow-missing-fingerprint", action="store_true", help="Allow merging legacy adapters without base_weight_fingerprint.json")
    args = ap.parse_args()

    adapter_specs: list[tuple[Path, float]] = []
    if args.adapter_dir is not None:
        adapter_specs.append((args.adapter_dir, float(args.lora_scale)))
    for item in args.blend_adapter:
        p_str, w_str = item.rsplit(":", 1)
        adapter_specs.append((Path(p_str), float(w_str)))
    if not adapter_specs:
        ap.error("Provide --adapter-dir and/or at least one --blend-adapter PATH:WEIGHT")

    for idx, (ap_dir, weight) in enumerate(adapter_specs):
        fp_chk = verify_adapter_base_fingerprint(
            args.base_model,
            ap_dir,
            allow_missing=args.allow_missing_fingerprint,
        )
        print(f"[fingerprint {idx}] ({ap_dir}, w={weight:.4f}) passed: {fp_chk}", flush=True)

    print(f"Loading BF16 base {args.base_model} on CPU ...", flush=True)
    base_cpu = AutoModelForCausalLM.from_pretrained(str(args.base_model), dtype=torch.bfloat16, device_map="cpu")
    tok = AutoTokenizer.from_pretrained(str(args.base_model), trust_remote_code=False)

    merged = base_cpu
    for idx, (ap_dir, weight) in enumerate(adapter_specs):
        print(f"Loading LoRA adapter [{idx}] {ap_dir} (scale={weight:.4f}) ...", flush=True)
        peft_m = PeftModel.from_pretrained(merged, str(ap_dir))
        if abs(weight - 1.0) > 1e-6:
            for mod in peft_m.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in list(mod.scaling.keys()):
                        mod.scaling[k] = float(mod.scaling[k]) * weight
        merged = peft_m.merge_and_unload()

    tmp_ctx = None
    if args.save_merged_hf is not None:
        merged_dir = args.save_merged_hf
        merged_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="merge_rwtm_")
        merged_dir = Path(tmp_ctx.name)

    try:
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        del merged
        del base_cpu
        args.out_rwtm.parent.mkdir(parents=True, exist_ok=True)
        rep = convert_hf_safetensors_to_rwtm(merged_dir, args.out_rwtm)
        print("MERGED & CONVERTED RWTM:", rep, flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
