#!/usr/bin/env python3
"""Local RTX 3070 (8 GB) & Colab SFT trainer for Rai Nano 1 candidates.

Features:
- Assistant-only completion loss masking (zero gradient wasted on prompt tokens)
- 4-bit NF4 QLoRA (fits 0.5B, 1.5B, 3B comfortably inside 8 GB VRAM) OR full-weight BF16/Muon (0.5B)
- Deterministic seed, cosine LR schedule, gradient checkpointing, validation loss tracking
- CPU LoRA merge -> convert_hf_to_gguf.py -> llama-quantize pipeline
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rigai.weight_fingerprint import (  # noqa: E402
    compute_dir_backbone_fingerprint,
    compute_torch_backbone_fingerprint,
    verify_adapter_base_fingerprint,
    verify_expected_base_fingerprint,
    write_adapter_base_fingerprint,
)


# ---------------------------------------------------------------------------
# Lightweight Muon optimizer (Newton-Schulz orthogonalized momentum for 2D weights)
# Reference: Liu et al., arXiv:2502.16982 (RESEARCH.md §6.6)
# ---------------------------------------------------------------------------

def _zeropower_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Muon for 2D hidden weight matrices + AdamW for 1D/embed/lm_head parameters."""

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adam_params: list[nn.Parameter],
        lr: float = 1e-3,
        adam_lr: float = 2e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, adam_lr=adam_lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(
            [
                {"params": muon_params, "use_muon": True, "lr": lr},
                {"params": adam_params, "use_muon": False, "lr": adam_lr},
            ],
            defaults,
        )

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            use_muon = group["use_muon"]
            lr = group["lr"]
            wd = group["weight_decay"]
            beta = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if use_muon and p.ndim == 2:
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(g)
                    buf = state["buf"]
                    buf.mul_(beta).add_(g)
                    update = _zeropower_newtonschulz5(g.add(buf, alpha=beta))
                    # RMS-matched scaling per Liu et al.
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    p.mul_(1.0 - lr * wd)
                    p.add_(update.to(p.dtype), alpha=-lr * scale)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                    state["step"] += 1
                    m, v = state["m"], state["v"]
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.95).addcmul_(g, g, value=0.05)
                    m_hat = m / (1.0 - 0.9 ** state["step"])
                    v_hat = v / (1.0 - 0.95 ** state["step"])
                    p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-lr)
        return None


def encode_examples(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> list[tuple[list[int], int]]:
    """Tokenize chat records into `(full_ids, prompt_len)` for assistant-only `logits_to_keep` loss."""
    encoded: list[tuple[list[int], int]] = []
    skipped = 0
    for rec in records:
        msgs = rec["messages"]
        prompt_msgs = msgs[:-1]
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        if len(full_ids) > max_seq_len or len(prompt_ids) >= len(full_ids):
            skipped += 1
            continue
        encoded.append((full_ids, len(prompt_ids)))
    print(f"Encoded {len(encoded)} examples (skipped {skipped} > {max_seq_len} tokens)", flush=True)
    return encoded


def _assistant_only_loss(
    model: nn.Module,
    full_ids: list[int],
    prompt_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Compute cross-entropy ONLY on assistant tokens using `logits_to_keep` (cuts lm_head VRAM ~10-15x)."""
    x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor(full_ids[prompt_len:], dtype=torch.long, device=device)
    n_comp = targets.numel()
    # We need logits for positions [prompt_len - 1 .. len(full_ids) - 2], i.e. the last n_comp positions of x
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=x, logits_to_keep=n_comp)
        logits = out.logits[0]  # [n_comp, vocab]
        loss = torch.nn.functional.cross_entropy(logits.float(), targets)
    return loss, n_comp


def evaluate_val_loss(
    model: nn.Module,
    val_data: list[tuple[list[int], int]],
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for full_ids, p_len in val_data:
            loss, n_tok = _assistant_only_loss(model, full_ids, p_len, device)
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
    model.train()
    return total_loss / max(1, total_tokens)


def export_to_gguf(
    merged_dir: Path,
    gguf_out_dir: Path,
    slug: str,
    quants: list[str],
) -> dict[str, str]:
    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_out_dir / f"{slug}-f16.gguf"
    conv_script = ROOT / "tools" / "llama.cpp" / "convert_hf_to_gguf.py"
    print(f"Converting {merged_dir} -> {f16_path} ...", flush=True)
    subprocess.run(
        [sys.executable, str(conv_script), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    outputs: dict[str, str] = {"f16": str(f16_path)}
    for q in quants:
        q_path = gguf_out_dir / f"{slug}-{q.lower()}.gguf"
        print(f"Quantizing -> {q_path} ({q}) ...", flush=True)
        subprocess.run(["llama-quantize", str(f16_path), str(q_path), q], check=True)
        outputs[q] = str(q_path)
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--mode", choices=("qlora", "full-muon", "full-adamw"), default="qlora")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quants", default="Q4_K_M", help="Comma-separated llama-quantize types")
    ap.add_argument("--save-steps", default="", help="Comma-separated intermediate opt steps to save adapters (e.g. 50,100)")
    ap.add_argument("--expected-base-fingerprint", default="", help="Optional required backbone SHA-256 prefix/hash checked BEFORE training")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()
    save_steps = {int(s.strip()) for s in args.save_steps.split(",") if s.strip()}

    base_fp: dict[str, Any] | None = None
    if Path(args.base_model).is_dir():
        base_fp = compute_dir_backbone_fingerprint(args.base_model)
        verify_expected_base_fingerprint(base_fp, args.expected_base_fingerprint, context="train_sft")
        print(f"[fingerprint] Base backbone sha256={base_fp['backbone_sha256']} ({args.base_model})", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    records = [json.loads(ln) for ln in Path(args.dataset).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(records)
    val_n = max(32, min(100, len(records) // 20))
    val_records = records[:val_n]
    train_records = records[val_n:]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data = encode_examples(train_records, tokenizer, args.max_seq_len)
    val_data = encode_examples(val_records, tokenizer, args.max_seq_len)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    if args.mode == "qlora":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.01,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        if base_fp is None:
            base_fp = compute_torch_backbone_fingerprint(model, source_label=args.base_model)
            verify_expected_base_fingerprint(base_fp, args.expected_base_fingerprint, context="train_sft")
            print(f"[fingerprint] Base backbone sha256={base_fp['backbone_sha256']} ({args.base_model})", flush=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if args.mode == "full-muon":
            muon_p, adam_p = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                    muon_p.append(p)
                else:
                    adam_p.append(p)
            opt = MuonWithAuxAdam(muon_p, adam_p, lr=args.lr, adam_lr=args.lr * 0.25)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_micro = int(len(train_data) * args.epochs)
    total_opt_steps = max(1, total_micro // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    init_val = evaluate_val_loss(model, val_data, device)
    print(
        f"Starting {args.mode} on {args.base_model}: train={len(train_data)} val={len(val_data)} "
        f"opt_steps={total_opt_steps} grad_accum={args.grad_accum} init_val_loss={init_val:.4f}",
        flush=True,
    )

    model.train()
    opt.zero_grad(set_to_none=True)
    opt_step = 0
    micro = 0
    running_loss = 0.0
    running_count = 0
    warmup_steps = max(5, total_opt_steps // 10)
    history: list[dict[str, float]] = [{"step": 0, "val_loss": round(init_val, 4)}]

    epoch = 0
    while opt_step < total_opt_steps:
        epoch += 1
        order = list(range(len(train_data)))
        rng.shuffle(order)
        for idx in order:
            if opt_step >= total_opt_steps:
                break
            full_ids, p_len = train_data[idx]
            raw_loss, _ = _assistant_only_loss(model, full_ids, p_len, device)
            loss = raw_loss / args.grad_accum
            loss.backward()
            running_loss += float(raw_loss.item())
            running_count += 1
            micro += 1

            if micro % args.grad_accum == 0:
                opt_step += 1
                # Cosine schedule with linear warmup
                if opt_step <= warmup_steps:
                    lr_mult = opt_step / warmup_steps
                else:
                    prog = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    base_lr = args.lr if pg.get("use_muon", True) else args.lr * 0.25
                    pg["lr"] = base_lr * lr_mult

                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)

                if opt_step % 25 == 0 or opt_step == total_opt_steps:
                    avg_tr = running_loss / max(1, running_count)
                    running_loss = 0.0
                    running_count = 0
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    elapsed_s = time.perf_counter() - t0
                    if opt_step % 50 == 0 or opt_step == total_opt_steps:
                        vl = evaluate_val_loss(model, val_data, device)
                        history.append({"step": opt_step, "train_loss": round(avg_tr, 4), "val_loss": round(vl, 4)})
                        print(
                            f"  step {opt_step:4d}/{total_opt_steps} | train={avg_tr:.4f} | val={vl:.4f} "
                            f"| peak_vram={peak_gb:.2f} GiB | elapsed={elapsed_s:.1f}s",
                            flush=True,
                        )
                    else:
                        print(
                            f"  step {opt_step:4d}/{total_opt_steps} | train={avg_tr:.4f} "
                            f"| peak_vram={peak_gb:.2f} GiB | elapsed={elapsed_s:.1f}s",
                            flush=True,
                        )
                if opt_step in save_steps and opt_step < total_opt_steps:
                    ckpt_dir = out_dir / f"adapter_step{opt_step}"
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    if base_fp is not None:
                        write_adapter_base_fingerprint(ckpt_dir, base_fp)
                    print(f"  [saved intermediate checkpoint -> {ckpt_dir}]", flush=True)

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    train_elapsed_s = round(time.perf_counter() - t0, 2)

    merged_dir = out_dir / "merged_hf"
    if args.mode == "qlora":
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        if base_fp is not None:
            write_adapter_base_fingerprint(adapter_dir, base_fp)
        del model
        del opt
        torch.cuda.empty_cache()

        print("Merging LoRA adapter into BF16 weights on CPU ...", flush=True)
        from peft import PeftModel
        base_cpu = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.bfloat16, device_map="cpu"
        )
        if base_fp is not None:
            verify_adapter_base_fingerprint(base_cpu, adapter_dir)
        merged = PeftModel.from_pretrained(base_cpu, str(adapter_dir)).merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        del merged
        del base_cpu
    else:
        model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        del model
        del opt
        torch.cuda.empty_cache()

    ggufs: dict[str, str] = {}
    if not args.skip_export:
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        ggufs = export_to_gguf(merged_dir, out_dir / "gguf", args.slug, quants)

    summary = {
        "base_model": args.base_model,
        "base_weight_fingerprint": base_fp["backbone_sha256"] if base_fp else None,
        "dataset": args.dataset,
        "mode": args.mode,
        "lora_r": args.lora_r if args.mode == "qlora" else None,
        "lr": args.lr,
        "opt_steps": opt_step,
        "seed": args.seed,
        "peak_vram_gib": peak_vram_gib,
        "train_elapsed_s": train_elapsed_s,
        "history": history,
        "ggufs": ggufs,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nTRAIN DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
