#!/usr/bin/env python3
"""High-throughput batched BF16 SFT trainer for Colab RTX PRO 6000 (96 GB) / A100 / L4.

Supports:
- Full-weight BF16 with Muon (Newton-Schulz orthogonalized momentum for 2D matrices + AdamW aux)
  (RESEARCH.md §6.6)
- Full-weight BF16 with AdamW
- BF16 LoRA (zero 4-bit quantization noise)
- Length-bucketed padded mini-batches with assistant-only cross-entropy masking
- Optional multi-step checkpoint export + COMPACT vocab pruning + GGUF conversion/quantization
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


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
        lr: float = 5e-4,
        adam_lr: float = 1e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, adam_lr=adam_lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(
            [
                {"params": muon_params, "use_muon": True, "lr": lr, "base_lr": lr},
                {"params": adam_params, "use_muon": False, "lr": adam_lr, "base_lr": adam_lr},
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
                    # RMS-matched scaling per Liu et al. (2025): 0.2 * sqrt(max(A, B))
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
    *,
    no_think: bool = False,
) -> list[tuple[list[int], int]]:
    encoded: list[tuple[list[int], int]] = []
    skipped = 0
    extra_kw: dict[str, Any] = {"enable_thinking": False} if no_think else {}
    for rec in records:
        msgs = rec["messages"]
        prompt_msgs = msgs[:-1]
        try:
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, **extra_kw
            )
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, **extra_kw
            )
        except TypeError:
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
    print(f"Encoded {len(encoded)} examples (skipped {skipped} > {max_seq_len})", flush=True)
    return encoded


def collate_batch(
    batch: list[tuple[list[int], int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    # Pad to multiple of 8 for Tensor Core alignment
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, p_len) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :n] = 1
        labels[i, p_len:n] = torch.tensor(ids[p_len:], dtype=torch.long)
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def batch_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=input_ids, attention_mask=attn_mask)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid = (shift_labels != -100)
        n_tok = int(valid.sum().item())
        loss = F.cross_entropy(
            shift_logits[valid].float(),
            shift_labels[valid],
            reduction="mean",
        )
    return loss, n_tok


@torch.no_grad()
def eval_val(
    model: nn.Module,
    val_data: list[tuple[list[int], int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, len(val_data), batch_size):
        inp, mask, lab = collate_batch(val_data[i : i + batch_size], pad_id, device)
        loss, n_tok = batch_loss(model, inp, mask, lab)
        tot_loss += float(loss.item()) * n_tok
        tot_tok += n_tok
    model.train()
    return tot_loss / max(1, tot_tok)


def export_gguf(
    hf_dir: Path,
    gguf_dir: Path,
    slug: str,
    quants: list[str],
    quantize_bin: str = "llama-quantize",
    force_pre_tokenizer: str | None = None,
) -> dict[str, str]:
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_dir / f"{slug}-f16.gguf"
    conv_script = ROOT / "scripts" / "convert_to_gguf.py"
    if not conv_script.is_file():
        conv_script = ROOT / "tools" / "llama.cpp" / "convert_hf_to_gguf.py"
    print(f"Converting {hf_dir} -> {f16_path} ...", flush=True)
    cmd = [sys.executable, str(conv_script)]
    if force_pre_tokenizer and conv_script.name == "convert_to_gguf.py":
        cmd.extend(["--force-pre-tokenizer", force_pre_tokenizer])
    cmd.extend([str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"])
    subprocess.run(cmd, check=True)
    out: dict[str, str] = {"f16": str(f16_path)}
    for q in quants:
        qp = gguf_dir / f"{slug}-{q.lower()}.gguf"
        print(f"Quantizing -> {qp} ({q}) ...", flush=True)
        subprocess.run([quantize_bin, str(f16_path), str(qp), q], check=True)
        out[q] = str(qp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--mode", choices=("full-muon", "full-adamw", "lora-bf16"), default="full-muon")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--adam-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--no-think", action="store_true", help="Pass enable_thinking=False to chat template (for Qwen3)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--quantize-bin", default="llama-quantize")
    ap.add_argument("--prune-vocab", type=int, default=0, help="If >0, also prune vocab via COMPACT and export pruned GGUF")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--keep-f16", action="store_true", help="Keep f16 gguf after quantizing")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    records = [json.loads(ln) for ln in Path(args.dataset).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(records)
    val_n = max(64, min(160, len(records) // 25))
    val_records = records[:val_n]
    train_records = records[val_n:]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    train_data = encode_examples(train_records, tokenizer, args.max_seq_len, no_think=args.no_think)
    val_data = encode_examples(val_records, tokenizer, args.max_seq_len, no_think=args.no_think)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    if args.mode == "lora-bf16":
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
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    elif args.mode == "full-muon":
        muon_p, adam_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                muon_p.append(p)
            else:
                adam_p.append(p)
        print(f"Muon 2D tensors: {len(muon_p)} | Aux Adam tensors: {len(adam_p)}", flush=True)
        opt = MuonWithAuxAdam(
            muon_p, adam_p, lr=args.lr, adam_lr=args.adam_lr, weight_decay=args.weight_decay
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    eff_batch = args.micro_batch * args.grad_accum
    steps_per_epoch = max(1, len(train_data) // eff_batch)
    total_opt_steps = max(1, int(round(steps_per_epoch * args.epochs)))
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    init_val = eval_val(model, val_data, pad_id, device, batch_size=args.micro_batch)
    print(
        f"Starting {args.mode} on {args.base_model} | train={len(train_data)} val={len(val_data)} "
        f"eff_batch={eff_batch} opt_steps={total_opt_steps} lr={args.lr} init_val={init_val:.4f}",
        flush=True,
    )

    model.train()
    opt.zero_grad(set_to_none=True)
    opt_step = 0
    micro_in_accum = 0
    running_loss = 0.0
    running_n = 0
    warmup_steps = max(5, total_opt_steps // 10)
    history: list[dict[str, float]] = [{"step": 0, "val_loss": round(init_val, 4)}]

    while opt_step < total_opt_steps:
        # Length-bucketed shuffle: sort into chunks of 32*micro_batch, shuffle within chunk, shuffle batches
        order = list(range(len(train_data)))
        rng.shuffle(order)
        batches: list[list[tuple[list[int], int]]] = []
        pool_sz = args.micro_batch * 16
        for start in range(0, len(order), pool_sz):
            chunk = [train_data[i] for i in order[start : start + pool_sz]]
            chunk.sort(key=lambda x: len(x[0]))
            for j in range(0, len(chunk), args.micro_batch):
                b = chunk[j : j + args.micro_batch]
                if b:
                    batches.append(b)
        rng.shuffle(batches)

        for b in batches:
            if opt_step >= total_opt_steps:
                break
            inp, mask, lab = collate_batch(b, pad_id, device)
            raw_loss, _ = batch_loss(model, inp, mask, lab)
            (raw_loss / args.grad_accum).backward()
            running_loss += float(raw_loss.item())
            running_n += 1
            micro_in_accum += 1

            if micro_in_accum >= args.grad_accum:
                micro_in_accum = 0
                opt_step += 1
                if opt_step <= warmup_steps:
                    lr_mult = opt_step / warmup_steps
                else:
                    prog = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    base_lr = pg.get("base_lr", args.lr)
                    pg["lr"] = base_lr * lr_mult

                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)

                if opt_step % 25 == 0 or opt_step == total_opt_steps:
                    avg_tr = running_loss / max(1, running_n)
                    running_loss = 0.0
                    running_n = 0
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    elapsed_s = time.perf_counter() - t0
                    if opt_step % 50 == 0 or opt_step == total_opt_steps:
                        vl = eval_val(model, val_data, pad_id, device, batch_size=args.micro_batch)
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

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    train_elapsed_s = round(time.perf_counter() - t0, 2)

    merged_dir = out_dir / "merged_hf"
    if args.mode == "lora-bf16":
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        del merged
    else:
        model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
    del model
    del opt
    torch.cuda.empty_cache()

    ggufs: dict[str, str] = {}
    if not args.skip_export:
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        if args.prune_vocab > 0:
            pruned_dir = out_dir / f"pruned_v{args.prune_vocab}_hf"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "prune_vocab.py"),
                    "--src", str(merged_dir),
                    "--dst", str(pruned_dir),
                    "--target-vocab", str(args.prune_vocab),
                    "--corpus", str(args.dataset),
                ],
                check=True,
            )
            ggufs = export_gguf(
                pruned_dir,
                out_dir / "gguf",
                f"{args.slug}-v{args.prune_vocab // 1024}k",
                quants,
                quantize_bin=args.quantize_bin,
                force_pre_tokenizer="qwen2",
            )
        else:
            ggufs = export_gguf(merged_dir, out_dir / "gguf", args.slug, quants, quantize_bin=args.quantize_bin)
        if not args.keep_f16 and "f16" in ggufs and Path(ggufs["f16"]).is_file():
            Path(ggufs["f16"]).unlink()
            del ggufs["f16"]

    summary = {
        "base_model": args.base_model,
        "dataset": args.dataset,
        "mode": args.mode,
        "lr": args.lr,
        "adam_lr": args.adam_lr if args.mode == "full-muon" else None,
        "eff_batch": eff_batch,
        "opt_steps": opt_step,
        "seed": args.seed,
        "peak_vram_gib": peak_vram_gib,
        "train_elapsed_s": train_elapsed_s,
        "history": history,
        "ggufs": ggufs,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nTRAIN FAST DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
