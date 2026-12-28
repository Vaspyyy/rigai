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
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
try:
    from rigai.weight_fingerprint import (  # noqa: E402
        compute_dir_backbone_fingerprint,
        compute_torch_backbone_fingerprint,
        verify_adapter_base_fingerprint,
        verify_expected_base_fingerprint,
        write_adapter_base_fingerprint,
    )
except ImportError:
    import hashlib
    import re

    def compute_torch_backbone_fingerprint(model: Any, *, source_label: str = "in_memory_torch") -> dict[str, Any]:
        sd = model.state_dict()
        clean_map: dict[str, str] = {}
        layer_ids: set[int] = set()
        for k in sd.keys():
            if ".lora_" in k or ".modules_to_save." in k:
                continue
            ck = re.sub(r"^base_model\.model\.", "", k)
            ck = re.sub(r"\.base_layer\.weight$", ".weight", ck)
            clean_map[ck] = k
            m = re.match(r"^model\.layers\.(\d+)\.", ck)
            if m:
                layer_ids.add(int(m.group(1)))
        lo, hi = min(layer_ids), max(layer_ids)
        mid = (lo + hi) // 2
        probe_keys = [
            c for c in (
                f"model.layers.{lo}.self_attn.q_proj.weight",
                f"model.layers.{mid}.mlp.down_proj.weight",
                f"model.layers.{hi}.self_attn.o_proj.weight",
            ) if c in clean_map
        ]
        h_all = hashlib.sha256()
        digests: dict[str, Any] = {}
        for ck in probe_keys:
            t_bf16 = sd[clean_map[ck]].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            raw = t_bf16.view(torch.uint16).numpy().tobytes()
            shape = list(t_bf16.shape)
            digests[ck] = {"sha256": hashlib.sha256(raw).hexdigest(), "shape": shape, "source_dtype": "torch.bfloat16"}
            h_all.update(ck.encode("utf-8"))
            h_all.update(json.dumps(shape).encode("utf-8"))
            h_all.update(raw)
        return {"version": 1, "backbone_sha256": h_all.hexdigest(), "probe_tensors": digests, "source": source_label}

    def compute_dir_backbone_fingerprint(model_dir: Path | str) -> dict[str, Any]:
        raise RuntimeError("Install rigai or load BF16 model in-memory for standalone fingerprinting")

    def verify_expected_base_fingerprint(actual: dict[str, Any], expected_sha256: str, *, context: str = "training") -> None:
        exp = expected_sha256.strip().lower()
        if exp and not str(actual["backbone_sha256"]).lower().startswith(exp):
            raise ValueError(f"[{context}] BASE WEIGHT FINGERPRINT MISMATCH: expected={exp} actual={actual['backbone_sha256']}")

    def write_adapter_base_fingerprint(adapter_dir: Path | str, fingerprint: dict[str, Any]) -> Path:
        p = Path(adapter_dir) / "base_weight_fingerprint.json"
        p.write_text(json.dumps(fingerprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    def verify_adapter_base_fingerprint(base_model_or_dir: Any, adapter_dir: Path | str, *, allow_missing: bool = False) -> dict[str, Any]:
        fp_path = Path(adapter_dir) / "base_weight_fingerprint.json"
        actual = compute_torch_backbone_fingerprint(base_model_or_dir)
        if not fp_path.is_file():
            if allow_missing:
                return {"status": "missing_allowed", "actual_sha256": actual["backbone_sha256"]}
            raise ValueError(f"Missing {fp_path}")
        rec = json.loads(fp_path.read_text(encoding="utf-8"))
        if str(rec.get("backbone_sha256", "")).lower() != str(actual["backbone_sha256"]).lower():
            raise ValueError(f"OFF-MANIFOLD MERGE BLOCKED: recorded={rec.get('backbone_sha256')} actual={actual['backbone_sha256']}")
        return {"status": "verified", "backbone_sha256": actual["backbone_sha256"]}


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
    full_texts: list[str] = []
    prompt_texts: list[str] = []
    use_extra = bool(extra_kw)
    for rec in records:
        msgs = rec["messages"]
        prompt_msgs = msgs[:-1]
        if use_extra:
            try:
                ft = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **extra_kw)
                pt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, **extra_kw)
            except TypeError:
                use_extra = False
                ft = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                pt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        else:
            ft = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            pt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_texts.append(ft)
        prompt_texts.append(pt)
    # Batch Rust tokenization in chunks of 2048 (~30x faster than per-record Python calls!)
    for i in range(0, len(full_texts), 2048):
        f_batch = tokenizer(full_texts[i : i + 2048], add_special_tokens=False)["input_ids"]
        p_batch = tokenizer(prompt_texts[i : i + 2048], add_special_tokens=False)["input_ids"]
        for f_ids, p_ids in zip(f_batch, p_batch):
            if len(f_ids) > max_seq_len or len(p_ids) >= len(f_ids):
                skipped += 1
                continue
            encoded.append((f_ids, len(p_ids)))
    print(f"Encoded {len(encoded)} examples (skipped {skipped} > {max_seq_len})", flush=True)
    return encoded


def collate_batch(
    batch: list[tuple[list[int], int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    bsz = len(batch)
    raw_max = max(len(ids) for ids, _ in batch)
    raw_min = min(len(ids) for ids, _ in batch)
    # Zero padding -> attention_mask=None enables pure FlashAttention2 (is_causal=True, no 4D mask!)
    has_pad = (raw_min < raw_max)
    max_len = ((raw_max + 7) // 8) * 8 if has_pad else raw_max
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long) if has_pad else None
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    min_p_len = max_len
    for i, (ids, p_len) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        if attn_mask is not None:
            attn_mask[i, :n] = 1
        labels[i, p_len:n] = torch.tensor(ids[p_len:], dtype=torch.long)
        if p_len < min_p_len:
            min_p_len = p_len
    first_col = max(0, min_p_len - 1)
    return (
        input_ids.to(device, non_blocking=True),
        attn_mask.to(device, non_blocking=True) if attn_mask is not None else None,
        labels.to(device, non_blocking=True),
        first_col,
    )


def batch_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor | None,
    labels: torch.Tensor,
    first_col: int = 0,
    amp_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, int]:
    shift_labels = labels[:, 1:]
    seq_len = input_ids.shape[1]
    keep = max(2, seq_len - first_col)
    sub_labels = shift_labels[:, first_col:].contiguous()
    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        kw = {"input_ids": input_ids, "logits_to_keep": keep}
        if attn_mask is not None:
            kw["attention_mask"] = attn_mask
        out = model(**kw)
        shift_logits = out.logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            sub_labels.view(-1),
            ignore_index=-100,
            reduction="mean",
        )
    n_tok = int((sub_labels != -100).sum().item()) if not model.training else 1
    return loss, n_tok


@torch.no_grad()
def eval_val(
    model: nn.Module,
    val_data: list[tuple[list[int], int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
    rigtrain: bool = False,
) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, len(val_data), batch_size):
        batch = val_data[i : i + batch_size]
        if rigtrain:
            from rigai.rigtrain.loss import sft_batch
            loss, n_tok = sft_batch(model, batch, pad_id)
        else:
            inp, mask, lab, fc = collate_batch(batch, pad_id, device)
            loss, n_tok = batch_loss(model, inp, mask, lab, fc)
        tot_loss += loss.double() * n_tok
        tot_tok += n_tok
    model.train()
    return float(tot_loss) / max(1, tot_tok)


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
    ap.add_argument("--val-dataset", default="", help="Optional separate family-disjoint validation JSONL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--mode", choices=("full-muon", "full-adamw", "lora-bf16", "qlora-4bit"), default="full-muon")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--modules-to-save", default="", help="Comma-separated modules_to_save for LoRA (e.g. embed_tokens,lm_head for Track B wire-vocab)")
    ap.add_argument("--embed-lr", type=float, default=0.0, help="Optional separate LR for modules_to_save (embed_tokens/lm_head); 0 uses --lr")
    ap.add_argument("--init-adapter", default="", help="Optional existing LoRA adapter dir to merge into base before training")
    ap.add_argument(
        "--resume-adapter",
        default="",
        help="Optional existing LoRA adapter dir to resume training directly on top of base WITHOUT merging (preserves single-delta base fingerprint)",
    )
    ap.add_argument("--adapter-only", action="store_true", help="In LoRA/QLoRA mode, save adapter checkpoints only and skip merged_hf/GGUF export")
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0, help="Optional intermediate LoRA adapter snapshot interval")
    ap.add_argument("--sample-limit", type=int, default=0, help="Optional cap on training records after shuffle")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--adam-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--no-think", action="store_true", help="Pass enable_thinking=False to chat template (for Qwen3)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--rigtrain", action="store_true", help="Stream completion-only CE for dense Qwen2 LoRA")
    ap.add_argument("--fp16-base", action="store_true", help="Load FP16 instead of BF16 on a T4 (LoRA only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle-seed", type=int, default=0, help="Optional separate batch shuffle seed so resumed runs keep identical val split")
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--quantize-bin", default="llama-quantize")
    ap.add_argument("--prune-vocab", type=int, default=0, help="If >0, also prune vocab via COMPACT and export pruned GGUF")
    ap.add_argument("--force-pre-tokenizer", default="", help="Optional --force-pre-tokenizer passed to convert_to_gguf.py (e.g. qwen2 for pre-pruned wire-vocab bases)")
    ap.add_argument("--expected-base-fingerprint", default="", help="Optional required backbone SHA-256 prefix/hash checked BEFORE training")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--keep-f16", action="store_true", help="Keep f16 gguf after quantizing")
    args = ap.parse_args()
    if (args.rigtrain or args.fp16_base) and args.mode != "lora-bf16":
        ap.error("RigTrain and --fp16-base require --mode lora-bf16")
    if args.fp16_base and torch.cuda.get_device_capability()[0] >= 8:
        ap.error("--fp16-base is only for pre-Ampere devices")
    if args.rigtrain:
        from rigai.rigtrain.loss import sft_batch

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
    if args.val_dataset:
        val_records = [json.loads(ln) for ln in Path(args.val_dataset).read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_records = records
    else:
        val_n = max(48, min(64, len(records) // 25))
        val_records = records[:val_n]
        train_records = records[val_n:]
    if args.shuffle_seed:
        rng = random.Random(args.shuffle_seed)
    if args.sample_limit > 0 and len(train_records) > args.sample_limit:
        train_records = train_records[: args.sample_limit]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    train_data = encode_examples(train_records, tokenizer, args.max_seq_len, no_think=args.no_think)
    val_data = encode_examples(val_records, tokenizer, args.max_seq_len, no_think=args.no_think)
    if not train_data or not val_data:
        raise ValueError("Both training and validation need examples after length filtering")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    base_fp: dict[str, Any] | None = None

    if args.mode == "qlora-4bit":
        if Path(args.base_model).is_dir():
            base_fp = compute_dir_backbone_fingerprint(args.base_model)
            verify_expected_base_fingerprint(base_fp, args.expected_base_fingerprint, context="train_sft_fast:qlora")
            print(f"[fingerprint] Base backbone sha256={base_fp['backbone_sha256']} ({args.base_model})", flush=True)
        import bitsandbytes as bnb

        compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        print(f"[qlora-4bit] compute_dtype={compute_dtype}", flush=True)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb_cfg,
            dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        model.config.use_cache = False
        # Avoid prepare_model_for_kbit_training() upcasting frozen embed_tokens/lm_head to FP32 (~700 MiB wasted!).
        for p in model.parameters():
            p.requires_grad = False
        if args.grad_ckpt:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.init_adapter and args.resume_adapter:
            raise ValueError("Pass only one of --init-adapter or --resume-adapter")
        resume_src = args.resume_adapter or args.init_adapter
        if resume_src:
            if base_fp is not None:
                fp_file = Path(resume_src) / "base_weight_fingerprint.json"
                if fp_file.is_file():
                    rec = json.loads(fp_file.read_text(encoding="utf-8"))
                    if str(rec.get("backbone_sha256", "")).lower() != str(base_fp["backbone_sha256"]).lower():
                        raise ValueError(
                            f"OFF-MANIFOLD RESUME BLOCKED: adapter={rec.get('backbone_sha256')} base={base_fp['backbone_sha256']}"
                        )
            print(f"Resuming QLoRA adapter {resume_src} as trainable...", flush=True)
            model = PeftModel.from_pretrained(model, resume_src, is_trainable=True)
        else:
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
        opt = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=torch.float16 if args.fp16_base else torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        if args.init_adapter and args.resume_adapter:
            raise ValueError("Pass only one of --init-adapter or --resume-adapter")
        if args.init_adapter:
            print(f"Merging init adapter {args.init_adapter} into base before training...", flush=True)
            model = PeftModel.from_pretrained(model, args.init_adapter).merge_and_unload()
        base_fp = compute_torch_backbone_fingerprint(
            model, source_label=f"{args.base_model}{('+' + args.init_adapter) if args.init_adapter else ''}"
        )
        verify_expected_base_fingerprint(base_fp, args.expected_base_fingerprint, context="train_sft_fast")
        print(f"[fingerprint] Base backbone sha256={base_fp['backbone_sha256']}", flush=True)
        model.config.use_cache = False
        if args.grad_ckpt:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if args.mode == "lora-bf16":
            mts = [m.strip() for m in args.modules_to_save.split(",") if m.strip()]
            tied = bool(getattr(model.config, "tie_word_embeddings", False))
            if tied and "embed_tokens" in mts and "lm_head" in mts:
                # On tied-embedding models (e.g. Qwen2.5-1.5B), keep lm_head tied cleanly to embed_tokens
                # by saving embed_tokens and re-tying lm_head after merge_and_unload!
                mts = [m for m in mts if m != "lm_head"]
                print("[lora-bf16] Model has tie_word_embeddings=True: using modules_to_save=['embed_tokens'] and re-tying lm_head after merge", flush=True)
            if args.resume_adapter:
                verify_adapter_base_fingerprint(model, args.resume_adapter)
                print(
                    f"[lora-bf16] Resuming adapter {args.resume_adapter} directly on top of base "
                    f"(no merge; single-delta sha256={base_fp['backbone_sha256'][:12]})...",
                    flush=True,
                )
                model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
            else:
                lora_cfg = LoraConfig(
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    modules_to_save=mts or None,
                )
                model = get_peft_model(model, lora_cfg)
                if tied and "embed_tokens" in mts:
                    # Tie lm_head weight directly to the trainable modules_to_save embed_tokens weight during forward/backward!
                    emb_w = model.base_model.model.model.embed_tokens.modules_to_save["default"].weight
                    model.base_model.model.lm_head.weight = emb_w
            model.print_trainable_parameters()
            if mts and args.embed_lr > 0:
                emb_params = []
                lora_params = []
                for n, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if "modules_to_save" in n or "embed_tokens" in n or "lm_head" in n:
                        emb_params.append(p)
                    else:
                        lora_params.append(p)
                print(f"[lora-bf16] Param groups: lora={len(lora_params)} (lr={args.lr}) | embed={len(emb_params)} (lr={args.embed_lr})", flush=True)
                opt = torch.optim.AdamW(
                    [
                        {"params": lora_params, "lr": args.lr, "base_lr": args.lr},
                        {"params": emb_params, "lr": args.embed_lr, "base_lr": args.embed_lr},
                    ],
                    weight_decay=args.weight_decay,
                    fused=True,
                )
            else:
                opt = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    fused=True,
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

    init_val = eval_val(model, val_data, pad_id, device, batch_size=args.micro_batch, rigtrain=args.rigtrain)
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
    train_examples = supervised_tokens = 0
    warmup_steps = max(5, total_opt_steps // 10)
    history: list[dict[str, float]] = [{"step": 0, "val_loss": round(init_val, 4)}]
    best_val_loss = init_val
    best_val_step = 0
    if args.resume_adapter and args.mode in ("lora-bf16", "qlora-4bit"):
        best_dir = out_dir / "adapter_best"
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        if base_fp is not None:
            write_adapter_base_fingerprint(best_dir, base_fp)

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
            if args.rigtrain:
                raw_loss, _ = sft_batch(model, b, pad_id, accumulation=args.grad_accum)
                running_loss += raw_loss.double()
            else:
                inp, mask, lab, fc = collate_batch(b, pad_id, device)
                raw_loss, _ = batch_loss(model, inp, mask, lab, fc)
                (raw_loss / args.grad_accum).backward()
                running_loss += float(raw_loss.detach().item())
            running_n += 1
            train_examples += len(b)
            supervised_tokens += sum(len(ids) - p for ids, p in b)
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
                    [p for p in model.parameters() if p.requires_grad], 1.0,
                    error_if_nonfinite=args.rigtrain or args.fp16_base,
                )
                opt.step()
                opt.zero_grad(set_to_none=True)

                is_snap = (
                    args.save_every > 0
                    and opt_step % args.save_every == 0
                    and opt_step < total_opt_steps
                    and args.mode in ("lora-bf16", "qlora-4bit")
                )
                if is_snap:
                    snap_dir = out_dir / f"adapter_step{opt_step}"
                    model.save_pretrained(snap_dir)
                    tokenizer.save_pretrained(snap_dir)
                    if base_fp is not None:
                        write_adapter_base_fingerprint(snap_dir, base_fp)
                    print(f"  [SNAP] Saved intermediate adapter -> {snap_dir}", flush=True)

                if is_snap or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    avg_tr = float(running_loss) / max(1, running_n)
                    running_loss = 0.0
                    running_n = 0
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    elapsed_s = time.perf_counter() - t0
                    if is_snap or opt_step % 100 == 0 or opt_step == total_opt_steps:
                        vl = eval_val(model, val_data, pad_id, device, batch_size=args.micro_batch, rigtrain=args.rigtrain)
                        history.append({"step": opt_step, "train_loss": round(avg_tr, 4), "val_loss": round(vl, 4)})
                        best_tag = ""
                        if vl < best_val_loss and args.mode in ("lora-bf16", "qlora-4bit"):
                            best_val_loss = vl
                            best_val_step = opt_step
                            best_dir = out_dir / "adapter_best"
                            model.save_pretrained(best_dir)
                            tokenizer.save_pretrained(best_dir)
                            if base_fp is not None:
                                write_adapter_base_fingerprint(best_dir, base_fp)
                            best_tag = " *BEST*"
                        print(
                            f"  step {opt_step:4d}/{total_opt_steps} | train={avg_tr:.4f} | val={vl:.4f}{best_tag} "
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
    if args.mode == "qlora-4bit":
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        if base_fp is not None:
            write_adapter_base_fingerprint(adapter_dir, base_fp)
        del model
        del opt
        torch.cuda.empty_cache()
        if not args.adapter_only:
            print(f"Merging QLoRA adapter into clean CPU BF16 {args.base_model} ...", flush=True)
            cpu_base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")
            if base_fp is not None:
                verify_adapter_base_fingerprint(cpu_base, adapter_dir)
            merged = PeftModel.from_pretrained(cpu_base, adapter_dir).merge_and_unload()
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)
            del merged
            del cpu_base
    elif args.mode == "lora-bf16":
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        if base_fp is not None:
            write_adapter_base_fingerprint(adapter_dir, base_fp)
        if not args.adapter_only:
            tied_merge = bool(getattr(model.config, "tie_word_embeddings", False))
            merged = model.merge_and_unload()
            if tied_merge:
                merged.lm_head.weight = merged.model.embed_tokens.weight
                merged.tie_weights()
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)
            del merged
        del model
        del opt
        torch.cuda.empty_cache()
    else:
        model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        del model
        del opt
        torch.cuda.empty_cache()

    ggufs: dict[str, str] = {}
    if not args.skip_export and not args.adapter_only:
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
            ggufs = export_gguf(
                merged_dir,
                out_dir / "gguf",
                args.slug,
                quants,
                quantize_bin=args.quantize_bin,
                force_pre_tokenizer=(args.force_pre_tokenizer or None),
            )
        if not args.keep_f16 and "f16" in ggufs and Path(ggufs["f16"]).is_file():
            Path(ggufs["f16"]).unlink()
            del ggufs["f16"]

    summary = {
        "base_model": args.base_model,
        "base_weight_fingerprint": base_fp["backbone_sha256"] if base_fp else None,
        "dataset": args.dataset,
        "mode": args.mode,
        "lr": args.lr,
        "adam_lr": args.adam_lr if args.mode == "full-muon" else None,
        "eff_batch": eff_batch,
        "opt_steps": opt_step,
        "train_examples": train_examples,
        "supervised_tokens": supervised_tokens,
        "val_examples": len(val_data),
        "best_val_step": best_val_step,
        "best_val_loss": round(best_val_loss, 4),
        "resume_adapter": args.resume_adapter or None,
        "seed": args.seed,
        "peak_vram_gib": peak_vram_gib,
        "train_elapsed_s": train_elapsed_s,
        "rigtrain": args.rigtrain,
        "fp16_base": args.fp16_base,
        "history": history,
        "ggufs": ggufs,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nTRAIN FAST DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
