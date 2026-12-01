#!/usr/bin/env python3
"""Local RTX 3070 (8 GB) RLVR trainer (Dr. GRPO + EGCA SSA-span credit + conciseness shaping).

Verifies every on-policy rollout against real `rigc --stack-guard` and an independent
native ELF execution oracle over strictly disjoint synthetic task families (0% eval overlap).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import (  # noqa: E402
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    inspect_map,
    run_sandboxed_binary,
    verify_map_scope,
)
from rigai.oracles import _WRITE_BUF_BLOCKS, _make_i64_table_driver  # noqa: E402
from rigai.rig_source import RigSourceError, replace_function_body  # noqa: E402
from rigai.rl_tasks_v2 import RLTaskV2, make_rl_pool_v2  # noqa: E402
from rigai.synth import SynthSpec, _build_file_text, _default_stub, _make_worker_context  # noqa: E402
from rigai.workers import build_worker_messages, parse_worker_text  # noqa: E402
from rigai.protocol import RepairFeedback, TokenUsage  # noqa: E402


@dataclass(frozen=True)
class RLTask:
    spec: SynthSpec
    test_cases: list[tuple[int, ...]]
    ref_fn: Callable[..., int]


def _make_rl_pool(seed: int = 1234, n: int = 240) -> list[RLTask]:
    """Build strictly disjoint executable synthetic RLVR tasks (zero overlap with dev/holdout)."""
    rng = random.Random(seed)
    tasks: list[RLTask] = []

    for idx in range(n):
        kind = idx % 12
        if kind == 0:
            w = rng.choice([7, 9, 10, 12, 20, 24, 32, 50, 64])
            spec = SynthSpec(
                "rl_grid2d", f"rl_grid_{idx}", [("%x", "i64"), ("%y", "i64")], "i64", ("pure",),
                f"Coordinates %x in 0..{w - 1}, %y >= 0. Store x contiguously in rows of width {w}: return %y * {w} + %x.",
                "", _default_stub("i64"),
            )
            cases = [(x, y) for x in (0, 1, w // 2, w - 1) for y in (0, 1, 3, 7)]
            tasks.append(RLTask(spec, cases, lambda x, y, _w=w: y * _w + x))
        elif kind == 1:
            a, b, c = rng.randint(2, 11), rng.randint(-9, 9), rng.randint(-25, 25)
            spec = SynthSpec(
                "rl_quad", f"rl_poly_{idx}", [("%x", "i64")], "i64", ("pure",),
                f"Evaluate {a} * %x * %x + ({b}) * %x + ({c}) in signed i64.",
                "", _default_stub("i64"),
            )
            cases = [(x,) for x in (-10, -3, -1, 0, 1, 2, 5, 12)]
            tasks.append(RLTask(spec, cases, lambda x, _a=a, _b=b, _c=c: _a * x * x + _b * x + _c))
        elif kind == 2:
            lo = rng.choice([2, 4, 8, 12, 16])
            bits = rng.choice([3, 4, 5, 8])
            mask = (1 << bits) - 1
            spec = SynthSpec(
                "rl_bitfield", f"rl_bf_{idx}", [("%x", "i64")], "i64", ("pure",),
                f"Extract the {bits}-bit unsigned field starting at bit {lo} of %x: (%x >> {lo}) & {mask} (logical `shr.i64`).",
                "", _default_stub("i64"),
            )
            cases = [(x,) for x in (0, -1, 0x12345678, 0xABCDEF01, 1 << lo, (mask << lo), 0x55555555)]
            tasks.append(RLTask(spec, cases, lambda x, _lo=lo, _m=mask: ((x & 0xFFFFFFFFFFFFFFFF) >> _lo) & _m))
        elif kind == 3:
            spec = SynthSpec(
                "rl_min3", f"rl_min3_{idx}", [("%a", "i64"), ("%b", "i64"), ("%c", "i64")], "i64", ("pure",),
                "Return the signed minimum of %a, %b, %c.",
                "", _default_stub("i64"),
            )
            cases = [(-5, 0, 5), (5, 0, -5), (0, -10, -2), (7, 7, 7), (-100, -50, -200), (10, 20, 30)]
            tasks.append(RLTask(spec, cases, lambda a, b, c: min(a, b, c)))
        elif kind == 4:
            spec = SynthSpec(
                "rl_signum", f"rl_sgn_{idx}", [("%x", "i64")], "i64", ("pure",),
                "Return -1:i64 if %x < 0, 1:i64 if %x > 0, and 0:i64 if %x == 0.",
                "", _default_stub("i64"),
            )
            cases = [(x,) for x in (-1000, -1, 0, 1, 42, 999999)]
            tasks.append(RLTask(spec, cases, lambda x: -1 if x < 0 else (1 if x > 0 else 0)))
        elif kind == 5:
            spec = SynthSpec(
                "rl_satsub_u64", f"rl_satsub_{idx}", [("%a", "i64"), ("%b", "i64")], "i64", ("pure",),
                "Unsigned saturating subtraction: return %a - %b if %a >u %b (unsigned `ugt.i64`), else 0:i64.",
                "", _default_stub("i64"),
            )
            cases = [(0, 0), (5, 3), (3, 5), (-1, 10), (10, -1), (-1, -2), (-2, -1)]
            mask = 0xFFFFFFFFFFFFFFFF
            tasks.append(RLTask(spec, cases, lambda a, b, _m=mask: ((a - b) if (a & _m) > (b & _m) else 0)))
        elif kind == 6:
            step = rng.choice([2, 3, 4])
            spec = SynthSpec(
                "rl_sum_step", f"rl_sumst_{idx}", [("%lo", "i64"), ("%hi", "i64")], "i64", ("pure",),
                f"Return the sum of values starting at %lo incrementing by {step} while <= %hi (0:i64 if %lo > %hi).",
                "", _default_stub("i64"),
            )
            cases = [(5, 4), (0, 0), (1, 10), (-4, 8), (2, 14), (3, 3)]
            tasks.append(RLTask(spec, cases, lambda lo, hi, _s=step: sum(range(lo, hi + 1, _s)) if lo <= hi else 0))
        elif kind == 7:
            spec = SynthSpec(
                "rl_fact", f"rl_fact_{idx}", [("%n", "i64")], "i64", ("pure",),
                "Compute %n! (product 1..%n). Return 1:i64 if %n <= 1.",
                "", _default_stub("i64"),
            )
            cases = [(-2,), (0,), (1,), (2,), (5,), (8,), (10,)]
            tasks.append(RLTask(spec, cases, lambda n: math.factorial(n) if n > 1 else 1))
        elif kind == 8:
            base = rng.choice([8, 10, 16])
            spec = SynthSpec(
                "rl_digsum", f"rl_digsum_{idx}", [("%n", "i64")], "i64", ("pure",),
                f"Return the sum of base-{base} digits of %n (return 0:i64 if %n <= 0).",
                "", _default_stub("i64"),
            )
            cases = [(-5,), (0,), (7,), (42,), (255,), (12345,), (99999,)]
            def _dsum(x: int, _b: int = base) -> int:
                if x <= 0:
                    return 0
                s = 0
                while x > 0:
                    s += x % _b
                    x //= _b
                return s
            tasks.append(RLTask(spec, cases, _dsum))
        elif kind == 9:
            spec = SynthSpec(
                "rl_hamming", f"rl_ham_{idx}", [("%a", "i64"), ("%b", "i64")], "i64", ("pure",),
                "Return the Hamming distance (number of differing bit positions) between %a and %b.",
                "", _default_stub("i64"),
            )
            cases = [(0, 0), (0, -1), (0x5555, 0xAAAA), (15, 7), (123456, 654321), (-1, -1)]
            tasks.append(RLTask(spec, cases, lambda a, b: ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()))
        elif kind == 10:
            t0, t1, t2 = rng.randint(-10, 0), rng.randint(5, 25), rng.randint(30, 80)
            spec = SynthSpec(
                "rl_flags", f"rl_flg_{idx}", [("%x", "i64")], "i64", ("pure",),
                f"Return a 3-bit mask from %x: bit 0 iff %x < {t0}, bit 1 iff %x >= {t1}, bit 2 iff %x == {t2}.",
                "", _default_stub("i64"),
            )
            cases = [(t0 - 1,), (t0,), (t1 - 1,), (t1,), (t2,), (t2 + 10,)]
            tasks.append(RLTask(spec, cases, lambda x, _t0=t0, _t1=t1, _t2=t2: (1 if x < _t0 else 0) | (2 if x >= _t1 else 0) | (4 if x == _t2 else 0)))
        else:
            spec = SynthSpec(
                "rl_modpow", f"rl_mpow_{idx}", [("%b", "i64"), ("%e", "i64"), ("%m", "i64")], "i64", ("pure",),
                "Compute (%b ** %e) mod %m for %b >= 0, %e >= 0, %m > 0. Return 0:i64 if %m <= 1.",
                "", _default_stub("i64"),
            )
            cases = [(2, 10, 1000), (3, 5, 13), (7, 0, 17), (5, 3, 1), (12, 7, 97), (2, 16, 257)]
            tasks.append(RLTask(spec, cases, lambda b, e, m: 0 if m <= 1 else pow(b, e, m)))

    return tasks


def score_rollout(
    task: RLTask | RLTaskV2,
    raw_text: str,
    rigc_bin: Path,
    *,
    conciseness_weight: float = 0.15,
) -> tuple[float, int | None, str]:
    """Return `(reward, error_body_line_1based_or_None, outcome_tag)`."""
    cand = parse_worker_text(raw_text, TokenUsage())
    if cand.kind != "patch" or not cand.body:
        return 0.0, None, "non_patch"

    init_body = task.initial_body if isinstance(task, RLTaskV2) else task.spec.stub_body
    orig_src = _build_file_text(task.spec, init_body)
    try:
        patched_src, norm_body = replace_function_body(orig_src, task.spec.fn_name, cand.body)
    except RigSourceError:
        return 0.05, None, "scope_error"

    reward = 0.15  # valid canonical Rig body layout
    with tempfile.TemporaryDirectory(prefix="rigai_rl_") as tmp:
        tmp_dir = Path(tmp)
        fname = f"{task.spec.fn_name}.rig"
        target_path = tmp_dir / fname
        target_path.write_text(patched_src, encoding="utf-8")
        entry = ensure_entry_wrapper(tmp_dir, target_path)
        comp = compile_rig(rigc_bin, entry, tmp_dir / "u_bin", stack_guard=True)
        if not comp.ok:
            err_line: int | None = None
            if comp.diagnostic and isinstance(comp.diagnostic.get("line"), int):
                # Convert file line to 1-based line inside body
                header_lines = orig_src.split("{", 1)[0].count("\n") + 1
                rel = comp.diagnostic["line"] - header_lines
                if rel >= 1:
                    err_line = rel
            return reward, err_line, f"compile:{comp.diagnostic.get('err') if comp.diagnostic else 'err'}"

        m = inspect_map(rigc_bin, entry)
        from rigai.protocol import ScopeSpec
        sc = ScopeSpec(
            task.spec.fn_name,
            tuple(t for _, t in task.spec.params),
            task.spec.ret,
            task.spec.effects,
        )
        if verify_map_scope(m, sc) is not None:
            return reward, None, "map_scope_err"

        reward = 0.50  # compiles cleanly + exact interface/effects

        # Run independent native ELF execution oracle
        if isinstance(task, RLTaskV2):
            driver_src, expected_vals = task.build_driver(fname)
        else:
            driver_src = _make_i64_table_driver(
                fname, task.spec.fn_name, len(task.spec.params), task.test_cases
            )
            expected_vals = [task.ref_fn(*args) for args in task.test_cases]

        drv_path = tmp_dir / "_drv.rig"
        drv_path.write_text(driver_src, encoding="utf-8")
        drv_bin = tmp_dir / "drv_bin"
        c2 = compile_rig(rigc_bin, drv_path, drv_bin, stack_guard=True)
        if not c2.ok:
            return reward, None, "drv_compile_err"

        run_dir = tmp_dir / "r"
        run_dir.mkdir()
        run_res = run_sandboxed_binary(drv_bin, run_dir, timeout_s=0.5)
        if run_res.timed_out or not run_res.ok or len(run_res.stdout) != len(expected_vals) * 8:
            return reward, None, "runtime_err"

        vals = struct.unpack(f"<{len(expected_vals)}q", run_res.stdout)
        passed = sum(1 for a, b in zip(vals, expected_vals) if a == b)
        frac = passed / max(1, len(expected_vals))
        if passed < len(expected_vals):
            return 0.50 + 0.40 * frac, None, f"partial:{passed}/{len(expected_vals)}"

        # Full semantic pass! Apply conciseness bonus ONLY among passing solutions.
        n_lines = max(1, len([ln for ln in norm_body.splitlines() if ln.strip()]))
        conciseness = max(0.0, min(1.0, (24.0 - n_lines) / 18.0))
        return 1.50 + conciseness_weight * conciseness, None, "pass"


def _compute_egca_token_weights(
    tokenizer: Any,
    comp_ids: list[int],
    err_body_line: int | None,
    advantage: float,
) -> list[float]:
    """RESEARCH.md §6.4: Concentrate negative advantage on the offending SSA line."""
    n = len(comp_ids)
    if err_body_line is None or advantage >= 0.0:
        return [1.0] * n
    # Decode incrementally to find which 1-based line of the fenced body each token belongs to
    weights = [1.0] * n
    cur_line = 0
    in_fence = False
    for i, tid in enumerate(comp_ids):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if "```" in piece:
            in_fence = not in_fence
            weights[i] = 0.3
            if in_fence and "\n" in piece:
                cur_line += piece.count("\n")
            continue
        if in_fence:
            if cur_line == err_body_line:
                weights[i] = 2.0
            elif cur_line < err_body_line:
                weights[i] = 0.4
            else:
                weights[i] = 0.15
            if "\n" in piece:
                cur_line += piece.count("\n")
    return weights


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-dir", default="", help="Optional LoRA adapter dir to continue from")
    ap.add_argument("--init-model", default="", help="Optional merged HF checkpoint dir to start RLVR from")
    ap.add_argument("--full-bf16", action="store_true", help="Train full BF16 weights instead of 4-bit QLoRA")
    ap.add_argument("--lora-bf16", action="store_true", help="Train BF16 LoRA (no bitsandbytes needed; ideal for Colab)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--prompt-version", choices=("v1", "v2", "nano"), default="nano")
    ap.add_argument("--pool", choices=("v1", "v2"), default="v1")
    ap.add_argument("--rigc-bin", default="", help="Path to rigc binary (default: auto-detect)")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--use-egca", action="store_true")
    ap.add_argument("--conciseness-weight", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--quantize-bin", default="llama-quantize")
    ap.add_argument("--prune-vocab", type=int, default=0)
    ap.add_argument("--prune-corpus", default="")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.pool == "v2":
        tasks: list[RLTask | RLTaskV2] = make_rl_pool_v2(seed=args.seed + 100, n=max(220, args.steps * 2))
    else:
        tasks = _make_rl_pool(seed=args.seed + 100, n=max(160, args.steps * 2))

    src_model = args.init_model or args.base_model
    tokenizer = AutoTokenizer.from_pretrained(src_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.full_bf16:
        model = AutoModelForCausalLM.from_pretrained(
            src_model,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        base = model
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )
    elif args.lora_bf16:
        base = AutoModelForCausalLM.from_pretrained(
            src_model,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        base.config.use_cache = False
        if args.adapter_dir:
            model = PeftModel.from_pretrained(base, args.adapter_dir, is_trainable=True)
        else:
            from peft import LoraConfig, get_peft_model
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(base, lora_cfg)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            src_model,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
        base.config.use_cache = False
        if args.adapter_dir:
            model = PeftModel.from_pretrained(base, args.adapter_dir, is_trainable=True)
        else:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(base, lora_cfg)
        model.gradient_checkpointing_enable()
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    pass_hist: list[float] = []
    reward_hist: list[float] = []
    updated_steps = 0

    for step in range(1, args.steps + 1):
        task = tasks[(step - 1) % len(tasks)]
        if isinstance(task, RLTaskV2):
            fb = None
            if task.prev_error:
                fb_kind = "compile_error" if "rigc" in task.prev_error else "oracle_mismatch"
                fb = RepairFeedback(kind=fb_kind, summary=task.prev_error)
            ctx = _make_worker_context(
                task.spec,
                task.initial_body,
                attempt=2 if fb is not None else 1,
                feedback=fb,
            )
        else:
            ctx = _make_worker_context(task.spec, task.spec.stub_body, attempt=1)
        msgs = build_worker_messages(ctx, raw_output=False, prompt_version=args.prompt_version)
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        p_len = prompt_ids.shape[1]

        # 1. Sample G on-policy rollouts in ONE batched GPU forward pass!
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            batched_prompt = prompt_ids.expand(args.group_size, -1)
            gen_ids = model.generate(
                input_ids=batched_prompt,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        model.config.use_cache = False

        # 2. Score all G rollouts via real `rigc` + native ELF oracle on CPU (<2ms total!)
        comp_seqs: list[list[int]] = []
        rewards: list[float] = []
        err_lines: list[int | None] = []
        tags: list[str] = []
        for g in range(args.group_size):
            seq = gen_ids[g, p_len:].tolist()
            # Trim after eos_token_id
            if tokenizer.eos_token_id in seq:
                seq = seq[: seq.index(tokenizer.eos_token_id) + 1]
            text = tokenizer.decode(seq, skip_special_tokens=True)
            rew, err_ln, tag = score_rollout(
                task, text, rigc_bin, conciseness_weight=args.conciseness_weight
            )
            comp_seqs.append(seq)
            rewards.append(rew)
            err_lines.append(err_ln)
            tags.append(tag)

        mean_r = sum(rewards) / len(rewards)
        pass_rate = sum(1 for t in tags if t == "pass") / len(tags)
        pass_hist.append(pass_rate)
        reward_hist.append(mean_r)

        # Skip zero-variance groups (all identical rewards -> zero Dr. GRPO advantage)
        if max(rewards) - min(rewards) < 1e-4:
            if step % 10 == 0 or step == args.steps:
                print(
                    f"  rl step {step:3d}/{args.steps} | task={task.spec.family:22s} | "
                    f"mean_r={mean_r:.3f} | pass={pass_rate:.2f} | updated={updated_steps} | (zero-var skip)",
                    flush=True,
                )
            continue

        # 3. Dr. GRPO policy-gradient update with optional EGCA SSA-line weighting
        model.train()
        opt.zero_grad(set_to_none=True)
        for g in range(args.group_size):
            adv = rewards[g] - mean_r
            if abs(adv) < 1e-4 or not comp_seqs[g]:
                continue
            full_ids = prompt_ids[0].tolist() + comp_seqs[g]
            n_comp = len(comp_seqs[g])
            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
            comp_targets = torch.tensor([comp_seqs[g]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                comp_logits = model(input_ids=x, logits_to_keep=n_comp).logits
                log_probs = F.log_softmax(comp_logits.float(), dim=-1)
                tok_lp = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)[0]
                if args.use_egca:
                    w_list = _compute_egca_token_weights(
                        tokenizer, comp_seqs[g], err_lines[g], adv
                    )
                    tw = torch.tensor(w_list, dtype=torch.float32, device=device)
                    pg_loss = -(adv * (tok_lp * tw).sum() / tw.sum().clamp_min(1.0)) / args.group_size
                else:
                    pg_loss = -(adv * tok_lp.mean()) / args.group_size
            pg_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        updated_steps += 1

        if step % 10 == 0 or step == args.steps:
            avg10_r = sum(reward_hist[-10:]) / min(10, len(reward_hist))
            avg10_p = sum(pass_hist[-10:]) / min(10, len(pass_hist))
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"  rl step {step:3d}/{args.steps} | task={task.spec.family:12s} | "
                f"r10={avg10_r:.3f} | pass10={avg10_p:.2f} | updated={updated_steps} "
                f"| peak_vram={peak_gb:.2f} GiB | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    merged_dir = out_dir / "merged_hf"
    if args.full_bf16:
        model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        del model
        del opt
        torch.cuda.empty_cache()
    else:
        adapter_out = out_dir / "adapter"
        model.save_pretrained(adapter_out)
        tokenizer.save_pretrained(adapter_out)
        del model
        del base
        del opt
        torch.cuda.empty_cache()

        if not args.skip_export:
            print("Merging RLVR LoRA into BF16 on CPU & exporting GGUF ...", flush=True)
            base_cpu = AutoModelForCausalLM.from_pretrained(src_model, dtype=torch.bfloat16, device_map="cpu")
            merged = PeftModel.from_pretrained(base_cpu, str(adapter_out)).merge_and_unload()
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)
            del merged
            del base_cpu

    ggufs: dict[str, str] = {}
    if not args.skip_export:
        from scripts.train_sft_fast import export_gguf
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        if args.prune_vocab > 0:
            pruned_dir = out_dir / f"pruned_v{args.prune_vocab}_hf"
            p_cmd = [
                sys.executable, str(ROOT / "scripts" / "prune_vocab.py"),
                "--src", str(merged_dir), "--dst", str(pruned_dir),
                "--target-vocab", str(args.prune_vocab),
            ]
            if args.prune_corpus:
                p_cmd.extend(["--corpus", args.prune_corpus])
            subprocess.run(p_cmd, check=True)
            ggufs = export_gguf(
                pruned_dir, out_dir / "gguf", f"{args.slug}-v{args.prune_vocab // 1024}k",
                quants, quantize_bin=args.quantize_bin, force_pre_tokenizer="qwen2",
            )
        else:
            ggufs = export_gguf(
                merged_dir, out_dir / "gguf", args.slug, quants, quantize_bin=args.quantize_bin
            )
        if "f16" in ggufs and Path(ggufs["f16"]).is_file():
            Path(ggufs["f16"]).unlink()
            del ggufs["f16"]

    summary = {
        "base_model": args.base_model,
        "init_model": args.init_model or None,
        "init_adapter": args.adapter_dir or None,
        "full_bf16": args.full_bf16,
        "prompt_version": args.prompt_version,
        "steps": args.steps,
        "updated_steps": updated_steps,
        "group_size": args.group_size,
        "use_egca": args.use_egca,
        "lr": args.lr,
        "peak_vram_gib": peak_vram_gib,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "first_20_pass_rate": round(sum(pass_hist[:20]) / max(1, len(pass_hist[:20])), 4),
        "last_20_pass_rate": round(sum(pass_hist[-20:]) / max(1, len(pass_hist[-20:])), 4),
        "ggufs": ggufs,
    }
    (out_dir / "rlvr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("RLVR DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
