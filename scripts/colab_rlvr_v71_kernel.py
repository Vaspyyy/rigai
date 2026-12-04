#!/usr/bin/env python3
"""Standalone On-Policy Dr. GRPO RLVR Trainer for Diverse Family-Disjoint `v7.1-Kernel`.

Runs directly on Colab (L4 23 GB / A100 / H100 pure BF16 LoRA) or local CUDA:
1. Enforces vocab-invariant BF16 base-weight SHA-256 fingerprint verification BEFORE
   training and writes `base_weight_fingerprint.json` into every saved adapter.
2. Keeps exact KL anchor (`kl_schulman_k3`) against the frozen initial SFT policy via a
   lightweight second PEFT adapter (`sft_ref`, ~160 MB VRAM on 7B) — zero second base model!
3. Evaluates every sampled rollout (`G=4` per prompt, parallel CPU pool) with real
   `rigc --stack-guard` + optional `spirv-val --target-env vulkan1.2` + native/cpu_dispatch
   oracle drivers (including `0x71` guard-byte verification) and graded partial credit.
4. Tracks TRUE family-disjoint executable generalization (`val_compile@1`, `val_pass@1`,
   `val_mean_reward`) on the 5 completely unseen holdout families and saves `adapter_best`.
5. Uses Dr. GRPO mean-centered advantages (no std-division bias, fixed constant length
   normalization so failing responses are never rewarded for padding).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, StoppingCriteriaList

from rigai.hf_constrained import (
    FenceCloseStoppingCriteria,
    RigConstrainedLogitsProcessor,
    build_vocab_index_from_hf_tokenizer,
)
from rigai.rsi_ladder import _alpha_normalize_rig_body
from rigai.weight_fingerprint import (
    compute_dir_backbone_fingerprint,
    compute_torch_backbone_fingerprint,
    write_adapter_base_fingerprint,
)
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT as SYSTEM_PROMPT_V3_COMPACT

_FENCE_RE = re.compile(r"```(?:rig)?\s*\n(.*?)\n```", re.DOTALL)


def render_header(rec: dict[str, Any]) -> str:
    kw = "kernel fn" if rec.get("is_kernel") else "fn"
    params = ", ".join(f"{p[0]}: {p[1]}" for p in rec["params"])
    effs = rec.get("effects") or []
    eff_s = (" " + " ".join(effs)) if effs else ""
    hdr = f"{kw} {rec['fn_name']}({params}) -> {rec['ret']}{eff_s}"
    if rec.get("is_kernel"):
        wg = rec.get("workgroup")
        if wg:
            hdr += f"\n  workgroup [{wg[0]}, {wg[1]}, {wg[2]}]"
        sb = rec.get("shared_bytes")
        if sb:
            hdr += f"\n  shared [{sb}]"
    return hdr


def render_module(rec: dict[str, Any], body: str) -> str:
    imps = "\n".join(f'import "{imp}"' for imp in (rec.get("imports") or ()))
    hdr = render_header(rec)
    head = (imps + "\n\n") if imps else ""
    return f"{head}{hdr} {{\n{body.strip()}\n}}\n"


def build_prompt_messages(rec: dict[str, Any]) -> list[dict[str, str]]:
    hdr = render_header(rec)
    stub = rec.get("stub_body", "entry:\n  ret")
    imports = rec.get("imports") or []
    imp_prefix = "".join(f'import "{imp}"\n' for imp in imports)
    if imp_prefix:
        imp_prefix += "\n"
    cur_def = f"{imp_prefix}{hdr} {{\n{stub.strip()}\n}}"
    param_types = [p[1] for p in rec["params"]]
    user_txt = (
        f"Task: Replace ONLY the body of `{rec['fn_name']}`.\n"
        f"Required signature: params={param_types}, ret={rec['ret']}, effects={list(rec.get('effects') or ())}\n\n"
        f"Contract:\n{rec['contract']}\n\n"
        f"Target function header (immutable):\n{hdr}\n\n"
        f"Current function definition:\n{cur_def}\n\n"
        f"Acceptance check ({rec['prob_id']}):\n{rec.get('acceptance_desc', '')}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_V3_COMPACT},
        {"role": "user", "content": user_txt},
    ]


def extract_rig_body(raw_text: str) -> tuple[str | None, bool]:
    """Return `(body_or_None, closed_fence)`."""
    s = raw_text.strip()
    m = _FENCE_RE.search(s)
    if m:
        body = m.group(1).strip()
        return (body if body else None), True
    # Fallback: unclosed fence starting with ```rig\n
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            body = s[nl + 1 :].strip()
            if body.endswith("```"):
                return body[:-3].strip(), True
            return (body if body.startswith("entry:") else None), False
    if s.startswith("entry:"):
        return s, False
    return None, False


def score_rollout(
    rec: dict[str, Any],
    raw_text: str,
    *,
    rigc_bin: Path,
    spirv_val_bin: str | None,
    compile_timeout_s: float = 5.0,
    run_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Graded executable verifier reward in [0.0, 1.0].

    0.00 : empty / malformed / missing `entry:`
    0.10 : fenced body with `entry:`, fails `rigc` compile
    0.35 : compiles cleanly with `rigc --stack-guard` (+0.10 if kernel passes `spirv-val`)
    0.35..0.60 : compiles & runs, proportional partial credit on matching output records
    1.00 : ALL output records + 0x71 guard bytes match expected (+ `spirv-val` if kernel)
    """
    body, closed = extract_rig_body(raw_text)
    if not body or not body.startswith("entry:"):
        return {"reward": 0.0, "compile_ok": False, "spirv_ok": None, "oracle_ok": False, "frac": 0.0, "reason": "format"}
    # Reject accidental brace / fn-header leakage inside body
    if "{" in body or "}" in body or re.search(r"^\s*(?:kernel\s+)?fn\s+", body, re.M):
        return {"reward": 0.05, "compile_ok": False, "spirv_ok": None, "oracle_ok": False, "frac": 0.0, "reason": "scope_leak"}

    mod_src = render_module(rec, body)
    op = rec["oracle_payload"]
    driver_src = op["driver"]
    mode = op["mode"]
    cases = op["cases"]
    n_exp = len(cases)

    with tempfile.TemporaryDirectory(prefix="rlvr_v71_") as td:
        tdir = Path(td)
        mod_p = tdir / f"{rec['prob_id']}.rig"
        drv_p = tdir / "_driver.rig"
        bin_p = tdir / "bin"
        mod_p.write_text(mod_src, encoding="utf-8")
        drv_p.write_text(driver_src, encoding="utf-8")

        try:
            cp = subprocess.run(
                [str(rigc_bin), "--stack-guard", str(drv_p), "-o", str(bin_p)],
                cwd=tdir,
                capture_output=True,
                timeout=compile_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"reward": 0.05, "compile_ok": False, "spirv_ok": None, "oracle_ok": False, "frac": 0.0, "reason": "compile_timeout"}

        if cp.returncode != 0 or not bin_p.is_file():
            r_base = 0.10 if closed else 0.05
            return {"reward": r_base, "compile_ok": False, "spirv_ok": None, "oracle_ok": False, "frac": 0.0, "reason": "compile_fail"}

        # Optional Vulkan 1.2 SPIR-V check for `kernel fn`
        spv_ok: bool | None = None
        spv_bonus = 0.0
        if rec.get("is_kernel"):
            spv_out = tdir / "k.spv"
            spv_elf = tdir / "k.elf"
            try:
                sc = subprocess.run(
                    [str(rigc_bin), str(mod_p), "--spirv", str(spv_out), "-o", str(spv_elf)],
                    cwd=tdir,
                    capture_output=True,
                    timeout=compile_timeout_s,
                    check=False,
                )
                if sc.returncode == 0 and spv_out.is_file():
                    if spirv_val_bin:
                        sv = subprocess.run(
                            [spirv_val_bin, "--target-env", "vulkan1.2", str(spv_out)],
                            cwd=tdir,
                            capture_output=True,
                            timeout=compile_timeout_s,
                            check=False,
                        )
                        spv_ok = sv.returncode == 0
                    else:
                        spv_ok = True
                else:
                    spv_ok = False
            except subprocess.TimeoutExpired:
                spv_ok = False
            if spv_ok:
                spv_bonus = 0.10

        # Execute native sandboxed oracle driver
        try:
            rr = subprocess.run(
                [str(bin_p)],
                cwd=tdir,
                capture_output=True,
                timeout=run_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"reward": 0.25 + spv_bonus, "compile_ok": True, "spirv_ok": spv_ok, "oracle_ok": False, "frac": 0.0, "reason": "run_timeout"}

        if rr.returncode != 0 or len(rr.stdout) != n_exp * 8:
            return {"reward": 0.30 + spv_bonus, "compile_ok": True, "spirv_ok": spv_ok, "oracle_ok": False, "frac": 0.0, "reason": "run_fail"}

        raw_q = struct.unpack(f"<{n_exp}q", rr.stdout)
        matched = 0
        for qv, c in zip(raw_q, cases):
            if mode == "f32":
                gf = struct.unpack("<f", struct.pack("<I", qv & 0xFFFFFFFF))[0]
                ef = float(c["expected_f32"])
                tol = float(c.get("tol", 1e-3))
                if math.isfinite(gf) and abs(gf - ef) <= tol:
                    matched += 1
            else:
                if int(qv) == int(c["expected"]):
                    matched += 1

        frac = matched / max(1, n_exp)
        all_ok = (matched == n_exp) and (spv_ok is not False)
        if all_ok:
            # Optimization-pair scoring: reject alpha-renames & reward genuine verified speedup / GPU vectorization!
            if rec.get("is_optimization_pair"):
                base_body = rec.get("baseline_body") or rec.get("stub_body") or ""
                fn_params = tuple((p[0], p[1]) for p in rec["params"])
                if base_body and _alpha_normalize_rig_body(body, fn_params) == _alpha_normalize_rig_body(
                    base_body, fn_params
                ):
                    return {
                        "reward": 0.25,
                        "compile_ok": True,
                        "spirv_ok": spv_ok,
                        "oracle_ok": False,
                        "frac": 1.0,
                        "reason": "alpha_rename_baseline",
                    }
                if rec.get("require_vec4"):
                    has_vec4 = "f32x4" in body and ("load.f32x4" in body or "loadu.f32x4" in body)
                    if has_vec4:
                        rew = 1.00 if closed else 0.95
                        return {
                            "reward": rew,
                            "compile_ok": True,
                            "spirv_ok": spv_ok,
                            "oracle_ok": True,
                            "frac": 1.0,
                            "reason": "opt_ok_gpu_vec4",
                        }
                    return {
                        "reward": 0.55,
                        "compile_ok": True,
                        "spirv_ok": spv_ok,
                        "oracle_ok": False,
                        "frac": 1.0,
                        "reason": "correct_but_scalar",
                    }
                bench_drv = rec.get("bench_driver")
                if bench_drv:
                    b_drv_p = tdir / "_bench.rig"
                    b_drv_p.write_text(bench_drv, encoding="utf-8")
                    cand_b = tdir / "bench_cand"
                    base_b = tdir / "bench_base"
                    # Compile candidate bench binary
                    cp_c = subprocess.run(
                        [str(rigc_bin), "--stack-guard", str(b_drv_p), "-o", str(cand_b)],
                        cwd=tdir, capture_output=True, timeout=compile_timeout_s, check=False,
                    )
                    # Compile baseline bench binary
                    mod_p.write_text(render_module(rec, base_body), encoding="utf-8")
                    cp_b = subprocess.run(
                        [str(rigc_bin), "--stack-guard", str(b_drv_p), "-o", str(base_b)],
                        cwd=tdir, capture_output=True, timeout=compile_timeout_s, check=False,
                    )
                    if cp_c.returncode == 0 and cp_b.returncode == 0 and cand_b.is_file() and base_b.is_file():
                        t_base, t_cand = [], []
                        bench_ok = True
                        for _ in range(3):
                            try:
                                tb0 = time.perf_counter()
                                rb = subprocess.run([str(base_b)], cwd=tdir, capture_output=True, timeout=5.0, check=False)
                                t_base.append((time.perf_counter() - tb0) * 1000.0)
                                tc0 = time.perf_counter()
                                rc = subprocess.run([str(cand_b)], cwd=tdir, capture_output=True, timeout=5.0, check=False)
                                t_cand.append((time.perf_counter() - tc0) * 1000.0)
                                if rb.returncode != 0 or rc.returncode != 0:
                                    bench_ok = False
                                    break
                            except subprocess.TimeoutExpired:
                                bench_ok = False
                                break
                        if bench_ok and t_base and t_cand:
                            spd = statistics.median(t_base) / max(1e-6, statistics.median(t_cand))
                            if spd < 1.05:
                                return {
                                    "reward": 0.55,
                                    "compile_ok": True,
                                    "spirv_ok": spv_ok,
                                    "oracle_ok": False,
                                    "frac": 1.0,
                                    "speedup_x": round(spd, 3),
                                    "reason": f"correct_no_speedup_{spd:.2f}x",
                                }
                            rew = 0.55 + 0.45 * min(1.0, (spd - 1.0) / 0.50)
                            if not closed:
                                rew *= 0.95
                            return {
                                "reward": round(rew, 4),
                                "compile_ok": True,
                                "spirv_ok": spv_ok,
                                "oracle_ok": spd >= 1.15,
                                "frac": 1.0,
                                "speedup_x": round(spd, 3),
                                "reason": f"opt_ok_{spd:.2f}x",
                            }
            # Slight bonus requirement: clean closing fence gets full 1.00, unclosed gets 0.95
            rew = 1.00 if closed else 0.95
            return {"reward": rew, "compile_ok": True, "spirv_ok": spv_ok, "oracle_ok": True, "frac": 1.0, "reason": "ok"}

        rew = 0.35 + spv_bonus + 0.25 * frac
        return {"reward": round(rew, 4), "compile_ok": True, "spirv_ok": spv_ok, "oracle_ok": False, "frac": round(frac, 4), "reason": f"mismatch_{matched}/{n_exp}"}


_VOCAB_RANGE_CACHE: dict[int, frozenset[int]] = {}


def sequence_token_logprobs(
    model: Any,
    input_ids: torch.Tensor,
    prompt_len: int,
    comp_len: int,
    chunk_size: int = 128,
    step_masks: list[frozenset[int] | None] | None = None,
    mask_cache: OrderedDict[frozenset[int], tuple[torch.Tensor, dict[int, int] | None]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(lp_raw, lp_masked)` per-token logprobs for `[prompt_len : prompt_len + comp_len]`.

    Uses chunked fused cross_entropy for `lp_raw` and cached GPU gathered logsumexp over ONLY the
    allowed token subset for `lp_masked`, cutting peak logit VRAM by >8x while giving bit-exact
    constrained-policy gradients at full speed even on 152k vocab.
    """
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    fwd_kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    use_keep = hasattr(model, "config")
    if use_keep:
        fwd_kw["logits_to_keep"] = comp_len + 1
    if torch.cuda.is_available():
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(**fwd_kw)
    else:
        out = model(**fwd_kw)
    if use_keep and out.logits.shape[1] == comp_len + 1:
        shift_logits = out.logits[:, :-1, :]
    else:
        shift_logits = out.logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :]
    targets = input_ids[:, prompt_len : prompt_len + comp_len]
    vocab_dim = int(shift_logits.shape[-1])
    raw_parts: list[torch.Tensor] = []
    masked_parts: list[torch.Tensor] = []
    if step_masks is not None and mask_cache is None:
        mask_cache = OrderedDict()
    for s in range(0, comp_len, chunk_size):
        e = min(s + chunk_size, comp_len)
        sl = shift_logits[0, s:e, :].float()
        tg = targets[0, s:e]
        lp_r = -F.cross_entropy(sl, tg, reduction="none")
        raw_parts.append(lp_r)
        if step_masks is None:
            masked_parts.append(lp_r)
        else:
            m_row: list[torch.Tensor] = []
            for local_i, abs_t in enumerate(range(s, e)):
                allowed = step_masks[abs_t] if abs_t < len(step_masks) else None
                tgt_id = int(tg[local_i].item())
                if allowed is None or tgt_id not in allowed or len(allowed) >= vocab_dim:
                    m_row.append(lp_r[local_i])
                else:
                    assert mask_cache is not None
                    hit = mask_cache.get(allowed)
                    if hit is not None:
                        mask_cache.move_to_end(allowed)
                        idx_t, pos_map = hit
                    else:
                        if len(allowed) > vocab_dim // 2:
                            full = _VOCAB_RANGE_CACHE.get(vocab_dim)
                            if full is None:
                                full = frozenset(range(vocab_dim))
                                _VOCAB_RANGE_CACHE[vocab_dim] = full
                            blocked = sorted(full - allowed)
                            idx_t = torch.tensor(blocked, dtype=torch.long, device=sl.device)
                            pos_map = None
                        else:
                            valid_ids = [tid for tid in allowed if 0 <= tid < vocab_dim]
                            pos_map = {tid: i for i, tid in enumerate(valid_ids)}
                            idx_t = torch.tensor(valid_ids, dtype=torch.long, device=sl.device)
                        mask_cache[allowed] = (idx_t, pos_map)
                        if len(mask_cache) > 1024:
                            mask_cache.popitem(last=False)
                    if pos_map is None:
                        if idx_t.numel() == 0:
                            m_row.append(lp_r[local_i])
                        else:
                            masked_row = sl[local_i].index_fill(0, idx_t, float("-inf"))
                            m_row.append(sl[local_i, tgt_id] - torch.logsumexp(masked_row, dim=0))
                    else:
                        pos = pos_map.get(tgt_id)
                        if pos is None:
                            m_row.append(lp_r[local_i])
                        else:
                            sub_logits = sl[local_i].index_select(0, idx_t)
                            m_row.append(sub_logits[pos] - torch.logsumexp(sub_logits, dim=0))
            masked_parts.append(torch.stack(m_row, dim=0))
    lp_raw = torch.cat(raw_parts, dim=0).unsqueeze(0)
    lp_masked = torch.cat(masked_parts, dim=0).unsqueeze(0)
    return lp_raw, lp_masked


def kl_schulman_k3(logp_cur: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    logr = (logp_ref - logp_cur).clamp(-10.0, 10.0)
    return torch.expm1(logr) - logr


def _set_use_cache(model: Any, flag: bool) -> None:
    for obj in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        cfg = getattr(obj, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = flag


@torch.no_grad()
def evaluate_val_pass1(
    model: Any,
    tok: Any,
    val_tasks: list[dict[str, Any]],
    *,
    rigc_bin: Path,
    spirv_val_bin: str | None,
    max_new_tokens: int,
    pool: concurrent.futures.ThreadPoolExecutor,
    batch_size: int = 4,
    vocab_idx: Any = None,
    constrained_mode: str = "none",
) -> dict[str, Any]:
    model.eval()
    model.gradient_checkpointing_disable()
    model.set_adapter("default")
    _set_use_cache(model, True)
    comp_ok = 0
    oracle_ok = 0
    rewards: list[float] = []
    by_fam: dict[str, dict[str, int]] = {}
    t0 = time.perf_counter()

    for start in range(0, len(val_tasks), batch_size):
        chunk = val_tasks[start : start + batch_size]
        prompts = [
            tok.apply_chat_template(build_prompt_messages(rec), tokenize=False, add_generation_prompt=True)
            for rec in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        p_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        if vocab_idx is not None:
            proc = RigConstrainedLogitsProcessor(
                vocab_idx,
                [render_header(rec) for rec in chunk],
                prompt_len=p_len,
                mode=constrained_mode,
                record_masks=False,
                stop_on_fence_close=True,
            )
            gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([FenceCloseStoppingCriteria(proc)])
        gens = model.generate(**enc, **gen_kwargs)
        raws = [tok.decode(gens[i, p_len:].tolist(), skip_special_tokens=True) for i in range(len(chunk))]
        futs = [
            pool.submit(score_rollout, rec, raw, rigc_bin=rigc_bin, spirv_val_bin=spirv_val_bin)
            for rec, raw in zip(chunk, raws)
        ]
        for rec, fut in zip(chunk, futs):
            sc = fut.result()
            rewards.append(sc["reward"])
            if sc["compile_ok"]:
                comp_ok += 1
            if sc["oracle_ok"]:
                oracle_ok += 1
            f = rec["family"]
            fb = by_fam.setdefault(f, {"n": 0, "compile": 0, "pass": 0})
            fb["n"] += 1
            fb["compile"] += int(sc["compile_ok"])
            fb["pass"] += int(sc["oracle_ok"])
        print(
            f"  [eval {min(start + len(chunk), len(val_tasks))}/{len(val_tasks)}] "
            f"comp={comp_ok} pass={oracle_ok} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    n = max(1, len(val_tasks))
    return {
        "n": len(val_tasks),
        "compile_ok": comp_ok,
        "compile_rate": round(comp_ok / n, 4),
        "oracle_ok": oracle_ok,
        "pass_rate": round(oracle_ok / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "by_family": by_fam,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def save_adapter_with_fp(model: Any, tok: Any, out_dir: Path, fp: dict[str, Any], adapter_name: str = "default") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter(adapter_name)
    model.save_pretrained(str(out_dir), selected_adapters=[adapter_name])
    # If peft saves into out_dir/<adapter_name>, flatten if adapter_name != "default"
    sub = out_dir / adapter_name
    if sub.is_dir() and not (out_dir / "adapter_config.json").is_file():
        for item in sub.iterdir():
            shutil.move(str(item), str(out_dir / item.name))
        sub.rmdir()
    tok.save_pretrained(str(out_dir))
    write_adapter_base_fingerprint(out_dir, fp)


def main() -> int:
    ap = argparse.ArgumentParser(description="On-Policy Dr. GRPO RLVR over v7.1-Kernel")
    ap.add_argument("--base-model", required=True, help="HF merged TRUE base directory (BF16)")
    ap.add_argument("--init-adapter", required=True, help="Starting v7.1 SFT LoRA adapter dir")
    ap.add_argument("--expected-base-fingerprint", required=True, help="Mandatory BF16 backbone SHA-256")
    ap.add_argument("--rlvr-bank", type=Path, required=True)
    ap.add_argument("--rigc-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=576)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--grad-accum", type=int, default=2, help="Prompts accumulated per optimizer step")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=21, help="Stratified holdout tasks across unseen val families")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--constrained-mode", choices=["none", "opcode_only", "opcode_type_ssa"], default="none")
    ap.add_argument("--opt-pair-ratio", type=float, default=0.5, help="Fraction of prompts sampled from optimization pairs when available")
    ap.add_argument("--quant-4bit", action="store_true", help="Load base model in 4-bit NF4 QLoRA (auto-uses FP16 on SM<8.0 like T4, BF16 on SM>=8.0)")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    spirv_val_bin = shutil.which("spirv-val")
    print(f"[RLVR v7.1] rigc={args.rigc_bin} spirv-val={spirv_val_bin or 'NONE'}", flush=True)

    # Load RLVR tasks strictly separated by split (`train` = 20 families, `val` = 5 disjoint families)
    train_tasks: list[dict[str, Any]] = []
    val_by_fam: dict[str, list[dict[str, Any]]] = {}
    for ln in args.rlvr_bank.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec["fn_name"].startswith("riginfer_"):
            raise RuntimeError(f"Eval leakage blocked: {rec['fn_name']}")
        if rec.get("split") == "val":
            val_by_fam.setdefault(rec["family"], []).append(rec)
        else:
            train_tasks.append(rec)

    train_fams = {r["family"] for r in train_tasks}
    val_fams = set(val_by_fam.keys())
    assert train_fams.isdisjoint(val_fams), f"Train/Val family overlap: {train_fams & val_fams}"

    # Stratified unseen-family validation set (`eval_n // 5` per holdout family)
    val_tasks: list[dict[str, Any]] = []
    per_vf = max(1, args.eval_n // max(1, len(val_fams)))
    for fam in sorted(val_fams):
        val_tasks.extend(val_by_fam[fam][:per_vf])
    print(
        f"[RLVR v7.1] Loaded {len(train_tasks)} train ({len(train_fams)} fams) | "
        f"{len(val_tasks)} stratified val ({len(val_fams)} unseen fams: {sorted(val_fams)})",
        flush=True,
    )

    # Quick verifier self-test: stub must fail!
    stub_chk = score_rollout(train_tasks[0], f"```rig\n{train_tasks[0]['stub_body']}\n```", rigc_bin=args.rigc_bin, spirv_val_bin=spirv_val_bin)
    assert not stub_chk["oracle_ok"], f"Stub unexpectedly passed: {stub_chk}"
    print(f"[RLVR v7.1] Verifier sanity OK (stub reward={stub_chk['reward']}, reason={stub_chk['reason']})", flush=True)

    # Load TRUE base model & verify mandatory base-weight fingerprint BEFORE training!
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    if args.quant_4bit:
        from transformers import BitsAndBytesConfig
        import bitsandbytes as bnb

        fp = compute_dir_backbone_fingerprint(args.base_model)
        got_sha = fp["backbone_sha256"]
        print(f"[RLVR v7.2] Base safetensors backbone SHA-256 (pre-4bit): {got_sha}", flush=True)
        if got_sha != args.expected_base_fingerprint:
            raise RuntimeError(
                f"BASE WEIGHT FINGERPRINT MISMATCH!\n"
                f"  got:      {got_sha}\n"
                f"  expected: {args.expected_base_fingerprint}"
            )
        compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        print(f"[RLVR v7.2] Loading 4-bit NF4 base ({compute_dtype}) from {args.base_model} ...", flush=True)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb_cfg,
            dtype=compute_dtype,
            device_map={"": 0},
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        for p in base_model.parameters():
            p.requires_grad = False
    else:
        print(f"[RLVR v7.2] Loading BF16 base model from {args.base_model} ...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        fp = compute_torch_backbone_fingerprint(base_model)
        got_sha = fp["backbone_sha256"]
        print(f"[RLVR v7.2] Base BF16 backbone SHA-256: {got_sha}", flush=True)
        if got_sha != args.expected_base_fingerprint:
            raise RuntimeError(
                f"BASE WEIGHT FINGERPRINT MISMATCH!\n"
                f"  got:      {got_sha}\n"
                f"  expected: {args.expected_base_fingerprint}"
            )

    # Load trainable policy LoRA ("default") AND frozen reference LoRA ("sft_ref") from init_adapter
    model = PeftModel.from_pretrained(base_model, args.init_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(args.init_adapter, adapter_name="sft_ref", is_trainable=False)
    model.set_adapter("default")
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    print(f"[RLVR] Trainable LoRA params: {sum(p.numel() for p in trainable_params):,} | constrained_mode={args.constrained_mode} | quant_4bit={args.quant_4bit}", flush=True)
    if args.quant_4bit:
        import bitsandbytes as bnb
        optim = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    else:
        optim = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    vocab_idx = build_vocab_index_from_hf_tokenizer(tok) if args.constrained_mode != "none" else None
    mask_cache: OrderedDict[frozenset[int], tuple[torch.Tensor, dict[int, int]]] = OrderedDict()
    if vocab_idx is not None:
        print(f"[RLVR] Built HF VocabConstraintIndex ({len(vocab_idx.id_to_text)} tokens)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_log: list[dict[str, Any]] = []
    eval_log: list[dict[str, Any]] = []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(4, args.group_size))

    best_score = (-1.0, -1.0, -1.0)
    try:
        # Baseline step-0 family-disjoint executable val evaluation
        ev0 = evaluate_val_pass1(
            model, tok, val_tasks, rigc_bin=args.rigc_bin, spirv_val_bin=spirv_val_bin,
            max_new_tokens=args.max_new_tokens, pool=pool,
            vocab_idx=vocab_idx, constrained_mode=args.constrained_mode,
        )
        ev0["step"] = 0
        eval_log.append(ev0)
        best_score = (ev0["pass_rate"], ev0["compile_rate"], ev0["mean_reward"])
        save_adapter_with_fp(model, tok, args.out_dir / "adapter_best", fp)
        print(
            f"[RLVR EVAL step 0/{args.steps}] unseen-fam pass@1={ev0['oracle_ok']}/{ev0['n']} ({ev0['pass_rate']*100:.1f}%) "
            f"compile@1={ev0['compile_ok']}/{ev0['n']} ({ev0['compile_rate']*100:.1f}%) "
            f"mean_r={ev0['mean_reward']:.3f} ({ev0['elapsed_s']}s)",
            flush=True,
        )

        # Balanced opt-pair + fresh curriculum scheduling
        rng = random.Random(args.seed + 7)
        train_opt = [t for t in train_tasks if t.get("is_optimization_pair")]
        train_fresh = [t for t in train_tasks if not t.get("is_optimization_pair")]
        rng.shuffle(train_opt)
        rng.shuffle(train_fresh)
        cur_opt = 0
        cur_fresh = 0
        print(f"[RLVR] Train split: {len(train_opt)} opt-pairs, {len(train_fresh)} fresh tasks (opt_ratio={args.opt_pair_ratio})", flush=True)

        optim.zero_grad(set_to_none=True)
        for step in range(1, args.steps + 1):
            t_s = time.perf_counter()
            step_rewards: list[float] = []
            step_comp = 0
            step_pass = 0
            step_tot = 0
            step_kls: list[float] = []
            step_losses: list[float] = []
            active_groups = 0

            for ga in range(args.grad_accum):
                pick_opt = bool(train_opt) and (not train_fresh or (ga % 2 == 0 and rng.random() < args.opt_pair_ratio * 2.0) or (args.grad_accum == 1 and rng.random() < args.opt_pair_ratio))
                if pick_opt:
                    if cur_opt >= len(train_opt):
                        rng.shuffle(train_opt)
                        cur_opt = 0
                    rec = train_opt[cur_opt]
                    cur_opt += 1
                else:
                    if cur_fresh >= len(train_fresh):
                        rng.shuffle(train_fresh)
                        cur_fresh = 0
                    rec = train_fresh[cur_fresh]
                    cur_fresh += 1

                msgs = build_prompt_messages(rec)
                p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(p_txt, return_tensors="pt").to(model.device)
                p_ids = enc["input_ids"]
                p_len = p_ids.shape[1]

                # 1. Batched on-policy rollout generation (G copies) with KV cache + Constrained Decoding v2
                model.eval()
                model.gradient_checkpointing_disable()
                _set_use_cache(model, True)
                model.set_adapter("default")
                batch_in = p_ids.expand(args.group_size, -1).contiguous()
                batch_mask = torch.ones_like(batch_in)
                hdr = render_header(rec)
                proc = None
                gen_kwargs: dict[str, Any] = dict(
                    input_ids=batch_in,
                    attention_mask=batch_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                if vocab_idx is not None:
                    proc = RigConstrainedLogitsProcessor(
                        vocab_idx,
                        [hdr] * args.group_size,
                        prompt_len=p_len,
                        mode=args.constrained_mode,
                        record_masks=True,
                        stop_on_fence_close=True,
                    )
                    gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList([FenceCloseStoppingCriteria(proc)])
                with torch.no_grad():
                    gens = model.generate(**gen_kwargs)

                comp_seqs: list[list[int]] = []
                raw_texts: list[str] = []
                eos_id = tok.eos_token_id
                pad_id = tok.pad_token_id
                for gi in range(args.group_size):
                    row = gens[gi, p_len:].tolist()
                    # Trim after first eos_id (keep eos_id so stop decision receives credit!)
                    trimmed: list[int] = []
                    for tid in row:
                        if tid == pad_id and tid != eos_id:
                            break
                        trimmed.append(tid)
                        if tid == eos_id:
                            break
                    if not trimmed:
                        trimmed = [eos_id]
                    comp_seqs.append(trimmed)
                    raw_texts.append(tok.decode(trimmed, skip_special_tokens=True))

                # 2. Parallel CPU executable verification (including same-host speedup for opt-pairs!)
                futs = [
                    pool.submit(score_rollout, rec, rt, rigc_bin=args.rigc_bin, spirv_val_bin=spirv_val_bin)
                    for rt in raw_texts
                ]
                scores = [f.result() for f in futs]
                rews = [s["reward"] for s in scores]
                step_rewards.extend(rews)
                step_comp += sum(int(s["compile_ok"]) for s in scores)
                step_pass += sum(int(s["oracle_ok"]) for s in scores)
                step_tot += len(scores)

                # Skip zero-variance groups (no signal!)
                r_mean = sum(rews) / len(rews)
                if max(rews) - min(rews) < 1e-4:
                    continue

                active_groups += 1
                advs = [r - r_mean for r in rews]  # Dr. GRPO: unscaled mean-centered advantages

                # 3. Constrained-Policy Dr. GRPO backward: masked PG (zero illegal-token leakage) + unmasked KL anchor
                _set_use_cache(model, False)
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                norm_denom = float(args.max_new_tokens * args.group_size * args.grad_accum)
                for gi in range(args.group_size):
                    c_ids = comp_seqs[gi]
                    c_len = len(c_ids)
                    adv = advs[gi]
                    gi_masks = proc.step_masks[gi][:c_len] if proc is not None else None
                    full_ids = torch.cat(
                        [p_ids, torch.tensor([c_ids], device=model.device, dtype=p_ids.dtype)],
                        dim=1,
                    )
                    with torch.no_grad():
                        model.eval()
                        model.set_adapter("sft_ref")
                        lp_ref_raw, _ = sequence_token_logprobs(model, full_ids, p_len, c_len)

                    model.train()
                    model.set_adapter("default")
                    lp_cur_raw, lp_cur_masked = sequence_token_logprobs(
                        model, full_ids, p_len, c_len, step_masks=gi_masks, mask_cache=mask_cache
                    )
                    # Single-epoch on-policy Constrained Dr. GRPO: PG strictly within valid grammar; KL anchors raw policy!
                    lp_old_masked = lp_cur_masked.detach()
                    ratio = torch.exp((lp_cur_masked - lp_old_masked).clamp(-10.0, 10.0))
                    ratio_clip = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg = torch.minimum(ratio * adv, ratio_clip * adv)
                    kl = kl_schulman_k3(lp_cur_raw, lp_ref_raw)
                    loss_i = -(pg - args.beta_kl * kl).sum() / norm_denom
                    loss_i.backward()
                    step_kls.append(float(kl.mean().item()))
                    step_losses.append(float(loss_i.item()))

            if active_groups > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optim.step()
            optim.zero_grad(set_to_none=True)

            dt = time.perf_counter() - t_s
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            m_row = {
                "step": step,
                "active_groups": active_groups,
                "mean_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
                "compile_rate": round(step_comp / max(1, step_tot), 4),
                "pass_rate": round(step_pass / max(1, step_tot), 4),
                "mean_kl": round(sum(step_kls) / max(1, len(step_kls)), 5) if step_kls else 0.0,
                "loss": round(sum(step_losses), 5),
                "peak_vram_gb": round(peak_gb, 2),
                "elapsed_s": round(dt, 1),
            }
            metrics_log.append(m_row)
            print(
                f"step {step}/{args.steps} | r={m_row['mean_reward']:.3f} comp={step_comp}/{step_tot} "
                f"pass={step_pass}/{step_tot} active={active_groups}/{args.grad_accum} "
                f"kl={m_row['mean_kl']:.4f} vram={peak_gb:.2f}GB ({dt:.1f}s)",
                flush=True,
            )

            if args.save_every > 0 and step % args.save_every == 0:
                save_adapter_with_fp(model, tok, args.out_dir / f"adapter_step{step}", fp)

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
                model.gradient_checkpointing_disable()
                ev = evaluate_val_pass1(
                    model, tok, val_tasks, rigc_bin=args.rigc_bin, spirv_val_bin=spirv_val_bin,
                    max_new_tokens=args.max_new_tokens, pool=pool,
                    vocab_idx=vocab_idx, constrained_mode=args.constrained_mode,
                )
                ev["step"] = step
                eval_log.append(ev)
                cur_score = (ev["pass_rate"], ev["compile_rate"], ev["mean_reward"])
                tag = ""
                if cur_score > best_score:
                    best_score = cur_score
                    save_adapter_with_fp(model, tok, args.out_dir / "adapter_best", fp)
                    tag = " *NEW BEST*"
                print(
                    f"[RLVR EVAL step {step}/{args.steps}] unseen-fam pass@1={ev['oracle_ok']}/{ev['n']} ({ev['pass_rate']*100:.1f}%) "
                    f"compile@1={ev['compile_ok']}/{ev['n']} ({ev['compile_rate']*100:.1f}%) "
                    f"mean_r={ev['mean_reward']:.3f} ({ev['elapsed_s']}s){tag}",
                    flush=True,
                )
                (args.out_dir / "rlvr_metrics.json").write_text(
                    json.dumps({"fingerprint": got_sha, "steps": metrics_log, "evals": eval_log}, indent=2) + "\n",
                    encoding="utf-8",
                )

        save_adapter_with_fp(model, tok, args.out_dir / "adapter_final", fp)
        (args.out_dir / "rlvr_metrics.json").write_text(
            json.dumps({"fingerprint": got_sha, "steps": metrics_log, "evals": eval_log}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[RLVR v7.1 DONE] Saved final & best adapters to {args.out_dir}", flush=True)
    finally:
        pool.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
