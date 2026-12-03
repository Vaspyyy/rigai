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
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT_V3_COMPACT = (
    "You are Rai Nano, a specialized Rig typed-SSA worker (`rigc` Wave 2).\n"
    "RULES:\n"
    "- Canonical typed-SSA only: `%dst: T = op.T a, b`; typed literals `0:i64`, `0.0:f32`; no comments/infix/C syntax.\n"
    "- Types: `i64 i32 f64 f32 ptr bool f32x4 f32x8 i32x4 i32x8 u8x32` (NO `f16` type; use `load16.f32`/`store16.f32`).\n"
    "- Integer (`i64`/`i32`): `add sub mul div rem udiv urem and or xor shl shr sar min max umin umax abs clamp uclamp` + signed/unsigned compares (`eq ne lt le gt ge ult ule ugt uge`).\n"
    "- Float (`f32`/`f64`): `add sub mul div min max fma sqrt abs floor ceil round trunc` + compares (`exp/rsqrt/log/sin/cos` on `f32`).\n"
    "- SIMD `f32x4`: `add sub mul div min max fma abs floor dot3.f32 dot4.f32 splat.f32x4 vec4.f32x4 extract.f32 insert.f32x4 load/loadu/store/storeu.f32x4`; `f32x8`: `splat/loadu/storeu/add/sub/mul/fma/min/max/abs.f32x8`.\n"
    "- Memory: `ptradd.ptr %p, %bytes`, `elem_ptr.T %p, %idx`; `load/store.{i64,i32,f32,f64,ptr,f32x4}`, `load8/load16/load32.i64`, `load16/store16.{f32,f32x4}`.\n"
    "- GPU `kernel fn`: `global_id/local_id/group_id 0:i64`, `sg_lane`, `sg_id`, `sg_add/sg_max/sg_min.{f32,i32}`, `lds_load/lds_store.{f32,i32,f32x4}`, `barrier` (shared mem is already declared in header `shared [N]`, never `group_shared`).\n"
    "- Control flow: block params `loop(%i: i64, %acc: f32):`, `br %cond, t(...), f(...)`, dominating values only.\n\n"
    "OUTPUT:\n"
    "- Output ONLY the replacement body (starting with `entry:`, no `fn` header or `{}`) in a ```rig block."
)

_FENCE_RE = re.compile(r"```(?:rig)?\s*\n(.*?)\n```", re.DOTALL)


def compute_torch_backbone_fingerprint(model: Any) -> dict[str, Any]:
    """Vocab-invariant BF16 SHA-256 over 3 canonical non-embedding backbone tensors."""
    sd = model.state_dict()
    # Unwrap possible PEFT prefix
    clean: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        for pfx in ("base_model.model.",):
            if nk.startswith(pfx):
                nk = nk[len(pfx) :]
        if ".base_layer." in nk:
            nk = nk.replace(".base_layer.", ".")
        if "lora_" in nk:
            continue
        clean[nk] = v

    layer_ids = sorted(
        {
            int(m.group(1))
            for k in clean
            if (m := re.search(r"model\.layers\.(\d+)\.", k)) is not None
        }
    )
    if not layer_ids:
        raise RuntimeError("Could not locate transformer layers for backbone fingerprint")
    first_l, mid_l, last_l = layer_ids[0], layer_ids[len(layer_ids) // 2], layer_ids[-1]
    probe_keys = [
        f"model.layers.{first_l}.self_attn.q_proj.weight",
        f"model.layers.{mid_l}.mlp.down_proj.weight",
        f"model.layers.{last_l}.self_attn.o_proj.weight",
    ]
    h = hashlib.sha256()
    meta_tensors: list[dict[str, Any]] = []
    for key in probe_keys:
        if key not in clean:
            raise RuntimeError(f"Missing canonical fingerprint probe tensor: {key}")
        t = clean[key].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
        th = hashlib.sha256(raw).hexdigest()
        h.update(f"{key}:{tuple(t.shape)}:bf16:".encode("utf-8"))
        h.update(raw)
        meta_tensors.append({"key": key, "shape": list(t.shape), "sha256": th})
    return {
        "schema_version": 1,
        "dtype": "bf16",
        "num_layers": len(layer_ids),
        "probe_keys": probe_keys,
        "tensors": meta_tensors,
        "sha256": h.hexdigest(),
    }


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
    cur_def = f"{hdr} {{\n{stub.strip()}\n}}"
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
            # Slight bonus requirement: clean closing fence gets full 1.00, unclosed gets 0.95
            rew = 1.00 if closed else 0.95
            return {"reward": rew, "compile_ok": True, "spirv_ok": spv_ok, "oracle_ok": True, "frac": 1.0, "reason": "ok"}

        rew = 0.35 + spv_bonus + 0.25 * frac
        return {"reward": round(rew, 4), "compile_ok": True, "spirv_ok": spv_ok, "oracle_ok": False, "frac": round(frac, 4), "reason": f"mismatch_{matched}/{n_exp}"}


def sequence_token_logprobs(
    model: Any,
    input_ids: torch.Tensor,
    prompt_len: int,
    comp_len: int,
) -> torch.Tensor:
    """Compute exact per-token logprobs for completion slice `[prompt_len : prompt_len + comp_len]`."""
    out = model(input_ids=input_ids, use_cache=False)
    # logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :] predicts input_ids[:, prompt_len : prompt_len + comp_len]
    shift_logits = out.logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()
    targets = input_ids[:, prompt_len : prompt_len + comp_len]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp


def kl_schulman_k3(logp_cur: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    logr = (logp_ref - logp_cur).clamp(-10.0, 10.0)
    return torch.expm1(logr) - logr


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
) -> dict[str, Any]:
    model.eval()
    comp_ok = 0
    oracle_ok = 0
    rewards: list[float] = []
    by_fam: dict[str, dict[str, int]] = {}
    t0 = time.perf_counter()

    for rec in val_tasks:
        msgs = build_prompt_messages(rec)
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        p_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        comp_ids = gen[0, p_len:].tolist()
        raw = tok.decode(comp_ids, skip_special_tokens=True)
        sc = score_rollout(rec, raw, rigc_bin=rigc_bin, spirv_val_bin=spirv_val_bin)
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
    (out_dir / "base_weight_fingerprint.json").write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")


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
    ap.add_argument("--eval-n", type=int, default=20, help="Stratified holdout tasks across the 5 unseen val families")
    ap.add_argument("--save-every", type=int, default=20)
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

    # Load TRUE BF16 base model & verify mandatory base-weight fingerprint BEFORE training!
    print(f"[RLVR v7.1] Loading BF16 base model from {args.base_model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    fp = compute_torch_backbone_fingerprint(base_model)
    print(f"[RLVR v7.1] Base BF16 backbone SHA-256: {fp['sha256']}", flush=True)
    if fp["sha256"] != args.expected_base_fingerprint:
        raise RuntimeError(
            f"BASE WEIGHT FINGERPRINT MISMATCH!\n"
            f"  got:      {fp['sha256']}\n"
            f"  expected: {args.expected_base_fingerprint}"
        )

    # Load trainable policy LoRA ("default") AND frozen reference LoRA ("sft_ref") from init_adapter
    model = PeftModel.from_pretrained(base_model, args.init_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(args.init_adapter, adapter_name="sft_ref", is_trainable=False)
    model.set_adapter("default")
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    print(f"[RLVR v7.1] Trainable LoRA params: {sum(p.numel() for p in trainable_params):,}", flush=True)
    optim = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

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

        # Balanced family-stratified curriculum order across training steps
        rng = random.Random(args.seed + 7)
        train_order = list(train_tasks)
        rng.shuffle(train_order)
        cursor = 0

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
                if cursor >= len(train_order):
                    rng.shuffle(train_order)
                    cursor = 0
                rec = train_order[cursor]
                cursor += 1

                msgs = build_prompt_messages(rec)
                p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(p_txt, return_tensors="pt").to(model.device)
                p_ids = enc["input_ids"]
                p_len = p_ids.shape[1]

                # 1. Batched on-policy rollout generation (G copies) with KV cache
                model.eval()
                model.gradient_checkpointing_disable()
                model.set_adapter("default")
                batch_in = p_ids.expand(args.group_size, -1).contiguous()
                batch_mask = torch.ones_like(batch_in)
                with torch.no_grad():
                    gens = model.generate(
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

                # 2. Parallel CPU executable verification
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

                # 3. Compute exact frozen sft_ref logprobs & old policy logprobs, then accumulate backward micro-by-micro
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                norm_denom = float(args.max_new_tokens * args.group_size * args.grad_accum)
                for gi in range(args.group_size):
                    c_ids = comp_seqs[gi]
                    c_len = len(c_ids)
                    adv = advs[gi]
                    full_ids = torch.cat(
                        [p_ids, torch.tensor([c_ids], device=model.device, dtype=p_ids.dtype)],
                        dim=1,
                    )
                    with torch.no_grad():
                        model.set_adapter("sft_ref")
                        lp_ref = sequence_token_logprobs(model, full_ids, p_len, c_len)
                        model.set_adapter("default")
                        lp_old = sequence_token_logprobs(model, full_ids, p_len, c_len)

                    model.train()
                    model.set_adapter("default")
                    lp_cur = sequence_token_logprobs(model, full_ids, p_len, c_len)
                    ratio = torch.exp((lp_cur - lp_old).clamp(-10.0, 10.0))
                    ratio_clip = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg = torch.minimum(ratio * adv, ratio_clip * adv)
                    kl = kl_schulman_k3(lp_cur, lp_ref)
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
                    json.dumps({"fingerprint": fp["sha256"], "steps": metrics_log, "evals": eval_log}, indent=2) + "\n",
                    encoding="utf-8",
                )

        save_adapter_with_fp(model, tok, args.out_dir / "adapter_final", fp)
        (args.out_dir / "rlvr_metrics.json").write_text(
            json.dumps({"fingerprint": fp["sha256"], "steps": metrics_log, "evals": eval_log}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[RLVR v7.1 DONE] Saved final & best adapters to {args.out_dir}", flush=True)
    finally:
        pool.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
