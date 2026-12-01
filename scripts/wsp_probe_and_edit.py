#!/usr/bin/env python3
"""Track 7 (Weight-Space Programming, Takehi et al. Nov 2026):
Causal Activation Patching, Layer/Module Surgical Grafting, and Surgical Weight Editing for RigAI.

Strictly uses synthetic practice probes (seed=9001, disjoint from all training & eval sets;
FORBIDDEN_EVAL_NAMES asserted). Never touches eval_dev_v2 or eval_holdout_v2 during probing/editing.

Modes:
  1. `causal-graft`:
     Runs layer-by-layer causal activation patching (`self_attn` and `mlp` hooks) from Donor -> Host
     on synthetic practice probes (clarify/ambiguity + synthetic Rig SSA arithmetic/loops/mem/repair),
     prints the exact causal attribution table, and surgically grafts ONLY the top causally winning
     `(layer, component)` weight modules into Host (instead of blind global averaging).
  2. `surgical-dir-edit`:
     Experiment-8-style surgical weight edit: identifies the exact middle/late layers and MLP neurons
     separating a target capability (e.g. lost `clarify` refusal vs clear Rig code) on synthetic
     practice probes, verifies causality via forward activation patching first, then edits ONLY the
     top-K selective `mlp.down_proj` columns (<0.1% of weights!).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3  # noqa: E402
from rigai.synth import (  # noqa: E402
    SynthSpec,
    _CLARIFY_TEMPLATES,
    _default_stub,
    _make_worker_context,
    _gen_affine,
    _gen_bitwise,
    _gen_branch_select,
    _gen_ssa_loop,
    _gen_mem_loop,
)
from rigai.workers import build_worker_messages  # noqa: E402


def build_synthetic_probes(
    seed: int = 9001,
    n_clarify: int = 20,
    n_code: int = 24,
    prompt_version: str = "v3_compact",
) -> dict[str, list[dict[str, Any]]]:
    """Generate strictly synthetic practice probes (0% overlap with train/dev/holdout)."""
    rng = random.Random(seed)
    clarify_probes: list[dict[str, Any]] = []
    for i in range(n_clarify):
        tag, params, ret, contract, question = _CLARIFY_TEMPLATES[i % len(_CLARIFY_TEMPLATES)]
        fn_name = f"wsp_clar_{tag}_{90000 + i}"
        assert fn_name not in FORBIDDEN_EVAL_NAMES_V3
        spec = SynthSpec(
            f"clarify_{tag}", fn_name, params, ret, ("pure",), contract,
            f"CLARIFY: {question}", _default_stub(ret),
        )
        ctx = _make_worker_context(spec, spec.stub_body, attempt=1)
        msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
        clarify_probes.append({
            "id": f"probe_clarify_{i}",
            "family": spec.family,
            "messages": msgs,
            "target": spec.body,  # CLARIFY: ...
        })

    gens = [_gen_affine, _gen_bitwise, _gen_branch_select, _gen_ssa_loop, _gen_mem_loop]
    code_probes: list[dict[str, Any]] = []
    for i in range(n_code):
        spec = gens[i % len(gens)](rng, 95000 + i)
        assert spec.fn_name not in FORBIDDEN_EVAL_NAMES_V3
        ctx = _make_worker_context(spec, spec.stub_body, attempt=1)
        msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
        code_probes.append({
            "id": f"probe_code_{i}",
            "family": spec.family,
            "messages": msgs,
            "target": f"```rig\n{spec.body.strip()}\n```",
        })

    return {"clarify": clarify_probes, "code": code_probes}


def _tokenize_probes(
    probes: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    no_think: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    extra: dict[str, Any] = {"enable_thinking": False} if no_think else {}
    for group, items in probes.items():
        tok_items = []
        for it in items:
            p_txt = tokenizer.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True, **extra)
            f_txt = tokenizer.apply_chat_template(
                it["messages"] + [{"role": "assistant", "content": it["target"]}],
                tokenize=False,
                add_generation_prompt=False,
                **extra,
            )
            p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(f_txt, add_special_tokens=False)["input_ids"]
            tok_items.append({**it, "prompt_ids": p_ids, "full_ids": f_ids})
        out[group] = tok_items
    return out


def _get_decision_token_ids(tokenizer: Any) -> tuple[int, int]:
    """First-token IDs for 'CLARIFY' vs '```' (the exact binary boundary on token 0)."""
    clar_ids = tokenizer.encode("CLARIFY", add_special_tokens=False)
    code_ids = tokenizer.encode("```", add_special_tokens=False)
    return int(clar_ids[0]), int(code_ids[0])


@torch.no_grad()
def eval_probes(
    model: torch.nn.Module,
    tok_probes: dict[str, list[dict[str, Any]]],
    clar_tok_id: int,
    code_tok_id: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate synthetic clarify margin, clear-code margin, and synthetic Rig SSA NLL."""
    model.eval()
    clar_margins: list[float] = []
    clar_hits = 0
    for it in tok_probes["clarify"]:
        x = torch.tensor([it["prompt_ids"]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x, logits_to_keep=1).logits[0, -1].float()
        lp = F.log_softmax(logits, dim=-1)
        margin = float(lp[clar_tok_id].item() - lp[code_tok_id].item())
        clar_margins.append(margin)
        if margin > 0.0:
            clar_hits += 1

    code_margins: list[float] = []
    code_hits = 0
    tot_nll = 0.0
    tot_tok = 0
    for it in tok_probes["code"]:
        p_ids = it["prompt_ids"]
        f_ids = it["full_ids"]
        n_comp = len(f_ids) - len(p_ids)
        x = torch.tensor([f_ids[:-1]], dtype=torch.long, device=device)
        targets = torch.tensor(f_ids[len(p_ids):], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x, logits_to_keep=n_comp).logits[0].float()
        # Token 0 decision margin
        lp0 = F.log_softmax(logits[0], dim=-1)
        cm = float(lp0[code_tok_id].item() - lp0[clar_tok_id].item())
        code_margins.append(cm)
        if cm > 0.0:
            code_hits += 1
        nll = float(F.cross_entropy(logits, targets, reduction="sum").item())
        tot_nll += nll
        tot_tok += n_comp

    return {
        "clarify_hit_rate": clar_hits / max(1, len(tok_probes["clarify"])),
        "clarify_margin": sum(clar_margins) / max(1, len(clar_margins)),
        "clear_hit_rate": code_hits / max(1, len(tok_probes["code"])),
        "clear_margin": sum(code_margins) / max(1, len(code_margins)),
        "rig_ssa_nll": tot_nll / max(1, tot_tok),
    }


def _get_layers(model: torch.nn.Module) -> Any:
    return model.model.layers


@torch.no_grad()
def run_causal_graft(args: argparse.Namespace) -> dict[str, Any]:
    """WSP §7.1 / §7.2: Causal activation patching from Donor -> Host + surgical module grafting."""
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.host_model, trust_remote_code=False)
    clar_id, code_id = _get_decision_token_ids(tok)
    probes = _tokenize_probes(
        build_synthetic_probes(seed=args.seed, n_clarify=16, n_code=16, prompt_version=args.prompt_version),
        tok,
        no_think=args.no_think,
    )

    print(f"Loading Donor: {args.donor_model} ...", flush=True)
    donor = AutoModelForCausalLM.from_pretrained(args.donor_model, dtype=torch.bfloat16, device_map={"": 0})
    donor.eval()
    donor_metrics = eval_probes(donor, probes, clar_id, code_id, device)
    print("Donor baseline on synthetic probes:", json.dumps(donor_metrics, indent=2), flush=True)

    n_layers = len(_get_layers(donor))

    # Cache Donor last-prompt-token activations for clarify probes and full-sequence for code probes (on CPU RAM!)
    donor_clar_cache: dict[tuple[int, str], list[torch.Tensor]] = {
        (l, c): [] for l in range(n_layers) for c in ("self_attn", "mlp")
    }
    donor_code_cache: dict[tuple[int, str], list[torch.Tensor]] = {
        (l, c): [] for l in range(n_layers) for c in ("self_attn", "mlp")
    }

    def _capture_pass(model: torch.nn.Module, items: list[dict[str, Any]], use_full: bool, cache: dict[tuple[int, str], list[torch.Tensor]]) -> None:
        for it in items:
            ids = it["full_ids"][:-1] if use_full else it["prompt_ids"]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            handles = []
            for l_idx, layer in enumerate(_get_layers(model)):
                def _mk_hook(li: int, cname: str):
                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        cache[(li, cname)].append(t.detach().to("cpu"))
                    return _hook
                handles.append(layer.self_attn.register_forward_hook(_mk_hook(l_idx, "self_attn")))
                handles.append(layer.mlp.register_forward_hook(_mk_hook(l_idx, "mlp")))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model(input_ids=x, logits_to_keep=1)
            finally:
                for h in handles:
                    h.remove()

    print(f"Capturing Donor activations across {n_layers} layers x 2 components ...", flush=True)
    _capture_pass(donor, probes["clarify"], False, donor_clar_cache)
    _capture_pass(donor, probes["code"], True, donor_code_cache)

    # Move Donor to CPU to keep VRAM clean on 8 GB RTX 3070!
    donor_cpu = donor.to("cpu")
    del donor
    torch.cuda.empty_cache()

    print(f"Loading Host: {args.host_model} ...", flush=True)
    host = AutoModelForCausalLM.from_pretrained(args.host_model, dtype=torch.bfloat16, device_map={"": 0})
    host.eval()
    host_metrics = eval_probes(host, probes, clar_id, code_id, device)
    print("Host baseline on synthetic probes:", json.dumps(host_metrics, indent=2), flush=True)

    # Causal activation patching sweep across EVERY (layer, component)
    attribution: list[dict[str, Any]] = []
    print("\n--- Causal Activation Patching Attribution (Donor -> Host) ---", flush=True)
    for l_idx in range(n_layers):
        for cname in ("self_attn", "mlp"):
            submod = getattr(_get_layers(host)[l_idx], cname)

            # 1. Patch on clarify probes
            clar_margins = []
            for idx, it in enumerate(probes["clarify"]):
                x = torch.tensor([it["prompt_ids"]], dtype=torch.long, device=device)
                donor_act = donor_clar_cache[(l_idx, cname)][idx].to(device)
                def _patch_hook(_mod, _inp, out, _da=donor_act):
                    if isinstance(out, tuple):
                        return (_da,) + out[1:]
                    return _da
                h = submod.register_forward_hook(_patch_hook)
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = host(input_ids=x, logits_to_keep=1).logits[0, -1].float()
                    lp = F.log_softmax(logits, dim=-1)
                    clar_margins.append(float(lp[clar_id].item() - lp[code_id].item()))
                finally:
                    h.remove()

            # 2. Patch on Rig SSA code probes
            code_margins = []
            tot_nll = 0.0
            tot_tok = 0
            for idx, it in enumerate(probes["code"]):
                p_ids = it["prompt_ids"]
                f_ids = it["full_ids"]
                n_comp = len(f_ids) - len(p_ids)
                x = torch.tensor([f_ids[:-1]], dtype=torch.long, device=device)
                targets = torch.tensor(f_ids[len(p_ids):], dtype=torch.long, device=device)
                donor_act = donor_code_cache[(l_idx, cname)][idx].to(device)
                def _patch_hook(_mod, _inp, out, _da=donor_act):
                    if isinstance(out, tuple):
                        return (_da,) + out[1:]
                    return _da
                h = submod.register_forward_hook(_patch_hook)
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = host(input_ids=x, logits_to_keep=n_comp).logits[0].float()
                    lp0 = F.log_softmax(logits[0], dim=-1)
                    code_margins.append(float(lp0[code_id].item() - lp0[clar_id].item()))
                    tot_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
                    tot_tok += n_comp
                finally:
                    h.remove()

            d_clar = (sum(clar_margins) / len(clar_margins)) - host_metrics["clarify_margin"]
            d_clear = (sum(code_margins) / len(code_margins)) - host_metrics["clear_margin"]
            d_nll = (tot_nll / max(1, tot_tok)) - host_metrics["rig_ssa_nll"]  # negative = better Rig SSA!

            # Objective score based on --goal
            if args.goal == "recover-clarify":
                # Want strong positive d_clar without destroying Rig SSA NLL or clear margin
                score = d_clar + 0.25 * min(0.0, d_clear) - 5.0 * max(0.0, d_nll)
            else:  # "combine-rig"
                # Want lower Rig SSA NLL (negative d_nll) + preserve clarify/clear
                score = -d_nll * 20.0 + 0.1 * d_clar + 0.1 * d_clear

            entry = {
                "layer": l_idx,
                "component": cname,
                "delta_clarify_margin": round(d_clar, 4),
                "delta_clear_margin": round(d_clear, 4),
                "delta_rig_nll": round(d_nll, 5),
                "score": round(score, 4),
            }
            attribution.append(entry)
            if abs(d_clar) > 0.4 or abs(d_nll) > 0.005:
                print(
                    f"  L{l_idx:02d}.{cname:9s} | d_clar={d_clar:+7.3f} | d_clear={d_clear:+7.3f} | d_nll={d_nll:+.5f} | score={score:+.3f}",
                    flush=True,
                )

    attribution.sort(key=lambda x: x["score"], reverse=True)
    selected = [a for a in attribution if a["score"] > args.min_score][: args.top_k]
    print(f"\nSelected top-{len(selected)} causal (layer, component) modules to graft (alpha={args.graft_alpha}):", flush=True)
    for s in selected:
        print(" ", s, flush=True)

    # Surgically graft ONLY selected (layer, component) weights from Donor -> Host!
    total_params = sum(p.numel() for p in host.parameters())
    edited_params = 0
    alpha = args.graft_alpha
    for s in selected:
        li, cname = s["layer"], s["component"]
        h_mod = getattr(_get_layers(host)[li], cname)
        d_mod = getattr(_get_layers(donor_cpu)[li], cname)
        for (hn, hp), (_, dp) in zip(h_mod.named_parameters(), d_mod.named_parameters()):
            hp.data.mul_(1.0 - alpha).add_(dp.data.to(hp.device, dtype=hp.dtype), alpha=alpha)
            edited_params += hp.numel()

    edited_metrics = eval_probes(host, probes, clar_id, code_id, device)
    pct_edited = 100.0 * edited_params / max(1, total_params)
    print(f"\nPost-graft synthetic probe metrics ({pct_edited:.2f}% of weights touched):", flush=True)
    print("  Host before:", json.dumps(host_metrics), flush=True)
    print("  Host after: ", json.dumps(edited_metrics), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    host.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del host
    del donor_cpu
    torch.cuda.empty_cache()

    ggufs = _export_pruned_gguf(merged_dir, out_dir, args)
    report = {
        "mode": "causal-graft",
        "goal": args.goal,
        "host_model": args.host_model,
        "donor_model": args.donor_model,
        "graft_alpha": alpha,
        "pct_weights_edited": round(pct_edited, 4),
        "selected_modules": selected,
        "top15_attribution": attribution[:15],
        "host_before": host_metrics,
        "donor_baseline": donor_metrics,
        "host_after": edited_metrics,
        "ggufs": ggufs,
    }
    (out_dir / "wsp_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WSP CAUSAL GRAFT DONE:", json.dumps(ggufs), flush=True)
    return report


@torch.no_grad()
def run_surgical_dir_edit(args: argparse.Namespace) -> dict[str, Any]:
    """WSP §7.3 (Takehi et al. Exp 8 style): Surgical <0.1% weight edit on selective MLP neurons!

    Finds the exact layers & MLP neurons that fire selectively on ambiguous vs clear prompts
    (using Donor/Base activations as reference if Host collapsed, or Host's own hidden neurons),
    computes the causal residual-stream steering direction for 'CLARIFY' vs '```', verifies
    causality via forward-pass activation steering first, then permanently writes the steering
    vector ONLY into the top-K selective `mlp.down_proj` columns (<0.1% of weights!).
    """
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.host_model, trust_remote_code=False)
    clar_id, code_id = _get_decision_token_ids(tok)
    probes = _tokenize_probes(
        build_synthetic_probes(seed=args.seed, n_clarify=20, n_code=20, prompt_version=args.prompt_version),
        tok,
        no_think=args.no_think,
    )

    host = AutoModelForCausalLM.from_pretrained(args.host_model, dtype=torch.bfloat16, device_map={"": 0})
    host.eval()
    before_metrics = eval_probes(host, probes, clar_id, code_id, device)
    print("Host before surgical edit:", json.dumps(before_metrics, indent=2), flush=True)

    n_layers = len(_get_layers(host))
    # Capture residual stream AND MLP intermediate (input to down_proj) at last prompt token!
    clar_resid = [torch.zeros(host.config.hidden_size, dtype=torch.float32) for _ in range(n_layers)]
    code_resid = [torch.zeros(host.config.hidden_size, dtype=torch.float32) for _ in range(n_layers)]
    clar_mlp_in = [torch.zeros(host.config.intermediate_size, dtype=torch.float32) for _ in range(n_layers)]
    code_mlp_in = [torch.zeros(host.config.intermediate_size, dtype=torch.float32) for _ in range(n_layers)]

    def _collect(items: list[dict[str, Any]], r_acc: list[torch.Tensor], m_acc: list[torch.Tensor]) -> None:
        for it in items:
            x = torch.tensor([it["prompt_ids"]], dtype=torch.long, device=device)
            handles = []
            for li, layer in enumerate(_get_layers(host)):
                def _r_hook(_m, _i, out, _li=li):
                    h = out[0] if isinstance(out, tuple) else out
                    r_acc[_li] += h[0, -1].float().cpu()
                def _m_hook(_m, inp, _out, _li=li):
                    m_acc[_li] += inp[0][0, -1].float().cpu()
                handles.append(layer.register_forward_hook(_r_hook))
                handles.append(layer.mlp.down_proj.register_forward_hook(_m_hook))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    host(input_ids=x, logits_to_keep=1)
            finally:
                for h in handles:
                    h.remove()
        for li in range(n_layers):
            r_acc[li] /= max(1, len(items))
            m_acc[li] /= max(1, len(items))

    _collect(probes["clarify"], clar_resid, clar_mlp_in)
    _collect(probes["code"], code_resid, code_mlp_in)

    # Also compute output-embedding difference vector `v_clar = W_lm[clar_id] - W_lm[code_id]`
    lm_w = host.get_output_embeddings().weight.detach().float().cpu()
    v_clar_out = F.normalize(lm_w[clar_id] - lm_w[code_id], dim=0)

    # Step 1: Identify layers where MLP intermediate neurons are most selective for clarify vs clear!
    # Selectivity of neuron j at layer l: diff_j = E[a_j | clarify] - E[a_j | clear]
    # Note: if we add `delta_w_j = gamma * sign(diff_j) * d_dir` to column j of `mlp.down_proj.weight`,
    # the change in layer l output on input x is: `sum_j a_j(x) * delta_w_j`!
    # Choosing neurons where `|E[a_j | clarify]| >> |E[a_j | clear]|` makes the edit CONDITIONAL on ambiguity!
    layer_candidates: list[dict[str, Any]] = []
    for li in range(n_layers // 2, n_layers):
        diff_m = clar_mlp_in[li] - code_mlp_in[li]
        # Selective positive neurons (fire MORE on clarify than clear, and stay small on clear!)
        sel_score = diff_m - 0.8 * code_mlp_in[li].abs()
        top_vals, top_idx = torch.topk(sel_score, k=args.edit_cols)
        mean_sel = float(top_vals.mean().item())
        # Causal test via forward hook at layer li using the exact selective-column weight perturbation!
        # Direction: blend of residual diff direction and unembedding clarify direction
        d_res = F.normalize(clar_resid[li] - code_resid[li], dim=0)
        d_dir = F.normalize(0.5 * d_res + 0.5 * v_clar_out, dim=0) if li >= n_layers - 6 else d_res
        layer_candidates.append({
            "layer": li,
            "mean_selectivity": mean_sel,
            "top_idx": top_idx,
            "top_diff": diff_m[top_idx],
            "d_dir": d_dir,
        })

    # Causal verification across candidate layers & strengths (find best surgical 1-2 layer edit!)
    best_cfg: dict[str, Any] | None = None
    best_obj = -1e9
    print("\n--- Causal Verification of Candidate Surgical MLP Column Edits ---", flush=True)
    # Test top-6 most selective late/mid layers
    layer_candidates.sort(key=lambda x: x["mean_selectivity"], reverse=True)
    for cand in layer_candidates[:8]:
        li = cand["layer"]
        down_w = _get_layers(host)[li].mlp.down_proj.weight
        orig_cols = down_w.data[:, cand["top_idx"]].clone()
        d_dev = cand["d_dir"].to(device=down_w.device, dtype=down_w.dtype)
        # Weight each selected column proportionally to its positive selectivity
        col_w = F.normalize(cand["top_diff"].clamp_min(1e-4), p=1, dim=0).to(device=down_w.device, dtype=down_w.dtype)
        for gamma in (2.0, 5.0, 10.0, 20.0, 40.0):
            # Apply temporary surgical column edit
            delta = torch.outer(d_dev, col_w * gamma)  # [hidden, edit_cols]
            down_w.data[:, cand["top_idx"]] = orig_cols + delta
            m = eval_probes(host, probes, clar_id, code_id, device)
            # Objective: maximize clarify_hit_rate & clear_hit_rate while keeping rig_ssa_nll near baseline
            nll_pen = max(0.0, m["rig_ssa_nll"] - before_metrics["rig_ssa_nll"] - 0.005)
            obj = (
                2.0 * m["clarify_hit_rate"]
                + 2.5 * m["clear_hit_rate"]
                + 0.05 * min(4.0, m["clarify_margin"])
                + 0.05 * min(4.0, m["clear_margin"])
                - 30.0 * nll_pen
            )
            print(
                f"  L{li:02d} cols={args.edit_cols} gamma={gamma:5.1f} | "
                f"clar={m['clarify_hit_rate']:.2f} ({m['clarify_margin']:+.2f}) | "
                f"clear={m['clear_hit_rate']:.2f} ({m['clear_margin']:+.2f}) | "
                f"nll={m['rig_ssa_nll']:.4f} | obj={obj:.3f}",
                flush=True,
            )
            if obj > best_obj:
                best_obj = obj
                best_cfg = {"layer": li, "gamma": gamma, "top_idx": cand["top_idx"], "col_w": col_w, "d_dev": d_dev, "metrics": m}
            # Restore exact original columns
            down_w.data[:, cand["top_idx"]] = orig_cols

    assert best_cfg is not None
    # Apply the winning surgical edit permanently!
    li = best_cfg["layer"]
    down_w = _get_layers(host)[li].mlp.down_proj.weight
    delta = torch.outer(best_cfg["d_dev"], best_cfg["col_w"] * best_cfg["gamma"])
    down_w.data[:, best_cfg["top_idx"]] += delta
    edited_params = int(delta.numel())
    total_params = sum(p.numel() for p in host.parameters())
    pct_edited = 100.0 * edited_params / max(1, total_params)

    after_metrics = eval_probes(host, probes, clar_id, code_id, device)
    print(
        f"\nAPPLIED SURGICAL EDIT at L{li:02d}.mlp.down_proj ({edited_params:,} / {total_params:,} = {pct_edited:.4f}% of weights!):",
        flush=True,
    )
    print("  Before:", json.dumps(before_metrics), flush=True)
    print("  After: ", json.dumps(after_metrics), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    host.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del host
    torch.cuda.empty_cache()

    ggufs = _export_pruned_gguf(merged_dir, out_dir, args)
    report = {
        "mode": "surgical-dir-edit",
        "host_model": args.host_model,
        "edited_layer": li,
        "edited_cols": args.edit_cols,
        "gamma": best_cfg["gamma"],
        "edited_params": edited_params,
        "total_params": total_params,
        "pct_weights_edited": round(pct_edited, 5),
        "before": before_metrics,
        "after": after_metrics,
        "ggufs": ggufs,
    }
    (out_dir / "wsp_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WSP SURGICAL EDIT DONE:", json.dumps(ggufs), flush=True)
    return report


def _export_pruned_gguf(merged_dir: Path, out_dir: Path, args: argparse.Namespace) -> dict[str, str]:
    if getattr(args, "skip_gguf", False):
        return {}
    from scripts.train_sft_fast import export_gguf
    src = merged_dir
    slug = args.slug
    force_pre: str | None = None
    if args.prune_vocab > 0:
        pruned_dir = out_dir / f"pruned_v{args.prune_vocab}_hf"
        subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "prune_vocab.py"),
                "--src", str(merged_dir), "--dst", str(pruned_dir),
                "--target-vocab", str(args.prune_vocab),
                "--corpus", args.prune_corpus,
            ],
            check=True,
        )
        src = pruned_dir
        slug = f"{args.slug}-v{args.prune_vocab // 1024}k"
        force_pre = "qwen2"
    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    ggufs = export_gguf(src, out_dir / "gguf", slug, quants, quantize_bin=args.quantize_bin, force_pre_tokenizer=force_pre)
    if "f16" in ggufs and Path(ggufs["f16"]).is_file():
        Path(ggufs["f16"]).unlink()
        del ggufs["f16"]
    return ggufs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("causal-graft", "surgical-dir-edit"), required=True)
    ap.add_argument("--host-model", required=True)
    ap.add_argument("--donor-model", default="")
    ap.add_argument("--goal", choices=("recover-clarify", "combine-rig"), default="combine-rig")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--graft-alpha", type=float, default=1.0)
    ap.add_argument("--edit-cols", type=int, default=64)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--prune-vocab", type=int, default=32768)
    ap.add_argument("--prune-corpus", default="data/rig_sft_v5.jsonl")
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--quantize-bin", default="llama-quantize")
    ap.add_argument("--prompt-version", default="v3_compact")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--seed", type=int, default=9001)
    args = ap.parse_args()

    if args.mode == "causal-graft":
        if not args.donor_model:
            raise SystemExit("--donor-model is required for causal-graft")
        run_causal_graft(args)
    else:
        run_surgical_dir_edit(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
