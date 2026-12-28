#!/usr/bin/env python3
"""v7.3 Multi-Turn Trajectory-Level Credit Constrained Dr. GRPO RLVR Trainer.

Advances RigAI from single-shot RLVR to trajectory-level iterative engineering:
1. Multi-Turn On-Policy Rollouts (`G` trajectories x up to `max_turns` turns):
   - Turn 1: Generate candidate `y_1` under `opcode_type_ssa` constrained decoding.
     Verify via Wave-2 `rigc` + per-case oracle + interleaved noise-aware perf +
     deterministic Rig IR profiler (`ir_profiler.py`).
   - Turn 2+ (whenever Turn 1 compiles with numerical error, fails compilation with
     an actionable diagnostic, or passes parity below speedup target):
     Construct progressive verifier feedback (`L1_concise` -> `L2_slice_trace` ->
     `L3_diff_profile`), preserve working parent `c_t`, and sample a targeted repair
     or profile-guided optimization (`y_2`) via localized `rigpatch` or full body.
2. Trajectory-Level Credit Assignment (`compute_trajectory_credit`, `gamma=0.85`):
   - Assigns discounted terminal credit `delta_Phi_t + gamma^(T-t) * R_terminal_gain`
     to every productive intermediate turn, strictly blocking credit on case regressions
     or cosmetic alpha-renames.
   - Applies Dr. GRPO per-turn group-centered advantages with exact constrained-policy
     masked PG (zero illegal-token leakage) + unmasked frozen `sft_ref` KL anchor.
3. Evaluates true multi-turn unseen-family generalization (`turn1_pass`, `final_pass`,
   `repair_success_rate`, `correctness_retention_rate`, `verified_imp_per_10k_tok`)
   across strictly isolated holdout families.
4. Multi-prompt batched rollouts (`--prompts-per-batch P`): every grad-accum micro-step rolls
   out `P` prompts x `G` samples per turn in ONE left-padded `model.generate()` call (instead
   of `G` rows for 1 prompt), then splits completions + exact step masks back per prompt. On a
   single A100 this lifts generation batch size from G to P*G. Loss normalization scales with
   `P`, so `--grad-accum A --prompts-per-batch P` matches the per-prompt gradient scale of
   `--grad-accum A*P --prompts-per-batch 1` (same prompts per optimizer step).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ablate_v73_iterative import (  # noqa: E402
    build_base_user_prompt,
    evaluate_task_candidate,
    render_header,
)
from colab_rlvr_v71_kernel import (  # noqa: E402
    _set_use_cache,
    extract_rig_body,
    kl_schulman_k3,
    save_adapter_with_fp,
    sequence_token_logprobs,
)
from rigai.hf_constrained import (  # noqa: E402
    build_vocab_index_from_hf_tokenizer,
    generate_constrained_rollouts,
)
from rigai.iterative_engineer import (  # noqa: E402
    BudgetCap,
    CandidateLineage,
    OracleSummary,
    PerfSummary,
    build_progressive_feedback,
    compute_engineering_metrics,
    compute_gated_turn_advantages,
    compute_trajectory_credit,
    is_step_eligible_positive,
)
from rigai.ssa_patch import apply_localized_patch  # noqa: E402
from rigai.weight_fingerprint import (  # noqa: E402
    compute_dir_backbone_fingerprint,
    compute_torch_backbone_fingerprint,
)
from rigai.workers import (  # noqa: E402
    _SYSTEM_PROMPT_V3_COMPACT as SYSTEM_PROMPT_V3_COMPACT,
    system_prompt_for_version,
)


@dataclass
class TurnRollout:
    turn_idx: int
    prompt_ids: torch.Tensor  # [1, P]
    comp_ids: list[int]
    step_masks: list[frozenset[int] | None] | None
    node_id: str
    credit: float = 0.0
    is_alpha_clone: bool = False
    eligible_positive: bool = False


def _generate_batch_with_masks(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    headers: list[str],
    vocab_idx: Any,
    constrained_mode: str,
    row_constrained: list[bool],
    row_max_new_tokens: list[int],
    do_sample: bool,
    temperature: float,
    top_p: float,
    record_masks: bool,
    max_gen_rows: int = 0,
    engine: Any = None,
) -> tuple[list[torch.Tensor], list[list[int]], list[list[frozenset[int] | None] | None], list[str]]:
    """Generate ALL rows (P prompts x G samples) in one left-padded `generate()` call.

    Each prompt is tokenized once, unpadded; `generate_constrained_rollouts` left-pads the batch
    itself (independent of `tok.padding_side`), keeps a per-row header / constrained mode /
    token budget, and splits completions and step masks back per row. The returned prompt
    tensors are exactly the unpadded ids that were generated from, so backward never sees pad.
    """
    model.eval()
    model.gradient_checkpointing_disable()
    _set_use_cache(model, True)
    model.set_adapter("default")

    prompt_ids = [list(tok(p)["input_ids"]) for p in prompts]
    row_modes = [constrained_mode if (c and constrained_mode != "none") else "none" for c in row_constrained]
    common = {
        "eos_id": int(tok.eos_token_id),
        "pad_id": int(tok.pad_token_id),
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
        "record_masks": bool(record_masks and vocab_idx is not None),
    }
    if engine is None:
        rows = generate_constrained_rollouts(
            model, prompt_ids, headers=headers, vocab=vocab_idx, mode=constrained_mode,
            row_modes=row_modes, row_max_new_tokens=row_max_new_tokens,
            max_new_tokens=max(row_max_new_tokens), stop_on_fence_close=True,
            max_rows_per_generate=max_gen_rows, **common,
        )
    else:
        rows = engine.generate(prompt_ids, headers, row_modes, row_max_new_tokens,
                               max_rows=max_gen_rows, **common)
    p_list = [torch.tensor([r.prompt_ids], dtype=torch.long, device=model.device) for r in rows]
    c_list = [r.comp_ids for r in rows]
    m_list = [r.step_masks if record_masks else None for r in rows]
    raw_texts = [tok.decode(r.comp_ids, skip_special_tokens=True) for r in rows]
    return p_list, c_list, m_list, raw_texts


def _rollout_multiturn_groups(
    model: Any,
    tok: Any,
    recs: list[dict[str, Any]],
    *,
    group_size: int,
    max_turns: int,
    allow_localized_patch: bool,
    vocab_idx: Any,
    constrained_mode: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    gamma: float,
    rigc_bin: Path,
    spirv_val_bin: str | None,
    budget: BudgetCap,
    pool: concurrent.futures.ThreadPoolExecutor,
    record_masks: bool,
    patch_max_new_tokens: int = 512,
    max_gen_rows: int = 0,
    system_prompt: str = SYSTEM_PROMPT_V3_COMPACT,
    engine: Any = None,
    stats: dict | None = None,
) -> list[tuple[list[CandidateLineage], list[list[TurnRollout]]]]:
    """Run `group_size` multi-turn trajectories for EACH of `recs` with batched generation.

    Every turn flattens all still-active `(prompt, sample)` slots of all `len(recs)` prompts into
    ONE `generate()` call (constrained full-body rows and unconstrained ```rigpatch``` rows side
    by side, each with its own budget), verifies them in the CPU pool, then splits the rollouts
    back into per-prompt lineages. Returns one `(lineages, trajectories)` pair per record, in
    order, each identical in structure to the old single-prompt `_rollout_multiturn_group`.
    """
    n_rec = len(recs)
    metas: list[dict[str, Any]] = []
    base_futs = []
    for rec in recs:
        base_body = (rec.get("baseline_body") or rec.get("stub_body") or "entry:\n  ret").strip("\n")
        metas.append(
            {
                "fn_params": tuple((p[0], p[1]) for p in rec["params"]),
                "base_body": base_body,
                "hdr": render_header(rec),
                "is_opt": bool(rec.get("is_optimization_pair")),
                "is_kernel": bool(rec.get("is_kernel")),
            }
        )
        base_futs.append(
            pool.submit(
                evaluate_task_candidate,
                rec,
                base_body,
                rigc_bin=rigc_bin,
                spirv_val_bin=spirv_val_bin,
                budget=budget,
                bench_repeats=3,
            )
        )

    lineages: list[list[CandidateLineage]] = []
    base_oracles: list[OracleSummary] = []
    for ri, rec in enumerate(recs):
        base_o, base_p = base_futs[ri].result()
        base_oracles.append(base_o)
        lineages.append(
            [
                CandidateLineage(
                    task_id=rec["prob_id"],
                    fn_name=rec["fn_name"],
                    fn_params=metas[ri]["fn_params"],
                    baseline_body=metas[ri]["base_body"],
                    baseline_oracle=base_o,
                    baseline_perf=base_p,
                    split=str(rec.get("split", "train")),
                    family=str(rec.get("family", "unknown")),
                    budget=budget,
                )
                for _ in range(group_size)
            ]
        )
    trajs: list[list[list[TurnRollout]]] = [[[] for _ in range(group_size)] for _ in range(n_rec)]
    cur_node_ids: list[list[str]] = [["c0"] * group_size for _ in range(n_rec)]
    # Prompt-major flattening: slot order is (r0,g0), (r0,g1), ..., (r1,g0), ...
    active: list[tuple[int, int]] = [(ri, gi) for ri in range(n_rec) for gi in range(group_size)]

    for turn in range(1, max_turns + 1):
        if not active:
            break
        prompts: list[str] = []
        hdrs: list[str] = []
        turn_uses_patch: list[bool] = []
        turn_diags: list[tuple[str, str]] = []

        for ri, gi in active:
            rec = recs[ri]
            lin = lineages[ri][gi]
            parent = lin.nodes[cur_node_ids[ri][gi]]
            if turn == 1 and not metas[ri]["is_opt"]:
                user_txt = build_base_user_prompt(rec, parent.body)
                fb_lvl, diag = "L1_concise", ""
                use_patch = False
            else:
                gp = lin.nodes[parent.parent_id] if parent.parent_id else None
                use_patch = bool(allow_localized_patch and turn > 1 and parent.oracle.compile_ok)
                fb_lvl, diag = build_progressive_feedback(
                    parent,
                    parent=gp,
                    min_speedup_x=budget.min_speedup_x,
                    is_gpu=metas[ri]["is_kernel"],
                    localized_patch=use_patch,
                    profile_guided=True,
                )
                user_txt = build_base_user_prompt(rec, parent.body, include_body=False) + "\n\n" + diag
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_txt},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            hdrs.append(metas[ri]["hdr"])
            turn_uses_patch.append(use_patch)
            turn_diags.append((fb_lvl, diag))

        # ONE generate() for every active slot of every prompt. Full-body rows keep the
        # compiler-derived constraint + full budget even when other rows emit rigpatch.
        gen_start = time.perf_counter()
        p_list, c_list, m_list, raw_texts = _generate_batch_with_masks(
            model,
            tok,
            prompts,
            headers=hdrs,
            vocab_idx=vocab_idx,
            constrained_mode=constrained_mode,
            row_constrained=[not up for up in turn_uses_patch],
            row_max_new_tokens=[patch_max_new_tokens if up else max_new_tokens for up in turn_uses_patch],
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            record_masks=record_masks,
            max_gen_rows=max_gen_rows,
            **({"engine": engine} if engine is not None else {}),
        )
        if stats is not None:
            stats["generate_s"] += time.perf_counter() - gen_start
            stats["completion_tokens"] += sum(map(len, c_list))
            stats["prompt_tokens"] += sum(p.size(1) for p in p_list)
            # Counts alone miss same-length substitutions and near-tie flips.
            previous = stats.get("trajectory_sha256", "")
            payload = json.dumps([previous, prompts, c_list], separators=(",", ":"))
            stats["trajectory_sha256"] = hashlib.sha256(payload.encode()).hexdigest()

        # Apply patches/extract bodies and verify in parallel CPU pool
        eval_items: list[tuple[str, str, str, str, int, int, str | None]] = []
        for slot, (ri, gi) in enumerate(active):
            parent = lineages[ri][gi].nodes[cur_node_ids[ri][gi]]
            fn_params = metas[ri]["fn_params"]
            raw = raw_texts[slot]
            if turn_uses_patch[slot]:
                pa = apply_localized_patch(parent.body, raw, fn_params=fn_params)
                if not pa.ok or pa.patched_body is None:
                    eval_items.append((parent.body, "invalid", pa.raw_patch, "", 0, 0, pa.error))
                else:
                    eval_items.append(
                        (pa.patched_body, pa.edit_mode, pa.raw_patch, pa.unified_diff, pa.lines_changed, pa.lines_preserved, None)
                    )
            else:
                body, _closed = extract_rig_body(raw)
                cand = body or raw.strip()
                pa_d = apply_localized_patch(parent.body, f"```rig\n{cand}\n```", fn_params=fn_params)
                eval_items.append((cand, "full_rewrite", "", pa_d.unified_diff, pa_d.lines_changed, pa_d.lines_preserved, None))

        futs = {}
        for slot, item in enumerate(eval_items):
            ri, _gi = active[slot]
            cand_body, _emode, _ptxt, _ud, _lc, _lp, perr = item
            if perr is None:
                futs[slot] = pool.submit(
                    evaluate_task_candidate,
                    recs[ri],
                    cand_body,
                    rigc_bin=rigc_bin,
                    spirv_val_bin=spirv_val_bin,
                    budget=budget,
                    bench_repeats=3,
                )

        next_active: list[tuple[int, int]] = []
        for slot, item in enumerate(eval_items):
            ri, gi = active[slot]
            cand_body, emode, ptxt, ud, lc, lp, perr = item
            fb_lvl, diag = turn_diags[slot]
            if perr is not None:
                o_sum = OracleSummary(
                    compile_ok=False,
                    cases_total=base_oracles[ri].cases_total,
                    compile_error=f"Patch apply error: {perr}",
                    compile_error_code="patch_apply_error",
                    reason="patch_apply_error",
                )
                p_sum = PerfSummary(measured=False, reason="patch_apply_error")
            else:
                o_sum, p_sum = futs[slot].result()

            node = lineages[ri][gi].add_candidate(
                cur_node_ids[ri][gi],
                cand_body,
                o_sum,
                perf=p_sum,
                edit_mode=emode,
                patch_text=ptxt,
                unified_diff=ud,
                lines_changed=lc,
                lines_preserved=lp,
                prompt_tokens=int(p_list[slot].shape[1]),
                completion_tokens=len(c_list[slot]),
                feedback_level=fb_lvl,
                diagnostics_text=diag,
            )
            trajs[ri][gi].append(
                TurnRollout(
                    turn_idx=turn,
                    prompt_ids=p_list[slot],
                    comp_ids=c_list[slot],
                    step_masks=m_list[slot],
                    node_id=node.node_id,
                )
            )
            cur_node_ids[ri][gi] = node.node_id
            # Continue to Turn t+1 if terminal success not yet reached
            done = node.promoted if metas[ri]["is_opt"] else (node.oracle.oracle_ok and not node.alpha_equivalent_to_root)
            if not done:
                next_active.append((ri, gi))
        active = next_active

    # Assign trajectory-level discounted credit to every step in every trajectory!
    for ri in range(n_rec):
        is_opt_r = bool(metas[ri]["is_opt"])
        for gi in range(group_size):
            if not trajs[ri][gi]:
                continue
            lin = lineages[ri][gi]
            leaf_id = trajs[ri][gi][-1].node_id
            leaf_node = lin.nodes[leaf_id]
            leaf_ok = (
                leaf_node.promoted
                if is_opt_r
                else (
                    leaf_node.oracle.oracle_ok
                    and not leaf_node.alpha_equivalent_to_root
                    and not leaf_node.alpha_equivalent_to_parent
                )
            )
            credits = compute_trajectory_credit(lin, leaf_id, gamma=gamma)
            for tr_step, sc in zip(trajs[ri][gi], credits):
                tr_step.credit = sc.total_credit
                nd = lin.nodes[tr_step.node_id]
                par = lin.nodes[nd.parent_id] if nd.parent_id else lin.root
                tr_step.is_alpha_clone = bool(nd.alpha_equivalent_to_parent or nd.alpha_equivalent_to_root)
                tr_step.eligible_positive = is_step_eligible_positive(
                    nd,
                    par,
                    is_opt=is_opt_r,
                    leaf_succeeded=leaf_ok,
                )

    return [(lineages[ri], trajs[ri]) for ri in range(n_rec)]


def _rollout_multiturn_group(
    model: Any,
    tok: Any,
    rec: dict[str, Any],
    **kwargs: Any,
) -> tuple[list[CandidateLineage], list[list[TurnRollout]]]:
    """Single-prompt wrapper (P=1) kept for callers of the pre-batching API."""
    return _rollout_multiturn_groups(model, tok, [rec], **kwargs)[0]


def _backward_prompt_group(
    model: Any,
    trajs: list[list[TurnRollout]],
    *,
    args: argparse.Namespace,
    n_groups_total: int,
    mask_cache: OrderedDict[frozenset[int], tuple[torch.Tensor, dict[int, int]]],
    step_kls: list[float],
    bank: Any = None,
) -> int:
    """Accumulate the Dr. GRPO multi-turn loss of ONE prompt's group; return 1 if it had signal.

    Credits are centered per turn index within this prompt's `G` trajectories only (never across
    prompts of the same batch). `norm_denom` uses `n_groups_total = grad_accum * prompts_per_batch`
    so per-prompt gradient scale does not depend on how prompts are batched.
    """
    by_turn: dict[int, list[TurnRollout]] = {}
    for tr in trajs:
        for ts in tr:
            by_turn.setdefault(ts.turn_idx, []).append(ts)

    positive_gate = not bool(getattr(args, "no_positive_gate", False))
    turn_advs: list[tuple[list[TurnRollout], list[float]]] = []
    for _t_idx, items in sorted(by_turn.items()):
        advs = compute_gated_turn_advantages(
            [x.credit for x in items],
            eligible_positive=[x.eligible_positive for x in items],
            is_alpha_clone=[x.is_alpha_clone for x in items],
            positive_gate=positive_gate,
        )
        if advs is not None:
            turn_advs.append((items, advs))
    if not turn_advs:
        return 0

    norm_denom = float(args.max_new_tokens * args.group_size * n_groups_total * args.max_turns)
    if bank is not None:
        from rigai.rigtrain.loss import backward_batch, batches
        weighted = [(ts, adv) for items, advs in turn_advs for ts, adv in zip(items, advs)
                    if abs(adv) >= 1e-6 or args.beta_kl > 0]
        if weighted:
            values = [backward_batch(model, batch, args, norm_denom, bank)
                      for batch in batches(weighted, args.backward_tokens)]
            step_kls.extend(torch.cat(values).tolist())
        return 1
    for items, advs in turn_advs:
        for ts, adv in zip(items, advs):
            if abs(adv) < 1e-6 and args.beta_kl <= 0.0:
                continue
            p_len = int(ts.prompt_ids.shape[1])
            c_len = len(ts.comp_ids)
            full_ids = torch.cat(
                [ts.prompt_ids, torch.tensor([ts.comp_ids], device=model.device, dtype=ts.prompt_ids.dtype)],
                dim=1,
            )
            with torch.no_grad():
                model.eval()
                model.set_adapter("sft_ref")
                lp_ref_raw, _ = sequence_token_logprobs(model, full_ids, p_len, c_len)

            model.train()
            model.set_adapter("default")
            lp_cur_raw, lp_cur_masked = sequence_token_logprobs(
                model, full_ids, p_len, c_len, step_masks=ts.step_masks, mask_cache=mask_cache
            )
            lp_old = lp_cur_masked.detach()
            ratio = torch.exp((lp_cur_masked - lp_old).clamp(-10.0, 10.0))
            ratio_clip = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps)
            pg = torch.minimum(ratio * adv, ratio_clip * adv)
            kl = kl_schulman_k3(lp_cur_raw, lp_ref_raw)
            loss_i = -(pg - args.beta_kl * kl).sum() / norm_denom
            loss_i.backward()
            step_kls.append(float(kl.mean().item()))
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="v7.3 Trajectory-Level Credit Multi-Turn Constrained Dr. GRPO RLVR")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--expected-base-fingerprint", required=True)
    ap.add_argument("--rlvr-bank", type=Path, required=True)
    ap.add_argument("--rigc-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.85, help="Trajectory-level credit discount factor")
    ap.add_argument("--allow-localized-patch", action="store_true", help="Use localized rigpatch edits on compiling Turn 2+ states")
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.03)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument(
        "--prompts-per-batch",
        type=int,
        default=1,
        help="Prompts rolled out together per grad-accum micro-step: P*G rows share ONE generate() call "
        "(e.g. 2..4 on an A100-40GB). Prompts per optimizer step = grad_accum * P.",
    )
    ap.add_argument(
        "--eval-prompts-per-batch",
        type=int,
        default=0,
        help="Val prompts per batched greedy rollout (0 = same as --prompts-per-batch). Use 1 for "
        "bit-comparable greedy evals vs. pre-batching runs (left-padded batches can flip near-ties).",
    )
    ap.add_argument("--patch-max-new-tokens", type=int, default=512, help="Token budget for rigpatch rows")
    ap.add_argument(
        "--max-gen-rows",
        type=int,
        default=0,
        help="Cap rows per generate() call (0 = no cap); larger batches are chunked to bound KV-cache VRAM.",
    )
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=14)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--constrained-mode", choices=["none", "opcode_only", "opcode_type_ssa"], default="opcode_type_ssa")
    ap.add_argument("--prompt-version", choices=["v3_compact", "v3_wave3"], default="v3_compact")
    ap.add_argument("--opt-pair-ratio", type=float, default=0.5)
    ap.add_argument(
        "--exclude-families",
        default="",
        help="Comma-separated train families to exclude (e.g. high baseline-similarity opt families).",
    )
    ap.add_argument(
        "--no-positive-gate",
        action="store_true",
        help="Disable DAPO-style zero-winner dynamic filtering & alpha-clone positive-advantage clamp.",
    )
    ap.add_argument("--quant-4bit", action="store_true")
    ap.add_argument("--rigtrain", action="store_true", help="Use Qwen2 graph decode and streamed batched GRPO")
    ap.add_argument("--hf-rollouts", action="store_true", help="Keep HF generation with RigTrain backward")
    ap.add_argument("--draft-tokens", type=int, default=1, help="Target-verified prompt lookup block size (1 disables)")
    ap.add_argument("--eval-draft-tokens", type=int, help="Separate greedy block size, up to 64")
    ap.add_argument("--compiler-drafts", action="store_true", help="Fill singleton Rig masks in draft blocks")
    ap.add_argument("--parallel-drafts", action="store_true", help="Sample all tentative prefixes together (changes RNG order)")
    ap.add_argument("--rig-drafts", type=Path, help="SFT training JSONL for SSA-renamed block proposals")
    ap.add_argument("--backward-tokens", type=int, default=4096, help="Padded tokens per RigTrain microbatch")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Avoid layer recomputation if VRAM permits")
    ap.add_argument("--fp16-base", action="store_true", help="Load FP16 base on pre-Ampere devices")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    if args.hf_rollouts and not args.rigtrain:
        ap.error("--hf-rollouts requires --rigtrain")
    blocks = (args.draft_tokens, args.eval_draft_tokens if args.eval_draft_tokens is not None else 1)
    if min(blocks) < 1 or max(blocks) > 64:
        ap.error("Draft block sizes must be between 1 and 64")
    if max(blocks) > 1 and (not args.rigtrain or args.hf_rollouts):
        ap.error("Drafting requires --rigtrain graph rollouts")
    if (args.rig_drafts or args.compiler_drafts) and max(blocks) == 1:
        ap.error("Proposal sources need a draft block larger than one")
    if args.parallel_drafts and args.draft_tokens == 1:
        ap.error("Parallel sampling requires --draft-tokens above one")
    if args.rigtrain and args.quant_4bit:
        ap.error("RigTrain requires dense Qwen2 LoRA")
    if args.fp16_base and (args.quant_4bit or torch.cuda.get_device_capability()[0] >= 8):
        ap.error("--fp16-base requires a dense model and a pre-Ampere GPU")
    if args.backward_tokens < 1 or args.max_gen_rows < 0:
        ap.error("Invalid token or generation row limit")
    if args.prompts_per_batch < 1:
        ap.error("--prompts-per-batch must be >= 1")
    eval_ppb = args.eval_prompts_per_batch if args.eval_prompts_per_batch > 0 else args.prompts_per_batch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    spirv_val_bin = shutil.which("spirv-val")

    excluded_fams = {f.strip() for f in args.exclude_families.split(",") if f.strip()}
    train_tasks: list[dict[str, Any]] = []
    val_by_fam: dict[str, list[dict[str, Any]]] = {}
    for ln in args.rlvr_bank.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec["fn_name"].lower().startswith("riginfer_"):
            raise RuntimeError(f"Eval leakage blocked: {rec['fn_name']}")
        if rec.get("split") == "val":
            val_by_fam.setdefault(rec["family"], []).append(rec)
        elif rec.get("family") not in excluded_fams:
            train_tasks.append(rec)

    train_fams = {r["family"] for r in train_tasks}
    val_fams = set(val_by_fam.keys())
    assert train_fams.isdisjoint(val_fams), f"Train/Val overlap: {train_fams & val_fams}"

    val_tasks: list[dict[str, Any]] = []
    per_vf = max(1, args.eval_n // max(1, len(val_fams)))
    for fam in sorted(val_fams):
        val_tasks.extend(val_by_fam[fam][:per_vf])

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    if args.quant_4bit:
        from transformers import BitsAndBytesConfig
        import bitsandbytes as bnb

        fp = compute_dir_backbone_fingerprint(args.base_model)
        got_sha = fp["backbone_sha256"]
        if got_sha != args.expected_base_fingerprint:
            raise RuntimeError(f"FINGERPRINT MISMATCH: got={got_sha} expected={args.expected_base_fingerprint}")
        compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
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
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=torch.float16 if args.fp16_base else torch.bfloat16,
            device_map={"": 0} if args.rigtrain else "auto",
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        fp = compute_torch_backbone_fingerprint(base_model)
        got_sha = fp["backbone_sha256"]
        if got_sha != args.expected_base_fingerprint:
            raise RuntimeError(f"FINGERPRINT MISMATCH: got={got_sha} expected={args.expected_base_fingerprint}")

    if args.rigtrain:
        from rigai.weight_fingerprint import verify_adapter_base_fingerprint

        verify_adapter_base_fingerprint(base_model, args.init_adapter, allow_missing=True)
    model = PeftModel.from_pretrained(base_model, args.init_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(args.init_adapter, adapter_name="sft_ref", is_trainable=False)
    model.set_adapter("default")
    model.enable_input_require_grads()
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    if args.quant_4bit:
        import bitsandbytes as bnb
        optim = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    else:
        optim = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    # Always built (~0.1s): even with --constrained-mode none the processor provides per-row token
    # budgets and fence-close early stop for batched rows (rows then carry no grammar masks).
    vocab_idx = build_vocab_index_from_hf_tokenizer(tok)
    mask_cache: OrderedDict[frozenset[int], tuple[torch.Tensor, dict[int, int]]] = OrderedDict()
    engine = bank = None
    if args.rigtrain:
        from rigai.rigtrain.decode import RolloutEngine
        from rigai.rigtrain.grammar import MaskBank
        if not args.hf_rollouts:
            from rigai.rigtrain.templates import RigTemplates

            templates = RigTemplates.load(args.rig_drafts, tok) if args.rig_drafts else None
            engine = RolloutEngine(model, vocab_idx, block=args.draft_tokens,
                                   eval_block=args.eval_draft_tokens, templates=templates,
                                   compiler_drafts=args.compiler_drafts, parallel_drafts=args.parallel_drafts)
        bank = engine.bank if engine else MaskBank(model.config.vocab_size, model.device)
    budget = BudgetCap(max_iterations=args.max_turns)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_rows = args.group_size * max(args.prompts_per_batch, eval_ppb)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(4, min(n_rows, os.cpu_count() or 4)))
    rollout_kw: dict[str, Any] = dict(
        max_turns=args.max_turns,
        allow_localized_patch=args.allow_localized_patch,
        vocab_idx=vocab_idx,
        constrained_mode=args.constrained_mode,
        max_new_tokens=args.max_new_tokens,
        gamma=args.gamma,
        rigc_bin=args.rigc_bin,
        spirv_val_bin=spirv_val_bin,
        budget=budget,
        pool=pool,
        patch_max_new_tokens=args.patch_max_new_tokens,
        max_gen_rows=args.max_gen_rows,
        system_prompt=system_prompt_for_version(args.prompt_version),
        engine=engine,
    )

    rng = random.Random(args.seed + 11)
    train_opt = [t for t in train_tasks if t.get("is_optimization_pair")]
    train_fresh = [t for t in train_tasks if not t.get("is_optimization_pair")]
    rng.shuffle(train_opt)
    rng.shuffle(train_fresh)
    cur_opt = 0
    cur_fresh = 0

    metrics_log: list[dict[str, Any]] = []
    eval_log: list[dict[str, Any]] = []
    best_eval_key = (-1, -1.0, -1.0)

    def _eval_rank_key(ev: dict[str, Any]) -> tuple[Any, ...]:
        return (
            ev["tasks_parity_achieved"],
            ev["verified_improvements_total"],
            ev["best_cases_passed"],
            ev["repair_success_rate"],
            ev["correctness_retention_rate"],
            ev["compile_count"],
            -ev["alpha_clones"],
        )

    started = time.perf_counter()

    def _flush_metrics() -> None:
        report = {
            "fingerprint": got_sha, "steps": metrics_log, "evals": eval_log,
            "loop_wall_s": time.perf_counter() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "block_forwards": engine.blocks if engine else None,
            "draft_stats": engine.draft_stats if engine else None,
        }
        (args.out_dir / "v73_rlvr_metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    def run_eval(step_n: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        stats = {"generate_s": 0.0, "completion_tokens": 0, "prompt_tokens": 0}
        eval_lins: list[CandidateLineage] = []
        for s in range(0, len(val_tasks), eval_ppb):
            for lins, _ in _rollout_multiturn_groups(
                model,
                tok,
                val_tasks[s : s + eval_ppb],
                group_size=1,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                record_masks=False,
                stats=stats,
                **rollout_kw,
            ):
                eval_lins.extend(lins)
        m = compute_engineering_metrics(eval_lins)
        non_root = [n for lin in eval_lins for nid, n in lin.nodes.items() if nid != "c0"]
        compile_count = sum(1 for n in non_root if n.oracle.compile_ok)
        alpha_clones = sum(1 for n in non_root if n.alpha_equivalent_to_parent)
        best_cases_passed = sum(
            max((n.oracle.cases_passed for nid, n in lin.nodes.items() if nid != "c0"), default=0)
            for lin in eval_lins
        )
        out = {
            "step": step_n,
            **stats,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "compile_count": compile_count,
            "total_candidates": len(non_root),
            "best_cases_passed": best_cases_passed,
            "alpha_clones": alpha_clones,
            **m.to_dict(),
        }
        return out

    try:
        ev0 = run_eval(0)
        eval_log.append(ev0)
        best_eval_key = _eval_rank_key(ev0)
        save_adapter_with_fp(model, tok, args.out_dir / "adapter_best", fp)
        _flush_metrics()
        print(f"[v7.3 EVAL step 0/{args.steps}] {json.dumps(ev0)}", flush=True)

        optim.zero_grad(set_to_none=True)
        for step in range(1, args.steps + 1):
            t_s = time.perf_counter()
            step_lins: list[CandidateLineage] = []
            step_kls: list[float] = []
            active_groups = 0
            stats = {"generate_s": 0.0, "completion_tokens": 0, "prompt_tokens": 0, "backward_s": 0.0}

            P = args.prompts_per_batch
            n_groups_total = args.grad_accum * P
            for ga in range(args.grad_accum):
                batch_recs: list[dict[str, Any]] = []
                for pj in range(P):
                    # Same sampling rule as before with the flat prompt index (P=1 => identical stream).
                    j = ga * P + pj
                    pick_opt = bool(train_opt) and (not train_fresh or (j % 2 == 0 and rng.random() < args.opt_pair_ratio * 2.0))
                    if pick_opt:
                        if cur_opt >= len(train_opt):
                            rng.shuffle(train_opt)
                            cur_opt = 0
                        batch_recs.append(train_opt[cur_opt])
                        cur_opt += 1
                    else:
                        if cur_fresh >= len(train_fresh):
                            rng.shuffle(train_fresh)
                            cur_fresh = 0
                        batch_recs.append(train_fresh[cur_fresh])
                        cur_fresh += 1

                group_results = _rollout_multiturn_groups(
                    model,
                    tok,
                    batch_recs,
                    group_size=args.group_size,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    record_masks=(args.constrained_mode != "none"),
                    stats=stats,
                    **rollout_kw,
                )
                for lins, _ in group_results:
                    step_lins.extend(lins)

                # Per-prompt Dr. GRPO backward (advantages are centered within each prompt's group).
                _set_use_cache(model, False)
                if not args.no_grad_ckpt:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                backward_start = time.perf_counter()
                for _lins, trajs in group_results:
                    active_groups += _backward_prompt_group(
                        model,
                        trajs,
                        args=args,
                        n_groups_total=n_groups_total,
                        mask_cache=mask_cache,
                        step_kls=step_kls,
                        bank=bank,
                    )
                stats["backward_s"] += time.perf_counter() - backward_start

            if active_groups > 0:
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, 1.0, error_if_nonfinite=args.rigtrain or args.fp16_base
                )
                optim.step()
            optim.zero_grad(set_to_none=True)

            torch.cuda.synchronize()
            sm = compute_engineering_metrics(step_lins)
            step_non_root = [n for lin in step_lins for nid, n in lin.nodes.items() if nid != "c0"]
            step_clones = sum(1 for n in step_non_root if n.alpha_equivalent_to_parent or n.alpha_equivalent_to_root)
            row = {
                "step": step,
                "active_groups": active_groups,
                **stats,
                "groups_total": n_groups_total,
                "prompts_per_batch": P,
                "alpha_clones": step_clones,
                "total_candidates": len(step_non_root),
                "compile_count": sum(n.oracle.compile_ok for n in step_non_root),
                "mean_kl": round(sum(step_kls) / max(1, len(step_kls)), 5) if step_kls else 0.0,
                "elapsed_s": round(time.perf_counter() - t_s, 1),
                **sm.to_dict(),
            }
            metrics_log.append(row)
            _flush_metrics()
            print(
                f"step {step}/{args.steps} | ver_imp={sm.verified_improvements_total} "
                f"repair_sr={sm.repair_success_rate:.2f} ret={sm.correctness_retention_rate:.2f} "
                f"clones={step_clones}/{len(step_non_root)} "
                f"active={active_groups}/{n_groups_total} kl={row['mean_kl']:.4f} ({row['elapsed_s']}s)",
                flush=True,
            )

            if args.save_every > 0 and step % args.save_every == 0:
                save_adapter_with_fp(model, tok, args.out_dir / f"adapter_step{step}", fp)

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
                ev = run_eval(step)
                eval_log.append(ev)
                cur_key = _eval_rank_key(ev)
                tag = ""
                if cur_key > best_eval_key:
                    best_eval_key = cur_key
                    save_adapter_with_fp(model, tok, args.out_dir / "adapter_best", fp)
                    tag = " *NEW BEST*"
                print(f"[v7.3 EVAL step {step}/{args.steps}] {json.dumps(ev)}{tag}", flush=True)
                _flush_metrics()

        save_adapter_with_fp(model, tok, args.out_dir / "adapter_final", fp)
        _flush_metrics()
        print(f"[v7.3 MULTI-TURN RLVR DONE] Saved to {args.out_dir}", flush=True)
    finally:
        pool.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
