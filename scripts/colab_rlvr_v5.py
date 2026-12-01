#!/usr/bin/env python3
"""Phase 2 Post-Training Suite: On-Policy Student RLEF Mining + AZR-Calibrated Dr. GRPO / EGCA / OG-OPSD.

Runs over the executable `rig_rft_problem_bank.jsonl` (thousands of independent-oracle-backed
problems across all 7 coding domains, 0% overlap with eval_dev_v3 / eval_holdout_v3):

Modes:
  1. `mine-rlef`:
     Runs batched vLLM inference with a trained student checkpoint on the executable problem bank,
     verifies attempt-1 rollouts via real `rigc --stack-guard` + native ELF / `cpu_dispatch` oracles,
     captures REAL on-policy student compile & oracle failures, and produces verified attempt-2
     `RLEF` repair training trajectories using either known bank solutions or a teacher model.
  2. `rlvr`:
     Runs AZR-calibrated Dr. GRPO (zero-mean group advantage, no std-division / length bias) +
     EGCA SSA-line credit assignment + Oracle-Guided Privileged Rescue (`OG-OPSD`) on 0/G groups +
     conciseness shaping among passing rollouts + periodic clarify-margin anchor preservation.
     Works with both Qwen2.5-Coder and Qwen3 (`--no-think`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from colab_rft_distill import (  # noqa: E402
    PROMPT_VERSION,
    ExecutableProblem,
    _make_problem_ctx,
    _prob_to_dict,
    _render_problem_file,
    _run_problem_oracle,
    verify_candidate_worker,
)
from rigai.compiler import (  # noqa: E402
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    inspect_map,
    verify_map_scope,
)
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3  # noqa: E402
from rigai.protocol import RepairFeedback, ScopeSpec, TokenUsage  # noqa: E402
from rigai.rig_source import RigSourceError, replace_function_body  # noqa: E402
from rigai.tasks_v3_common import default_stub_for  # noqa: E402
from rigai.workers import build_worker_messages, parse_worker_text  # noqa: E402


def _dict_to_prob(d: dict[str, Any]) -> ExecutableProblem:
    assert d["fn_name"] not in FORBIDDEN_EVAL_NAMES_V3, f"Eval leak blocked: {d['fn_name']}"
    return ExecutableProblem(
        prob_id=d["prob_id"],
        family=d["family"],
        fn_name=d["fn_name"],
        params=[tuple(x) for x in d["params"]],
        ret=d["ret"],
        effects=tuple(d["effects"]),
        contract=d["contract"],
        acceptance_desc=d["acceptance_desc"],
        oracle_kind=d["oracle_kind"],
        oracle_payload=d["oracle_payload"],
        imports=tuple(d.get("imports", ())),
        neighbors_source=d.get("neighbors_source", ""),
        helper_signatures=tuple(d.get("helper_signatures", ())),
        is_kernel=bool(d.get("is_kernel", False)),
        workgroup=tuple(d["workgroup"]) if d.get("workgroup") else None,
    )


def load_bank(bank_path: Path) -> list[ExecutableProblem]:
    probs: list[ExecutableProblem] = []
    with bank_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                probs.append(_dict_to_prob(json.loads(line)))
    return probs


def load_verified_solutions(rft_paths: list[Path]) -> dict[str, str]:
    """Map fn_name -> shortest oracle-verified Rig body from RFT/RLEF outputs."""
    best: dict[str, str] = {}
    for rp in rft_paths:
        if not rp.is_file():
            continue
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                fn = rec.get("fn_name", "")
                body = rec.get("body", "").strip()
                if not fn or not body or body.startswith("CLARIFY:"):
                    continue
                if fn not in best or len(body) < len(best[fn]):
                    best[fn] = body
    return best


def run_mine_rlef(args: argparse.Namespace) -> int:
    """Mine authentic on-policy student failures -> verified attempt-2 RLEF repair dataset."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    problems = load_bank(Path(args.bank))
    known_sols = load_verified_solutions([Path(p) for p in args.ref_rft if p])
    print(f"[mine-rlef] Bank={len(problems)} problems | known verified solutions={len(known_sols)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    extra_chat: dict[str, Any] = {"enable_thinking": False} if args.no_think else {}

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=4096,
        trust_remote_code=False,
    )

    ctxs_1 = [_make_problem_ctx(p, default_stub_for(p.ret), attempt=1) for p in problems]
    prompts_1 = [
        tok.apply_chat_template(
            build_worker_messages(ctx, raw_output=False, prompt_version=PROMPT_VERSION),
            tokenize=False,
            add_generation_prompt=True,
            **extra_chat,
        )
        for ctx in ctxs_1
    ]

    out_g = llm.generate(prompts_1, SamplingParams(temperature=0.0, max_tokens=512, n=1))
    out_s = llm.generate(prompts_1, SamplingParams(temperature=0.65, top_p=0.95, max_tokens=512, n=max(1, args.k_rollouts - 1)))

    p_dicts = [_prob_to_dict(p) for p in problems]
    jobs: list[tuple[dict[str, Any], str, str]] = []
    meta: list[tuple[int, int]] = []
    for pi in range(len(problems)):
        cands = [out_g[pi].outputs[0].text] + [o.text for o in out_s[pi].outputs]
        for ci, txt in enumerate(cands):
            jobs.append((p_dicts[pi], txt, str(rigc_bin)))
            meta.append((pi, ci))

    workers = min(args.workers, os.cpu_count() or 8)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        res_1 = list(ex.map(verify_candidate_worker, jobs, chunksize=16))

    # Gather pass statistics (for AZR difficulty frontier!) and on-policy failures
    prob_stats: dict[int, list[bool]] = {}
    rlef_records: list[dict[str, Any]] = []
    seen_fail: dict[int, int] = {}
    student_passes_by_prob: dict[int, list[str]] = {}
    for (pi, ci), r in zip(meta, res_1):
        prob_stats.setdefault(pi, []).append(bool(r["passed"]))
        if r["passed"] and r["body"]:
            student_passes_by_prob.setdefault(pi, []).append(r["body"].strip())

    for (pi, ci), r in zip(meta, res_1):
        if r["passed"] or r["feedback"] is None or not r["body"]:
            continue
        if seen_fail.get(pi, 0) >= args.max_repairs_per_prob:
            continue
        p = problems[pi]
        # Best verified target body: prefer known RFT/teacher solution, else shortest student pass!
        target_body = known_sols.get(p.fn_name)
        if not target_body and pi in student_passes_by_prob:
            target_body = min(student_passes_by_prob[pi], key=len)
        if not target_body:
            continue
        if target_body.strip() == r["body"].strip():
            continue

        fb_d = r["feedback"]
        fb = RepairFeedback(
            kind=fb_d["kind"],
            summary=fb_d["summary"],
            diagnostic=fb_d.get("diagnostic"),
            source_excerpt=fb_d.get("source_excerpt"),
            failing_input=fb_d.get("failing_input"),
            expected=fb_d.get("expected"),
            actual=fb_d.get("actual"),
            failed_body=fb_d.get("failed_body") or r["body"],
            error_slice=fb_d.get("error_slice"),
        )
        ctx2 = _make_problem_ctx(p, default_stub_for(p.ret), attempt=2, feedback=fb)
        msgs2 = build_worker_messages(ctx2, raw_output=False, prompt_version=PROMPT_VERSION)
        rlef_records.append({
            "family": p.family,
            "subkind": f"student_rlef_{r['kind']}",
            "fn_name": p.fn_name,
            "messages": msgs2 + [{"role": "assistant", "content": f"```rig\n{target_body}\n```"}],
            "body": target_body,
        })
        seen_fail[pi] = seen_fail.get(pi, 0) + 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in rlef_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_pass1 = sum(1 for pi, ps in prob_stats.items() if ps and ps[0])
    n_azr = sum(1 for ps in prob_stats.values() if 0.15 <= (sum(ps) / len(ps)) <= 0.85)
    print(
        f"[mine-rlef DONE] greedy pass@1={n_pass1}/{len(problems)} ({100.0 * n_pass1 / max(1, len(problems)):.1f}%) "
        f"| AZR sweet-spot problems={n_azr} | mined {len(rlef_records)} verified on-policy student RLEF repairs -> {out_path}",
        flush=True,
    )
    return 0


def _score_bank_rollout(
    p: ExecutableProblem,
    raw_text: str,
    rigc_bin: Path,
    conciseness_weight: float = 0.12,
) -> tuple[float, int | None, str]:
    """Score one rollout on an ExecutableProblem; return (reward, err_body_line_1based, tag)."""
    cand = parse_worker_text(raw_text, TokenUsage())
    if cand.kind != "patch" or not cand.body:
        return 0.0, None, "non_patch"

    stub_src = _render_problem_file(p, default_stub_for(p.ret))
    try:
        patched_src, norm_body = replace_function_body(stub_src, p.fn_name, cand.body)
    except RigSourceError:
        return 0.05, None, "scope_error"

    with tempfile.TemporaryDirectory(prefix="rigai_rl5_") as tmp:
        tmp_dir = Path(tmp)
        fname = f"{p.prob_id}.rig"
        fpath = tmp_dir / fname
        fpath.write_text(patched_src, encoding="utf-8")
        entry = ensure_entry_wrapper(tmp_dir, fpath)
        comp = compile_rig(rigc_bin, entry, tmp_dir / "bin", stack_guard=True, timeout_s=5.0)
        if not comp.ok:
            err_line: int | None = None
            if comp.diagnostic and isinstance(comp.diagnostic.get("line"), int):
                header_lines = stub_src.split("{", 1)[0].count("\n") + 1
                rel = comp.diagnostic["line"] - header_lines
                if rel >= 1:
                    err_line = rel
            return 0.15, err_line, f"compile:{comp.diagnostic.get('err') if comp.diagnostic else 'err'}"

        pmap = inspect_map(rigc_bin, entry, timeout_s=5.0)
        sc = ScopeSpec(
            p.fn_name, tuple(t for _, t in p.params), p.ret, p.effects, is_kernel=p.is_kernel,
        )
        if verify_map_scope(pmap, sc) is not None:
            return 0.20, None, "map_scope_err"

        try:
            ores = _run_problem_oracle(p, rigc_bin, fpath, fname)
        except Exception:
            return 0.45, None, "runtime_err"

    if not ores.passed:
        return 0.50, None, f"oracle:{ores.failure_kind}"

    n_lines = max(1, len([ln for ln in norm_body.splitlines() if ln.strip()]))
    concise = max(0.0, min(1.0, (28.0 - n_lines) / 22.0))
    return 1.50 + conciseness_weight * concise, None, "pass"


def _egca_weights(tok: Any, comp_ids: list[int], err_line: int | None, adv: float) -> list[float]:
    n = len(comp_ids)
    if err_line is None or adv >= 0.0:
        return [1.0] * n
    w = [1.0] * n
    cur_line = 0
    in_fence = False
    for i, tid in enumerate(comp_ids):
        piece = tok.decode([tid], skip_special_tokens=False)
        if "```" in piece:
            in_fence = not in_fence
            w[i] = 0.3
            if in_fence and "\n" in piece:
                cur_line += piece.count("\n")
            continue
        if in_fence:
            if cur_line == err_line:
                w[i] = 2.0
            elif cur_line < err_line:
                w[i] = 0.4
            else:
                w[i] = 0.15
            if "\n" in piece:
                cur_line += piece.count("\n")
    return w


def run_rlvr(args: argparse.Namespace) -> int:
    """AZR-Calibrated Dr. GRPO + EGCA + OG-OPSD Privileged Rescue over executable bank."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    problems = load_bank(Path(args.bank))
    known_sols = load_verified_solutions([Path(p) for p in args.ref_rft if p])
    rng = random.Random(args.seed)
    rng.shuffle(problems)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    extra_chat: dict[str, Any] = {"enable_thinking": False} if args.no_think else {}

    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
    )
    if args.init_adapter:
        from peft import PeftModel
        print(f"[RLVR-v5] Merging init adapter {args.init_adapter} into base...", flush=True)
        base = PeftModel.from_pretrained(base, args.init_adapter).merge_and_unload()
    base.config.use_cache = False
    if args.full_bf16:
        model = base
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        if args.grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0, fused=True)
    device = torch.device("cuda")

    # Optional clarify anchor samples (prevent any clarify drift during RLVR!)
    clarify_anchors: list[dict[str, Any]] = []
    if args.clarify_anchor_jsonl and Path(args.clarify_anchor_jsonl).is_file():
        with Path(args.clarify_anchor_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("subkind") in ("clarify", "implement") and len(clarify_anchors) < 256:
                    if rec.get("subkind") == "clarify" or rng.random() < 0.04:
                        clarify_anchors.append(rec)
    print(
        f"[RLVR-v5] model={args.model} | bank={len(problems)} | ref_sols={len(known_sols)} "
        f"| clarify_anchors={len(clarify_anchors)} | steps={args.steps} | G={args.group_size} | lr={args.lr}",
        flush=True,
    )

    t0 = time.perf_counter()
    pass_hist: list[float] = []
    rescue_steps = 0
    grpo_steps = 0
    skipped_easy = 0

    for step in range(1, args.steps + 1):
        p = problems[(step - 1) % len(problems)]
        ctx = _make_problem_ctx(p, default_stub_for(p.ret), attempt=1)
        msgs = build_worker_messages(ctx, raw_output=False, prompt_version=PROMPT_VERSION)
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra_chat)
        enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        p_len = int(enc["input_ids"].shape[1])

        # Batched on-policy rollout generation (G candidates)
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=enc["input_ids"].repeat(args.group_size, 1),
                attention_mask=enc["attention_mask"].repeat(args.group_size, 1),
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        model.config.use_cache = False
        model.train()

        comp_seqs: list[list[int]] = []
        raw_texts: list[str] = []
        for gi in range(args.group_size):
            c_ids = gen_ids[gi, p_len:].tolist()
            # Trim trailing pad tokens
            while c_ids and c_ids[-1] == tok.pad_token_id and (len(c_ids) > 1 and c_ids[-2] == tok.pad_token_id):
                c_ids.pop()
            comp_seqs.append(c_ids)
            raw_texts.append(tok.decode(c_ids, skip_special_tokens=True))

        # Score all G rollouts in parallel against real rigc + native oracle
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.group_size, 8)) as tex:
            scores = list(tex.map(lambda txt: _score_bank_rollout(p, txt, rigc_bin, args.conciseness_weight), raw_texts))
        rewards = [s[0] for s in scores]
        err_lines = [s[1] for s in scores]
        tags = [s[2] for s in scores]
        n_pass = sum(1 for t in tags if t == "pass")
        pass_hist.append(n_pass / args.group_size)

        opt.zero_grad(set_to_none=True)
        mean_r = sum(rewards) / len(rewards)
        max_r = max(rewards)
        min_r = min(rewards)
        step_mode = "skip"
        loss_val = 0.0

        # Case A: Mixed group (AZR learning frontier!) -> Dr. GRPO + EGCA!
        if (max_r - min_r) > 1e-4:
            grpo_steps += 1
            step_mode = "drgrpo"
            total_loss = torch.tensor(0.0, device=device)
            p_ids_list = enc["input_ids"][0].tolist()
            for gi in range(args.group_size):
                adv = rewards[gi] - mean_r  # Dr. GRPO: zero-mean, NO std division!
                if abs(adv) < 1e-5 or not comp_seqs[gi]:
                    continue
                c_ids = comp_seqs[gi]
                full = torch.tensor([p_ids_list + c_ids], dtype=torch.long, device=device)
                n_c = len(c_ids)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=full[:, :-1], logits_to_keep=n_c).logits[0].float()
                lp = F.log_softmax(logits, dim=-1)
                tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
                tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                if args.use_egca:
                    tw = torch.tensor(_egca_weights(tok, c_ids, err_lines[gi], adv), dtype=torch.float32, device=device)
                else:
                    tw = torch.ones(n_c, dtype=torch.float32, device=device)
                # Dr. GRPO constant normalizer (no length bias!)
                seq_loss = -(adv * (tok_lp * tw).sum()) / float(args.max_new_tokens * args.group_size)
                seq_loss.backward()
                loss_val += float(seq_loss.item())
        # Case B: 0/G pass AND we have an oracle-verified reference body -> OG-OPSD Privileged Rescue!
        elif n_pass == 0 and args.use_opsd_rescue and p.fn_name in known_sols:
            rescue_steps += 1
            step_mode = "opsd_rescue"
            ref_ans = f"```rig\n{known_sols[p.fn_name]}\n```"
            full_txt = tok.apply_chat_template(
                msgs + [{"role": "assistant", "content": ref_ans}],
                tokenize=False,
                add_generation_prompt=False,
                **extra_chat,
            )
            f_ids = tok(full_txt, add_special_tokens=False)["input_ids"]
            n_c = len(f_ids) - p_len
            if n_c > 0 and len(f_ids) <= 1536:
                full = torch.tensor([f_ids], dtype=torch.long, device=device)
                tgt = full[0, p_len:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=full[:, :-1], logits_to_keep=n_c).logits[0].float()
                loss = args.opsd_weight * F.cross_entropy(logits, tgt)
                loss.backward()
                loss_val = float(loss.item())
        else:
            skipped_easy += 1

        # Periodic clarify/clear anchor preservation (prevents clarify drift during RL!)
        if clarify_anchors and (step % 8 == 0):
            anc = rng.choice(clarify_anchors)
            a_prompt = tok.apply_chat_template(anc["messages"][:-1], tokenize=False, add_generation_prompt=True, **extra_chat)
            a_full = tok.apply_chat_template(anc["messages"], tokenize=False, add_generation_prompt=False, **extra_chat)
            ap_ids = tok(a_prompt, add_special_tokens=False)["input_ids"]
            af_ids = tok(a_full, add_special_tokens=False)["input_ids"]
            an_c = len(af_ids) - len(ap_ids)
            if an_c > 0 and len(af_ids) <= 1536:
                af_t = torch.tensor([af_ids], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a_logits = model(input_ids=af_t[:, :-1], logits_to_keep=an_c).logits[0].float()
                a_loss = 0.25 * F.cross_entropy(a_logits, af_t[0, len(ap_ids):])
                a_loss.backward()

        if step_mode != "skip" or (clarify_anchors and step % 8 == 0):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 10 == 0 or step == args.steps:
            recent = sum(pass_hist[-20:]) / max(1, len(pass_hist[-20:]))
            print(
                f"step {step:03d}/{args.steps} | fam={p.family:14s} | pass={n_pass}/{args.group_size} "
                f"| recent_pass={100*recent:5.1f}% | mode={step_mode:11s} | r=[{min_r:.2f},{max_r:.2f}] "
                f"| grpo={grpo_steps} rescue={rescue_steps} skip={skipped_easy} | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    # Save LoRA adapter (if LoRA) + merged BF16 HF checkpoint!
    merged_dir = out_dir / "merged_hf"
    if args.full_bf16:
        model.save_pretrained(merged_dir, safe_serialization=True)
    else:
        ad_dir = out_dir / "adapter"
        model.save_pretrained(ad_dir)
        tok.save_pretrained(ad_dir)
        if not args.skip_merge:
            merged = model.merge_and_unload()
            merged.save_pretrained(merged_dir, safe_serialization=True)
    if not args.skip_merge or args.full_bf16:
        tok.save_pretrained(merged_dir)

    summary = {
        "model": args.model,
        "steps": args.steps,
        "grpo_steps": grpo_steps,
        "opsd_rescue_steps": rescue_steps,
        "skipped_easy": skipped_easy,
        "final_20_pass_rate": round(sum(pass_hist[-20:]) / max(1, len(pass_hist[-20:])), 4),
        "merged_dir": str(merged_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "rlvr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("RLVR-V5 DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("mine-rlef", "rlvr"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--ref-rft", nargs="*", default=[])
    ap.add_argument("--out", default="/content/student_rlef_v5.jsonl")
    ap.add_argument("--out-dir", default="/content/rlvr_v5_out")
    ap.add_argument("--rigc-bin", default="")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--k-rollouts", type=int, default=3)
    ap.add_argument("--max-repairs-per-prob", type=int, default=1)
    ap.add_argument("--workers", type=int, default=32)
    # RLVR args
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--init-adapter", default="", help="Optional SFT LoRA adapter dir to merge before RLVR")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--skip-merge", action="store_true", help="Save only RLVR adapter (fast transfer)")
    ap.add_argument("--full-bf16", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--use-egca", action="store_true")
    ap.add_argument("--use-opsd-rescue", action="store_true")
    ap.add_argument("--opsd-weight", type=float, default=0.35)
    ap.add_argument("--conciseness-weight", type=float, default=0.12)
    ap.add_argument("--clarify-anchor-jsonl", default="")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.mode == "mine-rlef":
        return run_mine_rlef(args)
    return run_rlvr(args)


if __name__ == "__main__":
    sys.exit(main())
