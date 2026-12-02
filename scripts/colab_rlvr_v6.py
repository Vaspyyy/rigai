#!/usr/bin/env python3
"""Phase 4 Milestone 2 (§8.3 Solver-Bridged RLVR):
Dr. GRPO + Async CPU RigSolver/RigSketch Rescue + Clipped DPO/OPSD Token-Contrast Loss
over `Rig-Wire` + Unified Wave 2 `rigc` (`7af3215`).

Key design guarantees:
1. Strict zero-leakage: every loaded problem is asserted disjoint from `FORBIDDEN_EVAL_NAMES_V4`
   and `h4_`/`riginfer_` prefixes.
2. Zero extra VRAM for frozen reference policy `pi_ref`: uses PEFT `model.disable_adapter()`.
3. Zero GPU stalls for symbolic rescue: on every `0/G` failed group, near-miss rollouts are
   dispatched asynchronously to a background CPU `RigSolver` (+ optional `RigSketch`) pool
   while the GPU runs the next rollout/backward/optimizer step.
4. Mathematically bounded off-policy credit assignment (NEVER unbounded GRPO importance ratios!):
   Rescued minimal-diff pairs `(y_buggy, y_fixed)` (in `Rig-Wire`) are aligned at token level via
   `difflib.SequenceMatcher`:
     - shared tokens = 0.0 weight
     - fixed tokens (`y_fixed`) = +1.0 weight
     - buggy tokens (`y_buggy`) = -1.0 weight (contrasted in clipped DPO margin)
   Loss = rescue_weight * (-logsigmoid(beta * (clamp(delta_pos, -C, C) - clamp(delta_neg, -C, C)))
                           + nll_weight * NLL(y_fixed | pos_mask))
   guarded by a hard per-step KL cap (`kl_cap`) and unbiased Schulman k3 KL regularization on GRPO.
5. Clarify anchor preservation every 8 steps from `Corpus v6` to preserve 16/16 clarify & 0 FP.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import difflib
import json
import math
import os
import random
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from colab_rft_distill import (  # noqa: E402
    ExecutableProblem,
    _make_problem_ctx,
    _render_problem_file,
    _run_problem_oracle,
)
from rigai.compiler import (  # noqa: E402
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    inspect_map,
    run_sandboxed_binary,
    verify_map_scope,
)
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4  # noqa: E402
from rigai.oracles import ORACLE_REGISTRY, OracleResult  # noqa: E402
from rigai.protocol import AcceptanceSpec, ScopeSpec, TokenUsage, WorkOrder  # noqa: E402
from rigai.rig_sketch import run_rig_sketch  # noqa: E402
from rigai.rig_solver import (  # noqa: E402
    RigSolverConfig,
    solve_compile_failure,
    solve_semantic_failure,
)
from rigai.rig_source import RigSourceError, parse_functions, replace_function_body  # noqa: E402
from rigai.rig_wire import rig_to_wire  # noqa: E402
from rigai.tasks_v3_common import default_stub_for  # noqa: E402
from rigai.wave2_isa import sugar_wave2_ops  # noqa: E402
from rigai.workers import build_worker_messages, parse_worker_text  # noqa: E402

WAVE2_CORE_OPS = {"elem_ptr", "minmax", "clamp", "abs"}


# ---------------------------------------------------------------------------
# Pure, unit-testable math & diff helpers
# ---------------------------------------------------------------------------

def compute_token_diff_masks(
    buggy_ids: list[int],
    fixed_ids: list[int],
) -> tuple[list[float], list[float], float]:
    """Compute exact token-level diff masks (`neg_mask` on buggy, `pos_mask` on fixed).

    Shared tokens get weight 0.0; changed/inserted fixed tokens get 1.0 in `pos_mask`;
    changed/deleted buggy tokens get 1.0 in `neg_mask`.
    Returns `(neg_mask, pos_mask, edit_ratio)`.
    """
    neg_mask = [0.0] * len(buggy_ids)
    pos_mask = [0.0] * len(fixed_ids)
    sm = difflib.SequenceMatcher(a=buggy_ids, b=fixed_ids, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("replace", "delete"):
            for i in range(i1, i2):
                neg_mask[i] = 1.0
        if tag in ("replace", "insert"):
            for j in range(j1, j2):
                pos_mask[j] = 1.0
    n_diff = sum(neg_mask) + sum(pos_mask)
    denom = max(1, len(buggy_ids) + len(fixed_ids))
    return neg_mask, pos_mask, n_diff / denom


def kl_schulman_k3(logp_cur: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Unbiased non-negative Schulman k3 KL estimator: exp(logr) - logr - 1."""
    logr = (logp_ref - logp_cur).clamp(-10.0, 10.0)
    return torch.expm1(logr) - logr


def compute_clipped_contrast_loss(
    lp_pos: torch.Tensor,
    ref_pos: torch.Tensor,
    pos_mask: torch.Tensor,
    lp_neg: torch.Tensor,
    ref_neg: torch.Tensor,
    neg_mask: torch.Tensor,
    *,
    beta: float = 0.25,
    clip_c: float = 2.0,
    nll_weight: float = 0.08,
    rescue_weight: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped DPO/OPSD-style token-contrast loss over minimal-diff `(y_buggy, y_fixed)` pairs.

    - Shared tokens have mask 0 -> zero gradient contribution.
    - Per-token log-ratios are clamped to `[-clip_c, +clip_c]` so off-policy rescues can NEVER
      cause unbounded importance-ratio explosions.
    - Small `nll_weight` strictly on fixed diff tokens prevents DPO likelihood displacement.
    """
    pos_denom = pos_mask.sum().clamp_min(1.0)
    neg_denom = neg_mask.sum().clamp_min(1.0)

    ratio_pos = (lp_pos - ref_pos).clamp(-clip_c, clip_c)
    ratio_neg = (lp_neg - ref_neg).clamp(-clip_c, clip_c)

    delta_pos = (ratio_pos * pos_mask).sum() / pos_denom
    delta_neg = (ratio_neg * neg_mask).sum() / neg_denom if float(neg_mask.sum().item()) > 0 else torch.zeros_like(delta_pos)

    margin = delta_pos - delta_neg
    dpo_loss = -F.logsigmoid(beta * margin)
    nll_anchor = ((-lp_pos).clamp(max=6.0) * pos_mask).sum() / pos_denom
    total = rescue_weight * (dpo_loss + nll_weight * nll_anchor)

    kl_pos = float((kl_schulman_k3(lp_pos.detach(), ref_pos.detach()) * pos_mask).sum().item() / float(pos_denom.item()))
    stats = {
        "loss": float(total.detach().item()),
        "dpo": float(dpo_loss.detach().item()),
        "nll_pos": float(nll_anchor.detach().item()),
        "delta_pos": float(delta_pos.detach().item()),
        "delta_neg": float(delta_neg.detach().item()),
        "margin": float(margin.detach().item()),
        "kl_pos": kl_pos,
    }
    return total, stats


# ---------------------------------------------------------------------------
# Problem bank & oracle registration
# ---------------------------------------------------------------------------

def _fn_header_for_problem(p: ExecutableProblem) -> str:
    p_str = ", ".join(f"{n}: {t}" for n, t in p.params)
    eff = f" !{','.join(p.effects)}" if p.effects else ""
    if p.is_kernel:
        wg = f" workgroup [{', '.join(str(x) for x in p.workgroup)}]" if p.workgroup else ""
        return f"kernel fn {p.fn_name}({p_str}) -> void{wg}"
    return f"fn {p.fn_name}({p_str}) -> {p.ret}{eff}"


def _run_problem_oracle_v6(
    p: ExecutableProblem,
    rigc_bin: Path,
    patched_path: Path,
    target_filename: str,
    timeout_s: float = 1.0,
) -> OracleResult:
    if p.oracle_kind != "custom_driver":
        return _run_problem_oracle(p, rigc_bin, patched_path, target_filename)
    import struct
    t0 = time.perf_counter()
    chk = f"rlvr6_{p.prob_id}"
    payload = p.oracle_payload
    cases = payload["cases"]
    mode = payload.get("mode", "i64")
    with tempfile.TemporaryDirectory(prefix="rigai_v6o_") as tmp:
        tdir = Path(tmp)
        (tdir / target_filename).write_bytes(patched_path.read_bytes())
        drv = tdir / "_driver.rig"
        drv.write_text(payload["driver"], encoding="utf-8")
        bin_p = tdir / "oracle_bin"
        comp = compile_rig(rigc_bin, drv, bin_p, stack_guard=True, timeout_s=5.0)
        if not comp.ok:
            return OracleResult(
                check_name=chk, passed=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                cases_checked=0, total_cases=len(cases),
                summary=f"Oracle driver compile failed: {comp.stderr_raw[:160]}",
                failure_kind="runtime_error",
            )
        rdir = tdir / "run"
        rdir.mkdir()
        rr = run_sandboxed_binary(bin_p, rdir, timeout_s=timeout_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not rr.ok:
        return OracleResult(
            check_name=chk, passed=False, elapsed_ms=elapsed_ms,
            cases_checked=0, total_cases=len(cases),
            summary=f"Runtime error/timeout (rc={rr.returncode})",
            failure_kind="runtime_error",
        )
    if len(rr.stdout) != len(cases) * 8:
        return OracleResult(
            check_name=chk, passed=False, elapsed_ms=elapsed_ms,
            cases_checked=0, total_cases=len(cases),
            summary=f"Output bytes {len(rr.stdout)} != {len(cases) * 8}",
            failure_kind="oracle_mismatch",
        )
    vals = list(struct.unpack(f"<{len(cases)}q", rr.stdout))
    passed_n = 0
    first_fail: tuple[dict[str, Any], Any, Any] | None = None
    for got, c in zip(vals, cases):
        if mode == "f32":
            gf = struct.unpack("<f", struct.pack("<I", got & 0xFFFFFFFF))[0]
            ef = float(c["expected_f32"])
            ok = math.isfinite(gf) and abs(gf - ef) <= float(c.get("tol", 1e-3))
            if ok:
                passed_n += 1
            elif first_fail is None:
                first_fail = (c, ef, gf)
        else:
            ev = int(c["expected"])
            if got == ev:
                passed_n += 1
            elif first_fail is None:
                first_fail = (c, ev, got)
    if passed_n == len(cases):
        return OracleResult(
            check_name=chk, passed=True, elapsed_ms=elapsed_ms,
            cases_checked=passed_n, total_cases=len(cases),
            summary="all cases passed",
        )
    fc, fexp, fact = first_fail  # type: ignore[misc]
    return OracleResult(
        check_name=chk, passed=False, elapsed_ms=elapsed_ms,
        cases_checked=passed_n, total_cases=len(cases),
        summary=f"expected {fexp}, got {fact}",
        failure_kind="oracle_mismatch",
        failing_input=fc, expected=fexp, actual=fact,
    )


def _dict_to_prob(d: dict[str, Any]) -> ExecutableProblem:
    fn = d["fn_name"]
    assert fn not in FORBIDDEN_EVAL_NAMES_V4, f"V4 eval leak blocked: {fn}"
    assert not fn.startswith(("h4_", "riginfer_")), f"Protected prefix blocked: {fn}"
    return ExecutableProblem(
        prob_id=d["prob_id"],
        family=d["family"],
        fn_name=fn,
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


def load_bank_v6(bank_path: Path) -> list[ExecutableProblem]:
    probs: list[ExecutableProblem] = []
    with bank_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                p = _dict_to_prob(json.loads(line))
                check_name = f"rlvr6_{p.prob_id}"
                ORACLE_REGISTRY[check_name] = (
                    lambda rc, fp, fn, _to, _p=p: _run_problem_oracle_v6(_p, rc, fp, fn, timeout_s=_to)
                )
                probs.append(p)
    return probs


@dataclass
class RolloutScore:
    reward: float
    err_wire_line: int | None
    tag: str
    parsed_body: str | None
    diagnostic: dict[str, Any] | None
    oracle_res: OracleResult | None


def _score_wire_rollout(
    p: ExecutableProblem,
    raw_text: str,
    rigc_bin: Path,
    conciseness_weight: float = 0.12,
) -> RolloutScore:
    """Score one `Rig-Wire` rollout against unified Wave 2 `rigc` + independent native oracle."""
    fn_header = _fn_header_for_problem(p)
    cand = parse_worker_text(raw_text, TokenUsage(), target_header=fn_header)
    if cand.kind != "patch" or not cand.body:
        return RolloutScore(0.0, None, "non_patch", None, None, None)

    stub_src = _render_problem_file(p, default_stub_for(p.ret))
    try:
        patched_src, norm_body = replace_function_body(stub_src, p.fn_name, cand.body)
    except RigSourceError:
        return RolloutScore(0.05, None, "scope_error", cand.body, None, None)

    with tempfile.TemporaryDirectory(prefix="rigai_rl6_") as tmp:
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
                    # `entry:` line in ASCII body doesn't exist in Rig-Wire -> offset by -1
                    err_line = max(1, rel - 1)
            err_tag = comp.diagnostic.get("err") if comp.diagnostic else "err"
            return RolloutScore(0.15, err_line, f"compile:{err_tag}", norm_body, comp.diagnostic, None)

        pmap = inspect_map(rigc_bin, entry, timeout_s=5.0)
        sc = ScopeSpec(
            p.fn_name, tuple(t for _, t in p.params), p.ret, p.effects, is_kernel=p.is_kernel,
        )
        if verify_map_scope(pmap, sc) is not None:
            return RolloutScore(0.20, None, "map_scope_err", norm_body, None, None)

        try:
            ores = _run_problem_oracle_v6(p, rigc_bin, fpath, fname)
        except Exception:
            return RolloutScore(0.45, None, "runtime_err", norm_body, None, None)

    if not ores.passed:
        return RolloutScore(0.50, None, f"oracle:{ores.failure_kind}", norm_body, None, ores)

    n_lines = max(1, len([ln for ln in norm_body.splitlines() if ln.strip()]))
    concise = max(0.0, min(1.0, (24.0 - n_lines) / 18.0))
    return RolloutScore(1.50 + conciseness_weight * concise, None, "pass", norm_body, None, ores)


# ---------------------------------------------------------------------------
# Async CPU RigSolver + RigSketch rescue worker
# ---------------------------------------------------------------------------

@dataclass
class RescuedContrastPair:
    prob_id: str
    family: str
    prompt_ids: list[int]
    buggy_ids: list[int]
    fixed_ids: list[int]
    neg_mask: list[float]
    pos_mask: list[float]
    edit_ratio: float
    repair_phase: str
    elapsed_ms: float


def _run_async_solver_rescue(
    p: ExecutableProblem,
    prompt_ids: list[int],
    buggy_raw: str,
    buggy_ids: list[int],
    score: RolloutScore,
    rigc_bin: Path,
    tok: Any,
    *,
    budget_ms: float = 120.0,
    max_workers: int = 4,
    use_rig_sketch: bool = True,
    max_edit_ratio: float = 0.48,
) -> RescuedContrastPair | None:
    """Run deterministic CPU RigSolver (+ optional RigSketch) on a near-miss 0/G rollout."""
    if not score.parsed_body:
        return None
    fn_header = _fn_header_for_problem(p)
    stub_src = _render_problem_file(p, default_stub_for(p.ret))
    check_name = f"rlvr6_{p.prob_id}"
    wo = WorkOrder(
        order_id=p.prob_id,
        source=f"{p.prob_id}.rig",
        scope=ScopeSpec(
            p.fn_name,
            tuple(t for _, t in p.params),
            p.ret,
            p.effects,
            is_kernel=p.is_kernel,
        ),
        contract=p.contract,
        acceptance=AcceptanceSpec(check_name=check_name, description=p.acceptance_desc, timeout_s=1.0),
        helper_signatures=p.helper_signatures,
    )
    cfg = RigSolverConfig(
        enabled=True,
        budget_ms=budget_ms,
        max_workers=max_workers,
        wave_size=max_workers,
        use_rig_sketch=use_rig_sketch,
        rig_sketch_budget_ms=min(budget_ms, 80.0),
    )
    baseline_fns = set(parse_functions(stub_src).keys()) | {"main"}
    try:
        if score.oracle_res is not None and not score.oracle_res.passed:
            out = solve_semantic_failure(
                rigc_bin=rigc_bin,
                order=wo,
                original_source=stub_src,
                failed_body=score.parsed_body,
                fn_header=fn_header,
                target_filename=f"{p.prob_id}.rig",
                baseline_fn_names=baseline_fns,
                failing_oracle=score.oracle_res,
                compiler_revision="wave2",
                cfg=cfg,
            )
        elif score.diagnostic is not None:
            out = solve_compile_failure(
                rigc_bin=rigc_bin,
                order=wo,
                original_source=stub_src,
                failed_body=score.parsed_body,
                diagnostic=score.diagnostic,
                fn_header=fn_header,
                helper_sigs=p.helper_signatures,
                target_filename=f"{p.prob_id}.rig",
                baseline_fn_names=baseline_fns,
                compiler_revision="wave2",
                cfg=cfg,
            )
        else:
            return None
    except Exception:
        return None

    verified_body = out.verified_body if (out.rescued and out.verified_body) else None
    phase = out.repair_record.repair_phase if (out.rescued and out.repair_record) else "solver"
    elapsed_ms = out.elapsed_ms

    if verified_body is None and use_rig_sketch and score.oracle_res is not None and not score.oracle_res.passed:
        try:
            sk = run_rig_sketch(
                rigc_bin=rigc_bin,
                order=wo,
                original_source=stub_src,
                failed_body=score.parsed_body,
                fn_header=fn_header,
                target_filename=f"{p.prob_id}.rig",
                baseline_fn_names=baseline_fns,
                failing_oracle=score.oracle_res,
                budget_ms=min(budget_ms, 120.0),
                max_workers=max_workers,
            )
            if sk.rescued and sk.verified_body:
                verified_body = sk.verified_body
                phase = sk.mode or "rig_sketch"
                elapsed_ms += sk.elapsed_ms
        except Exception:
            pass

    if not verified_body:
        return None

    try:
        w2_body, _ = sugar_wave2_ops(textwrap.dedent(verified_body).strip(), WAVE2_CORE_OPS)
        fixed_wire = f"```rigwire\n{rig_to_wire(w2_body, fn_header)}\n```"
    except Exception:
        return None

    fixed_ids = tok.encode(fixed_wire, add_special_tokens=False)
    if tok.eos_token_id is not None and (not fixed_ids or fixed_ids[-1] != tok.eos_token_id):
        fixed_ids = fixed_ids + [int(tok.eos_token_id)]
    if not fixed_ids or len(fixed_ids) > 512:
        return None

    neg_mask, pos_mask, edit_ratio = compute_token_diff_masks(buggy_ids, fixed_ids)
    if sum(pos_mask) < 1.0 or edit_ratio > max_edit_ratio:
        return None

    return RescuedContrastPair(
        prob_id=p.prob_id,
        family=p.family,
        prompt_ids=prompt_ids,
        buggy_ids=buggy_ids,
        fixed_ids=fixed_ids,
        neg_mask=neg_mask,
        pos_mask=pos_mask,
        edit_ratio=edit_ratio,
        repair_phase=phase,
        elapsed_ms=elapsed_ms,
    )


def _egca_wire_weights(tok: Any, comp_ids: list[int], err_line: int | None, adv: float) -> list[float]:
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


def _seq_token_logps(
    model: Any,
    prompt_ids: list[int],
    comp_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    full = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
    n_c = len(comp_ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=full[:, :-1], logits_to_keep=n_c).logits[0].float()
    lp = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(comp_ids, dtype=torch.long, device=device)
    return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Main Solver-Bridged RLVR training loop
# ---------------------------------------------------------------------------

def run_rlvr_v6(args: argparse.Namespace) -> int:
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    problems = load_bank_v6(Path(args.bank))
    rng = random.Random(args.seed)
    rng.shuffle(problems)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "rlvr_v6_metrics.jsonl"

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if getattr(args, "qlora_4bit", False):
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        if args.init_adapter:
            raise ValueError("--init-adapter is not supported with --qlora-4bit; pass a merged BF16 base via --model")
        base.config.use_cache = False
        for p in base.parameters():
            p.requires_grad = False
        if args.grad_ckpt:
            base.enable_input_require_grads()
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
        )
        if args.init_adapter:
            print(f"[RLVR-v6] Merging init adapter {args.init_adapter} into base...", flush=True)
            tied = bool(getattr(base.config, "tie_word_embeddings", False))
            base = PeftModel.from_pretrained(base, args.init_adapter).merge_and_unload()
            if tied:
                base.lm_head.weight = base.model.embed_tokens.weight
                base.tie_weights()
        base.config.use_cache = False
        if args.grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Attach fresh RLVR LoRA adapter so `model.disable_adapter()` gives exact frozen `pi_ref` at 0 VRAM!
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    if getattr(args, "qlora_4bit", False):
        import bitsandbytes as bnb

        opt = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )
    else:
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
            fused=True,
        )
    device = torch.device("cuda")

    # Clarify / clear anchor records from Corpus v6
    clarify_anchors: list[dict[str, Any]] = []
    if args.clarify_anchor_jsonl and Path(args.clarify_anchor_jsonl).is_file():
        with Path(args.clarify_anchor_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sk = rec.get("subkind", "")
                if sk == "clarify" and len(clarify_anchors) < 200:
                    clarify_anchors.append(rec)
                elif sk == "implement" and len(clarify_anchors) < 280 and rng.random() < 0.015:
                    clarify_anchors.append(rec)

    print(
        f"[RLVR-v6] mode={args.mode} | model={args.model} | bank={len(problems)} "
        f"| clarify_anchors={len(clarify_anchors)} | steps={args.steps} | G={args.group_size} "
        f"| lr={args.lr} | kl_beta={args.kl_beta} | kl_cap={args.kl_cap} | rigc={rigc_bin}",
        flush=True,
    )

    # Async CPU solver rescue pool + bounded FIFO rescue buffer (consumed at most once!)
    rescue_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    pending_futures: list[concurrent.futures.Future[RescuedContrastPair | None]] = []
    rescue_queue: collections.deque[RescuedContrastPair] = collections.deque(maxlen=64)

    t0 = time.perf_counter()
    pass_hist: list[float] = []
    kl_hist: list[float] = []
    grad_hist: list[float] = []

    grpo_steps = 0
    zero_g_groups = 0
    solver_submitted = 0
    solver_rescued = 0
    contrast_applied = 0
    kl_guard_skips = 0
    skipped_easy = 0

    def _drain_rescues() -> None:
        nonlocal solver_rescued
        still: list[concurrent.futures.Future[RescuedContrastPair | None]] = []
        for fut in pending_futures:
            if fut.done():
                try:
                    item = fut.result()
                    if item is not None:
                        rescue_queue.append(item)
                        solver_rescued += 1
                except Exception:
                    pass
            else:
                still.append(fut)
        pending_futures[:] = still

    with metrics_path.open("w", encoding="utf-8") as mf:
        for step in range(1, args.steps + 1):
            _drain_rescues()
            p = problems[(step - 1) % len(problems)]
            ctx = _make_problem_ctx(p, default_stub_for(p.ret), attempt=1)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version="v4_wire")
            prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
            p_len = int(enc["input_ids"].shape[1])
            p_ids_list = enc["input_ids"][0].tolist()

            # 1. Batched on-policy rollout generation (G candidates in `Rig-Wire`!)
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
                while len(c_ids) > 1 and c_ids[-1] == tok.pad_token_id and c_ids[-2] == tok.pad_token_id:
                    c_ids.pop()
                comp_seqs.append(c_ids)
                raw_texts.append(tok.decode(c_ids, skip_special_tokens=True))

            # 2. Score all G rollouts in parallel against Wave 2 rigc + native oracle
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.group_size, 8)) as tex:
                scores = list(tex.map(lambda txt: _score_wire_rollout(p, txt, rigc_bin, args.conciseness_weight), raw_texts))

            rewards = [s.reward for s in scores]
            n_pass = sum(1 for s in scores if s.tag == "pass")
            pass_hist.append(n_pass / args.group_size)
            mean_r = sum(rewards) / len(rewards)
            max_r = max(rewards)
            min_r = min(rewards)

            # 3. If 0/G failed and Solver-Bridged mode is active, asynchronously submit top near-misses to CPU RigSolver!
            if n_pass == 0:
                zero_g_groups += 1
                if args.mode == "solver-bridged" and len(pending_futures) < 6:
                    # Prefer oracle failures (compiled!) over compile failures
                    ranked = sorted(
                        [(scores[gi].reward, gi) for gi in range(args.group_size) if scores[gi].parsed_body],
                        reverse=True,
                    )
                    for _r, gi in ranked[: args.max_solver_cands_per_group]:
                        fut = rescue_pool.submit(
                            _run_async_solver_rescue,
                            p,
                            p_ids_list,
                            raw_texts[gi],
                            comp_seqs[gi],
                            scores[gi],
                            rigc_bin,
                            tok,
                            budget_ms=args.solver_budget_ms,
                            max_workers=args.solver_workers,
                            use_rig_sketch=args.use_rig_sketch,
                        )
                        pending_futures.append(fut)
                        solver_submitted += 1

            opt.zero_grad(set_to_none=True)
            did_backward = False
            step_mode = "skip"
            step_kl = 0.0
            contrast_stats: dict[str, float] | None = None

            # 4. Case A: Mixed group (AZR frontier) -> Dr. GRPO + EGCA + Schulman k3 KL guard
            if (max_r - min_r) > 1e-4:
                grpo_steps += 1
                step_mode = "drgrpo"
                kl_sum = 0.0
                kl_cnt = 0
                for gi in range(args.group_size):
                    adv = rewards[gi] - mean_r
                    c_ids = comp_seqs[gi]
                    if not c_ids or (abs(adv) < 1e-5 and args.kl_beta <= 0.0):
                        continue
                    tok_lp = _seq_token_logps(model, p_ids_list, c_ids, device)
                    with torch.no_grad(), model.disable_adapter():
                        ref_lp = _seq_token_logps(model, p_ids_list, c_ids, device)
                    kl_vec = kl_schulman_k3(tok_lp, ref_lp)
                    kl_mean = kl_vec.mean()
                    kl_sum += float(kl_mean.detach().item())
                    kl_cnt += 1

                    if args.use_egca:
                        tw = torch.tensor(_egca_wire_weights(tok, c_ids, scores[gi].err_wire_line, adv), dtype=torch.float32, device=device)
                    else:
                        tw = torch.ones(len(c_ids), dtype=torch.float32, device=device)

                    pg_loss = -(adv * (tok_lp * tw).sum()) / float(args.max_new_tokens * args.group_size)
                    kl_loss = (args.kl_beta * kl_mean) / float(args.group_size)
                    (pg_loss + kl_loss).backward()
                    did_backward = True
                step_kl = kl_sum / max(1, kl_cnt)
                kl_hist.append(step_kl)
            elif n_pass == args.group_size:
                skipped_easy += 1

            # 5. Consume at most 1 rescued minimal-diff pair from the async CPU solver buffer!
            _drain_rescues()
            if args.mode == "solver-bridged" and rescue_queue:
                if step_kl <= args.kl_cap:
                    pair = rescue_queue.popleft()
                    lp_pos = _seq_token_logps(model, pair.prompt_ids, pair.fixed_ids, device)
                    lp_neg = _seq_token_logps(model, pair.prompt_ids, pair.buggy_ids, device)
                    with torch.no_grad(), model.disable_adapter():
                        ref_pos = _seq_token_logps(model, pair.prompt_ids, pair.fixed_ids, device)
                        ref_neg = _seq_token_logps(model, pair.prompt_ids, pair.buggy_ids, device)

                    pm = torch.tensor(pair.pos_mask, dtype=torch.float32, device=device)
                    nm = torch.tensor(pair.neg_mask, dtype=torch.float32, device=device)
                    c_loss, c_stats = compute_clipped_contrast_loss(
                        lp_pos, ref_pos, pm,
                        lp_neg, ref_neg, nm,
                        beta=args.contrast_beta,
                        clip_c=args.contrast_clip,
                        nll_weight=args.contrast_nll,
                        rescue_weight=args.rescue_weight,
                    )
                    if c_stats["kl_pos"] <= args.kl_cap:
                        c_loss.backward()
                        did_backward = True
                        contrast_applied += 1
                        contrast_stats = c_stats
                        step_mode = f"{step_mode}+rescue" if step_mode != "skip" else "rescue"
                        kl_hist.append(c_stats["kl_pos"])
                    else:
                        kl_guard_skips += 1
                else:
                    kl_guard_skips += 1

            # 6. Periodic Clarify / Clear anchor preservation
            if clarify_anchors and (step % 8 == 0):
                anc = rng.choice(clarify_anchors)
                a_prompt = tok.apply_chat_template(anc["messages"][:-1], tokenize=False, add_generation_prompt=True)
                a_full = tok.apply_chat_template(anc["messages"], tokenize=False, add_generation_prompt=False)
                ap_ids = tok(a_prompt, add_special_tokens=False)["input_ids"]
                af_ids = tok(a_full, add_special_tokens=False)["input_ids"]
                an_c = len(af_ids) - len(ap_ids)
                if an_c > 0 and len(af_ids) <= 1536:
                    af_t = torch.tensor([af_ids], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        a_logits = model(input_ids=af_t[:, :-1], logits_to_keep=an_c).logits[0].float()
                    a_loss = 0.25 * F.cross_entropy(a_logits, af_t[0, len(ap_ids):])
                    a_loss.backward()
                    did_backward = True

            grad_norm = 0.0
            if did_backward:
                gn = torch.nn.utils.clip_grad_norm_(
                    [param for param in model.parameters() if param.requires_grad], 1.0
                )
                grad_norm = float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
                grad_hist.append(grad_norm)
                opt.step()

            rec = {
                "step": step,
                "family": p.family,
                "mode": step_mode,
                "n_pass": n_pass,
                "group_size": args.group_size,
                "mean_r": round(mean_r, 4),
                "step_kl": round(step_kl, 5),
                "grad_norm": round(grad_norm, 4),
                "queue_len": len(rescue_queue),
                "solver_rescued": solver_rescued,
                "contrast_applied": contrast_applied,
                "kl_guard_skips": kl_guard_skips,
                "contrast": contrast_stats,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            mf.write(json.dumps(rec) + "\n")
            mf.flush()

            if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                snap = out_dir / f"adapter_step{step}"
                model.save_pretrained(snap)
                tok.save_pretrained(snap)
                print(f"  [RLVR SNAP] Saved -> {snap}", flush=True)

            if step % 10 == 0 or step == args.steps:
                recent_pass = sum(pass_hist[-20:]) / max(1, len(pass_hist[-20:]))
                recent_kl = sum(kl_hist[-20:]) / max(1, len(kl_hist[-20:])) if kl_hist else 0.0
                recent_gn = sum(grad_hist[-20:]) / max(1, len(grad_hist[-20:])) if grad_hist else 0.0
                print(
                    f"step {step:03d}/{args.steps} | fam={p.family:14s} | pass={n_pass}/{args.group_size} "
                    f"| rec_pass={100*recent_pass:5.1f}% | kl={recent_kl:.4f} | gnorm={recent_gn:.3f} "
                    f"| mode={step_mode:13s} | grpo={grpo_steps} 0/G={zero_g_groups} "
                    f"resc={solver_rescued}/{solver_submitted} appl={contrast_applied} kl_skip={kl_guard_skips} "
                    f"| {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

    rescue_pool.shutdown(wait=False)
    ad_dir = out_dir / "adapter"
    model.save_pretrained(ad_dir)
    tok.save_pretrained(ad_dir)

    summary = {
        "mode": args.mode,
        "model": args.model,
        "init_adapter": args.init_adapter,
        "steps": args.steps,
        "group_size": args.group_size,
        "grpo_steps": grpo_steps,
        "zero_g_groups": zero_g_groups,
        "solver_submitted": solver_submitted,
        "solver_rescued": solver_rescued,
        "solver_rescue_yield": round(solver_rescued / max(1, zero_g_groups), 4),
        "contrast_applied": contrast_applied,
        "kl_guard_skips": kl_guard_skips,
        "skipped_easy": skipped_easy,
        "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 5),
        "max_kl": round(max(kl_hist) if kl_hist else 0.0, 5),
        "mean_grad_norm": round(sum(grad_hist) / max(1, len(grad_hist)), 4),
        "max_grad_norm": round(max(grad_hist) if grad_hist else 0.0, 4),
        "first_20_pass_rate": round(sum(pass_hist[:20]) / max(1, len(pass_hist[:20])), 4),
        "final_20_pass_rate": round(sum(pass_hist[-20:]) / max(1, len(pass_hist[-20:])), 4),
        "adapter_dir": str(ad_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "rlvr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nRLVR-V6 DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("solver-bridged", "vanilla"), default="solver-bridged")
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--bank", default="data/rig_rft_problem_bank.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rigc-bin", default="")
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--qlora-4bit", action="store_true", help="Load base in NF4 4-bit + PagedAdamW8bit for 7B RLVR on 8 GB GPUs")
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--use-egca", action="store_true")
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--kl-cap", type=float, default=0.25)
    ap.add_argument("--contrast-beta", type=float, default=0.25)
    ap.add_argument("--contrast-clip", type=float, default=2.0)
    ap.add_argument("--contrast-nll", type=float, default=0.04)
    ap.add_argument("--rescue-weight", type=float, default=0.25)
    ap.add_argument("--solver-budget-ms", type=float, default=180.0)
    ap.add_argument("--solver-workers", type=int, default=4)
    ap.add_argument("--max-solver-cands-per-group", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--use-rig-sketch", action="store_true")
    ap.add_argument("--conciseness-weight", type=float, default=0.12)
    ap.add_argument("--clarify-anchor-jsonl", default="data/rig_sft_v6.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    return run_rlvr_v6(args)


if __name__ == "__main__":
    raise SystemExit(main())
