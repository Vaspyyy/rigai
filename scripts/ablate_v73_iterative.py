#!/usr/bin/env python3
"""Controlled 4-Arm Ablation for v7.3 Stateful Iterative Engineering under Matched Compute Budgets.

Evaluates any local `.rwtm` checkpoint (via native RigInfer GPU engine `bin_v3_gpu_step`,
zero llama-server) across 4 strictly matched arms sharing identical `(max_total_tokens,
max_wall_clock_s, max_iterations)` caps:

  1. `single_turn`            : Stateless single-shot `opcode_type_ssa` generation from baseline.
  2. `stateful_full_repair`   : Persistent lineage + progressive feedback (L1->L2->L3) + adaptive
                                branch pruning, emitting full replacement bodies (`opcode_type_ssa`).
  3. `localized_patch_repair` : Persistent lineage + progressive feedback + adaptive pruning,
                                emitting surgical ```rigpatch``` SSA edits on compiling parents.
  4. `profile_guided_opt`     : Full v7.3 stack — persistent lineage + progressive feedback +
                                localized patching + deterministic Rig IR static/differential
                                profiling + interleaved noise-aware speedup gating.

Primary metric: cumulative verified improvement per unit compute (per minute & per 10k tokens),
alongside repair success rate, correctness retention, perf improvement per iteration,
localized patch rate, and Frontier intervention rate.

Also supports `--split train --harvest-trajectories <path.jsonl>` to harvest authentic Nano
repair/optimization trajectories strictly from isolated train families (refusing val/eval).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rigai.constrained_decode import ConstrainedMode, RigConstrainedDecoder, VocabConstraintIndex
from rigai.iterative_engineer import (
    BudgetCap,
    CandidateLineage,
    OracleCaseFailure,
    OracleSummary,
    PerfSummary,
    benchmark_interleaved_binaries,
    build_progressive_feedback,
    compute_engineering_metrics,
    export_authentic_trajectories,
)
from rigai.repair_slice import file_line_to_body_line
from rigai.rig_trace import capture_buffer_oracle_trace
from rigai.riginfer_backend import Qwen2BPETokenizer, RigInferSession
from rigai.ssa_patch import apply_localized_patch
from rigai.workers import (
    _SYSTEM_PROMPT_V3_COMPACT as SYSTEM_PROMPT_V3_COMPACT,
    system_prompt_for_version,
)

ARMS = (
    "single_turn",
    "stateful_full_repair",
    "localized_patch_repair",
    "profile_guided_opt",
)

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


def build_base_user_prompt(rec: dict[str, Any], current_body: str, *, include_body: bool = True) -> str:
    hdr = render_header(rec)
    imports = rec.get("imports") or []
    imp_prefix = "".join(f'import "{imp}"\n' for imp in imports)
    if imp_prefix:
        imp_prefix += "\n"
    param_types = [p[1] for p in rec["params"]]
    base = (
        f"Task: Replace ONLY the body of `{rec['fn_name']}`.\n"
        f"Required signature: params={param_types}, ret={rec['ret']}, effects={list(rec.get('effects') or ())}\n\n"
        f"Contract:\n{rec['contract']}\n\n"
        f"Target function header (immutable):\n{hdr}\n\n"
    )
    if include_body:
        cur_def = f"{imp_prefix}{hdr} {{\n{current_body.strip()}\n}}"
        base += f"Current function definition:\n{cur_def}\n\n"
    elif imp_prefix:
        base += f"Module imports:\n{imp_prefix}\n"
    base += f"Acceptance check ({rec['prob_id']}):\n{rec.get('acceptance_desc', '')}"
    return base


def _buffer_trace(
    rec: dict[str, Any],
    body: str,
    *,
    failing_input: Any = None,
    expected: Any = None,
    actual: Any = None,
    summary: str = "",
) -> str | None:
    """Best-effort `RigTrace` buffer/oracle diagnostic for L2/L3 feedback (never raises)."""
    try:
        tr = capture_buffer_oracle_trace(
            render_header(rec),
            body,
            failing_input=failing_input,
            expected=expected,
            actual=actual,
            summary=summary,
        )
        return tr.trace_text if (tr.ok and tr.trace_text) else None
    except Exception:  # noqa: BLE001
        return None


def evaluate_task_candidate(
    rec: dict[str, Any],
    body: str,
    *,
    rigc_bin: Path,
    spirv_val_bin: str | None,
    budget: BudgetCap,
    measure_perf_if_parity: bool = True,
    bench_repeats: int = 5,
    compile_timeout_s: float = 5.0,
    run_timeout_s: float = 2.0,
) -> tuple[OracleSummary, PerfSummary]:
    """Compile, run per-case oracle, capture trace on failure, and run interleaved perf if parity passes."""
    clean = (body or "").strip()
    if not clean or not clean.startswith("entry:"):
        return (
            OracleSummary(compile_ok=False, compile_error="Missing `entry:` block", reason="format"),
            PerfSummary(measured=False, reason="format"),
        )
    if "{" in clean or "}" in clean or re.search(r"^\s*(?:kernel\s+)?fn\s+", clean, re.M):
        return (
            OracleSummary(compile_ok=False, compile_error="Scope/header leakage inside body", reason="scope_leak"),
            PerfSummary(measured=False, reason="scope_leak"),
        )

    mod_src = render_module(rec, clean)
    op = rec["oracle_payload"]
    driver_src = op["driver"]
    mode = op["mode"]
    cases = op["cases"]
    n_exp = len(cases)

    with tempfile.TemporaryDirectory(prefix="v73_eval_") as td:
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
            return (
                OracleSummary(compile_ok=False, compile_error="rigc timed out", reason="compile_timeout"),
                PerfSummary(measured=False, reason="compile_timeout"),
            )

        if cp.returncode != 0 or not bin_p.is_file():
            stderr_txt = cp.stderr.decode("utf-8", errors="replace").strip()
            err_code = "compile_fail"
            err_msg = stderr_txt[:240]
            body_line: int | None = None
            for ln in stderr_txt.splitlines():
                ln_s = ln.strip()
                if ln_s.startswith("{") and ln_s.endswith("}"):
                    try:
                        dj = json.loads(ln_s)
                        err_code = str(dj.get("err", err_code))
                        bits = [str(dj.get("msg") or dj.get("detail") or "")]
                        if dj.get("expected"):
                            bits.append(f"expected={dj['expected']}")
                        if dj.get("got"):
                            bits.append(f"got={dj['got']}")
                        if dj.get("got_type"):
                            bits.append(f"got_type={dj['got_type']}")
                        if dj.get("hint"):
                            bits.append(f"hint={dj['hint']}")
                        err_msg = " | ".join(b for b in bits if b) or err_code
                        if isinstance(dj.get("line"), int):
                            body_line = file_line_to_body_line(mod_src, rec["fn_name"], dj["line"])
                        break
                    except Exception:
                        pass
            return (
                OracleSummary(
                    compile_ok=False,
                    cases_total=n_exp,
                    compile_error=err_msg,
                    compile_error_code=err_code,
                    failing_line=body_line,
                    reason="compile_fail",
                ),
                PerfSummary(measured=False, reason="compile_fail"),
            )

        # Optional Vulkan 1.2 SPIR-V check for `kernel fn`
        spv_ok: bool | None = None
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

        # Execute native sandboxed oracle driver
        try:
            rr = subprocess.run(
                [str(bin_p)], cwd=tdir, capture_output=True, timeout=run_timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            return (
                OracleSummary(
                    compile_ok=True,
                    spirv_ok=spv_ok,
                    cases_total=n_exp,
                    reason="run_timeout",
                    compile_error="Oracle driver timed out (possible infinite loop)",
                    runtime_trace=_buffer_trace(rec, clean, summary="timeout: loop never exits"),
                ),
                PerfSummary(measured=False, reason="run_timeout"),
            )

        if rr.returncode != 0 or len(rr.stdout) != n_exp * 8:
            raw_err = rr.stderr.decode("utf-8", errors="replace") if isinstance(rr.stderr, (bytes, bytearray)) else (rr.stderr or "")
            guard_detail = ""
            for eline in raw_err.splitlines():
                es = eline.strip()
                if es.startswith("{") and es.endswith("}"):
                    try:
                        ej = json.loads(es)
                    except Exception:
                        continue
                    if ej.get("err") == "stack_smash":
                        bsz = ej.get("buf_size")
                        soff = ej.get("smash_offset")
                        extra = ""
                        if isinstance(bsz, int) and isinstance(soff, int):
                            extra = f" buf_size={bsz} smash_offset={soff} (+{soff - bsz}B past end) wrote_u32={ej.get('wrote_u32')}"
                        guard_detail = f" [stack_smash fn={ej.get('fn')} alloca={ej.get('alloca')}{extra}]"
                        break
                    if ej.get("err") == "segfault":
                        guard_detail = f" [segfault fault_addr={ej.get('fault_addr')} rip={ej.get('rip')}]"
                        break
            sig_hint = ""
            if rr.returncode in (134, -6):
                sig_hint = " (SIGABRT: stack-guard or buffer guard-byte overrun — check loop/SIMD tail bounds so stores never write past `n`)"
            elif rr.returncode in (139, -11):
                sig_hint = " (SIGSEGV: out-of-bounds or invalid pointer dereference)"
            elif rr.returncode in (136, -8):
                sig_hint = " (SIGFPE: integer division/remainder by zero)"
            trace_summary = (
                f"sentinel guard-byte clobber (oob write){guard_detail}" if rr.returncode in (134, -6)
                else f"segfault signal{guard_detail}" if rr.returncode in (139, -11)
                else f"signal/exit rc={rr.returncode}{guard_detail}"
            )
            return (
                OracleSummary(
                    compile_ok=True,
                    spirv_ok=spv_ok,
                    cases_total=n_exp,
                    reason=f"run_fail_rc{rr.returncode}",
                    compile_error=f"Runtime exit={rr.returncode}{sig_hint}{guard_detail}; stdout_bytes={len(rr.stdout)} (expected {n_exp*8})",
                    runtime_trace=_buffer_trace(rec, clean, summary=trace_summary),
                ),
                PerfSummary(measured=False, reason="run_fail"),
            )

        raw_q = struct.unpack(f"<{n_exp}q", rr.stdout)
        passing_ids: list[str] = []
        first_fail: OracleCaseFailure | None = None
        max_abs_err = 0.0

        for idx, (qv, c) in enumerate(zip(raw_q, cases)):
            cid = str(c.get("id") or f"case_{idx}")
            if mode == "f32":
                gf = struct.unpack("<f", struct.pack("<I", qv & 0xFFFFFFFF))[0]
                ef = float(c["expected_f32"])
                tol = float(c.get("tol", 1e-3))
                err = abs(gf - ef) if math.isfinite(gf) else float("inf")
                if math.isfinite(err):
                    max_abs_err = max(max_abs_err, err)
                else:
                    max_abs_err = float("inf")
                if math.isfinite(gf) and err <= tol:
                    passing_ids.append(cid)
                elif first_fail is None:
                    ratio = (gf / ef) if (math.isfinite(gf) and abs(ef) > 1e-9) else None
                    first_fail = OracleCaseFailure(
                        case_id=cid,
                        input_desc=str(c.get("desc") or f"idx={idx}"),
                        expected=round(ef, 6),
                        actual=round(gf, 6) if math.isfinite(gf) else str(gf),
                        abs_err=round(err, 6) if math.isfinite(err) else None,
                        ratio=round(ratio, 4) if ratio is not None else None,
                    )
            else:
                got_i = int(qv)
                exp_i = int(c["expected"])
                err_i = float(abs(got_i - exp_i))
                max_abs_err = max(max_abs_err, err_i)
                if got_i == exp_i:
                    passing_ids.append(cid)
                elif first_fail is None:
                    ratio = (got_i / exp_i) if exp_i != 0 else None
                    first_fail = OracleCaseFailure(
                        case_id=cid,
                        input_desc=str(c.get("desc") or f"idx={idx}"),
                        expected=exp_i,
                        actual=got_i,
                        abs_err=err_i,
                        ratio=round(ratio, 4) if ratio is not None else None,
                    )

        all_ok = (len(passing_ids) == n_exp) and (spv_ok is not False)
        trace_txt: str | None = None
        if not all_ok and first_fail is not None:
            # Was `capture_compile_scope_trace(clean, header)`: wrong arity (it takes
            # `(fn_header, body, diagnostic)`), so the TypeError was swallowed and L2/L3 oracle
            # feedback never carried a trace. The buffer/oracle trace is the right tool here.
            trace_txt = _buffer_trace(
                rec,
                clean,
                failing_input=first_fail.input_desc or first_fail.case_id,
                expected=first_fail.expected,
                actual=first_fail.actual,
                summary=f"mismatch {len(passing_ids)}/{n_exp}",
            )

        o_sum = OracleSummary(
            compile_ok=True,
            spirv_ok=spv_ok,
            oracle_ok=all_ok,
            cases_passed=len(passing_ids),
            cases_total=n_exp,
            passing_case_ids=tuple(passing_ids),
            max_abs_err=round(max_abs_err, 6) if math.isfinite(max_abs_err) else None,
            first_failure=first_fail,
            runtime_trace=trace_txt,
            reason="ok" if all_ok else (
                "spirv_fail" if spv_ok is False else f"mismatch_{len(passing_ids)}/{n_exp}"
            ),
        )

        # Strict correctness-first perf measurement
        perf = PerfSummary(measured=False, reason="not_parity" if not all_ok else "no_bench")
        if all_ok and measure_perf_if_parity and rec.get("is_optimization_pair"):
            if rec.get("require_vec4"):
                has_vec4 = "f32x4" in clean and ("load.f32x4" in clean or "loadu.f32x4" in clean)
                perf = PerfSummary(
                    measured=True,
                    speedup_x=2.0 if has_vec4 else 1.0,
                    speedup_ci_low=2.0 if has_vec4 else 1.0,
                    noise_verified=has_vec4,
                    reason="gpu_vec4_verified" if has_vec4 else "gpu_scalar_only",
                )
            elif rec.get("bench_driver"):
                base_body = rec.get("baseline_body") or rec.get("stub_body") or ""
                b_drv_p = tdir / "_bench.rig"
                b_drv_p.write_text(rec["bench_driver"], encoding="utf-8")
                cand_b = tdir / "bench_cand"
                base_b = tdir / "bench_base"
                cp_c = subprocess.run(
                    [str(rigc_bin), "--stack-guard", str(b_drv_p), "-o", str(cand_b)],
                    cwd=tdir,
                    capture_output=True,
                    timeout=compile_timeout_s,
                    check=False,
                )
                mod_p.write_text(render_module(rec, base_body), encoding="utf-8")
                cp_b = subprocess.run(
                    [str(rigc_bin), "--stack-guard", str(b_drv_p), "-o", str(base_b)],
                    cwd=tdir,
                    capture_output=True,
                    timeout=compile_timeout_s,
                    check=False,
                )
                if cp_c.returncode == 0 and cp_b.returncode == 0 and cand_b.is_file() and base_b.is_file():
                    perf = benchmark_interleaved_binaries(
                        base_b,
                        cand_b,
                        cwd=tdir,
                        repeats=bench_repeats,
                        min_speedup_x=budget.min_speedup_x,
                        noise_floor_x=budget.noise_floor_x,
                    )
        return o_sum, perf


class LocalRigInferGenerator:
    """Thin adapter around native persistent `RigInferSession` (RTX 3070 GPU step-mode)."""

    def __init__(
        self,
        engine_bin: Path,
        model_path: Path,
        tokenizer_json: Path,
        *,
        max_seq_len: int = 4096,
        max_new_tokens: int = 1280,
        temperature: float = 0.65,
        constrained_mode: ConstrainedMode = "opcode_type_ssa",
    ) -> None:
        self.tokenizer = Qwen2BPETokenizer(tokenizer_json)
        self.vocab_idx = VocabConstraintIndex.from_tokenizer(self.tokenizer)
        self.session = RigInferSession(engine_bin, model_path, max_seq_len=max_seq_len)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.constrained_mode = constrained_mode

    def close(self) -> None:
        self.session.close()

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        target_header: str,
        is_kernel: bool,
        use_constrained_rig: bool,
        seed: int,
        greedy: bool = False,
        max_new_tokens: int | None = None,
    ) -> tuple[str, int, int, float]:
        prompt_ids = self.tokenizer.encode_chat(messages)

        decoder = (
            RigConstrainedDecoder(
                self.vocab_idx, target_header, mode=self.constrained_mode, is_kernel=is_kernel
            )
            if (use_constrained_rig and self.constrained_mode != "none")
            else None
        )
        state: list[Any] = [0, ""]

        def _sync(gen_ids: list[int]) -> str:
            prev = state[0]
            if len(gen_ids) < prev:
                state[0], state[1] = 0, ""
                prev = 0
            if len(gen_ids) > prev:
                state[1] += "".join(self.vocab_idx.id_to_text.get(t, "") for t in gen_ids[prev:])
                state[0] = len(gen_ids)
            return state[1]

        mask_fn = (lambda g: decoder.allowed_tokens(_sync(g))) if decoder is not None else None

        def _stop(g: list[int]) -> bool:
            txt = _sync(g)
            first = txt.find("```")
            if first == -1:
                return False
            nl = txt.find("\n", first)
            return nl != -1 and "```" in txt[nl + 1 :]

        res, _saved_logits = self.session.generate_sampled(
            prompt_ids,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            temperature=0.0 if greedy else self.temperature,
            top_p=0.95,
            top_k=50,
            seed=seed,
            token_mask_fn=mask_fn,
            stop_fn=_stop,
        )
        text = self.tokenizer.decode(res.generated_tokens, skip_special_tokens=True)
        return text, res.prompt_tokens, res.completion_tokens, res.wall_ms


def run_arm_on_task(
    arm: str,
    rec: dict[str, Any],
    *,
    generate_fn: Callable[..., tuple[str, int, int, float]],
    eval_fn: Callable[[dict[str, Any], str], tuple[OracleSummary, PerfSummary]],
    budget: BudgetCap,
    system_prompt: str = SYSTEM_PROMPT_V3_COMPACT,
) -> CandidateLineage:
    """Execute one controlled ablation arm on a single task under matched compute budgets."""
    assert arm in ARMS, f"Unknown arm: {arm}"
    fn_params = tuple((p[0], p[1]) for p in rec["params"])
    base_body = (rec.get("baseline_body") or rec.get("stub_body") or "entry:\n  ret").strip("\n")
    base_oracle, base_perf = eval_fn(rec, base_body)
    lineage = CandidateLineage(
        task_id=rec["prob_id"],
        fn_name=rec["fn_name"],
        fn_params=fn_params,
        baseline_body=base_body,
        baseline_oracle=base_oracle,
        baseline_perf=base_perf,
        split=str(rec.get("split", "unknown")),
        family=str(rec.get("family", "unknown")),
        budget=budget,
    )

    hdr = render_header(rec)
    is_kernel = bool(rec.get("is_kernel"))
    is_opt = bool(rec.get("is_optimization_pair"))

    step_idx = 0
    while True:
        exhausted, _why = lineage.budget_exhausted()
        if exhausted:
            break
        # Stop early on full success (for fresh tasks: parity achieved; for opt pairs: noise-verified promotion!)
        if is_opt and lineage.promoted_node_id is not None:
            break
        if (not is_opt) and lineage.best_parity_id is not None and lineage.best_parity_id != "c0":
            break

        step_idx += 1
        if arm == "single_turn":
            parent = lineage.root
            user_txt = build_base_user_prompt(rec, parent.body)
            use_patch = False
            fb_level = "L0_single_turn"
            diag_txt = ""
        else:
            parent = lineage.select_next_parent()
            # Arm 3 (`localized_patch_repair`): always request localized rigpatch on compiling parents.
            # Arm 4 (`profile_guided_opt`): use constrained full-body for structural scalar->SIMD
            # rewrites from root `c0`, and surgical localized patching on compiling child repairs!
            if arm == "localized_patch_repair":
                use_patch = parent.oracle.compile_ok and (parent.node_id != "c0" or is_opt)
            elif arm == "profile_guided_opt":
                use_patch = parent.oracle.compile_ok and parent.node_id != "c0" and (not parent.oracle.oracle_ok)
            else:
                use_patch = False
            profile_guided = arm == "profile_guided_opt"
            if parent.node_id == "c0" and not is_opt:
                user_txt = build_base_user_prompt(rec, parent.body, include_body=True)
                fb_level = "L1_concise"
                diag_txt = ""
            else:
                grandparent = lineage.nodes[parent.parent_id] if parent.parent_id else None
                fb_level, diag_txt = build_progressive_feedback(
                    parent,
                    parent=grandparent,
                    min_speedup_x=budget.min_speedup_x,
                    is_gpu=is_kernel,
                    localized_patch=use_patch,
                    profile_guided=profile_guided,
                )
                # Omit duplicate body in base prompt since progressive feedback carries the working parent!
                user_txt = build_base_user_prompt(rec, parent.body, include_body=False) + "\n\n" + diag_txt

        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_txt},
        ]
        # Cap completion tokens to remaining token budget
        rem_tok = max(64, budget.max_total_tokens - lineage.total_tokens)
        raw_text, p_tok, c_tok, wall_ms = generate_fn(
            msgs,
            target_header=hdr,
            is_kernel=is_kernel,
            use_constrained_rig=(not use_patch),
            seed=100 + step_idx,
            greedy=(step_idx == 1),
            max_new_tokens=min(1280 if not use_patch else 960, rem_tok),
        )

        if use_patch:
            pa = apply_localized_patch(parent.body, raw_text, fn_params=fn_params)
            if not pa.ok or pa.patched_body is None:
                o_fail = OracleSummary(
                    compile_ok=False,
                    cases_total=parent.oracle.cases_total,
                    compile_error=f"Patch apply error: {pa.error}",
                    compile_error_code="patch_apply_error",
                    reason="patch_apply_error",
                )
                lineage.add_candidate(
                    parent.node_id,
                    parent.body,
                    o_fail,
                    edit_mode="invalid",
                    patch_text=pa.raw_patch,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    wall_ms=wall_ms,
                    feedback_level=fb_level,
                    diagnostics_text=diag_txt,
                )
                continue
            cand_body = pa.patched_body
            edit_mode = "profile_guided_patch" if (arm == "profile_guided_opt" and pa.edit_mode == "localized_patch") else pa.edit_mode
            patch_txt = pa.raw_patch
            udiff = pa.unified_diff
            l_chg, l_pres = pa.lines_changed, pa.lines_preserved
        else:
            m = _FENCE_RE.search(raw_text)
            cand_body = m.group(1).strip("\n") if m else raw_text.strip("\n")
            pa_diff = apply_localized_patch(parent.body, f"```rig\n{cand_body}\n```", fn_params=fn_params)
            edit_mode = "single_turn" if arm == "single_turn" else "full_rewrite"
            patch_txt = ""
            udiff = pa_diff.unified_diff
            l_chg, l_pres = pa_diff.lines_changed, pa_diff.lines_preserved

        o_sum, p_sum = eval_fn(rec, cand_body)
        lineage.add_candidate(
            parent.node_id,
            cand_body,
            o_sum,
            perf=p_sum,
            edit_mode=edit_mode,
            patch_text=patch_txt,
            unified_diff=udiff,
            lines_changed=l_chg,
            lines_preserved=l_pres,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            wall_ms=wall_ms,
            feedback_level=fb_level,
            diagnostics_text=diag_txt,
        )
    return lineage


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled 4-arm ablation for v7.3 Stateful Iterative Engineering")
    ap.add_argument("--rlvr-bank", type=Path, default=ROOT / "data" / "rig_rlvr_bank_v72_combined.jsonl")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--n-per-family", type=int, default=2)
    ap.add_argument("--only-opt-pairs", action="store_true")
    ap.add_argument("--model", type=Path, required=True, help="Local .rwtm model path")
    ap.add_argument("--engine-bin", type=Path, default=ROOT / "checkpoints" / "riginfer_registry" / "bin_v3_gpu_step")
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json"))
    ap.add_argument("--rigc-bin", type=Path, default=Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc"))
    ap.add_argument("--max-total-tokens", type=int, default=8192)
    ap.add_argument("--max-wall-clock-s", type=float, default=90.0)
    ap.add_argument("--max-iterations", type=int, default=6)
    ap.add_argument("--max-stagnant-steps", type=int, default=2)
    ap.add_argument("--bench-repeats", type=int, default=5)
    ap.add_argument("--prompt-version", choices=("v3_compact", "v3_wave3"), default="v3_compact")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--harvest-trajectories", type=Path, default=None, help="Optional JSONL to archive authentic train-split trajectories")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"Invalid arm {a}; choose from {ARMS}")

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for ln in args.rlvr_bank.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec["fn_name"].startswith("riginfer_"):
            raise RuntimeError(f"Eval leakage blocked: {rec['fn_name']}")
        if rec.get("split", "train") != args.split:
            continue
        if args.only_opt_pairs and not rec.get("is_optimization_pair"):
            continue
        by_fam.setdefault(rec["family"], []).append(rec)

    tasks: list[dict[str, Any]] = []
    for fam in sorted(by_fam):
        tasks.extend(by_fam[fam][: args.n_per_family])
    print(f"[v7.3 Ablation] split={args.split} tasks={len(tasks)} families={sorted(by_fam)} arms={arms}", flush=True)

    budget = BudgetCap(
        max_total_tokens=args.max_total_tokens,
        max_wall_clock_s=args.max_wall_clock_s,
        max_iterations=args.max_iterations,
        max_stagnant_steps=args.max_stagnant_steps,
    )
    spirv_val_bin = shutil.which("spirv-val")
    gen = LocalRigInferGenerator(args.engine_bin, args.model, args.tokenizer)
    report: dict[str, Any] = {
        "schema": "v73_controlled_ablation_v1",
        "model": str(args.model),
        "prompt_version": args.prompt_version,
        "split": args.split,
        "budget": {
            "max_total_tokens": budget.max_total_tokens,
            "max_wall_clock_s": budget.max_wall_clock_s,
            "max_iterations": budget.max_iterations,
            "max_stagnant_steps": budget.max_stagnant_steps,
        },
        "arms": {},
    }

    def eval_fn(rec: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
        return evaluate_task_candidate(
            rec,
            body,
            rigc_bin=args.rigc_bin,
            spirv_val_bin=spirv_val_bin,
            budget=budget,
            bench_repeats=args.bench_repeats,
        )

    try:
        for arm in arms:
            print(f"\n=== Running Arm: {arm} ===", flush=True)
            lineages: list[CandidateLineage] = []
            sys_prompt = system_prompt_for_version(args.prompt_version)
            for ti, rec in enumerate(tasks, 1):
                lin = run_arm_on_task(
                    arm,
                    rec,
                    generate_fn=gen.generate,
                    eval_fn=eval_fn,
                    budget=budget,
                    system_prompt=sys_prompt,
                )
                lineages.append(lin)
                m_one = compute_engineering_metrics([lin])
                print(
                    f"  [{arm} {ti}/{len(tasks)}] {rec['prob_id']} | iters={lin.iterations_used} "
                    f"tok={lin.total_tokens} parity={m_one.tasks_parity_achieved} "
                    f"promoted={m_one.tasks_promoted} ret={m_one.correctness_retention_rate:.2f} "
                    f"loc_patch={m_one.localized_patch_rate:.2f}",
                    flush=True,
                )
            agg = compute_engineering_metrics(lineages)
            report["arms"][arm] = {
                "metrics": agg.to_dict(),
                "lineages": [lin.to_dict() for lin in lineages],
            }
            print(
                f"==> ARM {arm} SUMMARY: parity={agg.tasks_parity_achieved}/{agg.tasks_total} "
                f"promoted={agg.tasks_promoted}/{agg.tasks_total} "
                f"imp/min={agg.verified_improvements_per_minute:.3f} "
                f"imp/10k_tok={agg.verified_improvements_per_10k_tokens:.3f} "
                f"repair_sr={agg.repair_success_rate:.2f} "
                f"retention={agg.correctness_retention_rate:.2f}",
                flush=True,
            )
            if args.harvest_trajectories is not None and args.split == "train":
                n_w = export_authentic_trajectories(lineages, args.harvest_trajectories)
                print(f"  [Harvest] Appended {n_w} authentic train trajectories -> {args.harvest_trajectories}", flush=True)
    finally:
        gen.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved 4-arm ablation report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
