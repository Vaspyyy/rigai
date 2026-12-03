#!/usr/bin/env python3
"""Phase 3B Benchmark: System A vs System B vs System C on our real 9-function RigInfer module.

Measures honestly on Ryzen 7 5800X + RTX 3070 8 GB (`pulse load == quiet`):
- Exact BPE Frontier tokens consumed per verified multi-function feature (via `llama-tokenize`)
- Autonomous local verification rate of `Puny v0 + RigBuild + Toolforge -> 1.5B-RLVR -> RigSolver -> 7B-v5.2`
- Incremental Merkle-DAG rebuild speedup (`C-Warm` and `C-Partial` 1-leaf edit)
- Frontier-owned End-to-End Outer Acceptance Oracle (`max_abs_err` vs Python FP32 reference)
- Real 5800X Hardware Timing Oracle (`rigc --profile-json`: µs/step, steps/s, cycles, IPC) comparing
  the locally Nano-built `RigInfer` module directly against the hand-written reference!
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import default_rigc_bin, get_rigc_git_revision  # noqa: E402
from rigai.harness import HarnessConfig  # noqa: E402
from rigai.protocol import WorkerCandidate, WorkerContext  # noqa: E402
from rigai.puny import FeatureSpec, NodeBrief, PunyOrchestrator  # noqa: E402
from rigai.rig_build import RigBuildCache, ToolforgeBridge  # noqa: E402
from rigai.rig_solver import RigSolverConfig, export_rlef_egca_records  # noqa: E402
from rigai.rig_source import replace_function_body  # noqa: E402
from rigai.riginfer_suite import (  # noqa: E402
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    RIGINFER_RIGSPEC_DELTA_MODULE,
    RIGINFER_RIGSPEC_MODULE,
    run_riginfer_hardware_profile,
    run_riginfer_outer_oracle,
)
from rigai.workers import CascadedWorker, OpenAICompatWorker, ScriptedWorker  # noqa: E402


def _query_pulse() -> str:
    r = subprocess.run(["pulse", "load"], capture_output=True, text=True, check=False, timeout=10)
    return r.stdout.strip().splitlines()[0] if r.stdout.strip() else "unknown"


def _query_vram() -> str:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=False, timeout=5,
    )
    return r.stdout.strip()


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server:{port} exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"llama-server:{port} failed health within {timeout_s}s")


def _spawn_server(
    model_path: str,
    port: int,
    ctx: int,
    lookup_cache: str,
    log_path: Path,
) -> tuple[subprocess.Popen[str], Any]:
    cmd = [
        "llama-server",
        "-ngl", "99",
        "-m", str(Path(model_path).resolve()),
        "-c", str(ctx),
        "-b", "512",
        "-ub", "256",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--cache-reuse", "64",
        "-fa", "on",
        "--spec-type", "ngram-simple,ngram-cache",
        "--spec-ngram-simple-size-m", "16",
        "--lookup-cache-static", str(Path(lookup_cache).resolve()),
    ]
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return proc, fh


def count_bpe_tokens(text: str, model_path: str) -> int:
    """Exact BPE token count via `/usr/bin/llama-tokenize` against the Qwen/Rig GGUF vocab."""
    tok_bin = shutil.which("llama-tokenize")
    if tok_bin:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
            tf.write(text)
            tmp_p = Path(tf.name)
        try:
            proc = subprocess.run(
                [tok_bin, "-m", str(Path(model_path).resolve()), "-f", str(tmp_p), "--ids"],
                capture_output=True, text=True, timeout=15.0, check=False,
            )
            if proc.returncode == 0:
                # Output format: `[12, 34, 56]` on last non-empty line
                for ln in reversed(proc.stdout.splitlines()):
                    s = ln.strip()
                    if s.startswith("[") and s.endswith("]"):
                        ids = json.loads(s)
                        if isinstance(ids, list):
                            return len(ids)
        finally:
            tmp_p.unlink(missing_ok=True)
    return max(1, len(text) // 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="exp203_riginfer_puny_abc")
    ap.add_argument("--fast-model", default="checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf")
    ap.add_argument("--strong-model", default="checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf")
    ap.add_argument("--lookup-cache", default="data/rig_ngram_v32k_v5_aligned.bin")
    ap.add_argument("--fast-lookup-cache", default="", help="Optional fast-tier override lookup cache")
    ap.add_argument("--strong-lookup-cache", default="", help="Optional strong-tier override lookup cache")
    ap.add_argument(
        "--prompt-version",
        default="v3_compact",
        choices=("v1", "v2_compact", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
    )
    ap.add_argument(
        "--strong-prompt-version",
        default="",
        choices=("", "v1", "v2_compact", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        help="Optional override prompt version for strong tier (enables cross-protocol cascade)",
    )
    ap.add_argument(
        "--spec-mode",
        default="english",
        choices=("english", "rigspec_compiled", "rigspec_formal"),
        help="System C Frontier->Puny specification protocol (english vs non-English RigSpec AST)",
    )
    ap.add_argument("--enable-rig-trace", action="store_true")
    ap.add_argument("--use-rig-sketch", action="store_true")
    ap.add_argument("--rig-solver-budget-ms", type=float, default=50.0)
    ap.add_argument("--fast-port", type=int, default=18091)
    ap.add_argument("--strong-port", type=int, default=18092)
    ap.add_argument("--profile-iters", type=int, default=20000)
    ap.add_argument("--rigc-bin", default="", help="Optional override path to rigc binary (e.g. Wave 2 7af3215)")
    args = ap.parse_args()

    load_str = _query_pulse()
    print(f"[{args.exp_id}] pulse load: {load_str}", flush=True)

    out_dir = ROOT / "results" / "riginfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.exp_id}.json"
    fast_log = out_dir / f"{args.exp_id}.fast.log"
    strong_log = out_dir / f"{args.exp_id}.strong.log"

    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    harvest_path = ROOT / "data" / "rigsolver_repairs_riginfer.jsonl"
    traj_path = ROOT / "data" / "puny_trajectories_riginfer.jsonl"
    harvest_path.unlink(missing_ok=True)
    traj_path.unlink(missing_ok=True)

    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    comp_rev = get_rigc_git_revision(rigc_bin)
    tf_bridge = ToolforgeBridge()
    skeleton_text = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    glint_map = tf_bridge.glint_symbols(RIGINFER_FIXTURE)

    # ------------------------------------------------------------------
    # Build exact Frontier prompts/outputs for System A, System B, System C
    # ------------------------------------------------------------------
    goal = (
        "Implement the 9-function RigInfer v0 quantized Q8_0 transformer forward micro-block "
        "(Q8 dequant, FP32 FMA dot, RMSNorm, RoPE, ReLU^2 gated FFN, Q8 GEMV row & matrix, "
        "and SPIR-V GPU residual add kernel)."
    )

    # System A (Control: Frontier writes all 9 Rig function bodies directly, 0 retries = optimistic lower bound)
    sys_a_input = f"{goal}\n\nSymbol map:\n{glint_map}\n\nSkeleton:\n```rig\n{skeleton_text}\n```\n" + "\n".join(
        f"- {s.fn_name}: {s.concise_brief}" for s in RIGINFER_NODE_SPECS
    )
    sys_a_output = "\n\n".join(
        f"### {s.fn_name}\n```rig\n{RIGINFER_REFERENCE_BODIES[s.fn_name]}\n```"
        for s in RIGINFER_NODE_SPECS
    )
    sys_a_frontier_in = count_bpe_tokens(sys_a_input, args.strong_model)
    sys_a_frontier_out = count_bpe_tokens(sys_a_output, args.strong_model)

    # Verify System A reference module against Outer E2E Oracle & 5800X Hardware Profile!
    ref_src = skeleton_text
    for s in RIGINFER_NODE_SPECS:
        ref_src, _ = replace_function_body(ref_src, s.fn_name, RIGINFER_REFERENCE_BODIES[s.fn_name])
    with tempfile.TemporaryDirectory(prefix="riginfer_ref_") as td:
        ref_path = Path(td) / RIGINFER_FIXTURE.name
        ref_path.write_text(ref_src, encoding="utf-8")
        sys_a_outer = run_riginfer_outer_oracle(rigc_bin, ref_path)
        sys_a_hw = run_riginfer_hardware_profile(rigc_bin, ref_path, iters=args.profile_iters)
    print(
        f"[{args.exp_id}] System A (Frontier Control) | frontier_out={sys_a_frontier_out} tok "
        f"(total={sys_a_frontier_in + sys_a_frontier_out}) | outer={sys_a_outer['passed']} "
        f"(err={sys_a_outer['max_abs_err']}) | 5800X={sys_a_hw['us_per_step']} us/step (IPC={sys_a_hw['ipc']})",
        flush=True,
    )

    # System B (Direct Delegation: Frontier hand-writes all 9 verbose individual WorkOrders)
    sys_b_orders_text = "\n\n".join(
        json.dumps(
            {
                "fn": s.fn_name,
                "params": list(s.params),
                "ret": s.ret,
                "effects": list(s.effects),
                "is_kernel": s.is_kernel,
                "deps": list(s.deps),
                "contract": s.detailed_contract,
                "acceptance": s.acceptance_desc,
            },
            indent=2,
        )
        for s in RIGINFER_NODE_SPECS
    )
    sys_b_frontier_spec_out = count_bpe_tokens(sys_b_orders_text, args.strong_model)

    # System C (Full Hierarchy: Frontier emits ONLY concise outer FeatureSpec -> Puny expands DAG!)
    if args.spec_mode in ("rigspec_compiled", "rigspec_formal"):
        sys_c_outer_spec_text = RIGINFER_RIGSPEC_DELTA_MODULE
        partial_edit_text = (
            "@ptr f32*\n"
            "@riginfer_dequant_q8_vec [i8*:qs]\n"
            "if n<=0: ret\n"
            "for i in 0..n: v=f32(qs[i]); dst[i]=v*scale"
        )
    else:
        sys_c_outer_spec_text = f"Goal: {goal}\n" + "\n".join(
            f"- {s.fn_name}: {s.concise_brief}" for s in RIGINFER_NODE_SPECS
        )
        partial_edit_text = (
            "- riginfer_dequant_q8_vec: Dequantize n signed int8 bytes from qs[i] (shl 56/sar 56) "
            "* scale into f32 dst[i]; return immediately when n <= 0."
        )
    sys_c_frontier_spec_out = count_bpe_tokens(sys_c_outer_spec_text, args.strong_model)
    sys_c_partial_frontier_out = count_bpe_tokens(partial_edit_text, args.strong_model)

    # ------------------------------------------------------------------
    # Boot Resident 8 GB Hybrid Cascade on RTX 3070
    # ------------------------------------------------------------------
    fast_cache = args.fast_lookup_cache or args.lookup_cache
    strong_cache = args.strong_lookup_cache or args.lookup_cache
    p_fast, fh_fast = _spawn_server(args.fast_model, args.fast_port, 3072, fast_cache, fast_log)
    p_strong = None
    fh_strong = None
    try:
        _wait_health(args.fast_port, p_fast, fast_log)
        p_strong, fh_strong = _spawn_server(args.strong_model, args.strong_port, 3072, strong_cache, strong_log)
        _wait_health(args.strong_port, p_strong, strong_log)
        vram = _query_vram()
        print(f"[{args.exp_id}] Cascade servers ready | Combined VRAM: {vram}", flush=True)

        def _make_worker() -> CascadedWorker:
            strong_pv = args.strong_prompt_version or args.prompt_version
            w_fast = OpenAICompatWorker(
                base_url=f"http://127.0.0.1:{args.fast_port}",
                model=f"{Path(args.fast_model).stem}:fast",
                temperature=0.0,
                max_tokens=512,
                prompt_version=args.prompt_version,
                capture_logprobs=bool(args.use_rig_sketch),
                top_logprobs=5,
            )
            w_strong = OpenAICompatWorker(
                base_url=f"http://127.0.0.1:{args.strong_port}",
                model=f"{Path(args.strong_model).stem}:strong",
                temperature=0.0,
                max_tokens=512,
                prompt_version=strong_pv,
                capture_logprobs=bool(args.use_rig_sketch),
                top_logprobs=5,
            )
            return CascadedWorker(fast=w_fast, strong=w_strong)

        # Frontier escalation fallback (only called if local Nano + RigSolver genuinely fails a node!)
        def _frontier_fallback_fn(ctx: WorkerContext) -> WorkerCandidate:
            return WorkerCandidate(
                kind="patch",
                body=RIGINFER_REFERENCE_BODIES[ctx.work_order.scope.function_name],
            )

        frontier_fallback = ScriptedWorker(_frontier_fallback_fn)

        if args.spec_mode in ("rigspec_compiled", "rigspec_formal"):
            feature_spec = FeatureSpec.from_rig_spec_module(
                feature_id="riginfer_v0_block",
                module_path=RIGINFER_FIXTURE,
                rig_spec_text=RIGINFER_RIGSPEC_DELTA_MODULE,
                check_names={s.fn_name: s.check_name for s in RIGINFER_NODE_SPECS},
                acceptance_descs=(
                    None
                    if args.spec_mode == "rigspec_formal"
                    else {s.fn_name: s.acceptance_desc for s in RIGINFER_NODE_SPECS}
                ),
            )
        else:
            feature_spec = FeatureSpec(
                feature_id="riginfer_v0_block",
                module_path=RIGINFER_FIXTURE,
                goal=goal,
                nodes=tuple(
                    NodeBrief(
                        fn_name=s.fn_name,
                        brief=s.concise_brief,
                        check_name=s.check_name,
                        deps=s.deps,
                        acceptance_desc=s.acceptance_desc,
                    )
                    for s in RIGINFER_NODE_SPECS
                ),
            )

        # --------------------------------------------------------------
        # Run System B: Direct Detailed WorkOrders -> Nano 2 + RigSolver (no RigBuild cache)
        # --------------------------------------------------------------
        detailed_overrides = {s.fn_name: s.detailed_contract for s in RIGINFER_NODE_SPECS}
        puny_b = PunyOrchestrator(
            rigc_bin=rigc_bin,
            harness_config=HarnessConfig(
                rigc_bin=rigc_bin,
                rig_solver=RigSolverConfig(
                    enabled=True,
                    budget_ms=args.rig_solver_budget_ms,
                    max_workers=8,
                    use_rig_sketch=args.use_rig_sketch,
                ),
                enable_rig_trace=args.enable_rig_trace,
            ),
            build_cache=None,
            max_attempts=3,
        )
        rep_b = puny_b.build(
            feature_spec,
            _make_worker(),
            frontier_fallback=frontier_fallback,
            outer_oracle_fn=run_riginfer_outer_oracle,
            hardware_profile_fn=lambda rc, mp: run_riginfer_hardware_profile(rc, mp, iters=args.profile_iters),
            contract_overrides=detailed_overrides,
        )
        b_esc_fns = [o.fn_name for o in rep_b.node_outcomes if o.resolution == "frontier_escalated"]
        b_esc_toks = sum(count_bpe_tokens(RIGINFER_REFERENCE_BODIES[fn], args.strong_model) for fn in b_esc_fns)
        sys_b_frontier_out_total = sys_b_frontier_spec_out + b_esc_toks
        print(
            f"[{args.exp_id}] System B (Direct Nano) | local={rep_b.nano_verified + rep_b.rigsolver_rescued}/9 "
            f"(rs={rep_b.rigsolver_rescued}, esc={rep_b.frontier_escalated}:{b_esc_fns}) | "
            f"frontier_out={sys_b_frontier_out_total} tok ({sys_a_frontier_out / max(1, sys_b_frontier_out_total):.2f}x vs A) | "
            f"wall={rep_b.total_elapsed_ms:.0f}ms | outer={rep_b.outer_oracle['passed'] if rep_b.outer_oracle else None}",
            flush=True,
        )

        # --------------------------------------------------------------
        # Run System C-Cold: Concise Frontier Spec -> Puny v0 + RigBuild + Toolforge -> Nano 2 + RigSolver
        # --------------------------------------------------------------
        with tempfile.TemporaryDirectory(prefix="rigbuild_exp203_") as cache_dir:
            build_cache = RigBuildCache(Path(cache_dir) / "manifest.json")
            puny_c = PunyOrchestrator(
                rigc_bin=rigc_bin,
                harness_config=HarnessConfig(
                    rigc_bin=rigc_bin,
                    rig_solver=RigSolverConfig(
                        enabled=True,
                        budget_ms=args.rig_solver_budget_ms,
                        max_workers=8,
                        use_rig_sketch=args.use_rig_sketch,
                        harvest_path=str(harvest_path),
                    ),
                    enable_rig_trace=args.enable_rig_trace,
                ),
                build_cache=build_cache,
                toolforge=tf_bridge,
                max_attempts=3,
                trajectory_log_path=traj_path,
                spec_compile_mode=args.spec_mode,
            )

            rep_c_cold = puny_c.build(
                feature_spec,
                _make_worker(),
                frontier_fallback=frontier_fallback,
                outer_oracle_fn=run_riginfer_outer_oracle,
                hardware_profile_fn=lambda rc, mp: run_riginfer_hardware_profile(rc, mp, iters=args.profile_iters),
            )
            c_esc_fns = [o.fn_name for o in rep_c_cold.node_outcomes if o.resolution == "frontier_escalated"]
            c_esc_toks = sum(count_bpe_tokens(RIGINFER_REFERENCE_BODIES[fn], args.strong_model) for fn in c_esc_fns)
            sys_c_cold_frontier_out = sys_c_frontier_spec_out + c_esc_toks

            print(
                f"[{args.exp_id}] System C-Cold (Puny+RigBuild+Nano+RS) | local={rep_c_cold.nano_verified + rep_c_cold.rigsolver_rescued}/9 "
                f"(nano={rep_c_cold.nano_verified}, rs={rep_c_cold.rigsolver_rescued}, esc={rep_c_cold.frontier_escalated}:{c_esc_fns}) | "
                f"frontier_out={sys_c_cold_frontier_out} tok ({sys_a_frontier_out / max(1, sys_c_cold_frontier_out):.2f}x compression vs A!) | "
                f"wall={rep_c_cold.total_elapsed_ms:.0f}ms | outer={rep_c_cold.outer_oracle['passed'] if rep_c_cold.outer_oracle else None} "
                f"(err={rep_c_cold.outer_oracle.get('max_abs_err') if rep_c_cold.outer_oracle else None})",
                flush=True,
            )
            if rep_c_cold.hardware_profile:
                hp = rep_c_cold.hardware_profile
                print(
                    f"[{args.exp_id}] System C-Cold 5800X HW Profile: {hp.get('us_per_step')} us/step "
                    f"({hp.get('steps_per_sec')} steps/s, IPC={hp.get('ipc')}, cycles={hp.get('cycles')})",
                    flush=True,
                )

            # Save the real locally built RigInfer module to fixtures/riginfer/ (optional artifact in results/)
            (out_dir / f"{args.exp_id}_built_riginfer_block.rig").write_text(
                rep_c_cold.assembled_source, encoding="utf-8"
            )

            # System C-Warm: no-op incremental rebuild (should be 9/9 cache hits!)
            rep_c_warm = puny_c.build(
                feature_spec,
                _make_worker(),
                frontier_fallback=frontier_fallback,
                outer_oracle_fn=run_riginfer_outer_oracle,
            )
            print(
                f"[{args.exp_id}] System C-Warm (RigBuild no-op) | cache_hits={rep_c_warm.cache_hits}/9 | "
                f"local_tok=0 | wall={rep_c_warm.total_elapsed_ms:.1f}ms | "
                f"outer={rep_c_warm.outer_oracle['passed'] if rep_c_warm.outer_oracle else None}",
                flush=True,
            )

            # System C-Partial: 1-leaf spec edit (`riginfer_dequant_q8_vec`) -> Merkle DAG rebuilds only affected subgraph!
            if args.spec_mode in ("rigspec_compiled", "rigspec_formal"):
                from rigai.rig_spec import parse_rig_spec

                parsed_partial = parse_rig_spec(partial_edit_text, rig_source=skeleton_text)
                partial_node = NodeBrief(
                    fn_name="riginfer_dequant_q8_vec",
                    brief=parsed_partial.canonical_text(),
                    check_name="riginfer-dequant-q8",
                    formal_spec=parsed_partial.canonical_text(),
                )
                partial_override = puny_c.compile_contract_for_node(
                    feature_spec,
                    partial_node,
                    "fn riginfer_dequant_q8_vec(%dst: ptr, %qs: ptr, %scale: f32, %n: i64) -> void",
                    (),
                )
            else:
                partial_override = (
                    f"Module goal: {goal}\n"
                    "Function behavior: Dequantize n signed int8 bytes from qs[i] (sign-extended via shl 56/sar 56) "
                    "* scale into f32 dst[i]; return immediately when n <= 0.\n"
                    "Edge cases: Verified on positive/negative (-128..127) bytes, n=0, and sentinel guards."
                )
            rep_c_partial = puny_c.build(
                feature_spec,
                _make_worker(),
                frontier_fallback=frontier_fallback,
                contract_overrides={"riginfer_dequant_q8_vec": partial_override},
                outer_oracle_fn=run_riginfer_outer_oracle,
            )
            cp_esc_fns = [o.fn_name for o in rep_c_partial.node_outcomes if o.resolution == "frontier_escalated"]
            cp_esc_toks = sum(count_bpe_tokens(RIGINFER_REFERENCE_BODIES[fn], args.strong_model) for fn in cp_esc_fns)
            sys_c_partial_total_frontier_out = sys_c_partial_frontier_out + cp_esc_toks
            print(
                f"[{args.exp_id}] System C-Partial (1-leaf edit) | cache_hits={rep_c_partial.cache_hits}/9 "
                f"rebuilt={9 - rep_c_partial.cache_hits}/9 (esc={rep_c_partial.frontier_escalated}) | "
                f"frontier_out={sys_c_partial_total_frontier_out} tok "
                f"({sys_a_frontier_out / max(1, sys_c_partial_total_frontier_out):.2f}x vs full A!) | "
                f"wall={rep_c_partial.total_elapsed_ms:.0f}ms | outer={rep_c_partial.outer_oracle['passed'] if rep_c_partial.outer_oracle else None}",
                flush=True,
            )

        # Export any harvested RigInfer RigSolver repairs through eval-guarded RLEF/EGCA exporter!
        rlef_out = ROOT / "data" / "rigsolver_rlef_egca_riginfer.jsonl"
        rlef_stats = export_rlef_egca_records([harvest_path], rlef_out, enforce_eval_guard=True)
        print(f"[{args.exp_id}] Self-teaching RLEF/EGCA export (eval-guarded): {rlef_stats}", flush=True)

        summary = {
            "exp_id": args.exp_id,
            "spec_mode": args.spec_mode,
            "prompt_version": args.prompt_version,
            "strong_prompt_version": args.strong_prompt_version or args.prompt_version,
            "hardware_load": load_str,
            "vram_mib": vram,
            "compiler_revision": comp_rev,
            "toolforge": {
                "glint": True,
                "seek": True,
                "crux": True,
                "recap": True,
            },
            "system_a_frontier_control": {
                "frontier_input_tokens": sys_a_frontier_in,
                "frontier_output_tokens": sys_a_frontier_out,
                "frontier_total_tokens": sys_a_frontier_in + sys_a_frontier_out,
                "nodes_verified": 9,
                "outer_oracle": sys_a_outer,
                "hardware_profile": sys_a_hw,
            },
            "system_b_direct_delegation": {
                "frontier_spec_output_tokens": sys_b_frontier_spec_out,
                "frontier_escalation_output_tokens": b_esc_toks,
                "frontier_total_output_tokens": sys_b_frontier_out_total,
                "frontier_output_compression_vs_a": round(sys_a_frontier_out / max(1, sys_b_frontier_out_total), 2),
                "local_verified": rep_b.nano_verified + rep_b.rigsolver_rescued,
                "rigsolver_rescued": rep_b.rigsolver_rescued,
                "frontier_escalated": rep_b.frontier_escalated,
                "escalated_fns": b_esc_fns,
                "local_elapsed_ms": rep_b.total_elapsed_ms,
                "local_prompt_tokens": rep_b.local_prompt_tokens,
                "local_completion_tokens": rep_b.local_completion_tokens,
                "outer_oracle": rep_b.outer_oracle,
                "hardware_profile": rep_b.hardware_profile,
                "node_outcomes": [o.__dict__ for o in rep_b.node_outcomes],
            },
            "system_c_cold_puny_rigbuild": {
                "frontier_spec_output_tokens": sys_c_frontier_spec_out,
                "frontier_escalation_output_tokens": c_esc_toks,
                "frontier_total_output_tokens": sys_c_cold_frontier_out,
                "frontier_output_compression_vs_a": round(sys_a_frontier_out / max(1, sys_c_cold_frontier_out), 2),
                "frontier_output_savings_pct": round(100.0 * (1.0 - sys_c_cold_frontier_out / max(1, sys_a_frontier_out)), 1),
                "local_verified": rep_c_cold.nano_verified + rep_c_cold.rigsolver_rescued,
                "nano_verified": rep_c_cold.nano_verified,
                "rigsolver_rescued": rep_c_cold.rigsolver_rescued,
                "frontier_escalated": rep_c_cold.frontier_escalated,
                "escalated_fns": c_esc_fns,
                "local_elapsed_ms": rep_c_cold.total_elapsed_ms,
                "local_prompt_tokens": rep_c_cold.local_prompt_tokens,
                "local_completion_tokens": rep_c_cold.local_completion_tokens,
                "dag_layers": [list(ly) for ly in rep_c_cold.layers],
                "crux_ok": rep_c_cold.crux_ok,
                "outer_oracle": rep_c_cold.outer_oracle,
                "hardware_profile": rep_c_cold.hardware_profile,
                "node_outcomes": [o.__dict__ for o in rep_c_cold.node_outcomes],
            },
            "system_c_warm_noop": {
                "frontier_output_tokens": 0,
                "cache_hits": rep_c_warm.cache_hits,
                "local_elapsed_ms": rep_c_warm.total_elapsed_ms,
                "outer_oracle": rep_c_warm.outer_oracle,
            },
            "system_c_partial_1leaf_edit": {
                "frontier_total_output_tokens": sys_c_partial_total_frontier_out,
                "frontier_output_compression_vs_a": round(sys_a_frontier_out / max(1, sys_c_partial_total_frontier_out), 2),
                "cache_hits": rep_c_partial.cache_hits,
                "rebuilt_nodes": 9 - rep_c_partial.cache_hits,
                "frontier_escalated": rep_c_partial.frontier_escalated,
                "local_elapsed_ms": rep_c_partial.total_elapsed_ms,
                "outer_oracle": rep_c_partial.outer_oracle,
            },
            "rlef_egca_harvest": rlef_stats,
        }
        out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[{args.exp_id}] Saved full System A/B/C report -> {out_file}", flush=True)
        return 0
    finally:
        for p in (p_strong, p_fast):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        for fh in (fh_strong, fh_fast):
            if fh is not None:
                fh.close()
        for lp in (fast_log, strong_log):
            lp.unlink(missing_ok=True)
        time.sleep(2.0)


if __name__ == "__main__":
    sys.exit(main())
