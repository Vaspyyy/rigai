"""CLI for checking the local RigAI environment and running Milestone 1 work orders."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from rigai.bench import run_benchmark_suite
from rigai.capacity import plan_fleet, probe_host_resources
from rigai.compiler import VerifierInfraError, default_rigc_bin, get_rigc_git_revision
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerCandidate,
)
from rigai.rig_solver import RigSolverConfig
from rigai.rig_source import sha256_text
from rigai.parallel_worker import ParallelRigVerifiedWorker
from rigai.tasks import build_milestone1_suite
from rigai.tasks_v2 import build_dev_v2_suite, build_holdout_v2_suite
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.tasks_v3_holdout import build_holdout_v3_suite
from rigai.tasks_v4_holdout import build_holdout_v4_suite
from rigai.workers import OpenAICompatWorker, ScriptedWorker


def _default_chunk_fixture() -> Path:
    return Path(__file__).resolve().parents[2] / "fixtures" / "voxel" / "chunk.rig"


def make_chunk_index_order(
    target_file: Path,
    compiler_rev: str,
    *,
    contract: str | None = None,
    digest_override: str | None = None,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> WorkOrder:
    src = target_file.read_text(encoding="utf-8")
    digest = digest_override if digest_override is not None else sha256_text(src)
    default_contract = (
        "Coordinates x, y, z are in 0 through 15 inclusive on each axis. "
        "Return the linear index with x stored contiguously, then y, then z "
        "(i.e. z * 256 + y * 16 + x). Inputs outside [0, 15] are the caller's responsibility."
    )
    return WorkOrder(
        order_id="voxel-chunk-index-16",
        source=SourceIdentity(
            repo_revision="local-fixture",
            compiler_revision=compiler_rev,
            target_file=str(target_file),
            function_name="chunk_index",
            source_digest=digest,
        ),
        scope=ScopeSpec(
            function_name="chunk_index",
            expected_params=("i64", "i64", "i64"),
            expected_ret="i64",
            expected_effects=("pure",),
        ),
        contract=contract if contract is not None else default_contract,
        acceptance=AcceptanceSpec(
            check_name="chunk-index-16",
            description="Expected indices: (1,0,0)->1, (0,1,0)->16, (0,0,1)->256, (15,15,15)->4095.",
        ),
        budget=BudgetSpec(max_attempts=max_attempts, wall_clock_s=wall_clock_s),
        neighbor_functions=("chunk_in_bounds",),
    )


def _cmd_check_env(args: argparse.Namespace) -> int:
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    llama_bin = shutil.which("llama-server")
    info: dict[str, object] = {
        "rigc_bin": str(rigc_bin),
        "rigc_exists": rigc_bin.is_file(),
        "fixture_chunk_rig": str(_default_chunk_fixture()),
        "fixture_exists": _default_chunk_fixture().is_file(),
        "llama_server": llama_bin,
    }
    if rigc_bin.is_file():
        try:
            info["rigc_revision"] = get_rigc_git_revision(rigc_bin)
        except VerifierInfraError as exc:
            info["rigc_revision_error"] = str(exc)
    if llama_bin:
        proc = subprocess.run(
            [llama_bin, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        devices = [
            ln.strip()
            for ln in (proc.stdout + "\n" + proc.stderr).splitlines()
            if "CUDA" in ln or "Vulkan" in ln
        ]
        info["llama_devices"] = devices
    print(json.dumps(info, indent=2))
    return 0 if info["rigc_exists"] else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    rev = get_rigc_git_revision(rigc_bin)
    fixture = _default_chunk_fixture()
    cfg = HarnessConfig(rigc_bin=rigc_bin)

    swapped_body = (
        "entry:\n"
        "  %x256: i64 = mul.i64 %x, 256:i64\n"
        "  %y16: i64 = mul.i64 %y, 16:i64\n"
        "  %xy: i64 = add.i64 %x256, %y16\n"
        "  %idx: i64 = add.i64 %xy, %z\n"
        "  ret %idx"
    )
    correct_body = (
        "entry:\n"
        "  %z256: i64 = mul.i64 %z, 256:i64\n"
        "  %y16: i64 = mul.i64 %y, 16:i64\n"
        "  %zy: i64 = add.i64 %z256, %y16\n"
        "  %idx: i64 = add.i64 %zy, %x\n"
        "  ret %idx"
    )

    order = make_chunk_index_order(fixture, rev)
    worker = ScriptedWorker(
        [
            WorkerCandidate(kind="patch", body=swapped_body),
            WorkerCandidate(kind="patch", body=correct_body),
        ]
    )
    res_repair = run_work_order(order, worker, config=cfg)

    stale_order = make_chunk_index_order(fixture, rev, digest_override="0" * 64)
    res_stale = run_work_order(stale_order, ScriptedWorker([]), config=cfg)

    ambiguous_order = make_chunk_index_order(
        fixture,
        rev,
        contract="Coordinates are in 0..15. Return the linear index of the voxel.",
    )
    res_clarify = run_work_order(
        ambiguous_order,
        ScriptedWorker(
            [
                WorkerCandidate(
                    kind="clarify",
                    question="Which axis order should be used (e.g., x contiguous then y then z)?",
                )
            ]
        ),
        config=cfg,
    )

    summary = {
        "repair_flow": res_repair.to_dict(),
        "stale_digest_rejection": res_stale.to_dict(),
        "ambiguous_clarification": res_clarify.to_dict(),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_run_chunk(args: argparse.Namespace) -> int:
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    rev = args.compiler_rev or get_rigc_git_revision(rigc_bin)
    target = Path(args.target_file) if args.target_file else _default_chunk_fixture()
    order = make_chunk_index_order(
        target,
        rev,
        max_attempts=args.max_attempts,
        wall_clock_s=args.wall_clock_s,
    )
    if args.parallel_k > 1:
        worker = ParallelRigVerifiedWorker(
            base_url=args.base_url,
            model=args.model,
            k=args.parallel_k,
            adaptive_k=args.adaptive_k,
            sample_temperature=args.sample_temp,
            max_tokens=args.max_tokens,
            prompt_version=args.prompt_version,
            grammar_mode=args.grammar,
            rigc_bin=rigc_bin,
        )
    else:
        worker = OpenAICompatWorker(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            grammar_mode=args.grammar,
            prompt_version=args.prompt_version,
            repair_prompt_version=args.repair_prompt_version or None,
        )
    res = run_work_order(order, worker, config=HarnessConfig(rigc_bin=rigc_bin))
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.status.value == "passed" else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    rigc_bin = Path(args.rigc_bin) if args.rigc_bin else default_rigc_bin()
    rev = args.compiler_rev or get_rigc_git_revision(rigc_bin)
    if args.suite == "milestone1":
        tasks = build_milestone1_suite(
            rev, max_attempts=args.max_attempts, wall_clock_s=args.wall_clock_s
        )
    elif args.suite == "dev":
        tasks = build_dev_v2_suite(
            rev, max_attempts=args.max_attempts, wall_clock_s=args.wall_clock_s
        )
    elif args.suite == "holdout":
        tasks = build_holdout_v2_suite(
            rev, max_attempts=args.max_attempts, wall_clock_s=args.wall_clock_s
        )
    elif args.suite == "dev_v3":
        tasks = build_dev_v3_suite(
            rev, max_attempts=args.max_attempts, wall_clock_s=args.wall_clock_s
        )
    elif args.suite == "holdout_v3":
        tasks = build_holdout_v3_suite(
            rev, max_attempts=args.max_attempts, wall_clock_s=args.wall_clock_s
        )
    elif args.suite == "holdout_v4":
        tasks = build_holdout_v4_suite(
            rev, max_attempts=args.max_attempts, wall_clock_s=args.wall_clock_s
        )
    else:
        raise ValueError(f"Unknown suite: {args.suite}")
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t.task_id in wanted or t.category in wanted or t.stratum in wanted]

    if args.parallel_k > 1:
        worker = ParallelRigVerifiedWorker(
            base_url=args.base_url,
            model=args.model,
            k=args.parallel_k,
            adaptive_k=args.adaptive_k,
            sample_temperature=args.sample_temp,
            max_tokens=args.max_tokens,
            prompt_version=args.prompt_version,
            grammar_mode=args.grammar,
            rigc_bin=rigc_bin,
        )
    else:
        worker = OpenAICompatWorker(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            grammar_mode=args.grammar,
            prompt_version=args.prompt_version,
            repair_prompt_version=args.repair_prompt_version or None,
            capture_logprobs=bool(args.rig_sketch),
            top_logprobs=5,
        )
    solver_cfg = (
        RigSolverConfig(
            enabled=True,
            budget_ms=args.rig_solver_budget_ms,
            max_workers=args.rig_solver_workers,
            wave_size=args.rig_solver_workers,
            enable_compile_repair=not args.rig_solver_no_compile,
            enable_semantic_search=not args.rig_solver_no_semantic,
            use_rig_sketch=bool(args.rig_sketch),
            rig_sketch_budget_ms=args.rig_sketch_budget_ms,
            harvest_path=args.rig_solver_harvest or None,
        )
        if (args.rig_solver or args.rig_sketch)
        else None
    )
    label = args.label or f"{args.model}[grammar={args.grammar}]"
    report = run_benchmark_suite(
        tasks,
        worker,
        config=HarnessConfig(rigc_bin=rigc_bin, rig_solver=solver_cfg, enable_rig_trace=bool(args.rig_trace)),
        label=label,
    )
    rendered = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _cmd_capacity(args: argparse.Namespace) -> int:
    res = probe_host_resources()
    free_vram = args.vram_mib if args.vram_mib is not None else res["vram_free_mib"]
    free_ram = args.ram_mib if args.ram_mib is not None else res["ram_avail_mib"]
    plan = plan_fleet(
        free_vram_mib=free_vram,
        free_ram_mib=free_ram,
        reserve_vram_mib=args.reserve_vram_mib,
    )
    payload = {
        "host": res,
        "effective_free_vram_mib": free_vram,
        "reserve_vram_mib": args.reserve_vram_mib,
        "profiles": plan,
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rigai", description="RigAI local Rig worker harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_env = sub.add_parser("check-env", help="Verify local rigc binary, revision, and fixtures")
    p_env.add_argument("--rigc-bin", default=None)
    p_env.set_defaults(func=_cmd_check_env)

    p_demo = sub.add_parser("demo", help="Run Milestone 1 vertical-slice scenarios against real rigc")
    p_demo.add_argument("--rigc-bin", default=None)
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run-chunk", help="Run chunk_index work order against an OpenAI-compatible server")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--api-key", default="local")
    p_run.add_argument("--rigc-bin", default=None)
    p_run.add_argument("--compiler-rev", default=None)
    p_run.add_argument("--target-file", default=None)
    p_run.add_argument("--max-attempts", type=int, default=2)
    p_run.add_argument("--wall-clock-s", type=float, default=30.0)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--max-tokens", type=int, default=512)
    p_run.add_argument("--grammar", choices=("none", "body", "body-or-clarify"), default="none")
    p_run.add_argument(
        "--prompt-version",
        choices=("v1", "v2", "nano", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        default="v1",
    )
    p_run.add_argument(
        "--repair-prompt-version",
        choices=("", "v1", "v2", "nano", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        default="",
    )
    p_run.add_argument("--parallel-k", type=int, default=1)
    p_run.add_argument("--adaptive-k", action="store_true")
    p_run.add_argument("--sample-temp", type=float, default=0.4)
    p_run.set_defaults(func=_cmd_run_chunk)

    p_bench = sub.add_parser("bench", help="Run a Rig benchmark suite (milestone1 | dev | holdout | dev_v3 | holdout_v3 | holdout_v4)")
    p_bench.add_argument("--suite", choices=("milestone1", "dev", "holdout", "dev_v3", "holdout_v3", "holdout_v4"), default="dev")
    p_bench.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_bench.add_argument("--model", required=True)
    p_bench.add_argument("--api-key", default="local")
    p_bench.add_argument("--rigc-bin", default=None)
    p_bench.add_argument("--compiler-rev", default=None)
    p_bench.add_argument("--max-attempts", type=int, default=2)
    p_bench.add_argument("--wall-clock-s", type=float, default=30.0)
    p_bench.add_argument("--temperature", type=float, default=0.0)
    p_bench.add_argument("--max-tokens", type=int, default=512)
    p_bench.add_argument("--grammar", choices=("none", "body", "body-or-clarify"), default="none")
    p_bench.add_argument(
        "--prompt-version",
        choices=("v1", "v2", "nano", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        default="v1",
    )
    p_bench.add_argument(
        "--repair-prompt-version",
        choices=("", "v1", "v2", "nano", "v3_compact", "v4_wire", "v3_compact_formal", "v4_wire_formal"),
        default="",
    )
    p_bench.add_argument("--parallel-k", type=int, default=1)
    p_bench.add_argument("--adaptive-k", action="store_true")
    p_bench.add_argument("--sample-temp", type=float, default=0.4)
    p_bench.add_argument("--only", default=None, help="Comma-separated task IDs or categories")
    p_bench.add_argument("--label", default=None)
    p_bench.add_argument("--out", default=None, help="Write full JSON report to this path")
    p_bench.add_argument("--rig-solver", action="store_true", help="Enable RigSolver 2-stage SSA repair engine")
    p_bench.add_argument("--rig-solver-budget-ms", type=float, default=50.0)
    p_bench.add_argument("--rig-solver-workers", type=int, default=8)
    p_bench.add_argument("--rig-solver-harvest", default="", help="Optional JSONL path to log accepted minimal-diff repairs")
    p_bench.add_argument("--rig-solver-no-compile", action="store_true")
    p_bench.add_argument("--rig-solver-no-semantic", action="store_true")
    p_bench.add_argument("--rig-sketch", action="store_true", help="Enable §8.2 RigSketch Single-ELF multi-hole search")
    p_bench.add_argument("--rig-sketch-budget-ms", type=float, default=100.0)
    p_bench.add_argument("--rig-trace", action="store_true", help="Enable §8.6a RigTrace concrete SSA value traces on Attempt-2 repair")
    p_bench.set_defaults(func=_cmd_bench)

    p_cap = sub.add_parser("capacity", help="Report live VRAM/RAM fleet plan and concurrent slot limits for orchestrators")
    p_cap.add_argument("--reserve-vram-mib", type=int, default=350, help="VRAM to reserve for desktop/rigvk Vulkan tests")
    p_cap.add_argument("--vram-mib", type=int, default=None, help="Override detected free VRAM (MiB)")
    p_cap.add_argument("--ram-mib", type=int, default=None, help="Override detected free RAM (MiB)")
    p_cap.set_defaults(func=_cmd_capacity)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
