"""Puny v0: Deterministic task-compiler orchestrator backed by RigBuild, RigVault, and Toolforge.

Compiles a concise Frontier outer `FeatureSpec` + static repo map (`glint -A` + `rigc --map`)
into a topologically ordered DAG of typed Rig `WorkOrder`s, executes each node through
`RigBuildCache -> RigVault -> Rai Nano 2 (+ RigSolver) -> Frontier escalation (only on miss)`,
validates the complete assembled module with `crux rigc` and the Frontier-owned end-to-end
outer acceptance oracle, and logs structured Puny DAG trajectories for future Puny 1 training.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from rigai.compiler import default_rigc_bin, ensure_entry_wrapper, get_rigc_git_revision
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
    WorkResult,
    WorkerCandidate,
    WorkerContext,
)
from rigai.rig_build import (
    RigBuildCache,
    RigBuildRecord,
    RigVault,
    ToolforgeBridge,
    compute_node_content_key,
    extract_static_call_graph,
    topological_layers,
)
from rigai.rig_mutant import audit_oracle_with_rigmutant
from rigai.rig_source import parse_functions, replace_function_body, sha256_text
from rigai.rig_spec import (
    compile_rig_spec_to_abi_contract,
    compile_rig_spec_to_formal_ir,
    parse_rig_spec,
    parse_rig_spec_module,
)
from rigai.workers import WorkerBackend

SpecCompileMode = Literal["auto", "english", "rigspec_compiled", "rigspec_formal"]


class _PrecomputedAttemptWorker:
    """Zero-latency worker returning an already-decoded GPU candidate for async CPU verification."""

    def __init__(self, candidate: WorkerCandidate) -> None:
        self._cand = candidate

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        return self._cand


def _pin_current_thread_cpus(cpus: tuple[int, ...] | None) -> None:
    """Pin ONLY the calling Linux worker thread (and its spawned child processes) to `cpus`."""
    if not cpus or not hasattr(os, "sched_setaffinity"):
        return
    try:
        tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
        os.sched_setaffinity(tid, set(cpus))
    except OSError:
        pass


@dataclass(frozen=True)
class NodeBrief:
    fn_name: str
    brief: str
    check_name: str
    deps: tuple[str, ...] = ()
    acceptance_desc: str = ""
    timeout_s: float = 3.0
    formal_spec: str | None = None


@dataclass(frozen=True)
class FeatureSpec:
    feature_id: str
    module_path: Path
    goal: str
    nodes: tuple[NodeBrief, ...]

    @classmethod
    def from_rig_spec_module(
        cls,
        *,
        feature_id: str,
        module_path: Path,
        rig_spec_text: str,
        check_names: dict[str, str],
        acceptance_descs: dict[str, str] | None = None,
        timeout_s: float = 3.0,
    ) -> "FeatureSpec":
        """Construct a zero-English `FeatureSpec` directly from a parsed `RigSpec` module string.

        Supports both standalone `@fn/@kernel` and header-delta `@<name> [i8*:...]` forms
        bound against `module_path`, automatically extracting intra-module call dependencies.
        """
        rig_source = module_path.read_text(encoding="utf-8") if module_path.is_file() else None
        mod = parse_rig_spec_module(rig_spec_text, rig_source=rig_source)
        dep_graph = mod.dependency_graph()
        acc_map = acceptance_descs or {}
        nodes = tuple(
            NodeBrief(
                fn_name=fn.fn_name,
                brief=fn.canonical_text(),
                check_name=check_names[fn.fn_name],
                deps=dep_graph.get(fn.fn_name, ()),
                acceptance_desc=acc_map.get(fn.fn_name, ""),
                timeout_s=timeout_s,
                formal_spec=fn.canonical_text(),
            )
            for fn in mod.functions
        )
        return cls(
            feature_id=feature_id,
            module_path=module_path,
            goal="",
            nodes=nodes,
        )


@dataclass(frozen=True)
class PunyNodeOutcome:
    fn_name: str
    layer: int
    deps: tuple[str, ...]
    resolution: str  # "cache_hit" | "vault_hit" | "nano_verified" | "rigsolver_rescued" | "frontier_escalated" | "failed"
    passed: bool
    elapsed_ms: float
    attempts: int
    local_prompt_tokens: int
    local_completion_tokens: int
    rig_solver_ms: float
    rig_solver_ops: tuple[str, ...]
    content_key: str
    body_digest: str
    error_detail: str | None = None


@dataclass(frozen=True)
class PunyBuildReport:
    feature_id: str
    compiler_revision: str
    layers: tuple[tuple[str, ...], ...]
    glint_map: str
    crux_ok: bool
    crux_summary: str
    nodes_total: int
    nodes_passed: int
    cache_hits: int
    vault_hits: int
    nano_verified: int
    rigsolver_rescued: int
    frontier_escalated: int
    total_elapsed_ms: float
    local_prompt_tokens: int
    local_completion_tokens: int
    assembled_source: str
    node_outcomes: tuple[PunyNodeOutcome, ...]
    outer_oracle: dict[str, Any] | None = None
    hardware_profile: dict[str, Any] | None = None
    pipeline_enabled: bool = False
    gpu_decode_ms: float = 0.0
    cpu_verify_total_ms: float = 0.0
    cpu_overlapped_ms: float = 0.0
    mean_gpu_decode_tok_s: float | None = None
    mutant_audits_passed: int = 0
    mutant_audits_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PunyOrchestrator:
    """Puny v0/Puny-Pipe deterministic task compiler + incremental DAG build engine."""

    def __init__(
        self,
        *,
        rigc_bin: Path | None = None,
        harness_config: HarnessConfig | None = None,
        build_cache: RigBuildCache | None = None,
        vault: RigVault | None = None,
        toolforge: ToolforgeBridge | None = None,
        max_attempts: int = 2,
        wall_clock_s: float = 30.0,
        trajectory_log_path: Path | None = None,
        enable_pipeline: bool = False,
        cpu_verify_cores: tuple[int, ...] | None = None,
        pipeline_verify_workers: int = 2,
        enable_rig_mutant: bool = False,
        rig_mutant_max_mutants: int = 32,
        spec_compile_mode: SpecCompileMode = "auto",
    ) -> None:
        self.rigc_bin = rigc_bin or default_rigc_bin()
        self.harness_config = harness_config or HarnessConfig(rigc_bin=self.rigc_bin)
        self.build_cache = build_cache
        self.vault = vault
        self.toolforge = toolforge or ToolforgeBridge()
        self.max_attempts = max_attempts
        self.wall_clock_s = wall_clock_s
        self.trajectory_log_path = trajectory_log_path
        self.enable_pipeline = enable_pipeline
        self.cpu_verify_cores = cpu_verify_cores
        self.pipeline_verify_workers = max(1, int(pipeline_verify_workers))
        self.enable_rig_mutant = enable_rig_mutant
        self.rig_mutant_max_mutants = max(8, int(rig_mutant_max_mutants))
        self.spec_compile_mode: SpecCompileMode = spec_compile_mode

    def compile_contract_for_node(
        self,
        spec: FeatureSpec,
        node: NodeBrief,
        fn_header: str,
        dep_signatures: tuple[str, ...],
    ) -> str:
        """Deterministically compile a concise Frontier `NodeBrief` + Rig header into an in-distribution contract.

        When `node.formal_spec` is provided (and `spec_compile_mode != "english"`), parses the
        non-English `RigSpec` AST and emits exact ABI lowering without English regex guesswork:
        - `rigspec_formal`: pure non-English `@fn`/`@abi` IR (zero English prose on the wire).
        - `rigspec_compiled` / `auto`: AST-derived protocol-neutral ABI contract for Nano 2/3.
        """
        if node.formal_spec and self.spec_compile_mode != "english":
            parsed = parse_rig_spec(node.formal_spec)
            if self.spec_compile_mode == "rigspec_formal":
                return compile_rig_spec_to_formal_ir(parsed, dep_signatures)
            return compile_rig_spec_to_abi_contract(parsed, dep_signatures)

        brief = node.brief.strip()
        parts = [brief]
        low = brief.lower()

        # Detect pure helper-call wrappers (has upstream deps and no direct element indexing/loop prose)
        has_loop_or_index = any(
            tok in low for tok in ("[i]", "[2i]", "[r]", "for i", "for row", "for each", "stride", "global_id", "alloca")
        )
        is_pure_wrapper = bool(dep_signatures) and not has_loop_or_index

        if dep_signatures:
            dep_list = "; ".join(dep_signatures)
            parts.append(f"Use explicit `call <fn>(...)` statements for upstream helpers: {dep_list}.")

        if not is_pure_wrapper:
            if ("f32" in fn_header or "f32" in low) and "ptr" in fn_header:
                parts.append(
                    "Contiguous f32 arrays use 4-byte element stride (use `elem_ptr.f32` or byte offset `i * 4` with `ptradd.ptr`, `load.f32`/`store.f32`)."
                )
            if any(k in low for k in ("int8", "u8", "byte")):
                parts.append("Load 1-byte elements via `load8.i64` at 1-byte stride.")
            if any(k in low for k in ("int8", "u8", "byte", "float(n)")) and ("f32" in fn_header or "f32" in low):
                parts.append("Convert signed `i64` values to `f32` via `sitofp.f32`.")
            if fn_header.lstrip().startswith("kernel fn"):
                parts.append("Read lane index via `global_id 0` and return immediately if `i >= n`.")
        return " ".join(parts)

    def build(
        self,
        spec: FeatureSpec,
        worker: WorkerBackend,
        *,
        frontier_fallback: WorkerBackend | None = None,
        outer_oracle_fn: Callable[[Path, Path], dict[str, Any]] | None = None,
        hardware_profile_fn: Callable[[Path, Path], dict[str, Any]] | None = None,
        contract_overrides: dict[str, str] | None = None,
    ) -> PunyBuildReport:
        """Build an entire multi-function Rig module in topological DAG order on an isolated copy."""
        t0 = time.perf_counter()
        compiler_rev = get_rigc_git_revision(self.rigc_bin)
        orig_source = spec.module_path.read_text(encoding="utf-8")
        glint_map = self.toolforge.glint_symbols(spec.module_path)

        briefs_by_name = {n.fn_name: n for n in spec.nodes}
        declared_deps = {n.fn_name: n.deps for n in spec.nodes}
        static_graph = extract_static_call_graph(orig_source, declared_deps=declared_deps)
        target_names = [n.fn_name for n in spec.nodes]
        layers = topological_layers(target_names, static_graph)

        current_source = orig_source
        body_digests: dict[str, str] = {}
        merkle_hashes: dict[str, str] = {}
        outcomes: list[PunyNodeOutcome] = []

        cache_hits = 0
        vault_hits = 0
        nano_verified = 0
        rigsolver_rescued = 0
        frontier_escalated = 0
        tot_local_prompt = 0
        tot_local_comp = 0
        tot_gpu_decode_ms = 0.0
        tot_cpu_verify_ms = 0.0
        tot_nodes_wall_ms = 0.0
        decode_tok_s_samples: list[float] = []
        mutant_audits_passed = 0
        mutant_audits_total = 0

        with tempfile.TemporaryDirectory(prefix=f"puny_{spec.feature_id}_") as tmp:
            work_dir = Path(tmp)
            work_file = work_dir / spec.module_path.name
            work_file.write_text(current_source, encoding="utf-8")

            for layer_idx, layer_fns in enumerate(layers):
                # ------------------------------------------------------------------
                # §8.4 Puny-Pipe: Asymmetric C=1 GPU Producer + Core-Pinned CPU Consumer
                # ------------------------------------------------------------------
                if self.enable_pipeline and len(layer_fns) >= 2:
                    layer_t0 = time.perf_counter()
                    pending: list[dict[str, Any]] = []
                    # Step P1: Resolve instant cache/vault hits synchronously first
                    for fn_name in layer_fns:
                        n_t0 = time.perf_counter()
                        node = briefs_by_name[fn_name]
                        cur_fns = parse_functions(current_source)
                        fn_item = cur_fns[fn_name]
                        deps_sorted = tuple(sorted(static_graph.get(fn_name, ())))
                        dep_sigs = tuple(cur_fns[d].signature_summary for d in deps_sorted if d in cur_fns)
                        all_helper_sigs = tuple(f.signature_summary for k, f in cur_fns.items() if k != fn_name)
                        neighbors = tuple(d for d in deps_sorted if d in body_digests)[:2]
                        contract_text = (
                            contract_overrides[fn_name]
                            if (contract_overrides and fn_name in contract_overrides)
                            else self.compile_contract_for_node(spec, node, fn_item.header, dep_sigs)
                        )
                        scope = ScopeSpec(
                            function_name=fn_name,
                            expected_params=fn_item.params,
                            expected_ret=fn_item.ret,
                            expected_effects=fn_item.effects,
                            replace_body_only=True,
                            is_kernel=fn_item.is_kernel,
                        )
                        dep_digs = {
                            d: merkle_hashes.get(d, sha256_text(cur_fns[d].body))
                            for d in deps_sorted
                        }
                        content_key = compute_node_content_key(
                            compiler_revision=compiler_rev,
                            fn_header=fn_item.header,
                            scope=scope,
                            contract=contract_text,
                            check_name=node.check_name,
                            dep_digests=dep_digs,
                        )
                        if self.build_cache is not None:
                            cached = self.build_cache.lookup(fn_name, content_key)
                            if cached is not None:
                                current_source, _ = replace_function_body(
                                    current_source, fn_name, cached.verified_body
                                )
                                work_file.write_text(current_source, encoding="utf-8")
                                body_digests[fn_name] = cached.body_digest
                                merkle_hashes[fn_name] = sha256_text(content_key + ":" + cached.body_digest)
                                cache_hits += 1
                                outcomes.append(
                                    PunyNodeOutcome(
                                        fn_name=fn_name,
                                        layer=layer_idx,
                                        deps=deps_sorted,
                                        resolution="cache_hit",
                                        passed=True,
                                        elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                                        attempts=0,
                                        local_prompt_tokens=0,
                                        local_completion_tokens=0,
                                        rig_solver_ms=0.0,
                                        rig_solver_ops=(),
                                        content_key=content_key,
                                        body_digest=cached.body_digest,
                                    )
                                )
                                continue

                        # Create isolated module copy for lock-free concurrent CPU verification
                        pdir = work_dir / f"pipe_L{layer_idx}_{fn_name}"
                        pdir.mkdir(exist_ok=True)
                        pfile = pdir / spec.module_path.name
                        pfile.write_text(current_source, encoding="utf-8")
                        order = WorkOrder(
                            order_id=f"{spec.feature_id}:{fn_name}",
                            source=SourceIdentity(
                                repo_revision=spec.feature_id,
                                compiler_revision=compiler_rev,
                                target_file=str(pfile),
                                function_name=fn_name,
                                source_digest=sha256_text(current_source),
                            ),
                            scope=scope,
                            contract=contract_text,
                            acceptance=AcceptanceSpec(
                                check_name=node.check_name,
                                description=node.acceptance_desc,
                                timeout_s=node.timeout_s,
                            ),
                            budget=BudgetSpec(max_attempts=1, wall_clock_s=self.wall_clock_s),
                            neighbor_functions=neighbors,
                            helper_signatures=dep_sigs or all_helper_sigs,
                        )
                        if self.vault is not None and self.vault.enabled:
                            base_names = set(cur_fns.keys()) | {"main"}
                            vhit = self.vault.query_and_verify(
                                rigc_bin=self.rigc_bin,
                                order=order,
                                original_source=current_source,
                                target_filename=pfile.name,
                                baseline_fn_names=base_names,
                            )
                            if vhit is not None:
                                current_source = vhit.patched_source
                                work_file.write_text(current_source, encoding="utf-8")
                                b_dig = sha256_text(vhit.verified_body)
                                body_digests[fn_name] = b_dig
                                merkle_hashes[fn_name] = sha256_text(content_key + ":" + b_dig)
                                vault_hits += 1
                                if self.build_cache is not None:
                                    self.build_cache.put(
                                        RigBuildRecord(
                                            node_id=fn_name,
                                            content_key=content_key,
                                            compiler_revision=compiler_rev,
                                            check_name=node.check_name,
                                            body_digest=b_dig,
                                            verified_body=vhit.verified_body,
                                            dep_digests=dep_digs,
                                            source_tag="vault",
                                            elapsed_ms=vhit.elapsed_ms,
                                            timestamp_utc=_utc_now(),
                                        )
                                    )
                                outcomes.append(
                                    PunyNodeOutcome(
                                        fn_name=fn_name,
                                        layer=layer_idx,
                                        deps=deps_sorted,
                                        resolution="vault_hit",
                                        passed=True,
                                        elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                                        attempts=0,
                                        local_prompt_tokens=0,
                                        local_completion_tokens=0,
                                        rig_solver_ms=0.0,
                                        rig_solver_ops=(),
                                        content_key=content_key,
                                        body_digest=b_dig,
                                    )
                                )
                                continue

                        neighbor_srcs = tuple(cur_fns[n].full_text for n in neighbors if n in cur_fns)
                        pending.append({
                            "fn_name": fn_name,
                            "node": node,
                            "fn_item": fn_item,
                            "deps_sorted": deps_sorted,
                            "dep_digs": dep_digs,
                            "scope": scope,
                            "contract_text": contract_text,
                            "content_key": content_key,
                            "order": order,
                            "pfile": pfile,
                            "neighbor_srcs": neighbor_srcs,
                            "helper_sigs": dep_sigs or all_helper_sigs,
                            "passed": False,
                            "patched_body": None,
                            "rs_att": None,
                            "attempts": 0,
                            "p_toks": 0,
                            "c_toks": 0,
                            "rs_ms": 0.0,
                            "elapsed_ms": 0.0,
                            "feedback": None,
                            "error_detail": None,
                        })

                    # Step P2: Producer-Consumer overlap across attempts (GPU C=1 main thread + pinned CPU verifier pool)
                    if pending:
                        # Refresh every pending pfile with post-cache/vault layer snapshot
                        for st in pending:
                            st["pfile"].write_text(current_source, encoding="utf-8")
                            st["order"] = WorkOrder(
                                order_id=st["order"].order_id,
                                source=SourceIdentity(
                                    repo_revision=st["order"].source.repo_revision,
                                    compiler_revision=compiler_rev,
                                    target_file=str(st["pfile"]),
                                    function_name=st["fn_name"],
                                    source_digest=sha256_text(current_source),
                                ),
                                scope=st["scope"],
                                contract=st["contract_text"],
                                acceptance=st["order"].acceptance,
                                budget=BudgetSpec(max_attempts=1, wall_clock_s=self.wall_clock_s),
                                neighbor_functions=st["order"].neighbor_functions,
                                helper_signatures=st["helper_sigs"],
                            )

                        def _verify_on_pinned_cpu(order_1: WorkOrder, cand_1: WorkerCandidate) -> tuple[WorkResult, float]:
                            tc0 = time.perf_counter()
                            wres = run_work_order(
                                order_1,
                                _PrecomputedAttemptWorker(cand_1),
                                config=self.harness_config,
                            )
                            return wres, (time.perf_counter() - tc0) * 1000.0

                        def _audit_mutant_on_pinned_cpu(
                            src_text: str, fn_n: str, body_ok: str, chk_n: str, tgt_name: str
                        ) -> tuple[bool, float]:
                            tm0 = time.perf_counter()
                            rep_m = audit_oracle_with_rigmutant(
                                original_source=src_text,
                                fn_name=fn_n,
                                verified_body=body_ok,
                                check_name=chk_n,
                                target_filename=tgt_name,
                                rigc_bin=self.rigc_bin,
                                max_mutants=self.rig_mutant_max_mutants,
                                max_workers=6 if self.cpu_verify_cores else 8,
                            )
                            return rep_m.passed_gate, (time.perf_counter() - tm0) * 1000.0

                        mutant_futs: list[concurrent.futures.Future[tuple[bool, float]]] = []
                        with concurrent.futures.ThreadPoolExecutor(
                            max_workers=self.pipeline_verify_workers,
                            initializer=_pin_current_thread_cpus,
                            initargs=(self.cpu_verify_cores,),
                        ) as cpu_pool:
                            # Wave 1 (Fast-Tier Attempt 1): full C=1 GPU sweep overlapped with async CPU verify!
                            wave1_futs: list[tuple[dict[str, Any], concurrent.futures.Future[tuple[WorkResult, float]]]] = []
                            for st in pending:
                                ctx = WorkerContext(
                                    work_order=st["order"],
                                    target_header=st["fn_item"].header,
                                    current_function_source=st["fn_item"].full_text,
                                    neighbor_sources=st["neighbor_srcs"],
                                    helper_signatures=st["helper_sigs"],
                                    attempt=1,
                                    feedback=None,
                                )
                                tg0 = time.perf_counter()
                                cand = worker.propose(ctx)
                                tg_ms = (time.perf_counter() - tg0) * 1000.0
                                tot_gpu_decode_ms += tg_ms
                                st["elapsed_ms"] += tg_ms
                                st["attempts"] += 1
                                st["p_toks"] += cand.usage.prompt_tokens
                                st["c_toks"] += cand.usage.completion_tokens
                                tot_local_prompt += cand.usage.prompt_tokens
                                tot_local_comp += cand.usage.completion_tokens
                                if cand.usage.decode_tok_s is not None and cand.usage.decode_tok_s > 0:
                                    decode_tok_s_samples.append(cand.usage.decode_tok_s)
                                fut = cpu_pool.submit(_verify_on_pinned_cpu, st["order"], cand)
                                wave1_futs.append((st, fut))

                            for st, fut in wave1_futs:
                                wres, cv_ms = fut.result()
                                tot_cpu_verify_ms += cv_ms
                                st["elapsed_ms"] += cv_ms
                                if wres.attempts:
                                    att0 = wres.attempts[0]
                                    st["rs_ms"] += att0.rig_solver_ms
                                    st["feedback"] = att0.feedback
                                    if att0.rig_solver_rescued:
                                        st["rs_att"] = att0
                                if wres.status == Status.PASSED and wres.patched_body:
                                    st["passed"] = True
                                    st["patched_body"] = wres.patched_body
                                    if self.enable_rig_mutant:
                                        mutant_futs.append(
                                            cpu_pool.submit(
                                                _audit_mutant_on_pinned_cpu,
                                                current_source,
                                                st["fn_name"],
                                                wres.patched_body,
                                                st["node"].check_name,
                                                st["pfile"].name,
                                            )
                                        )
                                else:
                                    st["error_detail"] = wres.error_detail

                            # Wave 2+ (Strong-Tier Escalations): run Attempts 2..max_attempts NODE-BY-NODE
                            # so Server 2's single KV cache slot stays 100% HOT across Attempt 2 -> Attempt 3,
                            # while overlapping async RigMutant audits & last-attempt verify behind Node j+1!
                            if self.max_attempts >= 2:
                                failed_nodes = [st for st in pending if not st["passed"]]
                                tail_verify_futs: list[tuple[dict[str, Any], concurrent.futures.Future[tuple[WorkResult, float]]]] = []
                                for st in failed_nodes:
                                    for att_idx in range(2, self.max_attempts + 1):
                                        ctx = WorkerContext(
                                            work_order=st["order"],
                                            target_header=st["fn_item"].header,
                                            current_function_source=st["fn_item"].full_text,
                                            neighbor_sources=st["neighbor_srcs"],
                                            helper_signatures=st["helper_sigs"],
                                            attempt=att_idx,
                                            feedback=st["feedback"],
                                        )
                                        tg0 = time.perf_counter()
                                        cand = worker.propose(ctx)
                                        tg_ms = (time.perf_counter() - tg0) * 1000.0
                                        tot_gpu_decode_ms += tg_ms
                                        st["elapsed_ms"] += tg_ms
                                        st["attempts"] += 1
                                        st["p_toks"] += cand.usage.prompt_tokens
                                        st["c_toks"] += cand.usage.completion_tokens
                                        tot_local_prompt += cand.usage.prompt_tokens
                                        tot_local_comp += cand.usage.completion_tokens
                                        if cand.usage.decode_tok_s is not None and cand.usage.decode_tok_s > 0:
                                            decode_tok_s_samples.append(cand.usage.decode_tok_s)

                                        fut = cpu_pool.submit(_verify_on_pinned_cpu, st["order"], cand)
                                        if att_idx == self.max_attempts:
                                            # Final attempt for this node: overlap verify behind NEXT node's GPU decode!
                                            tail_verify_futs.append((st, fut))
                                        else:
                                            wres, cv_ms = fut.result()
                                            tot_cpu_verify_ms += cv_ms
                                            st["elapsed_ms"] += cv_ms
                                            if wres.attempts:
                                                att0 = wres.attempts[0]
                                                st["rs_ms"] += att0.rig_solver_ms
                                                st["feedback"] = att0.feedback
                                                if att0.rig_solver_rescued:
                                                    st["rs_att"] = att0
                                            if wres.status == Status.PASSED and wres.patched_body:
                                                st["passed"] = True
                                                st["patched_body"] = wres.patched_body
                                                if self.enable_rig_mutant:
                                                    mutant_futs.append(
                                                        cpu_pool.submit(
                                                            _audit_mutant_on_pinned_cpu,
                                                            current_source,
                                                            st["fn_name"],
                                                            wres.patched_body,
                                                            st["node"].check_name,
                                                            st["pfile"].name,
                                                        )
                                                    )
                                                break
                                            st["error_detail"] = wres.error_detail

                                for st, fut in tail_verify_futs:
                                    wres, cv_ms = fut.result()
                                    tot_cpu_verify_ms += cv_ms
                                    st["elapsed_ms"] += cv_ms
                                    if wres.attempts:
                                        att0 = wres.attempts[0]
                                        st["rs_ms"] += att0.rig_solver_ms
                                        st["feedback"] = att0.feedback
                                        if att0.rig_solver_rescued:
                                            st["rs_att"] = att0
                                    if wres.status == Status.PASSED and wres.patched_body:
                                        st["passed"] = True
                                        st["patched_body"] = wres.patched_body
                                        if self.enable_rig_mutant:
                                            mutant_futs.append(
                                                cpu_pool.submit(
                                                    _audit_mutant_on_pinned_cpu,
                                                    current_source,
                                                    st["fn_name"],
                                                    wres.patched_body,
                                                    st["node"].check_name,
                                                    st["pfile"].name,
                                                )
                                            )
                                    else:
                                        st["error_detail"] = wres.error_detail

                            # Drain all overlapped async RigMutant oracle audits!
                            for mf in mutant_futs:
                                m_ok, m_ms = mf.result()
                                tot_cpu_verify_ms += m_ms
                                mutant_audits_total += 1
                                if m_ok:
                                    mutant_audits_passed += 1

                        # Step P3: Deterministically merge verified bodies in canonical `layer_fns` order
                        for st in pending:
                            fn_name = st["fn_name"]
                            node = st["node"]
                            if st["passed"] and st["patched_body"] is not None:
                                current_source, norm_b = replace_function_body(
                                    current_source, fn_name, st["patched_body"]
                                )
                                work_file.write_text(current_source, encoding="utf-8")
                                b_dig = sha256_text(norm_b)
                                body_digests[fn_name] = b_dig
                                merkle_hashes[fn_name] = sha256_text(st["content_key"] + ":" + b_dig)
                                if st["rs_att"] is not None:
                                    resolution = "rigsolver_rescued"
                                    rigsolver_rescued += 1
                                else:
                                    resolution = "nano_verified"
                                    nano_verified += 1
                                if self.build_cache is not None:
                                    self.build_cache.put(
                                        RigBuildRecord(
                                            node_id=fn_name,
                                            content_key=st["content_key"],
                                            compiler_revision=compiler_rev,
                                            check_name=node.check_name,
                                            body_digest=b_dig,
                                            verified_body=norm_b,
                                            dep_digests=st["dep_digs"],
                                            source_tag="rig_solver" if st["rs_att"] else "neural",
                                            elapsed_ms=st["elapsed_ms"],
                                            timestamp_utc=_utc_now(),
                                        )
                                    )
                                if self.vault is not None and self.vault.enabled:
                                    self.vault.store(
                                        fn_name=fn_name,
                                        scope=st["scope"],
                                        contract=st["contract_text"],
                                        verified_body=norm_b,
                                        compiler_revision=compiler_rev,
                                    )
                                outcomes.append(
                                    PunyNodeOutcome(
                                        fn_name=fn_name,
                                        layer=layer_idx,
                                        deps=st["deps_sorted"],
                                        resolution=resolution,
                                        passed=True,
                                        elapsed_ms=round(st["elapsed_ms"], 2),
                                        attempts=st["attempts"],
                                        local_prompt_tokens=st["p_toks"],
                                        local_completion_tokens=st["c_toks"],
                                        rig_solver_ms=round(st["rs_ms"], 2),
                                        rig_solver_ops=st["rs_att"].rig_solver_ops if st["rs_att"] else (),
                                        content_key=st["content_key"],
                                        body_digest=b_dig,
                                    )
                                )
                                continue

                            # Escalate ONLY genuinely failed nodes to Frontier fallback
                            if frontier_fallback is not None:
                                work_file.write_text(current_source, encoding="utf-8")
                                esc_order = WorkOrder(
                                    order_id=st["order"].order_id,
                                    source=SourceIdentity(
                                        repo_revision=spec.feature_id,
                                        compiler_revision=compiler_rev,
                                        target_file=str(work_file),
                                        function_name=fn_name,
                                        source_digest=sha256_text(current_source),
                                    ),
                                    scope=st["scope"],
                                    contract=st["contract_text"],
                                    acceptance=st["order"].acceptance,
                                    budget=BudgetSpec(max_attempts=1, wall_clock_s=self.wall_clock_s),
                                    neighbor_functions=st["order"].neighbor_functions,
                                    helper_signatures=st["helper_sigs"],
                                )
                                esc_res = run_work_order(
                                    esc_order,
                                    frontier_fallback,
                                    config=HarnessConfig(rigc_bin=self.rigc_bin),
                                )
                                if esc_res.status == Status.PASSED and esc_res.patched_source and esc_res.patched_body:
                                    current_source = esc_res.patched_source
                                    work_file.write_text(current_source, encoding="utf-8")
                                    b_dig = sha256_text(esc_res.patched_body)
                                    body_digests[fn_name] = b_dig
                                    merkle_hashes[fn_name] = sha256_text(st["content_key"] + ":" + b_dig)
                                    frontier_escalated += 1
                                    if self.build_cache is not None:
                                        self.build_cache.put(
                                            RigBuildRecord(
                                                node_id=fn_name,
                                                content_key=st["content_key"],
                                                compiler_revision=compiler_rev,
                                                check_name=node.check_name,
                                                body_digest=b_dig,
                                                verified_body=esc_res.patched_body,
                                                dep_digests=st["dep_digs"],
                                                source_tag="frontier",
                                                elapsed_ms=esc_res.elapsed_ms,
                                                timestamp_utc=_utc_now(),
                                            )
                                        )
                                    if self.vault is not None and self.vault.enabled:
                                        self.vault.store(
                                            fn_name=fn_name,
                                            scope=st["scope"],
                                            contract=st["contract_text"],
                                            verified_body=esc_res.patched_body,
                                            compiler_revision=compiler_rev,
                                        )
                                    outcomes.append(
                                        PunyNodeOutcome(
                                            fn_name=fn_name,
                                            layer=layer_idx,
                                            deps=st["deps_sorted"],
                                            resolution="frontier_escalated",
                                            passed=True,
                                            elapsed_ms=round(st["elapsed_ms"] + esc_res.elapsed_ms, 2),
                                            attempts=st["attempts"] + len(esc_res.attempts),
                                            local_prompt_tokens=st["p_toks"],
                                            local_completion_tokens=st["c_toks"],
                                            rig_solver_ms=round(st["rs_ms"], 2),
                                            rig_solver_ops=(),
                                            content_key=st["content_key"],
                                            body_digest=b_dig,
                                            error_detail=st["error_detail"],
                                        )
                                    )
                                    continue

                            outcomes.append(
                                PunyNodeOutcome(
                                    fn_name=fn_name,
                                    layer=layer_idx,
                                    deps=st["deps_sorted"],
                                    resolution="failed",
                                    passed=False,
                                    elapsed_ms=round(st["elapsed_ms"], 2),
                                    attempts=st["attempts"],
                                    local_prompt_tokens=st["p_toks"],
                                    local_completion_tokens=st["c_toks"],
                                    rig_solver_ms=round(st["rs_ms"], 2),
                                    rig_solver_ops=(),
                                    content_key=st["content_key"],
                                    body_digest="",
                                    error_detail=st["error_detail"],
                                )
                            )
                    tot_nodes_wall_ms += (time.perf_counter() - layer_t0) * 1000.0
                    continue

                # Sequential execution path (single-node layers or pipeline disabled)
                layer_t0 = time.perf_counter()
                for fn_name in layer_fns:
                    n_t0 = time.perf_counter()
                    node = briefs_by_name[fn_name]
                    cur_fns = parse_functions(current_source)
                    fn_item = cur_fns[fn_name]
                    deps_sorted = tuple(sorted(static_graph.get(fn_name, ())))

                    dep_sigs = tuple(
                        cur_fns[d].signature_summary for d in deps_sorted if d in cur_fns
                    )
                    all_helper_sigs = tuple(
                        f.signature_summary for k, f in cur_fns.items() if k != fn_name
                    )
                    # Pass ONLY true upstream call dependencies as neighbors (keeps prompts clean & in-distribution)
                    neighbors = tuple(d for d in deps_sorted if d in body_digests)[:2]

                    if contract_overrides and fn_name in contract_overrides:
                        contract_text = contract_overrides[fn_name]
                    else:
                        contract_text = self.compile_contract_for_node(
                            spec, node, fn_item.header, dep_sigs
                        )

                    scope = ScopeSpec(
                        function_name=fn_name,
                        expected_params=fn_item.params,
                        expected_ret=fn_item.ret,
                        expected_effects=fn_item.effects,
                        replace_body_only=True,
                        is_kernel=fn_item.is_kernel,
                    )
                    dep_digs = {
                        d: merkle_hashes.get(d, sha256_text(cur_fns[d].body))
                        for d in deps_sorted
                    }
                    content_key = compute_node_content_key(
                        compiler_revision=compiler_rev,
                        fn_header=fn_item.header,
                        scope=scope,
                        contract=contract_text,
                        check_name=node.check_name,
                        dep_digests=dep_digs,
                    )

                    # 1. RigBuild content-addressed incremental cache check (0 neural tokens!)
                    if self.build_cache is not None:
                        cached = self.build_cache.lookup(fn_name, content_key)
                        if cached is not None:
                            current_source, norm_body = replace_function_body(
                                current_source, fn_name, cached.verified_body
                            )
                            work_file.write_text(current_source, encoding="utf-8")
                            body_digests[fn_name] = cached.body_digest
                            merkle_hashes[fn_name] = sha256_text(content_key + ":" + cached.body_digest)
                            cache_hits += 1
                            outcomes.append(
                                PunyNodeOutcome(
                                    fn_name=fn_name,
                                    layer=layer_idx,
                                    deps=deps_sorted,
                                    resolution="cache_hit",
                                    passed=True,
                                    elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                                    attempts=0,
                                    local_prompt_tokens=0,
                                    local_completion_tokens=0,
                                    rig_solver_ms=0.0,
                                    rig_solver_ops=(),
                                    content_key=content_key,
                                    body_digest=cached.body_digest,
                                )
                            )
                            continue

                    work_file.write_text(current_source, encoding="utf-8")
                    order = WorkOrder(
                        order_id=f"{spec.feature_id}:{fn_name}",
                        source=SourceIdentity(
                            repo_revision=spec.feature_id,
                            compiler_revision=compiler_rev,
                            target_file=str(work_file),
                            function_name=fn_name,
                            source_digest=sha256_text(current_source),
                        ),
                        scope=scope,
                        contract=contract_text,
                        acceptance=AcceptanceSpec(
                            check_name=node.check_name,
                            description=node.acceptance_desc,
                            timeout_s=node.timeout_s,
                        ),
                        budget=BudgetSpec(
                            max_attempts=self.max_attempts,
                            wall_clock_s=self.wall_clock_s,
                        ),
                        neighbor_functions=neighbors,
                        helper_signatures=dep_sigs or all_helper_sigs,
                    )

                    # 2. RigVault oracle-reverified lookup (0 neural tokens!)
                    if self.vault is not None and self.vault.enabled:
                        base_names = set(cur_fns.keys()) | {"main"}
                        vhit = self.vault.query_and_verify(
                            rigc_bin=self.rigc_bin,
                            order=order,
                            original_source=current_source,
                            target_filename=work_file.name,
                            baseline_fn_names=base_names,
                        )
                        if vhit is not None:
                            current_source = vhit.patched_source
                            work_file.write_text(current_source, encoding="utf-8")
                            b_dig = sha256_text(vhit.verified_body)
                            body_digests[fn_name] = b_dig
                            merkle_hashes[fn_name] = sha256_text(content_key + ":" + b_dig)
                            vault_hits += 1
                            if self.build_cache is not None:
                                self.build_cache.put(
                                    RigBuildRecord(
                                        node_id=fn_name,
                                        content_key=content_key,
                                        compiler_revision=compiler_rev,
                                        check_name=node.check_name,
                                        body_digest=b_dig,
                                        verified_body=vhit.verified_body,
                                        dep_digests=dep_digs,
                                        source_tag="vault",
                                        elapsed_ms=vhit.elapsed_ms,
                                        timestamp_utc=_utc_now(),
                                    )
                                )
                            outcomes.append(
                                PunyNodeOutcome(
                                    fn_name=fn_name,
                                    layer=layer_idx,
                                    deps=deps_sorted,
                                    resolution="vault_hit",
                                    passed=True,
                                    elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                                    attempts=0,
                                    local_prompt_tokens=0,
                                    local_completion_tokens=0,
                                    rig_solver_ms=0.0,
                                    rig_solver_ops=(),
                                    content_key=content_key,
                                    body_digest=b_dig,
                                )
                            )
                            continue

                    # 3. Delegate to Local Worker (`Rai Nano 2` + `RigSolver`)
                    res: WorkResult = run_work_order(order, worker, config=self.harness_config)
                    p_toks = sum(a.tokens.prompt_tokens for a in res.attempts)
                    c_toks = sum(a.tokens.completion_tokens for a in res.attempts)
                    tot_local_prompt += p_toks
                    tot_local_comp += c_toks
                    rs_ms = sum(a.rig_solver_ms for a in res.attempts)
                    for a in res.attempts:
                        tot_gpu_decode_ms += a.worker_ms
                        tot_cpu_verify_ms += max(0.0, a.elapsed_ms - a.worker_ms)
                        if a.tokens.decode_tok_s is not None and a.tokens.decode_tok_s > 0:
                            decode_tok_s_samples.append(a.tokens.decode_tok_s)
                    rs_att = next((a for a in res.attempts if a.rig_solver_rescued), None)

                    if res.status == Status.PASSED and res.patched_source and res.patched_body:
                        current_source = res.patched_source
                        work_file.write_text(current_source, encoding="utf-8")
                        b_dig = sha256_text(res.patched_body)
                        body_digests[fn_name] = b_dig
                        merkle_hashes[fn_name] = sha256_text(content_key + ":" + b_dig)
                        if rs_att is not None:
                            resolution = "rigsolver_rescued"
                            rigsolver_rescued += 1
                        else:
                            resolution = "nano_verified"
                            nano_verified += 1
                        if self.build_cache is not None:
                            self.build_cache.put(
                                RigBuildRecord(
                                    node_id=fn_name,
                                    content_key=content_key,
                                    compiler_revision=compiler_rev,
                                    check_name=node.check_name,
                                    body_digest=b_dig,
                                    verified_body=res.patched_body,
                                    dep_digests=dep_digs,
                                    source_tag="rig_solver" if rs_att else "neural",
                                    elapsed_ms=res.elapsed_ms,
                                    timestamp_utc=_utc_now(),
                                )
                            )
                        if self.enable_rig_mutant:
                            tm0 = time.perf_counter()
                            rep_m = audit_oracle_with_rigmutant(
                                original_source=current_source,
                                fn_name=fn_name,
                                verified_body=res.patched_body,
                                check_name=node.check_name,
                                target_filename=work_file.name,
                                rigc_bin=self.rigc_bin,
                                max_mutants=self.rig_mutant_max_mutants,
                                max_workers=8,
                            )
                            tot_cpu_verify_ms += (time.perf_counter() - tm0) * 1000.0
                            mutant_audits_total += 1
                            if rep_m.passed_gate:
                                mutant_audits_passed += 1
                        if self.vault is not None and self.vault.enabled:
                            self.vault.store(
                                fn_name=fn_name,
                                scope=scope,
                                contract=contract_text,
                                verified_body=res.patched_body,
                                compiler_revision=compiler_rev,
                            )
                        outcomes.append(
                            PunyNodeOutcome(
                                fn_name=fn_name,
                                layer=layer_idx,
                                deps=deps_sorted,
                                resolution=resolution,
                                passed=True,
                                elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                                attempts=len(res.attempts),
                                local_prompt_tokens=p_toks,
                                local_completion_tokens=c_toks,
                                rig_solver_ms=round(rs_ms, 2),
                                rig_solver_ops=rs_att.rig_solver_ops if rs_att else (),
                                content_key=content_key,
                                body_digest=b_dig,
                            )
                        )
                        continue

                    # 4. Escalate ONLY failed nodes to Frontier fallback (if configured)
                    if frontier_fallback is not None:
                        esc_res = run_work_order(
                            order,
                            frontier_fallback,
                            config=HarnessConfig(rigc_bin=self.rigc_bin),
                        )
                        if esc_res.status == Status.PASSED and esc_res.patched_source and esc_res.patched_body:
                            current_source = esc_res.patched_source
                            work_file.write_text(current_source, encoding="utf-8")
                            b_dig = sha256_text(esc_res.patched_body)
                            body_digests[fn_name] = b_dig
                            merkle_hashes[fn_name] = sha256_text(content_key + ":" + b_dig)
                            frontier_escalated += 1
                            if self.build_cache is not None:
                                self.build_cache.put(
                                    RigBuildRecord(
                                        node_id=fn_name,
                                        content_key=content_key,
                                        compiler_revision=compiler_rev,
                                        check_name=node.check_name,
                                        body_digest=b_dig,
                                        verified_body=esc_res.patched_body,
                                        dep_digests=dep_digs,
                                        source_tag="frontier",
                                        elapsed_ms=esc_res.elapsed_ms,
                                        timestamp_utc=_utc_now(),
                                    )
                                )
                            if self.vault is not None and self.vault.enabled:
                                self.vault.store(
                                    fn_name=fn_name,
                                    scope=scope,
                                    contract=contract_text,
                                    verified_body=esc_res.patched_body,
                                    compiler_revision=compiler_rev,
                                )
                            outcomes.append(
                                PunyNodeOutcome(
                                    fn_name=fn_name,
                                    layer=layer_idx,
                                    deps=deps_sorted,
                                    resolution="frontier_escalated",
                                    passed=True,
                                    elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                                    attempts=len(res.attempts) + len(esc_res.attempts),
                                    local_prompt_tokens=p_toks,
                                    local_completion_tokens=c_toks,
                                    rig_solver_ms=round(rs_ms, 2),
                                    rig_solver_ops=(),
                                    content_key=content_key,
                                    body_digest=b_dig,
                                    error_detail=res.error_detail,
                                )
                            )
                            continue

                    outcomes.append(
                        PunyNodeOutcome(
                            fn_name=fn_name,
                            layer=layer_idx,
                            deps=deps_sorted,
                            resolution="failed",
                            passed=False,
                            elapsed_ms=round((time.perf_counter() - n_t0) * 1000.0, 2),
                            attempts=len(res.attempts),
                            local_prompt_tokens=p_toks,
                            local_completion_tokens=c_toks,
                            rig_solver_ms=round(rs_ms, 2),
                            rig_solver_ops=(),
                            content_key=content_key,
                            body_digest="",
                            error_detail=res.error_detail,
                        )
                    )
                tot_nodes_wall_ms += (time.perf_counter() - layer_t0) * 1000.0

            # 5. Final module verification via Toolforge `crux rigc`, Outer Oracle, & HW Profile
            work_file.write_text(current_source, encoding="utf-8")
            ent = ensure_entry_wrapper(work_dir, work_file)
            crux_ok, crux_out = self.toolforge.crux_compile_check(
                self.rigc_bin, ent, work_dir / "module_bin"
            )
            outer_res = outer_oracle_fn(self.rigc_bin, work_file) if outer_oracle_fn else None
            hw_prof = (
                hardware_profile_fn(self.rigc_bin, work_file)
                if (hardware_profile_fn and (outer_res is None or outer_res.get("passed")))
                else None
            )

        overlapped_ms = (
            max(0.0, (tot_gpu_decode_ms + tot_cpu_verify_ms) - tot_nodes_wall_ms)
            if self.enable_pipeline
            else 0.0
        )
        mean_dec = (
            round(sum(decode_tok_s_samples) / len(decode_tok_s_samples), 2)
            if decode_tok_s_samples
            else None
        )
        report = PunyBuildReport(
            feature_id=spec.feature_id,
            compiler_revision=compiler_rev,
            layers=tuple(tuple(ly) for ly in layers),
            glint_map=glint_map,
            crux_ok=crux_ok,
            crux_summary=crux_out[:400],
            nodes_total=len(outcomes),
            nodes_passed=sum(1 for o in outcomes if o.passed),
            cache_hits=cache_hits,
            vault_hits=vault_hits,
            nano_verified=nano_verified,
            rigsolver_rescued=rigsolver_rescued,
            frontier_escalated=frontier_escalated,
            total_elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            local_prompt_tokens=tot_local_prompt,
            local_completion_tokens=tot_local_comp,
            assembled_source=current_source,
            node_outcomes=tuple(outcomes),
            outer_oracle=outer_res,
            hardware_profile=hw_prof,
            pipeline_enabled=self.enable_pipeline,
            gpu_decode_ms=round(tot_gpu_decode_ms, 2),
            cpu_verify_total_ms=round(tot_cpu_verify_ms, 2),
            cpu_overlapped_ms=round(overlapped_ms, 2),
            mean_gpu_decode_tok_s=mean_dec,
            mutant_audits_passed=mutant_audits_passed,
            mutant_audits_total=mutant_audits_total,
        )

        if self.trajectory_log_path is not None:
            self.trajectory_log_path.parent.mkdir(parents=True, exist_ok=True)
            traj = {
                "timestamp_utc": _utc_now(),
                "feature_id": spec.feature_id,
                "goal": spec.goal,
                "layers": [list(ly) for ly in layers],
                "nodes_total": report.nodes_total,
                "nodes_passed": report.nodes_passed,
                "cache_hits": cache_hits,
                "vault_hits": vault_hits,
                "nano_verified": nano_verified,
                "rigsolver_rescued": rigsolver_rescued,
                "frontier_escalated": frontier_escalated,
                "total_elapsed_ms": report.total_elapsed_ms,
                "outer_passed": outer_res.get("passed") if outer_res else None,
                "node_outcomes": [asdict(o) for o in outcomes],
            }
            with self.trajectory_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(traj, separators=(",", ":")) + "\n")

        return report
