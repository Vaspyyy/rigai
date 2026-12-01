"""Puny v0: Deterministic task-compiler orchestrator backed by RigBuild, RigVault, and Toolforge.

Compiles a concise Frontier outer `FeatureSpec` + static repo map (`glint -A` + `rigc --map`)
into a topologically ordered DAG of typed Rig `WorkOrder`s, executes each node through
`RigBuildCache -> RigVault -> Rai Nano 2 (+ RigSolver) -> Frontier escalation (only on miss)`,
validates the complete assembled module with `crux rigc` and the Frontier-owned end-to-end
outer acceptance oracle, and logs structured Puny DAG trajectories for future Puny 1 training.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rigai.compiler import default_rigc_bin, ensure_entry_wrapper, get_rigc_git_revision
from rigai.harness import HarnessConfig, run_work_order
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
    WorkResult,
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
from rigai.rig_source import parse_functions, replace_function_body, sha256_text
from rigai.workers import WorkerBackend


@dataclass(frozen=True)
class NodeBrief:
    fn_name: str
    brief: str
    check_name: str
    deps: tuple[str, ...] = ()
    acceptance_desc: str = ""
    timeout_s: float = 3.0


@dataclass(frozen=True)
class FeatureSpec:
    feature_id: str
    module_path: Path
    goal: str
    nodes: tuple[NodeBrief, ...]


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PunyOrchestrator:
    """Puny v0 deterministic task compiler + incremental DAG build engine."""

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
    ) -> None:
        self.rigc_bin = rigc_bin or default_rigc_bin()
        self.harness_config = harness_config or HarnessConfig(rigc_bin=self.rigc_bin)
        self.build_cache = build_cache
        self.vault = vault
        self.toolforge = toolforge or ToolforgeBridge()
        self.max_attempts = max_attempts
        self.wall_clock_s = wall_clock_s
        self.trajectory_log_path = trajectory_log_path

    def compile_contract_for_node(
        self,
        spec: FeatureSpec,
        node: NodeBrief,
        fn_header: str,
        dep_signatures: tuple[str, ...],
    ) -> str:
        """Deterministically compile a concise Frontier `NodeBrief` + Rig header into an in-distribution contract.

        Zero extra Frontier tokens: emits direct function contract prose matching Rai Nano 2's
        training distribution, enriched only with exact Rig ABI/stride facts inferred from `fn_header`.
        """
        parts = [node.brief.strip()]
        low = node.brief.lower()
        if "f32" in fn_header or "f32" in low:
            parts.append("Contiguous f32 elements use 4-byte stride (`mul.i64 %i, 4:i64` + `ptradd.ptr`, `load.f32`/`store.f32`).")
        if any(k in low for k in ("int8", "u8", "byte")):
            parts.append("Load 1-byte elements via `load8.i64` at 1-byte stride.")
        if fn_header.lstrip().startswith("kernel fn"):
            parts.append("Use `%i: i64 = global_id 0:i64` and return immediately if `ge.i64 %i, %n`.")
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

        with tempfile.TemporaryDirectory(prefix=f"puny_{spec.feature_id}_") as tmp:
            work_dir = Path(tmp)
            work_file = work_dir / spec.module_path.name
            work_file.write_text(current_source, encoding="utf-8")

            for layer_idx, layer_fns in enumerate(layers):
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
