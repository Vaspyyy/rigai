"""Rai Puny 1 & Level-3 RSI Engine: Multi-Module Task Compiler, Capability Router,
Trajectory Harvester (SFT/RLVR Dataset Exporter), and Rollback-Safe RSI Cycle Runner.

Directly operationalizes the Ecosystem Architecture & RSI Capability Ladder (`docs/RESEARCH.md`):
- **Multi-Module DAG Planning (`MultiModulePunyPlanner`):** Resolves cross-file `import`
  dependencies + per-module static call graphs (`extract_static_call_graph` + `glint -A`)
  and computes deterministic `NodeStaticFeatures` for every function node.
- **Empirical Capability Routing (`CapabilityRouter`):** Routes each DAG node across tiers
  (`nano_0.5b`, `nano_1.5b`, `nano_7b`, `frontier_direct`) using empirical Beta-Bernoulli
  checkpoint capability profiles that self-calibrate online from harvested trajectories.
- **Trajectory Harvesting & Puny 1 Dataset Export (`PunyTrajectoryHarvester`):** Logs full
  `(feature_spec, repo_map, DAG, routing_decision, Nano_outcomes, Frontier_tokens,
  counterfactual_escalation_labels, RLVR_reward)` traces and exports `eval_guard`-clean
  JSONL datasets for Rai Puny 1 SFT/RLVR training (optimizing verified feature pass rate
  per Frontier token spent).
- **Closed-Loop RSI Runner (`RSICycleRunner` + `RSIScorecard`):** Orchestrates multi-module
  `Puny` builds gated on Frontier-owned Outer E2E Oracles, `RigMutant` oracle integrity,
  and `RigTwin` differential/SPIR-V verification, with atomic rollback and a persistent
  JSONL ledger tracking the North-Star RSI metric:
  **`Frontier tokens consumed per verified improvement to RigAI itself`**.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3
from rigai.harness import HarnessConfig
from rigai.puny import FeatureSpec, NodeBrief, PunyBuildReport, PunyNodeOutcome, PunyOrchestrator
from rigai.rig_build import (
    RigBuildCache,
    RigVault,
    ToolforgeBridge,
    extract_static_call_graph,
    topological_layers,
)
from rigai.rig_mutant import audit_oracle_with_rigmutant
from rigai.rig_source import parse_functions, sha256_text
from rigai.riginfer_stage2 import (
    RIGINFER_STAGE2_FIXTURE,
    RIGINFER_STAGE2_NODE_SPECS,
    run_riginfer_stage2_outer_oracle,
)
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    run_riginfer_outer_oracle,
)
from rigai.workers import WorkerBackend

_IMPORT_RE = re.compile(r'^\s*import\s+"([^"]+)"', re.MULTILINE)
_FORBIDDEN_PREFIXES = ("d3_", "h3_", "d4_", "h4_", "dev_", "holdout_")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def estimate_bpe_tokens(text: str) -> int:
    """Deterministic calibrated BPE token estimator (~3.6 chars/tok for Rig + English prose).

    Clearly tagged in trajectory logs as `calibrated_est` whenever an exact `llama-tokenize`
    callable is not supplied.
    """
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.6)))


def is_eval_contaminated_name(fn_name: str) -> bool:
    low = fn_name.strip().lower()
    if low in FORBIDDEN_EVAL_NAMES_V3:
        return True
    return any(low.startswith(pfx) for pfx in _FORBIDDEN_PREFIXES)


# ---------------------------------------------------------------------------
# 1. Multi-Module Workspace Specification & Static Feature Extraction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModuleTarget:
    """One `.rig` module inside a multi-module RSI workspace."""

    module_id: str
    spec: FeatureSpec
    module_deps: tuple[str, ...] = ()
    outer_oracle_fn: Callable[[Path, Path], dict[str, Any]] | None = None
    hardware_profile_fn: Callable[[Path, Path], dict[str, Any]] | None = None
    system_a_reference_bodies: dict[str, str] | None = None


@dataclass(frozen=True)
class WorkspaceFeatureSpec:
    """Multi-module engineering feature / RigAI self-improvement work package."""

    workspace_id: str
    goal: str
    modules: tuple[ModuleTarget, ...]
    generation: str = "gen0"
    rsi_target_subsystem: str = "RigInfer"


@dataclass(frozen=True)
class NodeStaticFeatures:
    """Deterministic static features extracted from header + DAG + brief for tier routing."""

    module_id: str
    fn_name: str
    layer: int
    dep_count: int
    param_count: int
    is_kernel: bool
    is_pure: bool
    uses_f32: bool
    uses_f16: bool
    uses_simd: bool
    uses_subgroups: bool
    uses_quant: bool
    uses_transcendental: bool
    stratum: str
    brief_tokens_est: int
    difficulty_score: float


def classify_node_stratum(
    *,
    is_kernel: bool,
    uses_subgroups: bool,
    uses_f16: bool,
    uses_quant: bool,
    uses_transcendental: bool,
    dep_count: int,
    uses_f32: bool,
) -> str:
    """Assign each DAG node to an empirical capability stratum for `CapabilityRouter`."""
    if is_kernel and uses_subgroups:
        return "gpu_subgroup"
    if is_kernel:
        return "gpu_kernel"
    if dep_count > 0:
        return "composite_dag"
    if uses_quant:
        return "quant_pack"
    if uses_f16:
        return "f16_kv"
    if uses_transcendental:
        return "transcendental"
    if uses_f32:
        return "float_mem"
    return "pure_scalar"


def extract_node_static_features(
    module_id: str,
    node: NodeBrief,
    fn_header: str,
    *,
    layer: int,
    dep_count: int,
) -> NodeStaticFeatures:
    """Extract deterministic static features from a Rig function header and concise `NodeBrief`."""
    hdr = fn_header.strip()
    low = (hdr + " " + node.brief).lower()
    is_kernel = hdr.startswith("kernel fn")
    is_pure = "effects [pure]" in hdr or "pure" in low
    # Count params inside (...)
    m_p = re.search(r"\(([^)]*)\)", hdr)
    param_count = 0
    if m_p and m_p.group(1).strip():
        param_count = len([p for p in m_p.group(1).split(",") if p.strip()])

    uses_f32 = "f32" in low or "float" in low
    uses_f16 = bool(re.search(r"\b(f16|fp16|binary16)\b|load16\.f32|store16\.f32", low))
    uses_simd = bool(re.search(r"\b(f32x8|f32x4|i32x8|avx2|dot4)\b", low))
    uses_subgroups = bool(re.search(r"\b(sg_id|sg_lane|sg_add|subgroup)\b", low))
    uses_quant = bool(re.search(r"\b(q4|q8|q4_s64|q8_0|dequant|nibble|nibbles|rwt|int8)\b", low))
    uses_transcendental = bool(re.search(r"\b(softmax|sqrt|rsqrt|sin|cos|exp)\b|exp\.f32|sin\.f32|cos\.f32", low))

    stratum = classify_node_stratum(
        is_kernel=is_kernel,
        uses_subgroups=uses_subgroups,
        uses_f16=uses_f16,
        uses_quant=uses_quant,
        uses_transcendental=uses_transcendental,
        dep_count=dep_count,
        uses_f32=uses_f32,
    )

    # Heuristic static complexity score in [0, 1]
    score = 0.15
    score += min(0.20, dep_count * 0.08)
    score += min(0.15, max(0, param_count - 2) * 0.03)
    score += 0.10 if uses_f32 else 0.0
    score += 0.12 if uses_f16 else 0.0
    score += 0.12 if uses_quant else 0.0
    score += 0.10 if uses_transcendental else 0.0
    score += 0.12 if is_kernel else 0.0
    score += 0.18 if uses_subgroups else 0.0
    score += 0.08 if uses_simd else 0.0
    difficulty = round(min(1.0, score), 3)

    return NodeStaticFeatures(
        module_id=module_id,
        fn_name=node.fn_name,
        layer=layer,
        dep_count=dep_count,
        param_count=param_count,
        is_kernel=is_kernel,
        is_pure=is_pure,
        uses_f32=uses_f32,
        uses_f16=uses_f16,
        uses_simd=uses_simd,
        uses_subgroups=uses_subgroups,
        uses_quant=uses_quant,
        uses_transcendental=uses_transcendental,
        stratum=stratum,
        brief_tokens_est=estimate_bpe_tokens(node.brief),
        difficulty_score=difficulty,
    )


@dataclass(frozen=True)
class PlannedModule:
    module_id: str
    wave: int
    module_deps: tuple[str, ...]
    glint_map: str
    node_layers: tuple[tuple[str, ...], ...]
    node_features: tuple[NodeStaticFeatures, ...]


@dataclass(frozen=True)
class MultiModulePlan:
    workspace_id: str
    module_waves: tuple[tuple[str, ...], ...]
    planned_modules: tuple[PlannedModule, ...]
    total_nodes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiModulePunyPlanner:
    """Static cross-module DAG planner using `import` edges, call graphs, and `glint -A`."""

    def __init__(self, *, toolforge: ToolforgeBridge | None = None) -> None:
        self.toolforge = toolforge or ToolforgeBridge()

    def plan(self, workspace: WorkspaceFeatureSpec) -> MultiModulePlan:
        mod_by_id = {m.module_id: m for m in workspace.modules}
        by_filename = {m.spec.module_path.name: m.module_id for m in workspace.modules}
        mod_ids = [m.module_id for m in workspace.modules]

        # Extract cross-module dependencies from explicit `module_deps` + Rig `import "..."` lines
        mod_graph: dict[str, set[str]] = {mid: set() for mid in mod_ids}
        sources: dict[str, str] = {}
        for m in workspace.modules:
            src = m.spec.module_path.read_text(encoding="utf-8")
            sources[m.module_id] = src
            for d in m.module_deps:
                if d in mod_by_id and d != m.module_id:
                    mod_graph[m.module_id].add(d)
            for imp in _IMPORT_RE.findall(src):
                imp_name = Path(imp).name
                dep_id = by_filename.get(imp_name)
                if dep_id and dep_id != m.module_id:
                    mod_graph[m.module_id].add(dep_id)

        waves = topological_layers(mod_ids, mod_graph)
        wave_index = {mid: wi for wi, w in enumerate(waves) for mid in w}

        planned: list[PlannedModule] = []
        total_nodes = 0
        for wave in waves:
            for mid in wave:
                m = mod_by_id[mid]
                src = sources[mid]
                fns = parse_functions(src)
                glint_map = self.toolforge.glint_symbols(m.spec.module_path)
                declared_deps = {n.fn_name: n.deps for n in m.spec.nodes}
                call_graph = extract_static_call_graph(src, declared_deps=declared_deps)
                node_names = [n.fn_name for n in m.spec.nodes]
                layers = topological_layers(node_names, call_graph)
                layer_of = {fn: li for li, ly in enumerate(layers) for fn in ly}
                feats: list[NodeStaticFeatures] = []
                for n in m.spec.nodes:
                    hdr = fns[n.fn_name].header if n.fn_name in fns else f"fn {n.fn_name}()"
                    feats.append(
                        extract_node_static_features(
                            mid,
                            n,
                            hdr,
                            layer=layer_of.get(n.fn_name, 0),
                            dep_count=len(call_graph.get(n.fn_name, ())),
                        )
                    )
                total_nodes += len(feats)
                planned.append(
                    PlannedModule(
                        module_id=mid,
                        wave=wave_index[mid],
                        module_deps=tuple(sorted(mod_graph[mid])),
                        glint_map=glint_map,
                        node_layers=tuple(tuple(ly) for ly in layers),
                        node_features=tuple(feats),
                    )
                )

        return MultiModulePlan(
            workspace_id=workspace.workspace_id,
            module_waves=tuple(tuple(w) for w in waves),
            planned_modules=tuple(planned),
            total_nodes=total_nodes,
        )


# ---------------------------------------------------------------------------
# 2. Empirical Capability-Profile Tier Router (Online Self-Calibrating)
# ---------------------------------------------------------------------------

TIER_ORDER: tuple[str, ...] = ("nano_0.5b", "nano_1.5b", "nano_7b", "frontier_direct")


@dataclass
class StratumPrior:
    """Beta-Bernoulli empirical pass-rate prior (alpha successes, beta failures)."""

    alpha: float
    beta: float
    mean_latency_ms: float

    @property
    def expected_pass_rate(self) -> float:
        return self.alpha / max(1e-9, self.alpha + self.beta)

    def observe(self, passed: bool, latency_ms: float | None = None) -> None:
        if passed:
            self.alpha += 1.0
        else:
            self.beta += 1.0
        if latency_ms is not None and latency_ms > 0:
            self.mean_latency_ms = 0.8 * self.mean_latency_ms + 0.2 * latency_ms


@dataclass(frozen=True)
class RoutingDecision:
    module_id: str
    fn_name: str
    stratum: str
    difficulty_score: float
    selected_tier: str
    expected_pass_rate: float
    estimated_latency_ms: float
    reason: str


class CheckpointCapabilityProfile:
    """Empirical capability profile across local Nano tiers & strata, updated online."""

    def __init__(
        self,
        checkpoint_tag: str,
        priors: dict[str, dict[str, StratumPrior]],
    ) -> None:
        self.checkpoint_tag = checkpoint_tag
        self.priors = priors

    @classmethod
    def default_rai3_profile(cls, checkpoint_tag: str = "rai3_v6_cascade") -> "CheckpointCapabilityProfile":
        """Seeded from measured Phase 2 / 3.5 / Nano 3 RTX 3070 strata telemetry."""
        def _p(rate: float, lat: float, n: float = 10.0) -> StratumPrior:
            return StratumPrior(alpha=max(0.5, rate * n), beta=max(0.5, (1.0 - rate) * n), mean_latency_ms=lat)

        return cls(
            checkpoint_tag=checkpoint_tag,
            priors={
                "nano_0.5b": {
                    "pure_scalar": _p(0.82, 160.0),
                    "float_mem": _p(0.75, 190.0),
                    "gpu_kernel": _p(0.92, 180.0),
                    "quant_pack": _p(0.40, 220.0),
                    "f16_kv": _p(0.45, 210.0),
                    "transcendental": _p(0.50, 220.0),
                    "composite_dag": _p(0.55, 220.0),
                    "gpu_subgroup": _p(0.15, 260.0),
                },
                "nano_1.5b": {
                    "pure_scalar": _p(0.94, 210.0),
                    "float_mem": _p(0.90, 230.0),
                    "gpu_kernel": _p(0.96, 220.0),
                    "quant_pack": _p(0.76, 260.0),
                    "f16_kv": _p(0.78, 250.0),
                    "transcendental": _p(0.74, 270.0),
                    "composite_dag": _p(0.84, 260.0),
                    "gpu_subgroup": _p(0.35, 340.0),
                },
                "nano_7b": {
                    "pure_scalar": _p(0.97, 520.0),
                    "float_mem": _p(0.95, 580.0),
                    "gpu_kernel": _p(0.98, 540.0),
                    "quant_pack": _p(0.91, 640.0),
                    "f16_kv": _p(0.92, 620.0),
                    "transcendental": _p(0.90, 650.0),
                    "composite_dag": _p(0.93, 630.0),
                    "gpu_subgroup": _p(0.72, 780.0),
                },
                "frontier_direct": {
                    s: _p(0.99, 2500.0)
                    for s in (
                        "pure_scalar",
                        "float_mem",
                        "gpu_kernel",
                        "quant_pack",
                        "f16_kv",
                        "transcendental",
                        "composite_dag",
                        "gpu_subgroup",
                    )
                },
            },
        )

    def get_prior(self, tier: str, stratum: str) -> StratumPrior:
        tmap = self.priors.get(tier, {})
        if stratum in tmap:
            return tmap[stratum]
        return StratumPrior(alpha=5.0, beta=5.0, mean_latency_ms=400.0)

    def observe(self, tier: str, stratum: str, passed: bool, latency_ms: float | None = None) -> None:
        if tier not in self.priors:
            self.priors[tier] = {}
        if stratum not in self.priors[tier]:
            self.priors[tier][stratum] = StratumPrior(alpha=2.0, beta=2.0, mean_latency_ms=latency_ms or 400.0)
        self.priors[tier][stratum].observe(passed, latency_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_tag": self.checkpoint_tag,
            "priors": {
                t: {
                    s: {
                        "alpha": round(p.alpha, 3),
                        "beta": round(p.beta, 3),
                        "expected_pass_rate": round(p.expected_pass_rate, 4),
                        "mean_latency_ms": round(p.mean_latency_ms, 1),
                    }
                    for s, p in smap.items()
                }
                for t, smap in self.priors.items()
            },
        }


class CapabilityRouter:
    """Selects the cheapest reliable tier for each DAG node given an empirical checkpoint profile."""

    def __init__(
        self,
        profile: CheckpointCapabilityProfile | None = None,
        *,
        available_tiers: Sequence[str] = ("nano_1.5b", "nano_7b", "frontier_direct"),
        target_reliability: float = 0.85,
        allow_frontier_direct: bool = False,
    ) -> None:
        self.profile = profile or CheckpointCapabilityProfile.default_rai3_profile()
        self.available_tiers = tuple(t for t in TIER_ORDER if t in available_tiers)
        self.target_reliability = target_reliability
        self.allow_frontier_direct = allow_frontier_direct

    def route_node(self, feat: NodeStaticFeatures) -> RoutingDecision:
        candidates = [
            t for t in self.available_tiers if (self.allow_frontier_direct or t != "frontier_direct")
        ]
        if not candidates:
            candidates = list(self.available_tiers) or ["nano_1.5b"]

        best_tier = candidates[-1]
        best_prior = self.profile.get_prior(best_tier, feat.stratum)
        reason = f"fallback_strongest_local(stratum={feat.stratum},p={best_prior.expected_pass_rate:.2f})"

        for tier in candidates:
            pr = self.profile.get_prior(tier, feat.stratum)
            if pr.expected_pass_rate >= self.target_reliability:
                best_tier = tier
                best_prior = pr
                reason = f"cheapest_tier_meeting_target({pr.expected_pass_rate:.2f}>={self.target_reliability:.2f})"
                break

        return RoutingDecision(
            module_id=feat.module_id,
            fn_name=feat.fn_name,
            stratum=feat.stratum,
            difficulty_score=feat.difficulty_score,
            selected_tier=best_tier,
            expected_pass_rate=round(best_prior.expected_pass_rate, 4),
            estimated_latency_ms=round(best_prior.mean_latency_ms, 1),
            reason=reason,
        )

    def route_plan(self, plan: MultiModulePlan) -> dict[tuple[str, str], RoutingDecision]:
        decisions: dict[tuple[str, str], RoutingDecision] = {}
        for pm in plan.planned_modules:
            for nf in pm.node_features:
                decisions[(pm.module_id, nf.fn_name)] = self.route_node(nf)
        return decisions


# ---------------------------------------------------------------------------
# 3. Rich Trajectory Harvester & Rai Puny 1 SFT/RLVR Dataset Exporter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CounterfactualNodeLabel:
    module_id: str
    fn_name: str
    stratum: str
    predicted_tier: str
    actual_resolution: str
    passed: bool
    escalation_needed: bool
    unnecessary_escalation: bool
    optimal_tier_label: str


@dataclass(frozen=True)
class PunyTrajectoryRecord:
    trajectory_id: str
    timestamp_utc: str
    workspace_id: str
    generation: str
    rsi_target_subsystem: str
    checkpoint_tag: str
    compiler_revision: str
    goal: str
    module_waves: tuple[tuple[str, ...], ...]
    token_counter: str  # "exact_bpe" | "calibrated_est"
    system_a_frontier_tokens: int
    system_c_spec_tokens: int
    system_c_escalation_tokens: int
    system_c_total_frontier_tokens: int
    frontier_compression_ratio: float
    frontier_tokens_per_verified_node: float
    nodes_total: int
    nodes_passed: int
    cache_hits: int
    vault_hits: int
    nano_verified: int
    rigsolver_rescued: int
    frontier_escalated: int
    autonomous_local_ratio: float
    all_outer_oracles_passed: bool
    rigmutant_passed: bool
    rigmutant_mean_true_kill_rate: float | None
    rigtwin_passed: bool | None
    puny1_rlvr_reward: float
    total_elapsed_ms: float
    modules: tuple[dict[str, Any], ...]
    counterfactual_labels: tuple[CounterfactualNodeLabel, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PunyTrajectoryHarvester:
    """Logs full multi-module trajectories and exports `eval_guard`-clean Puny 1 SFT/RLVR JSONL."""

    def __init__(
        self,
        log_path: Path,
        *,
        token_counter_fn: Callable[[str], int] | None = None,
        token_counter_tag: str | None = None,
    ) -> None:
        self.log_path = log_path
        self._count_tokens = token_counter_fn or estimate_bpe_tokens
        self._counter_tag = token_counter_tag or ("exact_bpe" if token_counter_fn is not None else "calibrated_est")

    def count_tokens(self, text: str) -> int:
        return int(self._count_tokens(text))

    @property
    def token_counter_tag(self) -> str:
        return self._counter_tag

    def append(self, record: PunyTrajectoryRecord) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")

    def load_all(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for ln in self.log_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
        return rows

    def export_puny1_sft_jsonl(
        self,
        out_path: Path,
        *,
        min_reward: float = 0.5,
    ) -> dict[str, int]:
        """Export passing, `eval_guard`-verified trajectories as Rai Puny 1 SFT training records."""
        rows = self.load_all()
        kept = 0
        skipped_leak = 0
        skipped_quality = 0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                if not row.get("all_outer_oracles_passed") or float(row.get("puny1_rlvr_reward", 0.0)) < min_reward:
                    skipped_quality += 1
                    continue
                fn_names = [
                    lbl["fn_name"] for lbl in row.get("counterfactual_labels", [])
                ]
                if any(is_eval_contaminated_name(fn) for fn in fn_names):
                    skipped_leak += 1
                    continue

                prompt_obj = {
                    "workspace_id": row["workspace_id"],
                    "goal": row["goal"],
                    "checkpoint_tag": row["checkpoint_tag"],
                    "modules": [
                        {"module_id": m["module_id"], "glint_map": m["glint_map"]}
                        for m in row.get("modules", [])
                    ],
                }
                completion_obj = {
                    "module_waves": row["module_waves"],
                    "dag_plans": [
                        {
                            "module_id": m["module_id"],
                            "layers": m["layers"],
                            "routing": m["routing_decisions"],
                        }
                        for m in row.get("modules", [])
                    ],
                    "optimal_tier_labels": row.get("counterfactual_labels", []),
                }
                sft_rec = {
                    "trajectory_id": row["trajectory_id"],
                    "prompt": json.dumps(prompt_obj, sort_keys=True),
                    "completion": json.dumps(completion_obj, sort_keys=True),
                    "reward": row["puny1_rlvr_reward"],
                    "frontier_compression_ratio": row["frontier_compression_ratio"],
                }
                fh.write(json.dumps(sft_rec, separators=(",", ":")) + "\n")
                kept += 1
        return {"exported": kept, "skipped_quality": skipped_quality, "skipped_eval_leak": skipped_leak}

    def export_puny1_rlvr_jsonl(self, out_path: Path) -> dict[str, int]:
        """Export ALL `eval_guard`-clean trajectories (passes AND failures) with scalar RLVR rewards."""
        rows = self.load_all()
        kept = 0
        skipped_leak = 0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fn_names = [lbl["fn_name"] for lbl in row.get("counterfactual_labels", [])]
                if any(is_eval_contaminated_name(fn) for fn in fn_names):
                    skipped_leak += 1
                    continue
                rl_rec = {
                    "trajectory_id": row["trajectory_id"],
                    "workspace_id": row["workspace_id"],
                    "goal": row["goal"],
                    "checkpoint_tag": row["checkpoint_tag"],
                    "module_waves": row["module_waves"],
                    "reward": float(row.get("puny1_rlvr_reward", 0.0)),
                    "all_outer_oracles_passed": bool(row.get("all_outer_oracles_passed", False)),
                    "rigmutant_passed": bool(row.get("rigmutant_passed", False)),
                    "frontier_compression_ratio": float(row.get("frontier_compression_ratio", 0.0)),
                    "autonomous_local_ratio": float(row.get("autonomous_local_ratio", 0.0)),
                    "counterfactual_labels": row.get("counterfactual_labels", []),
                }
                fh.write(json.dumps(rl_rec, separators=(",", ":")) + "\n")
                kept += 1
        return {"exported": kept, "skipped_eval_leak": skipped_leak}


# ---------------------------------------------------------------------------
# 4. Closed-Loop Level-3 RSI Cycle Runner & Persistent RSI Scorecard Ledger
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RSIScorecardEntry:
    """One verified (or rolled-back) entry in RigAI's RSI progression ledger."""

    cycle_id: str
    timestamp_utc: str
    generation: str
    rsi_level_achieved: int
    workspace_id: str
    target_subsystem: str
    checkpoint_tag: str
    compiler_revision: str
    accepted: bool
    rolled_back: bool
    rollback_reason: str | None
    nodes_passed: int
    nodes_total: int
    autonomous_local_ratio: float
    frontier_tokens_spent: int
    system_a_baseline_tokens: int
    frontier_compression_ratio: float
    frontier_tokens_per_verified_improvement: float | None
    all_outer_oracles_passed: bool
    rigmutant_passed: bool
    rigmutant_mean_true_kill_rate: float | None
    rigtwin_passed: bool | None
    total_elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RSICycleRunner:
    """Executes one complete, rollback-safe multi-module Level-3 RSI cycle & logs to ledger."""

    def __init__(
        self,
        *,
        rigc_bin: Path | None = None,
        harness_config: HarnessConfig | None = None,
        build_cache: RigBuildCache | None = None,
        vault: RigVault | None = None,
        router: CapabilityRouter | None = None,
        harvester: PunyTrajectoryHarvester | None = None,
        rsi_ledger_path: Path | None = None,
        enable_rig_mutant: bool = True,
        rig_mutant_max_mutants: int = 24,
        rig_mutant_max_workers: int = 2,
        rig_mutant_min_kill_rate: float = 0.85,
        update_router_online: bool = True,
    ) -> None:
        self.rigc_bin = rigc_bin or default_rigc_bin()
        self.harness_config = harness_config or HarnessConfig(rigc_bin=self.rigc_bin)
        self.build_cache = build_cache
        self.vault = vault
        self.router = router or CapabilityRouter()
        self.harvester = harvester
        self.rsi_ledger_path = rsi_ledger_path
        self.enable_rig_mutant = enable_rig_mutant
        self.rig_mutant_max_mutants = rig_mutant_max_mutants
        self.rig_mutant_max_workers = max(1, int(rig_mutant_max_workers))
        self.rig_mutant_min_kill_rate = rig_mutant_min_kill_rate
        self.update_router_online = update_router_online
        self.planner = MultiModulePunyPlanner()

    def run_cycle(
        self,
        workspace: WorkspaceFeatureSpec,
        workers_by_tier: dict[str, WorkerBackend] | WorkerBackend,
        *,
        frontier_fallback: WorkerBackend | None = None,
        rigtwin_gate_fn: Callable[[], dict[str, Any]] | None = None,
        commit_dir: Path | None = None,
    ) -> tuple[RSIScorecardEntry, PunyTrajectoryRecord, dict[str, PunyBuildReport]]:
        """Run a full multi-module RSI build + verification + audit + commit/rollback cycle."""
        t0 = time.perf_counter()
        compiler_rev = get_rigc_git_revision(self.rigc_bin)
        plan = self.planner.plan(workspace)
        routing_map = self.router.route_plan(plan)
        mod_by_id = {m.module_id: m for m in workspace.modules}

        def _count(text: str) -> int:
            return self.harvester.count_tokens(text) if self.harvester else estimate_bpe_tokens(text)

        # Tier-aware worker wrapper (picks per-node worker if a dict was supplied)
        if isinstance(workers_by_tier, dict):
            tier_workers = workers_by_tier
            default_worker = next(iter(tier_workers.values()))
        else:
            tier_workers = {}
            default_worker = workers_by_tier

        # Build modules in topological wave order
        puny = PunyOrchestrator(
            rigc_bin=self.rigc_bin,
            harness_config=self.harness_config,
            build_cache=self.build_cache,
            vault=self.vault,
            enable_rig_mutant=False,  # We run controlled max_workers RigMutant audit below
        )

        reports: dict[str, PunyBuildReport] = {}
        module_logs: list[dict[str, Any]] = []
        counterfactuals: list[CounterfactualNodeLabel] = []
        mutant_kill_rates: list[float] = []
        all_mutant_ok = True

        sys_a_tokens = _count(workspace.goal)
        sys_c_spec_tokens = _count(workspace.goal)
        sys_c_esc_tokens = 0

        for pm in plan.planned_modules:
            mt = mod_by_id[pm.module_id]
            # Per-module worker dispatch based on router's per-node tier selection
            if tier_workers:
                class _RoutedWorker:
                    def __init__(self, mid: str) -> None:
                        self._mid = mid

                    def propose(self, ctx: Any) -> Any:
                        fn = ctx.work_order.scope.function_name
                        rd = routing_map.get((self._mid, fn))
                        w = tier_workers.get(rd.selected_tier, default_worker) if rd else default_worker
                        return w.propose(ctx)

                active_worker: WorkerBackend = _RoutedWorker(pm.module_id)  # type: ignore[assignment]
            else:
                active_worker = default_worker

            rep = puny.build(
                mt.spec,
                active_worker,
                frontier_fallback=frontier_fallback,
                outer_oracle_fn=mt.outer_oracle_fn,
                hardware_profile_fn=mt.hardware_profile_fn,
            )
            reports[pm.module_id] = rep

            # Frontier token accounting for System A (full Rig generation) vs System C (concise briefs + escalations)
            assembled_fns = parse_functions(rep.assembled_source)
            for node in mt.spec.nodes:
                sys_c_spec_tokens += _count(node.fn_name + ": " + node.brief)
                if mt.system_a_reference_bodies and node.fn_name in mt.system_a_reference_bodies:
                    sys_a_tokens += _count(mt.system_a_reference_bodies[node.fn_name])
                elif node.fn_name in assembled_fns:
                    sys_a_tokens += _count(assembled_fns[node.fn_name].full_text)

            feat_by_fn = {nf.fn_name: nf for nf in pm.node_features}
            mod_mutant_results: list[dict[str, Any]] = []

            for out in rep.node_outcomes:
                nf = feat_by_fn[out.fn_name]
                rd = routing_map[(pm.module_id, out.fn_name)]
                esc_needed = out.resolution in ("frontier_escalated", "failed")
                unnec_esc = rd.selected_tier == "frontier_direct" and out.resolution in (
                    "cache_hit",
                    "vault_hit",
                    "nano_verified",
                    "rigsolver_rescued",
                )
                if out.resolution == "frontier_escalated":
                    body_txt = assembled_fns[out.fn_name].full_text if out.fn_name in assembled_fns else ""
                    sys_c_esc_tokens += _count(out.fn_name + "\n" + body_txt)

                if out.resolution in ("cache_hit", "vault_hit"):
                    opt_tier = "cache_or_vault"
                elif out.resolution in ("nano_verified", "rigsolver_rescued"):
                    opt_tier = rd.selected_tier
                else:
                    opt_tier = "frontier_direct"

                counterfactuals.append(
                    CounterfactualNodeLabel(
                        module_id=pm.module_id,
                        fn_name=out.fn_name,
                        stratum=nf.stratum,
                        predicted_tier=rd.selected_tier,
                        actual_resolution=out.resolution,
                        passed=out.passed,
                        escalation_needed=esc_needed,
                        unnecessary_escalation=unnec_esc,
                        optimal_tier_label=opt_tier,
                    )
                )

                # Online self-calibration of CapabilityRouter
                if self.update_router_online and out.resolution not in ("cache_hit", "vault_hit"):
                    local_ok = out.resolution in ("nano_verified", "rigsolver_rescued")
                    self.router.profile.observe(rd.selected_tier, nf.stratum, local_ok, out.elapsed_ms)

                # Controlled RigMutant oracle integrity audit on non-kernel passing nodes
                # (kernel fn equivalence is checked via RigTwin + spirv-val; RigMutant skips kernel eq filter)
                if self.enable_rig_mutant and out.passed and not nf.is_kernel and out.fn_name in assembled_fns:
                    mrep = audit_oracle_with_rigmutant(
                        original_source=rep.assembled_source,
                        fn_name=out.fn_name,
                        verified_body=assembled_fns[out.fn_name].body,
                        check_name=next(n.check_name for n in mt.spec.nodes if n.fn_name == out.fn_name),
                        target_filename=mt.spec.module_path.name,
                        rigc_bin=self.rigc_bin,
                        max_mutants=self.rig_mutant_max_mutants,
                        max_workers=self.rig_mutant_max_workers,
                        min_kill_rate=self.rig_mutant_min_kill_rate,
                    )
                    mutant_kill_rates.append(mrep.true_kill_rate)
                    if not mrep.passed_gate:
                        all_mutant_ok = False
                    mod_mutant_results.append(
                        {
                            "fn_name": out.fn_name,
                            "true_kill_rate": round(mrep.true_kill_rate, 4),
                            "passed_gate": mrep.passed_gate,
                            "killed": mrep.mutants_killed,
                            "compiled": mrep.mutants_compiled,
                        }
                    )

            module_logs.append(
                {
                    "module_id": pm.module_id,
                    "wave": pm.wave,
                    "glint_map": pm.glint_map,
                    "layers": [list(ly) for ly in rep.layers],
                    "routing_decisions": [
                        asdict(routing_map[(pm.module_id, nf.fn_name)]) for nf in pm.node_features
                    ],
                    "nodes_passed": rep.nodes_passed,
                    "nodes_total": rep.nodes_total,
                    "crux_ok": rep.crux_ok,
                    "outer_oracle": rep.outer_oracle,
                    "mutant_audits": mod_mutant_results,
                }
            )

        # Optional RigTwin optimization / differential self-oracle gate
        rigtwin_res = rigtwin_gate_fn() if rigtwin_gate_fn is not None else None
        rigtwin_passed = bool(rigtwin_res.get("passed")) if rigtwin_res is not None else None

        # Aggregate metrics across all modules
        nodes_total = sum(r.nodes_total for r in reports.values())
        nodes_passed = sum(r.nodes_passed for r in reports.values())
        cache_hits = sum(r.cache_hits for r in reports.values())
        vault_hits = sum(r.vault_hits for r in reports.values())
        nano_verified = sum(r.nano_verified for r in reports.values())
        rigsolver_rescued = sum(r.rigsolver_rescued for r in reports.values())
        frontier_escalated = sum(r.frontier_escalated for r in reports.values())

        local_ok_nodes = cache_hits + vault_hits + nano_verified + rigsolver_rescued
        autonomous_ratio = local_ok_nodes / max(1, nodes_total)
        all_outer_passed = all(
            (r.outer_oracle is None or bool(r.outer_oracle.get("passed"))) and r.crux_ok
            for r in reports.values()
        )
        mean_kill_rate = (
            round(sum(mutant_kill_rates) / len(mutant_kill_rates), 4)
            if mutant_kill_rates
            else None
        )

        # If all nodes were warm cache hits, Frontier spent 0 marginal tokens!
        marginal_spec_tokens = 0 if cache_hits == nodes_total else sys_c_spec_tokens
        sys_c_total = marginal_spec_tokens + sys_c_esc_tokens
        compression = (
            round(sys_a_tokens / max(1, sys_c_total), 3)
            if sys_c_total > 0
            else round(float(sys_a_tokens), 3)
        )
        toks_per_node = round(sys_c_total / max(1, nodes_passed), 2)

        # Scalar RLVR reward directly optimizing verified feature pass rate per Frontier token
        if all_outer_passed and all_mutant_ok and (rigtwin_passed is not False) and nodes_passed == nodes_total:
            pass_frac = nodes_passed / max(1, nodes_total)
            rlvr_reward = round(pass_frac * min(5.0, compression) * (0.5 + 0.5 * autonomous_ratio), 4)
        else:
            rlvr_reward = 0.0

        # Atomic Accept / Rollback decision
        rollback_reasons: list[str] = []
        if nodes_passed < nodes_total:
            rollback_reasons.append(f"nodes_failed({nodes_total - nodes_passed}/{nodes_total})")
        if not all_outer_passed:
            rollback_reasons.append("outer_oracle_failed")
        if self.enable_rig_mutant and not all_mutant_ok:
            rollback_reasons.append("rigmutant_weak_oracle_gate_failed")
        if rigtwin_passed is False:
            rollback_reasons.append("rigtwin_differential_gate_failed")

        accepted = len(rollback_reasons) == 0
        rolled_back = not accepted
        rollback_reason = "; ".join(rollback_reasons) if rollback_reasons else None

        # Atomic commit to `commit_dir` ONLY if accepted
        if accepted and commit_dir is not None:
            commit_dir.mkdir(parents=True, exist_ok=True)
            for mid, rep in reports.items():
                mt = mod_by_id[mid]
                dst = commit_dir / mt.spec.module_path.name
                tmp_dst = dst.with_suffix(".rig.tmp")
                tmp_dst.write_text(rep.assembled_source, encoding="utf-8")
                tmp_dst.replace(dst)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ts = _utc_now()
        cid = hashlib.sha256(f"{workspace.workspace_id}:{workspace.generation}:{ts}:{total_ms}".encode()).hexdigest()[:12]

        traj = PunyTrajectoryRecord(
            trajectory_id=f"traj_{cid}",
            timestamp_utc=ts,
            workspace_id=workspace.workspace_id,
            generation=workspace.generation,
            rsi_target_subsystem=workspace.rsi_target_subsystem,
            checkpoint_tag=self.router.profile.checkpoint_tag,
            compiler_revision=compiler_rev,
            goal=workspace.goal,
            module_waves=plan.module_waves,
            token_counter=self.harvester.token_counter_tag if self.harvester else "calibrated_est",
            system_a_frontier_tokens=sys_a_tokens,
            system_c_spec_tokens=marginal_spec_tokens,
            system_c_escalation_tokens=sys_c_esc_tokens,
            system_c_total_frontier_tokens=sys_c_total,
            frontier_compression_ratio=compression,
            frontier_tokens_per_verified_node=toks_per_node,
            nodes_total=nodes_total,
            nodes_passed=nodes_passed,
            cache_hits=cache_hits,
            vault_hits=vault_hits,
            nano_verified=nano_verified,
            rigsolver_rescued=rigsolver_rescued,
            frontier_escalated=frontier_escalated,
            autonomous_local_ratio=round(autonomous_ratio, 4),
            all_outer_oracles_passed=all_outer_passed,
            rigmutant_passed=all_mutant_ok,
            rigmutant_mean_true_kill_rate=mean_kill_rate,
            rigtwin_passed=rigtwin_passed,
            puny1_rlvr_reward=rlvr_reward,
            total_elapsed_ms=total_ms,
            modules=tuple(module_logs),
            counterfactual_labels=tuple(counterfactuals),
        )
        if self.harvester is not None:
            self.harvester.append(traj)

        # RSI Level classification (per docs/RESEARCH.md RSI Capability Ladder):
        # Level 3 = Rai (Puny + Nano) implements verified improvements to RigInfer/rigc
        rsi_level = 3 if (accepted and autonomous_ratio >= 0.5) else (2 if accepted else 1)

        scorecard = RSIScorecardEntry(
            cycle_id=f"rsi_{cid}",
            timestamp_utc=ts,
            generation=workspace.generation,
            rsi_level_achieved=rsi_level,
            workspace_id=workspace.workspace_id,
            target_subsystem=workspace.rsi_target_subsystem,
            checkpoint_tag=self.router.profile.checkpoint_tag,
            compiler_revision=compiler_rev,
            accepted=accepted,
            rolled_back=rolled_back,
            rollback_reason=rollback_reason,
            nodes_passed=nodes_passed,
            nodes_total=nodes_total,
            autonomous_local_ratio=round(autonomous_ratio, 4),
            frontier_tokens_spent=sys_c_total,
            system_a_baseline_tokens=sys_a_tokens,
            frontier_compression_ratio=compression,
            frontier_tokens_per_verified_improvement=float(sys_c_total) if accepted else None,
            all_outer_oracles_passed=all_outer_passed,
            rigmutant_passed=all_mutant_ok,
            rigmutant_mean_true_kill_rate=mean_kill_rate,
            rigtwin_passed=rigtwin_passed,
            total_elapsed_ms=total_ms,
        )
        if self.rsi_ledger_path is not None:
            self.rsi_ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.rsi_ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(scorecard.to_dict(), separators=(",", ":")) + "\n")

        return scorecard, traj, reports


# ---------------------------------------------------------------------------
# 5. Built-In Multi-Module RigInfer Stage 1 + Stage 2 RSI Workspace Builder
# ---------------------------------------------------------------------------

def build_riginfer_full_workspace(*, generation: str = "rai3_stage2_rsi") -> WorkspaceFeatureSpec:
    """Return the complete 2-module, 18-function `RigInfer` Stage 1 + Stage 2 RSI workspace."""
    from rigai.riginfer_stage2 import RIGINFER_STAGE2_REFERENCE_BODIES
    from rigai.riginfer_suite import RIGINFER_REFERENCE_BODIES

    s1_spec = FeatureSpec(
        feature_id="riginfer_stage1_block",
        module_path=RIGINFER_FIXTURE,
        goal="RigInfer Stage 1: Q8_0 dequant, FMA dot, RMSNorm, RoPE, ReLU^2 gate, Q8 GEMV, GPU residual add.",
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
    s2_spec = FeatureSpec(
        feature_id="riginfer_stage2_rwt_gqa",
        module_path=RIGINFER_STAGE2_FIXTURE,
        goal="RigInfer Stage 2: .rwt Q4_S64 CPU+GA104 subgroup GEMV, FP16 KV-cache, softmax, GQA tree-attention, argmax, branching tree-verify.",
        nodes=tuple(
            NodeBrief(
                fn_name=s.fn_name,
                brief=s.concise_brief,
                check_name=s.check_name,
                deps=s.deps,
                acceptance_desc=s.acceptance_desc,
            )
            for s in RIGINFER_STAGE2_NODE_SPECS
        ),
    )
    return WorkspaceFeatureSpec(
        workspace_id="riginfer_full_18fn",
        goal="Full 18-function RigInfer transformer engine (Stage 1 Q8 block + Stage 2 .rwt Q4_S64 subgroup GEMV, FP16 KV-cache GQA, and 22-node Tree-N-Gram verification).",
        generation=generation,
        rsi_target_subsystem="RigInfer",
        modules=(
            ModuleTarget(
                module_id="riginfer_stage1",
                spec=s1_spec,
                outer_oracle_fn=run_riginfer_outer_oracle,
                system_a_reference_bodies=RIGINFER_REFERENCE_BODIES,
            ),
            ModuleTarget(
                module_id="riginfer_stage2",
                spec=s2_spec,
                module_deps=("riginfer_stage1",),
                outer_oracle_fn=run_riginfer_stage2_outer_oracle,
                system_a_reference_bodies=RIGINFER_STAGE2_REFERENCE_BODIES,
            ),
        ),
    )
