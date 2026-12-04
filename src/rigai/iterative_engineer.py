"""v7.3 Stateful Iterative Engineering Engine for RigAI.

Shifts RigAI from stateless single-shot code generation to stateful, persistent
iterative systems engineering:
1. Persistent Candidate Lineage (`CandidateNode`, `CandidateLineage`):
   Never discards a useful intermediate implementation; retains parent links,
   exact patches, unified diffs, diagnostics, oracle parity sets, and perf profiles.
2. Strict Correctness-First Optimization + Interleaved Noise-Aware Benchmarking:
   Performance rewards strictly require 100% oracle parity, non-alpha-equivalence,
   and interleaved repeated measurements clearing noise-floor lower bounds.
   Partial correctness strictly enforces correctness retention (zero incentive to
   sacrifice previously passing cases).
3. Progressive Feedback Escalator (`L1_concise` -> `L2_slice_trace` -> `L3_diff_profile`):
   Starts concise; escalates to SSA backward slices, concrete runtime traces, and
   differential IR profiles only when a branch needs deeper debugging.
4. Adaptive Repair Budget Scheduler:
   Allocates extra attempts to branches demonstrating measurable progress and
   terminates stagnant branches to redirect compute toward better frontier nodes.
5. Compute-Efficiency Metrics & Trajectory-Level Credit Assignment:
   Tracks cumulative verified improvement per unit compute (per minute & per 10k
   tokens), repair success, correctness retention, perf improvement per iteration,
   and Frontier intervention rate — plus discounted trajectory-level credit for
   v7.3 multi-turn RLVR.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from rigai.ir_profiler import (
    IRProfile,
    format_concise_profile,
    format_differential_profile,
    profile_rig_body,
)
from rigai.repair_slice import extract_ssa_backward_slice
from rigai.rig_source import sha256_text
from rigai.rsi_ladder import _alpha_normalize_rig_body
from rigai.ssa_patch import (
    LOCALIZED_PATCH_INSTRUCTIONS,
    format_numbered_rig_body,
)

# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetCap:
    """Matched compute budget for controlled multi-arm ablations."""

    max_total_tokens: int = 8192
    max_wall_clock_s: float = 180.0
    max_iterations: int = 8
    max_stagnant_steps: int = 2
    min_speedup_x: float = 1.05
    noise_floor_x: float = 1.02


@dataclass(frozen=True)
class OracleCaseFailure:
    case_id: str
    input_desc: str = ""
    expected: Any = None
    actual: Any = None
    abs_err: float | None = None
    ratio: float | None = None


@dataclass(frozen=True)
class OracleSummary:
    compile_ok: bool
    spirv_ok: bool | None = None
    oracle_ok: bool = False
    cases_passed: int = 0
    cases_total: int = 0
    passing_case_ids: tuple[str, ...] = ()
    max_abs_err: float | None = None
    first_failure: OracleCaseFailure | None = None
    compile_error: str | None = None
    compile_error_code: str | None = None
    failing_line: int | None = None
    runtime_trace: str | None = None
    reason: str = ""

    @property
    def pass_fraction(self) -> float:
        return self.cases_passed / max(1, self.cases_total)


@dataclass(frozen=True)
class PerfSummary:
    measured: bool = False
    speedup_x: float | None = None
    speedup_ci_low: float | None = None
    speedup_iqr: float | None = None
    base_median_ms: float | None = None
    cand_median_ms: float | None = None
    pair_ratios: tuple[float, ...] = ()
    noise_verified: bool = False
    reason: str = ""


@dataclass(frozen=True)
class RetentionCheck:
    parent_passed: int
    retained_passed: int
    regressed_case_ids: tuple[str, ...]
    retention_rate: float


@dataclass
class CandidateNode:
    node_id: str
    parent_id: str | None
    branch_id: str
    depth: int
    body: str
    body_sha256: str
    alpha_sha256: str
    edit_mode: str  # "baseline" | "single_turn" | "full_rewrite" | "localized_patch" | "profile_guided_patch"
    oracle: OracleSummary
    perf: PerfSummary = field(default_factory=PerfSummary)
    ir_profile: IRProfile | None = None
    patch_text: str = ""
    unified_diff: str = ""
    lines_changed: int = 0
    lines_preserved: int = 0
    alpha_equivalent_to_parent: bool = False
    alpha_equivalent_to_root: bool = False
    retention: RetentionCheck | None = None
    measurable_progress: bool = False
    progress_reason: str = ""
    stagnant_streak: int = 0
    branch_terminated: bool = False
    feedback_level: str = "L1_concise"
    diagnostics_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    frontier_intervened: bool = False
    promoted: bool = False
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "branch_id": self.branch_id,
            "depth": self.depth,
            "body": self.body,
            "body_sha256": self.body_sha256,
            "alpha_sha256": self.alpha_sha256,
            "edit_mode": self.edit_mode,
            "oracle": asdict(self.oracle),
            "perf": asdict(self.perf),
            "ir_profile": self.ir_profile.to_dict() if self.ir_profile is not None else None,
            "patch_text": self.patch_text,
            "unified_diff": self.unified_diff,
            "lines_changed": self.lines_changed,
            "lines_preserved": self.lines_preserved,
            "alpha_equivalent_to_parent": self.alpha_equivalent_to_parent,
            "alpha_equivalent_to_root": self.alpha_equivalent_to_root,
            "retention": asdict(self.retention) if self.retention is not None else None,
            "measurable_progress": self.measurable_progress,
            "progress_reason": self.progress_reason,
            "stagnant_streak": self.stagnant_streak,
            "branch_terminated": self.branch_terminated,
            "feedback_level": self.feedback_level,
            "diagnostics_text": self.diagnostics_text,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "wall_ms": round(self.wall_ms, 2),
            "frontier_intervened": self.frontier_intervened,
            "promoted": self.promoted,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# Interleaved Noise-Aware Benchmarking (Correctness-First)
# ---------------------------------------------------------------------------


def summarize_interleaved_ratios(
    base_times_ms: Sequence[float],
    cand_times_ms: Sequence[float],
    *,
    min_speedup_x: float = 1.05,
    noise_floor_x: float = 1.02,
) -> PerfSummary:
    """Compute noise-aware speedup statistics from interleaved (base, cand) timings."""
    n = min(len(base_times_ms), len(cand_times_ms))
    if n == 0:
        return PerfSummary(measured=False, reason="no_samples")
    ratios = [
        float(b) / max(1e-6, float(c)) for b, c in zip(base_times_ms[:n], cand_times_ms[:n])
    ]
    ratios_sorted = sorted(ratios)
    med_spd = float(statistics.median(ratios_sorted))
    q1_idx = max(0, (n - 1) // 4)
    q3_idx = min(n - 1, (3 * (n - 1)) // 4)
    q1 = ratios_sorted[q1_idx]
    q3 = ratios_sorted[q3_idx]
    iqr = max(0.0, q3 - q1)
    # Conservative noise-aware lower bound: min(Q1, median - 0.75 * IQR)
    ci_low = min(q1, med_spd - 0.75 * iqr)
    noise_ok = (med_spd >= min_speedup_x) and (ci_low >= noise_floor_x)
    reason = (
        f"verified_{med_spd:.3f}x_ci{ci_low:.3f}x"
        if noise_ok
        else f"below_gate_{med_spd:.3f}x_ci{ci_low:.3f}x"
    )
    return PerfSummary(
        measured=True,
        speedup_x=round(med_spd, 4),
        speedup_ci_low=round(ci_low, 4),
        speedup_iqr=round(iqr, 4),
        base_median_ms=round(float(statistics.median(base_times_ms[:n])), 4),
        cand_median_ms=round(float(statistics.median(cand_times_ms[:n])), 4),
        pair_ratios=tuple(round(r, 4) for r in ratios),
        noise_verified=noise_ok,
        reason=reason,
    )


def benchmark_interleaved_binaries(
    base_bin: Path,
    cand_bin: Path,
    *,
    cwd: Path | None = None,
    repeats: int = 5,
    timeout_s: float = 5.0,
    min_speedup_x: float = 1.05,
    noise_floor_x: float = 1.02,
) -> PerfSummary:
    """Run alternating AB / BA interleaved benchmarks to neutralize thermal/load drift."""
    t_base: list[float] = []
    t_cand: list[float] = []
    # Warmup pair (not counted)
    for b in (base_bin, cand_bin):
        try:
            r = subprocess.run([str(b)], cwd=cwd, capture_output=True, timeout=timeout_s, check=False)
            if r.returncode != 0:
                return PerfSummary(measured=False, reason=f"warmup_rc_{r.returncode}")
        except subprocess.TimeoutExpired:
            return PerfSummary(measured=False, reason="warmup_timeout")

    for i in range(max(3, repeats)):
        order = (base_bin, cand_bin) if (i % 2 == 0) else (cand_bin, base_bin)
        pair_t: dict[Path, float] = {}
        for b in order:
            t0 = time.perf_counter()
            try:
                r = subprocess.run([str(b)], cwd=cwd, capture_output=True, timeout=timeout_s, check=False)
            except subprocess.TimeoutExpired:
                return PerfSummary(measured=False, reason="bench_timeout")
            dt = (time.perf_counter() - t0) * 1000.0
            if r.returncode != 0:
                return PerfSummary(measured=False, reason=f"bench_rc_{r.returncode}")
            pair_t[b] = dt
        t_base.append(pair_t[base_bin])
        t_cand.append(pair_t[cand_bin])

    return summarize_interleaved_ratios(
        t_base, t_cand, min_speedup_x=min_speedup_x, noise_floor_x=noise_floor_x
    )


# ---------------------------------------------------------------------------
# Correctness Retention & Measurable Progress
# ---------------------------------------------------------------------------


def evaluate_retention(parent: OracleSummary, child: OracleSummary) -> RetentionCheck:
    p_set = set(parent.passing_case_ids)
    c_set = set(child.passing_case_ids)
    if not p_set:
        return RetentionCheck(0, 0, (), 1.0)
    retained = len(p_set & c_set)
    regressed = tuple(sorted(p_set - c_set))
    return RetentionCheck(
        parent_passed=len(p_set),
        retained_passed=retained,
        regressed_case_ids=regressed,
        retention_rate=round(retained / len(p_set), 4),
    )


def evaluate_measurable_progress(
    parent: CandidateNode,
    child_oracle: OracleSummary,
    child_perf: PerfSummary,
    retention: RetentionCheck,
    *,
    alpha_eq_parent: bool,
    alpha_eq_root: bool,
) -> tuple[bool, str]:
    """Determine if a child strictly advances engineering state without sacrificing parity."""
    if alpha_eq_parent or alpha_eq_root:
        return False, "alpha_equivalent_no_progress"
    if retention.regressed_case_ids:
        return False, f"regressed_{len(retention.regressed_case_ids)}_cases"

    # 1. Compilation breakthrough
    if not parent.oracle.compile_ok and child_oracle.compile_ok:
        return True, "fixed_compilation"
    if not child_oracle.compile_ok:
        return False, "compile_failed"

    # 2. Oracle parity breakthrough
    if not parent.oracle.oracle_ok and child_oracle.oracle_ok:
        return True, "achieved_full_parity"

    # 3. Non-regressing partial correctness progress (only before parity is achieved)
    if not parent.oracle.oracle_ok and not child_oracle.oracle_ok:
        if child_oracle.cases_passed > parent.oracle.cases_passed:
            return True, f"more_cases_passed_{parent.oracle.cases_passed}->{child_oracle.cases_passed}"
        if (
            parent.oracle.max_abs_err is not None
            and child_oracle.max_abs_err is not None
            and math.isfinite(child_oracle.max_abs_err)
            and child_oracle.max_abs_err < parent.oracle.max_abs_err * 0.80
        ):
            return (
                True,
                f"error_reduced_{parent.oracle.max_abs_err:.4g}->{child_oracle.max_abs_err:.4g}",
            )
        return False, "no_correctness_gain"

    # 4. Strict correctness-first optimization progress (both parent and child pass full parity!)
    if parent.oracle.oracle_ok and child_oracle.oracle_ok:
        if not child_perf.measured or child_perf.speedup_x is None:
            return False, "perf_unmeasured"
        parent_spd = parent.perf.speedup_x if (parent.perf.measured and parent.perf.speedup_x is not None) else 1.0
        if child_perf.speedup_x >= parent_spd * 1.03:
            return True, f"speedup_gain_{parent_spd:.3f}x->{child_perf.speedup_x:.3f}x"
        return False, f"no_speedup_gain_{parent_spd:.3f}x->{child_perf.speedup_x:.3f}x"

    return False, "parity_lost"


# ---------------------------------------------------------------------------
# Progressive Feedback Escalator (L1 -> L2 -> L3)
# ---------------------------------------------------------------------------


def choose_feedback_level(node: CandidateNode) -> str:
    """Escalate diagnostic detail progressively only when simpler feedback did not suffice."""
    if node.depth == 0:
        return "L1_concise"
    if node.stagnant_streak >= 1 or node.depth >= 2:
        if node.oracle.oracle_ok or node.depth >= 3 or node.stagnant_streak >= 2:
            return "L3_diff_profile"
        return "L2_slice_trace"
    return "L2_slice_trace" if node.depth >= 1 and not node.measurable_progress else "L1_concise"


def build_progressive_feedback(
    node: CandidateNode,
    *,
    parent: CandidateNode | None = None,
    min_speedup_x: float = 1.05,
    is_gpu: bool = False,
    localized_patch: bool = False,
    profile_guided: bool = True,
) -> tuple[str, str]:
    """Build `(feedback_level, prompt_section)` progressively from L1 concise -> L2 trace -> L3 diff."""
    level = choose_feedback_level(node)
    o = node.oracle
    parts: list[str] = [f"[Engineering State: node={node.node_id}, depth={node.depth}, level={level}]"]

    # Case A: Compilation failure
    if not o.compile_ok:
        err_line = f"Compile error ({o.compile_error_code or 'rigc'}): {o.compile_error or o.reason}"
        if o.failing_line is not None:
            err_line += f" at body line L{o.failing_line}"
        parts.append(err_line)
        if level in ("L2_slice_trace", "L3_diff_profile") and o.failing_line is not None:
            sl = extract_ssa_backward_slice(node.body, o.failing_line, hops=2, max_lines=10)
            if sl:
                parts.append("SSA backward slice:\n" + sl)

    # Case B: Compiled cleanly, numerical / oracle failure
    elif not o.oracle_ok:
        stat = f"Compiled cleanly; oracle {o.cases_passed}/{o.cases_total} passed"
        if o.max_abs_err is not None:
            stat += f" (max_abs_err={o.max_abs_err:.5g})"
        if node.retention and node.retention.regressed_case_ids:
            stat += (
                f" | WARNING: regressed {len(node.retention.regressed_case_ids)} previously passing case(s): "
                f"{list(node.retention.regressed_case_ids[:4])}"
            )
        elif o.cases_passed > 0:
            stat += " | PRESERVE all currently passing cases."
        parts.append(stat)
        # Runtime failures (SIGABRT guard-byte trap, SIGSEGV, SIGFPE, timeout) carry their decoded
        # cause in `compile_error` even though compilation succeeded: always surface it.
        if o.compile_error and o.first_failure is None:
            parts.append(f"Runtime failure: {o.compile_error}")

        if o.first_failure is not None:
            ff = o.first_failure
            diag = f"First failure [{ff.case_id}]"
            if ff.input_desc:
                diag += f" ({ff.input_desc})"
            diag += f": expected={ff.expected} got={ff.actual}"
            if ff.abs_err is not None:
                diag += f" abs_err={ff.abs_err:.5g}"
            if ff.ratio is not None and math.isfinite(ff.ratio):
                diag += f" got/expected={ff.ratio:.4f}x"
            parts.append(diag)

        # Escalate to runtime trace / SSA values ONLY at L2 / L3
        if level in ("L2_slice_trace", "L3_diff_profile") and o.runtime_trace:
            parts.append("Concrete SSA execution trace:\n" + o.runtime_trace)
        if level == "L3_diff_profile" and node.unified_diff:
            parts.append("Previous edit diff (did not resolve error):\n" + node.unified_diff[:1200])

    # Case C: Complete oracle parity achieved — optimize performance!
    else:
        spd = node.perf.speedup_x if (node.perf.measured and node.perf.speedup_x is not None) else 1.0
        if profile_guided and node.ir_profile is not None:
            parts.append(
                format_concise_profile(
                    node.ir_profile,
                    speedup_x=spd,
                    min_speedup_x=min_speedup_x,
                    base_ms=node.perf.base_median_ms,
                    cand_ms=node.perf.cand_median_ms,
                    speedup_ci_low=node.perf.speedup_ci_low,
                    is_gpu=is_gpu,
                )
            )
            if (
                level == "L3_diff_profile"
                and parent is not None
                and parent.ir_profile is not None
            ):
                p_spd = parent.perf.speedup_x if (parent.perf.measured and parent.perf.speedup_x is not None) else 1.0
                parts.append(
                    format_differential_profile(
                        parent.ir_profile,
                        node.ir_profile,
                        parent_speedup_x=p_spd,
                        cand_speedup_x=spd,
                        min_speedup_x=min_speedup_x,
                        cand_body=node.body,
                    )
                )
        else:
            parts.append(
                f"Parity PASSED (100% exact), speedup={spd:.3f}x (target >= {min_speedup_x:.2f}x). "
                f"Make it faster while strictly preserving numerical parity."
            )
        if node.alpha_equivalent_to_parent or node.alpha_equivalent_to_root:
            parts.append(
                "REJECTED: previous edit was a cosmetic SSA rename (alpha-equivalent). "
                "You MUST change the computation (hoist invariants, unroll, eliminate redundant loads/ops, or vectorize)."
            )

    # Show current working implementation (numbered when localized patching is enabled)
    if localized_patch and o.compile_ok:
        parts.append("Current implementation (numbered for surgical patching):\n```rig\n" + format_numbered_rig_body(node.body) + "\n```")
        parts.append(LOCALIZED_PATCH_INSTRUCTIONS)
    else:
        parts.append("Current implementation:\n```rig\n" + node.body.strip("\n") + "\n```")
        parts.append(
            "Preserve the working portions of the implementation, fix the specific issue above, "
            "and return ONLY the complete replacement body in a ```rig block."
        )

    return level, "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Persistent Candidate Lineage & Adaptive Budget Scheduler
# ---------------------------------------------------------------------------


class CandidateLineage:
    """Persistent engineering tree tracking every candidate, patch, diagnostic, and perf measurement."""

    def __init__(
        self,
        task_id: str,
        fn_name: str,
        fn_params: Sequence[tuple[str, str]],
        baseline_body: str,
        baseline_oracle: OracleSummary,
        *,
        baseline_perf: PerfSummary | None = None,
        split: str = "unknown",
        family: str = "unknown",
        budget: BudgetCap | None = None,
    ) -> None:
        self.task_id = task_id
        self.fn_name = fn_name
        self.fn_params = tuple((p[0], p[1]) for p in fn_params)
        self.split = split
        self.family = family
        self.budget = budget or BudgetCap()
        self._start_wall = time.perf_counter()

        root_alpha = sha256_text(_alpha_normalize_rig_body(baseline_body, self.fn_params))
        root_prof = profile_rig_body(baseline_body, self.fn_params) if baseline_oracle.compile_ok else None
        root = CandidateNode(
            node_id="c0",
            parent_id=None,
            branch_id="root",
            depth=0,
            body=baseline_body.strip("\n"),
            body_sha256=sha256_text(baseline_body.strip("\n")),
            alpha_sha256=root_alpha,
            edit_mode="baseline",
            oracle=baseline_oracle,
            perf=baseline_perf or PerfSummary(measured=baseline_oracle.oracle_ok, speedup_x=1.0 if baseline_oracle.oracle_ok else None),
            ir_profile=root_prof,
        )
        self.nodes: dict[str, CandidateNode] = {"c0": root}
        self.order: list[str] = ["c0"]
        self._seen_alpha: dict[str, str] = {root_alpha: "c0"}
        self._branch_seq = 0
        self.best_parity_id: str | None = "c0" if baseline_oracle.oracle_ok else None
        self.best_correctness_id: str = "c0"
        self.promoted_node_id: str | None = None

    @property
    def root(self) -> CandidateNode:
        return self.nodes["c0"]

    @property
    def total_tokens(self) -> int:
        return sum(n.prompt_tokens + n.completion_tokens for n in self.nodes.values())

    @property
    def total_wall_s(self) -> float:
        return sum(n.wall_ms for n in self.nodes.values()) / 1000.0

    @property
    def iterations_used(self) -> int:
        return len(self.nodes) - 1

    def budget_exhausted(self) -> tuple[bool, str | None]:
        if self.iterations_used >= self.budget.max_iterations:
            return True, "max_iterations"
        if self.total_tokens >= self.budget.max_total_tokens:
            return True, "max_total_tokens"
        if self.total_wall_s >= self.budget.max_wall_clock_s:
            return True, "max_wall_clock_s"
        return False, None

    def add_candidate(
        self,
        parent_id: str,
        body: str,
        oracle: OracleSummary,
        *,
        perf: PerfSummary | None = None,
        edit_mode: str = "full_rewrite",
        patch_text: str = "",
        unified_diff: str = "",
        lines_changed: int = 0,
        lines_preserved: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        wall_ms: float = 0.0,
        feedback_level: str = "L1_concise",
        diagnostics_text: str = "",
        frontier_intervened: bool = False,
    ) -> CandidateNode:
        parent = self.nodes[parent_id]
        clean_body = body.strip("\n")
        b_sha = sha256_text(clean_body)
        a_sha = sha256_text(_alpha_normalize_rig_body(clean_body, self.fn_params))
        alpha_eq_parent = a_sha == parent.alpha_sha256
        alpha_eq_root = a_sha == self.root.alpha_sha256

        # Correctness-first enforcement: NEVER accept perf stats unless oracle_ok & non-alpha!
        effective_perf = (
            perf
            if (perf is not None and oracle.oracle_ok and not alpha_eq_parent and not alpha_eq_root)
            else PerfSummary(measured=False, reason="gated_by_correctness_first")
        )
        retention = evaluate_retention(parent.oracle, oracle)
        prog, prog_reason = evaluate_measurable_progress(
            parent,
            oracle,
            effective_perf,
            retention,
            alpha_eq_parent=alpha_eq_parent,
            alpha_eq_root=alpha_eq_root,
        )

        # Spawn branch id when branching off root or off an already-expanded parent
        if parent_id == "c0":
            self._branch_seq += 1
            branch_id = f"b{self._branch_seq}"
        else:
            branch_id = parent.branch_id

        stagnant = 0 if prog else (parent.stagnant_streak + 1)
        terminated = stagnant >= self.budget.max_stagnant_steps
        prof = profile_rig_body(clean_body, self.fn_params) if oracle.compile_ok else None
        promoted = bool(
            oracle.oracle_ok
            and not alpha_eq_root
            and effective_perf.measured
            and effective_perf.noise_verified
        )

        nid = f"c{len(self.nodes)}"
        node = CandidateNode(
            node_id=nid,
            parent_id=parent_id,
            branch_id=branch_id,
            depth=parent.depth + 1,
            body=clean_body,
            body_sha256=b_sha,
            alpha_sha256=a_sha,
            edit_mode=edit_mode,
            oracle=oracle,
            perf=effective_perf,
            ir_profile=prof,
            patch_text=patch_text,
            unified_diff=unified_diff,
            lines_changed=lines_changed,
            lines_preserved=lines_preserved,
            alpha_equivalent_to_parent=alpha_eq_parent,
            alpha_equivalent_to_root=alpha_eq_root,
            retention=retention,
            measurable_progress=prog,
            progress_reason=prog_reason,
            stagnant_streak=stagnant,
            branch_terminated=terminated,
            feedback_level=feedback_level,
            diagnostics_text=diagnostics_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_ms=wall_ms,
            frontier_intervened=frontier_intervened,
            promoted=promoted,
        )
        self.nodes[nid] = node
        self.order.append(nid)
        self._seen_alpha.setdefault(a_sha, nid)

        # Update persistent Pareto frontiers (never lose a better intermediate state!)
        self._update_frontiers(node)
        return node

    def _update_frontiers(self, node: CandidateNode) -> None:
        if node.oracle.oracle_ok and not node.alpha_equivalent_to_root:
            if self.best_parity_id is None:
                self.best_parity_id = node.node_id
            else:
                cur = self.nodes[self.best_parity_id]
                cur_spd = cur.perf.speedup_x if (cur.perf.measured and cur.perf.speedup_x is not None) else 0.0
                new_spd = node.perf.speedup_x if (node.perf.measured and node.perf.speedup_x is not None) else 0.0
                if cur.node_id == "c0" or new_spd > cur_spd:
                    self.best_parity_id = node.node_id

        cur_c = self.nodes[self.best_correctness_id]
        if self._correctness_rank(node) > self._correctness_rank(cur_c):
            self.best_correctness_id = node.node_id

        if node.promoted:
            if self.promoted_node_id is None:
                self.promoted_node_id = node.node_id
            else:
                prev_p = self.nodes[self.promoted_node_id]
                if (node.perf.speedup_x or 0.0) > (prev_p.perf.speedup_x or 0.0):
                    self.promoted_node_id = node.node_id

    @staticmethod
    def _correctness_rank(node: CandidateNode) -> tuple[int, int, int, float]:
        o = node.oracle
        err_score = (
            -float(o.max_abs_err)
            if (o.max_abs_err is not None and math.isfinite(o.max_abs_err))
            else -1e18
        )
        return (
            1 if o.oracle_ok else 0,
            1 if o.compile_ok else 0,
            o.cases_passed,
            err_score,
        )

    def _children_count(self, node_id: str) -> int:
        return sum(1 for n in self.nodes.values() if n.parent_id == node_id)

    def select_next_parent(self) -> CandidateNode:
        """Adaptive budget allocator: pick the highest-potential non-terminated node."""
        # Identify active (non-terminated) leaf/frontier nodes excluding root first
        active: list[CandidateNode] = []
        for nid in self.order:
            n = self.nodes[nid]
            if nid == "c0":
                continue
            if n.branch_terminated:
                continue
            # Prefer nodes that haven't been over-expanded (max 2 children per non-root node)
            if self._children_count(nid) >= 2:
                continue
            active.append(n)

        if not active:
            return self.root

        def priority(n: CandidateNode) -> tuple[int, float, int, float, int]:
            # Priority 1: Parity-passing non-root node (keep optimizing fastest working implementation!)
            if n.oracle.oracle_ok and not n.alpha_equivalent_to_root:
                spd = n.perf.speedup_x if (n.perf.measured and n.perf.speedup_x is not None) else 1.0
                return (3, spd, 1 if n.measurable_progress else 0, -float(n.stagnant_streak), -n.depth)
            # Priority 2: Compiling node with partial oracle progress & zero regressions
            if n.oracle.compile_ok:
                no_reg = 1 if (n.retention is None or not n.retention.regressed_case_ids) else 0
                err_bonus = (
                    max(-9.0, -math.log10(max(1e-9, float(n.oracle.max_abs_err))))
                    if (n.oracle.max_abs_err is not None and math.isfinite(n.oracle.max_abs_err))
                    else -10.0
                )
                return (
                    2,
                    float(n.oracle.cases_passed) + 0.05 * err_bonus + 0.5 * no_reg,
                    1 if n.measurable_progress else 0,
                    -float(n.stagnant_streak),
                    -n.depth,
                )
            # Priority 3: Non-compiling node (only worth 1 quick compile repair before resetting to root)
            return (1, -float(n.stagnant_streak), 0, -float(n.depth), 0)

        active.sort(key=priority, reverse=True)
        best = active[0]
        # If even the best remaining active node failed to compile AND already stagnated, restart fresh from root
        if not best.oracle.compile_ok and best.stagnant_streak >= 1:
            return self.root
        return best

    def path_to_root(self, node_id: str) -> list[CandidateNode]:
        path: list[CandidateNode] = []
        cur: str | None = node_id
        while cur is not None:
            node = self.nodes[cur]
            path.append(node)
            cur = node.parent_id
        path.reverse()
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "fn_name": self.fn_name,
            "fn_params": [list(p) for p in self.fn_params],
            "split": self.split,
            "family": self.family,
            "budget": asdict(self.budget),
            "best_parity_id": self.best_parity_id,
            "best_correctness_id": self.best_correctness_id,
            "promoted_node_id": self.promoted_node_id,
            "metrics": compute_engineering_metrics([self]).to_dict(),
            "nodes": [self.nodes[nid].to_dict() for nid in self.order],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Compute-Efficiency Metrics & Trajectory-Level Credit Assignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineeringMetrics:
    tasks_total: int
    tasks_parity_achieved: int
    tasks_promoted: int
    total_iterations: int
    total_tokens: int
    total_wall_s: float
    verified_improvements_total: int
    cumulative_verified_speedup_gain: float
    verified_improvements_per_minute: float
    verified_improvements_per_10k_tokens: float
    repair_attempts: int
    repair_successes: int
    repair_success_rate: float
    correctness_retention_rate: float
    perf_iterations: int
    perf_improvement_per_iteration: float
    localized_patch_rate: float
    avg_lines_changed: float
    frontier_interventions: int
    frontier_intervention_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_engineering_metrics(lineages: Sequence[CandidateLineage]) -> EngineeringMetrics:
    """Compute cumulative verified improvement per unit compute across one or more lineages."""
    tasks_total = len(lineages)
    tasks_parity = 0
    tasks_promoted = 0
    tot_iters = 0
    tot_tokens = 0
    tot_wall_s = 0.0

    verified_imps = 0
    cum_spd_gain = 0.0
    repair_att = 0
    repair_ok = 0
    ret_rates: list[float] = []
    perf_iters = 0
    perf_deltas: list[float] = []
    loc_patches = 0
    lines_changed_list: list[int] = []
    frontier_cnt = 0

    for lin in lineages:
        if lin.best_parity_id is not None and (
            lin.best_parity_id != "c0" or lin.root.oracle.oracle_ok
        ):
            # Count parity achieved if any non-root node achieved parity (or root already had parity and a non-root kept it)
            if any(
                n.oracle.oracle_ok and n.node_id != "c0" and not n.alpha_equivalent_to_root
                for n in lin.nodes.values()
            ):
                tasks_parity += 1
        if lin.promoted_node_id is not None:
            tasks_promoted += 1

        # Track strict frontier advances within this task
        best_spd_seen = 1.0 if lin.root.oracle.oracle_ok else 0.0
        parity_unlocked = lin.root.oracle.oracle_ok

        for nid in lin.order:
            n = lin.nodes[nid]
            if nid == "c0":
                continue
            tot_iters += 1
            tot_tokens += n.prompt_tokens + n.completion_tokens
            tot_wall_s += n.wall_ms / 1000.0
            if n.frontier_intervened:
                frontier_cnt += 1
            if n.edit_mode in ("localized_patch", "profile_guided_patch"):
                loc_patches += 1
            if n.lines_changed > 0:
                lines_changed_list.append(n.lines_changed)

            parent = lin.nodes[n.parent_id] if n.parent_id else lin.root
            if n.retention is not None and n.retention.parent_passed > 0:
                ret_rates.append(n.retention.retention_rate)

            # Repair attempts = child branching from a non-root imperfect draft (or slow baseline)
            if n.parent_id is not None and (not parent.oracle.oracle_ok or (parent.oracle.oracle_ok and not parent.promoted)):
                repair_att += 1
                if n.measurable_progress:
                    repair_ok += 1

            # Verified improvements: unlocking first parity OR strictly beating best verified speedup by >= 3%
            if n.oracle.oracle_ok and not n.alpha_equivalent_to_root:
                if not parity_unlocked:
                    parity_unlocked = True
                    verified_imps += 1
                    best_spd_seen = max(best_spd_seen, n.perf.speedup_x or 1.0)
                elif n.perf.measured and n.perf.speedup_x is not None:
                    if n.perf.speedup_x >= best_spd_seen * 1.03 and (
                        n.perf.speedup_ci_low is None or n.perf.speedup_ci_low >= 1.01
                    ):
                        verified_imps += 1
                        cum_spd_gain += n.perf.speedup_x - best_spd_seen
                        best_spd_seen = n.perf.speedup_x

            # Performance improvement per optimization iteration (parent already had full parity)
            if parent.oracle.oracle_ok:
                perf_iters += 1
                p_spd = parent.perf.speedup_x if (parent.perf.measured and parent.perf.speedup_x is not None) else 1.0
                if n.oracle.oracle_ok and not n.alpha_equivalent_to_parent and n.perf.measured and n.perf.speedup_x is not None:
                    perf_deltas.append(max(0.0, n.perf.speedup_x - p_spd))
                else:
                    perf_deltas.append(0.0)

    mins = max(1e-6, tot_wall_s / 60.0) if tot_wall_s > 0 else 1.0
    ten_k = max(1e-6, tot_tokens / 10000.0) if tot_tokens > 0 else 1.0

    return EngineeringMetrics(
        tasks_total=tasks_total,
        tasks_parity_achieved=tasks_parity,
        tasks_promoted=tasks_promoted,
        total_iterations=tot_iters,
        total_tokens=tot_tokens,
        total_wall_s=round(tot_wall_s, 2),
        verified_improvements_total=verified_imps,
        cumulative_verified_speedup_gain=round(cum_spd_gain, 4),
        verified_improvements_per_minute=round(verified_imps / mins, 4) if tot_wall_s > 0 else 0.0,
        verified_improvements_per_10k_tokens=round(verified_imps / ten_k, 4) if tot_tokens > 0 else 0.0,
        repair_attempts=repair_att,
        repair_successes=repair_ok,
        repair_success_rate=round(repair_ok / max(1, repair_att), 4),
        correctness_retention_rate=round(sum(ret_rates) / max(1, len(ret_rates)), 4) if ret_rates else 1.0,
        perf_iterations=perf_iters,
        perf_improvement_per_iteration=round(sum(perf_deltas) / max(1, len(perf_deltas)), 4),
        localized_patch_rate=round(loc_patches / max(1, tot_iters), 4),
        avg_lines_changed=round(sum(lines_changed_list) / max(1, len(lines_changed_list)), 2) if lines_changed_list else 0.0,
        frontier_interventions=frontier_cnt,
        frontier_intervention_rate=round(frontier_cnt / max(1, tot_iters), 4),
    )


@dataclass(frozen=True)
class TrajectoryStepCredit:
    node_id: str
    parent_id: str
    step_idx: int
    phi_before: float
    phi_after: float
    step_delta: float
    terminal_return_credit: float
    total_credit: float


def node_potential(node: CandidateNode, *, min_speedup_x: float = 1.05) -> float:
    """Strict correctness-first potential Phi(s) in [0.0, 1.0] for trajectory-level RLVR credit.

    Anti-reward-hacking invariants (diagnosed in v7.3-RLVR v1 step-12 eval):
    - Any non-root candidate alpha-equivalent to root OR parent gets 0.0 (previously opt-pair
      root clones returned 0.25 > partial SIMD rewrite 0.05, and partial-draft parent clones
      kept 0.20..0.45, causing Dr. GRPO to positively reinforce verbatim copying!).
    - Zero-passing compiling stubs (`cases_passed == 0`) receive 0.08 instead of 0.20 so
      trivial `ret 0` stubs do not dominate real partial attempts.
    """
    o = node.oracle
    if node.node_id != "c0" and (node.alpha_equivalent_to_root or node.alpha_equivalent_to_parent):
        return 0.0
    if not o.compile_ok:
        return 0.0
    if not o.oracle_ok:
        compile_base = 0.08 if o.cases_passed == 0 else 0.20
        base = compile_base + 0.25 * o.pass_fraction
        if node.retention and node.retention.regressed_case_ids:
            reg_frac = len(node.retention.regressed_case_ids) / max(1, node.retention.parent_passed)
            base = max(0.02, base - 0.30 * reg_frac)
        return round(base, 4)
    # Full parity achieved (strictly non-clone)!
    spd = node.perf.speedup_x if (node.perf.measured and node.perf.speedup_x is not None) else 1.0
    if spd < min_speedup_x:
        # Full parity below speedup target gets 0.65 (strong productive intermediate state!)
        return 0.65
    # Noise-verified speedup above threshold scales smoothly from 0.70 -> 1.00
    bonus = 0.30 * min(1.0, (spd - 1.0) / 0.50)
    if not node.perf.noise_verified:
        bonus *= 0.5
    return round(0.70 + bonus, 4)


def compute_trajectory_credit(
    lineage: CandidateLineage,
    leaf_id: str,
    *,
    gamma: float = 0.85,
) -> list[TrajectoryStepCredit]:
    """Compute trajectory-level discounted credit along root -> leaf for v7.3 multi-turn RLVR.

    Intermediate productive steps (e.g. achieving 0.965x full parity in turn 1 so turn 2 can
    optimize to 2.4x) receive both their potential delta AND discounted terminal credit
    `gamma^(T - t) * max(0, Phi(leaf) - Phi(root))`, while regressions or alpha-renames
    get strictly negative credit (alpha-clones subtract an explicit -0.15 penalty below
    compile failure so copying is strictly dominated by attempting a real edit).
    """
    path = lineage.path_to_root(leaf_id)
    if len(path) < 2:
        return []
    phis = [node_potential(n, min_speedup_x=lineage.budget.min_speedup_x) for n in path]
    terminal_gain = max(0.0, phis[-1] - phis[0])
    t_max = len(path) - 1
    credits: list[TrajectoryStepCredit] = []
    for t in range(1, len(path)):
        node = path[t]
        parent = path[t - 1]
        is_clone = node.alpha_equivalent_to_parent or node.alpha_equivalent_to_root
        delta = phis[t] - phis[t - 1]
        if is_clone:
            delta -= 0.15
        # Only propagate terminal credit to steps that did not regress or alpha-clone
        eligible = (
            not is_clone
            and (node.retention is None or not node.retention.regressed_case_ids)
        )
        term_credit = (gamma ** (t_max - t)) * terminal_gain if eligible else 0.0
        total = delta + term_credit
        credits.append(
            TrajectoryStepCredit(
                node_id=node.node_id,
                parent_id=parent.node_id,
                step_idx=t,
                phi_before=phis[t - 1],
                phi_after=phis[t],
                step_delta=round(delta, 4),
                terminal_return_credit=round(term_credit, 4),
                total_credit=round(total, 4),
            )
        )
    return credits


def is_step_eligible_positive(
    node: CandidateNode,
    parent: CandidateNode,
    *,
    is_opt: bool,
    leaf_succeeded: bool = False,
    min_opt_speedup_x: float = 1.02,
) -> bool:
    """Return True only when a rollout made genuine non-clone engineering progress.

    Used by multi-turn Dr. GRPO positive-advantage gating so alpha-clones, zero-case stubs,
    and cosmetic <1.02x rewrites can never receive positive policy-gradient reinforcement.
    """
    if node.node_id == "c0":
        return False
    if node.alpha_equivalent_to_parent or node.alpha_equivalent_to_root:
        return False
    if not node.oracle.compile_ok:
        return False
    regressed = bool(node.retention is not None and node.retention.regressed_case_ids)
    if node.oracle.oracle_ok:
        if not is_opt:
            return True
        if node.promoted:
            return True
        if node.perf.measured and node.perf.speedup_x is not None and node.perf.speedup_x >= min_opt_speedup_x:
            return True
        # Recovering full non-clone parity from a broken Turn-1 rewrite is genuine repair progress
        if not parent.oracle.oracle_ok:
            return True
        # Intermediate non-clone full-parity step that enabled a promoted Turn-2 leaf
        return leaf_succeeded
    if node.measurable_progress and node.oracle.cases_passed > 0 and not regressed:
        return True
    if leaf_succeeded and not regressed:
        return True
    return False


def compute_gated_turn_advantages(
    credits: Sequence[float],
    *,
    eligible_positive: Sequence[bool],
    is_alpha_clone: Sequence[bool],
    positive_gate: bool = True,
    min_span: float = 1e-4,
) -> list[float] | None:
    """Compute centered Dr. GRPO turn advantages with optional anti-reward-hacking gating.

    When `positive_gate=True`:
    - Skip the turn entirely (`return None`) if NO rollout in the group is `eligible_positive`
      (DAPO-style zero-winner dynamic filtering).
    - Clamp `adv <= 0.0` for any alpha-clone or non-eligible rollout so it can NEVER be
      positively reinforced even when sibling rollouts crashed worse.
    """
    n = len(credits)
    if n < 2 or (max(credits) - min(credits) < min_span):
        return None
    if positive_gate and not any(eligible_positive):
        return None
    mean_c = sum(credits) / n
    advs: list[float] = []
    for c, elig, clone in zip(credits, eligible_positive, is_alpha_clone):
        a = c - mean_c
        if positive_gate and (clone or not elig):
            a = min(0.0, a)
        advs.append(a)
    if all(abs(a) < min_span for a in advs):
        return None
    return advs


# ---------------------------------------------------------------------------
# Authentic Trajectory Exporter (Strict Eval-Leakage Isolation)
# ---------------------------------------------------------------------------


def export_authentic_trajectories(
    lineages: Sequence[CandidateLineage],
    out_jsonl: Path,
    *,
    allow_eval_audit: bool = False,
) -> int:
    """Export authentic Nano multi-turn repair/optimization trajectories for v7.3 training.

    STRICT ISOLATION: Refuses any `split == "val"` or `riginfer_*` task unless
    `allow_eval_audit=True` (in which case records are tagged `eval_contaminated_do_not_train=True`).
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for lin in lineages:
            is_eval = (lin.split == "val") or lin.fn_name.startswith("riginfer_")
            if is_eval and not allow_eval_audit:
                raise ValueError(
                    f"EVAL LEAKAGE BLOCKED: refusing to export eval/val lineage {lin.task_id} ({lin.fn_name}, split={lin.split})"
                )
            # Find all terminal leaves with positive progress or successful repairs
            parent_ids = {n.parent_id for n in lin.nodes.values() if n.parent_id is not None}
            leaves = [nid for nid in lin.order if nid != "c0" and nid not in parent_ids]
            for lid in leaves:
                path = lin.path_to_root(lid)
                credits = compute_trajectory_credit(lin, lid)
                if not credits:
                    continue
                rec = {
                    "schema": "v73_authentic_trajectory_v1",
                    "task_id": lin.task_id,
                    "fn_name": lin.fn_name,
                    "family": lin.family,
                    "split": lin.split,
                    "eval_contaminated_do_not_train": is_eval,
                    "leaf_id": lid,
                    "promoted": lin.nodes[lid].promoted,
                    "leaf_oracle_ok": lin.nodes[lid].oracle.oracle_ok,
                    "leaf_speedup_x": lin.nodes[lid].perf.speedup_x,
                    "steps": [
                        {
                            "node": path[i].to_dict(),
                            "credit": asdict(credits[i - 1]),
                        }
                        for i in range(1, len(path))
                    ],
                }
                fh.write(json.dumps(rec) + "\n")
                written += 1
    return written
