"""`P1` Versioned Runtime Artifact Lifecycle & Promotion + `P3` Causal RSI Scorecard.

Closes the integration gap between "accepting a source patch" and "deploying an improved
inference engine that executes the next RSI cycle":
1. `RuntimeRegistry`: Content-addressed versioned ELF store (`revs/<rev_id>/`) with atomic
   `active`, `previous`, and `staging` symlinks plus an append-only `promotions.jsonl` audit log.
2. `RuntimePromoter`: Compiles candidate `riginfer_engine` revisions with `rigc --stack-guard`,
   enforces independent numerical + greedy-token parity, zero-regression work-order checks,
   and paired independent latency/throughput delta measurements (honestly tagging `pulse load`
   quietness), supports human-approval gating (`staging -> active`) and instant rollback.
3. `CausalRSIScorecardEntry` / `CausalRSILedger`: Tracks ChatGPT's exact `P3` causal metrics
   (distinguishing reconstruction vs supplied vs autonomous optimization, exact Frontier in/out
   tokens, cold-cache flag, independent perf delta, regression rate, human interventions).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from rigai.compiler import compile_rig, default_rigc_bin, get_rigc_git_revision
from rigai.rig_source import sha256_text
from rigai.riginfer_backend import RigInferRunResult, RigInferSession, run_riginfer_engine, sha256_file
from rigai.rwt_model import RwtmModel, qwen2_rwtm_generate_ref, write_rwtm_model


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_symlink(link_path: Path, target_rel: str) -> None:
    """Atomically create or update a symlink via temp symlink + `os.replace`."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    os.symlink(target_rel, tmp_link)
    os.replace(tmp_link, link_path)


def check_pulse_quiet() -> tuple[bool, str]:
    """Return `(is_quiet, raw_status)` via `pulse load`."""
    pulse = shutil.which("pulse")
    if pulse is None:
        return True, "pulse_not_found"
    try:
        proc = subprocess.run([pulse, "load"], capture_output=True, text=True, timeout=5.0, check=False)
        out = (proc.stdout + proc.stderr).strip()
        return out.lower().startswith("quiet"), out
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


@dataclass(frozen=True)
class RuntimeArtifact:
    rev_id: str
    binary_path: Path
    source_path: Path
    manifest_path: Path
    source_sha256: str
    binary_sha256: str
    compiler_revision: str
    label: str
    parent_rev: str | None
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rev_id": self.rev_id,
            "binary_path": str(self.binary_path),
            "source_path": str(self.source_path),
            "manifest_path": str(self.manifest_path),
            "source_sha256": self.source_sha256,
            "binary_sha256": self.binary_sha256,
            "compiler_revision": self.compiler_revision,
            "label": self.label,
            "parent_rev": self.parent_rev,
            "created_utc": self.created_utc,
        }


class RuntimeRegistry:
    """Versioned, symlink-switched store of compiled `RigInfer` engine binaries."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.revs_dir = root_dir / "revs"
        self.active_link = root_dir / "active"
        self.previous_link = root_dir / "previous"
        self.staging_link = root_dir / "staging"
        self.audit_log_path = root_dir / "promotions.jsonl"

    def _log_event(self, event: dict[str, Any]) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, separators=(",", ":")) + "\n")

    def _read_link_rev(self, link: Path) -> str | None:
        if not link.is_symlink():
            return None
        return Path(os.readlink(link)).name

    @property
    def active_rev(self) -> str | None:
        return self._read_link_rev(self.active_link)

    @property
    def previous_rev(self) -> str | None:
        return self._read_link_rev(self.previous_link)

    @property
    def staging_rev(self) -> str | None:
        return self._read_link_rev(self.staging_link)

    def active_binary(self) -> Path:
        """Return the resolved path to the currently active `riginfer_engine` ELF."""
        if not self.active_link.is_symlink():
            raise RuntimeError(f"No active RigInfer runtime in {self.root_dir}")
        bin_p = (self.active_link / "riginfer_engine").resolve()
        if not bin_p.is_file():
            raise FileNotFoundError(f"Active binary missing at {bin_p}")
        return bin_p

    def rev_binary(self, rev_id: str) -> Path:
        return (self.revs_dir / rev_id / "riginfer_engine").resolve()

    def load_manifest(self, rev_id: str) -> dict[str, Any]:
        return json.loads((self.revs_dir / rev_id / "manifest.json").read_text(encoding="utf-8"))

    def compile_revision(
        self,
        source_text: str,
        *,
        label: str,
        rigc_bin: Path | None = None,
        parent_rev: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[bool, RuntimeArtifact | None, str]:
        """Compile `source_text` into an immutable versioned artifact under `revs/<rev_id>/`."""
        rb = rigc_bin or default_rigc_bin()
        comp_rev = get_rigc_git_revision(rb)
        src_sha = sha256_text(source_text)
        rev_key = hashlib.sha256(f"{src_sha}:{comp_rev}:{label}".encode()).hexdigest()[:12]
        safe_lbl = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:24]
        rev_id = f"{safe_lbl}_{rev_key}"
        rev_dir = self.revs_dir / rev_id
        rev_dir.mkdir(parents=True, exist_ok=True)

        src_path = rev_dir / "source.rig"
        bin_path = rev_dir / "riginfer_engine"
        manifest_path = rev_dir / "manifest.json"
        src_path.write_text(source_text, encoding="utf-8")

        comp = compile_rig(rb, src_path, bin_path, stack_guard=True, timeout_s=15.0)
        if not comp.ok or not bin_path.is_file():
            return False, None, comp.stderr_raw[:400]

        bin_sha = sha256_file(bin_path)
        ts = _utc_now()
        art = RuntimeArtifact(
            rev_id=rev_id,
            binary_path=bin_path,
            source_path=src_path,
            manifest_path=manifest_path,
            source_sha256=src_sha,
            binary_sha256=bin_sha,
            compiler_revision=comp_rev,
            label=label,
            parent_rev=parent_rev,
            created_utc=ts,
        )
        manifest = {
            **art.to_dict(),
            "compile_ms": round(comp.elapsed_ms, 3),
            "elf_bytes": bin_path.stat().st_size,
            "metadata": dict(metadata or {}),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return True, art, ""

    def set_staging(self, rev_id: str, reason: str = "validated") -> None:
        if not self.rev_binary(rev_id).is_file():
            raise FileNotFoundError(f"Revision {rev_id} not found")
        _atomic_symlink(self.staging_link, f"revs/{rev_id}")
        self._log_event({"timestamp_utc": _utc_now(), "action": "stage", "rev_id": rev_id, "reason": reason})

    def activate(self, rev_id: str, *, approver: str = "auto_policy", reason: str = "gates_passed") -> None:
        """Atomically promote `rev_id` to `active`, preserving old `active` as `previous`."""
        if not self.rev_binary(rev_id).is_file():
            raise FileNotFoundError(f"Revision {rev_id} not found")
        old = self.active_rev
        if old is not None and old != rev_id:
            _atomic_symlink(self.previous_link, f"revs/{old}")
        _atomic_symlink(self.active_link, f"revs/{rev_id}")
        self._log_event(
            {
                "timestamp_utc": _utc_now(),
                "action": "promote",
                "from_rev": old,
                "to_rev": rev_id,
                "approver": approver,
                "reason": reason,
            }
        )

    def rollback(self, *, reason: str = "manual_rollback") -> str:
        """Atomically roll `active` back to `previous`."""
        prev = self.previous_rev
        if prev is None:
            raise RuntimeError("No previous revision available for rollback")
        cur = self.active_rev
        _atomic_symlink(self.active_link, f"revs/{prev}")
        if cur is not None:
            _atomic_symlink(self.previous_link, f"revs/{cur}")
        self._log_event(
            {
                "timestamp_utc": _utc_now(),
                "action": "rollback",
                "from_rev": cur,
                "to_rev": prev,
                "reason": reason,
            }
        )
        return prev


@dataclass(frozen=True)
class PromotionGateConfig:
    max_logit_abs_err: float = 1e-3
    min_speedup_x: float = 1.0  # Require >=1.0x (or e.g. 1.05x for optimization promotion)
    bench_repeats: int = 3
    require_pulse_quiet_for_perf_gate: bool = False
    require_human_approval: bool = True


@dataclass(frozen=True)
class PromotionResult:
    candidate_rev: str | None
    active_rev_before: str | None
    active_rev_after: str | None
    status: str  # "promoted" | "staged_awaiting_approval" | "rejected"
    compile_ok: bool
    parity_exact_tokens: bool
    parity_max_logit_err: float | None
    regression_count: int
    regression_total: int
    active_median_total_ms: float | None
    candidate_median_total_ms: float | None
    independent_perf_delta_x: float | None
    pulse_quiet: bool
    pulse_status: str
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuntimePromoter:
    """Enforces independent parity + zero-regression + perf gates before deploying new runtimes."""

    def __init__(
        self,
        registry: RuntimeRegistry,
        *,
        rigc_bin: Path | None = None,
        gate_config: PromotionGateConfig | None = None,
    ) -> None:
        self.registry = registry
        self.rigc_bin = rigc_bin or default_rigc_bin()
        self.gate = gate_config or PromotionGateConfig()

    def bootstrap_baseline(
        self,
        source_text: str,
        *,
        label: str = "v0_baseline",
    ) -> RuntimeArtifact:
        ok, art, err = self.registry.compile_revision(
            source_text, label=label, rigc_bin=self.rigc_bin, parent_rev=None
        )
        if not ok or art is None:
            raise RuntimeError(f"Baseline compile failed: {err}")
        self.registry.activate(art.rev_id, approver="bootstrap", reason="initial_baseline")
        return art

    def evaluate_and_stage(
        self,
        candidate_source: str,
        *,
        label: str,
        parity_model: RwtmModel,
        parity_prompt: Sequence[int],
        parity_max_new: int = 8,
        regression_check_fn: Callable[[Path], tuple[int, int]] | None = None,
        bench_model_path: Path | None = None,
        bench_prompt: Sequence[int] | None = None,
        bench_max_new: int | None = None,
        extra_args: Sequence[str] = (),
        persistent_bench: bool = False,
    ) -> PromotionResult:
        """Compile, parity-check, regression-check, benchmark, and stage/promote a candidate runtime."""
        active_before = self.registry.active_rev
        ok, art, err = self.registry.compile_revision(
            candidate_source,
            label=label,
            rigc_bin=self.rigc_bin,
            parent_rev=active_before,
        )
        pulse_ok, pulse_msg = check_pulse_quiet()
        if not ok or art is None:
            return PromotionResult(
                candidate_rev=None,
                active_rev_before=active_before,
                active_rev_after=active_before,
                status="rejected",
                compile_ok=False,
                parity_exact_tokens=False,
                parity_max_logit_err=None,
                regression_count=0,
                regression_total=0,
                active_median_total_ms=None,
                candidate_median_total_ms=None,
                independent_perf_delta_x=None,
                pulse_quiet=pulse_ok,
                pulse_status=pulse_msg,
                rejection_reason=f"compile_failed: {err[:200]}",
            )

        # 1. Independent Reference Parity Check (Python reference + active binary comparison)
        ref_toks, ref_logits = qwen2_rwtm_generate_ref(
            parity_model, parity_prompt, max_new_tokens=parity_max_new
        )
        with tempfile.TemporaryDirectory(prefix="riginfer_gate_") as tmp:
            mp = Path(tmp) / "parity_model.rwtm"
            write_rwtm_model(mp, parity_model)

            try:
                cand_parity = run_riginfer_engine(
                    art.binary_path,
                    mp,
                    parity_prompt,
                    max_new_tokens=parity_max_new,
                    dump_logits=True,
                    extra_args=extra_args,
                )
            except Exception as exc:
                return PromotionResult(
                    candidate_rev=art.rev_id,
                    active_rev_before=active_before,
                    active_rev_after=active_before,
                    status="rejected",
                    compile_ok=True,
                    parity_exact_tokens=False,
                    parity_max_logit_err=None,
                    regression_count=0,
                    regression_total=0,
                    active_median_total_ms=None,
                    candidate_median_total_ms=None,
                    independent_perf_delta_x=None,
                    pulse_quiet=pulse_ok,
                    pulse_status=pulse_msg,
                    rejection_reason=f"candidate_runtime_error: {exc}",
                )

            assert cand_parity.final_logits is not None
            max_err = max(abs(a - b) for a, b in zip(cand_parity.final_logits, ref_logits))
            tok_exact = list(cand_parity.generated_tokens) == ref_toks

            # 2. Regression Check (zero regressions allowed!)
            reg_fail = 0
            reg_tot = 0
            if regression_check_fn is not None:
                passed_n, total_n = regression_check_fn(art.binary_path)
                reg_tot = total_n
                reg_fail = max(0, total_n - passed_n)

            # 3. Paired Performance Measurement (Candidate vs Active)
            act_med_ms: float | None = None
            cand_med_ms: float | None = None
            speedup_x: float | None = None
            if active_before is not None:
                act_bin = self.registry.active_binary()
                bm_path = bench_model_path if bench_model_path is not None else mp
                bm_prompt = bench_prompt if bench_prompt is not None else parity_prompt
                bm_max_new = bench_max_new if bench_max_new is not None else parity_max_new
                act_samples: list[float] = []
                cand_samples: list[float] = []
                reps = max(1, self.gate.bench_repeats)
                if persistent_bench:
                    with RigInferSession(act_bin, bm_path, extra_args=extra_args) as sa:
                        sa.generate(bm_prompt, max_new_tokens=bm_max_new)  # warmup
                        for _ in range(reps):
                            ra = sa.generate(bm_prompt, max_new_tokens=bm_max_new)
                            act_samples.append(ra.prefill_ms + ra.decode_ms)
                    with RigInferSession(art.binary_path, bm_path, extra_args=extra_args) as sc:
                        sc.generate(bm_prompt, max_new_tokens=bm_max_new)  # warmup
                        for _ in range(reps):
                            rc = sc.generate(bm_prompt, max_new_tokens=bm_max_new)
                            cand_samples.append(rc.prefill_ms + rc.decode_ms)
                else:
                    for _ in range(reps):
                        ra = run_riginfer_engine(
                            act_bin, bm_path, bm_prompt, max_new_tokens=bm_max_new, dump_logits=False, extra_args=extra_args
                        )
                        rc = run_riginfer_engine(
                            art.binary_path, bm_path, bm_prompt, max_new_tokens=bm_max_new, dump_logits=False, extra_args=extra_args
                        )
                        act_samples.append(ra.prefill_ms + ra.decode_ms)
                        cand_samples.append(rc.prefill_ms + rc.decode_ms)
                act_med_ms = round(statistics.median(act_samples), 4)
                cand_med_ms = round(statistics.median(cand_samples), 4)
                speedup_x = round(act_med_ms / max(1e-6, cand_med_ms), 4)

        # Evaluate all gates strictly
        reasons: list[str] = []
        if not tok_exact:
            reasons.append(f"token_parity_mismatch(got={list(cand_parity.generated_tokens)},exp={ref_toks})")
        if max_err > self.gate.max_logit_abs_err:
            reasons.append(f"logit_err_exceeded({max_err:.2e}>{self.gate.max_logit_abs_err:.2e})")
        if reg_fail > 0:
            reasons.append(f"regressions_detected({reg_fail}/{reg_tot})")
        if self.gate.require_pulse_quiet_for_perf_gate and not pulse_ok:
            reasons.append(f"machine_busy_cannot_certify_perf({pulse_msg})")
        if speedup_x is not None and speedup_x < self.gate.min_speedup_x:
            reasons.append(f"perf_below_gate({speedup_x:.3f}x<{self.gate.min_speedup_x:.3f}x)")

        if reasons:
            return PromotionResult(
                candidate_rev=art.rev_id,
                active_rev_before=active_before,
                active_rev_after=active_before,
                status="rejected",
                compile_ok=True,
                parity_exact_tokens=tok_exact,
                parity_max_logit_err=round(max_err, 7),
                regression_count=reg_fail,
                regression_total=reg_tot,
                active_median_total_ms=act_med_ms,
                candidate_median_total_ms=cand_med_ms,
                independent_perf_delta_x=speedup_x,
                pulse_quiet=pulse_ok,
                pulse_status=pulse_msg,
                rejection_reason="; ".join(reasons),
            )

        # Passed all gates -> stage artifact
        self.registry.set_staging(art.rev_id, reason=f"parity_ok_speedup_{speedup_x}x")
        if self.gate.require_human_approval:
            return PromotionResult(
                candidate_rev=art.rev_id,
                active_rev_before=active_before,
                active_rev_after=active_before,
                status="staged_awaiting_approval",
                compile_ok=True,
                parity_exact_tokens=tok_exact,
                parity_max_logit_err=round(max_err, 7),
                regression_count=reg_fail,
                regression_total=reg_tot,
                active_median_total_ms=act_med_ms,
                candidate_median_total_ms=cand_med_ms,
                independent_perf_delta_x=speedup_x,
                pulse_quiet=pulse_ok,
                pulse_status=pulse_msg,
            )

        self.registry.activate(art.rev_id, approver="auto_policy", reason=f"all_gates_passed({speedup_x}x)")
        return PromotionResult(
            candidate_rev=art.rev_id,
            active_rev_before=active_before,
            active_rev_after=art.rev_id,
            status="promoted",
            compile_ok=True,
            parity_exact_tokens=tok_exact,
            parity_max_logit_err=round(max_err, 7),
            regression_count=reg_fail,
            regression_total=reg_tot,
            active_median_total_ms=act_med_ms,
            candidate_median_total_ms=cand_med_ms,
            independent_perf_delta_x=speedup_x,
            pulse_quiet=pulse_ok,
            pulse_status=pulse_msg,
        )

    def approve_and_promote(self, rev_id: str | None = None, *, approver: str = "human") -> str:
        """Human-approved promotion of a staged runtime revision into `active`."""
        target = rev_id or self.registry.staging_rev
        if target is None:
            raise RuntimeError("No staged revision available to approve")
        self.registry.activate(target, approver=approver, reason="human_approved_promotion")
        return target


# ---------------------------------------------------------------------------
# `P3` Causal RSI Scorecard Ledger (Exact Tokens, Cold-Cache, Speedup, Regressions)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CausalRSIScorecardEntry:
    cycle_id: str
    timestamp_utc: str
    task_kind: str  # "reconstruction" | "supplied_optimization" | "autonomous_optimization"
    cold_cache: bool
    target_subsystem: str
    target_function: str
    token_accounting_mode: str  # "exact_api" | "exact_bpe" | "calibrated_est"
    frontier_input_tokens: int
    frontier_output_tokens: int
    frontier_total_tokens: int
    accepted_improvement: bool
    promoted_to_active: bool
    active_engine_rev_before: str | None
    active_engine_rev_after: str | None
    independent_perf_delta_x: float | None
    pulse_quiet_verified: bool
    parity_exact_tokens: bool
    parity_max_logit_err: float | None
    regression_count: int
    regression_rate: float
    end_to_end_engineering_ms: float
    human_interventions: int
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalRSILedger:
    """Append-only JSONL ledger implementing the `P3` causal RSI scorecard."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def record(self, entry: CausalRSIScorecardEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.to_dict(), separators=(",", ":")) + "\n")

    def load_all(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
