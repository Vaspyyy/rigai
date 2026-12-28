"""Progressive, isolated optimization challenges for the RigInfer runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import math
import os
import re
import subprocess
import tempfile
import time

from rigai.compiler import compile_rig, default_rigc_bin, get_rigc_git_revision
from rigai.constrained_decode import ConstrainedMode
from rigai.harness import HarnessConfig, run_work_order
from rigai.oracles import run_oracle
from rigai.oracles_v3 import make_kernel_oracle, register_oracle_v3
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
    WorkerCandidate,
    WorkerContext,
)
from rigai.rig_solver import RigSolverConfig
from rigai.rig_source import parse_functions, replace_function_body, sha256_text
from rigai.riginfer_backend import (
    RIGINFER_ENGINE_FIXTURE,
    build_v3_gpu_source,
    run_riginfer_engine,
)
from rigai.riginfer_stage2 import RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY, validate_rig_spirv
from rigai.rsi_promote import (
    PromotionGateConfig,
    RuntimePromoter,
    RuntimeRegistry,
    check_pulse_quiet,
)
from rigai.rwt_model import (
    build_synthetic_qwen2_rwtm,
    qwen2_rwtm_generate_ref,
    write_rwtm_model,
)
from rigai.workers import WorkerBackend

Q4 = "riginfer_rwt_q4_gemv_row"
RMS = "riginfer_rmsnorm_f32"
PROMPT = (5, 17, 3, 42, 9, 11)
_WAVE2_RIGC = Path(
    "/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc"
)
# Respect an explicit compiler selection. Preserve the historic default where available.
DEFAULT_RIGC = (
    default_rigc_bin() if os.environ.get("RIGC_BIN") or not _WAVE2_RIGC.is_file() else _WAVE2_RIGC
)

# Decode each indexed nibble independently, walking from the low end of its
# packed word. Preserve the production eight-term FMA grouping exactly.
NAIVE = """entry:
  %empty: bool = le.i64 %k, 0:i64
  br %empty, zero, element(0:i64, 0.0:f32, 0.0:f32)
zero:
  ret 0.0:f32
element(%i: i64, %acc: f32, %partial: f32):
  %wi: i64 = div.i64 %i, 8:i64
  %wo: i64 = mul.i64 %wi, 4:i64
  %wp: ptr = ptradd.ptr %w_q4, %wo
  %word: i64 = load32.i64 %wp
  %bi: i64 = div.i64 %i, 64:i64
  %so: i64 = mul.i64 %bi, 2:i64
  %sp: ptr = ptradd.ptr %scales_f16, %so
  %scale: f32 = load16.f32 %sp
  %lane: i64 = rem.i64 %i, 8:i64
  br seek(%lane, %word)
seek(%left: i64, %bits: i64):
  %ready: bool = eq.i64 %left, 0:i64
  br %ready, decode, shift
shift:
  %next: i64 = shr.i64 %bits, 4:i64
  %less: i64 = sub.i64 %left, 1:i64
  br seek(%less, %next)
decode:
  %nib: i64 = and.i64 %bits, 15:i64
  %q: i64 = sub.i64 %nib, 8:i64
  %qf: f32 = sitofp.f32 %q
  %xo: i64 = mul.i64 %i, 4:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %v: f32 = load.f32 %xp
  %dot: f32 = fma.f32 %qf, %v, %partial
  %j: i64 = add.i64 %i, 1:i64
  %endword: bool = eq.i64 %lane, 7:i64
  br %endword, finish, element(%j, %acc, %dot)
finish:
  %sum: f32 = fma.f32 %dot, %scale, %acc
  %more: bool = lt.i64 %j, %k
  br %more, element(%j, %sum, 0.0:f32), done
done:
  ret %sum"""

SIMD_APPLY = """  %iv8: f32x8 = splat.f32x8 %inv
  br check8(0:i64)
check8(%idx: i64):
  %after: i64 = add.i64 %idx, 8:i64
  %wide: bool = le.i64 %after, %n
  br %wide, apply8, tail
apply8:
  %off8: i64 = shl.i64 %idx, 2:i64
  %px8: ptr = ptradd.ptr %x, %off8
  %pw8: ptr = ptradd.ptr %weight, %off8
  %pd8: ptr = ptradd.ptr %dst, %off8
  %x8: f32x8 = loadu.f32x8 %px8
  %w8: f32x8 = loadu.f32x8 %pw8
  %scaled: f32x8 = mul.f32x8 %x8, %iv8
  %out8: f32x8 = mul.f32x8 %scaled, %w8
  storeu.f32x8 %pd8, %out8
  br check8(%after)
tail:
  %tailmore: bool = lt.i64 %idx, %n
  br %tailmore, apply_loop(%idx, %inv), done"""


@dataclass(frozen=True)
class RSILadderRung:
    number: int
    rung_id: str
    baseline_source: str
    function: str
    contract: str
    oracle: str
    min_speedup_x: float
    reference_optimized_body: str | None = None

    @property
    def gpu(self):
        return self.number >= 4

    def oracle_source(self, function_text: str) -> str:
        # cpu_dispatch lowers the GPU exp.f32 intrinsic to std/math's exp_f32.
        imports = 'import "std/math.rig"\n' if self.gpu else ""
        return imports + function_text + "\n"

    def work_order(self, directory: Path, compiler_revision: str) -> WorkOrder:
        # The oracle imports only the target function. Importing the complete
        # executable would also import its main into the oracle driver.
        fn = parse_functions(self.baseline_source)[self.function]
        path = directory / (self.rung_id + ".rig")
        source = self.oracle_source(fn.full_text)
        path.write_text(source)
        return WorkOrder(
            self.rung_id,
            SourceIdentity(
                "ladder-v1",
                compiler_revision,
                str(path),
                self.function,
                sha256_text(source),
            ),
            ScopeSpec(fn.name, fn.params, fn.ret, fn.effects, is_kernel=fn.is_kernel),
            self.contract,
            AcceptanceSpec(
                self.oracle, f"Qwen2 parity and {self.min_speedup_x}x speedup"
            ),
            BudgetSpec(4, 600),
        )


def _register_gpu_oracles():
    # More than one workgroup of elements exercises the RMSNorm stride,
    # subgroup reduction, and the final partially populated SwiGLU group.
    n = 320
    x = [(i % 19 - 9) / 8 for i in range(n)]
    weight = [(i % 13 - 6) / 4 for i in range(n)]
    inv = 1 / math.sqrt(sum(v * v for v in x) / n + 1e-5)
    register_oracle_v3(
        "ladder-cpu-k-rmsnorm",
        make_kernel_oracle(
            "ladder-cpu-k-rmsnorm",
            "k_rmsnorm",
            "f32",
            n,
            8,
            [
                ("out_buf", None),
                ("in_f32", x),
                ("in_f32", weight),
                ("i64", n),
                ("f32", 1e-5),
            ],
            (1, 1, 1),
            [v * inv * w for v, w in zip(x, weight)],
        ),
    )
    register_oracle_v3(
        "ladder-cpu-k-swiglu",
        make_kernel_oracle(
            "ladder-cpu-k-swiglu",
            "k_swiglu",
            "f32",
            n,
            8,
            [("out_buf", None), ("in_f32", weight), ("i64", n)],
            (2, 1, 1),
            [w * v / (1 + math.exp(-v)) for v, w in zip(x, weight)],
            init_out=x,
        ),
    )


_register_gpu_oracles()


# Peel two sum terms per iteration and hand the final term to the original
# loop. Inputs with an even length finish directly at finish_inv.
RMS_PAIR = """pair_check(%p: i64, %ps: f32):
  %p1: i64 = add.i64 %p, 1:i64
  %two: bool = lt.i64 %p1, %n
  br %two, pair_sum, sum_loop(%p, %ps)
pair_sum:
  %po: i64 = shl.i64 %p, 2:i64
  %pp: ptr = ptradd.ptr %x, %po
  %pp1: ptr = ptradd.ptr %pp, 4:i64
  %v0: f32 = load.f32 %pp
  %v1: f32 = load.f32 %pp1
  %s0: f32 = fma.f32 %v0, %v0, %ps
  %s1: f32 = fma.f32 %v1, %v1, %s0
  %p2: i64 = add.i64 %p1, 1:i64
  %again: bool = lt.i64 %p2, %n
  br %again, pair_check(%p2, %s1), finish_inv(%s1)
"""


def build_rsi_ladder_rungs() -> tuple[RSILadderRung, ...]:
    cpu = RIGINFER_ENGINE_FIXTURE.read_text()
    gpu = build_v3_gpu_source()
    funcs = parse_functions(cpu)
    rms = funcs[RMS].body.replace("  br apply_loop(0:i64, %inv)", SIMD_APPLY)
    simd, _ = replace_function_body(cpu, RMS, rms)
    naive, _ = replace_function_body(cpu, Q4, NAIVE)
    q4 = "riginfer-rwt-q4-gemv-row"
    return (
        RSILadderRung(
            1,
            "rung1_cpu_q4_gemv_naive",
            naive,
            Q4,
            "Hoist repeated addressing and scale loads. Preserve the eight-term Q4_S64 dot products.",
            q4,
            1.15,
            funcs[Q4].body,
        ),
        RSILadderRung(
            2,
            "rung2_cpu_q4_gemv_scalar",
            cpu,
            Q4,
            "Vectorize Q4_S64 with AVX2 f32x8/i32x8. k is a multiple of 64. Preserve zero for nonpositive k.",
            q4,
            1.05,
            RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY,
        ),
        RSILadderRung(
            3,
            "rung3_cpu_rmsnorm_simd_unroll",
            simd,
            RMS,
            "Unroll RMSNorm by 2x or 4x with independent FMA accumulators. Preserve scalar tails and nonpositive n.",
            "riginfer-rmsnorm-f32",
            1.05,
            rms.replace("done, sum_loop(0:i64", "done, pair_check(0:i64").replace(
                "sum_loop(%i: i64", RMS_PAIR + "sum_loop(%i: i64"
            ),
        ),
        RSILadderRung(
            4,
            "rung4_gpu_k_rmsnorm_f32x4",
            gpu,
            "k_rmsnorm",
            "Use f32x4 loads/stores and dot4.f32 with subgroup/LDS reduction. Preserve the workgroup and Qwen2 parity.",
            "ladder-cpu-k-rmsnorm",
            1.03,
        ),
        RSILadderRung(
            5,
            "rung5_gpu_k_swiglu_f32x4",
            gpu,
            "k_swiglu",
            "Optimize SwiGLU with f32x4 memory operations and fast SiLU while preserving Qwen2 parity.",
            "ladder-cpu-k-swiglu",
            1.03,
        ),
    )


def _check_quiet(wait_s: float = 0.0):
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        quiet, status = check_pulse_quiet()
        if quiet and status != "pulse_not_found":
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Cannot certify a performance run: {status}")
        time.sleep(1.5)


class _SuppliedCandidate:
    def __init__(self, candidate):
        self.candidate = candidate

    def propose(self, context):
        return self.candidate


_SSA_IDENT_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")
_BLK_HDR_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\s*(?:\([^)]*\))?\s*:.*)$")
_BR_LINE_RE = re.compile(r"^(\s*(?:br(?:\.prob\s+\S+)?)\s+)(.+)$")


def _alpha_normalize_rig_body(
    body: str, fn_params: tuple[tuple[str, str], ...] = ()
) -> str:
    """Canonicalize SSA variable names and block labels to reject cosmetic alpha-renames."""
    lines = [ln.rstrip() for ln in (body or "").splitlines() if ln.strip()]
    # Pass 1: collect all block labels defined at col-0
    blk_map: dict[str, str] = {}
    for ln in lines:
        if not ln.startswith(" "):
            m = _BLK_HDR_RE.match(ln)
            if m and m.group(1) not in blk_map:
                blk_map[m.group(1)] = f"b{len(blk_map)}"

    # Pass 2: pre-bind immutable function parameters, then renumber local SSA names in order
    var_map: dict[str, str] = {p[0]: f"%p{idx}" for idx, p in enumerate(fn_params)}

    def _ren_var(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok not in var_map:
            var_map[tok] = f"%v{len(var_map)}"
        return var_map[tok]

    blk_re = (
        re.compile(r"\b(" + "|".join(sorted(map(re.escape, blk_map), key=len, reverse=True)) + r")\b")
        if blk_map
        else None
    )
    out: list[str] = []
    for ln in lines:
        if not ln.startswith(" "):
            m = _BLK_HDR_RE.match(ln)
            if m:
                ln = blk_map[m.group(1)] + m.group(2)
        elif blk_re is not None:
            bm = _BR_LINE_RE.match(ln)
            if bm:
                ln = bm.group(1) + blk_re.sub(lambda mm: blk_map[mm.group(1)], bm.group(2))
        ln = _SSA_IDENT_RE.sub(_ren_var, ln)
        out.append(" ".join(ln.split()))
    return "\n".join(out)


def _strip_unclosed_fence(body: str) -> tuple[str, bool]:
    """Strip markdown code fences from a candidate body; return (clean, was_unclosed)."""
    s = (body or "").strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1 :]
        else:
            return "", True
        if s.rstrip().endswith("```"):
            return s.rstrip()[:-3].strip(), False
        return s.strip(), True
    return s, False


_FEEDBACK_PRIORITY = {
    "oracle_mismatch": 4,
    "runtime_error": 3,
    "compile_error": 2,
    "scope_error": 1,
}


_NUM_TOKEN_PAT = r"[-+]?(?:nan|inf|infinity|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)"
_EXP_GOT_RE = re.compile(
    rf"expected\s+({_NUM_TOKEN_PAT})\s*,\s*got\s+({_NUM_TOKEN_PAT})", re.IGNORECASE
)
_GOT_EXP_RE = re.compile(
    rf"got\s+({_NUM_TOKEN_PAT})\s*,\s*expected\s+({_NUM_TOKEN_PAT})", re.IGNORECASE
)


def _sanitize_json(obj: object) -> object:
    """Convert non-finite floats into JSON-safe strings for strict `allow_nan=False` output."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _to_float_or_none(val: object) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _feedback_numeric_pair(fb: RepairFeedback) -> tuple[float | None, float | None]:
    exp = _to_float_or_none(fb.expected)
    act = _to_float_or_none(fb.actual)
    if exp is not None and act is not None:
        return exp, act
    summary = fb.summary or ""
    m = _EXP_GOT_RE.search(summary)
    if m:
        return _to_float_or_none(m.group(1)), _to_float_or_none(m.group(2))
    m = _GOT_EXP_RE.search(summary)
    if m:
        return _to_float_or_none(m.group(2)), _to_float_or_none(m.group(1))
    return exp, act


def _feedback_abs_err(fb: RepairFeedback) -> float | None:
    exp, act = _feedback_numeric_pair(fb)
    if exp is not None and act is not None and math.isfinite(exp) and math.isfinite(act):
        return abs(act - exp)
    return None


def _pick_better_feedback(
    current: RepairFeedback | None,
    candidate: RepairFeedback,
    *,
    is_truncated: bool = False,
) -> RepairFeedback:
    cand_score = 0 if is_truncated else _FEEDBACK_PRIORITY.get(candidate.kind, 1)
    if current is None:
        return candidate
    curr_trunc = "truncated before closing" in (current.summary or "")
    curr_score = 0 if curr_trunc else _FEEDBACK_PRIORITY.get(current.kind, 1)
    if cand_score != curr_score:
        return candidate if cand_score > curr_score else current
    if candidate.kind == "oracle_mismatch" and current.kind == "oracle_mismatch":
        cand_err = _feedback_abs_err(candidate)
        curr_err = _feedback_abs_err(current)
        if cand_err is not None and curr_err is None:
            return candidate
        if cand_err is None and curr_err is not None:
            return current
        if cand_err is not None and curr_err is not None:
            return candidate if cand_err < curr_err else current
    return candidate


class RSILadderRunner:
    def __init__(
        self,
        rigc_bin: Path = DEFAULT_RIGC,
        *,
        require_pulse_quiet_for_perf_gate=True,
        samples=1,
        temperature=0.65,
        constrained_mode: ConstrainedMode = "opcode_type_ssa",
        solver: RigSolverConfig | None = None,
        rigvk_bin: Path | None = None,
        gpu_bench_model: Path | None = None,
        max_attempts: int | None = None,
        wall_clock_s: int | None = None,
        stateful_v73: bool = False,
        localized_patch: bool = False,
    ):
        if samples < 1:
            raise ValueError("samples must be positive")
        self.rigc = rigc_bin
        self.require_quiet = require_pulse_quiet_for_perf_gate
        self.samples = samples
        self.temperature = temperature
        self.constrained_mode = constrained_mode
        self.solver = solver
        self.rigvk = rigvk_bin
        self.gpu_bench_model = gpu_bench_model
        self.max_attempts = max_attempts
        self.wall_clock_s = wall_clock_s
        self.stateful_v73 = bool(stateful_v73)
        self.localized_patch = bool(localized_patch)

    def _validate(self, rung, source, directory, model, expected, *, execute):
        path = directory / "engine.rig"
        binary = directory / "engine"
        path.write_text(source)
        comp = compile_rig(self.rigc, path, binary, stack_guard=True)
        result = dict(
            compile_ok=comp.ok,
            spirv_ok=None,
            oracle_ok=None,
            parity=None,
            error=None if comp.ok else comp.stderr_raw or "Native compilation failed",
        )
        if not comp.ok:
            return result
        if rung.gpu:
            spv = validate_rig_spirv(source, rigc_bin=self.rigc)
            result["spirv_ok"] = spv.spirv_val_available and spv.spirv_val_ok
            if not result["spirv_ok"]:
                result["error"] = spv.error or "spirv-val unavailable"
                return result
        target = directory / "kernel.rig"
        target.write_text(
            rung.oracle_source(parse_functions(source)[rung.function].full_text)
        )
        oracle = run_oracle(rung.oracle, self.rigc, target, target.name)
        result["oracle_ok"] = oracle.passed
        result["oracle_cases"] = oracle.cases_checked
        if not oracle.passed:
            result["error"] = oracle.summary
            return result
        if execute:
            if rung.gpu:
                _check_quiet(wait_s=15.0)
            try:
                run = run_riginfer_engine(
                    binary,
                    model,
                    PROMPT,
                    max_new_tokens=4,
                    dump_logits=True,
                    extra_args=(str(self.rigvk),) if rung.gpu else (),
                )
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                result["error"] = str(exc)
                return result
            toks, logits = expected
            errors = [abs(a - b) for a, b in zip(run.final_logits, logits, strict=True)]
            finite = all(map(math.isfinite, errors))
            exact = tuple(toks) == run.generated_tokens
            result["parity"] = dict(
                exact_tokens=exact, max_logit_err=max(errors) if finite else None
            )
            if not exact or not finite or max(errors) >= 1e-3:
                result["error"] = "Qwen2 parity failed"
        return result

    def _promote(self, rung, source, directory, model, model_path):
        extra_args = (str(self.rigvk),) if rung.gpu else ()
        regression_prompt = (11, 42, 17)
        tokens, logits = qwen2_rwtm_generate_ref(
            model, regression_prompt, max_new_tokens=2
        )

        def regression_check(binary):
            run = run_riginfer_engine(
                binary,
                model_path,
                regression_prompt,
                max_new_tokens=2,
                dump_logits=True,
                extra_args=extra_args,
            )
            passed = run.generated_tokens == tuple(tokens) and all(
                abs(x - y) < 1e-3 for x, y in zip(run.final_logits, logits, strict=True)
            )
            return int(passed), 1

        if self.require_quiet or rung.gpu:
            _check_quiet(wait_s=15.0)
        promoter = RuntimePromoter(
            RuntimeRegistry(directory / "registry"),
            rigc_bin=self.rigc,
            gate_config=PromotionGateConfig(
                min_speedup_x=rung.min_speedup_x,
                require_pulse_quiet_for_perf_gate=self.require_quiet,
                require_human_approval=False,
            ),
        )
        promoter.bootstrap_baseline(rung.baseline_source)
        return promoter.evaluate_and_stage(
            source,
            label=rung.rung_id,
            parity_model=model,
            parity_prompt=PROMPT,
            parity_max_new=4,
            regression_check_fn=regression_check,
            bench_model_path=self.gpu_bench_model if rung.gpu else None,
            persistent_bench=rung.gpu,
            bench_prompt=PROMPT * 4,
            bench_max_new=16,
            extra_args=extra_args,
        )

    def _run_rung(self, rung, directory, worker, controls, correctness_only):
        order = rung.work_order(directory, get_rigc_git_revision(self.rigc))
        model = build_synthetic_qwen2_rwtm(hidden_size=128, inter_size=256, n_layers=1)
        mp = directory / "model.rwtm"
        write_rwtm_model(mp, model)
        execute = not rung.gpu or not controls
        if rung.gpu and execute and self.rigvk is None:
            raise ValueError("Live GPU promotion requires an explicit rigvk_bin")
        expected = (
            qwen2_rwtm_generate_ref(model, PROMPT, max_new_tokens=4)
            if execute
            else None
        )

        def validate(source):
            return self._validate(
                rung, source, directory, mp, expected, execute=execute
            )

        if rung.gpu and execute and worker is not None and hasattr(worker, "close"):
            worker.close()
        baseline = validate(rung.baseline_source)
        row = dict(
            rung_id=rung.rung_id,
            source_sha256=sha256_text(rung.baseline_source),
            min_speedup_x=rung.min_speedup_x,
            baseline=baseline,
            attempts=[],
            promotion=None,
            speedup_x=None,
            status="failed",
        )
        if baseline["error"]:
            return row
        if controls and rung.reference_optimized_body is None:
            row["status"] = (
                "cpu_dispatch_control_passed" if rung.gpu else "control_passed"
            )
            return row
        budget_s = self.wall_clock_s if self.wall_clock_s is not None else order.budget.wall_clock_s
        max_att = self.max_attempts if self.max_attempts is not None else order.budget.max_attempts
        deadline = time.monotonic() + budget_s

        fn = parse_functions(rung.baseline_source)[rung.function]
        lineage = None
        active_parent = None
        if self.stateful_v73 and not controls:
            from rigai.iterative_engineer import (
                BudgetCap,
                CandidateLineage,
                OracleCaseFailure,
                OracleSummary,
                PerfSummary,
                build_progressive_feedback,
                compute_engineering_metrics,
            )
            from rigai.ssa_patch import apply_localized_patch

            lineage = CandidateLineage(
                task_id=rung.rung_id,
                fn_name=rung.function,
                fn_params=fn.params,
                baseline_body=fn.body,
                baseline_oracle=OracleSummary(
                    compile_ok=bool(baseline.get("compile_ok")),
                    spirv_ok=baseline.get("spirv_ok"),
                    oracle_ok=not baseline.get("error"),
                    cases_passed=1 if not baseline.get("error") else 0,
                    cases_total=1,
                    passing_case_ids=("full_engine_parity",) if not baseline.get("error") else (),
                ),
                baseline_perf=PerfSummary(measured=True, speedup_x=1.0),
                split="val",
                family=rung.rung_id,
                budget=BudgetCap(
                    max_wall_clock_s=float(budget_s),
                    max_iterations=max_att * self.samples,
                    min_speedup_x=rung.min_speedup_x,
                ),
            )
            active_parent = lineage.root

        feedback = None
        seen_rejected_norms: dict[str, float | None] = {}
        for attempt in range(1, (1 if controls else max_att) + 1):
            if time.monotonic() >= deadline:
                row["error"] = "Work order time budget exhausted"
                break
            cur_fn_text = fn.full_text
            use_patch_turn = False
            if lineage is not None and active_parent is not None and active_parent.node_id != "c0":
                use_patch_turn = bool(self.localized_patch and active_parent.oracle.compile_ok)
                cur_fn_text = f"{fn.header} {{\n{active_parent.body}\n}}"
                gp = lineage.nodes[active_parent.parent_id] if active_parent.parent_id else None
                fb_lvl, diag_txt = build_progressive_feedback(
                    active_parent,
                    parent=gp,
                    min_speedup_x=rung.min_speedup_x,
                    is_gpu=rung.gpu,
                    localized_patch=use_patch_turn,
                    profile_guided=True,
                )
                feedback = RepairFeedback(
                    "oracle_mismatch" if active_parent.oracle.compile_ok else "compile_error",
                    f"[{fb_lvl}] Branching from working parent {active_parent.node_id} "
                    f"(do NOT repeat this body unchanged — fix the failing calculation):\n{diag_txt}",
                    failed_body=None,
                )
            ctx = WorkerContext(
                order, fn.header, cur_fn_text, (), (), attempt, feedback
            )
            turn_mode: ConstrainedMode = "none" if use_patch_turn else self.constrained_mode
            if controls:
                candidates = [WorkerCandidate("patch", rung.reference_optimized_body)]
            else:
                if attempt == 1 and (self.require_quiet or rung.gpu):
                    _check_quiet(wait_s=15.0)
                print(
                    f"[RSI Ladder Rung {rung.number}/5: {rung.rung_id}] attempt {attempt}/{max_att} "
                    f"(samples={self.samples}, mode={turn_mode}{', rigpatch' if use_patch_turn else ''}) ...",
                    flush=True,
                )
                batch = getattr(worker, "propose_batch", None)
                candidates = (
                    batch(
                        ctx,
                        self.samples,
                        temperature=self.temperature,
                        base_seed=100 + (attempt - 1) * self.samples,
                        include_greedy_first=self.samples > 1,
                        constrained_mode=turn_mode,
                    )
                    if batch
                    else [worker.propose(ctx)]
                )
            best_batch_fb: RepairFeedback | None = None
            for cand_idx, candidate in enumerate(candidates, 1):
                if candidate.kind == "clarify":
                    question = (
                        candidate.question
                        or candidate.reason
                        or "Worker requested clarification"
                    )
                    row["attempts"].append({"clarification": question})
                    if len(candidates) == 1:
                        return row
                    best_batch_fb = _pick_better_feedback(
                        best_batch_fb, RepairFeedback("scope_error", question)
                    )
                    continue
                body = candidate.body
                record = dict(validation=None, feedback=None)
                row["attempts"].append(record)
                if not controls:
                    if use_patch_turn and active_parent is not None:
                        raw_reply = candidate.raw_text or body or ""
                        pa_rep = apply_localized_patch(active_parent.body, raw_reply, fn_params=fn.params)
                        record["edit_mode"] = pa_rep.edit_mode
                        record["lines_changed"] = pa_rep.lines_changed
                        if not pa_rep.ok or not pa_rep.patched_body:
                            perr = pa_rep.error or "empty rigpatch"
                            pfb = RepairFeedback("scope_error", f"Patch apply error: {perr}")
                            record["feedback"] = asdict(pfb)
                            best_batch_fb = _pick_better_feedback(best_batch_fb, pfb)
                            print(f"  [cand {cand_idx}/{len(candidates)}] patch_error: {perr}", flush=True)
                            continue
                        body = pa_rep.patched_body
                    clean_body, was_unclosed = _strip_unclosed_fence(body or "")
                    if was_unclosed:
                        record["truncated"] = True
                        record["truncated_chars"] = len(clean_body)
                        trunc_fb = RepairFeedback(
                            "scope_error",
                            "Candidate output was truncated before closing ``` fence "
                            "(hit max_new_tokens). Keep the loop compact without excessive manual unrolling.",
                        )
                        record["feedback"] = asdict(trunc_fb)
                        best_batch_fb = _pick_better_feedback(
                            best_batch_fb, trunc_fb, is_truncated=True
                        )
                        print(
                            f"  [cand {cand_idx}/{len(candidates)}] truncated ({len(clean_body)} chars)",
                            flush=True,
                        )
                        continue
                    candidate = replace(candidate, body=clean_body)
                    body = clean_body
                    single = replace(
                        order, budget=replace(order.budget, max_attempts=1)
                    )
                    checked = run_work_order(
                        single,
                        _SuppliedCandidate(candidate),
                        config=HarnessConfig(
                            self.rigc, rig_solver=self.solver, enable_rig_trace=True
                        ),
                    )
                    if checked.status != Status.PASSED:
                        cand_fb = (
                            checked.attempts[-1].feedback if checked.attempts else None
                        ) or RepairFeedback(
                            "scope_error", checked.error_detail or checked.status.value
                        )
                        record["feedback"] = asdict(cand_fb)
                        best_batch_fb = _pick_better_feedback(best_batch_fb, cand_fb)
                        if lineage is not None and active_parent is not None:
                            pa_d = apply_localized_patch(active_parent.body, f"```rig\n{body}\n```", fn_params=fn.params)
                            c_ok = cand_fb.kind not in ("compile_error", "scope_error")
                            exp_v, act_v = _feedback_numeric_pair(cand_fb)
                            err_v = (
                                abs(act_v - exp_v)
                                if (exp_v is not None and act_v is not None and math.isfinite(exp_v) and math.isfinite(act_v))
                                else None
                            )
                            ratio_v = (
                                (act_v / exp_v)
                                if (err_v is not None and exp_v is not None and abs(exp_v) > 1e-12)
                                else None
                            )
                            first_fail = (
                                OracleCaseFailure(
                                    case_id="case_0",
                                    input_desc=(
                                        json.dumps(_sanitize_json(cand_fb.failing_input))
                                        if cand_fb.failing_input
                                        else (cand_fb.summary or "")[:180]
                                    ),
                                    expected=_sanitize_json(cand_fb.expected if cand_fb.expected is not None else exp_v),
                                    actual=_sanitize_json(cand_fb.actual if cand_fb.actual is not None else act_v),
                                    abs_err=err_v,
                                    ratio=ratio_v,
                                )
                                if c_ok
                                else None
                            )
                            lineage.add_candidate(
                                active_parent.node_id,
                                body,
                                OracleSummary(
                                    compile_ok=c_ok,
                                    oracle_ok=False,
                                    cases_passed=0,
                                    cases_total=1,
                                    max_abs_err=err_v,
                                    first_failure=first_fail,
                                    compile_error=None if c_ok else (cand_fb.summary or cand_fb.kind),
                                    compile_error_code=cand_fb.kind,
                                    runtime_trace=cand_fb.runtime_trace,
                                    reason=cand_fb.kind,
                                ),
                                edit_mode="full_rewrite",
                                unified_diff=pa_d.unified_diff,
                                lines_changed=pa_d.lines_changed,
                                lines_preserved=pa_d.lines_preserved,
                            )
                        print(
                            f"  [cand {cand_idx}/{len(candidates)}] {cand_fb.kind}: "
                            f"{(cand_fb.summary or '')[:100]}",
                            flush=True,
                        )
                        continue
                    body = checked.patched_body
                    print(
                        f"  [cand {cand_idx}/{len(candidates)}] ORACLE PASSED! Validating full engine...",
                        flush=True,
                    )
                try:
                    source, _ = replace_function_body(
                        rung.baseline_source, rung.function, body or ""
                    )
                except ValueError as exc:
                    cand_fb = RepairFeedback("scope_error", str(exc), failed_body=body)
                    record["feedback"] = asdict(cand_fb)
                    best_batch_fb = _pick_better_feedback(best_batch_fb, cand_fb)
                    continue
                record["source_sha256"] = sha256_text(source)
                record["body"] = body
                validation = validate(source)
                record["validation"] = validation
                if validation["error"]:
                    cand_fb = RepairFeedback(
                        "runtime_error", validation["error"], failed_body=body
                    )
                elif body.strip() == fn.body.strip() or (
                    _alpha_normalize_rig_body(body, fn.params)
                    == _alpha_normalize_rig_body(fn.body, fn.params)
                ):
                    cand_fb = RepairFeedback(
                        "oracle_mismatch",
                        "Candidate is alpha-equivalent to baseline (cosmetic rename only)",
                        failed_body=body,
                    )
                elif not controls and _alpha_normalize_rig_body(body, fn.params) in seen_rejected_norms:
                    prev_spd = seen_rejected_norms[_alpha_normalize_rig_body(body, fn.params)]
                    spd_s = f"{prev_spd:.4f}x" if prev_spd is not None else "unmeasured"
                    cand_fb = RepairFeedback(
                        "oracle_mismatch",
                        f"Duplicate/alpha-equivalent of previously perf-rejected candidate ({spd_s} < "
                        f"{rung.min_speedup_x:.2f}x); refusing benchmark re-roll",
                        failed_body=body,
                    )
                elif correctness_only or (controls and rung.number != 1):
                    row["status"] = "control_passed"
                    return row
                else:
                    if rung.gpu and worker is not None and hasattr(worker, "close"):
                        worker.close()
                    promotion = self._promote(rung, source, directory, model, mp)
                    if promotion.status != "promoted":
                        seen_rejected_norms[_alpha_normalize_rig_body(body, fn.params)] = (
                            promotion.independent_perf_delta_x
                        )
                    row.update(
                        promotion=promotion.to_dict(),
                        speedup_x=promotion.independent_perf_delta_x,
                    )
                    record["promotion"] = promotion.to_dict()
                    if promotion.status == "promoted":
                        if lineage is not None and active_parent is not None:
                            pa_d = apply_localized_patch(active_parent.body, f"```rig\n{body}\n```", fn_params=fn.params)
                            lineage.add_candidate(
                                active_parent.node_id,
                                body or "",
                                OracleSummary(
                                    compile_ok=True,
                                    spirv_ok=validation.get("spirv_ok"),
                                    oracle_ok=True,
                                    cases_passed=1,
                                    cases_total=1,
                                    passing_case_ids=("full_engine_parity",),
                                ),
                                perf=PerfSummary(
                                    measured=True,
                                    speedup_x=promotion.independent_perf_delta_x,
                                    noise_verified=True,
                                    reason="promoted",
                                ),
                                edit_mode="full_rewrite",
                                unified_diff=pa_d.unified_diff,
                                lines_changed=pa_d.lines_changed,
                                lines_preserved=pa_d.lines_preserved,
                            )
                            row["lineage"] = lineage.to_dict()
                            row["engineering_metrics"] = compute_engineering_metrics([lineage]).to_dict()
                        row["status"] = "promoted"
                        return row
                    if lineage is not None and active_parent is not None:
                        pa_d = apply_localized_patch(active_parent.body, f"```rig\n{body}\n```", fn_params=fn.params)
                        lineage.add_candidate(
                            active_parent.node_id,
                            body or "",
                            OracleSummary(
                                compile_ok=True,
                                spirv_ok=validation.get("spirv_ok"),
                                oracle_ok=True,
                                cases_passed=1,
                                cases_total=1,
                                passing_case_ids=("full_engine_parity",),
                            ),
                            perf=PerfSummary(
                                measured=promotion.independent_perf_delta_x is not None,
                                speedup_x=promotion.independent_perf_delta_x,
                                noise_verified=False,
                                reason=promotion.rejection_reason or "below_threshold",
                            ),
                            edit_mode="full_rewrite",
                            unified_diff=pa_d.unified_diff,
                            lines_changed=pa_d.lines_changed,
                            lines_preserved=pa_d.lines_preserved,
                        )
                    cand_fb = RepairFeedback(
                        "oracle_mismatch", promotion.rejection_reason, failed_body=body
                    )
                record["feedback"] = asdict(cand_fb)
                best_batch_fb = _pick_better_feedback(best_batch_fb, cand_fb)
            if lineage is not None:
                active_parent = lineage.select_next_parent()
            if best_batch_fb is not None:
                feedback = best_batch_fb
        if lineage is not None:
            row["lineage"] = lineage.to_dict()
            row["engineering_metrics"] = compute_engineering_metrics([lineage]).to_dict()
        return row

    def run(
        self,
        rungs=(1, 2, 3, 4, 5),
        *,
        worker: WorkerBackend | None = None,
        verify_controls=False,
        correctness_only=False,
        out: Path | None = None,
        resume: bool = False,
    ):
        if correctness_only and not verify_controls:
            raise ValueError("correctness_only requires verify_controls")
        if worker is None and not verify_controls:
            raise ValueError("Live evaluation requires a worker")
        selected = tuple(rungs)
        by_number = {r.number: r for r in build_rsi_ladder_rungs()}
        if (
            not selected
            or len(set(selected)) != len(selected)
            or set(selected) - by_number.keys()
        ):
            raise ValueError("Select distinct rungs from 1 to 5")
        rows = []
        done_ids: set[str] = set()
        if resume and out is not None and out.exists():
            prev = json.loads(out.read_text())
            for r in prev.get("rungs", []):
                rows.append(r)
                done_ids.add(r["rung_id"])
        compiler_rev = get_rigc_git_revision(self.rigc)
        report = dict(
            schema_version=1,
            verify_controls=verify_controls,
            correctness_only=correctness_only,
            require_pulse_quiet_for_perf_gate=self.require_quiet,
            compiler_revision=compiler_rev,
            rungs=rows,
        )
        for number in selected:
            rung = by_number[number]
            if rung.rung_id in done_ids:
                print(
                    f"[RSI Ladder Rung {rung.number}/5 SKIPPED (resumed)] {rung.rung_id}",
                    flush=True,
                )
                continue
            with tempfile.TemporaryDirectory(prefix=rung.rung_id) as tmp:
                start = time.monotonic()
                row = self._run_rung(
                    rung, Path(tmp), worker, verify_controls, correctness_only
                )
                row["elapsed_ms"] = (time.monotonic() - start) * 1000
                rows.append(row)
            if not verify_controls:
                print(
                    f"[RSI Ladder Rung {rung.number}/5 DONE] {rung.rung_id}: "
                    f"status={row['status']} speedup={row.get('speedup_x')} "
                    f"cands={len(row.get('attempts', []))} ({row['elapsed_ms']/1000:.1f}s)",
                    flush=True,
                )
            report = dict(
                schema_version=1,
                verify_controls=verify_controls,
                correctness_only=correctness_only,
                require_pulse_quiet_for_perf_gate=self.require_quiet,
                compiler_revision=compiler_rev,
                rungs=rows,
            )
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(_sanitize_json(report), indent=2, allow_nan=False) + "\n")
        return report
