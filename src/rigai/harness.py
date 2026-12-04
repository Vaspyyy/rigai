"""End-to-end work-order execution harness (isolated compile, scope check, oracle, repair)."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from rigai.compiler import (
    VerifierInfraError,
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    get_rigc_git_revision,
    inspect_map,
    revision_matches,
    verify_map_scope,
)
from rigai.oracles import ORACLE_REGISTRY, run_oracle
import rigai.oracles_v2  # noqa: F401  Register v2 dev/holdout oracles.
from rigai.protocol import (
    AttemptRecord,
    RepairFeedback,
    Status,
    WorkOrder,
    WorkResult,
    WorkerContext,
)
from rigai.repair_slice import extract_ssa_backward_slice, file_line_to_body_line
from rigai.rig_sketch import run_rig_sketch
from rigai.rig_trace import (
    capture_buffer_oracle_trace,
    capture_compile_scope_trace,
    capture_concrete_trace,
)
from rigai.rig_solver import (
    RigSolverConfig,
    RigSolverOutcome,
    RigSolverRepairRecord,
    _append_harvest_record,
    solve_compile_failure,
    solve_scope_failure,
    solve_semantic_failure,
)
from rigai.rig_source import (
    RigSourceError,
    make_unified_diff,
    parse_functions,
    replace_function_body,
    sha256_text,
)
from rigai.workers import WorkerBackend


@dataclass(frozen=True)
class HarnessConfig:
    rigc_bin: Path | None = None
    verify_compiler_revision: bool = True
    rig_solver: RigSolverConfig | None = None
    enable_rig_trace: bool = False


def run_work_order(
    order: WorkOrder,
    worker: WorkerBackend,
    *,
    config: HarnessConfig | None = None,
) -> WorkResult:
    """Execute one bounded Rig work order without ever mutating the working checkout."""
    t_start = time.perf_counter()
    cfg = config or HarnessConfig()
    rigc_bin = cfg.rigc_bin or default_rigc_bin()

    checks_run: list[str] = []
    attempts: list[AttemptRecord] = []

    def _elapsed() -> float:
        return (time.perf_counter() - t_start) * 1000.0

    # 1. Verify compiler availability and pinned revision.
    if not rigc_bin.is_file():
        return WorkResult(
            order_id=order.order_id,
            status=Status.VERIFIER_FAILED,
            source_revision=order.source.repo_revision,
            compiler_revision="missing",
            source_digest="",
            checks_run=(),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=f"rigc binary not found at {rigc_bin}",
        )

    try:
        actual_compiler_rev = get_rigc_git_revision(rigc_bin)
    except VerifierInfraError as exc:
        return WorkResult(
            order_id=order.order_id,
            status=Status.VERIFIER_FAILED,
            source_revision=order.source.repo_revision,
            compiler_revision="unknown",
            source_digest="",
            checks_run=(),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=str(exc),
        )

    if cfg.verify_compiler_revision and not revision_matches(
        order.source.compiler_revision, actual_compiler_rev
    ):
        return WorkResult(
            order_id=order.order_id,
            status=Status.COMPILER_MISMATCH,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest="",
            checks_run=("compiler_revision",),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=(
                f"Pinned compiler revision '{order.source.compiler_revision}' "
                f"does not match actual '{actual_compiler_rev}'"
            ),
        )
    checks_run.append("compiler_revision")

    # 2. Verify target source file and source digest (catch stale patches before calling worker).
    target_path = Path(order.source.target_file)
    if not target_path.is_file():
        return WorkResult(
            order_id=order.order_id,
            status=Status.VERIFIER_FAILED,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest="",
            checks_run=tuple(checks_run),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=f"Target file not found: {target_path}",
        )

    original_source = target_path.read_text(encoding="utf-8")
    actual_digest = sha256_text(original_source)
    checks_run.append("source_digest")
    if actual_digest != order.source.source_digest:
        return WorkResult(
            order_id=order.order_id,
            status=Status.STALE_DIGEST,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest=actual_digest,
            checks_run=tuple(checks_run),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=(
                f"Source digest mismatch: order expected {order.source.source_digest[:12]}, "
                f"file on disk is {actual_digest[:12]}"
            ),
        )

    # 3. Verify acceptance check is registered before burning worker time.
    if order.acceptance.check_name not in ORACLE_REGISTRY:
        return WorkResult(
            order_id=order.order_id,
            status=Status.VERIFIER_FAILED,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest=actual_digest,
            checks_run=tuple(checks_run),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=f"Unknown acceptance check '{order.acceptance.check_name}'",
        )

    # 4. Parse target source & capture baseline compiled function set in an isolated copy.
    try:
        orig_fns = parse_functions(original_source)
    except RigSourceError as exc:
        return WorkResult(
            order_id=order.order_id,
            status=Status.VERIFIER_FAILED,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest=actual_digest,
            checks_run=tuple(checks_run),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=f"Failed to parse target file: {exc}",
        )

    fn_name = order.scope.function_name
    if fn_name not in orig_fns:
        return WorkResult(
            order_id=order.order_id,
            status=Status.VERIFIER_FAILED,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest=actual_digest,
            checks_run=tuple(checks_run),
            attempts=(),
            elapsed_ms=_elapsed(),
            error_detail=f"Target function '{fn_name}' not found in {target_path}",
        )

    target_fn = orig_fns[fn_name]
    neighbor_sources = tuple(
        orig_fns[n].full_text for n in order.neighbor_functions if n in orig_fns
    )
    helper_sigs = order.helper_signatures or tuple(
        fn.signature_summary for name, fn in orig_fns.items() if name != fn_name
    )

    baseline_fn_names: set[str] = set(orig_fns.keys())
    if "main" not in baseline_fn_names:
        baseline_fn_names.add("main")
    try:
        with tempfile.TemporaryDirectory(prefix="rigai_base_") as tmp:
            tmp_dir = Path(tmp)
            base_copy = tmp_dir / target_path.name
            base_copy.write_text(original_source, encoding="utf-8")
            base_entry = ensure_entry_wrapper(tmp_dir, base_copy)
            base_map = inspect_map(rigc_bin, base_entry)
            baseline_fn_names = {f["name"] for f in base_map.get("fns", [])}
    except VerifierInfraError:
        # Repair work orders may start from a source file with compile errors;
        # fall back to the syntactically parsed function set.
        pass

    # 5. Iterative worker + compile + oracle repair loop within caller budget.
    # Keep `current_function_source` strictly immutable (Attempt 1's original source) so
    # `--cache-reuse 64` KV prefix caching stays 100% byte-identical across Attempt 2+,
    # while moving Attempt k-1's failed body + compact SSA backward slice to the prompt tail.
    feedback: RepairFeedback | None = None
    immutable_fn_source = target_fn.full_text
    max_attempts = max(1, order.budget.max_attempts)

    for attempt_idx in range(1, max_attempts + 1):
        if (time.perf_counter() - t_start) >= order.budget.wall_clock_s:
            return WorkResult(
                order_id=order.order_id,
                status=Status.BUDGET_EXCEEDED,
                source_revision=order.source.repo_revision,
                compiler_revision=actual_compiler_rev,
                source_digest=actual_digest,
                checks_run=tuple(checks_run),
                attempts=tuple(attempts),
                elapsed_ms=_elapsed(),
                error_detail=f"Wall-clock budget ({order.budget.wall_clock_s}s) exceeded before attempt {attempt_idx}",
            )

        a_start = time.perf_counter()
        ctx = WorkerContext(
            work_order=order,
            target_header=target_fn.header,
            current_function_source=immutable_fn_source,
            neighbor_sources=neighbor_sources,
            helper_signatures=helper_sigs,
            attempt=attempt_idx,
            feedback=feedback,
        )

        w_start = time.perf_counter()
        candidate = worker.propose(ctx)
        worker_ms = (time.perf_counter() - w_start) * 1000.0

        # Handle clarification before attempting any edit.
        if candidate.kind == "clarify":
            attempts.append(
                AttemptRecord(
                    attempt=attempt_idx,
                    candidate_kind="clarify",
                    outcome="needs_clarification",
                    elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                    worker_ms=worker_ms,
                    tokens=candidate.usage,
                )
            )
            return WorkResult(
                order_id=order.order_id,
                status=Status.NEEDS_CLARIFICATION,
                source_revision=order.source.repo_revision,
                compiler_revision=actual_compiler_rev,
                source_digest=actual_digest,
                checks_run=tuple(checks_run),
                attempts=tuple(attempts),
                elapsed_ms=_elapsed(),
                clarification=candidate.question or "Specification is ambiguous.",
            )

        solver_cfg = cfg.rig_solver if (cfg.rig_solver and cfg.rig_solver.enabled) else None

        def _return_solver_rescue(
            s_out: RigSolverOutcome,
            base_compile_ms: float = 0.0,
            base_oracle_ms: float = 0.0,
        ) -> WorkResult:
            for chk in ("rig_solver", "rigc_compile", "rigc_map_scope", f"oracle:{order.acceptance.check_name}"):
                if chk not in checks_run:
                    checks_run.append(chk)
            rec = s_out.repair_record
            attempts.append(
                AttemptRecord(
                    attempt=attempt_idx,
                    candidate_kind="patch",
                    outcome="passed",
                    elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                    worker_ms=worker_ms,
                    compile_ms=base_compile_ms + s_out.compile_ms,
                    oracle_ms=base_oracle_ms + s_out.oracle_ms,
                    tokens=candidate.usage,
                    rig_solver_ms=s_out.elapsed_ms,
                    rig_solver_rescued=True,
                    rig_solver_phase=rec.repair_phase if rec else None,
                    rig_solver_ops=rec.mutation_ops if rec else (),
                    rig_solver_stage1_tested=s_out.stage1_tested,
                    rig_solver_stage1_survivors=s_out.stage1_survivors,
                )
            )
            assert s_out.verified_body is not None and s_out.patched_source is not None
            return WorkResult(
                order_id=order.order_id,
                status=Status.PASSED,
                source_revision=order.source.repo_revision,
                compiler_revision=actual_compiler_rev,
                source_digest=actual_digest,
                checks_run=tuple(checks_run),
                attempts=tuple(attempts),
                elapsed_ms=_elapsed(),
                patched_body=s_out.verified_body,
                patched_source=s_out.patched_source,
                unified_diff=make_unified_diff(original_source, s_out.patched_source, target_path.name),
            )

        # Scope & syntactic patch validation.
        if "scope" not in checks_run:
            checks_run.append("scope")
        try:
            patched_source, norm_body = replace_function_body(
                original_source, fn_name, candidate.body or ""
            )
        except RigSourceError as exc:
            rs_ms = 0.0
            rs_s1_t = 0
            rs_s1_s = 0
            if solver_cfg is not None:
                s_out = solve_scope_failure(
                    rigc_bin=rigc_bin,
                    order=order,
                    original_source=original_source,
                    raw_candidate_body=candidate.body or "",
                    fn_header=target_fn.header,
                    helper_sigs=helper_sigs,
                    target_filename=target_path.name,
                    baseline_fn_names=baseline_fn_names,
                    compiler_revision=actual_compiler_rev,
                    cfg=solver_cfg,
                )
                rs_ms = s_out.elapsed_ms
                rs_s1_t = s_out.stage1_tested
                rs_s1_s = s_out.stage1_survivors
                if s_out.rescued:
                    return _return_solver_rescue(s_out)
            feedback = RepairFeedback(
                kind="scope_error",
                summary=str(exc),
                failed_body=(candidate.body or "").strip("\n") or None,
            )
            attempts.append(
                AttemptRecord(
                    attempt=attempt_idx,
                    candidate_kind="patch",
                    outcome="scope_error",
                    elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                    worker_ms=worker_ms,
                    tokens=candidate.usage,
                    feedback=feedback,
                    rig_solver_ms=rs_ms,
                    rig_solver_stage1_tested=rs_s1_t,
                    rig_solver_stage1_survivors=rs_s1_s,
                )
            )
            continue

        # Isolated compilation & `--map` scope verification.
        if "rigc_compile" not in checks_run:
            checks_run.append("rigc_compile")
        try:
            with tempfile.TemporaryDirectory(prefix="rigai_patch_") as tmp:
                tmp_dir = Path(tmp)
                patched_copy = tmp_dir / target_path.name
                patched_copy.write_text(patched_source, encoding="utf-8")
                entry_path = ensure_entry_wrapper(tmp_dir, patched_copy)
                out_bin = tmp_dir / "unit_bin"

                comp = compile_rig(rigc_bin, entry_path, out_bin, stack_guard=True)
                if not comp.ok:
                    diag = comp.diagnostic
                    rs_ms = 0.0
                    rs_s1_t = 0
                    rs_s1_s = 0
                    if solver_cfg is not None:
                        s_out = solve_compile_failure(
                            rigc_bin=rigc_bin,
                            order=order,
                            original_source=original_source,
                            failed_body=norm_body,
                            diagnostic=diag,
                            fn_header=target_fn.header,
                            helper_sigs=helper_sigs,
                            target_filename=target_path.name,
                            baseline_fn_names=baseline_fn_names,
                            compiler_revision=actual_compiler_rev,
                            cfg=solver_cfg,
                        )
                        rs_ms = s_out.elapsed_ms
                        rs_s1_t = s_out.stage1_tested
                        rs_s1_s = s_out.stage1_survivors
                        if s_out.rescued:
                            return _return_solver_rescue(s_out, base_compile_ms=comp.elapsed_ms)
                    summary = (
                        f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}"
                        if diag
                        else f"rigc failed: {comp.stderr_raw.strip()}"
                    )
                    err_slice: str | None = None
                    if diag and isinstance(diag.get("line"), int):
                        body_line = file_line_to_body_line(patched_source, fn_name, diag["line"])
                        err_slice = extract_ssa_backward_slice(norm_body, body_line, hops=2)
                    compile_rt: str | None = None
                    if cfg.enable_rig_trace:
                        ctr = capture_compile_scope_trace(target_fn.header, norm_body, diag)
                        if ctr.ok and ctr.trace_text:
                            compile_rt = ctr.trace_text
                    feedback = RepairFeedback(
                        kind="compile_error",
                        summary=summary,
                        diagnostic=diag,
                        source_excerpt=comp.source_excerpt,
                        failed_body=norm_body,
                        error_slice=err_slice,
                        runtime_trace=compile_rt,
                    )
                    attempts.append(
                        AttemptRecord(
                            attempt=attempt_idx,
                            candidate_kind="patch",
                            outcome="compile_error",
                            elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                            worker_ms=worker_ms,
                            compile_ms=comp.elapsed_ms,
                            tokens=candidate.usage,
                            feedback=feedback,
                            rig_solver_ms=rs_ms,
                            rig_solver_stage1_tested=rs_s1_t,
                            rig_solver_stage1_survivors=rs_s1_s,
                        )
                    )
                    continue

                if "rigc_map_scope" not in checks_run:
                    checks_run.append("rigc_map_scope")
                patched_map = inspect_map(rigc_bin, entry_path)
                scope_err = verify_map_scope(patched_map, order.scope, baseline_fn_names)
                if scope_err is not None:
                    feedback = RepairFeedback(
                        kind="scope_error",
                        summary=scope_err,
                        failed_body=norm_body,
                    )
                    attempts.append(
                        AttemptRecord(
                            attempt=attempt_idx,
                            candidate_kind="patch",
                            outcome="scope_error",
                            elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                            worker_ms=worker_ms,
                            compile_ms=comp.elapsed_ms,
                            tokens=candidate.usage,
                            feedback=feedback,
                        )
                    )
                    continue

                # Run harness-owned independent semantic oracle.
                check_label = f"oracle:{order.acceptance.check_name}"
                if check_label not in checks_run:
                    checks_run.append(check_label)
                oracle_res = run_oracle(
                    order.acceptance.check_name,
                    rigc_bin,
                    patched_copy,
                    target_path.name,
                    timeout_s=order.acceptance.timeout_s,
                )
        except VerifierInfraError as exc:
            return WorkResult(
                order_id=order.order_id,
                status=Status.VERIFIER_FAILED,
                source_revision=order.source.repo_revision,
                compiler_revision=actual_compiler_rev,
                source_digest=actual_digest,
                checks_run=tuple(checks_run),
                attempts=tuple(attempts),
                elapsed_ms=_elapsed(),
                error_detail=str(exc),
            )

        if not oracle_res.passed:
            rs_ms = 0.0
            rs_s1_t = 0
            rs_s1_s = 0
            if solver_cfg is not None:
                s_out = solve_semantic_failure(
                    rigc_bin=rigc_bin,
                    order=order,
                    original_source=original_source,
                    failed_body=norm_body,
                    fn_header=target_fn.header,
                    target_filename=target_path.name,
                    baseline_fn_names=baseline_fn_names,
                    failing_oracle=oracle_res,
                    compiler_revision=actual_compiler_rev,
                    cfg=solver_cfg,
                )
                rs_ms = s_out.elapsed_ms
                rs_s1_t = s_out.stage1_tested
                rs_s1_s = s_out.stage1_survivors
                if s_out.rescued:
                    return _return_solver_rescue(
                        s_out,
                        base_compile_ms=comp.elapsed_ms,
                        base_oracle_ms=oracle_res.elapsed_ms,
                    )
                if solver_cfg.use_rig_sketch:
                    sk_out = run_rig_sketch(
                        original_source=original_source,
                        fn_name=fn_name,
                        failing_body=norm_body,
                        failing_oracle=oracle_res,
                        check_name=order.acceptance.check_name,
                        target_filename=target_path.name,
                        token_logprobs=candidate.token_logprobs,
                        raw_text=candidate.raw_text,
                        rigc_bin=rigc_bin,
                        budget_ms=solver_cfg.rig_sketch_budget_ms,
                        max_workers=solver_cfg.max_workers,
                    )
                    rs_ms += sk_out.elapsed_ms
                    rs_s1_t += sk_out.combos_swept
                    rs_s1_s += sk_out.stage2_checked
                    if sk_out.rescued and sk_out.repaired_body is not None:
                        try:
                            sk_patched, sk_norm = replace_function_body(
                                original_source, fn_name, sk_out.repaired_body
                            )
                            with tempfile.TemporaryDirectory(prefix="rigsketch_scope_") as sk_tmp:
                                sk_td = Path(sk_tmp)
                                sk_pf = sk_td / target_path.name
                                sk_pf.write_text(sk_patched, encoding="utf-8")
                                sk_ent = ensure_entry_wrapper(sk_td, sk_pf)
                                sk_map = inspect_map(rigc_bin, sk_ent)
                                sk_scope_err = verify_map_scope(sk_map, order.scope, baseline_fn_names)
                        except (RigSourceError, VerifierInfraError):
                            sk_scope_err = "scope_check_failed"
                        if sk_scope_err is None:
                            sk_diff = make_unified_diff(
                                target_path.name, original_source, sk_patched
                            )
                            sk_rec = RigSolverRepairRecord(
                                order_id=order.order_id,
                                function_name=fn_name,
                                compiler_revision=actual_compiler_rev,
                                failure_kind=oracle_res.failure_kind or "oracle_mismatch",
                                repair_phase=sk_out.phase or "rig_sketch",
                                mutation_ops=sk_out.ops_applied,
                                guilty_lines=(),
                                original_body=norm_body,
                                verified_body=sk_norm,
                                minimal_patch_diff=sk_diff,
                                counterexample=oracle_res.failing_input,
                                expected=oracle_res.expected,
                                actual=oracle_res.actual,
                                diagnostic=None,
                                stage1_tested=sk_out.combos_swept,
                                stage1_survivors=sk_out.stage2_checked,
                                stage2_tested=sk_out.stage2_checked,
                                elapsed_ms=sk_out.elapsed_ms,
                            )
                            if solver_cfg.harvest_path:
                                _append_harvest_record(solver_cfg.harvest_path, sk_rec)
                            sk_outcome = RigSolverOutcome(
                                rescued=True,
                                verified_body=sk_norm,
                                patched_source=sk_patched,
                                compile_ms=sk_out.single_elf_compile_ms,
                                oracle_ms=sk_out.single_elf_sweep_ms,
                                elapsed_ms=rs_ms,
                                stage1_tested=rs_s1_t,
                                stage1_survivors=rs_s1_s,
                                stage2_tested=sk_out.stage2_checked,
                                repair_record=sk_rec,
                            )
                            return _return_solver_rescue(
                                sk_outcome,
                                base_compile_ms=comp.elapsed_ms,
                                base_oracle_ms=oracle_res.elapsed_ms,
                            )
            fb_kind = (
                "runtime_error"
                if oracle_res.failure_kind == "runtime_error"
                else "oracle_mismatch"
            )
            rt_trace: str | None = None
            if cfg.enable_rig_trace:
                p_args = None
                if isinstance(oracle_res.failing_input, dict) and isinstance(
                    oracle_res.failing_input.get("args"), (list, tuple)
                ):
                    p_args = list(oracle_res.failing_input["args"])
                elif fb_kind == "runtime_error" and all(
                    t in ("i64", "i32", "f32", "f64", "bool") for t in target_fn.params
                ):
                    p_args = [
                        6 if t in ("i64", "i32") else (1.5 if t in ("f32", "f64") else True)
                        for t in target_fn.params
                    ]
                if p_args is not None:
                    tr = capture_concrete_trace(
                        target_fn.header, norm_body, p_args, expected=oracle_res.expected
                    )
                    if tr.ok and tr.trace_text:
                        rt_trace = tr.trace_text
                if rt_trace is None:
                    btr = capture_buffer_oracle_trace(
                        target_fn.header,
                        norm_body,
                        failing_input=oracle_res.failing_input,
                        expected=oracle_res.expected,
                        actual=oracle_res.actual,
                        summary=oracle_res.summary,
                    )
                    if btr.ok and btr.trace_text:
                        rt_trace = btr.trace_text
            feedback = RepairFeedback(
                kind=fb_kind,
                summary=oracle_res.summary,
                failing_input=oracle_res.failing_input,
                expected=oracle_res.expected,
                actual=oracle_res.actual,
                failed_body=norm_body,
                runtime_trace=rt_trace,
            )
            attempts.append(
                AttemptRecord(
                    attempt=attempt_idx,
                    candidate_kind="patch",
                    outcome=fb_kind,
                    elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                    worker_ms=worker_ms,
                    compile_ms=comp.elapsed_ms,
                    oracle_ms=oracle_res.elapsed_ms,
                    tokens=candidate.usage,
                    feedback=feedback,
                    rig_solver_ms=rs_ms,
                    rig_solver_stage1_tested=rs_s1_t,
                    rig_solver_stage1_survivors=rs_s1_s,
                )
            )
            continue

        # All checks passed!
        attempts.append(
            AttemptRecord(
                attempt=attempt_idx,
                candidate_kind="patch",
                outcome="passed",
                elapsed_ms=(time.perf_counter() - a_start) * 1000.0,
                worker_ms=worker_ms,
                compile_ms=comp.elapsed_ms,
                oracle_ms=oracle_res.elapsed_ms,
                tokens=candidate.usage,
            )
        )
        return WorkResult(
            order_id=order.order_id,
            status=Status.PASSED,
            source_revision=order.source.repo_revision,
            compiler_revision=actual_compiler_rev,
            source_digest=actual_digest,
            checks_run=tuple(checks_run),
            attempts=tuple(attempts),
            elapsed_ms=_elapsed(),
            patched_body=norm_body,
            patched_source=patched_source,
            unified_diff=make_unified_diff(original_source, patched_source, target_path.name),
        )

    return WorkResult(
        order_id=order.order_id,
        status=Status.CANDIDATE_FAILED,
        source_revision=order.source.repo_revision,
        compiler_revision=actual_compiler_rev,
        source_digest=actual_digest,
        checks_run=tuple(checks_run),
        attempts=tuple(attempts),
        elapsed_ms=_elapsed(),
        error_detail=feedback.summary if feedback else "Candidate failed within attempt budget",
    )
