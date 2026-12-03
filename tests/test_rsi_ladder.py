"""Ladder controls exercise native CPU code and the offline Vulkan compiler only."""

import json
from pathlib import Path

import pytest

from rigai.protocol import WorkerCandidate
from rigai.rig_source import parse_functions, sha256_text
from rigai.rsi_ladder import RSILadderRunner, build_rsi_ladder_rungs


def test_ladder_work_orders(tmp_path):
    rungs = build_rsi_ladder_rungs()
    assert [r.number for r in rungs] == [1, 2, 3, 4, 5]
    assert len({r.rung_id for r in rungs}) == 5
    assert [r.min_speedup_x for r in rungs] == [1.15, 1.05, 1.05, 1.03, 1.03]
    for rung in rungs:
        order = rung.work_order(tmp_path, "test")
        source = Path(order.source.target_file).read_text()
        assert sha256_text(source) == order.source.source_digest
        fn = parse_functions(source)[rung.function]
        assert (fn.params, fn.ret, fn.is_kernel) == (
            order.scope.expected_params,
            order.scope.expected_ret,
            rung.gpu,
        )
        assert fn.full_text in rung.baseline_source
    assert (
        "loadu.f32x8"
        in parse_functions(rungs[2].baseline_source)[rungs[2].function].body
    )


def test_all_offline_controls():
    report = RSILadderRunner().run(verify_controls=True, correctness_only=True)
    for row in report["rungs"]:
        assert row["promotion"] is None
        check = row["baseline"]
        assert check["compile_ok"] and not check["error"]
        if row["status"] == "cpu_dispatch_control_passed":
            assert check["spirv_ok"] and check["oracle_ok"] and check["parity"] is None
        else:
            assert row["status"] == "control_passed"
            assert check["oracle_ok"] and check["parity"]["exact_tokens"]
            assert check["parity"]["max_logit_err"] < 1e-3
    assert (
        report["rungs"][0]["attempts"][0]["validation"]
        == report["rungs"][0]["baseline"]
    )


@pytest.mark.parametrize("batch", [False, True])
def test_reference_promotion(tmp_path, batch):
    rung = build_rsi_ladder_rungs()[0]
    candidate = WorkerCandidate("patch", rung.reference_optimized_body)

    class Single:
        def propose(self, context):
            assert context.work_order.order_id == rung.rung_id
            return candidate

    class Batch:
        def propose_batch(
            self,
            context,
            n,
            *,
            temperature,
            base_seed,
            include_greedy_first,
            constrained_mode,
        ):
            assert n == 2 and constrained_mode == "opcode_type_ssa"
            return [WorkerCandidate("patch", "bad"), candidate]

    output = tmp_path / "report.json"
    runner = RSILadderRunner(require_pulse_quiet_for_perf_gate=False, samples=2)
    report = runner.run([1], worker=Batch() if batch else Single(), out=output)
    assert json.loads(output.read_text()) == report
    row = report["rungs"][0]
    assert row["status"] == "promoted", row
    if batch:
        assert row["attempts"][0]["feedback"]
    assert row["attempts"][-1]["validation"]["oracle_ok"]
    p = row["promotion"]
    assert (
        p["compile_ok"]
        and p["parity_exact_tokens"]
        and p["parity_max_logit_err"] < 1e-3
    )
    assert p["active_rev_before"] != p["active_rev_after"] == p["candidate_rev"]
    assert row["speedup_x"] > 1.15


def test_busy_override_is_controls_only():
    with pytest.raises(ValueError, match="requires verify_controls"):
        RSILadderRunner().run([4], correctness_only=True)


def test_gpu_oracles_reject_a_noop(tmp_path):
    from rigai.oracles import run_oracle
    from rigai.rig_source import replace_function_body
    from rigai.rsi_ladder import DEFAULT_RIGC

    for rung in build_rsi_ladder_rungs()[3:]:
        order = rung.work_order(tmp_path, "test")
        path = Path(order.source.target_file)
        corrupted, _ = replace_function_body(
            path.read_text(), rung.function, "entry:\n  ret"
        )
        path.write_text(corrupted)
        result = run_oracle(rung.oracle, DEFAULT_RIGC, path, path.name)
        assert not result.passed and result.failure_kind == "oracle_mismatch"


def test_repair_feedback_reaches_worker(tmp_path):
    class Worker:
        def propose(self, context):
            if context.attempt == 1:
                return WorkerCandidate("patch", "entry:\n  ret 0.0:f32")
            assert context.feedback.kind == "oracle_mismatch"
            assert context.feedback.failed_body and context.feedback.summary
            return WorkerCandidate("clarify", question="stop")

    row = RSILadderRunner(require_pulse_quiet_for_perf_gate=False).run(
        [1], worker=Worker()
    )["rungs"][0]
    assert row["status"] == "failed"
    assert row["promotion"] is None


def test_full_reference_controls(tmp_path):
    report = RSILadderRunner(require_pulse_quiet_for_perf_gate=False).run(
        verify_controls=True, out=tmp_path / "rsi_ladder_report.json"
    )
    first, scalar, rms, gpu_norm, gpu_swiglu = report["rungs"]
    assert first["status"] == "promoted" and first["speedup_x"] > 1.15
    assert first["promotion"]["regression_total"] == 1
    for row in (scalar, rms):
        assert row["attempts"][0]["validation"]["oracle_ok"]
        assert row["status"] == "control_passed"
    for row in (gpu_norm, gpu_swiglu):
        assert row["status"] == "cpu_dispatch_control_passed"


def test_busy_host_blocks_generation(monkeypatch):
    from rigai import rsi_ladder

    monkeypatch.setattr(rsi_ladder, "check_pulse_quiet", lambda: (False, "busy: test"))
    with pytest.raises(RuntimeError, match="busy: test"):
        RSILadderRunner().run([1], worker=object())


def test_unclosed_fence_and_feedback_priority():
    from rigai.protocol import RepairFeedback
    from rigai.rsi_ladder import _pick_better_feedback, _strip_unclosed_fence

    clean, unclosed = _strip_unclosed_fence("```rig\nentry:\n  ret 0.0:f32\n```")
    assert clean == "entry:\n  ret 0.0:f32" and not unclosed

    clean2, unclosed2 = _strip_unclosed_fence("```rig\nentry:\n  %x: f32 = fma.f")
    assert clean2 == "entry:\n  %x: f32 = fma.f" and unclosed2

    clean3, unclosed3 = _strip_unclosed_fence("entry:\n  ret 0.0:f32")
    assert clean3 == "entry:\n  ret 0.0:f32" and not unclosed3

    trunc_fb = RepairFeedback(
        "scope_error",
        "Candidate output was truncated before closing ``` fence.",
    )
    comp_fb = RepairFeedback("compile_error", "unknown type")
    orac_fb = RepairFeedback("oracle_mismatch", "expected 1, got 0")

    best = _pick_better_feedback(None, trunc_fb, is_truncated=True)
    best = _pick_better_feedback(best, comp_fb)
    assert best is comp_fb
    best = _pick_better_feedback(best, orac_fb)
    assert best is orac_fb
    # Truncation must never overwrite an oracle_mismatch from an earlier sample
    best = _pick_better_feedback(best, trunc_fb, is_truncated=True)
    assert best is orac_fb


def test_alpha_rename_rejected():
    from rigai.rsi_ladder import _alpha_normalize_rig_body

    base = """entry:
  %lid: i64 = local_id 0:i64
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %ss: f32):
  %more: bool = lt.i64 %i, %n
  br %more, sum_body(%i, %ss), done
sum_body(%ib: i64, %ssb: f32):
  %inext: i64 = add.i64 %ib, 256:i64
  br sum_chk(%inext, %ssb)
done:
  ret
"""
    renamed = (
        base.replace("%lid", "%l")
        .replace("sum_chk", "loop_a")
        .replace("%inext", "%j2")
    )
    params = (("%out", "ptr"), ("%x", "ptr"), ("%n", "i64"))
    assert _alpha_normalize_rig_body(base, params) == _alpha_normalize_rig_body(
        renamed, params
    )
    modified = base.replace("256:i64", "512:i64")
    assert _alpha_normalize_rig_body(base, params) != _alpha_normalize_rig_body(
        modified, params
    )
