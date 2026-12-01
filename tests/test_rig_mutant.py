"""Tests for §8.1 RigMutant oracle integrity gate & differential equivalent-mutant filter."""

from __future__ import annotations

from pathlib import Path

from rigai.compiler import default_rigc_bin
from rigai.rig_mutant import audit_oracle_with_rigmutant
from rigai.rig_source import replace_function_body
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    register_riginfer_oracles,
)


def _assembled_riginfer() -> str:
    src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    for spec in RIGINFER_NODE_SPECS:
        src, _ = replace_function_body(src, spec.fn_name, RIGINFER_REFERENCE_BODIES[spec.fn_name])
    return src


def test_rigmutant_passes_hardened_riginfer_unit_oracles() -> None:
    """All hardened RigInfer unit oracles must clear the 90% true-kill-rate gate."""
    register_riginfer_oracles()
    rb = default_rigc_bin()
    full_src = _assembled_riginfer()
    for fn_name in ("riginfer_vec_dot_f32", "riginfer_rms_inv_scale", "riginfer_q8_gemv_mat"):
        spec = next(s for s in RIGINFER_NODE_SPECS if s.fn_name == fn_name)
        rep = audit_oracle_with_rigmutant(
            original_source=full_src,
            fn_name=fn_name,
            verified_body=RIGINFER_REFERENCE_BODIES[fn_name],
            check_name=spec.check_name,
            target_filename="riginfer_block.rig",
            rigc_bin=rb,
            max_mutants=48,
            min_kill_rate=0.90,
        )
        assert rep.passed_gate, f"{fn_name} failed RigMutant gate: {rep.true_kill_rate}"
        assert rep.mutants_compiled >= 20
        assert rep.true_kill_rate >= 0.95


def test_rigmutant_catches_weak_oracle_and_emits_disambiguation_ping() -> None:
    """A deliberately weak always-pass oracle must FAIL the gate and emit Frontier pings."""
    rb = default_rigc_bin()
    src = """fn add_two(%a: i64, %b: i64) -> i64 {
entry:
  %r: i64 = add.i64 %a, %b
  ret %r
}
"""
    rep = audit_oracle_with_rigmutant(
        original_source=src,
        fn_name="add_two",
        verified_body="entry:\n  %r: i64 = add.i64 %a, %b\n  ret %r",
        check_name="dummy-weak",
        target_filename="weak_test.rig",
        rigc_bin=rb,
        custom_oracle_fn=lambda _rb, _f: True,  # Trivially weak oracle!
        max_mutants=16,
        min_kill_rate=0.90,
    )
    assert not rep.passed_gate
    assert rep.mutants_killed == 0
    assert rep.survivors_non_equivalent >= 1
    assert rep.true_kill_rate == 0.0
    non_eq = [s for s in rep.survivors if s.classification == "non_equivalent"]
    assert non_eq and non_eq[0].disambiguation_ping is not None
    assert "Oracle gap on add_two" in non_eq[0].disambiguation_ping
    assert non_eq[0].diff_input is not None and "args" in non_eq[0].diff_input
