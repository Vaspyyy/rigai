"""Tests for §8.6a RigTrace concrete runtime value-trace capture and repair tail formatting."""

from __future__ import annotations

from rigai.protocol import RepairFeedback
from rigai.repair_slice import format_compact_repair_tail
from rigai.rig_trace import capture_concrete_trace


def test_rigtrace_captures_loop_iterations_and_compresses_middle() -> None:
    header = "fn tri_inv(%n: i64) -> i64"
    body = """entry:
  %le0: bool = le.i64 %n, 0:i64
  br %le0, done(0:i64), loop(0:i64)
loop(%k: i64):
  %k1: i64 = add.i64 %k, 1:i64
  %p: i64 = mul.i64 %k, %k1
  %t: i64 = div.i64 %p, 2:i64
  %ok: bool = le.i64 %t, %n
  br %ok, loop(%k1), done(%k)
done(%r: i64):
  ret %r"""
    tr = capture_concrete_trace(header, body, [20], expected=5)
    assert tr.ok
    assert tr.status == "ok"
    assert tr.return_val == 6
    assert tr.trace_text is not None
    assert "Concrete runtime trace on (%n=20):" in tr.trace_text
    assert "intermediate iterations omitted" in tr.trace_text
    assert "ret 6 (expected 5)" in tr.trace_text
    assert tr.elapsed_ms < 20.0


def test_rigtrace_detects_infinite_loop_and_div_by_zero_trap() -> None:
    # Infinite loop
    hdr_inf = "fn loop_inf(%n: i64) -> i64"
    body_inf = """entry:
  br loop(%n)
loop(%v: i64):
  %v2: i64 = add.i64 %v, 0:i64
  br loop(%v2)"""
    tr_inf = capture_concrete_trace(hdr_inf, body_inf, [6], max_block_visits=16)
    assert tr_inf.ok
    assert tr_inf.status == "loop_limit"
    assert tr_inf.trace_text is not None and "LOOP_LIMIT_HIT" in tr_inf.trace_text

    # Div by zero trap
    hdr_div = "fn bad_div(%a: i64, %b: i64) -> i64"
    body_div = """entry:
  %q: i64 = div.i64 %a, %b
  ret %q"""
    tr_div = capture_concrete_trace(hdr_div, body_div, [10, 0])
    assert tr_div.ok
    assert tr_div.status == "trap"
    assert tr_div.trace_text is not None and "DIV_BY_ZERO" in tr_div.trace_text


def test_rigtrace_appended_strictly_at_repair_tail() -> None:
    fb = RepairFeedback(
        kind="oracle_mismatch",
        summary="d3_rotr32(1, 1) returned 0, expected -2147483648",
        failing_input={"args": [1, 1]},
        expected=-2147483648,
        actual=0,
        failed_body="entry:\n  ret 0:i32",
        runtime_trace="Concrete runtime trace on (%x=1, %r=1):\n  entry: \n  => ret 0 (expected -2147483648)",
    )
    tail = format_compact_repair_tail(fb)
    assert "Concrete runtime trace on (%x=1, %r=1):" in tail
    assert "Previous attempt body:" in tail
    assert tail.index("Concrete runtime trace") < tail.index("Previous attempt body:")
