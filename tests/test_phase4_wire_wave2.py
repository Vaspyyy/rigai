"""Unit tests for Phase 4 Rai Nano 3 runtime integration:
- `v4_wire` prompt & `rigwire` fence parsing/decoding (preserving `CLARIFY:` & ASCII `.rig`)
- `Rig-Wire` Attempt-2 compact repair tail formatting
- Wave 2 native op evaluation in `RigTrace`
- Wave 2 semantic mutations in `RigSolver`
"""

from __future__ import annotations

from rigai.protocol import AcceptanceSpec, RepairFeedback, ScopeSpec, TokenUsage, WorkOrder, WorkerContext
from rigai.repair_slice import format_compact_repair_tail
from rigai.rig_solver import generate_semantic_mutations
from rigai.rig_trace import capture_concrete_trace
from rigai.workers import build_worker_messages, parse_worker_text


def test_v4_wire_prompt_and_decode() -> None:
    hdr = "fn add_clamp(%a: i64, %b: i64) -> i64"
    src = f"{hdr} {{\n  entry:\n    ret 0\n}}\n"
    wo = WorkOrder(
        order_id="t1",
        source="t1.rig",
        scope=ScopeSpec("add_clamp", ("i64", "i64"), "i64", ()),
        contract="Return clamp(a + b, 0, 100).",
        acceptance=AcceptanceSpec(check_name="t1", description="clamped sum"),
    )
    ctx = WorkerContext(
        work_order=wo,
        target_header=hdr,
        current_function_source=src,
        neighbor_sources=(),
        helper_signatures=(),
        attempt=1,
    )
    msgs = build_worker_messages(ctx, prompt_version="v4_wire")
    assert len(msgs) == 2
    assert "Rig-Wire" in msgs[0]["content"]
    assert "```rigwire" in msgs[0]["content"]

    raw_wire = "```rigwire\nadd.i64 v0 v1\nclamp.i64 v2 0 100\nret v3\n```"
    cand = parse_worker_text(raw_wire, TokenUsage(), target_header=hdr)
    assert cand.kind == "patch"
    assert cand.body is not None
    assert "%v2: i64 = add.i64 %a, %b" in cand.body
    assert "%v3: i64 = clamp.i64 %v2, 0:i64, 100:i64" in cand.body
    assert "ret %v3" in cand.body

    clar = parse_worker_text("CLARIFY: Should negative sums clamp to 0?", TokenUsage(), target_header=hdr)
    assert clar.kind == "clarify"
    assert clar.question and "negative" in clar.question


def test_compact_repair_tail_wire_mode() -> None:
    hdr = "fn abs_diff(%a: i64, %b: i64) -> i64"
    failed_body = "  entry:\n    %v2: i64 = sub.i64 %a, %b\n    ret %v2"
    fb = RepairFeedback(
        kind="oracle",
        summary="expected 5, got -5",
        failing_input={"a": 2, "b": 7},
        expected=5,
        actual=-5,
        failed_body=failed_body,
    )
    tail = format_compact_repair_tail(fb, wire_mode=True, target_header=hdr)
    assert "```rigwire" in tail
    assert "sub.i64 v0 v1" in tail
    assert "ret v2" in tail


def test_rig_trace_wave2_ops() -> None:
    hdr = "fn w2_trace(%x: i64, %y: i64) -> i64"
    body = (
        "entry:\n"
        "  %v2: i64 = abs.i64 %x\n"
        "  %v3: i64 = min.i64 %v2, %y\n"
        "  %v4: i64 = clamp.i64 %v3, 0:i64, 10:i64\n"
        "  ret %v4"
    )
    tr = capture_concrete_trace(hdr, body, (-12, 7), expected=99)
    assert tr.ok
    assert "Concrete runtime trace" in tr.trace_text
    assert "%v2=12" in tr.trace_text
    assert "%v3=7" in tr.trace_text
    assert "%v4=7" in tr.trace_text


def test_rig_solver_wave2_mutations() -> None:
    hdr = "fn w2_mut(%p: ptr, %i: i64) -> i64"
    body = (
        "entry:\n"
        "  %q: ptr = elem_ptr.i32 %p, %i\n"
        "  %v: i64 = load.i64 %q\n"
        "  %c: i64 = clamp.i64 %v, 100:i64, 0:i64\n"
        "  %m: i64 = min.i64 %c, 10:i64\n"
        "  ret %m"
    )
    cands = generate_semantic_mutations(body, hdr)
    descs = [c.op_desc for c in cands]
    assert any("elem_ptr_flip:elem_ptr.i32->elem_ptr.i64" in d for d in descs)
    assert any("clamp_swap_bounds:clamp.i64" in d for d in descs)
    assert any("op_flip:clamp->uclamp" in d for d in descs)
    assert any("op_flip:min->max" in d for d in descs)
    assert any("op_flip:min->umin" in d for d in descs)
