"""Tests for §8.2 RigSketch (Single-ELF Parameterized Sketch Collapse & Logit-Guided Beam)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rigai.compiler import compile_rig, default_rigc_bin, get_rigc_git_revision, run_sandboxed_binary
from rigai.harness import HarnessConfig, run_work_order
from rigai.oracles import run_oracle
from rigai.protocol import Status, WorkerCandidate
from rigai.rig_sketch import (
    CLAMPED_MEMPTR_HELPERS,
    extract_sketch_holes,
    run_rig_sketch,
)
from rigai.rig_solver import RigSolverConfig
from rigai.rig_source import replace_function_body
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.workers import ScriptedWorker


def test_rigsketch_single_elf_rescues_joint_2hole_float_poly() -> None:
    """Single-ELF RigSketch must solve a joint 2-hole bug (`%xx->%x` + `add->fma`) in <100 ms."""
    rb = default_rigc_bin()
    suite = {t.task_id: t for t in build_dev_v3_suite("test_rigsketch_poly")}
    task = suite["d3_f64_fma_poly"]
    tp = Path(task.order.source.target_file)
    orig_src = tp.read_text(encoding="utf-8")

    buggy_body = """entry:
  %xx: f64 = mul.f64 %x, %x
  %t: f64 = fma.f64 %a, %xx, %b
  %r: f64 = add.f64 %t, %c
  ret %r"""

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        ps, _ = replace_function_body(orig_src, task.order.scope.function_name, buggy_body)
        pf = td / tp.name
        pf.write_text(ps, encoding="utf-8")
        ores = run_oracle(task.order.acceptance.check_name, rb, pf, tp.name, timeout_s=0.5)
        assert not ores.passed

    res = run_rig_sketch(
        original_source=orig_src,
        fn_name=task.order.scope.function_name,
        failing_body=buggy_body,
        failing_oracle=ores,
        check_name=task.order.acceptance.check_name,
        target_filename=tp.name,
        rigc_bin=rb,
        budget_ms=150.0,
    )
    assert res.rescued
    assert res.phase == "rig_sketch_single_elf"
    assert len(res.ops_applied) >= 2
    assert res.single_elf_compile_ms > 0.0
    assert res.repaired_body is not None


def test_rigsketch_gas_guard_rescues_infinite_loop_collatz() -> None:
    """Compiled-in stack-slot loop-gas counter must abort infinite loops in ns & rescue Collatz."""
    rb = default_rigc_bin()
    suite = {t.task_id: t for t in build_dev_v3_suite(get_rigc_git_revision(rb))}
    task = suite["d3_collatz_steps"]
    tp = Path(task.order.source.target_file)
    orig_src = tp.read_text(encoding="utf-8")

    # Real Rai2-7B-v5.2 infinite-loop failure (`%m = add %v2, %v2; %t1 = shr %m, 1` -> `%v2` forever!)
    inf_loop_body = """entry:
  %bad: bool = le.i64 %n, 1:i64
  br %bad, done(0:i64), loop(%n, 0:i64)
loop(%v: i64, %s: i64):
  %one: bool = eq.i64 %v, 1:i64
  br %one, done(%s), step(%v, %s)
step(%v2: i64, %s2: i64):
  %lsb: i64 = and.i64 %v2, 1:i64
  %even: bool = eq.i64 %lsb, 0:i64
  %m: i64 = add.i64 %v2, %v2
  %t1: i64 = shr.i64 %m, 1:i64
  %t2: i64 = mul.i64 %v2, 3:i64
  %t3: i64 = add.i64 %t2, 1:i64
  %vn: i64 = select.i64 %even, %t1, %t3
  %sn: i64 = add.i64 %s2, 1:i64
  br loop(%vn, %sn)
done(%r: i64):
  ret %r"""

    # Run full harness end-to-end with RigSketch enabled!
    res = run_work_order(
        task.order,
        ScriptedWorker([WorkerCandidate(kind="patch", body=inf_loop_body)]),
        config=HarnessConfig(
            rigc_bin=rb,
            rig_solver=RigSolverConfig(
                enabled=True,
                budget_ms=40.0,
                enable_semantic_search=False,  # Force RigSketch path directly
                use_rig_sketch=True,
                rig_sketch_budget_ms=250.0,
            ),
        ),
    )
    assert res.status == Status.PASSED
    assert res.attempts[0].rig_solver_rescued
    assert res.attempts[0].rig_solver_phase == "rig_sketch_single_elf"


def test_clamped_memptr_helpers_prevent_sigsegv() -> None:
    """CLAMPED_MEMPTR_HELPERS must safely trap negative & giant offsets with 0 SIGSEGV."""
    rb = default_rigc_bin()
    src = CLAMPED_MEMPTR_HELPERS + """
data BUF: i64 [ 11, 22, 33, 44 ]

fn main() -> i64 {
entry:
  %buf: ptr = data BUF
  %oob: ptr = alloca 8:i64
  store.i64 %oob, 0:i64
  %v_ok: i64 = call __rs_safe_load_i64(%buf, 16:i64, 32:i64, %oob)
  %f0: i64 = load.i64 %oob
  %v_neg: i64 = call __rs_safe_load_i64(%buf, -800000:i64, 32:i64, %oob)
  %f1: i64 = load.i64 %oob
  %v_hi: i64 = call __rs_safe_load_i64(%buf, 999999999:i64, 32:i64, %oob)
  %f2: i64 = load.i64 %oob
  %ok0: bool = eq.i64 %v_ok, 33:i64
  %ok1: bool = eq.i64 %f0, 0:i64
  %ok2: bool = eq.i64 %f1, 1:i64
  %ok3: bool = eq.i64 %f2, 1:i64
  %a0: bool = and.bool %ok0, %ok1
  %a1: bool = and.bool %ok2, %ok3
  %all: bool = and.bool %a0, %a1
  br %all, good, bad
good:
  ret 0:i64
bad:
  ret 1:i64
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        p = td / "clamped_test.rig"
        p.write_text(src, encoding="utf-8")
        out_bin = td / "clamped_bin"
        comp = compile_rig(rb, p, out_bin, stack_guard=True, timeout_s=2.0)
        assert comp.ok, comp.stderr
        rdir = td / "run"
        rdir.mkdir()
        rr = run_sandboxed_binary(out_bin, rdir, timeout_s=1.0)
        assert rr.returncode == 0


def test_logit_margin_ranks_uncertain_line_first() -> None:
    """Low top1-top2 logit margin tokens must float their line to the front of extract_sketch_holes."""
    header = "fn foo(%x: i64, %key: i64) -> i64"
    body = "entry:\n  %a: i64 = add.i64 %x, 1:i64\n  %b: i64 = xor.i64 %a, 5:i64\n  ret %b"
    raw_text = "```rig\n" + body + "\n```"
    # Synthetic token stream marking line 3 (`xor`) with tiny margin 0.05 and line 2 (`add`) confident (9.0)
    toks = [
        {"token": "```rig\n", "margin": 10.0, "top_alts": []},
        {"token": "entry:\n", "margin": 10.0, "top_alts": []},
        {"token": "  %a: i64 = add.i64 %x, 1:i64\n", "margin": 9.0, "top_alts": [("add", -0.01)]},
        {"token": "  %b: i64 = xor.i64 %a, 5:i64\n", "margin": 0.05, "top_alts": [("and", -0.5), ("or", -0.55)]},
        {"token": "  ret %b\n```", "margin": 10.0, "top_alts": []},
    ]
    holes = extract_sketch_holes(body, header, token_logprobs=toks, raw_text=raw_text)
    assert len(holes) >= 2
    assert holes[0].line_idx == 2  # `xor` line ranked FIRST by low margin + unused param boost!
    # Also check unused param `%key` was automatically proposed as a choice!
    assert any("%key" in ch.specialized_line for ch in holes[0].choices)
