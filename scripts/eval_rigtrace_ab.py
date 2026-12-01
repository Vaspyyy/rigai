#!/usr/bin/env python3
"""Priority 2 (§8.6a RigTrace) Controlled Zero-Shot A/B Test:
Compare Attempt-2 repair with standard `format_compact_repair_tail` (Control A) vs
`format_compact_repair_tail` + `RigTrace` concrete runtime value table (Treatment B)
across ALL Attempt-1 semantic/runtime misses of Rai2-7B-v5.2 and Rai2-1.5B-v5.2
on eval_dev_v3 scalar strata (`int_bit`, `cfg_loop`, `float_simd`, `repair_semantic`).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper, get_rigc_git_revision
from rigai.oracles import run_oracle
from rigai.protocol import RepairFeedback, WorkerContext
from rigai.rig_source import RigSourceError, parse_functions, replace_function_body
from rigai.rig_trace import capture_concrete_trace
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.workers import OpenAICompatWorker

ROOT = Path(__file__).resolve().parents[1]


def _wait_health(port: int, srv: subprocess.Popen[str], timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if srv.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({srv.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError("llama-server health timeout")


def _verify_body(
    rigc_bin: Path, orig_src: str, fn_name: str, body: str, check_name: str, target_filename: str
) -> tuple[bool, Any]:
    with tempfile.TemporaryDirectory(prefix="rigtrace_v_") as tmp:
        td = Path(tmp)
        try:
            patched, norm_b = replace_function_body(orig_src, fn_name, body)
        except RigSourceError:
            return False, None
        pf = td / target_filename
        pf.write_text(patched, encoding="utf-8")
        ent = ensure_entry_wrapper(td, pf)
        comp = compile_rig(rigc_bin, ent, td / "b", stack_guard=True, timeout_s=1.5)
        if not comp.ok:
            return False, None
        ores = run_oracle(check_name, rigc_bin, pf, target_filename, timeout_s=0.35)
        return ores.passed, (ores, norm_b)


def run_ab_for_model(
    model_label: str,
    model_path: Path,
    rigc_bin: Path,
    port: int,
) -> dict[str, Any]:
    rev = get_rigc_git_revision(rigc_bin)
    suite = [
        t for t in build_dev_v3_suite(rev)
        if t.expected_status.value == "passed"
        and t.stratum in ("int_bit", "cfg_loop", "float_simd", "repair_semantic")
    ]
    log_p = Path(f"/tmp/llama_rigtrace_{port}.log")
    cmd = [
        "llama-server", "-ngl", "99", "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0",
        "--host", "127.0.0.1", "--port", str(port), "--cache-reuse", "64", "-fa", "on",
        "--spec-type", "ngram-simple,ngram-cache",
        "--lookup-cache-static", str(ROOT / "data/rig_ngram_v32k_v5_aligned.bin"),
        "--spec-ngram-simple-size-m", "16",
        "-m", str(model_path.resolve()),
    ]
    with log_p.open("w", encoding="utf-8") as lf:
        srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)

    records: list[dict[str, Any]] = []
    try:
        _wait_health(port, srv)
        worker = OpenAICompatWorker(
            base_url=f"http://127.0.0.1:{port}",
            model=model_label,
            temperature=0.0,
            max_tokens=448,
            prompt_version="v3_compact",
        )
        for task in suite:
            tp = Path(task.order.source.target_file)
            orig_src = tp.read_text(encoding="utf-8")
            fns = parse_functions(orig_src)
            fn_item = fns[task.order.scope.function_name]
            neighbor_sources = tuple(
                fns[n].full_text for n in task.order.neighbor_functions if n in fns
            )
            helper_sigs = task.order.helper_signatures or tuple(
                fn.signature_summary for name, fn in fns.items() if name != fn_item.name
            )
            ctx1 = WorkerContext(
                work_order=task.order,
                target_header=fn_item.header,
                current_function_source=fn_item.full_text,
                neighbor_sources=neighbor_sources,
                helper_signatures=helper_sigs,
                attempt=1,
            )
            cand1 = worker.propose(ctx1)
            if cand1.kind != "patch" or not cand1.body:
                continue
            ok1, res1 = _verify_body(
                rigc_bin, orig_src, fn_item.name, cand1.body, task.order.acceptance.check_name, tp.name
            )
            if ok1 or res1 is None:
                continue  # Passed Attempt-1 or compile error (not a semantic/runtime miss!)

            ores1, norm_b1 = res1
            # Extract failing input args (or probe `(6, ...)` for infinite-loop runtime_error)
            probe_args = None
            if isinstance(ores1.failing_input, dict) and isinstance(ores1.failing_input.get("args"), (list, tuple)):
                probe_args = list(ores1.failing_input["args"])
            elif ores1.failure_kind == "runtime_error" and all(t in ("i64", "i32", "f32", "f64", "bool") for t in fn_item.params):
                probe_args = [6 if t in ("i64", "i32") else (1.5 if t in ("f32", "f64") else True) for t in fn_item.params]

            tr = (
                capture_concrete_trace(fn_item.header, norm_b1, probe_args, expected=ores1.expected)
                if probe_args is not None
                else None
            )
            if tr is None or not tr.ok or not tr.trace_text:
                continue  # Non-scalar signature (e.g. mem_ptr repair_semantic); skip from scalar trace A/B

            fb_kind = "runtime_error" if ores1.failure_kind == "runtime_error" else "oracle_mismatch"
            fb_a = RepairFeedback(
                kind=fb_kind,
                summary=ores1.summary,
                failing_input=ores1.failing_input,
                expected=ores1.expected,
                actual=ores1.actual,
                failed_body=norm_b1,
                runtime_trace=None,
            )
            fb_b = RepairFeedback(
                kind=fb_kind,
                summary=ores1.summary,
                failing_input=ores1.failing_input,
                expected=ores1.expected,
                actual=ores1.actual,
                failed_body=norm_b1,
                runtime_trace=tr.trace_text,
            )

            ctx2_a = WorkerContext(
                work_order=task.order,
                target_header=fn_item.header,
                current_function_source=fn_item.full_text,
                neighbor_sources=neighbor_sources,
                helper_signatures=helper_sigs,
                attempt=2,
                feedback=fb_a,
            )
            ctx2_b = WorkerContext(
                work_order=task.order,
                target_header=fn_item.header,
                current_function_source=fn_item.full_text,
                neighbor_sources=neighbor_sources,
                helper_signatures=helper_sigs,
                attempt=2,
                feedback=fb_b,
            )

            cand2_a = worker.propose(ctx2_a)
            ok2_a = False
            if cand2_a.kind == "patch" and cand2_a.body:
                ok2_a, _ = _verify_body(
                    rigc_bin, orig_src, fn_item.name, cand2_a.body, task.order.acceptance.check_name, tp.name
                )

            cand2_b = worker.propose(ctx2_b)
            ok2_b = False
            if cand2_b.kind == "patch" and cand2_b.body:
                ok2_b, _ = _verify_body(
                    rigc_bin, orig_src, fn_item.name, cand2_b.body, task.order.acceptance.check_name, tp.name
                )

            delta_tok = cand2_b.usage.prompt_tokens - cand2_a.usage.prompt_tokens
            rec = {
                "task_id": task.task_id,
                "stratum": task.stratum,
                "failure_kind": fb_kind,
                "trace_status": tr.status,
                "trace_ms": round(tr.elapsed_ms, 3),
                "trace_prompt_delta_tok": delta_tok,
                "a_cached_tok": cand2_a.usage.cached_tokens,
                "b_cached_tok": cand2_b.usage.cached_tokens,
                "control_a_passed": ok2_a,
                "treatment_b_passed": ok2_b,
                "trace_preview": tr.trace_text,
            }
            records.append(rec)
            tag = "WIN(+B)" if (ok2_b and not ok2_a) else ("LOSS(-B)" if (ok2_a and not ok2_b) else ("BOTH" if ok2_a else "NONE"))
            print(
                f"  [{model_label}] {task.task_id:26s} [{task.stratum:11s}] A={int(ok2_a)} B={int(ok2_b)} ({tag:8s}) "
                f"| trace={tr.elapsed_ms:.2f}ms +{delta_tok}tok (cache A={cand2_a.usage.cached_tokens} B={cand2_b.usage.cached_tokens})",
                flush=True,
            )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=8)
        except subprocess.TimeoutExpired:
            srv.kill()

    n = len(records)
    a_pass = sum(1 for r in records if r["control_a_passed"])
    b_pass = sum(1 for r in records if r["treatment_b_passed"])
    wins = [r["task_id"] for r in records if r["treatment_b_passed"] and not r["control_a_passed"]]
    losses = [r["task_id"] for r in records if r["control_a_passed"] and not r["treatment_b_passed"]]
    mean_tr_ms = sum(r["trace_ms"] for r in records) / max(1, n)
    mean_dtok = sum(r["trace_prompt_delta_tok"] for r in records) / max(1, n)
    return {
        "model": model_label,
        "traced_sem_misses": n,
        "control_a_rescued": a_pass,
        "treatment_b_rescued": b_pass,
        "control_a_rate": round(a_pass / max(1, n), 4),
        "treatment_b_rate": round(b_pass / max(1, n), 4),
        "net_delta_tasks": b_pass - a_pass,
        "wins_b_only": wins,
        "losses_a_only": losses,
        "mean_trace_capture_ms": round(mean_tr_ms, 3),
        "mean_tail_delta_tok": round(mean_dtok, 1),
        "records": records,
    }


def main() -> int:
    rb = default_rigc_bin()
    print("=== §8.6a RigTrace Zero-Shot A/B: Rai2-7B-v5.2 Q4_K_M ===", flush=True)
    r7 = run_ab_for_model(
        "Rai2-7B-v5.2",
        ROOT / "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf",
        rb,
        port=18093,
    )
    print("\n=== §8.6a RigTrace Zero-Shot A/B: Rai2-1.5B-v5.2 IQ4_XS ===", flush=True)
    r15 = run_ab_for_model(
        "Rai2-1.5B-v5.2",
        ROOT / "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf",
        rb,
        port=18094,
    )
    summary = {
        "7b_v52": {k: v for k, v in r7.items() if k != "records"},
        "1_5b_v52": {k: v for k, v in r15.items() if k != "records"},
        "verdict": (
            "KEEP_DEFAULT_ON"
            if (r7["net_delta_tasks"] > 0 and r15["net_delta_tasks"] >= 0)
            else ("KEEP_OPT_IN_FOR_RLEF" if (r7["net_delta_tasks"] == 0 or r15["net_delta_tasks"] > 0) else "NEGATIVE_ZERO_SHOT_RLEF_ONLY")
        ),
    }
    out = {"summary": summary, "records_7b": r7["records"], "records_1_5b": r15["records"]}
    out_p = ROOT / "results/phase35/exp208_rigtrace_ab.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== §8.6a RIGTRACE A/B SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
