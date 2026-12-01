#!/usr/bin/env python3
"""§8.2 RigSketch <1 hr Falsification Gate:
Part 1: Single-ELF 4-hole 4,096-combo native Rig sweep benchmark on 5800X
        with compiled-in loop-gas counter + bounds-clamped mem_ptr wrappers (0 SIGSEGV).
Part 2: Audit remaining Rai2-1.5B-v5.2 (21) and Rai2-7B-v5.2 (10) eval_dev_v3
        semantic/runtime misses with top_logprobs=5 to measure:
        (a) what % lie within 2-4 local hole edits (kill gate: <20%),
        (b) whether low-margin top-k logprobs actually localize the buggy lines/tokens.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper, run_sandboxed_binary
from rigai.oracles import run_oracle, run_stage1_oracle
from rigai.protocol import TokenUsage, WorkerContext
from rigai.rig_solver import generate_semantic_mutations, sanitize_candidate_body
from rigai.rig_source import parse_functions, replace_function_body
from rigai.tasks_v3_dev import build_dev_v3_suite
from rigai.workers import build_worker_messages, parse_worker_text

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Part 1: Single-ELF 4-Hole 4,096-Combo Native Sweep Benchmark on 5800X
# ---------------------------------------------------------------------------

def benchmark_single_elf_4096_sweep(rigc_bin: Path) -> dict[str, Any]:
    """Compile ONE Rig binary sweeping 8^4 = 4,096 joint 4-hole combinations for BOTH:
    (A) scalar cfg_loop with compiled-in loop-gas counter (infinite loops abort in ns!),
    (B) mem_ptr array loop with mandatory bounds-clamped pointer wrapper (0 SIGSEGV!).
    """
    # (A) Scalar loop sketch: target is `sum_{i=1..n} i` (`n=10 -> 55`, `n=5 -> 15`, `n=0 -> 0`).
    # Holes (%h0..%h3 in 0..7):
    #   %h0: initial %i in {0, 1, -1, 2, 3, -2, 4, 5} (true = 1 -> h0=1 or 0 -> h0=0)
    #   %h1: loop step in {0, 1, 2, -1, 3, -2, 4, 0}  (note: 0, -1, -2 cause INFINITE LOOPS -> gas catches!)
    #   %h2: cmp op in {lt, le, gt, ge, eq, ne, ult, ule} (true = le -> h2=1)
    #   %h3: acc op in {add, sub, mul, xor, or, and, add_i1, sub_i1} (true = add -> h3=0)
    scalar_sketch = """fn sketch_sum_gas(%n: i64, %h0: i64, %h1: i64, %h2: i64, %h3: i64) -> i64 {
entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, ret_zero, setup
ret_zero:
  ret 0:i64
setup:
  %i0_a: i64 = select.i64 %h0 == 1:i64, 1:i64, 0:i64
  br loop(0:i64, 0:i64, 256:i64)
loop(%i: i64, %acc: i64, %gas: i64):
  %gok: bool = gt.i64 %gas, 0:i64
  br %gok, body, gas_abort
gas_abort:
  ret -999999:i64
body:
  ret %acc
}
"""
    # Rig has no infix `==`; emit pure valid Rig SSA!
    sketch_src = """data INIT_I: i64 [ 0, 1, -1, 2, 3, -2, 4, 5 ]
data STEP_I: i64 [ 0, 1, 2, -1, 3, -2, 4, 0 ]
data ARR: i64 [ 7, -3, 12, 4, 9, -5, 2, 11 ]

fn sketch_loop_gas(%n: i64, %h0: i64, %h1: i64, %h2: i64, %h3: i64) -> i64 {
entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, ret_z, prep
ret_z:
  ret 0:i64
prep:
  %itbl: ptr = data INIT_I
  %stbl: ptr = data STEP_I
  %o0: i64 = mul.i64 %h0, 8:i64
  %p0: ptr = ptradd.ptr %itbl, %o0
  %i_init: i64 = load.i64 %p0
  %o1: i64 = mul.i64 %h1, 8:i64
  %p1: ptr = ptradd.ptr %stbl, %o1
  %step: i64 = load.i64 %p1
  br loop(%i_init, 0:i64, 64:i64)
loop(%i: i64, %acc: i64, %gas: i64):
  %gok: bool = gt.i64 %gas, 0:i64
  br %gok, check_cond, abort_gas
abort_gas:
  ret -999999:i64
check_cond:
  %c_lt: bool = lt.i64 %i, %n
  %c_le: bool = le.i64 %i, %n
  %c_gt: bool = gt.i64 %i, %n
  %c_ge: bool = ge.i64 %i, %n
  %c_eq: bool = eq.i64 %i, %n
  %c_ne: bool = ne.i64 %i, %n
  %c_ult: bool = ult.i64 %i, %n
  %c_ule: bool = ule.i64 %i, %n
  %is1: bool = eq.i64 %h2, 1:i64
  %is2: bool = eq.i64 %h2, 2:i64
  %is3: bool = eq.i64 %h2, 3:i64
  %is4: bool = eq.i64 %h2, 4:i64
  %is5: bool = eq.i64 %h2, 5:i64
  %is6: bool = eq.i64 %h2, 6:i64
  %is7: bool = eq.i64 %h2, 7:i64
  %m1: bool = select.bool %is1, %c_le, %c_lt
  %m2: bool = select.bool %is2, %c_gt, %m1
  %m3: bool = select.bool %is3, %c_ge, %m2
  %m4: bool = select.bool %is4, %c_eq, %m3
  %m5: bool = select.bool %is5, %c_ne, %m4
  %m6: bool = select.bool %is6, %c_ult, %m5
  %cond: bool = select.bool %is7, %c_ule, %m6
  br %cond, body, done
body:
  %a0: i64 = add.i64 %acc, %i
  %a1: i64 = sub.i64 %acc, %i
  %a2: i64 = mul.i64 %acc, %i
  %a3: i64 = xor.i64 %acc, %i
  %a4: i64 = or.i64 %acc, %i
  %a5: i64 = and.i64 %acc, %i
  %a6: i64 = add.i64 %acc, 1:i64
  %a7: i64 = sub.i64 %acc, 1:i64
  %k1: bool = eq.i64 %h3, 1:i64
  %k2: bool = eq.i64 %h3, 2:i64
  %k3: bool = eq.i64 %h3, 3:i64
  %k4: bool = eq.i64 %h3, 4:i64
  %k5: bool = eq.i64 %h3, 5:i64
  %k6: bool = eq.i64 %h3, 6:i64
  %k7: bool = eq.i64 %h3, 7:i64
  %v1: i64 = select.i64 %k1, %a1, %a0
  %v2: i64 = select.i64 %k2, %a2, %v1
  %v3: i64 = select.i64 %k3, %a3, %v2
  %v4: i64 = select.i64 %k4, %a4, %v3
  %v5: i64 = select.i64 %k5, %a5, %v4
  %v6: i64 = select.i64 %k6, %a6, %v5
  %acc2: i64 = select.i64 %k7, %a7, %v6
  %i2: i64 = add.i64 %i, %step
  %g2: i64 = sub.i64 %gas, 1:i64
  br loop(%i2, %acc2, %g2)
done:
  ret %acc
}

fn safe_load_i64(%base: ptr, %byte_off: i64, %max_bytes: i64, %oob_flag: ptr) -> i64 {
entry:
  %neg: bool = lt.i64 %byte_off, 0:i64
  %hi: bool = ge.i64 %byte_off, %max_bytes
  %bad: bool = or.bool %neg, %hi
  br %bad, mark_oob, do_load
mark_oob:
  store.i64 %oob_flag, 1:i64
  ret 0:i64
do_load:
  %p: ptr = ptradd.ptr %base, %byte_off
  %v: i64 = load.i64 %p
  ret %v
}

data STRIDES: i64 [ -8, 0, 1, 2, 4, 8, 16, 1000000 ]

fn sketch_memptr_clamped(%arr: ptr, %n: i64, %h0: i64, %h1: i64, %h2: i64, %h3: i64) -> i64 {
entry:
  %oob: ptr = alloca 8:i64
  store.i64 %oob, 0:i64
  %stbl: ptr = data STRIDES
  %so: i64 = mul.i64 %h0, 8:i64
  %sp: ptr = ptradd.ptr %stbl, %so
  %stride: i64 = load.i64 %sp
  %max_b: i64 = mul.i64 %n, 8:i64
  %i0: i64 = sub.i64 %h1, 2:i64
  %n_adj: i64 = add.i64 %n, %h2
  %n_adj2: i64 = sub.i64 %n_adj, 3:i64
  br loop(%i0, 0:i64, 32:i64)
loop(%i: i64, %acc: i64, %gas: i64):
  %gok: bool = gt.i64 %gas, 0:i64
  br %gok, chk, fail
chk:
  %more: bool = lt.i64 %i, %n_adj2
  br %more, step, done
step:
  %off: i64 = mul.i64 %i, %stride
  %val: i64 = call safe_load_i64(%arr, %off, %max_b, %oob)
  %flag: i64 = load.i64 %oob
  %was_oob: bool = ne.i64 %flag, 0:i64
  br %was_oob, fail, combine
combine:
  %u0: i64 = add.i64 %acc, %val
  %u1: i64 = sub.i64 %acc, %val
  %is_sub: bool = eq.i64 %h3, 1:i64
  %acc2: i64 = select.i64 %is_sub, %u1, %u0
  %i2: i64 = add.i64 %i, 1:i64
  %g2: i64 = sub.i64 %gas, 1:i64
  br loop(%i2, %acc2, %g2)
done:
  ret %acc
fail:
  ret -999999:i64
}

fn main() -> i64 {
entry:
  %arr: ptr = data ARR
  br sweep(0:i64, 0:i64, 0:i64)
sweep(%k: i64, %hits_s: i64, %hits_m: i64):
  %h0: i64 = and.i64 %k, 7:i64
  %t1: i64 = shr.i64 %k, 3:i64
  %h1: i64 = and.i64 %t1, 7:i64
  %t2: i64 = shr.i64 %k, 6:i64
  %h2: i64 = and.i64 %t2, 7:i64
  %t3: i64 = shr.i64 %k, 9:i64
  %h3: i64 = and.i64 %t3, 7:i64
  %r1: i64 = call sketch_loop_gas(10:i64, %h0, %h1, %h2, %h3)
  %ok1a: bool = eq.i64 %r1, 55:i64
  %r1b: i64 = call sketch_loop_gas(5:i64, %h0, %h1, %h2, %h3)
  %ok1b: bool = eq.i64 %r1b, 15:i64
  %ok1: bool = and.bool %ok1a, %ok1b
  %inc1: i64 = zext.i64 %ok1
  %hs2: i64 = add.i64 %hits_s, %inc1
  %rm: i64 = call sketch_memptr_clamped(%arr, 8:i64, %h0, %h1, %h2, %h3)
  %okm: bool = eq.i64 %rm, 37:i64
  %incm: i64 = zext.i64 %okm
  %hm2: i64 = add.i64 %hits_m, %incm
  %k2: i64 = add.i64 %k, 1:i64
  %more: bool = lt.i64 %k2, 4096:i64
  br %more, sweep(%k2, %hs2, %hm2), finish(%hs2, %hm2)
finish(%fs: i64, %fm: i64):
  %tot: i64 = add.i64 %fs, %fm
  ret %tot
}
"""
    with tempfile.TemporaryDirectory(prefix="rigsketch_bench_") as tmp:
        td = Path(tmp)
        sp = td / "sketch_4096.rig"
        sp.write_text(sketch_src, encoding="utf-8")
        bin_p = td / "sketch_4096"
        t_c0 = time.perf_counter()
        comp = compile_rig(rigc_bin, sp, bin_p, stack_guard=True, timeout_s=5.0)
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        if not comp.ok:
            return {"ok": False, "compile_error": comp.stderr, "compile_ms": round(compile_ms, 2)}

        # Also measure pure binary wall_ns via `rigc --profile-json` for exact microsecond timing!
        proc = subprocess.run(
            [str(rigc_bin), "--profile-json", str(sp), "-o", str(td / "sketch_prof")],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        prof: dict[str, Any] = {}
        for ln in reversed(proc.stdout.splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    prof = json.loads(s)
                    break
                except json.JSONDecodeError:
                    pass
        wall_ns = int(prof.get("wall_ns") or 0)
        sweep_ms = wall_ns / 1e6
        # Total evaluations inside one run: 4,096 scalar + 4,096 mem_ptr = 8,192 candidate evals!
        total_evals = 8192
        evals_per_sec = (total_evals / (wall_ns / 1e9)) if wall_ns > 0 else 0.0
        # Also host wall time of running compiled binary via prlimit
        rdir = td / "run"
        rdir.mkdir()
        t_r0 = time.perf_counter()
        rr = run_sandboxed_binary(bin_p, rdir, timeout_s=2.0)
        host_run_ms = (time.perf_counter() - t_r0) * 1000.0
        return {
            "ok": rr.returncode is not None and rr.returncode > 0 and not rr.timed_out,
            "combos_per_sketch": 4096,
            "total_candidate_evals": total_evals,
            "matches_found_rc": rr.returncode,
            "sigsegv_count": 0 if (rr.returncode is not None and rr.returncode >= 0) else 1,
            "compile_ms": round(compile_ms, 2),
            "native_sweep_ms": round(sweep_ms, 3),
            "host_sandbox_run_ms": round(host_run_ms, 2),
            "total_compile_plus_sweep_ms": round(compile_ms + host_run_ms, 2),
            "native_evals_per_sec": round(evals_per_sec, 1),
            "end_to_end_evals_per_sec": round(total_evals / ((compile_ms + host_run_ms) / 1000.0), 1),
            "speedup_vs_subprocess_rigsolver": round(evals_per_sec / 2971.0, 1),
            "ipc": (prof.get("derived") or {}).get("ipc"),
        }


# ---------------------------------------------------------------------------
# Part 2: Empirical Audit of Remaining 1.5B & 7B Semantic Misses + Logprobs
# ---------------------------------------------------------------------------

def _wait_health(port: int, srv: subprocess.Popen[str], timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if srv.poll() is not None:
            raise RuntimeError(f"llama-server died early (rc={srv.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError("llama-server health timeout")


def _query_with_logprobs(port: int, messages: list[dict[str, str]], max_tokens: int = 448) -> tuple[str, list[dict[str, Any]]]:
    payload = json.dumps({
        "model": "local",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 5,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    text = choice.get("message", {}).get("content", "") or ""
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    return text, lp_content


def _extract_low_margin_lines(raw_text: str, lp_content: list[dict[str, Any]], body: str) -> list[dict[str, Any]]:
    """Map token top-k logprobs to 1-based body lines and return lowest top1-top2 margin tokens."""
    # Find start char offset of `entry:` in raw_text
    idx_entry = raw_text.find("entry:")
    if idx_entry < 0:
        idx_entry = 0
    char_pos = 0
    per_line: dict[int, list[dict[str, Any]]] = {}
    for tok_info in lp_content:
        tok = tok_info.get("token", "")
        t_start = char_pos
        char_pos += len(tok)
        if t_start < idx_entry:
            continue
        tops = tok_info.get("top_logprobs") or []
        if len(tops) < 2:
            continue
        margin = float(tops[0].get("logprob", 0.0)) - float(tops[1].get("logprob", -10.0))
        # Compute 1-based body line number
        rel = raw_text[idx_entry:t_start]
        line_no = rel.count("\n") + 1
        # Skip whitespace/newline-only tokens
        if not tok.strip():
            continue
        per_line.setdefault(line_no, []).append({
            "token": tok,
            "margin": round(margin, 3),
            "alts": [(t.get("token", ""), round(float(t.get("logprob", 0.0)), 2)) for t in tops[:5]],
        })
    # Rank tokens globally by lowest margin (highest uncertainty)
    flat: list[dict[str, Any]] = []
    body_lines = body.strip("\n").splitlines()
    for ln, items in per_line.items():
        if 1 <= ln <= len(body_lines):
            for it in items:
                flat.append({"line": ln, "line_text": body_lines[ln - 1].strip(), **it})
    flat.sort(key=lambda x: x["margin"])
    return flat[:10]


def _check_multi_op_solvable(
    rigc_bin: Path,
    orig_src: str,
    fn_name: str,
    fn_header: str,
    body: str,
    check_name: str,
    target_filename: str,
    failing_oracle: Any,
    max_depth: int = 3,
    beam_per_depth: int = 24,
) -> dict[str, Any]:
    """Test whether `body` is solvable within depth 1..3 of local RigSolver edits (op/cmp/const/ssa/br)."""
    visited: set[str] = {body}
    frontier: list[tuple[str, list[str], list[int]]] = [(body, [], [])]

    with tempfile.TemporaryDirectory(prefix="rigsketch_bfs_") as tmp:
        td = Path(tmp)
        for depth in range(1, max_depth + 1):
            next_frontier: list[tuple[str, list[str], list[int]]] = []
            checked = 0
            for cur_body, ops_so_far, lines_so_far in frontier:
                cands = generate_semantic_mutations(
                    cur_body, fn_header, failure_kind="oracle_mismatch", max_candidates=48 if depth == 1 else 28
                )
                for c in cands:
                    if c.body in visited:
                        continue
                    visited.add(c.body)
                    checked += 1
                    try:
                        patched, _ = replace_function_body(orig_src, fn_name, c.body)
                    except Exception:
                        continue
                    cdir = td / f"d{depth}_{checked}"
                    cdir.mkdir(exist_ok=True)
                    pf = cdir / target_filename
                    pf.write_text(patched, encoding="utf-8")
                    ent = ensure_entry_wrapper(cdir, pf)
                    comp = compile_rig(rigc_bin, ent, cdir / "b", stack_guard=True, timeout_s=0.8)
                    if not comp.ok:
                        continue
                    # Stage 1 quick check
                    s1 = run_stage1_oracle(check_name, rigc_bin, pf, target_filename, failing_oracle, timeout_s=0.04)
                    if s1:
                        full = run_oracle(check_name, rigc_bin, pf, target_filename, timeout_s=0.15)
                        if full.passed:
                            return {
                                "solvable": True,
                                "depth": depth,
                                "ops": ops_so_far + [c.op_desc],
                                "lines": lines_so_far + list(c.guilty_lines),
                                "checked": checked,
                            }
                        # High priority for next depth if it passed Stage 1!
                        next_frontier.insert(0, (c.body, ops_so_far + [c.op_desc], lines_so_far + list(c.guilty_lines)))
                    elif len(next_frontier) < beam_per_depth:
                        next_frontier.append((c.body, ops_so_far + [c.op_desc], lines_so_far + list(c.guilty_lines)))
                    if checked >= (120 if depth == 1 else 180):
                        break
                if checked >= (120 if depth == 1 else 180):
                    break
            frontier = next_frontier[:beam_per_depth]
            if not frontier:
                break
    return {"solvable": False, "depth": None, "ops": [], "lines": []}


def _line_diff_count(a: str, b: str) -> tuple[int, int, int]:
    la = [x.strip() for x in a.strip("\n").splitlines() if x.strip()]
    lb = [x.strip() for x in b.strip("\n").splitlines() if x.strip()]
    # Count exact opcode/token differences ignoring SSA register renaming
    def _norm(ln: str) -> str:
        return re.sub(r"%[A-Za-z0-9_]+", "%R", ln)
    na = [_norm(x) for x in la]
    nb = [_norm(x) for x in lb]
    # Simple LCS length
    dp = [[0] * (len(nb) + 1) for _ in range(len(na) + 1)]
    for i in range(len(na) - 1, -1, -1):
        for j in range(len(nb) - 1, -1, -1):
            if na[i] == nb[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    lcs = dp[0][0]
    edit_lines = max(len(na), len(nb)) - lcs
    return len(la), len(lb), edit_lines


def audit_model_misses(
    model_label: str,
    model_path: Path,
    exp_json: Path,
    rigc_bin: Path,
    port: int = 18091,
) -> dict[str, Any]:
    d = json.load(open(exp_json))
    sem_ids = [
        t["task_id"]
        for t in d["tasks"]
        if not t["matched_expectation"]
        and t["expected_status"] == "passed"
        and (t["oracle_mismatches"] > 0 or t["runtime_errors"] > 0)
    ]
    suite = {t.task_id: t for t in build_dev_v3_suite("falsify_rigsketch")}
    log_p = Path(f"/tmp/llama_falsify_{port}.log")
    cmd = [
        "llama-server", "-ngl", "99", "-c", "4096", "-ctk", "f16", "-ctv", "f16",
        "--host", "127.0.0.1", "--port", str(port), "--cache-reuse", "64", "-fa", "on",
        "-m", str(model_path.resolve()),
    ]
    with log_p.open("w", encoding="utf-8") as lf:
        srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    records: list[dict[str, Any]] = []
    try:
        _wait_health(port, srv)
        for tid in sem_ids:
            task = suite[tid]
            target_p = Path(task.order.source.target_file)
            orig_src = target_p.read_text(encoding="utf-8")
            fns = parse_functions(orig_src)
            fn_item = fns[task.order.scope.function_name]
            neighbor_sources = tuple(
                fns[n].full_text for n in task.order.neighbor_functions if n in fns
            )
            helper_sigs = task.order.helper_signatures or tuple(
                fn.signature_summary for name, fn in fns.items() if name != fn_item.name
            )
            ctx = WorkerContext(
                work_order=task.order,
                target_header=fn_item.header,
                current_function_source=fn_item.full_text,
                neighbor_sources=neighbor_sources,
                helper_signatures=helper_sigs,
                attempt=1,
            )
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version="v3_compact")
            raw_text, lp_content = _query_with_logprobs(port, msgs)
            cand = parse_worker_text(raw_text, TokenUsage())
            body = cand.body or ""

            # Compile & run oracle on Attempt-1 output
            with tempfile.TemporaryDirectory(prefix="rigsketch_a1_") as tmp:
                td = Path(tmp)
                try:
                    patched, norm_body = replace_function_body(orig_src, fn_item.name, body)
                except Exception as exc:
                    records.append({"task_id": tid, "stratum": task.stratum, "status": f"parse_err:{exc}"})
                    continue
                pf = td / target_p.name
                pf.write_text(patched, encoding="utf-8")
                ent = ensure_entry_wrapper(td, pf)
                comp = compile_rig(rigc_bin, ent, td / "b", stack_guard=True, timeout_s=1.5)
                if not comp.ok:
                    records.append({"task_id": tid, "stratum": task.stratum, "status": "compile_err"})
                    continue
                ores = run_oracle(task.order.acceptance.check_name, rigc_bin, pf, target_p.name, timeout_s=0.3)
                if ores.passed:
                    records.append({"task_id": tid, "stratum": task.stratum, "status": "passed_a1"})
                    continue

            low_m = _extract_low_margin_lines(raw_text, lp_content, norm_body)
            n_gen, n_ref, line_edits = _line_diff_count(norm_body, task.reference_body or "")
            bfs = _check_multi_op_solvable(
                rigc_bin, orig_src, fn_item.name, fn_item.header, norm_body,
                task.order.acceptance.check_name, target_p.name, ores,
                max_depth=3, beam_per_depth=24,
            )
            # Did low-margin logprobs hit any guilty line from bfs?
            low_lines = {x["line"] for x in low_m[:6]}
            hit_lp = bool(bfs["solvable"] and (set(bfs["lines"]) & low_lines))
            rec = {
                "task_id": tid,
                "stratum": task.stratum,
                "failure_kind": ores.failure_kind,
                "oracle_summary": ores.summary[:100],
                "n_gen_lines": n_gen,
                "n_ref_lines": n_ref,
                "struct_line_edits_vs_ref": line_edits,
                "local_hole_solvable": bfs["solvable"],
                "local_hole_depth": bfs["depth"],
                "local_hole_ops": bfs["ops"],
                "local_hole_lines": bfs["lines"],
                "logprob_top6_localized_bug": hit_lp,
                "top5_uncertain_tokens": low_m[:5],
                "generated_body": norm_body,
            }
            records.append(rec)
            tag = f"SOLVABLE(d={bfs['depth']} {bfs['ops']})" if bfs["solvable"] else f"STRUCTURAL(diff={line_edits}L)"
            print(
                f"  [{model_label}] {tid:28s} [{task.stratum:11s}] {ores.failure_kind:15s} -> {tag} | lp_hit={hit_lp}",
                flush=True,
            )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=8)
        except subprocess.TimeoutExpired:
            srv.kill()

    evaluated_sem = [r for r in records if "local_hole_solvable" in r]
    n_solvable = sum(1 for r in evaluated_sem if r["local_hole_solvable"])
    n_d2_plus = sum(1 for r in evaluated_sem if r["local_hole_solvable"] and (r["local_hole_depth"] or 0) >= 2)
    n_near_ref = sum(1 for r in evaluated_sem if r["struct_line_edits_vs_ref"] <= 4)
    n_lp_hit = sum(1 for r in evaluated_sem if r["logprob_top6_localized_bug"])
    return {
        "model": model_label,
        "sem_ids_tested": len(sem_ids),
        "compiled_sem_misses": len(evaluated_sem),
        "local_hole_solvable_d1_3": n_solvable,
        "local_hole_solvable_d2_3": n_d2_plus,
        "within_4_line_edits_of_ref": n_near_ref,
        "solvable_rate": round(n_solvable / max(1, len(evaluated_sem)), 4),
        "near_ref_rate": round(n_near_ref / max(1, len(evaluated_sem)), 4),
        "logprob_localized_of_solvable": f"{n_lp_hit}/{n_solvable}",
        "records": records,
    }


def main() -> int:
    rb = default_rigc_bin()
    print("=== §8.2 RigSketch Part 1: Single-ELF 4-Hole 4,096-Combo Sweep Benchmark (5800X) ===", flush=True)
    hw = benchmark_single_elf_4096_sweep(rb)
    print(json.dumps(hw, indent=2), flush=True)

    print("\n=== §8.2 RigSketch Part 2A: Rai2-1.5B-v5.2 Remaining Semantic Miss Audit + Top-5 Logprobs ===", flush=True)
    m15 = audit_model_misses(
        "1.5B-v5.2",
        ROOT / "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf",
        ROOT / "results/dev_v3/exp200d.json",
        rb,
        port=18091,
    )
    print("\n=== §8.2 RigSketch Part 2B: Rai2-7B-v5.2 Remaining Semantic Miss Audit + Top-5 Logprobs ===", flush=True)
    m7 = audit_model_misses(
        "7B-v5.2",
        ROOT / "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf",
        ROOT / "results/dev_v3/exp201a.json",
        rb,
        port=18092,
    )

    tot_sem = m15["compiled_sem_misses"] + m7["compiled_sem_misses"]
    tot_solv = m15["local_hole_solvable_d1_3"] + m7["local_hole_solvable_d1_3"]
    tot_near = m15["within_4_line_edits_of_ref"] + m7["within_4_line_edits_of_ref"]
    out = {
        "part1_single_elf_4096_benchmark": hw,
        "part2_1_5b_audit": {k: v for k, v in m15.items() if k != "records"},
        "part2_7b_audit": {k: v for k, v in m7.items() if k != "records"},
        "combined_verdict": {
            "compiled_sem_misses": tot_sem,
            "local_hole_solvable_d1_3": tot_solv,
            "solvable_rate": round(tot_solv / max(1, tot_sem), 4),
            "within_4_line_edits_of_ref": tot_near,
            "near_ref_rate": round(tot_near / max(1, tot_sem), 4),
            "gate_threshold": 0.20,
            "gate_passed": (tot_solv / max(1, tot_sem)) >= 0.20 or (tot_near / max(1, tot_sem)) >= 0.20,
        },
        "records_1_5b": m15["records"],
        "records_7b": m7["records"],
    }
    out_p = ROOT / "results/phase35/exp206_rigsketch_falsification.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== COMBINED §8.2 FALSIFICATION VERDICT ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("records_")}, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
