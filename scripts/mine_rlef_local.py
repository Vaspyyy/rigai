#!/usr/bin/env python3
"""Fast local RTX 3070 + 5800X On-Policy RFT & Student RLEF Repair Miner via llama-server.

Uses any trained GGUF (e.g. Rai2-7B-v5, Rai2-Qwen3-4B-v5, Rai2-3B-v5, Rai2-1.5B-v5) running on
llama-server (+ ngram-cache!) to roll out K candidates per executable problem from
`data/rig_rft_problem_bank.jsonl`, verifies all rollouts in parallel across 12 CPU threads via
real `rigc --stack-guard` + independent native ELF / `cpu_dispatch` oracles, and harvests:
  1. Verified concise RFT solutions (`--out-rft`)
  2. Authentic On-Policy Student RLEF Attempt-2 repair trajectories (`--out-rlef`) formatted in
     exact Upgrade-1 prefix-preserving SSA backward-slice repair format!
  3. Optional Attempt-2 live teacher rescue on failed attempt-1 rollouts where attempt-1 got 0/K!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from colab_rft_distill import (  # noqa: E402
    PROMPT_VERSION,
    _make_problem_ctx,
    _prob_to_dict,
    verify_candidate_worker,
)
from colab_rlvr_v5 import load_bank, load_verified_solutions  # noqa: E402
from rigai.compiler import default_rigc_bin  # noqa: E402
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3  # noqa: E402
from rigai.protocol import RepairFeedback  # noqa: E402
from rigai.tasks_v3_common import default_stub_for  # noqa: E402
from rigai.workers import build_worker_messages  # noqa: E402


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.is_file() else ""
            raise RuntimeError(f"llama-server exited ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise TimeoutError("llama-server health timeout")


def _chat(port: int, msgs: list[dict[str, str]], temp: float, max_tokens: int) -> str:
    payload = json.dumps({
        "model": "local",
        "messages": msgs,
        "temperature": temp,
        "top_p": 0.95 if temp > 0.0 else 1.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"] or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--lookup-cache-static", default="")
    ap.add_argument("--bank", default="data/rig_rft_problem_bank.jsonl")
    ap.add_argument("--ref-rft", nargs="*", default=[])
    ap.add_argument("--out-rft", default="data/rig_rft_local_v5.jsonl")
    ap.add_argument("--out-rlef", default="data/rig_rlef_local_v5.jsonl")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--k-rollouts", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=448)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rigc_bin = default_rigc_bin()
    probs = load_bank(Path(args.bank))
    import random
    random.Random(args.seed).shuffle(probs)
    if args.limit > 0 and len(probs) > args.limit:
        probs = probs[: args.limit]
    known_sols = load_verified_solutions([Path(p) for p in args.ref_rft if p])

    cmd = [
        "llama-server", "-ngl", "99",
        "-m", str(Path(args.model_path).resolve()),
        "-c", str(args.ctx), "-ctk", "q8_0", "-ctv", "q8_0",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--cache-reuse", "64", "-fa", "on",
        "--spec-type", "ngram-simple,ngram-cache",
        "--spec-ngram-simple-size-m", "16",
    ]
    if args.lookup_cache_static and Path(args.lookup_cache_static).is_file():
        cmd.extend(["--lookup-cache-static", str(Path(args.lookup_cache_static).resolve())])
    if args.no_think:
        cmd.extend(["--reasoning", "off", "--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}'])

    log_path = Path("/tmp/mine_rlef_srv.log")
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    rft_recs: list[dict[str, Any]] = []
    rlef_recs: list[dict[str, Any]] = []
    solved_a1 = 0
    rescued_a2 = 0

    try:
        _wait_health(args.port, proc, log_path)
        print(f"[mine_local] Server ready | bank={len(probs)} | k={args.k_rollouts}", flush=True)

        p_dicts = [_prob_to_dict(p) for p in probs]
        ex = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers)
        try:
            for pi, p in enumerate(probs):
                assert p.fn_name not in FORBIDDEN_EVAL_NAMES_V3
                ctx1 = _make_problem_ctx(p, default_stub_for(p.ret), attempt=1)
                msgs1 = build_worker_messages(ctx1, raw_output=False, prompt_version=PROMPT_VERSION)

                # Rollout 0 = greedy; rollouts 1..K-1 = sampled (only if greedy failed OR for diversity!)
                raw0 = _chat(args.port, msgs1, 0.0, args.max_tokens)
                res0 = verify_candidate_worker((p_dicts[pi], raw0, str(rigc_bin)))
                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                if res0["passed"]:
                    passes.append(res0)
                else:
                    fails.append(res0)
                    # Sample additional rollouts + try live attempt-2 repair!
                    raws = [_chat(args.port, msgs1, args.temp, args.max_tokens) for _ in range(max(1, args.k_rollouts - 1))]
                    futs = [ex.submit(verify_candidate_worker, (p_dicts[pi], rw, str(rigc_bin))) for rw in raws]
                    for fut in futs:
                        r = fut.result()
                        if r["passed"]:
                            passes.append(r)
                        elif r["feedback"] is not None and r["body"]:
                            fails.append(r)

                    # Also try live Attempt-2 repair with Upgrade-1 prefix-preserving backward-slice feedback!
                    if not passes and res0["feedback"] is not None and res0["body"]:
                        fb_d = res0["feedback"]
                        fb = RepairFeedback(
                            kind=fb_d["kind"],
                            summary=fb_d["summary"],
                            diagnostic=fb_d.get("diagnostic"),
                            source_excerpt=fb_d.get("source_excerpt"),
                            failing_input=fb_d.get("failing_input"),
                            expected=fb_d.get("expected"),
                            actual=fb_d.get("actual"),
                            failed_body=fb_d.get("failed_body") or res0["body"],
                            error_slice=fb_d.get("error_slice"),
                        )
                        ctx2 = _make_problem_ctx(p, default_stub_for(p.ret), attempt=2, feedback=fb)
                        msgs2 = build_worker_messages(ctx2, raw_output=False, prompt_version=PROMPT_VERSION)
                        for t_rep in (0.0, 0.55):
                            raw_r = _chat(args.port, msgs2, t_rep, args.max_tokens)
                            rr = verify_candidate_worker((p_dicts[pi], raw_r, str(rigc_bin)))
                            if rr["passed"]:
                                passes.append(rr)
                                rescued_a2 += 1
                                break

                if passes:
                    solved_a1 += 1
                    best = min(passes, key=lambda x: x["n_lines"])
                    best_body = best["body"].strip()
                    known_sols[p.fn_name] = best_body
                    rft_recs.append({
                        "family": p.family,
                        "subkind": "rft_verified",
                        "fn_name": p.fn_name,
                        "messages": msgs1 + [{"role": "assistant", "content": f"```rig\n{best_body}\n```"}],
                        "body": best_body,
                    })

                # Harvest on-policy Upgrade-1 RLEF repair turns for any real student failure!
                target_body = known_sols.get(p.fn_name)
                if target_body and fails:
                    added = 0
                    for fr in fails:
                        if added >= 2 or fr["feedback"] is None or not fr["body"]:
                            continue
                        if fr["body"].strip() == target_body:
                            continue
                        fb_d = fr["feedback"]
                        fb = RepairFeedback(
                            kind=fb_d["kind"],
                            summary=fb_d["summary"],
                            diagnostic=fb_d.get("diagnostic"),
                            source_excerpt=fb_d.get("source_excerpt"),
                            failing_input=fb_d.get("failing_input"),
                            expected=fb_d.get("expected"),
                            actual=fb_d.get("actual"),
                            failed_body=fb_d.get("failed_body") or fr["body"],
                            error_slice=fb_d.get("error_slice"),
                        )
                        ctx2 = _make_problem_ctx(p, default_stub_for(p.ret), attempt=2, feedback=fb)
                        msgs2 = build_worker_messages(ctx2, raw_output=False, prompt_version=PROMPT_VERSION)
                        rlef_recs.append({
                            "family": p.family,
                            "subkind": f"student_rlef_{fr['kind']}",
                            "fn_name": p.fn_name,
                            "messages": msgs2 + [{"role": "assistant", "content": f"```rig\n{target_body}\n```"}],
                            "body": target_body,
                        })
                        added += 1

                if (pi + 1) % 50 == 0 or (pi + 1) == len(probs):
                    Path(args.out_rft).parent.mkdir(parents=True, exist_ok=True)
                    with open(args.out_rft, "w", encoding="utf-8") as fh_rft:
                        for r in rft_recs:
                            fh_rft.write(json.dumps(r, ensure_ascii=False) + "\n")
                    with open(args.out_rlef, "w", encoding="utf-8") as fh_rlef:
                        for r in rlef_recs:
                            fh_rlef.write(json.dumps(r, ensure_ascii=False) + "\n")
                    print(
                        f"  [{pi + 1}/{len(probs)}] solved={solved_a1} ({100*solved_a1/(pi+1):.1f}%) "
                        f"rescued_a2={rescued_a2} rft={len(rft_recs)} rlef={len(rlef_recs)} | {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
        finally:
            ex.shutdown(wait=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        fh.close()
        log_path.unlink(missing_ok=True)
        time.sleep(2.0)

    Path(args.out_rft).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_rft, "w", encoding="utf-8") as fh_rft:
        for r in rft_recs:
            fh_rft.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_rlef, "w", encoding="utf-8") as fh_rlef:
        for r in rlef_recs:
            fh_rlef.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[mine_local DONE] solved={solved_a1}/{len(probs)} rescued_a2={rescued_a2} "
        f"rft={len(rft_recs)} -> {args.out_rft} | rlef={len(rlef_recs)} -> {args.out_rlef} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
