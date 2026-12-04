#!/usr/bin/env python3
"""RigAI Live RSI Telemetry & Progress Dashboard (zero external dependencies).

Serves a dark-mode live web UI on http://127.0.0.1:8787 polling /api/state every 2 seconds:
- Animated mission progress bar parsed live from active GPU run logs
- Live RTX 3070 meters (GPU util %, VRAM MiB, Power W, Temp C, active compute apps, `pulse load`)
- Active RigInfer promoted engine & 101.4x speedup chain
- Color-coded Stage-1, Stage-2 (per-function pills across checkpoints), v7-Kernel, and Phase D cards
- Live RSI cycles ledger timeline + scrolling clean log tail
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_tasks_dir() -> Path:
    env_dir = os.environ.get("RIGAI_TASKS_DIR")
    if env_dir:
        return Path(env_dir)
    # Fall back to repo logs directory when no external agent tasks dir is specified.
    return REPO_ROOT / "logs"


DEFAULT_TASKS_DIR = _default_tasks_dir()

STAGE2_FNS = [
    "riginfer_rwt_q4_dequant_row",
    "riginfer_rwt_q4_gemv_row",
    "riginfer_k_rwt_q4_gemv",
    "riginfer_kv_cache_append_f16",
    "riginfer_softmax_inplace_f32",
    "riginfer_argmax_f32",
    "riginfer_tree_verify_accept",
    "riginfer_rwt_q4_gemv_mat",
    "riginfer_gqa_attn_head_f16",
]

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\r")


def _clean_text(s: str) -> str:
    return ANSI_RE.sub("", s)


def _run_cmd(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout, text=True)
        return out.strip()
    except Exception:
        return ""


def _read_json(path: Path) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def _collect_gpu() -> dict[str, Any]:
    raw = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    gpu: dict[str, Any] = {
        "name": "Unavailable",
        "temp_c": 0,
        "power_w": 0.0,
        "power_limit_w": 240.0,
        "mem_used_mib": 0,
        "mem_total_mib": 8192,
        "util_pct": 0,
        "processes": [],
        "pulse": _run_cmd(["pulse", "load"], timeout=2.0) or "unknown",
    }
    if raw:
        parts = [p.strip() for p in raw.splitlines()[0].split(",")]
        if len(parts) >= 7:
            gpu["name"] = parts[0]
            try:
                gpu["temp_c"] = int(float(parts[1]))
                gpu["power_w"] = round(float(parts[2]), 1)
                gpu["power_limit_w"] = round(float(parts[3]), 1)
                gpu["mem_used_mib"] = int(float(parts[4]))
                gpu["mem_total_mib"] = int(float(parts[5]))
                gpu["util_pct"] = int(float(parts[6]))
            except ValueError:
                pass

    procs_raw = _run_cmd(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]
    )
    if procs_raw:
        procs = []
        for ln in procs_raw.splitlines():
            cols = [c.strip() for c in ln.split(",")]
            if len(cols) >= 3:
                exe = Path(cols[1].split()[0]).name if cols[1] else "proc"
                m_num = re.search(r"(\d+)", cols[2])
                mib = int(m_num.group(1)) if m_num else 0
                procs.append({"pid": cols[0], "name": exe, "mem": cols[2], "mib": mib})
        procs.sort(key=lambda x: x["mib"], reverse=True)
        gpu["processes"] = procs[:6]
    return gpu


def _collect_active_log(tasks_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "file": None,
        "age_s": None,
        "active": False,
        "phase_label": "Idle",
        "progress_pct": 0,
        "progress_detail": "No active task log",
        "tail": [],
    }
    if not tasks_dir.is_dir():
        return info
    logs = sorted(tasks_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    newest = None
    raw = ""
    for cand in logs[:12]:
        try:
            txt = cand.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if "RigAI Live RSI Dashboard running" in txt:
            continue
        if not txt.strip():
            continue
        # Prefer actual training/eval/RSI logs over tiny utility commands
        newest = cand
        raw = txt
        if any(
            k in txt
            for k in ("[P0 ", "[P2 ", "[P3 ", "Starting qlora", "Starting lora", "bucket=", "STAGE-2", "Phase D")
        ):
            break
    if newest is None:
        return info
    now = time.time()
    age_s = max(0.0, now - newest.stat().st_mtime)
    info["file"] = newest.name
    info["age_s"] = round(age_s, 1)
    info["active"] = age_s < 300.0
    lines = [ln for ln in _clean_text(raw).splitlines() if ln.strip()]
    info["tail"] = lines[-45:]

    # Infer structured progress from log patterns
    step_matches = re.findall(r"step\s+(\d+)/(\d+)", "\n".join(lines[-80:]))
    if step_matches:
        cur, tot = int(step_matches[-1][0]), max(1, int(step_matches[-1][1]))
        info["phase_label"] = "Model Training (SFT/QLoRA)"
        info["progress_pct"] = min(100, round(100 * cur / tot, 1))
        info["progress_detail"] = f"Optimizer step {cur} / {tot}"
        return info

    # P0 Factorial Ablation progress (`[P0 Arm 1/6: A]` + `[P0 A 3/9]`)
    full_txt = "\n".join(lines)
    p0_arms = re.findall(r"\[P0 Arm (\d+)/(\d+):\s*([^\]]+)\]", full_txt)
    if p0_arms:
        cur_arm_i, tot_arms, cur_arm_name = int(p0_arms[-1][0]), max(1, int(p0_arms[-1][1])), p0_arms[-1][2].strip()
        p0_nodes = re.findall(r"\[P0\s+(\S+)\s+(\d+)/9\]\s+(\S+)\s+(\S+)", full_txt)
        done_in_cur = sum(1 for a, _, _, _ in p0_nodes if a == cur_arm_name)
        total_slots = tot_arms * 9
        done_slots = (cur_arm_i - 1) * 9 + done_in_cur
        if "Saved P0 Factorial Ablation report" in full_txt:
            info["phase_label"] = "P0 Factorial Ablation Complete!"
            info["progress_pct"] = 100.0
            info["active"] = False
            info["progress_detail"] = f"All {tot_arms} arms complete ({total_slots}/{total_slots} runs)"
        else:
            last_fn = f" ({p0_nodes[-1][2]} -> {p0_nodes[-1][3]})" if p0_nodes else ""
            info["phase_label"] = f"P0 Factorial Ablation — Arm {cur_arm_i}/{tot_arms}: {cur_arm_name}"
            info["progress_pct"] = min(99.5, round(100.0 * done_slots / max(1, total_slots), 1))
            info["progress_detail"] = f"Arm {cur_arm_name}: {done_in_cur}/9 nodes ({done_slots}/{total_slots} total){last_fn}"
        return info

    # P2/P3 cycle phases (4 major phases: Stage-1, Stage-2, Puny Harvest, Phase D1/D2)
    if "[P2 Stage-1" in full_txt or "[P2 Unseen Stage-2" in full_txt or "[P3 Phase D" in full_txt:
        done_phases = 0.0
        total_phases = 4.0
        if "[P2 " not in full_txt and "[P3 Phase D" in full_txt:
            total_phases = 2.0
            label = "Running Phase D1: Autonomous CPU AVX2 Q4 GEMV"
            done_phases = 0.5
            if "[P3 Phase D2]" in full_txt:
                done_phases = 1.5
                label = "Running Phase D2: Autonomous GPU f32x4 k_rmsnorm"
            if "Saved P2/P3 cycle report" in full_txt:
                done_phases = 2.0
                label = "Phase D1 & D2 Complete!"
                info["active"] = False
        else:
            label = "Running Stage-1 Regression Check (9 fns)"
            if "[P2 Stage-1] local=" in full_txt:
                done_phases = 1.0
                label = "Running Unseen Stage-2 Benchmark (9 fns)"
            if "[P2 Stage-2] local=" in full_txt:
                done_phases = 2.0
                label = "Harvesting Authentic Puny 1 Trajectories (18 fns)"
            if "[P2 Harvest]" in full_txt or "[P3 Phase D1]" in full_txt:
                done_phases = 3.0
                label = "Running Phase D1: Autonomous CPU AVX2 Q4 GEMV"
            if "[P3 Phase D2]" in full_txt:
                done_phases = 3.5
                label = "Running Phase D2: Autonomous GPU f32x4 k_rmsnorm"
            if "Saved P2/P3 cycle report" in full_txt:
                done_phases = 4.0
                label = "P2/P3 Cycle Complete!"
                info["active"] = False
        info["phase_label"] = label
        info["progress_pct"] = min(100, round(100 * done_phases / total_phases, 1))
        info["progress_detail"] = f"Phase {done_phases:.1f} / {total_phases:.0f} — {label}"
        return info

    # Per-node Stage-2 diagnostic lines
    node_hits = re.findall(r"^\[([^\]]+)\]\s+(riginfer_\S+)\s+bucket=(\S+)", full_txt, flags=re.M)
    if node_hits:
        tags = list(dict.fromkeys(h[0] for h in node_hits))
        cur_tag = tags[-1]
        in_tag = sum(1 for h in node_hits if h[0] == cur_tag)
        info["phase_label"] = f"Stage-2 Diagnostic ({cur_tag})"
        info["progress_pct"] = min(100, round(100 * in_tag / 9.0, 1))
        info["progress_detail"] = f"{cur_tag}: {in_tag}/9 nodes ({node_hits[-1][1]} -> {node_hits[-1][2]})"
        return info

    if lines:
        info["phase_label"] = "Active GPU Task" if info["active"] else "Last Completed Task"
        info["progress_pct"] = 100 if not info["active"] else 50
        info["progress_detail"] = lines[-1][:110]
    return info


def _collect_stage2_matrix(rsi_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def _add_row(label: str, results: list[dict[str, Any]], source: str) -> None:
        by_fn = {r["fn_name"]: r for r in results if isinstance(r, dict) and "fn_name" in r}
        cells = []
        passed = 0
        compiled = 0
        for fn in STAGE2_FNS:
            r = by_fn.get(fn)
            if not r:
                cells.append({"fn": fn, "status": "none", "detail": ""})
                continue
            if r.get("oracle_ok") or r.get("bucket") == "passed" or (r.get("resolution") == "nano_verified"):
                st = "pass"
                passed += 1
                compiled += 1
            elif r.get("compile_ok"):
                st = "compile"
                compiled += 1
            else:
                st = "fail"
            detail = r.get("bucket") or r.get("resolution") or ""
            cells.append({"fn": fn, "status": st, "detail": detail})
        rows.append({"label": label, "passed": passed, "compiled": compiled, "source": source, "cells": cells})

    tax = _read_json(rsi_dir / "stage2_failure_taxonomy.json")
    if tax:
        _add_row("Baseline 1.5B (v6-RLVR, v4_wire, 1-shot)", tax.get("tier1_results", []), "stage2_failure_taxonomy.json")
        _add_row("Baseline 7B (v5.2, v3_compact, 1-shot)", tax.get("tier2_results", []), "stage2_failure_taxonomy.json")

    d15 = _read_json(rsi_dir / "ablation_15b_v3compact_vs_v4wire.json")
    if isinstance(d15, dict):
        for k in ("v3_s50", "v3_s100"):
            if k in d15:
                _add_row(f"1.5B-v7k ({k}, v3_compact, 1-shot)", d15[k].get("results", []), "ablation_15b_v3compact_vs_v4wire.json")

    d7t = _read_json(rsi_dir / "diag_7b_v7k_true_s40_s60_s80_stage2.json")
    if isinstance(d7t, dict):
        for k in ("7B-true-s40", "7B-true-s60", "7B-true-s80"):
            if k in d7t:
                _add_row(f"TRUE {k} (BF16 v7k, 1-shot)", d7t[k].get("results", []), "diag_7b_v7k_true_s40_s60_s80_stage2.json")

    p2 = _read_json(rsi_dir / "p2_v7k_true_s80_cycle_report.json")
    if isinstance(p2, dict) and p2.get("stage2_unseen_benchmark"):
        _add_row(
            "LIVE P2 Cascade (1.5B-v7k -> 7B-true-s80, 3-att)",
            p2["stage2_unseen_benchmark"].get("nodes", []),
            "p2_v7k_true_s80_cycle_report.json",
        )

    p0 = _read_json(rsi_dir / "p0_factorial_ablation_stage2.json")
    if isinstance(p0, dict) and isinstance(p0.get("arms"), dict):
        for arm_name, arm_data in p0["arms"].items():
            nodes = arm_data.get("nodes", [])
            norm_nodes = [
                {
                    "fn_name": n["fn_name"],
                    "oracle_ok": bool(n.get("oracle_passed")),
                    "compile_ok": bool(n.get("compile_ok")),
                    "bucket": n.get("rescued_by") or ("passed" if n.get("oracle_passed") else "fail"),
                }
                for n in nodes
            ]
            _add_row(f"P0 Arm {arm_name} (7B-true-s80)", norm_nodes, "p0_factorial_ablation_stage2.json")
    return rows


def collect_state(repo_root: Path = REPO_ROOT, tasks_dir: Path = DEFAULT_TASKS_DIR) -> dict[str, Any]:
    rsi_dir = repo_root / "results" / "rsi"
    report = _read_json(rsi_dir / "live_rsi_on_riginfer_report.json") or {}
    manifest = _read_json(rsi_dir / "v7_kernel_curriculum_manifest.json") or {}
    p2_live = _read_json(rsi_dir / "p2_v7k_true_s80_cycle_report.json")
    p3_phased = _read_json(rsi_dir / "p3_phased_v7k_true_s80.json")
    if isinstance(p3_phased, dict) and p3_phased.get("phase_d_level4_autonomous_optimizations"):
        if isinstance(p2_live, dict):
            p2_live = {**p2_live, "phase_d_level4_autonomous_optimizations": p3_phased["phase_d_level4_autonomous_optimizations"]}
        else:
            p2_live = p3_phased

    # Active registry revision
    active_rev = report.get("promotion_chain", [{}])[-1].get("rev_after", "v3_gpu_splitkv")
    reg_file = repo_root / "checkpoints" / "riginfer_registry" / "registry.json"
    reg = _read_json(reg_file)
    if isinstance(reg, dict) and reg.get("active_rev"):
        active_rev = reg["active_rev"]

    ledger_entries: list[dict[str, Any]] = []
    ledger_p = rsi_dir / "live_rsi_cycles_ledger.jsonl"
    if ledger_p.is_file():
        for ln in ledger_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    ledger_entries.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
    ledger_entries.reverse()

    return {
        "timestamp": time.strftime("%H:%M:%S"),
        "gpu": _collect_gpu(),
        "active_job": _collect_active_log(tasks_dir),
        "engine": {
            "active_rev": active_rev,
            "cumulative_speedup_x": report.get("cumulative_speedup_v0_scalar_to_v3_gpu_x", 101.4),
            "gemv_3584_gb_s": report.get("rwt_gpu_gemv_gate", {}).get("shape_3584x3584_best_gb_s", 356.91),
            "gemv_18944_gb_s": report.get("rwt_gpu_gemv_gate", {}).get("shape_18944x3584_best_gb_s", 403.85),
            "promotion_chain": report.get("promotion_chain", []),
        },
        "curriculum": {
            "verified": manifest.get("verified_problems", 432),
            "total": manifest.get("total_candidates", 432),
            "spirv_kernels": manifest.get("spirv_val_verified_kernels", 270),
            "sft_v3": manifest.get("sft_v3_compact_records", 732),
            "sft_v4": manifest.get("sft_v4_wire_records", 732),
        },
        "stage2_matrix": _collect_stage2_matrix(rsi_dir),
        "p2_live": p2_live,
        "phase_d_baseline": report.get("live_rsi_cycles_on_riginfer", {}).get("phase_d_level4_autonomous_optimization", {}),
        "ledger": ledger_entries[:20],
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>RigAI Live RSI Mission Control</title>
<style>
  :root {
    --bg: #0b101b; --card: #121a2a; --card2: #172236; --border: #25344f;
    --text: #e6eefc; --muted: #8ea2c8; --green: #22c55e; --amber: #f59e0b;
    --red: #ef4444; --blue: #38bdf8; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 18px; }
  .wrap { max-width: 1380px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
  .topbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 22px; letter-spacing: 0.3px; display: flex; align-items: center; gap: 10px; }
  .dot { width: 12px; height: 12px; border-radius: 50%; background: var(--green); box-shadow: 0 0 12px var(--green); animation: pulse 1.4s infinite; }
  .dot.idle { background: var(--muted); box-shadow: none; animation: none; }
  @keyframes pulse { 0%,100% { transform: scale(1); opacity: 1; } 50% { transform: scale(1.35); opacity: 0.55; } }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: var(--card2); border: 1px solid var(--border); }
  .badge.green { background: rgba(34,197,94,.16); color: #86efac; border-color: rgba(34,197,94,.4); }
  .badge.amber { background: rgba(245,158,11,.16); color: #fcd34d; border-color: rgba(245,158,11,.4); }
  .badge.red { background: rgba(239,68,68,.16); color: #fca5a5; border-color: rgba(239,68,68,.4); }
  .badge.blue { background: rgba(56,189,248,.16); color: #7dd3fc; border-color: rgba(56,189,248,.4); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .hero { background: linear-gradient(135deg, #132138, #10192b); border: 1px solid #2b456d; }
  .bar-track { width: 100%; height: 14px; background: #0a101d; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--blue), var(--green)); transition: width 0.5s ease; border-radius: 999px; }
  .bar-fill.amber { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
  .bar-fill.purple { background: linear-gradient(90deg, #8b5cf6, #38bdf8); }
  .bar-fill.red { background: linear-gradient(90deg, #ef4444, #f97316); }
  .big-bar { height: 22px; position: relative; }
  .big-bar .bar-fill { background: linear-gradient(90deg, #0ea5e9, #22c55e, #38bdf8); background-size: 200% 100%; animation: shimmer 2.2s linear infinite; }
  @keyframes shimmer { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }
  .meter { margin-bottom: 10px; }
  .meter-lbl { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
  .stat-row { display: flex; gap: 14px; flex-wrap: wrap; align-items: baseline; }
  .big-num { font-size: 28px; font-weight: 800; letter-spacing: -0.5px; }
  .muted { color: var(--muted); font-size: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #1d2940; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  .pill-grid { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill { padding: 3px 7px; border-radius: 6px; font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; border: 1px solid transparent; }
  .pill.pass { background: rgba(34,197,94,.2); color: #86efac; border-color: rgba(34,197,94,.45); }
  .pill.compile { background: rgba(245,158,11,.2); color: #fde68a; border-color: rgba(245,158,11,.45); }
  .pill.fail { background: rgba(239,68,68,.16); color: #fca5a5; border-color: rgba(239,68,68,.35); }
  .pill.none { background: #182235; color: #64748b; }
  pre.log { margin: 0; background: #070b13; border: 1px solid #1c2942; border-radius: 10px; padding: 12px; font-size: 12px; line-height: 1.45; max-height: 300px; overflow-y: auto; color: #c7d8f7; white-space: pre-wrap; word-break: break-word; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <h1><span id="liveDot" class="dot"></span> RigAI Live RSI Mission Control</h1>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <span id="pulsePill" class="badge blue">pulse: loading…</span>
      <span id="revPill" class="badge green">engine: loading…</span>
      <span id="clockPill" class="badge">--:--:--</span>
    </div>
  </div>

  <!-- HERO ACTIVE JOB PROGRESS -->
  <div class="card hero">
    <h2>
      <span id="jobLabel">Active GPU Mission</span>
      <span id="jobMeta" class="badge blue">polling…</span>
    </h2>
    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;gap:12px;flex-wrap:wrap;">
      <div id="jobDetail" style="font-size:15px;font-weight:600;">Connecting to /api/state…</div>
      <div id="jobPct" class="big-num" style="color:var(--blue)">0%</div>
    </div>
    <div class="bar-track big-bar"><div id="jobBar" class="bar-fill" style="width:0%"></div></div>
  </div>

  <!-- HARDWARE + ENGINE + CURRICULUM -->
  <div class="grid">
    <div class="card">
      <h2><span id="gpuName">RTX 3070 Live Telemetry</span><span id="gpuTemp" class="badge">--°C</span></h2>
      <div class="meter">
        <div class="meter-lbl"><span>GPU Compute Utilization</span><strong id="gpuUtilTxt">0%</strong></div>
        <div class="bar-track"><div id="gpuUtilBar" class="bar-fill" style="width:0%"></div></div>
      </div>
      <div class="meter">
        <div class="meter-lbl"><span>VRAM Usage</span><strong id="gpuMemTxt">0 / 8192 MiB</strong></div>
        <div class="bar-track"><div id="gpuMemBar" class="bar-fill purple" style="width:0%"></div></div>
      </div>
      <div class="meter">
        <div class="meter-lbl"><span>Power Draw</span><strong id="gpuPwrTxt">0 / 240 W</strong></div>
        <div class="bar-track"><div id="gpuPwrBar" class="bar-fill amber" style="width:0%"></div></div>
      </div>
      <div id="gpuProcs" class="muted">No active GPU compute processes</div>
    </div>

    <div class="card">
      <h2><span>RigInfer Pure-Rig Engine</span><span class="badge green">ZERO llama-server</span></h2>
      <div class="stat-row">
        <div><div id="engSpeedup" class="big-num" style="color:var(--green)">101.4×</div><div class="muted">Cumulative v0→v3 speedup</div></div>
        <div><div id="engBw" class="big-num" style="color:var(--blue)">403.9</div><div class="muted">Peak GB/s (90.2% GDDR6)</div></div>
      </div>
      <div id="promoChain" style="margin-top:12px;font-size:12px;color:var(--muted);line-height:1.5;"></div>
    </div>

    <div class="card">
      <h2><span>v7-Kernel Curriculum & Live P2</span><span class="badge green">0% eval leak</span></h2>
      <div class="stat-row">
        <div><div id="curProb" class="big-num" style="color:var(--purple)">432/432</div><div class="muted">Verified GPU/FP16/Q4 tasks</div></div>
        <div><div id="curSpv" class="big-num">270</div><div class="muted">spirv-val 1.2 kernels</div></div>
      </div>
      <div id="p2Cards" style="margin-top:12px;font-size:12.5px;line-height:1.6;"></div>
    </div>
  </div>

  <!-- STAGE-2 MATRIX -->
  <div class="card">
    <h2><span>Unseen Stage-2 Capability Matrix (9 Functions)</span><span class="muted">Green = Oracle Pass · Amber = Compiled · Red = Failed</span></h2>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr><th style="width:260px;">Checkpoint / Run</th><th style="width:85px;">Score</th><th>Per-Function Breakdown</th></tr></thead>
        <tbody id="s2Body"></tbody>
      </table>
    </div>
  </div>

  <!-- LIVE LOG TAIL -->
  <div class="card">
    <h2><span>Live GPU Task Output Tail</span><span id="logFile" class="muted">--</span></h2>
    <pre id="logPre" class="log">Loading log tail…</pre>
  </div>

  <!-- LEDGER -->
  <div class="card">
    <h2><span>Causal RSI Cycles Ledger (Newest First)</span><span id="ledgerCount" class="badge">0 cycles</span></h2>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr><th>Cycle</th><th>Target</th><th>Result</th><th>Speedup</th><th>Time</th><th>Notes</th></tr></thead>
        <tbody id="ledgerBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const SHORT = fn => fn.replace(/^riginfer_/, '');
function esc(s){ return String(s||'').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }

async function refresh(){
  try {
    const r = await fetch('/api/state', {cache:'no-store'});
    const d = await r.json();
    document.getElementById('clockPill').textContent = 'Updated ' + d.timestamp;
    document.getElementById('revPill').textContent = 'Engine: ' + d.engine.active_rev;
    const pulse = d.gpu.pulse || 'unknown';
    const pp = document.getElementById('pulsePill');
    pp.textContent = pulse;
    pp.className = 'badge ' + (pulse.startsWith('quiet') ? 'green' : 'amber');

    // Hero job
    const aj = d.active_job;
    document.getElementById('liveDot').className = 'dot' + (aj.active ? '' : ' idle');
    document.getElementById('jobLabel').textContent = aj.phase_label;
    document.getElementById('jobMeta').textContent = aj.file ? `${aj.file} · ${aj.age_s}s ago` : 'idle';
    document.getElementById('jobDetail').textContent = aj.progress_detail;
    document.getElementById('jobPct').textContent = Math.round(aj.progress_pct) + '%';
    document.getElementById('jobBar').style.width = aj.progress_pct + '%';

    // GPU
    const g = d.gpu;
    document.getElementById('gpuName').textContent = g.name;
    document.getElementById('gpuTemp').textContent = g.temp_c + '°C';
    document.getElementById('gpuUtilTxt').textContent = g.util_pct + '%';
    document.getElementById('gpuUtilBar').style.width = g.util_pct + '%';
    const mpct = Math.min(100, Math.round(100 * g.mem_used_mib / Math.max(1, g.mem_total_mib)));
    document.getElementById('gpuMemTxt').textContent = `${g.mem_used_mib} / ${g.mem_total_mib} MiB (${mpct}%)`;
    document.getElementById('gpuMemBar').style.width = mpct + '%';
    const ppct = Math.min(100, Math.round(100 * g.power_w / Math.max(1, g.power_limit_w)));
    document.getElementById('gpuPwrTxt').textContent = `${g.power_w} / ${g.power_limit_w} W`;
    document.getElementById('gpuPwrBar').style.width = ppct + '%';
    document.getElementById('gpuProcs').innerHTML = g.processes.length
      ? g.processes.map(p => `<span class="badge blue" style="margin-right:5px;">${esc(p.name)} (${esc(p.mem)})</span>`).join('')
      : 'No active GPU compute processes';

    // Engine
    document.getElementById('engSpeedup').textContent = d.engine.cumulative_speedup_x + '×';
    document.getElementById('engBw').textContent = d.engine.gemv_18944_gb_s;
    document.getElementById('promoChain').innerHTML = (d.engine.promotion_chain || []).map(c =>
      `<div>• <strong>${esc(c.step)}</strong>: <span style="color:var(--green)">${c.speedup_x}×</span> (err=${c.parity_max_logit_err})</div>`
    ).join('');

    // Curriculum & Live P2
    document.getElementById('curProb').textContent = `${d.curriculum.verified}/${d.curriculum.total}`;
    document.getElementById('curSpv').textContent = d.curriculum.spirv_kernels;
    if (d.p2_live) {
      const s1 = d.p2_live.stage1_regression_check;
      const s2 = d.p2_live.stage2_unseen_benchmark;
      const pd = d.p2_live.phase_d_level4_autonomous_optimizations || [];
      const pdOk = pd.filter(x => x.promoted_to_active).length;
      document.getElementById('p2Cards').innerHTML =
        `<div>Stage-1: <span class="badge green">${s1 ? s1.local_verified+'/9' : 'running'}</span> · ` +
        `Stage-2: <span class="badge blue">${s2 ? s2.local_verified+'/9' : 'running'}</span> · ` +
        `Phase D: <span class="badge ${pdOk>0?'green':'amber'}">${pdOk}/${pd.length||2} promoted</span></div>`;
    } else {
      document.getElementById('p2Cards').innerHTML =
        `<div>P2/P3 Live Cycle: <span class="badge blue">Running on v3_gpu_splitkv…</span></div>` +
        `<div class="muted">Pre-curriculum baseline: Stage-1 5/9 · Stage-2 1/9 · Phase D 0/2</div>`;
    }

    // Stage-2 matrix
    document.getElementById('s2Body').innerHTML = (d.stage2_matrix || []).map(row => {
      const pills = row.cells.map(c => `<span class="pill ${c.status}" title="${esc(c.fn)}: ${esc(c.detail)}">${esc(SHORT(c.fn))}</span>`).join('');
      return `<tr><td><strong>${esc(row.label)}</strong></td><td><span class="badge ${row.passed>=3?'green':row.passed>=1?'blue':'red'}">${row.passed}/9</span> <span class="muted">(${row.compiled}c)</span></td><td><div class="pill-grid">${pills}</div></td></tr>`;
    }).join('');

    // Log tail
    document.getElementById('logFile').textContent = aj.file || '--';
    const pre = document.getElementById('logPre');
    const atBottom = (pre.scrollHeight - pre.scrollTop - pre.clientHeight) < 40;
    pre.textContent = (aj.tail || []).join('\n') || '(empty)';
    if (atBottom) pre.scrollTop = pre.scrollHeight;

    // Ledger
    document.getElementById('ledgerCount').textContent = d.ledger.length + ' cycles';
    document.getElementById('ledgerBody').innerHTML = d.ledger.map(e => {
      const badge = e.promoted_to_active ? '<span class="badge green">PROMOTED</span>'
        : (e.accepted_improvement ? '<span class="badge blue">ACCEPTED</span>' : '<span class="badge red">REJECTED</span>');
      const sp = e.independent_perf_delta_x ? `${e.independent_perf_delta_x}×` : '—';
      const sec = e.end_to_end_engineering_ms ? (e.end_to_end_engineering_ms/1000).toFixed(1)+'s' : '—';
      return `<tr><td><code>${esc(e.cycle_id)}</code></td><td>${esc(e.target_function)}</td><td>${badge}</td><td>${sp}</td><td>${sec}</td><td class="muted">${esc(e.notes||'')}</td></tr>`;
    }).join('');
  } catch (err) {
    document.getElementById('jobDetail').textContent = 'Fetch error: ' + err;
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def make_handler(repo_root: Path, tasks_dir: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                payload = json.dumps(collect_state(repo_root, tasks_dir)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="RigAI Live RSI Telemetry & Progress Dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(REPO_ROOT, args.tasks_dir))
    print(f"RigAI Live RSI Dashboard running at http://{args.host}:{args.port} (tasks={args.tasks_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
