"""Unit tests for the live RSI telemetry dashboard (scripts/rsi_dashboard.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_dashboard_module():
    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "rsi_dashboard.py"
    spec = importlib.util.spec_from_file_location("rsi_dashboard", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collect_active_log_parses_step_and_phased_progress(tmp_path: Path) -> None:
    dash = _load_dashboard_module()

    # Dashboard self-logs should be ignored
    (tmp_path / "task-dash.log").write_text("RigAI Live RSI Dashboard running at http://127.0.0.1:8787\n")

    # Training step progress
    train_log = tmp_path / "task-train.log"
    train_log.write_text("Starting qlora\nstep 40/80 loss=0.05\n")
    info = dash._collect_active_log(tmp_path)
    assert info["file"] == "task-train.log"
    assert info["progress_pct"] == 50.0
    assert "40 / 80" in info["progress_detail"]

    # Phase D standalone log (newer mtime)
    train_log.unlink()
    pd_log = tmp_path / "task-phased.log"
    pd_log.write_text(
        "[P3 Phase D1] Level-4 Autonomous CPU AVX2 Optimization ...\n"
        "[P3 Phase D2] Level-4 Autonomous GPU f32x4 Optimization ...\n"
        "Saved P2/P3 cycle report to out.json (42.0s)\n"
    )
    info_pd = dash._collect_active_log(tmp_path)
    assert info_pd["progress_pct"] == 100.0
    assert info_pd["active"] is False
    assert "Complete" in info_pd["phase_label"]


def test_collect_state_merges_phased_and_reads_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dash = _load_dashboard_module()
    monkeypatch.setattr(dash, "_run_cmd", lambda cmd, timeout=2.0: "")

    rsi_dir = tmp_path / "results" / "rsi"
    rsi_dir.mkdir(parents=True)
    (rsi_dir / "p2_v7k_true_s80_cycle_report.json").write_text(
        json.dumps(
            {
                "stage2_unseen_benchmark": {
                    "nodes": [{"fn_name": "riginfer_argmax_f32", "resolution": "nano_verified", "passed": True}]
                },
                "phase_d_level4_autonomous_optimizations": [{"target": "riginfer_rwt_q4_gemv_row", "harness_status": "stale_digest"}],
            }
        )
    )
    (rsi_dir / "p3_phased_v7k_true_s80.json").write_text(
        json.dumps(
            {
                "phase_d_level4_autonomous_optimizations": [
                    {"target": "riginfer_rwt_q4_gemv_row", "harness_status": "exhausted", "promoted_to_active": False}
                ]
            }
        )
    )
    (rsi_dir / "live_rsi_cycles_ledger.jsonl").write_text(
        json.dumps({"cycle_id": "c1", "accepted_improvement": True}) + "\n"
    )

    state = dash.collect_state(repo_root=tmp_path, tasks_dir=tmp_path / "empty_logs")
    assert state["p2_live"]["phase_d_level4_autonomous_optimizations"][0]["harness_status"] == "exhausted"
    assert len(state["ledger"]) == 1
    assert state["ledger"][0]["cycle_id"] == "c1"
    assert len(state["stage2_matrix"]) == 1
    assert state["stage2_matrix"][0]["passed"] == 1
