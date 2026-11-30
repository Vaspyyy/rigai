"""Persistent experiment ledger (append-only JSONL + Markdown table generator)."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class LedgerEntry:
    exp_id: str
    timestamp_utc: str
    hypothesis: str
    suite: str
    model: str
    config: dict[str, Any]
    git_commit: str
    compiler_rev: str
    hardware_load: str
    vram_mib: str
    code_pass_at_1: str
    code_pass_at_budget: str
    clarify_accuracy: str
    false_clarify: int
    verified_code_orders_per_sec: float
    mean_decode_tok_s: float | None
    median_ttft_ms: float | None
    median_task_ms: float
    verdict: str  # "baseline" | "keep" | "pareto" | "reject" | "inconclusive"
    analysis: str
    next_lead: str
    artifact_path: str = ""


def append_ledger(entry: LedgerEntry, root: Path) -> None:
    jsonl_path = root / "results" / "ledger.jsonl"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(entry)) + "\n")
    render_ledger_md(root)


def load_ledger(root: Path) -> list[dict[str, Any]]:
    jsonl_path = root / "results" / "ledger.jsonl"
    if not jsonl_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def render_ledger_md(root: Path) -> None:
    entries = load_ledger(root)
    lines = [
        "# RigAI Experiment Ledger",
        "",
        "Persistent record of every experiment, hypothesis, hardware state, measurement, verdict, and follow-up lead.",
        "Primary objective: **`verified_code_orders_per_sec`** (correctness is prerequisite; all retries, compile, and oracle wall-clock time counted).",
        "",
        "| Exp | Suite | Model / Variant | VRAM | Pass@1 | Pass@B | Clarify (FP) | **Verified/s** | Decode tok/s | Med TTFT | Med Task | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in entries:
        dec = f"{e['mean_decode_tok_s']:.1f}" if e.get("mean_decode_tok_s") is not None else "—"
        ttft = f"{e['median_ttft_ms']:.1f} ms" if e.get("median_ttft_ms") is not None else "—"
        lines.append(
            f"| `{e['exp_id']}` | `{e['suite']}` | `{e['model']}` | {e['vram_mib']} | "
            f"{e['code_pass_at_1']} | {e['code_pass_at_budget']} | "
            f"{e['clarify_accuracy']} ({e['false_clarify']}) | "
            f"**{e['verified_code_orders_per_sec']:.3f}** | {dec} | {ttft} | "
            f"{e['median_task_ms']:.0f} ms | **{e['verdict']}** |"
        )
    lines.append("")
    lines.append("## Detailed Notes")
    lines.append("")
    for e in entries:
        lines.append(f"### `{e['exp_id']}` — {e['model']} (`{e['suite']}`, `{e['verdict']}`)")
        lines.append(f"- **Timestamp:** `{e['timestamp_utc']}` | **Commit:** `{e['git_commit']}` | **rigc:** `{e['compiler_rev'][:7]}` | **Load:** `{e['hardware_load']}`")
        lines.append(f"- **Hypothesis:** {e['hypothesis']}")
        lines.append(f"- **Config:** `{json.dumps(e['config'])}`")
        if e.get("artifact_path"):
            lines.append(f"- **Artifact:** `{e['artifact_path']}`")
        lines.append(f"- **Analysis:** {e['analysis']}")
        lines.append(f"- **Next lead:** {e['next_lead']}")
        lines.append("")
    (root / "docs" / "LEDGER.md").write_text("\n".join(lines), encoding="utf-8")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
