"""Verify synthetic corpus anti-leakage guarantees, compiler validity, and ledger rendering."""

from __future__ import annotations

import json
from pathlib import Path

from rigai.compiler import default_rigc_bin, get_rigc_git_revision
from rigai.ledger import LedgerEntry, append_ledger, load_ledger
from rigai.synth import FORBIDDEN_EVAL_NAMES, generate_verified_corpus
from rigai.tasks_v2 import build_dev_v2_suite, build_holdout_v2_suite


def test_forbidden_eval_names_cover_all_dev_and_holdout_target_functions() -> None:
    rigc = default_rigc_bin()
    rev = get_rigc_git_revision(rigc)
    all_eval_fns = {
        t.order.scope.function_name
        for t in (build_dev_v2_suite(rev) + build_holdout_v2_suite(rev))
    }
    missing = all_eval_fns - FORBIDDEN_EVAL_NAMES
    assert not missing, f"Eval functions missing from FORBIDDEN_EVAL_NAMES: {missing}"


def test_generate_small_verified_corpus_compiles_with_zero_leakage(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "mini.jsonl"
    manifest = generate_verified_corpus(
        num_implement=24,
        num_repair=12,
        num_semantic_repair=0,
        num_clarify=8,
        seed=7,
        out_path=out_jsonl,
    )
    assert manifest["compile_failures_skipped"] == 0
    assert manifest["implement_records"] == 24
    assert manifest["repair_records"] == 12
    assert manifest["clarify_records"] == 8

    recs = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 44
    for r in recs:
        assert r["fn_name"] not in FORBIDDEN_EVAL_NAMES


def test_ledger_append_and_markdown_render(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    append_ledger(
        LedgerEntry(
            exp_id="t1",
            timestamp_utc="2026-11-30T00:00:00Z",
            hypothesis="test",
            suite="dev",
            model="dummy",
            config={"k": 1},
            git_commit="abc1234",
            compiler_rev="f51bb95",
            hardware_load="quiet",
            vram_mib="2000 MiB",
            code_pass_at_1="1/20",
            code_pass_at_budget="2/20",
            clarify_accuracy="4/4",
            false_clarify=0,
            verified_code_orders_per_sec=0.25,
            mean_decode_tok_s=180.0,
            median_ttft_ms=30.0,
            median_task_ms=500.0,
            verdict="baseline",
            analysis="ok",
            next_lead="next",
        ),
        tmp_path,
    )
    assert len(load_ledger(tmp_path)) == 1
    md = (tmp_path / "docs" / "LEDGER.md").read_text(encoding="utf-8")
    assert "`t1`" in md and "0.250" in md
