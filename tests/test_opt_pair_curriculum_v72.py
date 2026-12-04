"""Unit tests for the leak-free `v7.2` optimization-pair curriculum."""

from __future__ import annotations

from rigai.opt_pair_curriculum_v72 import generate_v72_opt_pairs, verify_opt_pair


def test_v72_opt_pairs_all_families_verify_and_beat_baseline() -> None:
    specs = generate_v72_opt_pairs(per_family=1)
    assert len(specs) == 8
    train_fams = {s.family for s in specs if s.split == "train"}
    val_fams = {s.family for s in specs if s.split == "val"}
    assert len(train_fams) == 6
    assert len(val_fams) == 2
    assert train_fams.isdisjoint(val_fams)

    for s in specs:
        rep = verify_opt_pair(s)
        assert rep["eval_sim"] < 0.80
        if s.bench_driver is not None:
            assert rep["speedup_x"] is not None and rep["speedup_x"] >= s.min_speedup_x
        rec = s.to_rlvr_record()
        assert rec["is_optimization_pair"] is True
        sft = s.to_sft_record()
        assert len(sft["messages"]) == 3
        assert sft["messages"][2]["content"].startswith("```rig\n")
