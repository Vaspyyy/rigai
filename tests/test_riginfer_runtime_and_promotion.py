"""Tests for `P0` (Complete RigInfer end-to-end Qwen2 runtime + `.rwtm` + `RigInferWorker`),
`P1` (Versioned RuntimeRegistry + RuntimePromoter + atomic symlink swap + rollback),
and `P3` (CausalRSIScorecard / CausalRSILedger).

100% CPU-verifiable — ZERO GPU usage.
"""

from __future__ import annotations

import dataclasses
import json
import struct
from pathlib import Path
from typing import Sequence

import pytest

from rigai.compiler import compile_rig, default_rigc_bin
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.rig_source import replace_function_body
from rigai.riginfer_backend import (
    RIGINFER_ENGINE_FIXTURE,
    RIGINFER_ENGINE_GPU_FIXTURE,
    Qwen2BPETokenizer,
    RigInferWorker,
    build_v3_gpu_source,
    run_riginfer_engine,
)
from rigai.riginfer_stage2 import RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY, validate_rig_spirv
from rigai.rsi_promote import (
    CausalRSILedger,
    CausalRSIScorecardEntry,
    PromotionGateConfig,
    RuntimePromoter,
    RuntimeRegistry,
)
from rigai.rwt_model import (
    build_synthetic_qwen2_rwtm,
    convert_hf_safetensors_to_rwtm,
    qwen2_rwtm_generate_ref,
    read_rwtm_header,
    write_rwtm_model,
)


class _MicroTokenizer:
    """Tiny deterministic tokenizer for micro-Qwen2 `.rwtm` integration tests."""

    def __init__(self, eos_token_id: int = 1) -> None:
        self.eos_token_id = eos_token_id

    def encode_chat(self, messages: Sequence[dict[str, str]]) -> list[int]:
        return [5, 17, 3, 42]

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return "```rig\nentry:\n  ret 0:i64\n```"


def _dummy_work_context() -> WorkerContext:
    order = WorkOrder(
        order_id="test_riginfer_worker",
        source=SourceIdentity(
            repo_revision="test",
            compiler_revision="test",
            target_file="dummy.rig",
            function_name="dummy_fn",
            source_digest="0" * 64,
        ),
        scope=ScopeSpec(function_name="dummy_fn", expected_params=(), expected_ret="i64"),
        contract="Return 0:i64.",
        acceptance=AcceptanceSpec(check_name="dummy"),
        budget=BudgetSpec(max_attempts=1, wall_clock_s=10.0),
    )
    return WorkerContext(
        work_order=order,
        target_header="fn dummy_fn() -> i64",
        current_function_source="fn dummy_fn() -> i64 {\nentry:\n  ret 0:i64\n}",
        helper_signatures=(),
        neighbor_sources=(),
        attempt=1,
    )


def _f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (u32 >> 16) & 0xFFFF


def test_rwtm_roundtrip_and_rig_bf16_safetensors_converter(tmp_path: Path) -> None:
    # 1. Synthetic Qwen2 `.rwtm` write + header read round-trip
    model = build_synthetic_qwen2_rwtm(vocab_size=64, hidden_size=64, inter_size=128, n_layers=2)
    mp = tmp_path / "syn.rwtm"
    info = write_rwtm_model(mp, model)
    cfg, layout = read_rwtm_header(mp)
    assert cfg.rms_norm_eps == pytest.approx(model.config.rms_norm_eps, rel=1e-6)
    assert cfg.rope_theta == pytest.approx(model.config.rope_theta, rel=1e-6)
    assert cfg == dataclasses.replace(
        model.config,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
    )
    assert layout["total_bytes"] == info["total_bytes"] == mp.stat().st_size

    # 2. Build a real tiny HF BF16 `model.safetensors` + `config.json` and convert via Rig quantizer!
    hf_dir = tmp_path / "tiny_hf"
    hf_dir.mkdir()
    h, inter, v, nqh, nkvh = 64, 128, 32, 4, 2
    hd = h // nqh
    qd, kvd = nqh * hd, nkvh * hd
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": nqh,
                "num_key_value_heads": nkvh,
                "tie_word_embeddings": True,
                "bos_token_id": 0,
                "eos_token_id": 1,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
            }
        ),
        encoding="utf-8",
    )

    tensors: dict[str, tuple[list[int], list[float]]] = {
        "model.embed_tokens.weight": ([v, h], [((i % 13) - 6) * 0.05 for i in range(v * h)]),
        "model.layers.0.input_layernorm.weight": ([h], [1.0] * h),
        "model.layers.0.self_attn.q_proj.weight": ([qd, h], [((i % 11) - 5) * 0.04 for i in range(qd * h)]),
        "model.layers.0.self_attn.q_proj.bias": ([qd], [0.01] * qd),
        "model.layers.0.self_attn.k_proj.weight": ([kvd, h], [((i % 9) - 4) * 0.04 for i in range(kvd * h)]),
        "model.layers.0.self_attn.k_proj.bias": ([kvd], [-0.01] * kvd),
        "model.layers.0.self_attn.v_proj.weight": ([kvd, h], [((i % 7) - 3) * 0.04 for i in range(kvd * h)]),
        "model.layers.0.self_attn.v_proj.bias": ([kvd], [0.02] * kvd),
        "model.layers.0.self_attn.o_proj.weight": ([h, qd], [((i % 15) - 7) * 0.03 for i in range(h * qd)]),
        "model.layers.0.post_attention_layernorm.weight": ([h], [1.0] * h),
        "model.layers.0.mlp.gate_proj.weight": ([inter, h], [((i % 17) - 8) * 0.03 for i in range(inter * h)]),
        "model.layers.0.mlp.up_proj.weight": ([inter, h], [((i % 19) - 9) * 0.03 for i in range(inter * h)]),
        "model.layers.0.mlp.down_proj.weight": ([h, inter], [((i % 23) - 11) * 0.02 for i in range(h * inter)]),
        "model.norm.weight": ([h], [1.0] * h),
    }

    header_dict = {}
    blobs = bytearray()
    for name, (shape, vals) in tensors.items():
        start = len(blobs)
        blobs.extend(struct.pack(f"<{len(vals)}H", *(_f32_to_bf16_u16(x) for x in vals)))
        header_dict[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(blobs)]}
    hdr_bytes = json.dumps(header_dict).encode("utf-8")
    (hf_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(blobs))

    out_rwtm = tmp_path / "converted.rwtm"
    conv = convert_hf_safetensors_to_rwtm(hf_dir, out_rwtm, rigc_bin=default_rigc_bin())
    assert conv["n_layers"] == 1 and conv["hidden_size"] == 64 and conv["vocab_size"] == 32
    conv_cfg, _ = read_rwtm_header(out_rwtm)
    assert conv_cfg.hidden_size == 64 and conv_cfg.vocab_size == 32

    # Run our compiled RigInfer engine on the converted HF `.rwtm` model!
    reg = RuntimeRegistry(tmp_path / "rt")
    ok, art, err = reg.compile_revision(
        RIGINFER_ENGINE_FIXTURE.read_text(encoding="utf-8"), label="v0", rigc_bin=default_rigc_bin()
    )
    assert ok and art is not None, err
    res = run_riginfer_engine(art.binary_path, out_rwtm, [2, 7, 11], max_new_tokens=5, dump_logits=True)
    assert res.completion_tokens >= 1
    assert res.final_logits is not None and len(res.final_logits) == 32


def test_pure_stdlib_qwen2_bpe_tokenizer_with_underscores(tmp_path: Path) -> None:
    # Minimal synthetic tokenizer.json testing ByteLevel encoding, merges, underscores & special tokens
    from rigai.riginfer_backend import _BYTE_ENCODER

    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[_BYTE_ENCODER[b]] = b
    vocab["chunk"] = 256
    vocab["_index"] = 257
    vocab["Ġret"] = 258
    tok_json = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [
                ["c", "h"],
                ["ch", "u"],
                ["chu", "n"],
                ["chun", "k"],
                ["_", "i"],
                ["_i", "n"],
                ["_in", "d"],
                ["_ind", "e"],
                ["_inde", "x"],
                ["Ġ", "r"],
                ["Ġr", "e"],
                ["Ġre", "t"],
            ],
        },
        "added_tokens": [
            {"id": 259, "content": "<|im_start|>", "special": True},
            {"id": 260, "content": "<|im_end|>", "special": True},
        ],
    }
    # Add intermediate merge tokens to vocab so merges resolve cleanly
    for idx, tok_str in enumerate(("ch", "chu", "chun", "_i", "_in", "_ind", "_inde", "Ġr", "Ġre"), start=261):
        tok_json["model"]["vocab"][tok_str] = idx
    tp = tmp_path / "tokenizer.json"
    tp.write_text(json.dumps(tok_json), encoding="utf-8")

    tok = Qwen2BPETokenizer(tp)
    s = "fn chunk_index ret"
    ids = tok.encode(s)
    assert tok.decode(ids) == s
    assert 256 in ids and 257 in ids and 258 in ids
    chat = tok.encode_chat([{"role": "user", "content": s}])
    assert chat[0] == 259 and tok.eos_token_id == 260


def test_p0_p1_p3_full_promotion_rollback_and_worker_hotswap(tmp_path: Path) -> None:
    rb = default_rigc_bin()
    model = build_synthetic_qwen2_rwtm(vocab_size=64, hidden_size=128, inter_size=256, n_layers=2)
    prompt = [5, 17, 3, 42]
    max_new = 10
    ref_toks, ref_logits = qwen2_rwtm_generate_ref(model, prompt, max_new_tokens=max_new)
    model_path = tmp_path / "micro_qwen2.rwtm"
    write_rwtm_model(model_path, model)

    reg = RuntimeRegistry(tmp_path / "riginfer_registry")
    promoter = RuntimePromoter(
        reg,
        rigc_bin=rb,
        gate_config=PromotionGateConfig(
            max_logit_abs_err=1e-3,
            min_speedup_x=1.2,  # AVX2 must genuinely beat scalar!
            bench_repeats=3,
            require_pulse_quiet_for_perf_gate=False,
            require_human_approval=True,
        ),
    )

    # 1. Bootstrap v0_scalar baseline -> active
    v0_src = RIGINFER_ENGINE_FIXTURE.read_text(encoding="utf-8")
    v0_art = promoter.bootstrap_baseline(v0_src, label="v0_scalar")
    assert reg.active_rev == v0_art.rev_id

    # RigInferWorker dynamically resolves `reg.active_binary` -> executes on v0_scalar
    worker = RigInferWorker(
        model_path=model_path,
        tokenizer=_MicroTokenizer(),
        engine_bin_resolver=reg.active_binary,
        max_new_tokens=max_new,
    )
    cand_v0 = worker.propose(_dummy_work_context())
    assert cand_v0.kind == "patch"
    assert worker.last_run is not None
    assert worker.last_run.engine_sha256 == v0_art.binary_sha256
    assert list(worker.last_run.generated_tokens) == ref_toks

    # 2. Negative control: buggy candidate (wrong offset-8) -> MUST be rejected, active stays v0!
    buggy_avx2 = RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY.replace("splat.i32x8 8:i64", "splat.i32x8 7:i64")
    buggy_src, _ = replace_function_body(v0_src, "riginfer_rwt_q4_gemv_row", buggy_avx2)
    rej = promoter.evaluate_and_stage(
        buggy_src,
        label="v1_buggy",
        parity_model=model,
        parity_prompt=prompt,
        parity_max_new=max_new,
    )
    assert rej.status == "rejected"
    assert reg.active_rev == v0_art.rev_id
    assert rej.rejection_reason is not None

    # 3. Real optimization candidate: AVX2 f32x8 `riginfer_rwt_q4_gemv_row` -> stages for human approval!
    v1_src, _ = replace_function_body(v0_src, "riginfer_rwt_q4_gemv_row", RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY)
    staged = promoter.evaluate_and_stage(
        v1_src,
        label="v1_avx2",
        parity_model=model,
        parity_prompt=prompt,
        parity_max_new=max_new,
        regression_check_fn=lambda b: (1, 1),
    )
    assert staged.status == "staged_awaiting_approval", f"Unexpected status: {staged}"
    assert staged.parity_exact_tokens
    assert staged.parity_max_logit_err is not None and staged.parity_max_logit_err < 1e-4
    assert staged.independent_perf_delta_x is not None and staged.independent_perf_delta_x > 1.2
    # Before approval, active is STILL v0_scalar!
    assert reg.active_rev == v0_art.rev_id
    assert staged.candidate_rev is not None

    # 4. Human approves staged promotion -> active atomically becomes v1_avx2!
    promoted_rev = promoter.approve_and_promote(staged.candidate_rev, approver="human_review")
    assert reg.active_rev == promoted_rev
    assert reg.previous_rev == v0_art.rev_id

    # Next RigInferWorker.propose() AUTOMATICALLY executes on the promoted v1_avx2 ELF!
    cand_v1 = worker.propose(_dummy_work_context())
    assert cand_v1.kind == "patch"
    assert worker.last_run is not None
    v1_sha = reg.load_manifest(promoted_rev)["binary_sha256"]
    assert worker.last_run.engine_sha256 == v1_sha
    assert v1_sha != v0_art.binary_sha256
    assert list(worker.last_run.generated_tokens) == ref_toks

    # 5. Instant atomic rollback -> active reverts to v0_scalar and worker reverts seamlessly!
    rolled = reg.rollback(reason="test_rollback")
    assert rolled == v0_art.rev_id
    assert reg.active_rev == v0_art.rev_id
    worker.propose(_dummy_work_context())
    assert worker.last_run.engine_sha256 == v0_art.binary_sha256

    # 6. Record into P3 CausalRSILedger
    ledger = CausalRSILedger(tmp_path / "causal_rsi_ledger.jsonl")
    entry = CausalRSIScorecardEntry(
        cycle_id="causal_001",
        timestamp_utc="2026-12-02T13:20:00Z",
        task_kind="supplied_optimization",
        cold_cache=True,
        target_subsystem="RigInfer",
        target_function="riginfer_rwt_q4_gemv_row",
        token_accounting_mode="exact_bpe",
        frontier_input_tokens=420,
        frontier_output_tokens=180,
        frontier_total_tokens=600,
        accepted_improvement=True,
        promoted_to_active=True,
        active_engine_rev_before=v0_art.rev_id,
        active_engine_rev_after=promoted_rev,
        independent_perf_delta_x=staged.independent_perf_delta_x,
        pulse_quiet_verified=staged.pulse_quiet,
        parity_exact_tokens=staged.parity_exact_tokens,
        parity_max_logit_err=staged.parity_max_logit_err,
        regression_count=staged.regression_count,
        regression_rate=0.0,
        end_to_end_engineering_ms=125.0,
        human_interventions=1,
        notes="Promoted RigTwin-verified AVX2 f32x8 Q4_S64 GEMV row kernel into active RigInfer runtime.",
    )
    ledger.record(entry)
    rows = ledger.load_all()
    assert len(rows) == 1 and rows[0]["promoted_to_active"] is True
    assert rows[0]["independent_perf_delta_x"] > 1.2


def test_gpu_v2_and_v3_splitkv_compile_spirv_val_and_v4_wire_worker(tmp_path: Path) -> None:
    """CPU-only verification that v2_gpu and v3_gpu_splitkv emit valid Vulkan 1.2 SPIR-V + static ELFs
    and that RigInferWorker natively decodes v4_wire responses."""
    rb = default_rigc_bin()
    v2_src = RIGINFER_ENGINE_GPU_FIXTURE.read_text(encoding="utf-8")
    v3_src = build_v3_gpu_source(v2_src)
    assert "workgroup [256, 1, 1]" in v3_src and "shared [4160]" in v3_src

    for name, src in (("v2_gpu", v2_src), ("v3_gpu_splitkv", v3_src)):
        spv = validate_rig_spirv(src, rigc_bin=rb, stem=name)
        assert spv.compile_ok and spv.spirv_val_ok, f"{name} SPIR-V failed: {spv}"
        sp = tmp_path / f"{name}.rig"
        bp = tmp_path / f"{name}_bin"
        sp.write_text(src, encoding="utf-8")
        comp = compile_rig(rb, sp, bp, stack_guard=True, timeout_s=15.0)
        assert comp.ok and bp.is_file(), f"{name} ELF compile failed: {comp.stderr_raw}"

    # Verify RigInferWorker(prompt_version="v4_wire") decodes Rig-Wire into valid canonical Rig IR
    class _WireTok:
        eos_token_id = 1

        def encode_chat(self, messages: Sequence[dict[str, str]]) -> list[int]:
            assert any("rigwire" in m["content"].lower() for m in messages)
            return [3, 7, 11]

        def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
            return "```rigwire\nadd.i64 v0 v1\nret v2\n```"

    model = build_synthetic_qwen2_rwtm(vocab_size=32, hidden_size=64, inter_size=128, n_layers=1)
    mp = tmp_path / "wire_micro.rwtm"
    write_rwtm_model(mp, model)
    reg = RuntimeRegistry(tmp_path / "wire_reg")
    art = RuntimePromoter(reg, rigc_bin=rb).bootstrap_baseline(
        RIGINFER_ENGINE_FIXTURE.read_text(encoding="utf-8"), label="v0_wire_test"
    )
    order = WorkOrder(
        order_id="wire_add2",
        source=SourceIdentity("dev", "7af3215", "add2.rig", "add2", "0" * 64),
        scope=ScopeSpec("add2", ("i64", "i64"), "i64"),
        contract="Return %a + %b.",
        acceptance=AcceptanceSpec("add2"),
        budget=BudgetSpec(1, 10.0),
    )
    ctx = WorkerContext(
        work_order=order,
        target_header="fn add2(%a: i64, %b: i64) -> i64",
        current_function_source="fn add2(%a: i64, %b: i64) -> i64 {\nentry:\n  ret 0:i64\n}",
        helper_signatures=(),
        neighbor_sources=(),
        attempt=1,
    )
    worker = RigInferWorker(
        model_path=mp,
        tokenizer=_WireTok(),
        engine_bin=art.binary_path,
        max_new_tokens=4,
        prompt_version="v4_wire",
    )
    cand = worker.propose(ctx)
    assert cand.kind == "patch"
    assert "entry:" in cand.body and "add.i64 %a, %b" in cand.body and "ret %v2" in cand.body
