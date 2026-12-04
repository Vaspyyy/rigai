"""Unit tests for vocab-invariant base-weight fingerprinting (LoRA training & merge safety)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from rigai.weight_fingerprint import (
    BaseWeightFingerprintError,
    compute_dir_backbone_fingerprint,
    verify_adapter_base_fingerprint,
    verify_expected_base_fingerprint,
    write_adapter_base_fingerprint,
)


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(body)


def _bf16_tensor_bytes(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *vals)


def test_vocab_invariant_backbone_fingerprint_and_off_manifold_block(tmp_path: Path) -> None:
    """152k and 32k models with identical non-embedding backbones MUST share the exact same SHA-256,
    while even a 1-element perturbation in any backbone layer MUST hard-fail LoRA merging."""
    q0 = _bf16_tensor_bytes([0x3F80, 0x4000, 0xBF80, 0x4040])
    d1 = _bf16_tensor_bytes([0x3E00, 0x3F00, 0xC000, 0x4080])
    o2 = _bf16_tensor_bytes([0x3D00, 0x3E80, 0xBF00, 0x4100])

    # Model A: 152k-style single-file safetensors
    dir_152k = tmp_path / "model_152k"
    _write_fake_safetensors(
        dir_152k / "model.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [152, 4], _bf16_tensor_bytes([0x3F80] * (152 * 4))),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [2, 2], q0),
            "model.layers.1.mlp.down_proj.weight": ("BF16", [2, 2], d1),
            "model.layers.2.self_attn.o_proj.weight": ("BF16", [2, 2], o2),
            "lm_head.weight": ("BF16", [152, 4], _bf16_tensor_bytes([0x4000] * (152 * 4))),
        },
    )

    # Model B: 32k-pruned sharded safetensors with IDENTICAL backbone weights
    dir_32k = tmp_path / "model_32k"
    _write_fake_safetensors(
        dir_32k / "shard1.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [32, 4], _bf16_tensor_bytes([0x0000] * (32 * 4))),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [2, 2], q0),
        },
    )
    _write_fake_safetensors(
        dir_32k / "shard2.safetensors",
        {
            "model.layers.1.mlp.down_proj.weight": ("BF16", [2, 2], d1),
            "model.layers.2.self_attn.o_proj.weight": ("BF16", [2, 2], o2),
            "lm_head.weight": ("BF16", [32, 4], _bf16_tensor_bytes([0x0000] * (32 * 4))),
        },
    )
    (dir_32k / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "shard1.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": "shard1.safetensors",
                    "model.layers.1.mlp.down_proj.weight": "shard2.safetensors",
                    "model.layers.2.self_attn.o_proj.weight": "shard2.safetensors",
                    "lm_head.weight": "shard2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    # Model C: off-manifold backbone (missing predecessor adapter — 1 BF16 weight changed!)
    dir_wrong = tmp_path / "model_wrong"
    q0_bad = _bf16_tensor_bytes([0x3F81, 0x4000, 0xBF80, 0x4040])
    _write_fake_safetensors(
        dir_wrong / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [2, 2], q0_bad),
            "model.layers.1.mlp.down_proj.weight": ("BF16", [2, 2], d1),
            "model.layers.2.self_attn.o_proj.weight": ("BF16", [2, 2], o2),
        },
    )

    fp_152k = compute_dir_backbone_fingerprint(dir_152k)
    fp_32k = compute_dir_backbone_fingerprint(dir_32k)
    fp_wrong = compute_dir_backbone_fingerprint(dir_wrong)

    assert fp_152k["backbone_sha256"] == fp_32k["backbone_sha256"]
    assert fp_wrong["backbone_sha256"] != fp_32k["backbone_sha256"]

    # Pre-training expected-hash check passes on match and raises on mismatch
    verify_expected_base_fingerprint(fp_152k, fp_32k["backbone_sha256"][:16])
    with pytest.raises(BaseWeightFingerprintError, match="FINGERPRINT MISMATCH"):
        verify_expected_base_fingerprint(fp_wrong, fp_32k["backbone_sha256"][:16])

    # Adapter saved from 152k base MUST verify cleanly against 32k base, and HARD-FAIL on wrong base!
    ad_dir = tmp_path / "adapter"
    write_adapter_base_fingerprint(ad_dir, fp_152k)
    chk = verify_adapter_base_fingerprint(dir_32k, ad_dir)
    assert chk["status"] == "verified"

    with pytest.raises(BaseWeightFingerprintError, match="OFF-MANIFOLD ADAPTER MERGE BLOCKED"):
        verify_adapter_base_fingerprint(dir_wrong, ad_dir)

    # Missing fingerprint MUST hard-fail unless explicitly opted in for legacy adapters
    ad_legacy = tmp_path / "adapter_legacy"
    ad_legacy.mkdir()
    with pytest.raises(BaseWeightFingerprintError, match="missing 'base_weight_fingerprint.json'"):
        verify_adapter_base_fingerprint(dir_32k, ad_legacy)
    assert verify_adapter_base_fingerprint(dir_32k, ad_legacy, allow_missing=True)["status"] == "missing_allowed"
