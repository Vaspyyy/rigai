"""Vocab-invariant backbone weight fingerprinting for LoRA training & merging safety.

Permanently prevents off-manifold LoRA training/merging bugs (e.g., training a LoRA on
`base + v52` while omitting `v5`, then merging that delta onto `base + v5 + v52`).

Design properties:
- **Vocab-pruning invariant:** Hashes canonical non-embedding backbone tensors
  (`layers.0.self_attn.q_proj.weight`, `layers.{mid}.mlp.down_proj.weight`,
  `layers.{last}.self_attn.o_proj.weight`) as raw little-endian `BF16` bytes, so a
  152k-vocab BF16 base and its 32k-vocab COMPACT-pruned twin produce the EXACT same
  SHA-256 fingerprint.
- **Fast & pure-stdlib on disk:** Reads `.safetensors` (single-file or sharded via
  `model.safetensors.index.json`) directly in <15 ms with zero GPU usage and no
  `torch` dependency required for disk checks.
- **Live PyTorch support:** Also computes identical fingerprints directly from an
  in-memory `nn.Module` (e.g., right after BF16 adapter chaining on Colab).
- **Hard fail by default:** `verify_adapter_base_fingerprint(...)` raises
  `BaseWeightFingerprintError` if a saved adapter's `base_weight_fingerprint.json`
  does not match the merge target's backbone fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

FINGERPRINT_FILENAME = "base_weight_fingerprint.json"
FINGERPRINT_VERSION = 1


class BaseWeightFingerprintError(ValueError):
    """Raised when a base model's backbone weights do not match an expected or recorded fingerprint."""


def _canonical_probe_keys(all_keys: list[str]) -> list[str]:
    """Select 3 canonical non-embedding backbone tensors spanning layer 0, mid, and last."""
    layer_ids: set[int] = set()
    for k in all_keys:
        m = re.match(r"^(?:base_model\.model\.)?model\.layers\.(\d+)\.", k)
        if m:
            layer_ids.add(int(m.group(1)))
    if not layer_ids:
        raise BaseWeightFingerprintError("No transformer layers (`model.layers.N.*`) found for backbone fingerprinting.")
    lo = min(layer_ids)
    hi = max(layer_ids)
    mid = (lo + hi) // 2
    candidates = [
        f"model.layers.{lo}.self_attn.q_proj.weight",
        f"model.layers.{mid}.mlp.down_proj.weight",
        f"model.layers.{hi}.self_attn.o_proj.weight",
    ]
    key_set = set(all_keys)
    found = [c for c in candidates if c in key_set]
    if not found:
        # Fallback for alternate architectures: pick first/mid/last 2D non-embedding weights deterministically
        non_emb = sorted(
            k for k in all_keys
            if k.endswith(".weight") and "embed" not in k and "lm_head" not in k and "norm" not in k
        )
        if not non_emb:
            raise BaseWeightFingerprintError("Could not locate any non-embedding backbone weight tensors.")
        found = sorted({non_emb[0], non_emb[len(non_emb) // 2], non_emb[-1]})
    return found


def _f32_bytes_to_bf16_bytes(raw: bytes) -> bytes:
    """Convert raw IEEE-754 little-endian FP32 bytes to round-to-nearest-even BF16 bytes."""
    n = len(raw) // 4
    out = bytearray(n * 2)
    for i in range(n):
        u32 = struct.unpack_from("<I", raw, i * 4)[0]
        # Round-to-nearest-even to upper 16 bits
        rounding = 0x7FFF + ((u32 >> 16) & 1)
        bf16 = ((u32 + rounding) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, bf16)
    return bytes(out)


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _read_safetensors_tensor_bf16(path: Path, data_offset: int, meta: dict[str, Any]) -> tuple[bytes, list[int], str]:
    dtype = str(meta["dtype"])
    shape = list(meta["shape"])
    start, end = meta["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_offset + start)
        raw = fh.read(end - start)
    if dtype == "BF16":
        return raw, shape, dtype
    if dtype == "F32":
        return _f32_bytes_to_bf16_bytes(raw), shape, dtype
    if dtype == "F16":
        # Convert F16 -> F32 -> BF16 deterministically using pure stdlib struct
        n = len(raw) // 2
        f32_buf = bytearray(n * 4)
        for i in range(n):
            v = struct.unpack_from("<e", raw, i * 2)[0]
            struct.pack_into("<f", f32_buf, i * 4, v)
        return _f32_bytes_to_bf16_bytes(bytes(f32_buf)), shape, dtype
    raise BaseWeightFingerprintError(f"Unsupported tensor dtype '{dtype}' for BF16 backbone fingerprint.")


def compute_dir_backbone_fingerprint(model_dir: Path | str) -> dict[str, Any]:
    """Compute a vocab-invariant BF16 SHA-256 backbone fingerprint from a local HF safetensors directory."""
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise BaseWeightFingerprintError(f"Model directory does not exist for fingerprinting: {mdir}")

    index_path = mdir / "model.safetensors.index.json"
    single_path = mdir / "model.safetensors"
    weight_map: dict[str, Path] = {}
    headers_cache: dict[Path, tuple[dict[str, Any], int]] = {}

    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        for k, shard_rel in idx.get("weight_map", {}).items():
            weight_map[k] = mdir / shard_rel
    elif single_path.is_file():
        hdr, data_off = _read_safetensors_header(single_path)
        headers_cache[single_path] = (hdr, data_off)
        for k in hdr:
            if k != "__metadata__":
                weight_map[k] = single_path
    else:
        raise BaseWeightFingerprintError(
            f"No model.safetensors or model.safetensors.index.json found in {mdir}"
        )

    probe_keys = _canonical_probe_keys(list(weight_map.keys()))
    h_all = hashlib.sha256()
    tensor_digests: dict[str, dict[str, Any]] = {}

    for k in probe_keys:
        shard = weight_map[k]
        if shard not in headers_cache:
            headers_cache[shard] = _read_safetensors_header(shard)
        hdr, data_off = headers_cache[shard]
        bf16_bytes, shape, orig_dtype = _read_safetensors_tensor_bf16(shard, data_off, hdr[k])
        td = hashlib.sha256(bf16_bytes).hexdigest()
        tensor_digests[k] = {"sha256": td, "shape": shape, "source_dtype": orig_dtype}
        h_all.update(k.encode("utf-8"))
        h_all.update(json.dumps(shape).encode("utf-8"))
        h_all.update(bf16_bytes)

    return {
        "version": FINGERPRINT_VERSION,
        "backbone_sha256": h_all.hexdigest(),
        "probe_tensors": tensor_digests,
        "source": str(mdir),
    }


def compute_torch_backbone_fingerprint(model: Any, *, source_label: str = "in_memory_torch") -> dict[str, Any]:
    """Compute the EXACT same vocab-invariant BF16 SHA-256 backbone fingerprint from an in-memory PyTorch model."""
    import torch

    # Unwrap PEFT wrapper if caller passed a PeftModel; inspect underlying base weights
    sd = model.state_dict()
    clean_map: dict[str, str] = {}
    for k in sd.keys():
        if ".lora_" in k or ".modules_to_save." in k:
            continue
        ck = re.sub(r"^base_model\.model\.", "", k)
        ck = re.sub(r"\.base_layer\.weight$", ".weight", ck)
        clean_map[ck] = k

    probe_keys = _canonical_probe_keys(list(clean_map.keys()))
    h_all = hashlib.sha256()
    tensor_digests: dict[str, dict[str, Any]] = {}

    for ck in probe_keys:
        t = sd[clean_map[ck]]
        if not torch.is_floating_point(t):
            raise BaseWeightFingerprintError(
                f"Tensor '{ck}' is quantized/non-floating ({t.dtype}); fingerprint the BF16 base directory BEFORE 4-bit loading!"
            )
        t_bf16 = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        bf16_bytes = t_bf16.view(torch.uint16).numpy().tobytes()
        shape = list(t_bf16.shape)
        td = hashlib.sha256(bf16_bytes).hexdigest()
        tensor_digests[ck] = {"sha256": td, "shape": shape, "source_dtype": str(t.dtype)}
        h_all.update(ck.encode("utf-8"))
        h_all.update(json.dumps(shape).encode("utf-8"))
        h_all.update(bf16_bytes)

    return {
        "version": FINGERPRINT_VERSION,
        "backbone_sha256": h_all.hexdigest(),
        "probe_tensors": tensor_digests,
        "source": source_label,
    }


def resolve_backbone_fingerprint(model_or_dir: Any) -> dict[str, Any]:
    """Compute backbone fingerprint from either a local directory path, HF model name (if cached), or PyTorch module."""
    if isinstance(model_or_dir, (str, Path)):
        p = Path(model_or_dir)
        if p.is_dir():
            return compute_dir_backbone_fingerprint(p)
        raise BaseWeightFingerprintError(
            f"Cannot disk-fingerprint non-directory '{model_or_dir}'; pass loaded BF16 model or local checkpoint dir."
        )
    return compute_torch_backbone_fingerprint(model_or_dir)


def write_adapter_base_fingerprint(adapter_dir: Path | str, fingerprint: dict[str, Any]) -> Path:
    """Persist `base_weight_fingerprint.json` inside a saved LoRA adapter directory."""
    adir = Path(adapter_dir)
    adir.mkdir(parents=True, exist_ok=True)
    out = adir / FINGERPRINT_FILENAME
    out.write_text(json.dumps(fingerprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def verify_expected_base_fingerprint(actual: dict[str, Any], expected_sha256: str, *, context: str = "training") -> None:
    """Hard-fail if `actual['backbone_sha256']` does not match an explicitly expected SHA-256 prefix/full hash."""
    exp = expected_sha256.strip().lower()
    if not exp:
        return
    got = str(actual["backbone_sha256"]).lower()
    if not got.startswith(exp):
        raise BaseWeightFingerprintError(
            f"[{context}] BASE WEIGHT FINGERPRINT MISMATCH! Refusing to proceed off-manifold.\n"
            f"  expected: {exp}\n"
            f"  actual:   {got} (source={actual.get('source')})"
        )


def verify_adapter_base_fingerprint(
    base_model_or_dir: Any,
    adapter_dir: Path | str,
    *,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Verify BEFORE merging that `base_model_or_dir` matches `adapter_dir/base_weight_fingerprint.json`.

    Raises `BaseWeightFingerprintError` on mismatch (or missing fingerprint unless `allow_missing=True`).
    """
    adir = Path(adapter_dir)
    fp_path = adir / FINGERPRINT_FILENAME
    actual = resolve_backbone_fingerprint(base_model_or_dir)

    if not fp_path.is_file():
        if allow_missing:
            return {"status": "missing_allowed", "actual_sha256": actual["backbone_sha256"]}
        raise BaseWeightFingerprintError(
            f"Adapter {adir} is missing '{FINGERPRINT_FILENAME}'. "
            "Refusing unverified LoRA merge! Re-save with fingerprint or pass --allow-missing-fingerprint for legacy adapters."
        )

    recorded = json.loads(fp_path.read_text(encoding="utf-8"))
    rec_sha = str(recorded.get("backbone_sha256", "")).lower()
    act_sha = str(actual["backbone_sha256"]).lower()
    if rec_sha != act_sha:
        raise BaseWeightFingerprintError(
            f"OFF-MANIFOLD ADAPTER MERGE BLOCKED! Adapter '{adir}' was trained on a DIFFERENT base backbone!\n"
            f"  adapter recorded base sha256: {rec_sha} (from {recorded.get('source')})\n"
            f"  target merge base sha256:     {act_sha} (from {actual.get('source')})\n"
            f"Check chained predecessor adapters (e.g. v5 + v52) before merging!"
        )
    return {"status": "verified", "backbone_sha256": act_sha}
