"""§8.8 Subgroup-Native `.rwt` v1 Binary Weight Format (`Q4_S64`, 4.25 BPW).

Co-designed for GA104 32-thread Vulkan subgroups (`rigc` + `rigvk`) and Zen 3 AVX2:
- Tile size = 64 weights (`K % 64 == 0`), eliminating GGUF's 256-element super-block
  restriction that broke `0.5B` `hidden=896` (`14 * 64`) in Exp 014.
- SoA memory layout per `(rows, cols)` matrix (all buffers 64-byte aligned):
  1. `w_q4`: `rows * (cols // 8)` little-endian `u32` words. Each `u32` packs 8
     consecutive 4-bit offset-8 weights (`nib = clamp(round(w / scale), -8, 7) + 8`,
     nibble `j` at bits `[4*j .. 4*j+3]`). All 32 subgroup lanes read 32 consecutive
     `u32`s = 128 bytes = 1 coalesced GA104 cache sector per iteration.
  2. `scales_f16`: `rows * (cols // 64)` little-endian IEEE-754 binary16 scales
     (`load16.f32` native F16C on Zen 3 + `StorageBuffer16BitAccess` on GA104).
- Exact footprint: `(32 B nibbles + 2 B f16 scale) / 64 weights = 4.25 BPW`.
- Supports offline physical compaction of dead / WSP-pruned FFN channels.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

RWT_MAGIC = b"RWT1\x00\x00\x00\x00"
RWT_VERSION = 1
RWT_TILE_SIZE = 64
RWT_WORDS_PER_TILE = RWT_TILE_SIZE // 8  # 8 u32 words = 32 bytes
RWT_ALIGN = 64
RWT_BPW = 4.25


def f32_to_f16_bits(val: float) -> int:
    """Round float to IEEE-754 binary16 (round-to-nearest-even) and return u16 bits."""
    try:
        packed = struct.pack("<e", float(val))
    except OverflowError:
        packed = struct.pack("<e", math.copysign(65504.0, val))
    return struct.unpack("<H", packed)[0]


def f16_bits_to_f32(bits: int) -> float:
    """Widen IEEE-754 binary16 u16 bits to exact Python float (f32)."""
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def quantize_f32_to_f16(val: float) -> float:
    """Round-trip a float through IEEE-754 binary16 precision."""
    return f16_bits_to_f32(f32_to_f16_bits(val))


def _align_up(n: int, align: int = RWT_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


@dataclass(frozen=True)
class RwtQ4Matrix:
    """One quantized `Q4_S64` weight matrix `(rows, cols)` in SoA subgroup layout."""

    name: str
    rows: int
    cols: int
    w_q4_words: tuple[int, ...]       # length = rows * (cols // 8), each u32
    scales_f16_bits: tuple[int, ...]  # length = rows * (cols // 64), each u16

    def __post_init__(self) -> None:
        if self.rows < 0 or self.cols < 0 or (self.cols % RWT_TILE_SIZE) != 0:
            raise ValueError(
                f"RwtQ4Matrix '{self.name}' requires rows>=0 and cols%64==0, got ({self.rows}, {self.cols})"
            )
        exp_words = self.rows * (self.cols // 8)
        exp_tiles = self.rows * (self.cols // RWT_TILE_SIZE)
        if len(self.w_q4_words) != exp_words:
            raise ValueError(f"Expected {exp_words} u32 words, got {len(self.w_q4_words)}")
        if len(self.scales_f16_bits) != exp_tiles:
            raise ValueError(f"Expected {exp_tiles} f16 scales, got {len(self.scales_f16_bits)}")

    @property
    def n_tiles_per_row(self) -> int:
        return self.cols // RWT_TILE_SIZE

    @property
    def n_words_per_row(self) -> int:
        return self.cols // 8

    @property
    def w_q4_bytes(self) -> bytes:
        return struct.pack(f"<{len(self.w_q4_words)}I", *self.w_q4_words)

    @property
    def scales_f16_bytes(self) -> bytes:
        return struct.pack(f"<{len(self.scales_f16_bits)}H", *self.scales_f16_bits)

    @property
    def total_payload_bytes(self) -> int:
        return len(self.w_q4_words) * 4 + len(self.scales_f16_bits) * 2

    @property
    def effective_bpw(self) -> float:
        total_w = self.rows * self.cols
        return (self.total_payload_bytes * 8.0 / total_w) if total_w > 0 else 0.0


def pack_q4_s64(name: str, weights_2d: Sequence[Sequence[float]]) -> RwtQ4Matrix:
    """Quantize a 2D float matrix `(rows, cols)` (`cols % 64 == 0`) into `Q4_S64`."""
    rows = len(weights_2d)
    cols = len(weights_2d[0]) if rows > 0 else 0
    if cols % RWT_TILE_SIZE != 0:
        raise ValueError(f"cols={cols} must be a multiple of {RWT_TILE_SIZE}")

    words: list[int] = []
    scales: list[int] = []
    n_tiles = cols // RWT_TILE_SIZE

    for r in range(rows):
        row = weights_2d[r]
        if len(row) != cols:
            raise ValueError(f"Row {r} length {len(row)} != cols {cols}")
        for t in range(n_tiles):
            base = t * RWT_TILE_SIZE
            tile = row[base : base + RWT_TILE_SIZE]
            max_abs = max((abs(float(v)) for v in tile), default=0.0)
            if max_abs == 0.0:
                s_bits = 0
                scale = 0.0
            else:
                # Round scale to IEEE-754 binary16 first so quantization uses exact stored scale
                s_bits = f32_to_f16_bits(max_abs / 7.0)
                scale = f16_bits_to_f32(s_bits)
            scales.append(s_bits)

            inv_scale = (1.0 / scale) if scale != 0.0 else 0.0
            for w_local in range(RWT_WORDS_PER_TILE):
                packed_word = 0
                for j in range(8):
                    val = float(tile[w_local * 8 + j])
                    q = int(round(val * inv_scale)) if scale != 0.0 else 0
                    if q < -8:
                        q = -8
                    elif q > 7:
                        q = 7
                    nib = (q + 8) & 0xF
                    packed_word |= nib << (4 * j)
                words.append(packed_word)

    return RwtQ4Matrix(
        name=name,
        rows=rows,
        cols=cols,
        w_q4_words=tuple(words),
        scales_f16_bits=tuple(scales),
    )


def dequant_q4_s64_row(mat: RwtQ4Matrix, row: int) -> list[float]:
    """Exact reference dequantization of row `row` using IEEE-754 binary16 tile scales."""
    if not (0 <= row < mat.rows):
        raise IndexError(f"row {row} out of range [0, {mat.rows})")
    out: list[float] = []
    w_base = row * mat.n_words_per_row
    s_base = row * mat.n_tiles_per_row
    for w_idx in range(mat.n_words_per_row):
        word = mat.w_q4_words[w_base + w_idx]
        scale = f16_bits_to_f32(mat.scales_f16_bits[s_base + (w_idx >> 3)])
        for j in range(8):
            nib = (word >> (4 * j)) & 0xF
            q = nib - 8
            out.append(float(q) * scale)
    return out


def rwt_q4_gemv_row_ref(mat: RwtQ4Matrix, row: int, x: Sequence[float]) -> float:
    """Exact FP32 reference for one `Q4_S64` matrix row dot product."""
    if len(x) < mat.cols:
        raise ValueError(f"x length {len(x)} < cols {mat.cols}")
    deq = dequant_q4_s64_row(mat, row)
    acc = 0.0
    for a, b in zip(deq, x[: mat.cols]):
        acc += a * float(b)
    return acc


def rwt_q4_gemv_mat_ref(mat: RwtQ4Matrix, x: Sequence[float]) -> list[float]:
    """Exact FP32 reference for `Q4_S64` matrix-vector multiply."""
    return [rwt_q4_gemv_row_ref(mat, r, x) for r in range(mat.rows)]


def compact_dead_ffn_channels(
    w_gate: Sequence[Sequence[float]],
    w_up: Sequence[Sequence[float]],
    w_down: Sequence[Sequence[float]],
    active_mask: Sequence[bool],
) -> tuple[list[list[float]], list[list[float]], list[list[float]], tuple[int, ...]]:
    """Physically compact dead/WSP-pruned FFN channels offline while preserving `K % 64 == 0`.

    - `w_gate`, `w_up`: shape `(inter, hidden)` -> compacted to `(kept_aligned, hidden)`.
    - `w_down`: shape `(hidden, inter)` -> compacted to `(hidden, kept_aligned)`.
    If active channels are not already a multiple of 64, pads with the smallest-index
    inactive channels (or zeroes if needed) to the next multiple of 64 so `.rwt` subgroup
    tiling remains 100% coalesced with zero runtime channel-mask branches.
    """
    inter = len(w_gate)
    if len(w_up) != inter or len(active_mask) != inter:
        raise ValueError("Mismatched intermediate dimension across w_gate/w_up/active_mask")
    hidden = len(w_down)
    if any(len(row) != inter for row in w_down):
        raise ValueError("w_down columns must match intermediate dimension")

    active_idx = [i for i, keep in enumerate(active_mask) if keep]
    inactive_idx = [i for i, keep in enumerate(active_mask) if not keep]
    target_n = _align_up(len(active_idx), RWT_TILE_SIZE) if active_idx else 0
    if target_n > inter:
        target_n = inter

    kept = list(active_idx)
    pad_needed = target_n - len(kept)
    if pad_needed > 0:
        kept.extend(inactive_idx[:pad_needed])
    kept_set = set(active_idx)

    new_gate: list[list[float]] = []
    new_up: list[list[float]] = []
    for idx in kept:
        if idx in kept_set:
            new_gate.append([float(v) for v in w_gate[idx]])
            new_up.append([float(v) for v in w_up[idx]])
        else:
            # Zeroed alignment padding lane contributes exactly 0 to FFN output
            new_gate.append([0.0] * len(w_gate[idx]))
            new_up.append([0.0] * len(w_up[idx]))

    new_down: list[list[float]] = []
    for h in range(hidden):
        row = w_down[h]
        new_down.append([float(row[idx]) if idx in kept_set else 0.0 for idx in kept])

    return new_gate, new_up, new_down, tuple(kept)


def write_rwt_file(
    path: Path,
    matrices: Sequence[RwtQ4Matrix],
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a list of `RwtQ4Matrix` tensors into a 64B-aligned `.rwt` v1 container."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # First compute relative payload offsets from start of payload region
    tensor_entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    rel_off = 0
    for mat in matrices:
        w_bytes = mat.w_q4_bytes
        s_bytes = mat.scales_f16_bytes
        w_off = _align_up(rel_off, RWT_ALIGN)
        if w_off > rel_off:
            blobs.append(b"\x00" * (w_off - rel_off))
        blobs.append(w_bytes)
        rel_off = w_off + len(w_bytes)

        s_off = _align_up(rel_off, RWT_ALIGN)
        if s_off > rel_off:
            blobs.append(b"\x00" * (s_off - rel_off))
        blobs.append(s_bytes)
        rel_off = s_off + len(s_bytes)

        tensor_entries.append(
            {
                "name": mat.name,
                "quant": "Q4_S64",
                "tile_size": RWT_TILE_SIZE,
                "rows": mat.rows,
                "cols": mat.cols,
                "w_q4_rel_offset": w_off,
                "w_q4_bytes": len(w_bytes),
                "scales_f16_rel_offset": s_off,
                "scales_f16_bytes": len(s_bytes),
                "sha256": hashlib.sha256(w_bytes + s_bytes).hexdigest(),
            }
        )

    header_obj = {
        "version": RWT_VERSION,
        "format": "Q4_S64",
        "bpw": RWT_BPW,
        "align": RWT_ALIGN,
        "metadata": dict(metadata or {}),
        "tensors": tensor_entries,
    }
    header_json = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Preamble: 8B magic + 8B header_len + header_json + zero-pad to 64B boundary
    preamble_len = 16 + len(header_json)
    payload_start = _align_up(preamble_len, RWT_ALIGN)
    pad = b"\x00" * (payload_start - preamble_len)

    with path.open("wb") as fh:
        fh.write(RWT_MAGIC)
        fh.write(struct.pack("<Q", len(header_json)))
        fh.write(header_json)
        fh.write(pad)
        for chunk in blobs:
            fh.write(chunk)

    return {
        "path": str(path),
        "total_bytes": payload_start + rel_off,
        "payload_start": payload_start,
        "n_tensors": len(matrices),
        "header": header_obj,
    }


def read_rwt_file(path: Path) -> tuple[dict[str, Any], dict[str, RwtQ4Matrix]]:
    """Read and SHA-256-verify a `.rwt` v1 container back into `RwtQ4Matrix` objects."""
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:8] != RWT_MAGIC:
        raise ValueError(f"{path} is not a valid RWT1 file")
    header_len = struct.unpack("<Q", raw[8:16])[0]
    header_obj = json.loads(raw[16 : 16 + header_len].decode("utf-8"))
    if header_obj.get("version") != RWT_VERSION:
        raise ValueError(f"Unsupported RWT version: {header_obj.get('version')}")
    payload_start = _align_up(16 + header_len, RWT_ALIGN)

    matrices: dict[str, RwtQ4Matrix] = {}
    for ent in header_obj["tensors"]:
        w_start = payload_start + int(ent["w_q4_rel_offset"])
        w_len = int(ent["w_q4_bytes"])
        s_start = payload_start + int(ent["scales_f16_rel_offset"])
        s_len = int(ent["scales_f16_bytes"])
        w_bytes = raw[w_start : w_start + w_len]
        s_bytes = raw[s_start : s_start + s_len]
        digest = hashlib.sha256(w_bytes + s_bytes).hexdigest()
        if digest != ent["sha256"]:
            raise ValueError(f"SHA-256 mismatch for tensor '{ent['name']}' in {path}")
        words = struct.unpack(f"<{w_len // 4}I", w_bytes) if w_len else ()
        scales = struct.unpack(f"<{s_len // 2}H", s_bytes) if s_len else ()
        matrices[ent["name"]] = RwtQ4Matrix(
            name=str(ent["name"]),
            rows=int(ent["rows"]),
            cols=int(ent["cols"]),
            w_q4_words=words,
            scales_f16_bits=scales,
        )
    return header_obj, matrices


def estimate_rwt_gemv_bytes(rows: int, cols: int) -> dict[str, int | float]:
    """Exact GDDR6 bytes read + written for one `Q4_S64` `(rows x cols) * (cols,)` GEMV."""
    w_q4_bytes = rows * (cols // 2)
    scales_bytes = rows * (cols // RWT_TILE_SIZE) * 2
    x_bytes = cols * 4
    out_bytes = rows * 4
    total_bytes = w_q4_bytes + scales_bytes + x_bytes + out_bytes
    return {
        "rows": rows,
        "cols": cols,
        "w_q4_bytes": w_q4_bytes,
        "scales_f16_bytes": scales_bytes,
        "x_bytes": x_bytes,
        "out_bytes": out_bytes,
        "total_bytes": total_bytes,
        "bpw": round(((w_q4_bytes + scales_bytes) * 8.0) / max(1, rows * cols), 4),
    }
