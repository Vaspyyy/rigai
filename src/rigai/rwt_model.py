"""`.rwtm` v1 Binary Qwen2/Rai Transformer Model Container, Native Rig BF16->Q4_S64 Converter
& Exact Reference Forward Pass (`P0` RigInfer End-to-End Backend).

Zero external Python dependencies (pure stdlib + `rigc`-compiled native quantizer for
multi-GB real HuggingFace BF16 safetensors checkpoints like `Rai2-1.5B-v5.2` `COMPACT-32k`).

Binary layout (`.rwtm` v1):
- Fixed 512-byte little-endian header (8 x 64B cache lines) readable directly by static
  `-nostdlib` `riginfer_engine.rig` via `mmap` with zero JSON parsing.
- All weight matrices stored in `.rwt` `Q4_S64` SoA layout (`4.25 BPW`: packed `u32` nibbles
  + IEEE binary16 tile scales, 64B-aligned) so CPU scalar, CPU AVX2 `f32x8`, and GA104 Vulkan
  32-lane subgroup kernels read the exact same file with zero repacking.
- Every transformer layer has an identical `layer_stride` with 19 relative offsets recorded
  in header bytes `184..335`.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rigai.compiler import compile_rig, default_rigc_bin
from rigai.rwt_format import (
    RWT_ALIGN,
    RWT_TILE_SIZE,
    RwtQ4Matrix,
    dequant_q4_s64_row,
    f16_bits_to_f32,
    f32_to_f16_bits,
    pack_q4_s64,
    rwt_q4_gemv_mat_ref,
)

RWTM_MAGIC_BYTES = b"RWTM1\x00\x00\x00"
RWTM_MAGIC_I64 = struct.unpack("<Q", RWTM_MAGIC_BYTES)[0]
RWTM_VERSION = 1
RWTM_HEADER_BYTES = 512

# Header byte offsets (must match `riginfer_engine.rig` constants identically!)
HDR_MAGIC = 0
HDR_VERSION = 8
HDR_VOCAB_SIZE = 16
HDR_HIDDEN_SIZE = 24
HDR_INTER_SIZE = 32
HDR_N_LAYERS = 40
HDR_N_Q_HEADS = 48
HDR_N_KV_HEADS = 56
HDR_HEAD_DIM = 64
HDR_TIE_EMBED = 72
HDR_HAS_QKV_BIAS = 80
HDR_BOS_ID = 88
HDR_EOS_ID = 96
HDR_RMS_EPS_BITS = 104
HDR_ROPE_THETA_BITS = 112
HDR_TOTAL_BYTES = 120
HDR_OFF_EMBED_W = 128
HDR_OFF_EMBED_S = 136
HDR_OFF_LAYERS = 144
HDR_LAYER_STRIDE = 152
HDR_OFF_FINAL_NORM = 160
HDR_OFF_LM_W = 168
HDR_OFF_LM_S = 176
HDR_REL_BASE = 184  # 19 consecutive i64 relative layer offsets (184..335)


def _align64(n: int) -> int:
    return (n + RWT_ALIGN - 1) & ~(RWT_ALIGN - 1)


def _f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _u32_to_f32(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


@dataclass(frozen=True)
class RwtmConfig:
    vocab_size: int
    hidden_size: int
    inter_size: int
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    tie_word_embeddings: bool = True
    has_qkv_bias: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0

    @property
    def q_dim(self) -> int:
        return self.n_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def validate(self) -> None:
        if self.hidden_size % RWT_TILE_SIZE != 0:
            raise ValueError(f"hidden_size={self.hidden_size} must be divisible by {RWT_TILE_SIZE}")
        if self.inter_size % RWT_TILE_SIZE != 0:
            raise ValueError(f"inter_size={self.inter_size} must be divisible by {RWT_TILE_SIZE}")
        if self.q_dim % RWT_TILE_SIZE != 0:
            raise ValueError(f"q_dim={self.q_dim} must be divisible by {RWT_TILE_SIZE}")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_q_heads={self.n_q_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")


@dataclass(frozen=True)
class RwtmLayerLayout:
    layer_stride: int
    rel_in_norm: int
    rel_q_w: int
    rel_q_s: int
    rel_q_b: int
    rel_k_w: int
    rel_k_s: int
    rel_k_b: int
    rel_v_w: int
    rel_v_s: int
    rel_v_b: int
    rel_o_w: int
    rel_o_s: int
    rel_post_norm: int
    rel_gate_w: int
    rel_gate_s: int
    rel_up_w: int
    rel_up_s: int
    rel_down_w: int
    rel_down_s: int

    def as_19_tuple(self) -> tuple[int, ...]:
        return (
            self.rel_in_norm,
            self.rel_q_w,
            self.rel_q_s,
            self.rel_q_b,
            self.rel_k_w,
            self.rel_k_s,
            self.rel_k_b,
            self.rel_v_w,
            self.rel_v_s,
            self.rel_v_b,
            self.rel_o_w,
            self.rel_o_s,
            self.rel_post_norm,
            self.rel_gate_w,
            self.rel_gate_s,
            self.rel_up_w,
            self.rel_up_s,
            self.rel_down_w,
            self.rel_down_s,
        )


def compute_rwtm_layout(cfg: RwtmConfig) -> dict[str, Any]:
    """Deterministically compute every 64B-aligned byte offset in a `.rwtm` v1 file."""
    cfg.validate()
    h = cfg.hidden_size
    inter = cfg.inter_size
    qd = cfg.q_dim
    kvd = cfg.kv_dim
    v = cfg.vocab_size

    def _q4_sizes(rows: int, cols: int) -> tuple[int, int]:
        return rows * (cols // 2), rows * (cols // RWT_TILE_SIZE) * 2

    # Compute per-layer relative offsets
    rel = 0

    def _alloc_rel(nbytes: int) -> int:
        nonlocal rel
        off = _align64(rel)
        rel = off + nbytes
        return off

    rel_in_norm = _alloc_rel(h * 4)
    qw_b, qs_b = _q4_sizes(qd, h)
    rel_q_w = _alloc_rel(qw_b)
    rel_q_s = _alloc_rel(qs_b)
    rel_q_b = _alloc_rel(qd * 4)

    kw_b, ks_b = _q4_sizes(kvd, h)
    rel_k_w = _alloc_rel(kw_b)
    rel_k_s = _alloc_rel(ks_b)
    rel_k_b = _alloc_rel(kvd * 4)

    vw_b, vs_b = _q4_sizes(kvd, h)
    rel_v_w = _alloc_rel(vw_b)
    rel_v_s = _alloc_rel(vs_b)
    rel_v_b = _alloc_rel(kvd * 4)

    ow_b, os_b = _q4_sizes(h, qd)
    rel_o_w = _alloc_rel(ow_b)
    rel_o_s = _alloc_rel(os_b)

    rel_post_norm = _alloc_rel(h * 4)

    gw_b, gs_b = _q4_sizes(inter, h)
    rel_gate_w = _alloc_rel(gw_b)
    rel_gate_s = _alloc_rel(gs_b)

    uw_b, us_b = _q4_sizes(inter, h)
    rel_up_w = _alloc_rel(uw_b)
    rel_up_s = _alloc_rel(us_b)

    dw_b, ds_b = _q4_sizes(h, inter)
    rel_down_w = _alloc_rel(dw_b)
    rel_down_s = _alloc_rel(ds_b)

    layer_stride = _align64(rel)
    layer_layout = RwtmLayerLayout(
        layer_stride=layer_stride,
        rel_in_norm=rel_in_norm,
        rel_q_w=rel_q_w,
        rel_q_s=rel_q_s,
        rel_q_b=rel_q_b,
        rel_k_w=rel_k_w,
        rel_k_s=rel_k_s,
        rel_k_b=rel_k_b,
        rel_v_w=rel_v_w,
        rel_v_s=rel_v_s,
        rel_v_b=rel_v_b,
        rel_o_w=rel_o_w,
        rel_o_s=rel_o_s,
        rel_post_norm=rel_post_norm,
        rel_gate_w=rel_gate_w,
        rel_gate_s=rel_gate_s,
        rel_up_w=rel_up_w,
        rel_up_s=rel_up_s,
        rel_down_w=rel_down_w,
        rel_down_s=rel_down_s,
    )

    cur = RWTM_HEADER_BYTES

    def _alloc_abs(nbytes: int) -> int:
        nonlocal cur
        off = _align64(cur)
        cur = off + nbytes
        return off

    ew_b, es_b = _q4_sizes(v, h)
    off_embed_w = _alloc_abs(ew_b)
    off_embed_s = _alloc_abs(es_b)
    off_layers = _alloc_abs(cfg.n_layers * layer_stride)
    off_final_norm = _alloc_abs(h * 4)
    if cfg.tie_word_embeddings:
        off_lm_w = off_embed_w
        off_lm_s = off_embed_s
    else:
        off_lm_w = _alloc_abs(ew_b)
        off_lm_s = _alloc_abs(es_b)

    total_bytes = _align64(cur)
    return {
        "layer_layout": layer_layout,
        "off_embed_w": off_embed_w,
        "off_embed_s": off_embed_s,
        "off_layers": off_layers,
        "off_final_norm": off_final_norm,
        "off_lm_w": off_lm_w,
        "off_lm_s": off_lm_s,
        "total_bytes": total_bytes,
    }


def pack_rwtm_header(cfg: RwtmConfig, layout: dict[str, Any]) -> bytes:
    """Serialize the fixed 512-byte `.rwtm` v1 binary header."""
    ll: RwtmLayerLayout = layout["layer_layout"]
    buf = bytearray(RWTM_HEADER_BYTES)
    head_fields = (
        RWTM_MAGIC_I64,
        RWTM_VERSION,
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.inter_size,
        cfg.n_layers,
        cfg.n_q_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        1 if cfg.tie_word_embeddings else 0,
        1 if cfg.has_qkv_bias else 0,
        cfg.bos_token_id,
        cfg.eos_token_id,
        _f32_to_u32(cfg.rms_norm_eps),
        _f32_to_u32(cfg.rope_theta),
        layout["total_bytes"],
        layout["off_embed_w"],
        layout["off_embed_s"],
        layout["off_layers"],
        ll.layer_stride,
        layout["off_final_norm"],
        layout["off_lm_w"],
        layout["off_lm_s"],
    )
    struct.pack_into(f"<{len(head_fields)}Q", buf, 0, *head_fields)
    rel_fields = ll.as_19_tuple()
    struct.pack_into(f"<{len(rel_fields)}Q", buf, HDR_REL_BASE, *rel_fields)
    return bytes(buf)


def read_rwtm_header(path: Path) -> tuple[RwtmConfig, dict[str, Any]]:
    """Read and validate the 512-byte `.rwtm` v1 binary header."""
    with path.open("rb") as fh:
        raw = fh.read(RWTM_HEADER_BYTES)
    if len(raw) < RWTM_HEADER_BYTES or raw[:8] != RWTM_MAGIC_BYTES:
        raise ValueError(f"{path} is not a valid RWTM1 model file")
    vals = struct.unpack_from("<23Q", raw, 0)
    rels = struct.unpack_from("<19Q", raw, HDR_REL_BASE)
    if vals[1] != RWTM_VERSION:
        raise ValueError(f"Unsupported RWTM version {vals[1]}")
    cfg = RwtmConfig(
        vocab_size=int(vals[2]),
        hidden_size=int(vals[3]),
        inter_size=int(vals[4]),
        n_layers=int(vals[5]),
        n_q_heads=int(vals[6]),
        n_kv_heads=int(vals[7]),
        head_dim=int(vals[8]),
        tie_word_embeddings=bool(vals[9]),
        has_qkv_bias=bool(vals[10]),
        bos_token_id=int(vals[11]),
        eos_token_id=int(vals[12]),
        rms_norm_eps=_u32_to_f32(int(vals[13])),
        rope_theta=_u32_to_f32(int(vals[14])),
    )
    ll = RwtmLayerLayout(int(vals[19]), *(int(x) for x in rels))
    layout = {
        "layer_layout": ll,
        "total_bytes": int(vals[15]),
        "off_embed_w": int(vals[16]),
        "off_embed_s": int(vals[17]),
        "off_layers": int(vals[18]),
        "off_final_norm": int(vals[20]),
        "off_lm_w": int(vals[21]),
        "off_lm_s": int(vals[22]),
    }
    return cfg, layout


# ---------------------------------------------------------------------------
# In-Memory Model Representation & Exact Python Qwen2 Reference Forward Pass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RwtmLayerWeights:
    in_norm: tuple[float, ...]
    q_proj: RwtQ4Matrix
    q_bias: tuple[float, ...]
    k_proj: RwtQ4Matrix
    k_bias: tuple[float, ...]
    v_proj: RwtQ4Matrix
    v_bias: tuple[float, ...]
    o_proj: RwtQ4Matrix
    post_norm: tuple[float, ...]
    gate_proj: RwtQ4Matrix
    up_proj: RwtQ4Matrix
    down_proj: RwtQ4Matrix


@dataclass(frozen=True)
class RwtmModel:
    config: RwtmConfig
    embed_tokens: RwtQ4Matrix
    layers: tuple[RwtmLayerWeights, ...]
    final_norm: tuple[float, ...]
    lm_head: RwtQ4Matrix | None = None  # None when tie_word_embeddings=True


def write_rwtm_model(path: Path, model: RwtmModel) -> dict[str, Any]:
    """Write an in-memory `RwtmModel` into a 64B-aligned `.rwtm` v1 binary file."""
    cfg = model.config
    layout = compute_rwtm_layout(cfg)
    ll: RwtmLayerLayout = layout["layer_layout"]
    buf = bytearray(layout["total_bytes"])
    buf[0:RWTM_HEADER_BYTES] = pack_rwtm_header(cfg, layout)

    def _put(off: int, data: bytes) -> None:
        buf[off : off + len(data)] = data

    def _put_f32s(off: int, vals: Sequence[float]) -> None:
        _put(off, struct.pack(f"<{len(vals)}f", *(float(x) for x in vals)))

    _put(layout["off_embed_w"], model.embed_tokens.w_q4_bytes)
    _put(layout["off_embed_s"], model.embed_tokens.scales_f16_bytes)

    for li, lw in enumerate(model.layers):
        base = layout["off_layers"] + li * ll.layer_stride
        _put_f32s(base + ll.rel_in_norm, lw.in_norm)
        _put(base + ll.rel_q_w, lw.q_proj.w_q4_bytes)
        _put(base + ll.rel_q_s, lw.q_proj.scales_f16_bytes)
        _put_f32s(base + ll.rel_q_b, lw.q_bias)
        _put(base + ll.rel_k_w, lw.k_proj.w_q4_bytes)
        _put(base + ll.rel_k_s, lw.k_proj.scales_f16_bytes)
        _put_f32s(base + ll.rel_k_b, lw.k_bias)
        _put(base + ll.rel_v_w, lw.v_proj.w_q4_bytes)
        _put(base + ll.rel_v_s, lw.v_proj.scales_f16_bytes)
        _put_f32s(base + ll.rel_v_b, lw.v_bias)
        _put(base + ll.rel_o_w, lw.o_proj.w_q4_bytes)
        _put(base + ll.rel_o_s, lw.o_proj.scales_f16_bytes)
        _put_f32s(base + ll.rel_post_norm, lw.post_norm)
        _put(base + ll.rel_gate_w, lw.gate_proj.w_q4_bytes)
        _put(base + ll.rel_gate_s, lw.gate_proj.scales_f16_bytes)
        _put(base + ll.rel_up_w, lw.up_proj.w_q4_bytes)
        _put(base + ll.rel_up_s, lw.up_proj.scales_f16_bytes)
        _put(base + ll.rel_down_w, lw.down_proj.w_q4_bytes)
        _put(base + ll.rel_down_s, lw.down_proj.scales_f16_bytes)

    _put_f32s(layout["off_final_norm"], model.final_norm)
    if not cfg.tie_word_embeddings:
        assert model.lm_head is not None
        _put(layout["off_lm_w"], model.lm_head.w_q4_bytes)
        _put(layout["off_lm_s"], model.lm_head.scales_f16_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return {"path": str(path), "total_bytes": layout["total_bytes"], "n_layers": cfg.n_layers}


def build_synthetic_qwen2_rwtm(
    *,
    vocab_size: int = 64,
    hidden_size: int = 64,
    inter_size: int = 128,
    n_layers: int = 2,
    n_q_heads: int = 4,
    n_kv_heads: int = 2,
    seed: int = 2026,
    tie_word_embeddings: bool = True,
) -> RwtmModel:
    """Construct a deterministic, non-trivial synthetic Qwen2 `.rwtm` model for exact parity tests."""
    head_dim = hidden_size // n_q_heads
    cfg = RwtmConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        inter_size=inter_size,
        n_layers=n_layers,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        tie_word_embeddings=tie_word_embeddings,
        has_qkv_bias=True,
        bos_token_id=0,
        eos_token_id=1,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    cfg.validate()
    st = seed & 0xFFFFFFFF

    def _next_f(scale: float) -> float:
        nonlocal st
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        return round((((st >> 16) / 32768.0) - 1.0) * scale, 5)

    def _mat(name: str, r: int, c: int, scale: float) -> RwtQ4Matrix:
        return pack_q4_s64(name, [[_next_f(scale) for _ in range(c)] for _ in range(r)])

    def _vec(n: int, scale: float, offset: float = 0.0) -> tuple[float, ...]:
        return tuple(round(offset + _next_f(scale), 5) for _ in range(n))

    embed = _mat("embed_tokens", vocab_size, hidden_size, 0.35)
    layers: list[RwtmLayerWeights] = []
    for li in range(n_layers):
        layers.append(
            RwtmLayerWeights(
                in_norm=_vec(hidden_size, 0.15, offset=1.0),
                q_proj=_mat(f"l{li}.q", cfg.q_dim, hidden_size, 0.25),
                q_bias=_vec(cfg.q_dim, 0.08),
                k_proj=_mat(f"l{li}.k", cfg.kv_dim, hidden_size, 0.25),
                k_bias=_vec(cfg.kv_dim, 0.08),
                v_proj=_mat(f"l{li}.v", cfg.kv_dim, hidden_size, 0.25),
                v_bias=_vec(cfg.kv_dim, 0.08),
                o_proj=_mat(f"l{li}.o", hidden_size, cfg.q_dim, 0.25),
                post_norm=_vec(hidden_size, 0.15, offset=1.0),
                gate_proj=_mat(f"l{li}.gate", inter_size, hidden_size, 0.25),
                up_proj=_mat(f"l{li}.up", inter_size, hidden_size, 0.25),
                down_proj=_mat(f"l{li}.down", hidden_size, inter_size, 0.20),
            )
        )
    final_norm = _vec(hidden_size, 0.15, offset=1.0)
    lm_head = None if tie_word_embeddings else _mat("lm_head", vocab_size, hidden_size, 0.30)
    return RwtmModel(cfg, embed, tuple(layers), final_norm, lm_head)


def _rmsnorm_ref(x: list[float], w: Sequence[float], eps: float) -> list[float]:
    n = len(x)
    ms = sum(v * v for v in x) / float(n)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * float(w[i]) for i in range(n)]


def _rope_neox_inplace_ref(vec: list[float], pos: int, n_heads: int, head_dim: int, theta: float) -> None:
    half = head_dim // 2
    for h in range(n_heads):
        base = h * head_dim
        for i in range(half):
            freq = 1.0 / (theta ** ((2.0 * i) / float(head_dim)))
            ang = float(pos) * freq
            c = math.cos(ang)
            s = math.sin(ang)
            x0 = vec[base + i]
            x1 = vec[base + i + half]
            vec[base + i] = x0 * c - x1 * s
            vec[base + i + half] = x0 * s + x1 * c


def _softmax_ref(xs: list[float]) -> list[float]:
    m = max(xs)
    es = [math.exp(v - m) for v in xs]
    s = sum(es)
    return [e / s for e in es]


def qwen2_rwtm_generate_ref(
    model: RwtmModel,
    prompt_tokens: Sequence[int],
    *,
    max_new_tokens: int = 8,
) -> tuple[list[int], list[float]]:
    """Exact Qwen2 autoregressive greedy decode reference matching `.rwtm` + FP16 KV-cache.

    Returns `(generated_tokens, final_step_logits)`.
    """
    cfg = model.config
    h = cfg.hidden_size
    qd = cfg.q_dim
    kvd = cfg.kv_dim
    hd = cfg.head_dim
    n_qh = cfg.n_q_heads
    n_kvh = cfg.n_kv_heads
    group = n_qh // n_kvh
    inv_sqrt_d = 1.0 / math.sqrt(float(hd))

    # Per-layer FP16 KV caches: list of [pos -> list[u16_bits] of length kv_dim]
    k_caches: list[list[list[int]]] = [[] for _ in range(cfg.n_layers)]
    v_caches: list[list[list[int]]] = [[] for _ in range(cfg.n_layers)]

    def _step(tok_id: int, pos: int) -> list[float]:
        x = dequant_q4_s64_row(model.embed_tokens, tok_id)
        for li, lw in enumerate(model.layers):
            xn = _rmsnorm_ref(x, lw.in_norm, cfg.rms_norm_eps)
            q = rwt_q4_gemv_mat_ref(lw.q_proj, xn)
            k = rwt_q4_gemv_mat_ref(lw.k_proj, xn)
            v = rwt_q4_gemv_mat_ref(lw.v_proj, xn)
            if cfg.has_qkv_bias:
                q = [q[i] + float(lw.q_bias[i]) for i in range(qd)]
                k = [k[i] + float(lw.k_bias[i]) for i in range(kvd)]
                v = [v[i] + float(lw.v_bias[i]) for i in range(kvd)]
            _rope_neox_inplace_ref(q, pos, n_qh, hd, cfg.rope_theta)
            _rope_neox_inplace_ref(k, pos, n_kvh, hd, cfg.rope_theta)
            k_caches[li].append([f32_to_f16_bits(val) for val in k])
            v_caches[li].append([f32_to_f16_bits(val) for val in v])

            seq_len = pos + 1
            attn_out = [0.0] * qd
            for qh in range(n_qh):
                kvh = qh // group
                q_sl = q[qh * hd : (qh + 1) * hd]
                scores: list[float] = []
                for t in range(seq_len):
                    k_row = k_caches[li][t]
                    base = kvh * hd
                    dot = sum(q_sl[d] * f16_bits_to_f32(k_row[base + d]) for d in range(hd))
                    scores.append(dot * inv_sqrt_d)
                probs = _softmax_ref(scores)
                for d in range(hd):
                    acc = 0.0
                    for t in range(seq_len):
                        acc += probs[t] * f16_bits_to_f32(v_caches[li][t][kvh * hd + d])
                    attn_out[qh * hd + d] = acc

            o_proj = rwt_q4_gemv_mat_ref(lw.o_proj, attn_out)
            x = [x[i] + o_proj[i] for i in range(h)]

            xn2 = _rmsnorm_ref(x, lw.post_norm, cfg.rms_norm_eps)
            gate = rwt_q4_gemv_mat_ref(lw.gate_proj, xn2)
            up = rwt_q4_gemv_mat_ref(lw.up_proj, xn2)
            swiglu = [(gate[i] / (1.0 + math.exp(-gate[i]))) * up[i] for i in range(cfg.inter_size)]
            down = rwt_q4_gemv_mat_ref(lw.down_proj, swiglu)
            x = [x[i] + down[i] for i in range(h)]

        xf = _rmsnorm_ref(x, model.final_norm, cfg.rms_norm_eps)
        lm_mat = model.embed_tokens if cfg.tie_word_embeddings else model.lm_head
        assert lm_mat is not None
        return rwt_q4_gemv_mat_ref(lm_mat, xf)

    logits: list[float] = []
    pos = 0
    for tok in prompt_tokens:
        logits = _step(int(tok), pos)
        pos += 1

    generated: list[int] = []
    for step_i in range(max_new_tokens):
        nxt = max(range(len(logits)), key=lambda idx: logits[idx])
        generated.append(nxt)
        if nxt == cfg.eos_token_id:
            break
        if step_i + 1 < max_new_tokens:
            logits = _step(nxt, pos)
            pos += 1
    return generated, logits


# ---------------------------------------------------------------------------
# Fast Native Rig BF16 Safetensors -> `.rwtm` v1 Converter (Zero Numpy/Torch!)
# ---------------------------------------------------------------------------

# Standalone Rig program reading raw BF16 bytes from stdin (`rows * cols * 2` bytes) and
# writing either:
# - mode 0: FP32 bytes (`n * 4` bytes) for 1D norms/biases, OR
# - mode 1: `Q4_S64` packed `w_q4` (`rows * cols / 2`) followed by `scales_f16` (`rows * cols / 32`).
_RIG_BF16_QUANTIZER_SRC = """fn mmap_anon(%n: i64) -> ptr {
entry:
  %sz0: i64 = add.i64 %n, 4095:i64
  %sz: i64 = and.i64 %sz0, -4096:i64
  %raw: i64 = syscall 9:i64, 0:i64, %sz, 3:i64, 34:i64, -1:i64, 0:i64
  %p: ptr = inttoptr.ptr %raw
  ret %p
}

fn read_exact(%fd: i64, %buf: ptr, %n: i64) -> i64 {
entry:
  br loop(0:i64)
loop(%got: i64):
  %done_c: bool = ge.i64 %got, %n
  br %done_c, ok(%got), do_read(%got)
do_read(%g: i64):
  %p: ptr = ptradd.ptr %buf, %g
  %rem: i64 = sub.i64 %n, %g
  %r: i64 = syscall 0:i64, %fd, %p, %rem
  %bad: bool = le.i64 %r, 0:i64
  br %bad, fail, adv(%g, %r)
adv(%g2: i64, %r2: i64):
  %g3: i64 = add.i64 %g2, %r2
  br loop(%g3)
ok(%res: i64):
  ret %res
fail:
  ret -1:i64
}

fn write_exact(%fd: i64, %buf: ptr, %n: i64) -> i64 {
entry:
  br loop(0:i64)
loop(%sent: i64):
  %done_c: bool = ge.i64 %sent, %n
  br %done_c, ok(%sent), do_write(%sent)
do_write(%s: i64):
  %p: ptr = ptradd.ptr %buf, %s
  %rem: i64 = sub.i64 %n, %s
  %w: i64 = syscall 1:i64, %fd, %p, %rem
  %bad: bool = le.i64 %w, 0:i64
  br %bad, fail, adv(%s, %w)
adv(%s2: i64, %w2: i64):
  %s3: i64 = add.i64 %s2, %w2
  br loop(%s3)
ok(%res: i64):
  ret %res
fail:
  ret -1:i64
}

fn bf16_to_f32(%u16: i64) -> f32
  effects [pure]
{
entry:
  %bits: i64 = shl.i64 %u16, 16:i64
  %f: f32 = bitcast.f32 %bits
  ret %f
}

fn main() -> i64 {
entry:
  %hdr: ptr = alloca 24:i64
  %hr: i64 = call read_exact(0:i64, %hdr, 24:i64)
  %hbad: bool = ne.i64 %hr, 24:i64
  br %hbad, err(1:i64), parse_hdr
parse_hdr:
  %p0: ptr = ptradd.ptr %hdr, 0:i64
  %mode: i64 = load.i64 %p0
  %p1: ptr = ptradd.ptr %hdr, 8:i64
  %rows: i64 = load.i64 %p1
  %p2: ptr = ptradd.ptr %hdr, 16:i64
  %cols: i64 = load.i64 %p2
  %nelems: i64 = mul.i64 %rows, %cols
  %in_bytes: i64 = shl.i64 %nelems, 1:i64
  %in_buf: ptr = call mmap_anon(%in_bytes)
  %ir: i64 = call read_exact(0:i64, %in_buf, %in_bytes)
  %ibad: bool = ne.i64 %ir, %in_bytes
  br %ibad, err(2:i64), dispatch
dispatch:
  %is_f32: bool = eq.i64 %mode, 0:i64
  br %is_f32, do_f32, do_q4
do_f32:
  %out_b: i64 = shl.i64 %nelems, 2:i64
  %out_f: ptr = call mmap_anon(%out_b)
  br f32_loop(0:i64)
f32_loop(%fi: i64):
  %ioff: i64 = shl.i64 %fi, 1:i64
  %ip: ptr = ptradd.ptr %in_buf, %ioff
  %u16: i64 = load16.i64 %ip
  %fv: f32 = call bf16_to_f32(%u16)
  %ooff: i64 = shl.i64 %fi, 2:i64
  %op: ptr = ptradd.ptr %out_f, %ooff
  store.f32 %op, %fv
  %fi2: i64 = add.i64 %fi, 1:i64
  %fmore: bool = lt.i64 %fi2, %nelems
  br %fmore, f32_loop(%fi2), f32_write
f32_write:
  %wr: i64 = call write_exact(1:i64, %out_f, %out_b)
  %wbad: bool = ne.i64 %wr, %out_b
  br %wbad, err(3:i64), ok
do_q4:
  %n_tiles: i64 = shr.i64 %nelems, 6:i64
  %w_bytes: i64 = shr.i64 %nelems, 1:i64
  %s_bytes: i64 = shl.i64 %n_tiles, 1:i64
  %w_buf: ptr = call mmap_anon(%w_bytes)
  %s_buf: ptr = call mmap_anon(%s_bytes)
  %sc_slot: ptr = alloca 8:i64
  br tloop(0:i64)
tloop(%t: i64):
  %t_e0: i64 = shl.i64 %t, 6:i64
  br max_loop(%t, %t_e0, 0:i64, 0.0:f32)
max_loop(%t1: i64, %e0: i64, %mi: i64, %mx: f32):
  %idx: i64 = add.i64 %e0, %mi
  %boff: i64 = shl.i64 %idx, 1:i64
  %bp: ptr = ptradd.ptr %in_buf, %boff
  %u: i64 = load16.i64 %bp
  %fv_m: f32 = call bf16_to_f32(%u)
  %av: f32 = abs.f32 %fv_m
  %mx2: f32 = max.f32 %mx, %av
  %mi2: i64 = add.i64 %mi, 1:i64
  %mmore: bool = lt.i64 %mi2, 64:i64
  br %mmore, max_loop(%t1, %e0, %mi2, %mx2), scale_tile(%t1, %e0, %mx2)
scale_tile(%t2: i64, %e02: i64, %max_abs: f32):
  %is_z: bool = eq.f32 %max_abs, 0.0:f32
  %raw_sc: f32 = div.f32 %max_abs, 7.0:f32
  %sc_in: f32 = select.f32 %is_z, 0.0:f32, %raw_sc
  store16.f32 %sc_slot, %sc_in
  %sc_f16: f32 = load16.f32 %sc_slot
  %soff: i64 = shl.i64 %t2, 1:i64
  %sp: ptr = ptradd.ptr %s_buf, %soff
  store16.f32 %sp, %sc_f16
  %sc_zero: bool = eq.f32 %sc_f16, 0.0:f32
  %inv_raw: f32 = div.f32 1.0:f32, %sc_f16
  %inv_sc: f32 = select.f32 %sc_zero, 0.0:f32, %inv_raw
  %w_base: i64 = shl.i64 %t2, 3:i64
  br wloop(%t2, %e02, %inv_sc, %w_base, 0:i64)
wloop(%t3: i64, %e03: i64, %inv: f32, %wb: i64, %wl: i64):
  %we0: i64 = shl.i64 %wl, 3:i64
  %base8: i64 = add.i64 %e03, %we0
  br jloop(%t3, %e03, %inv, %wb, %wl, %base8, 0:i64, 0:i64)
jloop(%t4: i64, %e04: i64, %inv2: f32, %wb2: i64, %wl2: i64, %b8: i64, %j: i64, %packed: i64):
  %ei: i64 = add.i64 %b8, %j
  %boff2: i64 = shl.i64 %ei, 1:i64
  %bp2: ptr = ptradd.ptr %in_buf, %boff2
  %u2: i64 = load16.i64 %bp2
  %fv2: f32 = call bf16_to_f32(%u2)
  %scaled: f32 = mul.f32 %fv2, %inv2
  %rnd: f32 = round.f32 %scaled
  %cl0: f32 = max.f32 %rnd, -8.0:f32
  %cl1: f32 = min.f32 %cl0, 7.0:f32
  %qi: i64 = fptosi.i64 %cl1
  %nib0: i64 = add.i64 %qi, 8:i64
  %nib: i64 = and.i64 %nib0, 15:i64
  %sh: i64 = shl.i64 %j, 2:i64
  %bits: i64 = shl.i64 %nib, %sh
  %packed2: i64 = or.i64 %packed, %bits
  %j2: i64 = add.i64 %j, 1:i64
  %jmore: bool = lt.i64 %j2, 8:i64
  br %jmore, jloop(%t4, %e04, %inv2, %wb2, %wl2, %b8, %j2, %packed2), store_w(%t4, %e04, %inv2, %wb2, %wl2, %packed2)
store_w(%t5: i64, %e05: i64, %inv3: f32, %wb3: i64, %wl3: i64, %word: i64):
  %wi: i64 = add.i64 %wb3, %wl3
  %woff: i64 = shl.i64 %wi, 2:i64
  %wp: ptr = ptradd.ptr %w_buf, %woff
  store32.i64 %wp, %word
  %wl4: i64 = add.i64 %wl3, 1:i64
  %wmore: bool = lt.i64 %wl4, 8:i64
  br %wmore, wloop(%t5, %e05, %inv3, %wb3, %wl4), next_t(%t5)
next_t(%t6: i64):
  %t7: i64 = add.i64 %t6, 1:i64
  %tmore: bool = lt.i64 %t7, %n_tiles
  br %tmore, tloop(%t7), write_q4
write_q4:
  %wr1: i64 = call write_exact(1:i64, %w_buf, %w_bytes)
  %wb1: bool = ne.i64 %wr1, %w_bytes
  br %wb1, err(4:i64), write_s
write_s:
  %wr2: i64 = call write_exact(1:i64, %s_buf, %s_bytes)
  %wbs: bool = ne.i64 %wr2, %s_bytes
  br %wbs, err(5:i64), ok
ok:
  ret 0:i64
err(%c: i64):
  ret %c
}
"""


def convert_hf_safetensors_to_rwtm(
    model_dir: Path,
    out_path: Path,
    *,
    rigc_bin: Path | None = None,
) -> dict[str, Any]:
    """Convert a real HuggingFace Qwen2/Rai BF16 `model.safetensors` checkpoint into `.rwtm` v1.

    Compiles `_RIG_BF16_QUANTIZER_SRC` natively via `rigc` (zero numpy/torch needed!) and
    streams each tensor directly into the 64B-aligned `.rwtm` file on disk.
    """
    t0 = time.perf_counter()
    rb = rigc_bin or default_rigc_bin()
    cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    rope_theta = float(
        (cfg_json.get("rope_parameters") or {}).get("rope_theta")
        or cfg_json.get("rope_theta")
        or 1000000.0
    )
    hidden = int(cfg_json["hidden_size"])
    n_qh = int(cfg_json["num_attention_heads"])
    n_kvh = int(cfg_json["num_key_value_heads"])
    cfg = RwtmConfig(
        vocab_size=int(cfg_json["vocab_size"]),
        hidden_size=hidden,
        inter_size=int(cfg_json["intermediate_size"]),
        n_layers=int(cfg_json["num_hidden_layers"]),
        n_q_heads=n_qh,
        n_kv_heads=n_kvh,
        head_dim=hidden // n_qh,
        tie_word_embeddings=bool(cfg_json.get("tie_word_embeddings", True)),
        has_qkv_bias=True,
        bos_token_id=int(cfg_json.get("bos_token_id") or 0),
        eos_token_id=int(cfg_json.get("eos_token_id") or 1),
        rms_norm_eps=float(cfg_json.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
    )
    layout = compute_rwtm_layout(cfg)
    ll: RwtmLayerLayout = layout["layer_layout"]

    # Index single or sharded safetensors files
    st_files: list[Path] = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    tensor_index: dict[str, tuple[Path, int, int, str, list[int]]] = {}
    for sf in st_files:
        with sf.open("rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
            data_base = 8 + hlen
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                s0, s1 = meta["data_offsets"]
                tensor_index[name] = (sf, data_base + int(s0), int(s1 - s0), str(meta["dtype"]), list(meta["shape"]))

    # Compile native Rig BF16 -> Q4_S64 / F32 quantizer
    with tempfile.TemporaryDirectory(prefix="rig_quant_") as tmp:
        td = Path(tmp)
        qsrc = td / "bf16_quant.rig"
        qsrc.write_text(_RIG_BF16_QUANTIZER_SRC, encoding="utf-8")
        qbin = td / "bf16_quant_bin"
        comp = compile_rig(rb, qsrc, qbin, stack_guard=True, timeout_s=15.0)
        if not comp.ok:
            raise RuntimeError(f"Failed to compile native Rig quantizer: {comp.stderr_raw[:400]}")

        def _read_raw(name: str) -> tuple[bytes, str, list[int]]:
            sf, off, length, dtype, shape = tensor_index[name]
            with sf.open("rb") as fh:
                fh.seek(off)
                return fh.read(length), dtype, shape

        def _convert_1d_f32(name: str, expected_len: int) -> bytes:
            if name not in tensor_index:
                return b"\x00" * (expected_len * 4)
            raw, dtype, _ = _read_raw(name)
            if dtype == "F32":
                return raw
            if dtype != "BF16":
                raise ValueError(f"Unsupported dtype {dtype} for 1D tensor {name}")
            inp = struct.pack("<3q", 0, 1, expected_len) + raw
            proc = subprocess.run([str(qbin)], input=inp, capture_output=True, check=False)
            if proc.returncode != 0 or len(proc.stdout) != expected_len * 4:
                raise RuntimeError(f"Rig quantizer failed on {name}: rc={proc.returncode}")
            return proc.stdout

        def _convert_2d_q4(name: str, rows: int, cols: int) -> tuple[bytes, bytes]:
            raw, dtype, shape = _read_raw(name)
            if shape != [rows, cols]:
                raise ValueError(f"Tensor {name} shape {shape} != expected {[rows, cols]}")
            if dtype != "BF16":
                raise ValueError(f"Unsupported dtype {dtype} for 2D tensor {name} (expected BF16)")
            inp = struct.pack("<3q", 1, rows, cols) + raw
            proc = subprocess.run([str(qbin)], input=inp, capture_output=True, check=False)
            w_len = rows * (cols // 2)
            s_len = rows * (cols // RWT_TILE_SIZE) * 2
            if proc.returncode != 0 or len(proc.stdout) != w_len + s_len:
                raise RuntimeError(f"Rig Q4 quantizer failed on {name}: rc={proc.returncode} got={len(proc.stdout)}")
            return proc.stdout[:w_len], proc.stdout[w_len:]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as out_fh:
            # Pre-allocate exact total_bytes file
            out_fh.truncate(layout["total_bytes"])
            out_fh.seek(0)
            out_fh.write(pack_rwtm_header(cfg, layout))

            def _write_at(off: int, blob: bytes) -> None:
                out_fh.seek(off)
                out_fh.write(blob)

            ew, es = _convert_2d_q4("model.embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)
            _write_at(layout["off_embed_w"], ew)
            _write_at(layout["off_embed_s"], es)

            for li in range(cfg.n_layers):
                base = layout["off_layers"] + li * ll.layer_stride
                pfx = f"model.layers.{li}"
                _write_at(base + ll.rel_in_norm, _convert_1d_f32(f"{pfx}.input_layernorm.weight", cfg.hidden_size))
                qw, qs = _convert_2d_q4(f"{pfx}.self_attn.q_proj.weight", cfg.q_dim, cfg.hidden_size)
                _write_at(base + ll.rel_q_w, qw)
                _write_at(base + ll.rel_q_s, qs)
                _write_at(base + ll.rel_q_b, _convert_1d_f32(f"{pfx}.self_attn.q_proj.bias", cfg.q_dim))
                kw, ks = _convert_2d_q4(f"{pfx}.self_attn.k_proj.weight", cfg.kv_dim, cfg.hidden_size)
                _write_at(base + ll.rel_k_w, kw)
                _write_at(base + ll.rel_k_s, ks)
                _write_at(base + ll.rel_k_b, _convert_1d_f32(f"{pfx}.self_attn.k_proj.bias", cfg.kv_dim))
                vw, vs = _convert_2d_q4(f"{pfx}.self_attn.v_proj.weight", cfg.kv_dim, cfg.hidden_size)
                _write_at(base + ll.rel_v_w, vw)
                _write_at(base + ll.rel_v_s, vs)
                _write_at(base + ll.rel_v_b, _convert_1d_f32(f"{pfx}.self_attn.v_proj.bias", cfg.kv_dim))
                ow, os_ = _convert_2d_q4(f"{pfx}.self_attn.o_proj.weight", cfg.hidden_size, cfg.q_dim)
                _write_at(base + ll.rel_o_w, ow)
                _write_at(base + ll.rel_o_s, os_)
                _write_at(base + ll.rel_post_norm, _convert_1d_f32(f"{pfx}.post_attention_layernorm.weight", cfg.hidden_size))
                gw, gs = _convert_2d_q4(f"{pfx}.mlp.gate_proj.weight", cfg.inter_size, cfg.hidden_size)
                _write_at(base + ll.rel_gate_w, gw)
                _write_at(base + ll.rel_gate_s, gs)
                uw, us = _convert_2d_q4(f"{pfx}.mlp.up_proj.weight", cfg.inter_size, cfg.hidden_size)
                _write_at(base + ll.rel_up_w, uw)
                _write_at(base + ll.rel_up_s, us)
                dw, ds = _convert_2d_q4(f"{pfx}.mlp.down_proj.weight", cfg.hidden_size, cfg.inter_size)
                _write_at(base + ll.rel_down_w, dw)
                _write_at(base + ll.rel_down_s, ds)

            _write_at(layout["off_final_norm"], _convert_1d_f32("model.norm.weight", cfg.hidden_size))
            if not cfg.tie_word_embeddings:
                lw_b, ls_b = _convert_2d_q4("lm_head.weight", cfg.vocab_size, cfg.hidden_size)
                _write_at(layout["off_lm_w"], lw_b)
                _write_at(layout["off_lm_s"], ls_b)

    return {
        "source_dir": str(model_dir),
        "out_path": str(out_path),
        "total_bytes": layout["total_bytes"],
        "total_mib": round(layout["total_bytes"] / (1024**2), 2),
        "n_layers": cfg.n_layers,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
