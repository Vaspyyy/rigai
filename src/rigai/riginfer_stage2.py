"""RigInfer Stage 2: `.rwt` Q4_S64 Subgroup GEMV, FP16 KV-Cache, GQA Tree-Attention & Tree-Speculation.

Extends `RigInfer` Stage 1 (`riginfer_suite.py`) toward a complete Rig-native LLM engine
(`§8.8 RigInfer-JIT` + `.rwt` `Q4_S64` + Branching Tree-N-Gram Speculation) on 100% CPU-verifiable
deterministic infrastructure:
1. 9 Stage-2 functions in `fixtures/riginfer/riginfer_stage2.rig` (2-level DAG):
   - Layer 0: `riginfer_rwt_q4_dequant_row`, `riginfer_rwt_q4_gemv_row`,
     `riginfer_k_rwt_q4_gemv` (GA104 32-lane Vulkan subgroup kernel),
     `riginfer_kv_cache_append_f16`, `riginfer_softmax_inplace_f32`,
     `riginfer_argmax_f32`, `riginfer_tree_verify_accept`.
   - Layer 1: `riginfer_rwt_q4_gemv_mat`, `riginfer_gqa_attn_head_f16`.
2. Mutation-hardened independent unit oracles (flanking poison sentinels, `n<=0`/`n=1`
   boundaries, rectangular shapes, tie-breaks, sparse tree masks, `stage1_check`).
3. Frontier-owned Stage-2 Outer E2E Acceptance Oracle running a full `.rwt` Q4_S64
   GQA decode step (CPU + `cpu_dispatch` GPU kernel parity) + FP16 KV-cache + causal &
   tree-masked GQA attention + argmax + branching tree-speculation verification.
4. `RigTwin` native differential self-oracle (scalar vs AVX2 `f32x8` + `cpu_dispatch`
   subgroup kernel across `K=64..896`) + `rigc --spirv` / `spirv-val --target-env vulkan1.2`.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin, run_sandboxed_binary
from rigai.oracles import OracleResult, _WRITE_BUF_BLOCKS
from rigai.oracles_v2 import _run_raw_bytes_driver
from rigai.oracles_v3 import _close_float, _fmt_f32, register_oracle_v3
from rigai.rig_source import replace_function_body
from rigai.riginfer_suite import RigInferNodeSpec
from rigai.rwt_format import (
    RwtQ4Matrix,
    dequant_q4_s64_row,
    f16_bits_to_f32,
    f32_to_f16_bits,
    pack_q4_s64,
    quantize_f32_to_f16,
    rwt_q4_gemv_mat_ref,
    rwt_q4_gemv_row_ref,
)

RIGINFER_STAGE2_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "riginfer" / "riginfer_stage2.rig"
)

_SENTINEL_F32 = -777.25
_SENTINEL_F16_BITS = f32_to_f16_bits(-777.5)
_SENTINEL_I64 = -918273645
_POISON_F32 = (37.5, -41.25, 29.75, -19.5, 53.25, -23.75, 17.5, -31.25)
_FLANK = 8


def _ok_oracle(check_name: str, elapsed_ms: float, n_cases: int) -> OracleResult:
    return OracleResult(
        check_name=check_name,
        passed=True,
        elapsed_ms=elapsed_ms,
        cases_checked=n_cases,
        total_cases=n_cases,
        summary=f"{check_name}: {n_cases}/{n_cases} passed",
    )


def _fail_oracle(
    check_name: str,
    elapsed_ms: float,
    total_cases: int,
    failing_input: dict[str, Any],
    expected: Any,
    actual: Any,
) -> OracleResult:
    return OracleResult(
        check_name=check_name,
        passed=False,
        elapsed_ms=elapsed_ms,
        cases_checked=total_cases,
        total_cases=total_cases,
        summary=f"{check_name}: mismatch at {failing_input} (expected {expected}, got {actual})",
        failure_kind="oracle_mismatch",
        failing_input=failing_input,
        expected=expected,
        actual=actual,
    )


def _make_seeded_matrix(rows: int, cols: int, seed: int) -> list[list[float]]:
    out: list[list[float]] = []
    state = seed & 0xFFFFFFFF
    for _ in range(rows):
        row: list[float] = []
        for _ in range(cols):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            val = ((state >> 16) / 32768.0) - 1.0
            row.append(round(val * 1.75, 4))
        out.append(row)
    return out


def _make_seeded_vec(n: int, seed: int, scale: float = 1.25) -> list[float]:
    out: list[float] = []
    state = seed & 0xFFFFFFFF
    for _ in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        val = ((state >> 16) / 32768.0) - 1.0
        out.append(round(val * scale, 4))
    return out


def _u32_to_rig_i32_lit(u: int) -> str:
    u &= 0xFFFFFFFF
    return f"{u}:i32"


def _store_u16_list(ptr_var: str, vals: list[int], prefix: str, byte_off0: int = 0) -> list[str]:
    lines: list[str] = []
    for idx, u16 in enumerate(vals):
        off = byte_off0 + idx * 2
        lines.append(f"  %{prefix}p_{idx}: ptr = ptradd.ptr {ptr_var}, {off}:i64")
        lines.append(f"  store16.i64 %{prefix}p_{idx}, {u16 & 0xFFFF}:i64")
    return lines


def _store_f32_list(ptr_var: str, vals: list[float], prefix: str, byte_off0: int = 0) -> list[str]:
    lines: list[str] = []
    for idx, v in enumerate(vals):
        off = byte_off0 + idx * 4
        lines.append(f"  %{prefix}p_{idx}: ptr = ptradd.ptr {ptr_var}, {off}:i64")
        lines.append(f"  store.f32 %{prefix}p_{idx}, {_fmt_f32(v)}:f32")
    return lines


def _store_i64_list(ptr_var: str, vals: list[int], prefix: str, byte_off0: int = 0) -> list[str]:
    lines: list[str] = []
    for idx, v in enumerate(vals):
        off = byte_off0 + idx * 8
        lines.append(f"  %{prefix}p_{idx}: ptr = ptradd.ptr {ptr_var}, {off}:i64")
        lines.append(f"  store.i64 %{prefix}p_{idx}, {int(v)}:i64")
    return lines


def _softmax_ref(xs: list[float]) -> list[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(v - m) for v in xs]
    s = sum(exps)
    return [e / s for e in exps]


def _tree_verify_ref(parents: list[int], draft: list[int], target: list[int]) -> list[int]:
    n = len(parents)
    if n <= 0:
        return []
    out: list[int] = []
    cur = 0
    while True:
        want = target[cur]
        out.append(want)
        nxt = -1
        for j in range(cur + 1, n):
            if parents[j] == cur and draft[j] == want:
                nxt = j
                break
        if nxt < 0:
            break
        cur = nxt
    return out


# ---------------------------------------------------------------------------
# 1. Hardened Unit Oracles for All 9 Stage-2 Functions
# ---------------------------------------------------------------------------

def _make_rwt_dequant_oracle() -> Any:
    mat1 = pack_q4_s64("t1", _make_seeded_matrix(1, 64, seed=101))
    mat2 = pack_q4_s64("t2", _make_seeded_matrix(1, 128, seed=202))
    cases = [
        {"mat": mat1, "k": 64},
        {"mat": mat2, "k": 128},
        {"mat": mat1, "k": 0},
        {"mat": mat1, "k": -64},
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_slots = sum(tc["mat"].cols + _FLANK for tc in subset)
        out_bytes = out_slots * 4
        data_decls: list[str] = []
        body: list[str] = [f"  %out: ptr = alloca {out_bytes}:i64"]
        slot_cursor = 0
        expected_all: list[tuple[int, float]] = []

        for ci, tc in enumerate(subset):
            mat: RwtQ4Matrix = tc["mat"]
            k = tc["k"]
            n_buf = mat.cols + _FLANK
            # Flanked w_q4 and scales_f16 via data tables (poison before & after)
            w_lits = [0xDEADBEEF] * 4 + list(mat.w_q4_words) + [0xCAFEBABE] * 4
            data_decls.append(
                f"data W_{ci}: i32 [ " + ", ".join(_u32_to_rig_i32_lit(u) for u in w_lits) + " ]"
            )
            s_buf_bytes = (mat.n_tiles_per_row + 4) * 2
            body.append(f"  %wraw_{ci}: ptr = data W_{ci}")
            body.append(f"  %wp_{ci}: ptr = ptradd.ptr %wraw_{ci}, 16:i64")
            body.append(f"  %sraw_{ci}: ptr = alloca {s_buf_bytes}:i64")
            body.extend(_store_u16_list(f"%sraw_{ci}", [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS] + list(mat.scales_f16_bits) + [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS], f"s{ci}_"))
            body.append(f"  %sp_{ci}: ptr = ptradd.ptr %sraw_{ci}, 4:i64")
            body.append(f"  %dp_{ci}: ptr = ptradd.ptr %out, {slot_cursor * 4}:i64")
            body.extend(_store_f32_list(f"%dp_{ci}", [_SENTINEL_F32] * n_buf, f"d{ci}_"))
            body.append(f"  call riginfer_rwt_q4_dequant_row(%dp_{ci}, %wp_{ci}, %sp_{ci}, {k}:i64)")

            exp_row = dequant_q4_s64_row(mat, 0) if k > 0 else [_SENTINEL_F32] * mat.cols
            exp_full = exp_row + [_SENTINEL_F32] * _FLANK
            for j, ev in enumerate(exp_full):
                expected_all.append((slot_cursor + j, ev))
            slot_cursor += n_buf

        driver = f"""import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{out_slots}f", raw)
        for idx, ev in expected_all:
            if not _close_float(vals[idx], ev, 1e-4):
                return _fail_oracle(check_name, elapsed, len(subset), {"slot": idx}, f"{ev:.6g}", f"{vals[idx]:.6g}")
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-rwt-q4-dequant-row", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset([cases[0]], "riginfer-rwt-q4-dequant-row:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_rwt_gemv_row_oracle() -> Any:
    mat1 = pack_q4_s64("r1", _make_seeded_matrix(1, 64, seed=303))
    x1 = _make_seeded_vec(64, seed=304)
    mat2 = pack_q4_s64("r2", _make_seeded_matrix(1, 128, seed=305))
    x2 = _make_seeded_vec(128, seed=306)
    cases = [
        {"mat": mat1, "x": x1, "k": 64},
        {"mat": mat2, "x": x2, "k": 128},
        {"mat": mat1, "x": x1, "k": 0},
        {"mat": mat1, "x": x1, "k": -64},
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_bytes = len(subset) * 4
        data_decls: list[str] = []
        body: list[str] = [f"  %out: ptr = alloca {out_bytes}:i64"]
        expected: list[float] = []

        for ci, tc in enumerate(subset):
            mat: RwtQ4Matrix = tc["mat"]
            x: list[float] = tc["x"]
            k = tc["k"]
            w_lits = [0xDEADBEEF] * 4 + list(mat.w_q4_words) + [0xCAFEBABE] * 4
            x_lits = list(_POISON_F32) + x + list(_POISON_F32)
            data_decls.append(f"data W_{ci}: i32 [ " + ", ".join(_u32_to_rig_i32_lit(u) for u in w_lits) + " ]")
            data_decls.append(f"data X_{ci}: f32 [ " + ", ".join(_fmt_f32(v) for v in x_lits) + " ]")
            s_buf_bytes = (mat.n_tiles_per_row + 4) * 2
            body.append(f"  %wraw_{ci}: ptr = data W_{ci}")
            body.append(f"  %wp_{ci}: ptr = ptradd.ptr %wraw_{ci}, 16:i64")
            body.append(f"  %xraw_{ci}: ptr = data X_{ci}")
            body.append(f"  %xp_{ci}: ptr = ptradd.ptr %xraw_{ci}, {_FLANK * 4}:i64")
            body.append(f"  %sraw_{ci}: ptr = alloca {s_buf_bytes}:i64")
            body.extend(_store_u16_list(f"%sraw_{ci}", [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS] + list(mat.scales_f16_bits) + [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS], f"s{ci}_"))
            body.append(f"  %sp_{ci}: ptr = ptradd.ptr %sraw_{ci}, 4:i64")
            body.append(f"  %res_{ci}: f32 = call riginfer_rwt_q4_gemv_row(%wp_{ci}, %sp_{ci}, %xp_{ci}, {k}:i64)")
            body.append(f"  %op_{ci}: ptr = ptradd.ptr %out, {ci * 4}:i64")
            body.append(f"  store.f32 %op_{ci}, %res_{ci}")
            expected.append(rwt_q4_gemv_row_ref(mat, 0, x) if k > 0 else 0.0)

        driver = f"""import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{len(subset)}f", raw)
        for ci, (got, exp) in enumerate(zip(vals, expected)):
            if not _close_float(got, exp, 1e-3):
                return _fail_oracle(check_name, elapsed, len(subset), {"case": ci, "k": subset[ci]["k"]}, f"{exp:.6g}", f"{got:.6g}")
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-rwt-q4-gemv-row", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset([cases[0]], "riginfer-rwt-q4-gemv-row:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_k_rwt_q4_gemv_oracle() -> Any:
    # Rectangular 6x320 (2 workgroups of 4 subgroups -> partial wg 6/8 + multi-iter loop n_words=40 > 32!)
    # Plus 1x64 single-row boundary, 0/negative rows & k guards (hardened via RigMutant)
    mat1 = pack_q4_s64("kg1", _make_seeded_matrix(6, 320, seed=401))
    x1 = _make_seeded_vec(320, seed=402)
    mat2 = pack_q4_s64("kg2", _make_seeded_matrix(1, 64, seed=403))
    x2 = _make_seeded_vec(64, seed=404)
    cases = [
        {"mat": mat1, "x": x1, "rows": 6, "k": 320, "gx": 2},
        {"mat": mat2, "x": x2, "rows": 1, "k": 64, "gx": 1},
        {"mat": mat2, "x": x2, "rows": 0, "k": 64, "gx": 1},
        {"mat": mat2, "x": x2, "rows": -1, "k": 64, "gx": 1},
        {"mat": mat2, "x": x2, "rows": 1, "k": 0, "gx": 1},
        {"mat": mat2, "x": x2, "rows": 1, "k": -64, "gx": 1},
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_slots = sum(tc["mat"].rows + _FLANK for tc in subset)
        out_bytes = out_slots * 4
        data_decls: list[str] = []
        body: list[str] = [
            f"  %out: ptr = alloca {out_bytes}:i64",
            "  %pc: ptr = alloca 128:i64",
        ]
        slot_cursor = 0
        expected_all: list[tuple[int, float]] = []

        for ci, tc in enumerate(subset):
            mat: RwtQ4Matrix = tc["mat"]
            x: list[float] = tc["x"]
            rows = tc["rows"]
            k = tc["k"]
            gx = tc["gx"]
            n_buf = mat.rows + _FLANK
            data_decls.append(f"data KW_{ci}: i32 [ " + ", ".join(_u32_to_rig_i32_lit(u) for u in mat.w_q4_words) + " ]")
            data_decls.append(f"data KX_{ci}: f32 [ " + ", ".join(_fmt_f32(v) for v in (list(_POISON_F32) + x + list(_POISON_F32))) + " ]")
            s_buf_bytes = (len(mat.scales_f16_bits) + 4) * 2
            body.append(f"  %kw_{ci}: ptr = data KW_{ci}")
            body.append(f"  %kxraw_{ci}: ptr = data KX_{ci}")
            body.append(f"  %kx_{ci}: ptr = ptradd.ptr %kxraw_{ci}, {_FLANK * 4}:i64")
            body.append(f"  %ksraw_{ci}: ptr = alloca {s_buf_bytes}:i64")
            body.extend(_store_u16_list(f"%ksraw_{ci}", [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS] + list(mat.scales_f16_bits) + [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS], f"ks{ci}_"))
            body.append(f"  %ks_{ci}: ptr = ptradd.ptr %ksraw_{ci}, 4:i64")
            body.append(f"  %ko_{ci}: ptr = ptradd.ptr %out, {slot_cursor * 4}:i64")
            body.extend(_store_f32_list(f"%ko_{ci}", [_SENTINEL_F32] * n_buf, f"ko{ci}_"))
            body.append(f"  %p0_{ci}: ptr = ptradd.ptr %pc, 0:i64")
            body.append(f"  store.ptr %p0_{ci}, %ko_{ci}")
            body.append(f"  %p1_{ci}: ptr = ptradd.ptr %pc, 8:i64")
            body.append(f"  store.ptr %p1_{ci}, %kw_{ci}")
            body.append(f"  %p2_{ci}: ptr = ptradd.ptr %pc, 16:i64")
            body.append(f"  store.ptr %p2_{ci}, %ks_{ci}")
            body.append(f"  %p3_{ci}: ptr = ptradd.ptr %pc, 24:i64")
            body.append(f"  store.ptr %p3_{ci}, %kx_{ci}")
            body.append(f"  %p4_{ci}: ptr = ptradd.ptr %pc, 32:i64")
            body.append(f"  store.i64 %p4_{ci}, {rows}:i64")
            body.append(f"  %p5_{ci}: ptr = ptradd.ptr %pc, 40:i64")
            body.append(f"  store.i64 %p5_{ci}, {k}:i64")
            body.append(f"  %rc_{ci}: i64 = cpu_dispatch riginfer_k_rwt_q4_gemv, %pc, {gx}:i64, 1:i64, 1:i64")

            exp_rows = rwt_q4_gemv_mat_ref(mat, x) if (rows > 0 and k > 0) else [_SENTINEL_F32] * mat.rows
            exp_full = exp_rows + [_SENTINEL_F32] * _FLANK
            for j, ev in enumerate(exp_full):
                expected_all.append((slot_cursor + j, ev))
            slot_cursor += n_buf

        driver = f"""import "std/kcpu.rig"
import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{out_slots}f", raw)
        for idx, ev in expected_all:
            if not _close_float(vals[idx], ev, 1e-3):
                return _fail_oracle(check_name, elapsed, len(subset), {"slot": idx}, f"{ev:.6g}", f"{vals[idx]:.6g}")
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-k-rwt-q4-gemv", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset([cases[0]], "riginfer-k-rwt-q4-gemv:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_kv_cache_append_f16_oracle() -> Any:
    # Cache shape: [max_pos=3][n_heads=2][head_dim=4] = 24 f16 slots + 4 trailing sentinels = 28 u16
    max_pos, n_heads, head_dim = 3, 2, 4
    total_slots = max_pos * n_heads * head_dim + 4
    ops = [
        {"pos": 0, "head": 0, "vec": [1.5, -0.25, 3.0, 0.125]},
        {"pos": 1, "head": 1, "vec": [-2.5, 4.0, -0.5, 0.75]},
        {"pos": 2, "head": 0, "vec": [0.0, 6.25, -1.75, 2.5]},
        # Invalid boundary calls (must be strict no-ops!)
        {"pos": -1, "head": 0, "vec": [9.0, 9.0, 9.0, 9.0]},
        {"pos": 0, "head": -1, "vec": [9.0, 9.0, 9.0, 9.0]},
        {"pos": 0, "head": 2, "vec": [9.0, 9.0, 9.0, 9.0]},
        {"pos": 0, "head": 0, "head_dim_override": 0, "vec": [9.0, 9.0, 9.0, 9.0]},
    ]
    # Also test head_dim=1 boundary in a separate small buffer
    exp_u16 = [_SENTINEL_F16_BITS] * total_slots
    for op in ops:
        hd = op.get("head_dim_override", head_dim)
        if op["pos"] >= 0 and 0 <= op["head"] < n_heads and hd > 0:
            base = (op["pos"] * n_heads + op["head"]) * head_dim
            for i in range(hd):
                exp_u16[base + i] = f32_to_f16_bits(op["vec"][i])

    def _run_subset(subset_ops: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_bytes = (total_slots + 2) * 2  # +2 for single-dim=1 check + sentinel
        body: list[str] = [
            f"  %cache: ptr = alloca {out_bytes}:i64",
            f"  %vbuf: ptr = alloca {(head_dim + 2 * _FLANK) * 4}:i64",
        ]
        body.extend(_store_u16_list("%cache", [_SENTINEL_F16_BITS] * (total_slots + 2), "init_"))
        body.extend(_store_f32_list("%vbuf", list(_POISON_F32), "phead_"))
        body.extend(_store_f32_list("%vbuf", list(_POISON_F32), "ptail_", byte_off0=(_FLANK + head_dim) * 4))
        body.append(f"  %vp: ptr = ptradd.ptr %vbuf, {_FLANK * 4}:i64")

        exp_cur = [_SENTINEL_F16_BITS] * (total_slots + 2)
        for oi, op in enumerate(subset_ops):
            hd = op.get("head_dim_override", head_dim)
            body.extend(_store_f32_list("%vp", op["vec"], f"v{oi}_"))
            body.append(
                f"  call riginfer_kv_cache_append_f16(%cache, %vp, {op['pos']}:i64, {op['head']}:i64, {n_heads}:i64, {hd}:i64)"
            )
            if op["pos"] >= 0 and 0 <= op["head"] < n_heads and hd > 0:
                base = (op["pos"] * n_heads + op["head"]) * head_dim
                for i in range(hd):
                    exp_cur[base + i] = f32_to_f16_bits(op["vec"][i])

        # Single-element head_dim=1 check at slot total_slots
        body.append(f"  %c1: ptr = ptradd.ptr %cache, {total_slots * 2}:i64")
        body.append("  store.f32 %vp, -3.5:f32")
        body.append("  call riginfer_kv_cache_append_f16(%c1, %vp, 0:i64, 0:i64, 1:i64, 1:i64)")
        exp_cur[total_slots] = f32_to_f16_bits(-3.5)

        driver = f"""import "{fname}"

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%cache")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{total_slots + 2}H", raw)
        for idx, (got_u16, exp_bits) in enumerate(zip(vals, exp_cur)):
            if got_u16 != exp_bits:
                return _fail_oracle(
                    check_name,
                    elapsed,
                    len(subset_ops) + 1,
                    {"slot": idx},
                    f"0x{exp_bits:04x} ({f16_bits_to_f32(exp_bits):.6g})",
                    f"0x{got_u16:04x} ({f16_bits_to_f32(got_u16):.6g})",
                )
        return _ok_oracle(check_name, elapsed, len(subset_ops) + 1)

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(ops, "riginfer-kv-cache-append-f16", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset(ops[:2], "riginfer-kv-cache-append-f16:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_softmax_oracle() -> Any:
    cases = [
        {"x": [1.0, 2.0, 3.0, 0.5], "n": 4},
        # Isolated odd-index +150 spike kills max_loop stride 4->8 (exp(150-37.5)=inf -> NaN!)
        {"x": [-150.0, 150.0, -150.0, -150.0], "n": 4},
        {"x": [-150.0, -149.0, -148.0, -147.0, 150.0], "n": 5},
        # Deep negative inputs kill max_loop off-by-one over-read into +37.5 poison (exp(-186)=0 -> 0/0=NaN!)
        {"x": [-150.0, -152.0, -149.0], "n": 3},
        {"x": [4.25], "n": 1},
        # Non-1.0 sentinel inputs catch dropped n<=0 guards
        {"x": [5.5, -2.25], "n": 0},
        {"x": [5.5, -2.25], "n": -1},
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_slots = sum(len(tc["x"]) + 2 * _FLANK for tc in subset)
        out_bytes = out_slots * 4
        body: list[str] = [f"  %out: ptr = alloca {out_bytes}:i64"]
        cursor = 0
        expected: list[tuple[int, float]] = []

        for ci, tc in enumerate(subset):
            x = tc["x"]
            n = tc["n"]
            full_in = list(_POISON_F32) + x + list(_POISON_F32)
            body.append(f"  %base_{ci}: ptr = ptradd.ptr %out, {cursor * 4}:i64")
            body.extend(_store_f32_list(f"%base_{ci}", full_in, f"s{ci}_"))
            body.append(f"  %xp_{ci}: ptr = ptradd.ptr %base_{ci}, {_FLANK * 4}:i64")
            body.append(f"  call riginfer_softmax_inplace_f32(%xp_{ci}, {n}:i64)")
            exp_mid = _softmax_ref(x) if n > 0 else list(x)
            exp_full = list(_POISON_F32) + exp_mid + list(_POISON_F32)
            for j, ev in enumerate(exp_full):
                expected.append((cursor + j, ev))
            cursor += len(full_in)

        driver = f"""import "{fname}"

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{out_slots}f", raw)
        for idx, ev in expected:
            if not _close_float(vals[idx], ev, 1e-4):
                return _fail_oracle(check_name, elapsed, len(subset), {"slot": idx}, f"{ev:.6g}", f"{vals[idx]:.6g}")
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-softmax-inplace-f32", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset(cases[:2], "riginfer-softmax-inplace-f32:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_argmax_oracle() -> Any:
    cases = [
        {"x": [-3.0, 2.5, 7.25, 1.0, 7.25], "n": 5, "exp": 2},       # tie picks lowest index
        {"x": [-10.0, -5.0, -2.5, -8.0], "n": 4, "exp": 2},          # all negative!
        {"x": [4.5, -1.0, 0.0], "n": 3, "exp": 0},                   # max at index 0
        {"x": [1.0, 2.0, 3.0, 9.5], "n": 4, "exp": 3},               # max at last index
        {"x": [-99.0], "n": 1, "exp": 0},                            # n=1
        {"x": [1.0, 2.0], "n": 0, "exp": -1},                        # n=0
        {"x": [1.0, 2.0], "n": -3, "exp": -1},                       # n<0
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_bytes = len(subset) * 8
        data_decls: list[str] = []
        body: list[str] = [f"  %out: ptr = alloca {out_bytes}:i64"]
        # Huge positive poison flanks catch any under-read/over-read immediately!
        poison_hi = [9999.0] * _FLANK
        for ci, tc in enumerate(subset):
            full = poison_hi + tc["x"] + poison_hi
            data_decls.append(f"data A_{ci}: f32 [ " + ", ".join(_fmt_f32(v) for v in full) + " ]")
            body.append(f"  %araw_{ci}: ptr = data A_{ci}")
            body.append(f"  %ap_{ci}: ptr = ptradd.ptr %araw_{ci}, {_FLANK * 4}:i64")
            body.append(f"  %r_{ci}: i64 = call riginfer_argmax_f32(%ap_{ci}, {tc['n']}:i64)")
            body.append(f"  %op_{ci}: ptr = ptradd.ptr %out, {ci * 8}:i64")
            body.append(f"  store.i64 %op_{ci}, %r_{ci}")

        driver = f"""import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{len(subset)}q", raw)
        for ci, (got, tc) in enumerate(zip(vals, subset)):
            if got != tc["exp"]:
                return _fail_oracle(
                    check_name,
                    elapsed,
                    len(subset),
                    {"case": ci, "x": tc["x"], "n": tc["n"]},
                    str(tc["exp"]),
                    str(got),
                )
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-argmax-f32", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset(cases[:2], "riginfer-argmax-f32:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_tree_verify_oracle() -> Any:
    cases = [
        # Branching 6-node tree: root(0)->[1(tok=10), 2(tok=20)]; 2->[3(tok=30), 4(tok=40)]; 4->[5(tok=50)]
        # target_argmax: at 0->20 (matches 2), at 2->40 (matches 4), at 4->50 (matches 5), at 5->99 (bonus!)
        {
            "parents": [-1, 0, 0, 2, 2, 4],
            "draft": [0, 10, 20, 30, 40, 50],
            "target": [20, 99, 40, 88, 50, 99],
            "n": 6,
        },
        # Immediate mismatch at root: only bonus token emitted
        {
            "parents": [-1, 0, 1],
            "draft": [0, 7, 8],
            "target": [42, 8, 9],
            "n": 3,
        },
        # Root only (n=1): emits target[0]
        {
            "parents": [-1],
            "draft": [0],
            "target": [77],
            "n": 1,
        },
        # Empty / negative n
        {"parents": [-1], "draft": [0], "target": [11], "n": 0},
        {"parents": [-1], "draft": [0], "target": [11], "n": -2},
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        # Per case output: [count, out_tokens[0..7]] = 9 i64 slots
        stride = 9
        out_slots = len(subset) * stride
        out_bytes = out_slots * 8
        data_decls: list[str] = []
        body: list[str] = [f"  %out: ptr = alloca {out_bytes}:i64"]
        expected: list[tuple[int, int]] = []

        for ci, tc in enumerate(subset):
            n = tc["n"]
            p_full = [999] * 4 + tc["parents"] + [999] * 4
            d_full = [999] * 4 + tc["draft"] + [999] * 4
            t_full = [999] * 4 + tc["target"] + [999] * 4
            data_decls.append(f"data TP_{ci}: i64 [ " + ", ".join(str(v) for v in p_full) + " ]")
            data_decls.append(f"data TD_{ci}: i64 [ " + ", ".join(str(v) for v in d_full) + " ]")
            data_decls.append(f"data TT_{ci}: i64 [ " + ", ".join(str(v) for v in t_full) + " ]")
            base_slot = ci * stride
            body.append(f"  %slot_{ci}: ptr = ptradd.ptr %out, {base_slot * 8}:i64")
            body.extend(_store_i64_list(f"%slot_{ci}", [_SENTINEL_I64] * stride, f"ti{ci}_"))
            body.append(f"  %ot_{ci}: ptr = ptradd.ptr %slot_{ci}, 8:i64")
            body.append(f"  %p0_{ci}: ptr = data TP_{ci}")
            body.append(f"  %pp_{ci}: ptr = ptradd.ptr %p0_{ci}, 32:i64")
            body.append(f"  %d0_{ci}: ptr = data TD_{ci}")
            body.append(f"  %dp_{ci}: ptr = ptradd.ptr %d0_{ci}, 32:i64")
            body.append(f"  %t0_{ci}: ptr = data TT_{ci}")
            body.append(f"  %tp_{ci}: ptr = ptradd.ptr %t0_{ci}, 32:i64")
            body.append(
                f"  %cnt_{ci}: i64 = call riginfer_tree_verify_accept(%ot_{ci}, %pp_{ci}, %dp_{ci}, %tp_{ci}, {n}:i64)"
            )
            body.append(f"  store.i64 %slot_{ci}, %cnt_{ci}")

            exp_toks = _tree_verify_ref(tc["parents"], tc["draft"], tc["target"]) if n > 0 else []
            expected.append((base_slot, len(exp_toks)))
            for j in range(stride - 1):
                ev = exp_toks[j] if j < len(exp_toks) else _SENTINEL_I64
                expected.append((base_slot + 1 + j, ev))

        driver = f"""import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{out_slots}q", raw)
        for idx, ev in expected:
            if vals[idx] != ev:
                return _fail_oracle(check_name, elapsed, len(subset), {"slot": idx}, str(ev), str(vals[idx]))
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-tree-verify-accept", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset([cases[0]], "riginfer-tree-verify-accept:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_rwt_gemv_mat_oracle() -> Any:
    # Rectangular 5x128 (kills rows<->k swaps!) + 1x64 + 0/negative rows & k guards
    mat1 = pack_q4_s64("m1", _make_seeded_matrix(5, 128, seed=501))
    x1 = _make_seeded_vec(128, seed=502)
    mat2 = pack_q4_s64("m2", _make_seeded_matrix(1, 64, seed=503))
    x2 = _make_seeded_vec(64, seed=504)
    cases = [
        {"mat": mat1, "x": x1, "rows": 5, "k": 128},
        {"mat": mat2, "x": x2, "rows": 1, "k": 64},
        {"mat": mat2, "x": x2, "rows": 0, "k": 64},
        {"mat": mat2, "x": x2, "rows": -1, "k": 64},
        {"mat": mat2, "x": x2, "rows": 1, "k": 0},
        {"mat": mat2, "x": x2, "rows": 1, "k": -64},
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_slots = sum(tc["mat"].rows + _FLANK for tc in subset)
        out_bytes = out_slots * 4
        data_decls: list[str] = []
        body: list[str] = [f"  %out: ptr = alloca {out_bytes}:i64"]
        cursor = 0
        expected: list[tuple[int, float]] = []

        for ci, tc in enumerate(subset):
            mat: RwtQ4Matrix = tc["mat"]
            x = tc["x"]
            rows = tc["rows"]
            k = tc["k"]
            n_buf = mat.rows + _FLANK
            data_decls.append(f"data MW_{ci}: i32 [ " + ", ".join(_u32_to_rig_i32_lit(u) for u in mat.w_q4_words) + " ]")
            data_decls.append(f"data MX_{ci}: f32 [ " + ", ".join(_fmt_f32(v) for v in (list(_POISON_F32) + x + list(_POISON_F32))) + " ]")
            s_buf_bytes = (len(mat.scales_f16_bits) + 4) * 2
            body.append(f"  %mw_{ci}: ptr = data MW_{ci}")
            body.append(f"  %mxraw_{ci}: ptr = data MX_{ci}")
            body.append(f"  %mx_{ci}: ptr = ptradd.ptr %mxraw_{ci}, {_FLANK * 4}:i64")
            body.append(f"  %msraw_{ci}: ptr = alloca {s_buf_bytes}:i64")
            body.extend(_store_u16_list(f"%msraw_{ci}", [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS] + list(mat.scales_f16_bits) + [_SENTINEL_F16_BITS, _SENTINEL_F16_BITS], f"ms{ci}_"))
            body.append(f"  %ms_{ci}: ptr = ptradd.ptr %msraw_{ci}, 4:i64")
            body.append(f"  %mo_{ci}: ptr = ptradd.ptr %out, {cursor * 4}:i64")
            body.extend(_store_f32_list(f"%mo_{ci}", [_SENTINEL_F32] * n_buf, f"mo{ci}_"))
            body.append(f"  call riginfer_rwt_q4_gemv_mat(%mo_{ci}, %mw_{ci}, %ms_{ci}, %mx_{ci}, {rows}:i64, {k}:i64)")

            exp_rows = rwt_q4_gemv_mat_ref(mat, x) if (rows > 0 and k > 0) else [_SENTINEL_F32] * mat.rows
            exp_full = exp_rows + [_SENTINEL_F32] * _FLANK
            for j, ev in enumerate(exp_full):
                expected.append((cursor + j, ev))
            cursor += n_buf

        driver = f"""import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{out_slots}f", raw)
        for idx, ev in expected:
            if not _close_float(vals[idx], ev, 1e-3):
                return _fail_oracle(check_name, elapsed, len(subset), {"slot": idx}, f"{ev:.6g}", f"{vals[idx]:.6g}")
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-rwt-q4-gemv-mat", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset([cases[0]], "riginfer-rwt-q4-gemv-mat:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _gqa_head_ref(
    q: list[float],
    k_cache_f16: list[int],
    v_cache_f16: list[int],
    seq_len: int,
    kv_head: int,
    n_kv_heads: int,
    head_dim: int,
    inv_sqrt_d: float,
    mask: list[int] | None,
) -> list[float]:
    if seq_len <= 0 or head_dim <= 0 or kv_head < 0 or kv_head >= n_kv_heads:
        return [_SENTINEL_F32] * max(0, head_dim)
    scores: list[float] = []
    for t in range(seq_len):
        if mask is not None and mask[t] == 0:
            scores.append(-1.0e9)
        else:
            base = (t * n_kv_heads + kv_head) * head_dim
            dot = 0.0
            for d in range(head_dim):
                kv = f16_bits_to_f32(k_cache_f16[base + d])
                dot += q[d] * kv
            scores.append(dot * inv_sqrt_d)
    probs = _softmax_ref(scores)
    out = [0.0] * head_dim
    for t in range(seq_len):
        w = probs[t]
        base = (t * n_kv_heads + kv_head) * head_dim
        for d in range(head_dim):
            vv = f16_bits_to_f32(v_cache_f16[base + d])
            out[d] += w * vv
    return out


def _make_gqa_attn_oracle() -> Any:
    # seq_len=4, n_kv_heads=2, head_dim=4 -> test unmasked head 0, tree-masked head 1, seq=1, seq=0
    seq_len, n_kv_heads, head_dim = 4, 2, 4
    k_raw = _make_seeded_vec(seq_len * n_kv_heads * head_dim, seed=601)
    v_raw = _make_seeded_vec(seq_len * n_kv_heads * head_dim, seed=602)
    k_u16 = [f32_to_f16_bits(v) for v in k_raw]
    v_u16 = [f32_to_f16_bits(v) for v in v_raw]
    q0 = _make_seeded_vec(head_dim, seed=603)
    q1 = _make_seeded_vec(head_dim, seed=604)
    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
    cases = [
        {"q": q0, "seq": 4, "kv_head": 0, "mask": None},
        {"q": q1, "seq": 4, "kv_head": 1, "mask": [1, 0, 1, 0]},  # sparse tree-attention mask!
        {"q": q0, "seq": 1, "kv_head": 1, "mask": None},          # seq=1 boundary
        {"q": q0, "seq": 0, "kv_head": 0, "mask": None},          # seq=0 no-op
    ]

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        out_slots = len(subset) * (head_dim + _FLANK)
        out_bytes = out_slots * 4
        data_decls: list[str] = []
        body: list[str] = [
            f"  %out: ptr = alloca {out_bytes}:i64",
            f"  %kc: ptr = alloca {len(k_u16) * 2}:i64",
            f"  %vc: ptr = alloca {len(v_u16) * 2}:i64",
            "  %meta: ptr = alloca 40:i64",
            "  %scr: ptr = alloca 128:i64",
        ]
        body.extend(_store_u16_list("%kc", k_u16, "kc_"))
        body.extend(_store_u16_list("%vc", v_u16, "vc_"))

        cursor = 0
        expected: list[tuple[int, float]] = []
        for ci, tc in enumerate(subset):
            q_full = list(_POISON_F32) + tc["q"] + list(_POISON_F32)
            data_decls.append(f"data GQ_{ci}: f32 [ " + ", ".join(_fmt_f32(v) for v in q_full) + " ]")
            body.append(f"  %qraw_{ci}: ptr = data GQ_{ci}")
            body.append(f"  %qp_{ci}: ptr = ptradd.ptr %qraw_{ci}, {_FLANK * 4}:i64")
            body.append(f"  %op_{ci}: ptr = ptradd.ptr %out, {cursor * 4}:i64")
            body.extend(_store_f32_list(f"%op_{ci}", [_SENTINEL_F32] * (head_dim + _FLANK), f"go{ci}_"))

            if tc["mask"] is not None:
                data_decls.append(f"data GM_{ci}: i64 [ " + ", ".join(str(m) for m in tc["mask"]) + " ]")
                body.append(f"  %mp_{ci}: ptr = data GM_{ci}")
                body.append(f"  %mptr_{ci}: i64 = ptrtoint.i64 %mp_{ci}")
            else:
                body.append(f"  %mptr_{ci}: i64 = add.i64 0:i64, 0:i64")

            body.append("  %m0: ptr = ptradd.ptr %meta, 0:i64") if ci == 0 else None
            body.append(f"  %m0_{ci}: ptr = ptradd.ptr %meta, 0:i64")
            body.append(f"  store.i64 %m0_{ci}, {tc['seq']}:i64")
            body.append(f"  %m1_{ci}: ptr = ptradd.ptr %meta, 8:i64")
            body.append(f"  store.i64 %m1_{ci}, {tc['kv_head']}:i64")
            body.append(f"  %m2_{ci}: ptr = ptradd.ptr %meta, 16:i64")
            body.append(f"  store.i64 %m2_{ci}, {n_kv_heads}:i64")
            body.append(f"  %m3_{ci}: ptr = ptradd.ptr %meta, 24:i64")
            body.append(f"  store.i64 %m3_{ci}, {head_dim}:i64")
            body.append(f"  %m4_{ci}: ptr = ptradd.ptr %meta, 32:i64")
            body.append(f"  store.i64 %m4_{ci}, %mptr_{ci}")
            body.append(
                f"  call riginfer_gqa_attn_head_f16(%op_{ci}, %qp_{ci}, %kc, %vc, %meta, %scr, {_fmt_f32(inv_sqrt_d)}:f32)"
            )

            exp_mid = _gqa_head_ref(
                tc["q"], k_u16, v_u16, tc["seq"], tc["kv_head"], n_kv_heads, head_dim, inv_sqrt_d, tc["mask"]
            )
            exp_full = exp_mid + [_SENTINEL_F32] * _FLANK
            for j, ev in enumerate(exp_full):
                expected.append((cursor + j, ev))
            cursor += head_dim + _FLANK

        # Remove any None line
        body_clean = [ln for ln in body if ln is not None]
        driver = f"""import "{fname}"

{chr(10).join(data_decls)}

fn main() -> i64 {{
entry:
{chr(10).join(body_clean)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        raw, err, elapsed = _run_raw_bytes_driver(check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{out_slots}f", raw)
        for idx, ev in expected:
            if not _close_float(vals[idx], ev, 1e-3):
                return _fail_oracle(check_name, elapsed, len(subset), {"slot": idx}, f"{ev:.6g}", f"{vals[idx]:.6g}")
        return _ok_oracle(check_name, elapsed, len(subset))

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-gqa-attn-head-f16", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        return _run_subset(cases[:2], "riginfer-gqa-attn-head-f16:s1", rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def register_riginfer_stage2_oracles() -> None:
    """Register all 9 independent Stage-2 RigInfer unit oracles into `ORACLE_REGISTRY`."""
    register_oracle_v3("riginfer-rwt-q4-dequant-row", _make_rwt_dequant_oracle())
    register_oracle_v3("riginfer-rwt-q4-gemv-row", _make_rwt_gemv_row_oracle())
    register_oracle_v3("riginfer-k-rwt-q4-gemv", _make_k_rwt_q4_gemv_oracle())
    register_oracle_v3("riginfer-kv-cache-append-f16", _make_kv_cache_append_f16_oracle())
    register_oracle_v3("riginfer-softmax-inplace-f32", _make_softmax_oracle())
    register_oracle_v3("riginfer-argmax-f32", _make_argmax_oracle())
    register_oracle_v3("riginfer-tree-verify-accept", _make_tree_verify_oracle())
    register_oracle_v3("riginfer-rwt-q4-gemv-mat", _make_rwt_gemv_mat_oracle())
    register_oracle_v3("riginfer-gqa-attn-head-f16", _make_gqa_attn_oracle())


# Auto-register on import
register_riginfer_stage2_oracles()


# ---------------------------------------------------------------------------
# 2. Frontier-Owned Stage-2 End-to-End Outer Acceptance Oracle
# ---------------------------------------------------------------------------

def run_riginfer_stage2_outer_oracle(
    rigc_bin: Path,
    module_path: Path,
    *,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Frontier-owned Stage-2 E2E acceptance oracle:

    Exercises ALL 9 Stage-2 functions together in ONE native binary:
    1. `.rwt` Q4_S64 Q/K/V projections (`d=64`, `n_q_heads=4`, `n_kv_heads=2`, `head_dim=16`)
       via BOTH CPU `riginfer_rwt_q4_gemv_mat` AND Vulkan `cpu_dispatch riginfer_k_rwt_q4_gemv`,
       asserting exact CPU↔GPU kernel agreement.
    2. Appends 3 historical tokens + the newly projected K/V token into FP16 KV caches via
       `riginfer_kv_cache_append_f16`.
    3. Runs all 4 GQA heads (`kv_head = qh // 2`) via `riginfer_gqa_attn_head_f16` (calling
       `riginfer_softmax_inplace_f32`) with BOTH causal unmasked AND sparse tree-attention mask.
    4. Projects concatenated GQA output (`64`) -> rectangular vocab logits (`12 x 64`) via
       `riginfer_rwt_q4_gemv_mat` and picks next token via `riginfer_argmax_f32`.
    5. Verifies a 6-node branching speculation tree via `riginfer_tree_verify_accept` using the
       chosen token at the root.
    6. Also checks `riginfer_rwt_q4_dequant_row` on row 0 of `W_q`.
    """
    t0 = time.perf_counter()
    d_model = 64
    n_q_heads = 4
    n_kv_heads = 2
    head_dim = 16
    kv_dim = n_kv_heads * head_dim  # 32
    vocab = 12  # rectangular (12 x 64) to defeat any square-matrix swap blind spot!
    hist_len = 3
    seq_len = hist_len + 1  # 4
    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

    x_in = _make_seeded_vec(d_model, seed=7001)
    wq = pack_q4_s64("wq", _make_seeded_matrix(d_model, d_model, seed=7002))
    wk = pack_q4_s64("wk", _make_seeded_matrix(kv_dim, d_model, seed=7003))
    wv = pack_q4_s64("wv", _make_seeded_matrix(kv_dim, d_model, seed=7004))
    w_lm = pack_q4_s64("w_lm", _make_seeded_matrix(vocab, d_model, seed=7005))

    hist_k = _make_seeded_vec(hist_len * kv_dim, seed=7006)
    hist_v = _make_seeded_vec(hist_len * kv_dim, seed=7007)
    tree_mask = [1, 0, 1, 1]

    # Python reference forward pass
    q_ref = rwt_q4_gemv_mat_ref(wq, x_in)
    k_new = rwt_q4_gemv_mat_ref(wk, x_in)
    v_new = rwt_q4_gemv_mat_ref(wv, x_in)
    deq0_ref = dequant_q4_s64_row(wq, 0)

    k_cache_u16 = [f32_to_f16_bits(v) for v in (hist_k + k_new)]
    v_cache_u16 = [f32_to_f16_bits(v) for v in (hist_v + v_new)]

    attn_causal_ref: list[float] = []
    attn_tree_ref: list[float] = []
    for qh in range(n_q_heads):
        q_slice = q_ref[qh * head_dim : (qh + 1) * head_dim]
        kvh = qh // (n_q_heads // n_kv_heads)
        attn_causal_ref.extend(
            _gqa_head_ref(q_slice, k_cache_u16, v_cache_u16, seq_len, kvh, n_kv_heads, head_dim, inv_sqrt_d, None)
        )
        attn_tree_ref.extend(
            _gqa_head_ref(q_slice, k_cache_u16, v_cache_u16, seq_len, kvh, n_kv_heads, head_dim, inv_sqrt_d, tree_mask)
        )

    logits_ref = rwt_q4_gemv_mat_ref(w_lm, attn_causal_ref)
    top_tok_ref = max(range(vocab), key=lambda i: logits_ref[i])
    # Tree anchored on top_tok_ref at node 2 -> node 4 -> bonus 9
    t_parents = [-1, 0, 0, 2, 2, 4]
    t_draft = [0, (top_tok_ref + 1) % vocab, top_tok_ref, 3, 7, 11]
    t_target = [top_tok_ref, 0, 7, 1, 11, 5]
    tree_acc_ref = _tree_verify_ref(t_parents, t_draft, t_target)

    # Output packet:
    # q_gpu(64 f32) + attn_tree(64 f32) + logits(12 f32) + deq0(64 f32) = 204 f32 = 816 B
    # + top_tok(1 i64) + tree_cnt(1 i64) + tree_out(6 i64) = 8 i64 = 64 B -> total 880 B
    f32_count = d_model + d_model + vocab + d_model  # 204
    i64_count = 8
    out_bytes = f32_count * 4 + i64_count * 8

    body: list[str] = [
        f"  %out: ptr = alloca {out_bytes}:i64",
        f"  %q_cpu: ptr = alloca {d_model * 4}:i64",
        f"  %k_cur: ptr = alloca {kv_dim * 4}:i64",
        f"  %v_cur: ptr = alloca {kv_dim * 4}:i64",
        f"  %k_cache: ptr = alloca {seq_len * kv_dim * 2}:i64",
        f"  %v_cache: ptr = alloca {seq_len * kv_dim * 2}:i64",
        f"  %attn_c: ptr = alloca {d_model * 4}:i64",
        "  %meta: ptr = alloca 40:i64",
        "  %scr: ptr = alloca 128:i64",
        "  %pc: ptr = alloca 128:i64",
        f"  %sq: ptr = alloca {len(wq.scales_f16_bits) * 2}:i64",
        f"  %sk: ptr = alloca {len(wk.scales_f16_bits) * 2}:i64",
        f"  %sv: ptr = alloca {len(wv.scales_f16_bits) * 2}:i64",
        f"  %slm: ptr = alloca {len(w_lm.scales_f16_bits) * 2}:i64",
    ]
    body.extend(_store_u16_list("%sq", list(wq.scales_f16_bits), "sq_"))
    body.extend(_store_u16_list("%sk", list(wk.scales_f16_bits), "sk_"))
    body.extend(_store_u16_list("%sv", list(wv.scales_f16_bits), "sv_"))
    body.extend(_store_u16_list("%slm", list(w_lm.scales_f16_bits), "slm_"))

    body.extend([
        "  %x: ptr = data X_IN",
        "  %wq: ptr = data W_Q",
        "  %wk: ptr = data W_K",
        "  %wv: ptr = data W_V",
        "  %wlm: ptr = data W_LM",
        "  %hk: ptr = data HIST_K",
        "  %hv: ptr = data HIST_V",
        "  %tm: ptr = data TREE_MASK",
        "  %tmi: i64 = ptrtoint.i64 %tm",
        # 1. CPU Q/K/V projections
        f"  call riginfer_rwt_q4_gemv_mat(%q_cpu, %wq, %sq, %x, {d_model}:i64, {d_model}:i64)",
        f"  call riginfer_rwt_q4_gemv_mat(%k_cur, %wk, %sk, %x, {kv_dim}:i64, {d_model}:i64)",
        f"  call riginfer_rwt_q4_gemv_mat(%v_cur, %wv, %sv, %x, {kv_dim}:i64, {d_model}:i64)",
        # 2. GPU subgroup kernel Q projection via cpu_dispatch -> out[0..63]
        "  %q_gpu: ptr = ptradd.ptr %out, 0:i64",
        "  %pc0: ptr = ptradd.ptr %pc, 0:i64",
        "  store.ptr %pc0, %q_gpu",
        "  %pc1: ptr = ptradd.ptr %pc, 8:i64",
        "  store.ptr %pc1, %wq",
        "  %pc2: ptr = ptradd.ptr %pc, 16:i64",
        "  store.ptr %pc2, %sq",
        "  %pc3: ptr = ptradd.ptr %pc, 24:i64",
        "  store.ptr %pc3, %x",
        "  %pc4: ptr = ptradd.ptr %pc, 32:i64",
        f"  store.i64 %pc4, {d_model}:i64",
        "  %pc5: ptr = ptradd.ptr %pc, 40:i64",
        f"  store.i64 %pc5, {d_model}:i64",
        f"  %rc_g: i64 = cpu_dispatch riginfer_k_rwt_q4_gemv, %pc, {d_model // 4}:i64, 1:i64, 1:i64",
    ])

    # 3. Populate historical K/V cache (pos=0..2, head=0..1) + current token (pos=3)
    for pos in range(hist_len):
        for h in range(n_kv_heads):
            off_bytes = (pos * n_kv_heads + h) * head_dim * 4
            body.append(f"  %hkp_{pos}_{h}: ptr = ptradd.ptr %hk, {off_bytes}:i64")
            body.append(f"  %hvp_{pos}_{h}: ptr = ptradd.ptr %hv, {off_bytes}:i64")
            body.append(f"  call riginfer_kv_cache_append_f16(%k_cache, %hkp_{pos}_{h}, {pos}:i64, {h}:i64, {n_kv_heads}:i64, {head_dim}:i64)")
            body.append(f"  call riginfer_kv_cache_append_f16(%v_cache, %hvp_{pos}_{h}, {pos}:i64, {h}:i64, {n_kv_heads}:i64, {head_dim}:i64)")
    for h in range(n_kv_heads):
        off_bytes = h * head_dim * 4
        body.append(f"  %ckp_{h}: ptr = ptradd.ptr %k_cur, {off_bytes}:i64")
        body.append(f"  %cvp_{h}: ptr = ptradd.ptr %v_cur, {off_bytes}:i64")
        body.append(f"  call riginfer_kv_cache_append_f16(%k_cache, %ckp_{h}, {hist_len}:i64, {h}:i64, {n_kv_heads}:i64, {head_dim}:i64)")
        body.append(f"  call riginfer_kv_cache_append_f16(%v_cache, %cvp_{h}, {hist_len}:i64, {h}:i64, {n_kv_heads}:i64, {head_dim}:i64)")

    # 4. Run GQA for all 4 query heads (causal -> %attn_c, tree-masked -> %out + d_model*4)
    body.extend([
        "  %m0: ptr = ptradd.ptr %meta, 0:i64",
        "  %m1: ptr = ptradd.ptr %meta, 8:i64",
        "  %m2: ptr = ptradd.ptr %meta, 16:i64",
        "  %m3: ptr = ptradd.ptr %meta, 24:i64",
        "  %m4: ptr = ptradd.ptr %meta, 32:i64",
        f"  store.i64 %m0, {seq_len}:i64",
        f"  store.i64 %m2, {n_kv_heads}:i64",
        f"  store.i64 %m3, {head_dim}:i64",
    ])
    for qh in range(n_q_heads):
        kvh = qh // (n_q_heads // n_kv_heads)
        q_off = qh * head_dim * 4
        body.append(f"  store.i64 %m1, {kvh}:i64")
        body.append("  store.i64 %m4, 0:i64")
        body.append(f"  %qhp_{qh}: ptr = ptradd.ptr %q_cpu, {q_off}:i64")
        body.append(f"  %acp_{qh}: ptr = ptradd.ptr %attn_c, {q_off}:i64")
        body.append(f"  call riginfer_gqa_attn_head_f16(%acp_{qh}, %qhp_{qh}, %k_cache, %v_cache, %meta, %scr, {_fmt_f32(inv_sqrt_d)}:f32)")
        body.append("  store.i64 %m4, %tmi")
        body.append(f"  %atp_{qh}: ptr = ptradd.ptr %out, {(d_model * 4) + q_off}:i64")
        body.append(f"  call riginfer_gqa_attn_head_f16(%atp_{qh}, %qhp_{qh}, %k_cache, %v_cache, %meta, %scr, {_fmt_f32(inv_sqrt_d)}:f32)")

    # 5. LM head logits -> out[128..139], deq0 -> out[140..203]
    logits_off = (d_model * 2) * 4
    deq0_off = (d_model * 2 + vocab) * 4
    i64_off = f32_count * 4
    body.extend([
        f"  %logits: ptr = ptradd.ptr %out, {logits_off}:i64",
        f"  call riginfer_rwt_q4_gemv_mat(%logits, %wlm, %slm, %attn_c, {vocab}:i64, {d_model}:i64)",
        f"  %deq0: ptr = ptradd.ptr %out, {deq0_off}:i64",
        f"  call riginfer_rwt_q4_dequant_row(%deq0, %wq, %sq, {d_model}:i64)",
        # 6. Argmax & Tree verify -> i64 section
        f"  %top: i64 = call riginfer_argmax_f32(%logits, {vocab}:i64)",
        f"  %ip0: ptr = ptradd.ptr %out, {i64_off}:i64",
        "  store.i64 %ip0, %top",
        "  %tp: ptr = data TREE_P",
        "  %td: ptr = data TREE_D",
        "  %tt: ptr = data TREE_T",
        f"  %tout: ptr = ptradd.ptr %out, {i64_off + 16}:i64",
    ])
    body.extend(_store_i64_list("%tout", [_SENTINEL_I64] * 6, "tv_"))
    body.extend([
        f"  %tcnt: i64 = call riginfer_tree_verify_accept(%tout, %tp, %td, %tt, {len(t_parents)}:i64)",
        f"  %ip1: ptr = ptradd.ptr %out, {i64_off + 8}:i64",
        "  store.i64 %ip1, %tcnt",
    ])

    driver = f"""import "std/kcpu.rig"
import "{module_path.name}"

data X_IN: f32 [ {", ".join(_fmt_f32(v) for v in x_in)} ]
data W_Q: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in wq.w_q4_words)} ]
data W_K: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in wk.w_q4_words)} ]
data W_V: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in wv.w_q4_words)} ]
data W_LM: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in w_lm.w_q4_words)} ]
data HIST_K: f32 [ {", ".join(_fmt_f32(v) for v in hist_k)} ]
data HIST_V: f32 [ {", ".join(_fmt_f32(v) for v in hist_v)} ]
data TREE_MASK: i64 [ {", ".join(str(m) for m in tree_mask)} ]
data TREE_P: i64 [ {", ".join(str(v) for v in t_parents)} ]
data TREE_D: i64 [ {", ".join(str(v) for v in t_draft)} ]
data TREE_T: i64 [ {", ".join(str(v) for v in t_target)} ]

fn main() -> i64 {{
entry:
{chr(10).join(body)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
    with tempfile.TemporaryDirectory(prefix="riginfer_s2_outer_") as tmp:
        td = Path(tmp)
        mod_copy = td / module_path.name
        mod_copy.write_text(module_path.read_text(encoding="utf-8"), encoding="utf-8")
        drv_path = td / "_outer_stage2.rig"
        drv_path.write_text(driver, encoding="utf-8")
        bin_path = td / "outer_stage2_bin"
        comp = compile_rig(rigc_bin, drv_path, bin_path, stack_guard=True, timeout_s=timeout_s)
        if not comp.ok:
            return {
                "passed": False,
                "stage": "compile",
                "error": comp.stderr_raw[:500],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        run = run_sandboxed_binary(bin_path, td, timeout_s=timeout_s)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        if not run.ok or len(run.stdout) != out_bytes:
            return {
                "passed": False,
                "stage": "runtime",
                "returncode": run.returncode,
                "stdout_len": len(run.stdout),
                "expected_len": out_bytes,
                "stderr": run.stderr.decode("utf-8", errors="replace")[:400],
                "elapsed_ms": elapsed,
            }
        f32_vals = struct.unpack(f"<{f32_count}f", run.stdout[: f32_count * 4])
        i64_vals = struct.unpack(f"<{i64_count}q", run.stdout[f32_count * 4 :])

        q_gpu = list(f32_vals[0:d_model])
        attn_tree = list(f32_vals[d_model : 2 * d_model])
        logits = list(f32_vals[2 * d_model : 2 * d_model + vocab])
        deq0 = list(f32_vals[2 * d_model + vocab : f32_count])
        top_tok = i64_vals[0]
        t_cnt = i64_vals[1]
        t_out = list(i64_vals[2 : 2 + max(0, min(6, t_cnt))])

        max_q_err = max(abs(a - b) for a, b in zip(q_gpu, q_ref))
        max_attn_err = max(abs(a - b) for a, b in zip(attn_tree, attn_tree_ref))
        max_logit_err = max(abs(a - b) for a, b in zip(logits, logits_ref))
        max_deq_err = max(abs(a - b) for a, b in zip(deq0, deq0_ref))
        max_err = max(max_q_err, max_attn_err, max_logit_err, max_deq_err)

        ok = (
            max_err < 1e-3
            and top_tok == top_tok_ref
            and t_cnt == len(tree_acc_ref)
            and t_out == tree_acc_ref
        )
        return {
            "passed": ok,
            "max_abs_err": round(max_err, 7),
            "max_q_gpu_err": round(max_q_err, 7),
            "max_attn_tree_err": round(max_attn_err, 7),
            "max_logit_err": round(max_logit_err, 7),
            "max_deq_err": round(max_deq_err, 7),
            "top_token_got": top_tok,
            "top_token_exp": top_tok_ref,
            "tree_accepted_got": t_out,
            "tree_accepted_exp": tree_acc_ref,
            "elapsed_ms": elapsed,
        }


# ---------------------------------------------------------------------------
# 3. Node Specifications & Verified Reference Bodies (Stage 2)
# ---------------------------------------------------------------------------

RIGINFER_STAGE2_NODE_SPECS: tuple[RigInferNodeSpec, ...] = (
    RigInferNodeSpec(
        fn_name="riginfer_rwt_q4_dequant_row",
        check_name="riginfer-rwt-q4-dequant-row",
        params=("ptr", "ptr", "ptr", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="Dequantize k (multiple of 64) .rwt Q4_S64 weights from packed u32 nibbles w_q4 (offset-8 signed q=nib-8) and FP16 scales_f16[w_idx>>3] (load16.f32) into f32 dst; no-op if k <= 0.",
        detailed_contract=(
            "Dequantize `%k` weights (`%k % 64 == 0`; no-op if `%k <= 0`) from `.rwt` `Q4_S64` SoA layout into `f32` `%dst`. "
            "There are `k/8` `u32` words in `%w_q4` (load via `load32.i64` at `w_idx*4`). Word `w_idx` belongs to 64-weight tile "
            "`w_idx >> 3` whose FP16 scale is loaded via `load16.f32 (%scales_f16 + (w_idx >> 3)*2)`. "
            "Each nibble `j in 0..7` is `((word >> (4*j)) & 15) - 8`; store `sitofp.f32(q) * scale` at `%dst + (w_idx*8 + j)*4`."
        ),
        acceptance_desc="Verified on k=64, 128, 0, -64 with flanking poison sentinels (tol=1e-4).",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_rwt_q4_gemv_row",
        check_name="riginfer-rwt-q4-gemv-row",
        params=("ptr", "ptr", "ptr", "i64"),
        ret="f32",
        effects=("pure",),
        is_kernel=False,
        deps=(),
        concise_brief="Pure zero-scratch .rwt Q4_S64 dot product of k weights (w_q4, scales_f16) with f32 x; return 0.0:f32 if k <= 0.",
        detailed_contract=(
            "Compute the fused `.rwt` `Q4_S64` dot product with `f32` vector `%x` of length `%k` (`%k % 64 == 0`). "
            "Return `0.0:f32` if `%k <= 0`. For each `u32` word `w_idx` in `0..(k/8)-1`, load `word = load32.i64 (w_q4 + w_idx*4)` "
            "and `scale = load16.f32 (scales_f16 + (w_idx >> 3)*2)`, accumulate the 8 nibble products `(nib - 8) * x[8*w_idx + j]`, "
            "and update `acc = fma.f32 dot8, scale, acc`."
        ),
        acceptance_desc="Verified on k=64, 128, 0, -64 with flanking poison sentinels (tol=1e-3).",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_k_rwt_q4_gemv",
        check_name="riginfer-k-rwt-q4-gemv",
        params=("ptr", "ptr", "ptr", "ptr", "i64", "i64"),
        ret="void",
        effects=(),
        is_kernel=True,
        deps=(),
        concise_brief="GA104 Vulkan subgroup kernel (workgroup [128,1,1] = 4 rows/wg): row = group_id(0)*4 + sg_id; 32 lanes stride u32 words by 32, loadu.f32x4 + dot4.f32 + load16.f32 scale, reduce via sg_add.f32, lane 0 stores out[row].",
        detailed_contract=(
            "Vulkan compute kernel (`workgroup [128, 1, 1]`, 4 32-lane subgroups per workgroup) computing `.rwt` `Q4_S64` GEMV. "
            "Compute `row = group_id(0)*4 + zext.i64(sg_id)`. If `rows <= 0` or `k <= 0` or `row >= rows`, return immediately "
            "(subgroup-uniform). Otherwise `lane = zext.i64(sg_lane)` strides `w_idx = lane, lane+32, ... < (k>>3)`, "
            "reads coalesced `load32.i64` word, two `loadu.f32x4` chunks of `%x`, computes `dot4.f32` on unpacked nibbles, "
            "scales by `load16.f32`, reduces across the subgroup with `sg_add.f32`, and lane 0 writes `out[row]`."
        ),
        acceptance_desc="Verified via spirv-val (vulkan1.2) + cpu_dispatch on 6x128, 1x64, 0x64, 1x0 + sentinels.",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_kv_cache_append_f16",
        check_name="riginfer-kv-cache-append-f16",
        params=("ptr", "ptr", "i64", "i64", "i64", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="Store f32 vec[0..head_dim-1] as IEEE binary16 (store16.f32) into cache[pos][head][0..head_dim-1] (stride 2B); no-op if pos<0, head<0, head>=n_heads, or head_dim<=0.",
        detailed_contract=(
            "Append one `f32` head vector `%vec` (`%head_dim` floats) into FP16 KV-cache `%cache` laid out as `[pos][head][head_dim]`. "
            "Return immediately without writing if `%pos < 0`, `%head < 0`, `%head >= %n_heads`, or `%head_dim <= 0`. "
            "Base element index is `(pos * n_heads + head) * head_dim`, byte offset `* 2`; copy each float using `store16.f32`."
        ),
        acceptance_desc="Exact bit-for-bit IEEE binary16 check on multi-pos/head writes, head_dim=1, invalid bounds & sentinels.",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_softmax_inplace_f32",
        check_name="riginfer-softmax-inplace-f32",
        params=("ptr", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="Numerically stable in-place f32 softmax on x[0..n-1] using max-shift + exp.f32 + sum normalization; no-op if n <= 0.",
        detailed_contract=(
            "Compute numerically stable softmax in-place over `%n` floats at `%x`. Return immediately if `%n <= 0`. "
            "Pass 1 finds `max_v = max(x[0..n-1])`. Pass 2 replaces `x[i]` with `exp.f32(x[i] - max_v)` and sums `total`. "
            "Pass 3 multiplies each `x[i]` by `1.0 / total`."
        ),
        acceptance_desc="Verified on large-magnitude (+100), negative (-50), n=1, n=0, n=-1 with flanking poison sentinels.",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_argmax_f32",
        check_name="riginfer-argmax-f32",
        params=("ptr", "i64"),
        ret="i64",
        effects=("pure",),
        is_kernel=False,
        deps=(),
        concise_brief="Pure argmax of f32 x[0..n-1] (strict gt.f32 so ties return lowest index); return -1:i64 if n <= 0.",
        detailed_contract=(
            "Return the lowest `i64` index `i in 0..n-1` maximizing `x[i]` (`f32`, stride 4). "
            "Return `-1:i64` if `%n <= 0`. Initialize `best_i = 0`, `best_v = x[0]` and update only on strict `gt.f32 v, best_v`."
        ),
        acceptance_desc="Verified on ties, all-negative, index-0/last, n=1, n=0, n=-3 with +9999 flanking poisons.",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_tree_verify_accept",
        check_name="riginfer-tree-verify-accept",
        params=("ptr", "ptr", "ptr", "ptr", "i64"),
        ret="i64",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="Greedy branching tree-speculation verifier: start cur=0, emit target_argmax[cur] to out_tokens, advance to first j>cur with parents[j]==cur && draft_tokens[j]==want; return emitted count (0 if n_nodes<=0).",
        detailed_contract=(
            "Verify a branching speculative draft tree of `%n_nodes` nodes (`i64` arrays `%parents`, `%draft_tokens`, `%target_argmax`). "
            "Return `0:i64` if `%n_nodes <= 0`. Starting at `cur = 0`, `count = 0`: load `want = target_argmax[cur]`, "
            "store `out_tokens[count] = want`, increment `count`, scan `j` from `cur + 1` to `n_nodes - 1` for the first node "
            "with `parents[j] == cur` and `draft_tokens[j] == want`; if found set `cur = j` and repeat, else return `count`."
        ),
        acceptance_desc="Verified on 6-node branching accept, immediate mismatch, n=1, n=0, n=-2 + sentinels.",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_rwt_q4_gemv_mat",
        check_name="riginfer-rwt-q4-gemv-mat",
        params=("ptr", "ptr", "ptr", "ptr", "i64", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=("riginfer_rwt_q4_gemv_row",),
        concise_brief="For r in [0, rows), compute out[r] = riginfer_rwt_q4_gemv_row(w_q4 + r*(k/2), scales_f16 + r*(k/32), x, k); no-op if rows<=0 or k<=0.",
        detailed_contract=(
            "Compute `.rwt` `Q4_S64` matrix-vector multiply `out[0..rows-1]`. Return immediately if `%rows <= 0` or `%k <= 0`. "
            "Row `r` has nibble byte offset `r * (k >> 1)` and FP16 scale byte offset `r * ((k >> 6) * 2)`. "
            "Call `riginfer_rwt_q4_gemv_row` for each row and store the result at `%out + r * 4`."
        ),
        acceptance_desc="Verified on rectangular 5x128, 1x64, 0x64, 1x0 + sentinels.",
    ),
    RigInferNodeSpec(
        fn_name="riginfer_gqa_attn_head_f16",
        check_name="riginfer-gqa-attn-head-f16",
        params=("ptr", "ptr", "ptr", "ptr", "ptr", "ptr", "f32"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=("riginfer_softmax_inplace_f32",),
        concise_brief="Single GQA attention head reading FP16 k_cache/v_cache using meta=[seq_len,kv_head,n_kv_heads,head_dim,mask_ptr] and inv_sqrt_d; supports optional tree-attention mask, calls riginfer_softmax_inplace_f32 on scratch, writes weighted V to out.",
        detailed_contract=(
            "Compute one Grouped-Query Attention head from `%q` (`f32[head_dim]`) against FP16 `%k_cache`/`%v_cache` (`[t][kv_head][d]`). "
            "Load `i64` descriptor fields from `%meta`: `[0]=seq_len, [8]=kv_head, [16]=n_kv_heads, [24]=head_dim, [32]=mask_ptr`. "
            "Return immediately if `seq_len <= 0`, `head_dim <= 0`, `kv_head < 0`, or `kv_head >= n_kv_heads`. "
            "For each `t in 0..seq_len-1`, if `mask_ptr != 0` and `mask[t] == 0` store `-1.0e9:f32` into `%scratch[t]`, else store "
            "`(sum_d q[d] * load16.f32(k_cache[t,kv_head,d])) * %inv_sqrt_d`. Call `riginfer_softmax_inplace_f32(%scratch, %seq_len)`. "
            "Finally accumulate `out[d] = sum_t scratch[t] * load16.f32(v_cache[t,kv_head,d])` for `d in 0..head_dim-1`."
        ),
        acceptance_desc="Verified on causal unmasked, sparse tree-attention mask, seq=1, seq=0 + sentinels.",
    ),
)

RIGINFER_STAGE2_NODE_MAP: dict[str, RigInferNodeSpec] = {s.fn_name: s for s in RIGINFER_STAGE2_NODE_SPECS}


RIGINFER_STAGE2_REFERENCE_BODIES: dict[str, str] = {
    "riginfer_rwt_q4_dequant_row": """entry:
  %empty: bool = le.i64 %k, 0:i64
  br %empty, done, start
start:
  %n_words: i64 = shr.i64 %k, 3:i64
  br wloop(0:i64)
wloop(%wi: i64):
  %woff: i64 = mul.i64 %wi, 4:i64
  %wp: ptr = ptradd.ptr %w_q4, %woff
  %word: i64 = load32.i64 %wp
  %tile: i64 = shr.i64 %wi, 3:i64
  %soff: i64 = mul.i64 %tile, 2:i64
  %sp: ptr = ptradd.ptr %scales_f16, %soff
  %sc: f32 = load16.f32 %sp
  %base_e: i64 = shl.i64 %wi, 3:i64
  br jloop(%wi, %word, %sc, %base_e, 0:i64)
jloop(%wi2: i64, %wd: i64, %sc2: f32, %be: i64, %j: i64):
  %sh: i64 = shl.i64 %j, 2:i64
  %tmp: i64 = shr.i64 %wd, %sh
  %nib: i64 = and.i64 %tmp, 15:i64
  %q: i64 = sub.i64 %nib, 8:i64
  %qf: f32 = sitofp.f32 %q
  %val: f32 = mul.f32 %qf, %sc2
  %ei: i64 = add.i64 %be, %j
  %doff: i64 = mul.i64 %ei, 4:i64
  %dp: ptr = ptradd.ptr %dst, %doff
  store.f32 %dp, %val
  %j2: i64 = add.i64 %j, 1:i64
  %jmore: bool = lt.i64 %j2, 8:i64
  br %jmore, jloop(%wi2, %wd, %sc2, %be, %j2), next_w(%wi2)
next_w(%wi3: i64):
  %wi4: i64 = add.i64 %wi3, 1:i64
  %wmore: bool = lt.i64 %wi4, %n_words
  br %wmore, wloop(%wi4), done
done:
  ret""",
    "riginfer_rwt_q4_gemv_row": """entry:
  %empty: bool = le.i64 %k, 0:i64
  br %empty, ret_zero, start
ret_zero:
  ret 0.0:f32
start:
  %n_words: i64 = shr.i64 %k, 3:i64
  br wloop(0:i64, 0.0:f32)
wloop(%wi: i64, %acc: f32):
  %woff: i64 = mul.i64 %wi, 4:i64
  %wp: ptr = ptradd.ptr %w_q4, %woff
  %word: i64 = load32.i64 %wp
  %tile: i64 = shr.i64 %wi, 3:i64
  %soff: i64 = mul.i64 %tile, 2:i64
  %sp: ptr = ptradd.ptr %scales_f16, %soff
  %sc: f32 = load16.f32 %sp
  %base_e: i64 = shl.i64 %wi, 3:i64
  br jloop(%wi, %acc, %word, %sc, %base_e, 0:i64, 0.0:f32)
jloop(%wi2: i64, %acc_out: f32, %wd: i64, %sc2: f32, %be: i64, %j: i64, %d8: f32):
  %sh: i64 = shl.i64 %j, 2:i64
  %tmp: i64 = shr.i64 %wd, %sh
  %nib: i64 = and.i64 %tmp, 15:i64
  %q: i64 = sub.i64 %nib, 8:i64
  %qf: f32 = sitofp.f32 %q
  %ei: i64 = add.i64 %be, %j
  %xoff: i64 = mul.i64 %ei, 4:i64
  %xp: ptr = ptradd.ptr %x, %xoff
  %xv: f32 = load.f32 %xp
  %d8_2: f32 = fma.f32 %qf, %xv, %d8
  %j2: i64 = add.i64 %j, 1:i64
  %jmore: bool = lt.i64 %j2, 8:i64
  br %jmore, jloop(%wi2, %acc_out, %wd, %sc2, %be, %j2, %d8_2), next_w(%wi2, %acc_out, %sc2, %d8_2)
next_w(%wi3: i64, %acc3: f32, %sc3: f32, %dot8: f32):
  %acc4: f32 = fma.f32 %dot8, %sc3, %acc3
  %wi4: i64 = add.i64 %wi3, 1:i64
  %wmore: bool = lt.i64 %wi4, %n_words
  br %wmore, wloop(%wi4, %acc4), done(%acc4)
done(%r: f32):
  ret %r""",
    "riginfer_k_rwt_q4_gemv": """entry:
  %wg: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %row0: i64 = shl.i64 %wg, 2:i64
  %row: i64 = add.i64 %row0, %sg
  %bad_k: bool = le.i64 %k, 0:i64
  %oob: bool = ge.i64 %row, %rows
  %skip: bool = or.bool %bad_k, %oob
  br %skip, done, active
active:
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %n_words: i64 = shr.i64 %k, 3:i64
  %n_tiles: i64 = shr.i64 %k, 6:i64
  %rw_elem: i64 = mul.i64 %row, %n_words
  %rw_bytes: i64 = shl.i64 %rw_elem, 2:i64
  %row_w: ptr = ptradd.ptr %w_q4, %rw_bytes
  %rs_elem: i64 = mul.i64 %row, %n_tiles
  %rs_bytes: i64 = shl.i64 %rs_elem, 1:i64
  %row_s: ptr = ptradd.ptr %scales_f16, %rs_bytes
  %has_work: bool = lt.i64 %lane, %n_words
  br %has_work, loop(%lane, 0.0:f32), reduce(0.0:f32)
loop(%wi: i64, %acc: f32):
  %woff: i64 = shl.i64 %wi, 2:i64
  %wp: ptr = ptradd.ptr %row_w, %woff
  %w: i64 = load32.i64 %wp
  %tile: i64 = shr.i64 %wi, 3:i64
  %soff: i64 = shl.i64 %tile, 1:i64
  %sp: ptr = ptradd.ptr %row_s, %soff
  %sc: f32 = load16.f32 %sp
  %n0: i64 = and.i64 %w, 15:i64
  %q0: i64 = sub.i64 %n0, 8:i64
  %f0: f32 = sitofp.f32 %q0
  %w1: i64 = shr.i64 %w, 4:i64
  %n1: i64 = and.i64 %w1, 15:i64
  %q1: i64 = sub.i64 %n1, 8:i64
  %f1: f32 = sitofp.f32 %q1
  %w2: i64 = shr.i64 %w, 8:i64
  %n2: i64 = and.i64 %w2, 15:i64
  %q2: i64 = sub.i64 %n2, 8:i64
  %f2: f32 = sitofp.f32 %q2
  %w3: i64 = shr.i64 %w, 12:i64
  %n3: i64 = and.i64 %w3, 15:i64
  %q3: i64 = sub.i64 %n3, 8:i64
  %f3: f32 = sitofp.f32 %q3
  %wv0: f32x4 = vec4.f32x4 %f0, %f1, %f2, %f3
  %xoff0: i64 = shl.i64 %wi, 5:i64
  %px0: ptr = ptradd.ptr %x, %xoff0
  %xv0: f32x4 = loadu.f32x4 %px0
  %d0: f32 = dot4.f32 %wv0, %xv0
  %w4: i64 = shr.i64 %w, 16:i64
  %n4: i64 = and.i64 %w4, 15:i64
  %q4: i64 = sub.i64 %n4, 8:i64
  %f4: f32 = sitofp.f32 %q4
  %w5: i64 = shr.i64 %w, 20:i64
  %n5: i64 = and.i64 %w5, 15:i64
  %q5: i64 = sub.i64 %n5, 8:i64
  %f5: f32 = sitofp.f32 %q5
  %w6: i64 = shr.i64 %w, 24:i64
  %n6: i64 = and.i64 %w6, 15:i64
  %q6: i64 = sub.i64 %n6, 8:i64
  %f6: f32 = sitofp.f32 %q6
  %w7: i64 = shr.i64 %w, 28:i64
  %n7: i64 = and.i64 %w7, 15:i64
  %q7: i64 = sub.i64 %n7, 8:i64
  %f7: f32 = sitofp.f32 %q7
  %wv1: f32x4 = vec4.f32x4 %f4, %f5, %f6, %f7
  %xoff1: i64 = add.i64 %xoff0, 16:i64
  %px1: ptr = ptradd.ptr %x, %xoff1
  %xv1: f32x4 = loadu.f32x4 %px1
  %d1: f32 = dot4.f32 %wv1, %xv1
  %d8: f32 = add.f32 %d0, %d1
  %acc2: f32 = fma.f32 %d8, %sc, %acc
  %wi2: i64 = add.i64 %wi, 32:i64
  %more: bool = lt.i64 %wi2, %n_words
  br %more, loop(%wi2, %acc2), reduce(%acc2)
reduce(%part: f32):
  %sum: f32 = sg_add.f32 %part
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, write_res(%sum), done
write_res(%val: f32):
  %ooff: i64 = shl.i64 %row, 2:i64
  %op: ptr = ptradd.ptr %out, %ooff
  store.f32 %op, %val
  br done
done:
  ret""",
    "riginfer_kv_cache_append_f16": """entry:
  %bad_p: bool = lt.i64 %pos, 0:i64
  %bad_h0: bool = lt.i64 %head, 0:i64
  %bad_h1: bool = ge.i64 %head, %n_heads
  %bad_d: bool = le.i64 %head_dim, 0:i64
  %b01: bool = or.bool %bad_p, %bad_h0
  %b23: bool = or.bool %bad_h1, %bad_d
  %bad: bool = or.bool %b01, %b23
  br %bad, done, start
start:
  %ph0: i64 = mul.i64 %pos, %n_heads
  %ph: i64 = add.i64 %ph0, %head
  %base_e: i64 = mul.i64 %ph, %head_dim
  %base_b: i64 = mul.i64 %base_e, 2:i64
  %dst: ptr = ptradd.ptr %cache, %base_b
  br loop(0:i64)
loop(%i: i64):
  %soff: i64 = mul.i64 %i, 4:i64
  %sp: ptr = ptradd.ptr %vec, %soff
  %v: f32 = load.f32 %sp
  %doff: i64 = mul.i64 %i, 2:i64
  %dp: ptr = ptradd.ptr %dst, %doff
  store16.f32 %dp, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %head_dim
  br %more, loop(%i2), done
done:
  ret""",
    "riginfer_softmax_inplace_f32": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, init
init:
  %m0: f32 = load.f32 %x
  %has_more: bool = lt.i64 1:i64, %n
  br %has_more, max_loop(1:i64, %m0), exp_start(%m0)
max_loop(%i: i64, %mx: f32):
  %off: i64 = mul.i64 %i, 4:i64
  %p: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %p
  %mx2: f32 = max.f32 %v, %mx
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, max_loop(%i2, %mx2), exp_start(%mx2)
exp_start(%max_v: f32):
  br exp_loop(0:i64, 0.0:f32, %max_v)
exp_loop(%j: i64, %sum: f32, %mv: f32):
  %joff: i64 = mul.i64 %j, 4:i64
  %jp: ptr = ptradd.ptr %x, %joff
  %jv: f32 = load.f32 %jp
  %diff: f32 = sub.f32 %jv, %mv
  %ev: f32 = exp.f32 %diff
  store.f32 %jp, %ev
  %sum2: f32 = add.f32 %sum, %ev
  %j2: i64 = add.i64 %j, 1:i64
  %jmore: bool = lt.i64 %j2, %n
  br %jmore, exp_loop(%j2, %sum2, %mv), norm_start(%sum2)
norm_start(%tot: f32):
  %inv: f32 = div.f32 1.0:f32, %tot
  br norm_loop(0:i64, %inv)
norm_loop(%k: i64, %iv: f32):
  %koff: i64 = mul.i64 %k, 4:i64
  %kp: ptr = ptradd.ptr %x, %koff
  %kv: f32 = load.f32 %kp
  %nv: f32 = mul.f32 %kv, %iv
  store.f32 %kp, %nv
  %k2: i64 = add.i64 %k, 1:i64
  %kmore: bool = lt.i64 %k2, %n
  br %kmore, norm_loop(%k2, %iv), done
done:
  ret""",
    "riginfer_argmax_f32": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, ret_neg, init
ret_neg:
  ret -1:i64
init:
  %v0: f32 = load.f32 %x
  %has_more: bool = lt.i64 1:i64, %n
  br %has_more, loop(1:i64, 0:i64, %v0), done(0:i64)
loop(%i: i64, %bi: i64, %bv: f32):
  %off: i64 = mul.i64 %i, 4:i64
  %p: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %p
  %better: bool = gt.f32 %v, %bv
  %bi2: i64 = select.i64 %better, %i, %bi
  %bv2: f32 = select.f32 %better, %v, %bv
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %bi2, %bv2), done(%bi2)
done(%res: i64):
  ret %res""",
    "riginfer_tree_verify_accept": """entry:
  %empty: bool = le.i64 %n_nodes, 0:i64
  br %empty, ret_zero, walk(0:i64, 0:i64)
ret_zero:
  ret 0:i64
walk(%cur: i64, %cnt: i64):
  %toff: i64 = mul.i64 %cur, 8:i64
  %tp: ptr = ptradd.ptr %target_argmax, %toff
  %want: i64 = load.i64 %tp
  %ooff: i64 = mul.i64 %cnt, 8:i64
  %op: ptr = ptradd.ptr %out_tokens, %ooff
  store.i64 %op, %want
  %cnt2: i64 = add.i64 %cnt, 1:i64
  %j0: i64 = add.i64 %cur, 1:i64
  %has_j: bool = lt.i64 %j0, %n_nodes
  br %has_j, scan(%cur, %cnt2, %want, %j0), done(%cnt2)
scan(%c: i64, %cn: i64, %w: i64, %j: i64):
  %joff: i64 = mul.i64 %j, 8:i64
  %pp: ptr = ptradd.ptr %parents, %joff
  %pj: i64 = load.i64 %pp
  %ok_p: bool = eq.i64 %pj, %c
  %dp: ptr = ptradd.ptr %draft_tokens, %joff
  %dj: i64 = load.i64 %dp
  %ok_d: bool = eq.i64 %dj, %w
  %match: bool = and.bool %ok_p, %ok_d
  br %match, walk(%j, %cn), scan_next(%c, %cn, %w, %j)
scan_next(%c2: i64, %cn2: i64, %w2: i64, %j2: i64):
  %j3: i64 = add.i64 %j2, 1:i64
  %more: bool = lt.i64 %j3, %n_nodes
  br %more, scan(%c2, %cn2, %w2, %j3), done(%cn2)
done(%out_cnt: i64):
  ret %out_cnt""",
    "riginfer_rwt_q4_gemv_mat": """entry:
  %bad_r: bool = le.i64 %rows, 0:i64
  %bad_k: bool = le.i64 %k, 0:i64
  %skip: bool = or.bool %bad_r, %bad_k
  br %skip, done, start
start:
  %w_stride: i64 = shr.i64 %k, 1:i64
  %n_tiles: i64 = shr.i64 %k, 6:i64
  %s_stride: i64 = shl.i64 %n_tiles, 1:i64
  br loop(0:i64)
loop(%r: i64):
  %woff: i64 = mul.i64 %r, %w_stride
  %rw: ptr = ptradd.ptr %w_q4, %woff
  %soff: i64 = mul.i64 %r, %s_stride
  %rs: ptr = ptradd.ptr %scales_f16, %soff
  %val: f32 = call riginfer_rwt_q4_gemv_row(%rw, %rs, %x, %k)
  %ooff: i64 = mul.i64 %r, 4:i64
  %op: ptr = ptradd.ptr %out, %ooff
  store.f32 %op, %val
  %r2: i64 = add.i64 %r, 1:i64
  %more: bool = lt.i64 %r2, %rows
  br %more, loop(%r2), done
done:
  ret""",
    "riginfer_gqa_attn_head_f16": """entry:
  %p_seq: ptr = ptradd.ptr %meta, 0:i64
  %seq_len: i64 = load.i64 %p_seq
  %p_kvh: ptr = ptradd.ptr %meta, 8:i64
  %kv_head: i64 = load.i64 %p_kvh
  %p_nkvh: ptr = ptradd.ptr %meta, 16:i64
  %n_kv_heads: i64 = load.i64 %p_nkvh
  %p_hd: ptr = ptradd.ptr %meta, 24:i64
  %head_dim: i64 = load.i64 %p_hd
  %p_mptr: ptr = ptradd.ptr %meta, 32:i64
  %mask_int: i64 = load.i64 %p_mptr
  %mask_p: ptr = inttoptr.ptr %mask_int
  %has_mask: bool = ne.i64 %mask_int, 0:i64
  %b0: bool = le.i64 %seq_len, 0:i64
  %b1: bool = le.i64 %head_dim, 0:i64
  %b2: bool = lt.i64 %kv_head, 0:i64
  %b3: bool = ge.i64 %kv_head, %n_kv_heads
  %b01: bool = or.bool %b0, %b1
  %b23: bool = or.bool %b2, %b3
  %bad: bool = or.bool %b01, %b23
  br %bad, done, score_loop(0:i64)
score_loop(%t: i64):
  br %has_mask, check_mask(%t), compute_dot(%t)
check_mask(%tm: i64):
  %moff: i64 = mul.i64 %tm, 8:i64
  %mp: ptr = ptradd.ptr %mask_p, %moff
  %mv: i64 = load.i64 %mp
  %masked: bool = eq.i64 %mv, 0:i64
  br %masked, store_score(%tm, -1000000000.0:f32), compute_dot(%tm)
compute_dot(%td: i64):
  %kh0: i64 = mul.i64 %td, %n_kv_heads
  %kh1: i64 = add.i64 %kh0, %kv_head
  %ke: i64 = mul.i64 %kh1, %head_dim
  %kb: i64 = mul.i64 %ke, 2:i64
  %kbase: ptr = ptradd.ptr %k_cache, %kb
  br dot_loop(%td, %kbase, 0:i64, 0.0:f32)
dot_loop(%td2: i64, %kbp: ptr, %d: i64, %acc: f32):
  %qoff: i64 = mul.i64 %d, 4:i64
  %qp: ptr = ptradd.ptr %q, %qoff
  %qv: f32 = load.f32 %qp
  %koff: i64 = mul.i64 %d, 2:i64
  %kp: ptr = ptradd.ptr %kbp, %koff
  %kv: f32 = load16.f32 %kp
  %acc2: f32 = fma.f32 %qv, %kv, %acc
  %d2: i64 = add.i64 %d, 1:i64
  %dmore: bool = lt.i64 %d2, %head_dim
  br %dmore, dot_loop(%td2, %kbp, %d2, %acc2), dot_done(%td2, %acc2)
dot_done(%td3: i64, %dot: f32):
  %sc: f32 = mul.f32 %dot, %inv_sqrt_d
  br store_score(%td3, %sc)
store_score(%ts: i64, %sval: f32):
  %soff: i64 = mul.i64 %ts, 4:i64
  %sp: ptr = ptradd.ptr %scratch, %soff
  store.f32 %sp, %sval
  %t2: i64 = add.i64 %ts, 1:i64
  %tmore: bool = lt.i64 %t2, %seq_len
  br %tmore, score_loop(%t2), do_softmax
do_softmax:
  call riginfer_softmax_inplace_f32(%scratch, %seq_len)
  br out_loop(0:i64)
out_loop(%od: i64):
  br v_loop(%od, 0:i64, 0.0:f32)
v_loop(%od2: i64, %vt: i64, %vacc: f32):
  %woff: i64 = mul.i64 %vt, 4:i64
  %wp: ptr = ptradd.ptr %scratch, %woff
  %wt: f32 = load.f32 %wp
  %vh0: i64 = mul.i64 %vt, %n_kv_heads
  %vh1: i64 = add.i64 %vh0, %kv_head
  %ve0: i64 = mul.i64 %vh1, %head_dim
  %ve: i64 = add.i64 %ve0, %od2
  %vb: i64 = mul.i64 %ve, 2:i64
  %vp: ptr = ptradd.ptr %v_cache, %vb
  %vv: f32 = load16.f32 %vp
  %vacc2: f32 = fma.f32 %wt, %vv, %vacc
  %vt2: i64 = add.i64 %vt, 1:i64
  %vmore: bool = lt.i64 %vt2, %seq_len
  br %vmore, v_loop(%od2, %vt2, %vacc2), store_out(%od2, %vacc2)
store_out(%od3: i64, %oval: f32):
  %ooff: i64 = mul.i64 %od3, 4:i64
  %op: ptr = ptradd.ptr %out, %ooff
  store.f32 %op, %oval
  %od4: i64 = add.i64 %od3, 1:i64
  %omore: bool = lt.i64 %od4, %head_dim
  br %omore, out_loop(%od4), done
done:
  ret""",
}


# ---------------------------------------------------------------------------
# 4. AVX2 `f32x8` Twin for `.rwt` Q4_S64 GEMV Row + `RigTwin` & `spirv-val`
# ---------------------------------------------------------------------------

# Zen 3 AVX2 `f32x8` fused `.rwt` Q4_S64 row dot product:
# Processes 1 entire 64-weight tile (8 u32 words = 8 x 8 AVX2 lanes) per outer iter,
# multiplying by the tile's FP16 scale ONCE per 64 weights!
RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY = """entry:
  %empty: bool = le.i64 %k, 0:i64
  br %empty, ret_zero, start
ret_zero:
  ret 0.0:f32
start:
  %sh_buf: ptr = alloca 32:i64
  %s0p: ptr = ptradd.ptr %sh_buf, 0:i64
  store.i32 %s0p, 0:i32
  %s1p: ptr = ptradd.ptr %sh_buf, 4:i64
  store.i32 %s1p, 4:i32
  %s2p: ptr = ptradd.ptr %sh_buf, 8:i64
  store.i32 %s2p, 8:i32
  %s3p: ptr = ptradd.ptr %sh_buf, 12:i64
  store.i32 %s3p, 12:i32
  %s4p: ptr = ptradd.ptr %sh_buf, 16:i64
  store.i32 %s4p, 16:i32
  %s5p: ptr = ptradd.ptr %sh_buf, 20:i64
  store.i32 %s5p, 20:i32
  %s6p: ptr = ptradd.ptr %sh_buf, 24:i64
  store.i32 %s6p, 24:i32
  %s7p: ptr = ptradd.ptr %sh_buf, 28:i64
  store.i32 %s7p, 28:i32
  %sh_vec: i32x8 = loadu.i32x8 %sh_buf
  %mask15: i32x8 = splat.i32x8 15:i64
  %bias8: i32x8 = splat.i32x8 8:i64
  %z8: f32x8 = splat.f32x8 0.0:f32
  %tmp8: ptr = alloca 32:i64
  %n_tiles: i64 = shr.i64 %k, 6:i64
  br tloop(0:i64, %z8)
tloop(%t: i64, %acc: f32x8):
  %soff: i64 = shl.i64 %t, 1:i64
  %sp: ptr = ptradd.ptr %scales_f16, %soff
  %sc: f32 = load16.f32 %sp
  %sc8: f32x8 = splat.f32x8 %sc
  %w_base: i64 = shl.i64 %t, 3:i64
  br wloop(%t, %acc, %sc8, %w_base, 0:i64, %z8)
wloop(%t2: i64, %acc_out: f32x8, %scv: f32x8, %wb: i64, %wl: i64, %tacc: f32x8):
  %wi: i64 = add.i64 %wb, %wl
  %woff: i64 = shl.i64 %wi, 2:i64
  %wp: ptr = ptradd.ptr %w_q4, %woff
  %word: i64 = load32.i64 %wp
  %w8: i32x8 = splat.i32x8 %word
  %shifted: i32x8 = shr.i32x8 %w8, %sh_vec
  %nibs: i32x8 = and.i32x8 %shifted, %mask15
  %qs: i32x8 = sub.i32x8 %nibs, %bias8
  %wf: f32x8 = sitofp.f32x8 %qs
  %xoff: i64 = shl.i64 %wi, 5:i64
  %xp: ptr = ptradd.ptr %x, %xoff
  %xv: f32x8 = loadu.f32x8 %xp
  %tacc2: f32x8 = fma.f32x8 %wf, %xv, %tacc
  %wl2: i64 = add.i64 %wl, 1:i64
  %wmore: bool = lt.i64 %wl2, 8:i64
  br %wmore, wloop(%t2, %acc_out, %scv, %wb, %wl2, %tacc2), next_t(%t2, %acc_out, %scv, %tacc2)
next_t(%t3: i64, %acc3: f32x8, %scv3: f32x8, %tile_dot: f32x8):
  %acc4: f32x8 = fma.f32x8 %tile_dot, %scv3, %acc3
  %t4: i64 = add.i64 %t3, 1:i64
  %tmore: bool = lt.i64 %t4, %n_tiles
  br %tmore, tloop(%t4, %acc4), reduce(%acc4)
reduce(%vsum: f32x8):
  storeu.f32x8 %tmp8, %vsum
  %p0: ptr = ptradd.ptr %tmp8, 0:i64
  %p1: ptr = ptradd.ptr %tmp8, 4:i64
  %p2: ptr = ptradd.ptr %tmp8, 8:i64
  %p3: ptr = ptradd.ptr %tmp8, 12:i64
  %p4: ptr = ptradd.ptr %tmp8, 16:i64
  %p5: ptr = ptradd.ptr %tmp8, 20:i64
  %p6: ptr = ptradd.ptr %tmp8, 24:i64
  %p7: ptr = ptradd.ptr %tmp8, 28:i64
  %r0: f32 = load.f32 %p0
  %r1: f32 = load.f32 %p1
  %r2: f32 = load.f32 %p2
  %r3: f32 = load.f32 %p3
  %r4: f32 = load.f32 %p4
  %r5: f32 = load.f32 %p5
  %r6: f32 = load.f32 %p6
  %r7: f32 = load.f32 %p7
  %s01: f32 = add.f32 %r0, %r1
  %s23: f32 = add.f32 %r2, %r3
  %s45: f32 = add.f32 %r4, %r5
  %s67: f32 = add.f32 %r6, %r7
  %s03: f32 = add.f32 %s01, %s23
  %s47: f32 = add.f32 %s45, %s67
  %hsum: f32 = add.f32 %s03, %s47
  ret %hsum"""


@dataclass(frozen=True)
class SpirvValidationReport:
    compile_ok: bool
    spirv_bytes: int
    compile_ms: float
    spirv_val_available: bool
    spirv_val_ok: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_rig_spirv(
    source_text: str,
    *,
    rigc_bin: Path | None = None,
    stem: str = "rwt_kernel",
    timeout_s: float = 10.0,
) -> SpirvValidationReport:
    """Compile a Rig module to SPIR-V (`rigc --spirv`) and validate with `spirv-val --target-env vulkan1.2`."""
    rb = rigc_bin or default_rigc_bin()
    sval = shutil.which("spirv-val")
    with tempfile.TemporaryDirectory(prefix=f"rig_spv_{stem}_") as tmp:
        td = Path(tmp)
        src_p = td / f"{stem}.rig"
        spv_p = td / f"{stem}.spv"
        src_p.write_text(source_text, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(rb), str(src_p), "--spirv", str(spv_p), "-o", str(td / "host")],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        comp_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if proc.returncode != 0 or not spv_p.is_file():
            return SpirvValidationReport(
                compile_ok=False,
                spirv_bytes=0,
                compile_ms=comp_ms,
                spirv_val_available=sval is not None,
                spirv_val_ok=False,
                error=(proc.stderr or proc.stdout).strip()[:400],
            )
        spv_bytes = spv_p.stat().st_size
        if sval is None:
            return SpirvValidationReport(
                compile_ok=True,
                spirv_bytes=spv_bytes,
                compile_ms=comp_ms,
                spirv_val_available=False,
                spirv_val_ok=True,
            )
        vp = subprocess.run(
            [sval, "--target-env", "vulkan1.2", str(spv_p)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        ok = vp.returncode == 0
        return SpirvValidationReport(
            compile_ok=True,
            spirv_bytes=spv_bytes,
            compile_ms=comp_ms,
            spirv_val_available=True,
            spirv_val_ok=ok,
            error=None if ok else (vp.stderr or vp.stdout).strip()[:400],
        )


def assemble_stage2_reference_source() -> str:
    """Return the complete Stage-2 RigInfer source with all 9 reference bodies filled in."""
    src = RIGINFER_STAGE2_FIXTURE.read_text(encoding="utf-8")
    for fn_name, body in RIGINFER_STAGE2_REFERENCE_BODIES.items():
        src, _ = replace_function_body(src, fn_name, body)
    return src


def run_rwt_q4_rigtwin_differential(
    *,
    rigc_bin: Path | None = None,
    avx2_body: str = RIGINFER_RWT_Q4_GEMV_ROW_AVX2_BODY,
    kernel_body: str = RIGINFER_STAGE2_REFERENCE_BODIES["riginfer_k_rwt_q4_gemv"],
    fuzz_iters: int = 1024,
    tol: float = 1e-3,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """§8.5 RigTwin native 3-way differential self-oracle for `.rwt` `Q4_S64` GEMV:

    1. Differentially fuzzes scalar `ref_q4_row` vs AVX2 `avx2_q4_row` across `fuzz_iters`
       PRNG rows covering `k in {64, 128, 192, 256, 896}` (including `0.5B` `hidden=896`!)
       plus `k=0` and `k=-64` inside ONE native binary.
    2. Differentially verifies `cpu_dispatch` Vulkan subgroup kernel `k_rwt_q4_gemv` against
       scalar `ref_q4_row` on rectangular `(rows=5, k=896)` (partial workgroup + non-256-aligned
       `hidden=896`) with flanking output sentinels.
    3. Validates `k_rwt_q4_gemv` SPIR-V via `rigc --spirv` + `spirv-val --target-env vulkan1.2`.
    """
    rb = rigc_bin or default_rigc_bin()
    ref_body = RIGINFER_STAGE2_REFERENCE_BODIES["riginfer_rwt_q4_gemv_row"]

    # Build 3-way native differential binary (scalar vs AVX2 + scalar vs cpu_dispatch GPU kernel)
    prog = f"""import "std/kcpu.rig"

fn ref_q4_row(%w_q4: ptr, %scales_f16: ptr, %x: ptr, %k: i64) -> f32
  effects [pure]
{{
{ref_body}
}}

fn avx2_q4_row(%w_q4: ptr, %scales_f16: ptr, %x: ptr, %k: i64) -> f32 {{
{avx2_body}
}}

kernel fn k_rwt_q4_gemv(%out: ptr, %w_q4: ptr, %scales_f16: ptr, %x: ptr, %rows: i64, %k: i64) -> void
  workgroup [128, 1, 1]
{{
{kernel_body}
}}

fn xorshift(%s: i64) -> i64
  effects [pure]
{{
entry:
  %a: i64 = shl.i64 %s, 13:i64
  %s1: i64 = xor.i64 %s, %a
  %b: i64 = shr.i64 %s1, 7:i64
  %s2: i64 = xor.i64 %s1, %b
  %c: i64 = shl.i64 %s2, 17:i64
  %s3: i64 = xor.i64 %s2, %c
  ret %s3
}}

fn fill_bufs(%w: ptr, %s16: ptr, %x: ptr, %rows: i64, %k: i64, %seed: i64) -> i64 {{
entry:
  %n_words: i64 = shr.i64 %k, 3:i64
  %tot_w: i64 = mul.i64 %rows, %n_words
  br wloop(0:i64, %seed)
wloop(%wi: i64, %wst: i64):
  %wst2: i64 = call xorshift(%wst)
  %woff: i64 = shl.i64 %wi, 2:i64
  %wp: ptr = ptradd.ptr %w, %woff
  store32.i64 %wp, %wst2
  %wi2: i64 = add.i64 %wi, 1:i64
  %wmore: bool = lt.i64 %wi2, %tot_w
  br %wmore, wloop(%wi2, %wst2), sloop_init(%wst2)
sloop_init(%st_s: i64):
  %n_tiles: i64 = shr.i64 %k, 6:i64
  %tot_t: i64 = mul.i64 %rows, %n_tiles
  br sloop(0:i64, %st_s)
sloop(%ti: i64, %sst: i64):
  %sst2: i64 = call xorshift(%sst)
  %su: i64 = and.i64 %sst2, 127:i64
  %su1: i64 = add.i64 %su, 1:i64
  %suf: f32 = sitofp.f32 %su1
  %sc: f32 = mul.f32 %suf, 0.004:f32
  %soff: i64 = shl.i64 %ti, 1:i64
  %sp: ptr = ptradd.ptr %s16, %soff
  store16.f32 %sp, %sc
  %ti2: i64 = add.i64 %ti, 1:i64
  %tmore: bool = lt.i64 %ti2, %tot_t
  br %tmore, sloop(%ti2, %sst2), xloop_init(%sst2)
xloop_init(%st_x: i64):
  br xloop(0:i64, %st_x)
xloop(%xi: i64, %xst: i64):
  %xst2: i64 = call xorshift(%xst)
  %xu: i64 = and.i64 %xst2, 255:i64
  %xsg: i64 = sub.i64 %xu, 128:i64
  %xf0: f32 = sitofp.f32 %xsg
  %xf: f32 = mul.f32 %xf0, 0.01:f32
  %xoff: i64 = shl.i64 %xi, 2:i64
  %xp: ptr = ptradd.ptr %x, %xoff
  store.f32 %xp, %xf
  %xi2: i64 = add.i64 %xi, 1:i64
  %xmore: bool = lt.i64 %xi2, %k
  br %xmore, xloop(%xi2, %xst2), done(%xst2)
done(%s_out: i64):
  ret %s_out
}}

data K_SIZES: i64 [ 64, 128, 192, 256, 896 ]

fn main() -> i64 {{
entry:
  %w_buf: ptr = alloca 4096:i64
  %s_buf: ptr = alloca 256:i64
  %x_buf: ptr = alloca 4096:i64
  %ks: ptr = data K_SIZES
  %z_ref: f32 = call ref_q4_row(%w_buf, %s_buf, %x_buf, 0:i64)
  %z_avx: f32 = call avx2_q4_row(%w_buf, %s_buf, %x_buf, 0:i64)
  %z_diff: f32 = sub.f32 %z_ref, %z_avx
  %z_abs: f32 = abs.f32 %z_diff
  %z_bad: bool = gt.f32 %z_abs, 0.0001:f32
  br %z_bad, fail(40:i64), fuzz(0:i64, 0x123456789abcdef:i64)
fuzz(%it: i64, %st: i64):
  %kidx: i64 = rem.i64 %it, 5:i64
  %koff: i64 = mul.i64 %kidx, 8:i64
  %kp: ptr = ptradd.ptr %ks, %koff
  %k: i64 = load.i64 %kp
  %st2: i64 = call fill_bufs(%w_buf, %s_buf, %x_buf, 1:i64, %k, %st)
  %r_ref: f32 = call ref_q4_row(%w_buf, %s_buf, %x_buf, %k)
  %r_avx: f32 = call avx2_q4_row(%w_buf, %s_buf, %x_buf, %k)
  %diff: f32 = sub.f32 %r_ref, %r_avx
  %adiff: f32 = abs.f32 %diff
  %aref: f32 = abs.f32 %r_ref
  %mag: f32 = max.f32 1.0:f32, %aref
  %lim: f32 = mul.f32 %mag, {_fmt_f32(tol)}:f32
  %bad: bool = gt.f32 %adiff, %lim
  br %bad, fail(42:i64), fuzz_next(%it, %st2)
fuzz_next(%it2: i64, %st3: i64):
  %it3: i64 = add.i64 %it2, 1:i64
  %more: bool = lt.i64 %it3, {fuzz_iters}:i64
  br %more, fuzz(%it3, %st3), gpu_check(%st3)
gpu_check(%stg: i64):
  %st_end: i64 = call fill_bufs(%w_buf, %s_buf, %x_buf, 5:i64, 896:i64, %stg)
  %gout: ptr = alloca 64:i64
  %s5p: ptr = ptradd.ptr %gout, 20:i64
  store.f32 %s5p, -777.25:f32
  %s6p: ptr = ptradd.ptr %gout, 24:i64
  store.f32 %s6p, -777.25:f32
  %pc: ptr = alloca 128:i64
  %p0: ptr = ptradd.ptr %pc, 0:i64
  store.ptr %p0, %gout
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %w_buf
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %p2, %s_buf
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.ptr %p3, %x_buf
  %p4: ptr = ptradd.ptr %pc, 32:i64
  store.i64 %p4, 5:i64
  %p5: ptr = ptradd.ptr %pc, 40:i64
  store.i64 %p5, 896:i64
  %rc: i64 = cpu_dispatch k_rwt_q4_gemv, %pc, 2:i64, 1:i64, 1:i64
  %rc_bad: bool = ne.i64 %rc, 0:i64
  br %rc_bad, fail(43:i64), cmp_gpu(0:i64)
cmp_gpu(%r: i64):
  %woff: i64 = mul.i64 %r, 448:i64
  %rw: ptr = ptradd.ptr %w_buf, %woff
  %soff: i64 = mul.i64 %r, 28:i64
  %rs: ptr = ptradd.ptr %s_buf, %soff
  %refv: f32 = call ref_q4_row(%rw, %rs, %x_buf, 896:i64)
  %goff: i64 = shl.i64 %r, 2:i64
  %gp: ptr = ptradd.ptr %gout, %goff
  %gv: f32 = load.f32 %gp
  %gd: f32 = sub.f32 %refv, %gv
  %gad: f32 = abs.f32 %gd
  %gar: f32 = abs.f32 %refv
  %gmag: f32 = max.f32 1.0:f32, %gar
  %glim: f32 = mul.f32 %gmag, {_fmt_f32(tol)}:f32
  %gbad: bool = gt.f32 %gad, %glim
  br %gbad, fail(44:i64), cmp_next(%r)
cmp_next(%r2: i64):
  %r3: i64 = add.i64 %r2, 1:i64
  %rmore: bool = lt.i64 %r3, 5:i64
  br %rmore, cmp_gpu(%r3), check_sent
check_sent:
  %sv5: f32 = load.f32 %s5p
  %sd5: f32 = sub.f32 %sv5, -777.25:f32
  %sa5: f32 = abs.f32 %sd5
  %bad5: bool = gt.f32 %sa5, 0.0001:f32
  br %bad5, fail(45:i64), ok
ok:
  ret 0:i64
fail(%code: i64):
  ret %code
}}
"""
    spv_rep = validate_rig_spirv(
        f"kernel fn k_rwt_q4_gemv(%out: ptr, %w_q4: ptr, %scales_f16: ptr, %x: ptr, %rows: i64, %k: i64) -> void\n  workgroup [128, 1, 1]\n{{\n{kernel_body}\n}}\n",
        rigc_bin=rb,
        stem="k_rwt_q4_gemv",
        timeout_s=timeout_s,
    )

    with tempfile.TemporaryDirectory(prefix="rigtwin_rwt_") as tmp:
        td = Path(tmp)
        sp = td / "twin_rwt.rig"
        sp.write_text(prog, encoding="utf-8")
        bp = td / "twin_rwt_bin"
        comp = compile_rig(rb, sp, bp, stack_guard=True, timeout_s=timeout_s)
        if not comp.ok:
            return {
                "passed": False,
                "stage": "compile",
                "error": comp.stderr_raw[:500],
                "spirv": spv_rep.to_dict(),
            }
        run = run_sandboxed_binary(bp, td, timeout_s=timeout_s)
        return {
            "passed": run.ok and spv_rep.compile_ok and spv_rep.spirv_val_ok,
            "fuzz_iters": fuzz_iters,
            "k_sizes_tested": [64, 128, 192, 256, 896],
            "gpu_cpu_dispatch_shape": [5, 896],
            "compile_ms": round(comp.elapsed_ms, 3),
            "run_ms": round(run.elapsed_ms, 3),
            "exit_code": run.returncode,
            "spirv": spv_rep.to_dict(),
            "error": None if run.ok else f"exit={run.returncode} stderr={run.stderr.decode('utf-8', errors='replace')[:200]}",
        }
