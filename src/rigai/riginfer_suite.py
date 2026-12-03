"""RigInfer v0: First real multi-function quantized transformer micro-engine in Rig.

Contains:
- 9 interconnected Rig functions forming a 3-level dependency DAG:
    Layer 0 (6 leaf ops):
      riginfer_dequant_q8_vec, riginfer_vec_dot_f32, riginfer_rms_inv_scale,
      riginfer_rope_apply_pair, riginfer_relu2_gate_f32,
      riginfer_k_residual_add_f32 (SPIR-V GPU `kernel fn`)
    Layer 1 (2 composed ops):
      riginfer_rmsnorm_f32 (calls riginfer_rms_inv_scale)
      riginfer_q8_gemv_row (calls riginfer_dequant_q8_vec + riginfer_vec_dot_f32)
    Layer 2 (1 matrix op):
      riginfer_q8_gemv_mat (calls riginfer_q8_gemv_row)
- Independent exact FP32 numerical reference oracles for all 9 functions.
- Frontier-owned End-to-End Outer Acceptance Oracle composing all 9 functions into a
  quantized transformer forward step (RMSNorm -> RoPE -> Q8 GEMV gate/up -> ReLU^2 ->
  GPU Residual Add), guarding strictly against the Weak Oracle Trap.
- Hardware Timing Oracle using `rigc --profile-json` on the Ryzen 7 5800X.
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
from typing import Any

from rigai.oracles import OracleResult, _WRITE_BUF_BLOCKS
from rigai.oracles_v2 import _run_raw_bytes_driver
from rigai.oracles_v3 import (
    _close_float,
    _fmt_f32,
    make_f32_buf_oracle,
    make_kernel_oracle,
    register_oracle_v3,
)

RIGINFER_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "riginfer" / "riginfer_block.rig"


@dataclass(frozen=True)
class RigInferNodeSpec:
    fn_name: str
    check_name: str
    params: tuple[str, ...]
    ret: str
    effects: tuple[str, ...]
    is_kernel: bool
    deps: tuple[str, ...]
    concise_brief: str      # Used by System C (English Frontier outer spec -> Puny v0)
    detailed_contract: str  # Used by System B (Frontier hand-written WorkOrder)
    acceptance_desc: str
    formal_spec: str = ""   # Non-English RigSpec IR (Frontier -> Puny AST compiler)


# ---------------------------------------------------------------------------
# 1. Exact FP32 Numerical Unit Oracles for All 9 RigInfer Functions
# ---------------------------------------------------------------------------

def _make_dequant_q8_oracle() -> Any:
    """Oracle for `riginfer_dequant_q8_vec(%dst, %qs, %scale, %n) -> void`."""
    SENT = -777.25
    cases = [
        {"qs": [0, 1, 2, 127, 255, 254, 128, 10], "scale": 0.25, "n": 8},
        {"qs": [246, 251, 0, 5, 10, 20, 236, 127], "scale": 0.125, "n": 8},
        {"qs": [42, 200, 10, 11], "scale": 0.5, "n": 0},
        {"qs": [250, 10, 20, 30], "scale": 0.25, "n": 1},
        {"qs": [17, 200, 10, 11], "scale": 0.5, "n": -1},
        {"qs": [128, 127, 255, 1], "scale": 0.0625, "n": 4},
    ]

    def _ref(tc: dict[str, Any]) -> list[float]:
        out = [SENT] * len(tc["qs"])
        for i in range(tc["n"]):
            b = tc["qs"][i] & 0xFF
            s = b - 256 if b >= 128 else b
            out[i] = float(s) * float(tc["scale"])
        return out

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas: list[str] = []
        lines: list[str] = []
        expected_all: list[float] = []
        cursor = 0
        for ci, tc in enumerate(subset):
            qs = tc["qs"]
            m = len(qs)
            n = tc["n"]
            scale = tc["scale"]
            datas.append(f"data QS{ci}: u8 [ {', '.join(str(b & 0xFF) for b in qs)} ]")
            slot_len = m + 4
            base_off = cursor * 4
            work_off = (cursor + 2) * 4
            for s in range(slot_len):
                lines.append(f"  %sp{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s * 4}:i64")
                lines.append(f"  store.f32 %sp{ci}_{s}, {_fmt_f32(SENT)}:f32")
            lines.append(f"  %dst{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %qs{ci}: ptr = data QS{ci}")
            lines.append(f"  call riginfer_dequant_q8_vec(%dst{ci}, %qs{ci}, {_fmt_f32(scale)}:f32, {n}:i64)")
            expected_all.extend([SENT, SENT] + _ref(tc) + [SENT, SENT])
            cursor += slot_len
        out_bytes = cursor * 4
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{cursor}f", raw)
        for idx, (got, exp) in enumerate(zip(vals, expected_all)):
            if not _close_float(got, exp, 1e-4):
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"riginfer_dequant_q8_vec slot {idx}: got {got:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(subset)} Q8 dequant cases matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-dequant-q8", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            cur = 0
            for ci, tc in enumerate(cases):
                span = len(tc["qs"]) + 4
                if cur <= inp["slot"] < cur + span:
                    return _run_subset([cases[ci]], f"riginfer-dequant-q8-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
                cur += span
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_rope_oracle() -> Any:
    """Oracle for `riginfer_rope_apply_pair(%x, %cos_t, %sin_t, %half_dim) -> void`."""
    SENT = -777.25
    cases = [
        {
            "x": [1.0, 2.0, 3.0, -4.0, 0.5, -1.5, 2.5, 0.25],
            "cos": [1.0, 0.0, 0.6, -0.8],
            "sin": [0.0, 1.0, 0.8, 0.6],
            "half_dim": 4,
        },
        {
            "x": [-2.0, 5.0, 1.5, -0.5],
            "cos": [0.8, -0.6],
            "sin": [0.6, 0.8],
            "half_dim": 2,
        },
        {
            "x": [9.0, 8.0],
            "cos": [0.5],
            "sin": [0.5],
            "half_dim": 0,
        },
        {
            "x": [3.0, -4.0],
            "cos": [0.6],
            "sin": [0.8],
            "half_dim": 1,
        },
        {
            "x": [9.0, 8.0],
            "cos": [0.5],
            "sin": [0.5],
            "half_dim": -1,
        },
    ]

    def _ref(tc: dict[str, Any]) -> list[float]:
        x = list(tc["x"])
        for i in range(tc["half_dim"]):
            x0, x1 = x[2 * i], x[2 * i + 1]
            c, s = tc["cos"][i], tc["sin"][i]
            x[2 * i] = x0 * c - x1 * s
            x[2 * i + 1] = x0 * s + x1 * c
        return x

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas: list[str] = []
        lines: list[str] = []
        expected_all: list[float] = []
        cursor = 0
        for ci, tc in enumerate(subset):
            x = tc["x"]
            m = len(x)
            datas.append(f"data X{ci}: f32 [ {', '.join(_fmt_f32(v) for v in x)} ]")
            datas.append(f"data C{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['cos'])} ]")
            datas.append(f"data S{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['sin'])} ]")
            slot_len = m + 4
            base_off = cursor * 4
            work_off = (cursor + 2) * 4
            for s in range(slot_len):
                lines.append(f"  %sp{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s * 4}:i64")
                lines.append(f"  store.f32 %sp{ci}_{s}, {_fmt_f32(SENT)}:f32")
            lines.append(f"  %wx{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %ix{ci}: ptr = data X{ci}")
            for j in range(m):
                lines.append(f"  %lp{ci}_{j}: ptr = ptradd.ptr %ix{ci}, {j * 4}:i64")
                lines.append(f"  %lv{ci}_{j}: f32 = load.f32 %lp{ci}_{j}")
                lines.append(f"  %dp{ci}_{j}: ptr = ptradd.ptr %wx{ci}, {j * 4}:i64")
                lines.append(f"  store.f32 %dp{ci}_{j}, %lv{ci}_{j}")
            lines.append(f"  %cc{ci}: ptr = data C{ci}")
            lines.append(f"  %ss{ci}: ptr = data S{ci}")
            lines.append(f"  call riginfer_rope_apply_pair(%wx{ci}, %cc{ci}, %ss{ci}, {tc['half_dim']}:i64)")
            expected_all.extend([SENT, SENT] + _ref(tc) + [SENT, SENT])
            cursor += slot_len
        out_bytes = cursor * 4
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{cursor}f", raw)
        for idx, (got, exp) in enumerate(zip(vals, expected_all)):
            if not _close_float(got, exp, 1e-4):
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"riginfer_rope_apply_pair slot {idx}: got {got:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(subset)} RoPE cases matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-rope-apply-pair", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            cur = 0
            for ci, tc in enumerate(cases):
                span = len(tc["x"]) + 4
                if cur <= inp["slot"] < cur + span:
                    return _run_subset([cases[ci]], f"riginfer-rope-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
                cur += span
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_rmsnorm_oracle() -> Any:
    """Oracle for `riginfer_rmsnorm_f32(%dst, %x, %weight, %n, %eps) -> void`."""
    SENT = -777.25
    cases = [
        {"x": [1.0, -2.0, 3.0, -4.0], "w": [0.5, 1.5, 2.0, -1.0], "n": 4, "eps": 1e-5},
        {"x": [0.5, 0.5, 0.5, 0.5, -1.0, 2.0, -0.5, 1.5], "w": [1.0, 2.0, 0.5, 1.0, 1.5, 0.25, 2.0, 1.0], "n": 8, "eps": 1e-4},
        {"x": [2.5], "w": [-1.5], "n": 1, "eps": 0.25},
        {"x": [3.0, 4.0], "w": [1.0, 1.0], "n": 0, "eps": 1e-5},
        {"x": [3.0, 4.0], "w": [1.0, 1.0], "n": -1, "eps": 1e-5},
    ]

    def _ref(tc: dict[str, Any]) -> list[float]:
        n = tc["n"]
        if n <= 0:
            return [SENT] * len(tc["x"])
        ms = sum(v * v for v in tc["x"][:n]) / float(n)
        inv = 1.0 / math.sqrt(ms + tc["eps"])
        return [tc["x"][i] * inv * tc["w"][i] for i in range(n)] + [SENT] * (len(tc["x"]) - n)

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas, lines, expected_all = [], [], []
        cursor = 0
        for ci, tc in enumerate(subset):
            m = len(tc["x"])
            datas.append(f"data X{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['x'])} ]")
            datas.append(f"data W{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['w'])} ]")
            slot_len = m + 4
            base_off = cursor * 4
            work_off = (cursor + 2) * 4
            for s in range(slot_len):
                lines.append(f"  %sp{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s * 4}:i64")
                lines.append(f"  store.f32 %sp{ci}_{s}, {_fmt_f32(SENT)}:f32")
            lines.append(f"  %dst{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %px{ci}: ptr = data X{ci}")
            lines.append(f"  %pw{ci}: ptr = data W{ci}")
            lines.append(f"  call riginfer_rmsnorm_f32(%dst{ci}, %px{ci}, %pw{ci}, {tc['n']}:i64, {_fmt_f32(tc['eps'])}:f32)")
            expected_all.extend([SENT, SENT] + _ref(tc) + [SENT, SENT])
            cursor += slot_len
        out_bytes = cursor * 4
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{cursor}f", raw)
        for idx, (got, exp) in enumerate(zip(vals, expected_all)):
            if not _close_float(got, exp, 1e-4):
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"riginfer_rmsnorm_f32 slot {idx}: got {got:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(subset)} RMSNorm cases matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-rmsnorm-f32", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            cur = 0
            for ci, tc in enumerate(cases):
                span = len(tc["x"]) + 4
                if cur <= inp["slot"] < cur + span:
                    return _run_subset([cases[ci]], f"riginfer-rmsnorm-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
                cur += span
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_q8_gemv_row_oracle() -> Any:
    """Oracle for `riginfer_q8_gemv_row(%w_q8, %scale, %x, %scratch, %k) -> f32`."""
    cases = [
        {"w": [2, 254, 4, 252, 1, 0, 3, 255], "scale": 0.25, "x": [1.0, 2.0, -1.0, 0.5, 4.0, -3.0, 2.0, 1.5], "k": 8},
        {"w": [10, 246, 20, 236], "scale": 0.1, "x": [0.5, -0.5, 1.0, -1.0], "k": 4},
        {"w": [250], "scale": 0.5, "x": [3.0], "k": 1},
        {"w": [5, 5], "scale": 1.0, "x": [2.0, 3.0], "k": 0},
        {"w": [5, 5], "scale": 1.0, "x": [2.0, 3.0], "k": -1},
    ]

    def _ref(tc: dict[str, Any]) -> float:
        acc = 0.0
        for i in range(tc["k"]):
            b = tc["w"][i] & 0xFF
            s = b - 256 if b >= 128 else b
            acc += (float(s) * float(tc["scale"])) * float(tc["x"][i])
        return acc

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas, lines = [], []
        out_bytes = len(subset) * 4
        for ci, tc in enumerate(subset):
            datas.append(f"data W{ci}: u8 [ {', '.join(str(b & 0xFF) for b in tc['w'])} ]")
            datas.append(f"data X{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['x'])} ]")
            lines.append(f"  %pw{ci}: ptr = data W{ci}")
            lines.append(f"  %px{ci}: ptr = data X{ci}")
            lines.append(f"  %r{ci}: f32 = call riginfer_q8_gemv_row(%pw{ci}, {_fmt_f32(tc['scale'])}:f32, %px{ci}, %scr, {tc['k']}:i64)")
            lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ci * 4}:i64")
            lines.append(f"  store.f32 %op{ci}, %r{ci}")
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
  %scr: ptr = alloca 256:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{len(subset)}f", raw)
        for idx, tc in enumerate(subset):
            exp = _ref(tc)
            if not _close_float(vals[idx], exp, 1e-4):
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, len(subset),
                    f"riginfer_q8_gemv_row case {idx}: got {vals[idx]:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"case": idx}, exp, float(vals[idx]),
                )
        return OracleResult(check_name, True, elapsed_ms, len(subset), len(subset), f"All {len(subset)} Q8 GEMV row cases matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-q8-gemv-row", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("case"), int):
            ci = inp["case"]
            if 0 <= ci < len(cases):
                return _run_subset([cases[ci]], f"riginfer-q8-row-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_q8_gemv_mat_oracle() -> Any:
    """Oracle for `riginfer_q8_gemv_mat(%out, %w_q8, %scales, %x, %rows, %cols) -> void`."""
    SENT = -777.25
    cases = [
        {
            "w": [
                2, 254, 4, 252,
                1, 1, 1, 1,
                255, 2, 253, 4,
            ],
            "scales": [0.25, 0.5, 0.125],
            "x": [1.0, -2.0, 3.0, -4.0],
            "rows": 3,
            "cols": 4,
        },
        {
            "w": [10, 246, 0, 5, 251, 3, 253, 1, 2, 4, 6, 8, 254, 252, 250, 248],
            "scales": [0.1, 0.25],
            "x": [0.5, 1.0, -1.5, 2.0, -0.5, 0.25, 1.5, -2.0],
            "rows": 2,
            "cols": 8,
        },
        {
            "w": [253, 5, 252],
            "scales": [0.5],
            "x": [2.0, -1.0, 0.5],
            "rows": 1,
            "cols": 3,
        },
        {
            "w": [1, 2, 3, 4],
            "scales": [1.0],
            "x": [1.0, 1.0, 1.0, 1.0],
            "rows": 0,
            "cols": 4,
        },
        {
            "w": [1, 2, 3, 4],
            "scales": [1.0],
            "x": [1.0, 1.0, 1.0, 1.0],
            "rows": -1,
            "cols": 4,
        },
    ]

    def _ref(tc: dict[str, Any]) -> list[float]:
        rows, cols = tc["rows"], tc["cols"]
        if rows <= 0:
            return []
        out = []
        for r in range(rows):
            acc = 0.0
            sc = tc["scales"][r]
            for c in range(cols):
                b = tc["w"][r * cols + c] & 0xFF
                s = b - 256 if b >= 128 else b
                acc += (float(s) * sc) * tc["x"][c]
            out.append(acc)
        return out

    def _run_subset(subset: list[dict[str, Any]], check_name: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas, lines, expected_all = [], [], []
        cursor = 0
        for ci, tc in enumerate(subset):
            rows, cols = tc["rows"], tc["cols"]
            m = max(1, rows)
            datas.append(f"data WM{ci}: u8 [ {', '.join(str(b & 0xFF) for b in tc['w'])} ]")
            datas.append(f"data SM{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['scales'])} ]")
            datas.append(f"data XM{ci}: f32 [ {', '.join(_fmt_f32(v) for v in tc['x'])} ]")
            slot_len = m + 4
            base_off = cursor * 4
            work_off = (cursor + 2) * 4
            for s in range(slot_len):
                lines.append(f"  %sp{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s * 4}:i64")
                lines.append(f"  store.f32 %sp{ci}_{s}, {_fmt_f32(SENT)}:f32")
            lines.append(f"  %dst{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %wm{ci}: ptr = data WM{ci}")
            lines.append(f"  %sm{ci}: ptr = data SM{ci}")
            lines.append(f"  %xm{ci}: ptr = data XM{ci}")
            lines.append(f"  call riginfer_q8_gemv_mat(%dst{ci}, %wm{ci}, %sm{ci}, %xm{ci}, {rows}:i64, {cols}:i64)")
            ref_vals = _ref(tc)
            padded = ref_vals + [SENT] * (m - len(ref_vals))
            expected_all.extend([SENT, SENT] + padded + [SENT, SENT])
            cursor += slot_len
        out_bytes = cursor * 4
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(
            check_name, driver, out_bytes, rigc_bin, patched, fname, timeout_s
        )
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{cursor}f", raw)
        for idx, (got, exp) in enumerate(zip(vals, expected_all)):
            if not _close_float(got, exp, 1e-4):
                return OracleResult(
                    check_name, False, elapsed_ms, idx + 1, cursor,
                    f"riginfer_q8_gemv_mat slot {idx}: got {got:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(check_name, True, elapsed_ms, cursor, cursor, f"All {len(subset)} Q8 GEMV mat cases matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, "riginfer-q8-gemv-mat", rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            cur = 0
            for ci, tc in enumerate(cases):
                span = max(1, tc["rows"]) + 4
                if cur <= inp["slot"] < cur + span:
                    return _run_subset([cases[ci]], f"riginfer-q8-mat-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
                cur += span
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def register_riginfer_oracles() -> None:
    """Register all 9 independent RigInfer unit oracles into `ORACLE_REGISTRY`."""
    register_oracle_v3("riginfer-dequant-q8", _make_dequant_q8_oracle())

    register_oracle_v3(
        "riginfer-vec-dot-f32",
        make_f32_buf_oracle(
            "riginfer-vec-dot-f32",
            "riginfer_vec_dot_f32",
            "dot_f32",
            [
                {"a": [1.0, -2.0, 3.0, 4.0], "b": [0.5, 1.5, -2.0, 0.25], "n": 4},
                {"a": [0.25, -0.5, 1.25, 2.0, -1.0, 3.5, 0.5, -2.5], "b": [2.0, 4.0, -1.0, 0.5, 1.0, -0.5, 3.0, 1.0], "n": 8},
                {"a": [3.5], "b": [-2.0], "n": 1},
                {"a": [5.0, 6.0], "b": [7.0, 8.0], "n": 0},
                {"a": [5.0, 6.0], "b": [7.0, 8.0], "n": -1},
            ],
            lambda tc: sum(tc["a"][i] * tc["b"][i] for i in range(max(0, tc["n"]))),
        ),
    )

    register_oracle_v3(
        "riginfer-rms-inv-scale",
        make_f32_buf_oracle(
            "riginfer-rms-inv-scale",
            "riginfer_rms_inv_scale",
            "reduce_f32",
            [
                {"a": [1.0, -2.0, 3.0, -4.0], "n": 4, "extra_f32": (1e-5,)},
                {"a": [0.5, 0.5, 0.5, 0.5, -1.0, 2.0, -0.5, 1.5], "n": 8, "extra_f32": (1e-4,)},
                {"a": [0.0, 0.0, 0.0, 0.0], "n": 4, "extra_f32": (0.25,)},
                {"a": [2.0], "n": 1, "extra_f32": (0.0,)},
                {"a": [1.0, 2.0], "n": 0, "extra_f32": (1e-5,)},
                {"a": [1.0, 2.0], "n": -1, "extra_f32": (1e-5,)},
            ],
            lambda tc: (
                0.0
                if tc["n"] <= 0
                else 1.0 / math.sqrt(sum(v * v for v in tc["a"][: tc["n"]]) / float(tc["n"]) + tc["extra_f32"][0])
            ),
        ),
    )

    register_oracle_v3("riginfer-rope-apply-pair", _make_rope_oracle())

    register_oracle_v3(
        "riginfer-relu2-gate-f32",
        make_f32_buf_oracle(
            "riginfer-relu2-gate-f32",
            "riginfer_relu2_gate_f32",
            "dst_a_b_n",
            [
                {"a": [-2.0, 0.0, 1.5, 3.0, -0.5, 2.0, 0.5, -4.0], "b": [5.0, 7.0, 2.0, -1.0, 3.0, 0.5, 4.0, 9.0], "n": 8},
                {"a": [2.0, -1.0, 0.5, 4.0], "b": [3.0, 10.0, -2.0, 0.25], "n": 4},
                {"a": [2.5], "b": [-3.0], "n": 1},
                {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0], "n": 0},
                {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0], "n": -1},
            ],
            lambda tc: [
                (max(0.0, tc["a"][i]) ** 2) * tc["b"][i] if i < tc["n"] else -777.25
                for i in range(len(tc["a"]))
            ],
        ),
    )

    k_a = [float(i) * 0.5 - 3.0 for i in range(16)]
    k_b = [float(15 - i) * 0.25 + 1.0 for i in range(16)]
    register_oracle_v3(
        "riginfer-k-residual-add-f32",
        make_kernel_oracle(
            "riginfer-k-residual-add-f32",
            "riginfer_k_residual_add_f32",
            "f32",
            out_n=16,
            sentinel_tail=8,
            pc_args=[("out_buf", None), ("in_f32", k_a), ("in_f32", k_b), ("i64", 16)],
            grid=(1, 1, 1),
            ref_out=[a + b for a, b in zip(k_a, k_b)],
        ),
    )

    register_oracle_v3("riginfer-rmsnorm-f32", _make_rmsnorm_oracle())
    register_oracle_v3("riginfer-q8-gemv-row", _make_q8_gemv_row_oracle())
    register_oracle_v3("riginfer-q8-gemv-mat", _make_q8_gemv_mat_oracle())


# Auto-register on import
register_riginfer_oracles()


# ---------------------------------------------------------------------------
# 2. Frontier-Owned End-to-End Outer Acceptance Oracle (Anti-Weak-Oracle-Trap)
# ---------------------------------------------------------------------------

def _outer_test_problem() -> dict[str, Any]:
    # Rectangular MLP (`dim=8`, `hidden=12`) hardened via §8.1 RigMutant so
    # `W_gate`/`W_up` (12x8) and `W_down` (8x12) immediately kill `%rows <-> %cols` swaps.
    dim = 8
    hidden = 12
    eps = 0.05  # Non-negligible eps so `+eps -> -eps` diverges >1e-3 in composed E2E output
    x = [0.75, -1.25, 0.5, 2.0, -0.5, 1.5, -0.25, 1.0]
    norm_w = [1.2, 0.8, 1.5, 0.9, 1.1, 0.7, 1.3, 1.0]
    cos_t = [1.0, 0.6, -0.8, 0.8]
    sin_t = [0.0, 0.8, 0.6, -0.6]
    # Deterministic signed int8 weight matrices: gate/up (12x8), down (8x12)
    w_gate_s8 = [((r * 7 + c * 5 - 19) % 25) - 12 for r in range(hidden) for c in range(dim)]
    w_up_s8 = [((r * 11 + c * 3 - 13) % 25) - 12 for r in range(hidden) for c in range(dim)]
    w_down_s8 = [((r * 5 + c * 9 - 17) % 25) - 12 for r in range(dim) for c in range(hidden)]
    s_gate = [0.05 * (1 + (r % 4)) for r in range(hidden)]
    s_up = [0.04 * (1 + ((r + 2) % 4)) for r in range(hidden)]
    s_down = [0.03 * (1 + ((r + 1) % 3)) for r in range(dim)]

    # Exact Python FP32 reference of full composed forward step
    ms = sum(v * v for v in x) / float(dim)
    inv_rms = 1.0 / math.sqrt(ms + eps)
    h = [x[i] * inv_rms * norm_w[i] for i in range(dim)]
    for i in range(dim // 2):
        h0, h1 = h[2 * i], h[2 * i + 1]
        c, s = cos_t[i], sin_t[i]
        h[2 * i] = h0 * c - h1 * s
        h[2 * i + 1] = h0 * s + h1 * c
    gate = [
        sum((w_gate_s8[r * dim + c] * s_gate[r]) * h[c] for c in range(dim))
        for r in range(hidden)
    ]
    up = [
        sum((w_up_s8[r * dim + c] * s_up[r]) * h[c] for c in range(dim))
        for r in range(hidden)
    ]
    ffn_h = [(max(0.0, gate[i]) ** 2) * up[i] for i in range(hidden)]
    ffn = [
        sum((w_down_s8[r * hidden + c] * s_down[r]) * ffn_h[c] for c in range(hidden))
        for r in range(dim)
    ]
    out = [x[i] + ffn[i] for i in range(dim)]

    return {
        "dim": dim,
        "hidden": hidden,
        "eps": eps,
        "x": x,
        "norm_w": norm_w,
        "cos_t": cos_t,
        "sin_t": sin_t,
        "w_gate_u8": [v & 0xFF for v in w_gate_s8],
        "w_up_u8": [v & 0xFF for v in w_up_s8],
        "w_down_u8": [v & 0xFF for v in w_down_s8],
        "s_gate": s_gate,
        "s_up": s_up,
        "s_down": s_down,
        "expected_out": out,
    }


def _build_outer_driver(fname: str, prob: dict[str, Any], *, iters: int = 1, write_output: bool = True) -> str:
    dim = prob["dim"]
    hidden = prob["hidden"]
    half_dim = dim // 2
    sent = -999.5
    poison = [113.5, -227.25, 331.5, -443.25]
    out_elems = dim + 4
    out_bytes = out_elems * 4
    loop_setup = ""
    loop_tail = ""
    if iters > 1:
        loop_setup = f"  br bench_loop(0:i64)\nbench_loop(%bi: i64):\n"
        loop_tail = (
            f"  %bi2: i64 = add.i64 %bi, 1:i64\n"
            f"  %bmore: bool = lt.i64 %bi2, {iters}:i64\n"
            f"  br %bmore, bench_loop(%bi2), after_bench\nafter_bench:\n"
        )
    end_block = (
        f"  br write_out(0:i64)\n{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes)}"
        if write_output
        else "  ret 0:i64"
    )
    # Flank read-only buffers with non-zero poison floats so OOB reads immediately corrupt E2E output
    x_pad = poison + list(prob["x"]) + poison
    nw_pad = poison + list(prob["norm_w"]) + poison
    return f"""import "std/kcpu.rig"
import "{fname}"

data X_IN: f32 [ {', '.join(_fmt_f32(v) for v in x_pad)} ]
data NORM_W: f32 [ {', '.join(_fmt_f32(v) for v in nw_pad)} ]
data COS_T: f32 [ {', '.join(_fmt_f32(v) for v in prob['cos_t'])} ]
data SIN_T: f32 [ {', '.join(_fmt_f32(v) for v in prob['sin_t'])} ]
data W_GATE: u8 [ {', '.join(str(b) for b in prob['w_gate_u8'])} ]
data W_UP: u8 [ {', '.join(str(b) for b in prob['w_up_u8'])} ]
data W_DOWN: u8 [ {', '.join(str(b) for b in prob['w_down_u8'])} ]
data S_GATE: f32 [ {', '.join(_fmt_f32(v) for v in prob['s_gate'])} ]
data S_UP: f32 [ {', '.join(_fmt_f32(v) for v in prob['s_up'])} ]
data S_DOWN: f32 [ {', '.join(_fmt_f32(v) for v in prob['s_down'])} ]

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {out_bytes}:i64
  %h_raw: ptr = alloca {(dim + 8) * 4}:i64
  %h: ptr = ptradd.ptr %h_raw, 16:i64
  %gate: ptr = alloca {(hidden + 4) * 4}:i64
  %up: ptr = alloca {(hidden + 4) * 4}:i64
  %ffn_h: ptr = alloca {(hidden + 4) * 4}:i64
  %ffn: ptr = alloca {(dim + 4) * 4}:i64
  %pc: ptr = alloca 128:i64
  %px_raw: ptr = data X_IN
  %px: ptr = ptradd.ptr %px_raw, 16:i64
  %pw_raw: ptr = data NORM_W
  %pw: ptr = ptradd.ptr %pw_raw, 16:i64
  %pcos: ptr = data COS_T
  %psin: ptr = data SIN_T
  %pwg: ptr = data W_GATE
  %pwu: ptr = data W_UP
  %pwd: ptr = data W_DOWN
  %psg: ptr = data S_GATE
  %psu: ptr = data S_UP
  %psd: ptr = data S_DOWN
  %hp0: ptr = ptradd.ptr %h_raw, 12:i64
  store.f32 %hp0, 113.5:f32
  %hp1: ptr = ptradd.ptr %h, {dim * 4}:i64
  store.f32 %hp1, -227.25:f32
  %s0: ptr = ptradd.ptr %buf, {dim * 4}:i64
  store.f32 %s0, {_fmt_f32(sent)}:f32
  %s1: ptr = ptradd.ptr %buf, {(dim + 1) * 4}:i64
  store.f32 %s1, {_fmt_f32(sent)}:f32
  %s2: ptr = ptradd.ptr %buf, {(dim + 2) * 4}:i64
  store.f32 %s2, {_fmt_f32(sent)}:f32
  %s3: ptr = ptradd.ptr %buf, {(dim + 3) * 4}:i64
  store.f32 %s3, {_fmt_f32(sent)}:f32
  %pc0: ptr = ptradd.ptr %pc, 0:i64
  store.ptr %pc0, %buf
  %pc1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %pc1, %px
  %pc2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %pc2, %ffn
  %pc3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %pc3, {dim}:i64
{loop_setup}  call riginfer_rmsnorm_f32(%h, %px, %pw, {dim}:i64, {_fmt_f32(prob['eps'])}:f32)
  call riginfer_rope_apply_pair(%h, %pcos, %psin, {half_dim}:i64)
  call riginfer_q8_gemv_mat(%gate, %pwg, %psg, %h, {hidden}:i64, {dim}:i64)
  call riginfer_q8_gemv_mat(%up, %pwu, %psu, %h, {hidden}:i64, {dim}:i64)
  call riginfer_relu2_gate_f32(%ffn_h, %gate, %up, {hidden}:i64)
  call riginfer_q8_gemv_mat(%ffn, %pwd, %psd, %ffn_h, {dim}:i64, {hidden}:i64)
  %kst: i64 = cpu_dispatch riginfer_k_residual_add_f32, %pc, 1:i64, 1:i64, 1:i64
{loop_tail}  %kok: bool = eq.i64 %kst, 0:i64
  br %kok, ok_out, fail_k
ok_out:
{end_block}
fail_k:
  ret 2:i64
}}
"""


def run_riginfer_outer_oracle(
    rigc_bin: Path,
    module_path: Path,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run the Frontier-owned End-to-End Composed RigInfer Forward-Block Acceptance Oracle."""
    prob = _outer_test_problem()
    sent = -999.5
    out_elems = prob["dim"] + 4
    out_bytes = out_elems * 4
    driver = _build_outer_driver(module_path.name, prob, iters=1, write_output=True)
    raw, err, elapsed_ms = _run_raw_bytes_driver(
        "riginfer-outer-e2e", driver, out_bytes, rigc_bin, module_path, module_path.name, timeout_s
    )
    if err is not None:
        return {
            "passed": False,
            "elapsed_ms": round(elapsed_ms, 2),
            "error": err.summary,
            "max_abs_err": None,
        }
    assert raw is not None
    got = list(struct.unpack(f"<{out_elems}f", raw))
    exp = prob["expected_out"] + [sent] * 4
    max_err = max(abs(a - b) for a, b in zip(got, exp))
    for i, (a, b) in enumerate(zip(got, exp)):
        if not _close_float(a, b, 1e-3):
            return {
                "passed": False,
                "elapsed_ms": round(elapsed_ms, 2),
                "error": f"Outer E2E mismatch at slot {i}: got {a:.6g}, expected {b:.6g}",
                "max_abs_err": round(max_err, 8),
                "got": [round(v, 5) for v in got[: prob["dim"]]],
                "expected": [round(v, 5) for v in prob["expected_out"]],
            }
    return {
        "passed": True,
        "elapsed_ms": round(elapsed_ms, 2),
        "max_abs_err": round(max_err, 8),
        "output_vector": [round(v, 5) for v in got[: prob["dim"]]],
    }


def run_riginfer_hardware_profile(
    rigc_bin: Path,
    module_path: Path,
    *,
    iters: int = 20000,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Run 5800X Hardware Timing Oracle via `rigc --profile-json` over `iters` composed forward steps."""
    prob = _outer_test_problem()
    driver = _build_outer_driver(module_path.name, prob, iters=iters, write_output=False)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="riginfer_prof_") as tmp:
        td = Path(tmp)
        (td / module_path.name).write_bytes(module_path.read_bytes())
        drv_path = td / "_prof_outer.rig"
        drv_path.write_text(driver, encoding="utf-8")
        proc = subprocess.run(
            [str(rigc_bin), "--profile-json", str(drv_path), "-o", str(td / "_prof_bin")],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    wall_host_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip(), "wall_host_ms": round(wall_host_ms, 2)}
    prof: dict[str, Any] | None = None
    for ln in reversed(proc.stdout.splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                prof = json.loads(s)
                break
            except json.JSONDecodeError:
                pass
    if prof is None:
        return {"ok": False, "error": f"No profile JSON: {proc.stdout!r}"}
    wall_ns = int(prof.get("wall_ns") or 0)
    counters = prof.get("counters") or {}
    derived = prof.get("derived") or {}
    us_per_step = (wall_ns / 1000.0) / max(1, iters) if wall_ns > 0 else None
    steps_per_sec = (iters / (wall_ns / 1e9)) if wall_ns > 0 else None
    return {
        "ok": prof.get("exit") == 0,
        "iters": iters,
        "wall_ns": wall_ns,
        "us_per_step": round(us_per_step, 3) if us_per_step is not None else None,
        "steps_per_sec": round(steps_per_sec, 1) if steps_per_sec is not None else None,
        "cycles": counters.get("cycles"),
        "instructions": counters.get("instructions"),
        "ipc": round(float(derived["ipc"]), 3) if derived.get("ipc") is not None else None,
        "l1d_miss_rate": derived.get("l1d_miss_rate"),
        "branch_miss_rate": derived.get("branch_miss_rate"),
    }


# ---------------------------------------------------------------------------
# 3. Node Specifications (Concise Frontier Outer Spec vs Detailed WorkOrders)
# ---------------------------------------------------------------------------

RIGINFER_NODE_SPECS: tuple[RigInferNodeSpec, ...] = (
    RigInferNodeSpec(
        fn_name="riginfer_dequant_q8_vec",
        check_name="riginfer-dequant-q8",
        params=("ptr", "ptr", "f32", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="Dequantize n signed int8 bytes from qs[i] (u8 sign-extended via shl 56/sar 56) * scale into f32 dst[i]; no-op if n <= 0.",
        detailed_contract=(
            "Dequantize `%n` signed 8-bit integers stored as bytes at `%qs` into 32-bit floats at `%dst`. "
            "If `%n <= 0`, return immediately without writing memory. "
            "For each `i` in `0 .. n-1`: load byte `b = load8.i64 (%qs + i)`, sign-extend the low 8 bits to `i64` "
            "using `shl.i64 %b, 56:i64` then `sar.i64 ..., 56:i64`, convert to `f32` via `sitofp.f32`, multiply by `%scale`, "
            "and store via `store.f32` at `%dst + i * 4`."
        ),
        acceptance_desc="Verified on positive/negative (-128..127) bytes, n=0, and sentinel guards.",
        formal_spec=(
            "@fn riginfer_dequant_q8_vec(dst:f32*, qs:i8*, scale:f32, n:i64) -> void\n"
            "  if n<=0: ret\n"
            "  for i in 0..n: dst[i]=f32(qs[i])*scale"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_vec_dot_f32",
        check_name="riginfer-vec-dot-f32",
        params=("ptr", "ptr", "i64"),
        ret="f32",
        effects=("pure",),
        is_kernel=False,
        deps=(),
        concise_brief="Return FP32 dot product sum_{i=0}^{n-1} a[i]*b[i] using fma.f32; return 0.0:f32 if n <= 0.",
        detailed_contract=(
            "Compute the FP32 dot product of two contiguous `f32` arrays `%a` and `%b` of length `%n` (stride 4 bytes). "
            "If `%n <= 0`, return `0.0:f32`. Otherwise accumulate `acc = fma.f32 a[i], b[i], acc` for `i` in `0 .. n-1` and return `acc`."
        ),
        acceptance_desc="Verified on n=0, n=4, n=8 against FP32 reference (tol=1e-4).",
        formal_spec=(
            "@fn riginfer_vec_dot_f32(a:f32*, b:f32*, n:i64) -> f32 [pure]\n"
            "  if n<=0: ret 0.0\n"
            "  ret sum(i=0..n: fma(a[i],b[i]))"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_rms_inv_scale",
        check_name="riginfer-rms-inv-scale",
        params=("ptr", "i64", "f32"),
        ret="f32",
        effects=("pure",),
        is_kernel=False,
        deps=(),
        concise_brief="Return 1.0 / sqrt((sum_{i=0}^{n-1} x[i]^2) / float(n) + eps); return 0.0:f32 if n <= 0.",
        detailed_contract=(
            "Compute the inverse RMS scale of `%n` contiguous `f32` elements at `%x` (stride 4 bytes) with stabilizer `%eps`. "
            "If `%n <= 0`, return `0.0:f32`. Otherwise sum `x[i]*x[i]` (via `fma.f32`), divide by `sitofp.f32 %n`, "
            "add `%eps`, take `sqrt.f32`, and return `div.f32 1.0:f32, %rms`."
        ),
        acceptance_desc="Verified on n=0, 1, 4, 8 with eps=0, 1e-5, 1e-4 (tol=1e-4).",
        formal_spec=(
            "@fn riginfer_rms_inv_scale(x:f32*, n:i64, eps:f32) -> f32 [pure]\n"
            "  if n<=0: ret 0.0\n"
            "  ret 1.0/sqrt(sum(i=0..n: x[i]*x[i])/f32(n)+eps)"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_rope_apply_pair",
        check_name="riginfer-rope-apply-pair",
        params=("ptr", "ptr", "ptr", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="Apply in-place RoPE rotation to interleaved f32 pairs (x[2i], x[2i+1]) using cos_t[i], sin_t[i] for i in [0, half_dim).",
        detailed_contract=(
            "Apply Rotary Position Embedding in-place to `%half_dim` interleaved `f32` pairs in `%x`. "
            "If `%half_dim <= 0`, return immediately. For each `i` in `0 .. half_dim-1`: "
            "load `x0 = x[2*i]` (byte offset `i*8`), `x1 = x[2*i + 1]` (byte offset `i*8 + 4`), "
            "`c = cos_t[i]` (byte offset `i*4`), `s = sin_t[i]` (byte offset `i*4`). "
            "Compute `y0 = x0*c - x1*s` and `y1 = x0*s + x1*c`, and store `y0` at `x[2*i]` and `y1` at `x[2*i + 1]`."
        ),
        acceptance_desc="Verified on half_dim=0, 2, 4 with sentinel guards (tol=1e-4).",
        formal_spec=(
            "@fn riginfer_rope_apply_pair(x:f32*, cos_t:f32*, sin_t:f32*, half_dim:i64) -> void\n"
            "  if half_dim<=0: ret\n"
            "  for i in 0..half_dim: a,b=x[2*i],x[2*i+1]; c,s=cos_t[i],sin_t[i]; x[2*i],x[2*i+1]=a*c-b*s,a*s+b*c"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_relu2_gate_f32",
        check_name="riginfer-relu2-gate-f32",
        params=("ptr", "ptr", "ptr", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=(),
        concise_brief="For i in [0, n), store dst[i] = max(0.0, gate[i])^2 * up[i] (ReLU^2 gated FFN); no-op if n <= 0.",
        detailed_contract=(
            "Compute squared-ReLU gated activation into `%dst` from `%gate` and `%up` (`f32` arrays of length `%n`, stride 4 bytes). "
            "If `%n <= 0`, return immediately. For each `i` in `0 .. n-1`: "
            "`r = max.f32 gate[i], 0.0:f32`, `r2 = mul.f32 r, r`, `out = mul.f32 r2, up[i]`, and `store.f32` to `dst[i]`."
        ),
        acceptance_desc="Verified on negative/zero/positive gates, n=0, 4, 8 with sentinel guards.",
        formal_spec=(
            "@fn riginfer_relu2_gate_f32(dst:f32*, gate:f32*, up:f32*, n:i64) -> void\n"
            "  if n<=0: ret\n"
            "  for i in 0..n: dst[i]=max(0.0,gate[i])**2*up[i]"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_k_residual_add_f32",
        check_name="riginfer-k-residual-add-f32",
        params=("ptr", "ptr", "ptr", "i64"),
        ret="void",
        effects=(),
        is_kernel=True,
        deps=(),
        concise_brief="SPIR-V GPU kernel: i = global_id 0:i64; if i < n, out[i] = a[i] + b[i] (f32, stride 4).",
        detailed_contract=(
            "GPU compute kernel (`kernel fn`) computing elementwise `f32` residual addition `out[i] = a[i] + b[i]`. "
            "Read `%i: i64 = global_id 0:i64`. If `ge.i64 %i, %n` (or `lt.i64 %i, 0:i64`), return immediately without touching memory. "
            "Otherwise load `a[i]` and `b[i]` at byte offset `mul.i64 %i, 4:i64`, add via `add.f32`, and `store.f32` to `out[i]`."
        ),
        acceptance_desc="Verified via SPIR-V emit + cpu_dispatch on 16 elems + 8 sentinel guard floats.",
        formal_spec=(
            "@kernel riginfer_k_residual_add_f32(out:f32*, a:f32*, b:f32*, n:i64) -> void\n"
            "  i=gid(0); if i>=n: ret\n"
            "  out[i]=a[i]+b[i]"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_rmsnorm_f32",
        check_name="riginfer-rmsnorm-f32",
        params=("ptr", "ptr", "ptr", "i64", "f32"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=("riginfer_rms_inv_scale",),
        concise_brief="Call riginfer_rms_inv_scale(x, n, eps) -> inv; for i in [0, n), store dst[i] = x[i] * inv * weight[i]; no-op if n <= 0.",
        detailed_contract=(
            "Compute RMSNorm of `%x` (`%n` floats) with per-channel `%weight` into `%dst`. "
            "If `%n <= 0`, return immediately. Otherwise call `%inv: f32 = call riginfer_rms_inv_scale(%x, %n, %eps)`. "
            "Then for each `i` in `0 .. n-1`: load `x[i]` and `weight[i]` (stride 4 bytes), compute `(x[i] * inv) * weight[i]`, "
            "and store into `dst[i]`."
        ),
        acceptance_desc="Verified on n=0, 4, 8 calling riginfer_rms_inv_scale + sentinel guards.",
        formal_spec=(
            "@fn riginfer_rmsnorm_f32(dst:f32*, x:f32*, weight:f32*, n:i64, eps:f32) -> void\n"
            "  if n<=0: ret\n"
            "  inv=riginfer_rms_inv_scale(x,n,eps)\n"
            "  for i in 0..n: dst[i]=x[i]*inv*weight[i]"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_q8_gemv_row",
        check_name="riginfer-q8-gemv-row",
        params=("ptr", "f32", "ptr", "ptr", "i64"),
        ret="f32",
        effects=(),
        is_kernel=False,
        deps=("riginfer_dequant_q8_vec", "riginfer_vec_dot_f32"),
        concise_brief="Call riginfer_dequant_q8_vec(scratch, w_q8, scale, k), then return riginfer_vec_dot_f32(scratch, x, k).",
        detailed_contract=(
            "Compute one Q8_0 quantized GEMV row dot product of length `%k` using `%scratch` as temporary `f32` buffer. "
            "First call `call riginfer_dequant_q8_vec(%scratch, %w_q8, %scale, %k)`. "
            "Then return `%r: f32 = call riginfer_vec_dot_f32(%scratch, %x, %k)`."
        ),
        acceptance_desc="Verified on k=0, 4, 8 composing dequant + dot (tol=1e-4).",
        formal_spec=(
            "@fn riginfer_q8_gemv_row(w_q8:i8*, scale:f32, x:f32*, scratch:f32*, k:i64) -> f32\n"
            "  riginfer_dequant_q8_vec(scratch,w_q8,scale,k)\n"
            "  ret riginfer_vec_dot_f32(scratch,x,k)"
        ),
    ),
    RigInferNodeSpec(
        fn_name="riginfer_q8_gemv_mat",
        check_name="riginfer-q8-gemv-mat",
        params=("ptr", "ptr", "ptr", "ptr", "i64", "i64"),
        ret="void",
        effects=(),
        is_kernel=False,
        deps=("riginfer_q8_gemv_row",),
        concise_brief="Allocate stack scratch (alloca 1024:i64); for row r in [0, rows), compute out[r] = riginfer_q8_gemv_row(w_q8 + r*cols, scales[r], x, scratch, cols).",
        detailed_contract=(
            "Compute Q8_0 quantized matrix-vector product `out[0..rows-1]` where `%w_q8` stores `%rows * %cols` contiguous bytes "
            "(row `r` starts at byte offset `r * cols`) and `%scales` stores `%rows` `f32` per-row scales (offset `r * 4`). "
            "If `%rows <= 0`, return immediately. Allocate `%scr: ptr = alloca 1024:i64` in `entry:`. "
            "For each `r` in `0 .. rows-1`: compute row pointer `%rw = ptradd.ptr %w_q8, r*cols`, load `%sc = load.f32 (%scales + r*4)`, "
            "call `%val: f32 = call riginfer_q8_gemv_row(%rw, %sc, %x, %scr, %cols)`, and `store.f32` `%val` at `%out + r*4`."
        ),
        acceptance_desc="Verified on (3x4), (2x8), and (0x4) Q8 matrices + sentinel guards.",
        formal_spec=(
            "@fn riginfer_q8_gemv_mat(out:f32*, w_q8:i8*, scales:f32*, x:f32*, rows:i64, cols:i64) -> void\n"
            "  if rows<=0: ret\n"
            "  scr=alloca(1024)\n"
            "  for r in 0..rows: out[r]=riginfer_q8_gemv_row(w_q8+r*cols,scales[r],x,scr,cols)"
        ),
    ),
)

RIGINFER_NODE_MAP: dict[str, RigInferNodeSpec] = {s.fn_name: s for s in RIGINFER_NODE_SPECS}
RIGINFER_RIGSPEC_MODULE: str = "\n\n".join(s.formal_spec for s in RIGINFER_NODE_SPECS)
RIGINFER_RIGSPEC_DELTA_MODULE: str = (
    "@ptr f32*\n"
    "@riginfer_dequant_q8_vec [i8*:qs]\n"
    "if n<=0: ret\n"
    "for i in 0..n: dst[i]=f32(qs[i])*scale\n"
    "@riginfer_vec_dot_f32\n"
    "if n<=0: ret 0.0\n"
    "ret sum(i=0..n: fma(a[i],b[i]))\n"
    "@riginfer_rms_inv_scale\n"
    "if n<=0: ret 0.0\n"
    "ret 1.0/sqrt(sum(i=0..n: x[i]*x[i])/f32(n)+eps)\n"
    "@riginfer_rope_apply_pair\n"
    "if half_dim<=0: ret\n"
    "for i in 0..half_dim: a,b=x[2*i],x[2*i+1]; c,s=cos_t[i],sin_t[i]; x[2*i],x[2*i+1]=a*c-b*s,a*s+b*c\n"
    "@riginfer_relu2_gate_f32\n"
    "if n<=0: ret\n"
    "for i in 0..n: dst[i]=max(0.0,gate[i])**2*up[i]\n"
    "@riginfer_k_residual_add_f32\n"
    "i=gid(0); if i>=n: ret\n"
    "out[i]=a[i]+b[i]\n"
    "@riginfer_rmsnorm_f32\n"
    "if n<=0: ret\n"
    "inv=riginfer_rms_inv_scale(x,n,eps)\n"
    "for i in 0..n: dst[i]=x[i]*inv*weight[i]\n"
    "@riginfer_q8_gemv_row [i8*:w_q8]\n"
    "riginfer_dequant_q8_vec(scratch,w_q8,scale,k)\n"
    "ret riginfer_vec_dot_f32(scratch,x,k)\n"
    "@riginfer_q8_gemv_mat [i8*:w_q8]\n"
    "if rows<=0: ret\n"
    "scr=alloca(1024)\n"
    "for r in 0..rows: out[r]=riginfer_q8_gemv_row(w_q8+r*cols,scales[r],x,scr,cols)"
)


# ---------------------------------------------------------------------------
# 4. Reference Verified Rig Bodies (for tests & honest System A Frontier baseline)
# ---------------------------------------------------------------------------

RIGINFER_REFERENCE_BODIES: dict[str, str] = {
    "riginfer_dequant_q8_vec": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %qp: ptr = ptradd.ptr %qs, %i
  %raw: i64 = load8.i64 %qp
  %sh: i64 = shl.i64 %raw, 56:i64
  %sg: i64 = sar.i64 %sh, 56:i64
  %qf: f32 = sitofp.f32 %sg
  %val: f32 = mul.f32 %qf, %scale
  %doff: i64 = mul.i64 %i, 4:i64
  %dp: ptr = ptradd.ptr %dst, %doff
  store.f32 %dp, %val
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret""",
    "riginfer_vec_dot_f32": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done(0.0:f32), loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %acc2: f32 = fma.f32 %va, %vb, %acc
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %acc2), done(%acc2)
done(%r: f32):
  ret %r""",
    "riginfer_rms_inv_scale": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, loop(0:i64, 0.0:f32)
zero:
  ret 0.0:f32
loop(%i: i64, %sum: f32):
  %off: i64 = mul.i64 %i, 4:i64
  %px: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %px
  %sum2: f32 = fma.f32 %v, %v, %sum
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %sum2), finish(%sum2)
finish(%tot: f32):
  %nf: f32 = sitofp.f32 %n
  %mean: f32 = div.f32 %tot, %nf
  %me: f32 = add.f32 %mean, %eps
  %rms: f32 = sqrt.f32 %me
  %inv: f32 = div.f32 1.0:f32, %rms
  ret %inv""",
    "riginfer_rope_apply_pair": """entry:
  %empty: bool = le.i64 %half_dim, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %xoff0: i64 = mul.i64 %i, 8:i64
  %xoff1: i64 = add.i64 %xoff0, 4:i64
  %px0: ptr = ptradd.ptr %x, %xoff0
  %px1: ptr = ptradd.ptr %x, %xoff1
  %x0: f32 = load.f32 %px0
  %x1: f32 = load.f32 %px1
  %coff: i64 = mul.i64 %i, 4:i64
  %pc: ptr = ptradd.ptr %cos_t, %coff
  %ps: ptr = ptradd.ptr %sin_t, %coff
  %c: f32 = load.f32 %pc
  %s: f32 = load.f32 %ps
  %t0: f32 = mul.f32 %x0, %c
  %t1: f32 = mul.f32 %x1, %s
  %y0: f32 = sub.f32 %t0, %t1
  %t2: f32 = mul.f32 %x0, %s
  %y1: f32 = fma.f32 %x1, %c, %t2
  store.f32 %px0, %y0
  store.f32 %px1, %y1
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %half_dim
  br %more, loop(%i2), done
done:
  ret""",
    "riginfer_relu2_gate_f32": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %pg: ptr = ptradd.ptr %gate, %off
  %pu: ptr = ptradd.ptr %up, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %gv: f32 = load.f32 %pg
  %uv: f32 = load.f32 %pu
  %rel: f32 = max.f32 %gv, 0.0:f32
  %sq: f32 = mul.f32 %rel, %rel
  %outv: f32 = mul.f32 %sq, %uv
  store.f32 %pd, %outv
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret""",
    "riginfer_k_residual_add_f32": """entry:
  %i: i64 = global_id 0:i64
  %oob: bool = ge.i64 %i, %n
  br %oob, done, work
work:
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %po: ptr = ptradd.ptr %out, %off
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %s: f32 = add.f32 %va, %vb
  store.f32 %po, %s
  br done
done:
  ret""",
    "riginfer_rmsnorm_f32": """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, run
run:
  %inv: f32 = call riginfer_rms_inv_scale(%x, %n, %eps)
  br loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %px: ptr = ptradd.ptr %x, %off
  %pw: ptr = ptradd.ptr %weight, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %vx: f32 = load.f32 %px
  %vw: f32 = load.f32 %pw
  %sx: f32 = mul.f32 %vx, %inv
  %res: f32 = mul.f32 %sx, %vw
  store.f32 %pd, %res
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret""",
    "riginfer_q8_gemv_row": """entry:
  call riginfer_dequant_q8_vec(%scratch, %w_q8, %scale, %k)
  %res: f32 = call riginfer_vec_dot_f32(%scratch, %x, %k)
  ret %res""",
    "riginfer_q8_gemv_mat": """entry:
  %scr: ptr = alloca 1024:i64
  %empty: bool = le.i64 %rows, 0:i64
  br %empty, done, loop(0:i64)
loop(%r: i64):
  %woff: i64 = mul.i64 %r, %cols
  %rw: ptr = ptradd.ptr %w_q8, %woff
  %foff: i64 = mul.i64 %r, 4:i64
  %sp: ptr = ptradd.ptr %scales, %foff
  %sc: f32 = load.f32 %sp
  %val: f32 = call riginfer_q8_gemv_row(%rw, %sc, %x, %scr, %cols)
  %op: ptr = ptradd.ptr %out, %foff
  store.f32 %op, %val
  %r2: i64 = add.i64 %r, 1:i64
  %more: bool = lt.i64 %r2, %rows
  br %more, loop(%r2), done
done:
  ret""",
}
