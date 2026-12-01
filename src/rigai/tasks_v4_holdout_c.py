"""SEALED eval_holdout_v4 Part C: Strata 5-10 (multi_std=16, num_quant=16, repair_compile=12, repair_semantic=12, gpu_kernel=12, clarify=16 -> 84 tasks).

Strictly disjoint in algorithm families and identifiers from dev_v3, holdout_v3,
riginfer_block.rig, and ALL training corpora. Audited via §8.1 RigMutant and SEALED.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

from rigai.oracles import OracleFunc, OracleResult, _WRITE_BUF_BLOCKS
from rigai.oracles_v2 import _run_raw_bytes_driver
from rigai.oracles_v3 import (
    _close_float,
    _fmt_f32,
    make_bytes_oracle,
    make_f32_buf_oracle,
    make_f32x4_oracle,
    make_i64_arr_scan_oracle,
    make_kernel_oracle,
    make_scalar_float_oracle,
    make_scalar_i32_oracle,
    make_scalar_i64_oracle,
)
from rigai.tasks_v3_common import V3TaskDef, default_stub_for


def _s64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


# ===========================================================================
# Specialized Quantization Oracles for `num_quant` (with poison sentinels & stage1)
# ===========================================================================

def _make_quant_f32_to_i8_oracle(check_name: str, fn_name: str, cases: list[dict[str, Any]]) -> OracleFunc:
    """Oracle for `fn(dst_i8: ptr, src_f32: ptr, inv_scale: f32, n: i64) -> void`."""
    SENT_B = 0x5A
    POISON_F = [99.5, -88.25, 77.5, -66.25]

    def _ref(tc: dict[str, Any]) -> list[int]:
        n = tc["n"]
        inv_s = tc["inv_scale"]
        out = [SENT_B] * len(tc["a"])
        if n <= 0:
            return out
        for i in range(n):
            v = tc["a"][i] * inv_s
            q = round(v)
            q = max(-127, min(127, q))
            out[i] = q & 0xFF
        return out

    def _run_subset(subset: list[dict[str, Any]], cn: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas: list[str] = []
        lines: list[str] = []
        exp_bytes: list[int] = []
        cursor = 0
        for ci, tc in enumerate(subset):
            arr = tc["a"]
            m = len(arr)
            n = tc["n"]
            inv_s = tc["inv_scale"]
            padded = POISON_F + (list(arr) if arr else [0.0]) + POISON_F
            datas.append(f"data FA{ci}: f32 [ {', '.join(_fmt_f32(x) for x in padded)} ]")
            base_off = cursor
            work_off = cursor + 2
            slot_len = m + 4
            for s in range(slot_len):
                lines.append(f"  %sb{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s}:i64")
                lines.append(f"  store8.i64 %sb{ci}_{s}, {SENT_B}:i64")
            lines.append(f"  %dst{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %rsrc{ci}: ptr = data FA{ci}")
            lines.append(f"  %src{ci}: ptr = ptradd.ptr %rsrc{ci}, 16:i64")
            lines.append(f"  call {fn_name}(%dst{ci}, %src{ci}, {_fmt_f32(inv_s)}:f32, {n}:i64)")
            exp_bytes.extend([SENT_B, SENT_B] + _ref(tc) + [SENT_B, SENT_B])
            cursor += slot_len
        driver = f"""import "{fname}"

{chr(10).join(datas)}

fn main() -> i64 {{
entry:
  %buf: ptr = alloca {cursor}:i64
{chr(10).join(lines)}
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=cursor)}
}}
"""
        raw, err, elapsed_ms = _run_raw_bytes_driver(cn, driver, cursor, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        for idx, (got, exp) in enumerate(zip(raw, exp_bytes)):
            if got != exp:
                return OracleResult(
                    cn, False, elapsed_ms, idx + 1, cursor,
                    f"{fn_name} byte {idx}: got {got}, expected {exp}",
                    "oracle_mismatch", {"byte": idx}, exp, got,
                )
        return OracleResult(cn, True, elapsed_ms, cursor, cursor, f"All {len(subset)} i8 quant cases + sentinels matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, check_name, rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("byte"), int):
            bidx = inp["byte"]
            cur = 0
            for ci, tc in enumerate(cases):
                span = len(tc["a"]) + 4
                if cur <= bidx < cur + span:
                    return _run_subset([tc], f"{check_name}-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
                cur += span
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_q4_nibble_sum_oracle(check_name: str, fn_name: str, cases: list[dict[str, Any]]) -> OracleFunc:
    """Oracle for `fn(packed: ptr, scale: f32, n_bytes: i64) -> f32` with flanking poison bytes."""
    POISON_B = [0xFF, 0xFE, 0xEE, 0xDD]

    def _ref(tc: dict[str, Any]) -> float:
        n = tc["n"]
        if n <= 0:
            return 0.0
        s = 0
        for b in tc["bytes"][:n]:
            lo = (b & 0xF) - 8
            hi = ((b >> 4) & 0xF) - 8
            s += lo + hi
        return float(s) * float(tc["scale"])

    def _run_subset(subset: list[dict[str, Any]], cn: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        n_cases = len(subset)
        out_bytes = n_cases * 4
        datas: list[str] = []
        lines: list[str] = []
        for ci, tc in enumerate(subset):
            padded = POISON_B + (list(tc["bytes"]) if tc["bytes"] else [0]) + POISON_B
            datas.append(f"data QB{ci}: u8 [ {', '.join(str(x & 0xFF) for x in padded)} ]")
            lines.append(f"  %rb{ci}: ptr = data QB{ci}")
            lines.append(f"  %pb{ci}: ptr = ptradd.ptr %rb{ci}, 4:i64")
            lines.append(f"  %r{ci}: f32 = call {fn_name}(%pb{ci}, {_fmt_f32(tc['scale'])}:f32, {tc['n']}:i64)")
            lines.append(f"  %op{ci}: ptr = ptradd.ptr %buf, {ci * 4}:i64")
            lines.append(f"  store.f32 %op{ci}, %r{ci}")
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
        raw, err, elapsed_ms = _run_raw_bytes_driver(cn, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{n_cases}f", raw)
        for idx, tc in enumerate(subset):
            exp = _ref(tc)
            if not _close_float(vals[idx], exp, 1e-4):
                return OracleResult(
                    cn, False, elapsed_ms, idx + 1, n_cases,
                    f"{fn_name} case {idx}: got {vals[idx]:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"case": idx}, exp, float(vals[idx]),
                )
        return OracleResult(cn, True, elapsed_ms, n_cases, n_cases, f"All {n_cases} Q4 nibble cases matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, check_name, rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("case"), int):
            ci = inp["case"]
            if 0 <= ci < len(cases):
                return _run_subset([cases[ci]], f"{check_name}-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


def _make_affine_u8_dequant_oracle(check_name: str, fn_name: str, cases: list[dict[str, Any]]) -> OracleFunc:
    """Oracle for `fn(dst: ptr, src_u8: ptr, zero_pt: f32, scale: f32, n: i64) -> void`."""
    SENT = -777.25
    POISON_B = [251, 241, 239, 233]

    def _ref(tc: dict[str, Any]) -> list[float]:
        n = tc["n"]
        out = [SENT] * len(tc["u8"])
        if n <= 0:
            return out
        for i in range(n):
            out[i] = (float(tc["u8"][i] & 0xFF) - float(tc["zp"])) * float(tc["scale"])
        return out

    def _run_subset(subset: list[dict[str, Any]], cn: str, rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        datas: list[str] = []
        lines: list[str] = []
        exp_all: list[float] = []
        cursor = 0
        for ci, tc in enumerate(subset):
            m = len(tc["u8"])
            padded = POISON_B + (list(tc["u8"]) if tc["u8"] else [0]) + POISON_B
            datas.append(f"data U8_{ci}: u8 [ {', '.join(str(b & 0xFF) for b in padded)} ]")
            slot_len = m + 4
            base_off = cursor * 4
            work_off = (cursor + 2) * 4
            for s in range(slot_len):
                lines.append(f"  %sp{ci}_{s}: ptr = ptradd.ptr %buf, {base_off + s * 4}:i64")
                lines.append(f"  store.f32 %sp{ci}_{s}, {_fmt_f32(SENT)}:f32")
            lines.append(f"  %dst{ci}: ptr = ptradd.ptr %buf, {work_off}:i64")
            lines.append(f"  %ru{ci}: ptr = data U8_{ci}")
            lines.append(f"  %su{ci}: ptr = ptradd.ptr %ru{ci}, 4:i64")
            lines.append(f"  call {fn_name}(%dst{ci}, %su{ci}, {_fmt_f32(tc['zp'])}:f32, {_fmt_f32(tc['scale'])}:f32, {tc['n']}:i64)")
            exp_all.extend([SENT, SENT] + _ref(tc) + [SENT, SENT])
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
        raw, err, elapsed_ms = _run_raw_bytes_driver(cn, driver, out_bytes, rigc_bin, patched, fname, timeout_s)
        if err is not None:
            return err
        assert raw is not None
        vals = struct.unpack(f"<{cursor}f", raw)
        for idx, (got, exp) in enumerate(zip(vals, exp_all)):
            if not _close_float(got, exp, 1e-4):
                return OracleResult(
                    cn, False, elapsed_ms, idx + 1, cursor,
                    f"{fn_name} slot {idx}: got {got:.6g}, expected {exp:.6g}",
                    "oracle_mismatch", {"slot": idx}, exp, got,
                )
        return OracleResult(cn, True, elapsed_ms, cursor, cursor, f"All {len(subset)} u8 dequant cases + sentinels matched")

    def _check(rigc_bin: Path, patched: Path, fname: str, timeout_s: float) -> OracleResult:
        return _run_subset(cases, check_name, rigc_bin, patched, fname, timeout_s)

    def _stage1(rigc_bin: Path, patched: Path, fname: str, failing: OracleResult, timeout_s: float) -> bool:
        inp = failing.failing_input
        if failing.failure_kind == "oracle_mismatch" and isinstance(inp, dict) and isinstance(inp.get("slot"), int):
            sidx = inp["slot"]
            cur = 0
            for ci, tc in enumerate(cases):
                span = len(tc["u8"]) + 4
                if cur <= sidx < cur + span:
                    return _run_subset([tc], f"{check_name}-s1-{ci}", rigc_bin, patched, fname, timeout_s).passed
                cur += span
        return _check(rigc_bin, patched, fname, timeout_s).passed

    _check.stage1_check = _stage1  # type: ignore[attr-defined]
    return _check


# ===========================================================================
# Stratum 5: multi_std (16 SEALED v4 tasks)
# ===========================================================================

def holdout_v4_multi_std_defs() -> list[V3TaskDef]:
    def _hex_val(c: int) -> int:
        if 48 <= c <= 57:
            return c - 48
        if 65 <= c <= 70:
            return c - 55
        if 97 <= c <= 102:
            return c - 87
        return -1

    def _hex3(c0: int, c1: int, c2: int) -> int:
        d0, d1, d2 = _hex_val(c0), _hex_val(c1), _hex_val(c2)
        if d0 < 0 or d1 < 0 or d2 < 0:
            return -1
        return (d0 << 8) | (d1 << 4) | d2

    return [
        V3TaskDef(
            task_id="h4_std_cstr_trim_prefix_len",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_cstr_trim_prefix_len",
            params=(("%s", "ptr"), ("%pre", "ptr")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_starts_with(%p: ptr, %n: i64, %pre: ptr, %pn: i64) -> bool effects [pure, no_alloc]",
            ),
            contract="Return `str_len(%s) - str_len(%pre)` if NUL-terminated string %s starts with %pre, otherwise return `str_len(%s)` (using `str_len` and `str_starts_with` from `std/str.rig`).",
            acceptance_desc="('rig_wire','rig_')->4; ('rig_wire','xyz')->8; ('ab','abc')->2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sn: i64 = call str_len(%s)\n"
                "  %pn: i64 = call str_len(%pre)\n"
                "  %sw: bool = call str_starts_with(%s, %sn, %pre, %pn)\n"
                "  %diff: i64 = sub.i64 %sn, %pn\n"
                "  %r: i64 = select.i64 %sw, %diff, %sn\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "i64",
                [{"s": "rig_wire", "s2": "rig_"}, {"s": "rig_wire", "s2": "xyz"}, {"s": "ab", "s2": "abc"}, {"s": "hello", "s2": ""}],
                lambda tc: (len(tc["s"]) - len(tc["s2"])) if tc["s"].startswith(tc["s2"]) else len(tc["s"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_std_cstr_count_byte_std",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_cstr_count_byte_std",
            params=(("%s", "ptr"), ("%ch", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig", "std/mem.rig"),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn mem_count_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
            contract="Count occurrences of byte %ch inside NUL-terminated C string %s by calling `str_len` (`std/str.rig`) and `mem_count_byte` (`std/mem.rig`).",
            acceptance_desc="('mississippi',115)->4; ('',97)->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %r: i64 = call mem_count_byte(%s, %n, %ch)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "i64",
                [{"s": "mississippi", "extra": (115,)}, {"s": "mississippi", "extra": (105,)}, {"s": "mississippi", "extra": (122,)}, {"s": "", "extra": (97,)}],
                lambda tc: tc["s"].count(chr(tc["extra"][0])),
            ),
        ),
        V3TaskDef(
            task_id="h4_std_cstr_gt_bool",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_cstr_gt_bool",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn cstr_cmp(%a: ptr, %b: ptr) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Return 1:bool iff NUL-terminated C string %a is strictly lexicographically greater than %b (`cstr_cmp(%a, %b) > 0`).",
            acceptance_desc="('dog','cat')->1; ('cat','cat')->0; ('ant','bat')->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %c: i64 = call cstr_cmp(%a, %b)\n"
                "  %r: bool = gt.i64 %c, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "bool",
                [{"s": "dog", "s2": "cat"}, {"s": "cat", "s2": "cat"}, {"s": "ant", "s2": "bat"}, {"s": "a", "s2": ""}, {"s": "", "s2": "a"}],
                lambda tc: tc["s"] > tc["s2"],
            ),
        ),
        V3TaskDef(
            task_id="h4_std_cstr_find_after",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_cstr_find_after",
            params=(("%s", "ptr"), ("%ch", "i64"), ("%start", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_find_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
            contract="Find the first 0-based index >= %start of byte %ch in NUL-terminated string %s, or return -1:i64 if absent or %start < 0 or %start >= str_len(%s). Use `str_len` and `str_find_byte` from `std/str.rig`.",
            acceptance_desc="('banana',97,2)->3; ('banana',97,0)->1; ('banana',97,6)->-1; ('banana',97,-1)->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %neg: bool = lt.i64 %start, 0:i64\n"
                "  %oob: bool = ge.i64 %start, %n\n"
                "  %bad: bool = or.bool %neg, %oob\n"
                "  br %bad, nf, search\n"
                "search:\n"
                "  %subp: ptr = ptradd.ptr %s, %start\n"
                "  %rem: i64 = sub.i64 %n, %start\n"
                "  %rel: i64 = call str_find_byte(%subp, %rem, %ch)\n"
                "  %miss: bool = lt.i64 %rel, 0:i64\n"
                "  %abs_i: i64 = add.i64 %start, %rel\n"
                "  %r: i64 = select.i64 %miss, -1:i64, %abs_i\n"
                "  ret %r\n"
                "nf:\n"
                "  ret -1:i64"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "i64",
                [
                    {"s": "banana", "extra": (97, 0)},
                    {"s": "banana", "extra": (97, 2)},
                    {"s": "banana", "extra": (97, 4)},
                    {"s": "banana", "extra": (97, 6)},
                    {"s": "banana", "extra": (97, -1)},
                    {"s": "banana", "extra": (122, 0)},
                ],
                lambda tc: -1 if (tc["extra"][1] < 0 or tc["extra"][1] >= len(tc["s"])) else tc["s"].find(chr(tc["extra"][0]), tc["extra"][1]),
            ),
        ),
        V3TaskDef(
            task_id="h4_std_slice_ne_bool",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_slice_ne_bool",
            params=(("%a", "ptr"), ("%an", "i64"), ("%b", "ptr"), ("%bn", "i64")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_eq(%a: ptr, %an: i64, %b: ptr, %bn: i64) -> bool effects [pure, no_alloc]",),
            contract="Return 1:bool iff byte slices (%a, %an) and (%b, %bn) are NOT equal (`xor.bool (call str_eq(...)), 1:bool`).",
            acceptance_desc="('rig','rig')->0; ('rig','ri')->1; ('abc','abd')->1.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %eq: bool = call str_eq(%a, %an, %b, %bn)\n"
                "  %r: bool = xor.bool %eq, 1:bool\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice2_ret", "bool",
                [{"s": "rig", "s2": "rig"}, {"s": "rig", "s2": "ri"}, {"s": "abc", "s2": "abd"}, {"s": "", "s2": ""}],
                lambda tc: tc["s"] != tc["s2"],
            ),
        ),
        V3TaskDef(
            task_id="h4_std_cstr_parse_pos_or_neg1",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_cstr_parse_pos_or_neg1",
            params=(("%s", "ptr"),),
            ret="i64",
            effects=("no_syscall",),
            imports=("std/str.rig",),
            helper_signatures=("fn parse_i64_cstr(%s: ptr, %out: ptr) -> bool effects [no_syscall, no_alloc, leaf]",),
            contract="Parse NUL-terminated decimal integer %s using `parse_i64_cstr(%s, %slot)` from `std/str.rig` (stack-allocating 8 bytes via `alloca 8:i64`). Return the parsed value if parsing succeeded AND value > 0, otherwise return -1:i64.",
            acceptance_desc="'42'->42; '0'->-1; '-5'->-1; 'abc'->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %slot: ptr = alloca 8:i64\n"
                "  %ok: bool = call parse_i64_cstr(%s, %slot)\n"
                "  br %ok, chk, fail\n"
                "chk:\n"
                "  %v: i64 = load.i64 %slot\n"
                "  %pos: bool = gt.i64 %v, 0:i64\n"
                "  %r: i64 = select.i64 %pos, %v, -1:i64\n"
                "  ret %r\n"
                "fail:\n"
                "  ret -1:i64"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "i64",
                [{"s": "42"}, {"s": "1"}, {"s": "0"}, {"s": "-5"}, {"s": "abc"}, {"s": "12x"}, {"s": ""}],
                lambda tc: int(tc["s"]) if (tc["s"].lstrip("-").isdigit() and tc["s"].count("-") <= 1 and int(tc["s"]) > 0) else -1,
            ),
        ),
        V3TaskDef(
            task_id="h4_std_hex_triple_val",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_hex_triple_val",
            params=(("%c0", "i64"), ("%c1", "i64"), ("%c2", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_hex_digit(%c: i64) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Decode 3 ASCII hex characters (%c0 high, %c1 mid, %c2 low) into a 12-bit integer `(d0 << 8) | (d1 << 4) | d2` using `str_hex_digit` from `std/str.rig` (which returns -1 on invalid hex). Return -1:i64 if ANY of the 3 characters is invalid.",
            acceptance_desc="('1','a','F')->0x1AF; ('0','0','0')->0; ('g','0','0')->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %d0: i64 = call str_hex_digit(%c0)\n"
                "  %d1: i64 = call str_hex_digit(%c1)\n"
                "  %d2: i64 = call str_hex_digit(%c2)\n"
                "  %b0: bool = lt.i64 %d0, 0:i64\n"
                "  %b1: bool = lt.i64 %d1, 0:i64\n"
                "  %b2: bool = lt.i64 %d2, 0:i64\n"
                "  %b01: bool = or.bool %b0, %b1\n"
                "  %bad: bool = or.bool %b01, %b2\n"
                "  br %bad, ret_err, ok\n"
                "ret_err:\n"
                "  ret -1:i64\n"
                "ok:\n"
                "  %s0: i64 = shl.i64 %d0, 8:i64\n"
                "  %s1: i64 = shl.i64 %d1, 4:i64\n"
                "  %t: i64 = or.i64 %s0, %s1\n"
                "  %r: i64 = or.i64 %t, %d2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(ord("1"), ord("a"), ord("F")), (ord("0"), ord("0"), ord("0")), (ord("f"), ord("f"), ord("f")), (ord("g"), ord("0"), ord("0")), (ord("0"), ord("z"), ord("0")), (ord("0"), ord("0"), ord("/"))],
                _hex3,
            ),
        ),
        V3TaskDef(
            task_id="h4_std_mem_has_any_byte",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_mem_has_any_byte",
            params=(("%p", "ptr"), ("%n", "i64"), ("%ch", "i64")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/mem.rig",),
            helper_signatures=("fn mem_count_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Return 1:bool iff byte slice (%p, %n) contains at least one occurrence of byte %ch (0:bool if %n <= 0), calling `mem_count_byte` from `std/mem.rig`.",
            acceptance_desc="('hello',5,101)->1; ('hello',5,122)->0; empty->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret_f, chk\n"
                "chk:\n"
                "  %c: i64 = call mem_count_byte(%p, %n, %ch)\n"
                "  %r: bool = gt.i64 %c, 0:i64\n"
                "  ret %r\n"
                "ret_f:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice_ret", "bool",
                [{"s": "hello", "n": 0, "extra": (104,)}, {"s": "hello", "n": -1, "extra": (104,)}, {"s": "a", "n": 1, "extra": (97,)}, {"s": "hello", "extra": (101,)}, {"s": "hello", "extra": (122,)}],
                lambda tc: tc.get("n", len(tc["s"])) > 0 and chr(tc["extra"][0]) in tc["s"][: tc.get("n", len(tc["s"]))],
            ),
        ),
        V3TaskDef(
            task_id="h4_std_vec_mix_half",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_vec_mix_half",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_mix(%a: f32x4, %b: f32x4, %t: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Return the midpoint of two `f32x4` vectors %a and %b by calling `vec_mix(%a, %b, splat.f32x4 0.5:f32)` from `std/vec.rig`.",
            acceptance_desc="(0,2,4,6)&(4,6,0,-2)->(2,4,2,2).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %h: f32x4 = splat.f32x4 0.5:f32\n"
                "  %r: f32x4 = call vec_mix(%a, %b, %h)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32x4",
                [((0.0, 2.0, 4.0, 6.0), (4.0, 6.0, 0.0, -2.0)), ((-3.0, 1.0, 5.0, -7.0), (1.0, -3.0, 3.0, 1.0))],
                lambda a, b: tuple(0.5 * (ai + bi) for ai, bi in zip(a, b)),
            ),
        ),
        V3TaskDef(
            task_id="h4_std_vec_clamp_sym",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_vec_clamp_sym",
            params=(("%v", "f32x4"), ("%lim", "f32")),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=(
                "fn vec_neg(%v: f32x4) -> f32x4 effects [pure, leaf]",
                "fn vec_clamp(%x: f32x4, %lo: f32x4, %hi: f32x4) -> f32x4 effects [pure, leaf]",
            ),
            contract="Symmetrically clamp `f32x4` %v into [-%lim, +%lim] (for %lim >= 0) using `splat.f32x4`, `vec_neg`, and `vec_clamp` from `std/vec.rig`.",
            acceptance_desc="(-5, 0.5, 3, -1), lim=2.0 -> (-2, 0.5, 2, -1).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %hi: f32x4 = splat.f32x4 %lim\n"
                "  %lo: f32x4 = call vec_neg(%hi)\n"
                "  %r: f32x4 = call vec_clamp(%v, %lo, %hi)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32"), "f32x4",
                [((-5.0, 0.5, 3.0, -1.0), 2.0), ((0.25, -4.0, 4.0, 0.0), 1.5)],
                lambda v, lim: tuple(max(-lim, min(lim, x)) for x in v),
            ),
        ),
        V3TaskDef(
            task_id="h4_std_vec_span3",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_vec_span3",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=(
                "fn vec_max3(%v: f32x4) -> f32 effects [pure, leaf]",
                "fn vec_min3(%v: f32x4) -> f32 effects [pure, leaf]",
            ),
            contract="Return `vec_max3(%v) - vec_min3(%v)` (the spread of lanes x, y, z ignoring lane w) using `std/vec.rig`.",
            acceptance_desc="(1, 7, -2, 999) -> 9.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %hi: f32 = call vec_max3(%v)\n"
                "  %lo: f32 = call vec_min3(%v)\n"
                "  %r: f32 = sub.f32 %hi, %lo\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((1.0, 7.0, -2.0, 999.0),), ((4.0, 4.0, 4.0, -50.0),), ((-8.0, -3.0, -5.0, 100.0),)],
                lambda v: max(v[:3]) - min(v[:3]),
            ),
        ),
        V3TaskDef(
            task_id="h4_std_math_sigmoid_f32",
            stratum="multi_std",
            category="implement",
            fn_name="h4_std_math_sigmoid_f32",
            params=(("%x", "f32"),),
            ret="f32",
            effects=("pure",),
            imports=("std/math.rig",),
            helper_signatures=("fn exp_f32(%x: f32) -> f32 effects [pure]",),
            contract="Compute the logistic sigmoid `1.0 / (1.0 + exp_f32(-%x))` using `exp_f32` from `std/math.rig`.",
            acceptance_desc="x=0->0.5; x=2->0.8808; x=-2->0.1192.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %nx: f32 = sub.f32 0.0:f32, %x\n"
                "  %e: f32 = call exp_f32(%nx)\n"
                "  %den: f32 = add.f32 1.0:f32, %e\n"
                "  %r: f32 = div.f32 1.0:f32, %den\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "f32",
                [(0.0,), (1.0,), (-1.0,), (2.5,), (-2.5,), (5.0,), (-5.0,)],
                lambda x: 1.0 / (1.0 + math.exp(-x)),
                tol=1e-3,
            ),
        ),
        V3TaskDef(
            task_id="h4_multi_compose_poly",
            stratum="multi_std",
            category="implement",
            fn_name="h4_multi_compose_poly",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn h4_nbr_poly_lin(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %m: i64 = mul.i64 %v, 3:i64\n"
                "  %r: i64 = add.i64 %m, 2:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("h4_nbr_poly_lin",),
            contract="Call local helper `h4_nbr_poly_lin` twice and return `h4_nbr_poly_lin(h4_nbr_poly_lin(%x)) + h4_nbr_poly_lin(%x)`.",
            acceptance_desc="x=0->10; x=1->22; x=-2->-14.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %y1: i64 = call h4_nbr_poly_lin(%x)\n"
                "  %y2: i64 = call h4_nbr_poly_lin(%y1)\n"
                "  %r: i64 = add.i64 %y2, %y1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (-1,), (-2,), (5,), (10,)],
                lambda x: (3 * (3 * x + 2) + 2) + (3 * x + 2),
            ),
        ),
        V3TaskDef(
            task_id="h4_multi_arr_sum_transformed",
            stratum="multi_std",
            category="implement",
            fn_name="h4_multi_arr_sum_transformed",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            neighbors_source=(
                "fn h4_nbr_weight_i64(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %sq: i64 = mul.i64 %v, %v\n"
                "  %r: i64 = sub.i64 %sq, %v\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("h4_nbr_weight_i64",),
            contract="Return sum_{i=0..%n-1} h4_nbr_weight_i64(a[i]) for i64 array %a (0:i64 if %n <= 0).",
            acceptance_desc="[2,-3,4] -> (4-2)+(9+3)+(16-4)=26; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %w: i64 = call h4_nbr_weight_i64(%v)\n"
                "  %acc2: i64 = add.i64 %acc, %w\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [2], "n": 0}, {"a": [2], "n": -1}, {"a": [3], "n": 1}, {"a": [2, -3, 4], "n": 3}, {"a": [0, 1, -1, 5], "n": 4}],
                lambda tc: sum(x * x - x for x in tc["a"][: max(0, tc["n"])]),
            ),
        ),
        V3TaskDef(
            task_id="h4_multi_min_of_cost",
            stratum="multi_std",
            category="implement",
            fn_name="h4_multi_min_of_cost",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn h4_nbr_cost(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %d: i64 = sub.i64 %v, 10:i64\n"
                "  %r: i64 = mul.i64 %d, %d\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("h4_nbr_cost",),
            contract="Return `min(h4_nbr_cost(%a), h4_nbr_cost(%b))` by calling local helper `h4_nbr_cost`.",
            acceptance_desc="(8, 15) -> min(4, 25) = 4; (2, 12) -> 4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %ca: i64 = call h4_nbr_cost(%a)\n"
                "  %cb: i64 = call h4_nbr_cost(%b)\n"
                "  %lt: bool = lt.i64 %ca, %cb\n"
                "  %r: i64 = select.i64 %lt, %ca, %cb\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 4), (4, 0), (8, 15), (15, 8), (2, 12), (10, 0), (-5, 25)],
                lambda a, b: min((a - 10) ** 2, (b - 10) ** 2),
            ),
        ),
        V3TaskDef(
            task_id="h4_multi_arr_count_above_helper",
            stratum="multi_std",
            category="implement",
            fn_name="h4_multi_arr_count_above_helper",
            params=(("%a", "ptr"), ("%n", "i64"), ("%thresh", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            neighbors_source=(
                "fn h4_nbr_score(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %m: i64 = mul.i64 %v, 2:i64\n"
                "  %r: i64 = add.i64 %m, 5:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("h4_nbr_score",),
            contract="Count how many elements a[i] in i64 array %a[0..%n) satisfy `h4_nbr_score(a[i]) > %thresh`. Return 0:i64 if %n <= 0.",
            acceptance_desc="[0,2,3,5], thresh=10 -> scores [5,9,11,15] -> 2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %sc: i64 = call h4_nbr_score(%v)\n"
                "  %ok: bool = gt.i64 %sc, %thresh\n"
                "  %inc: i64 = zext.i64 %ok\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %cnt2)\n"
                "done:\n"
                "  ret %cnt"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [5], "n": 0, "extra": (10,)},
                    {"a": [5], "n": -1, "extra": (10,)},
                    {"a": [3], "n": 1, "extra": (10,)},
                    {"a": [0, 2, 3, 5], "n": 4, "extra": (10,)},
                    {"a": [-5, -2, 0, 1], "n": 4, "extra": (0,)},
                ],
                lambda tc: sum(1 for x in tc["a"][: max(0, tc["n"])] if (2 * x + 5) > tc["extra"][0]),
            ),
        ),
    ]


# ===========================================================================
# Stratum 6: num_quant (16 BRAND-NEW Phase 4 tasks — disjoint from RigInfer!)
# ===========================================================================

def holdout_v4_num_quant_defs() -> list[V3TaskDef]:
    def _var_f32(xs: list[float], n: int) -> float:
        if n <= 0:
            return 0.0
        sl = xs[:n]
        mu = sum(sl) / float(n)
        return sum((x - mu) ** 2 for x in sl) / float(n)

    def _l2_norm(xs: list[float], n: int, eps: float) -> list[float]:
        if n <= 0:
            return [-777.25] * len(xs)
        ss = sum(x * x for x in xs[:n])
        inv = 1.0 / math.sqrt(ss + eps)
        return [x * inv for x in xs[:n]]

    def _huber_sum(a: list[float], b: list[float], n: int) -> float:
        if n <= 0:
            return 0.0
        tot = 0.0
        for i in range(n):
            d = abs(a[i] - b[i])
            tot += (0.5 * d * d) if d <= 1.0 else (d - 0.5)
        return tot

    def _ema(xs: list[float], n: int, alpha: float) -> list[float]:
        if n <= 0:
            return [-777.25] * len(xs)
        out = [xs[0]]
        for i in range(1, n):
            out.append(alpha * xs[i] + (1.0 - alpha) * out[-1])
        return out

    def _conv3(xs: list[float], n: int) -> list[float]:
        if n <= 0:
            return [-777.25] * len(xs)
        out = []
        for i in range(n):
            l = xs[i - 1] if i > 0 else 0.0
            c = xs[i]
            r = xs[i + 1] if i + 1 < n else 0.0
            out.append(0.25 * l + 0.5 * c + 0.25 * r)
        return out

    def _cos_sim(a: list[float], b: list[float], n: int) -> float:
        if n <= 0:
            return 0.0
        ab = sum(a[i] * b[i] for i in range(n))
        aa = sum(a[i] * a[i] for i in range(n))
        bb = sum(b[i] * b[i] for i in range(n))
        return ab / math.sqrt(aa * bb + 1e-6)

    def _softmax_denom(xs: list[float], n: int) -> float:
        if n <= 0:
            return 0.0
        mx = max(xs[:n])
        return sum(math.exp(x - mx) for x in xs[:n])

    return [
        V3TaskDef(
            task_id="h4_nq_absmax_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_absmax_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the maximum absolute value max_{i=0..%n-1} |a[i]| of an f32 vector %a of length %n (for symmetric quantization scaling). Return 0.0:f32 if %n <= 0.",
            acceptance_desc="[-4.5, 2.0, 3.25]->4.5; empty->0.0; poison-flanked.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0.0:f32)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "loop(%i: i64, %best: f32):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %av: f32 = abs.f32 %v\n"
                "  %best2: f32 = max.f32 %best, %av\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %best2)\n"
                "done:\n"
                "  ret %best"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [5.0], "n": 0},
                    {"a": [5.0], "n": -1},
                    {"a": [-3.25], "n": 1},
                    {"a": [-4.5, 2.0, 3.25, -1.0], "n": 4},
                    {"a": [0.5, 7.5, -6.25, 1.0, -7.25], "n": 5},
                ],
                lambda tc: 0.0 if tc["n"] <= 0 else max(abs(x) for x in tc["a"][: tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_l1_norm_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_l1_norm_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the L1 norm sum_{i=0..%n-1} |a[i]| of an f32 array %a of length %n. Return 0.0:f32 if %n <= 0.",
            acceptance_desc="[-1.5, 2.0, -0.5]->4.0; empty->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0.0:f32)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "loop(%i: i64, %acc: f32):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %av: f32 = abs.f32 %v\n"
                "  %acc2: f32 = add.f32 %acc, %av\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [2.0], "n": 0},
                    {"a": [2.0], "n": -1},
                    {"a": [-3.5], "n": 1},
                    {"a": [-1.5, 2.0, -0.5, 4.0], "n": 4},
                ],
                lambda tc: 0.0 if tc["n"] <= 0 else sum(abs(x) for x in tc["a"][: tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_mean_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_mean_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the arithmetic mean `(1 / %n) * sum_{i=0..%n-1} a[i]` of f32 array %a. Return 0.0:f32 if %n <= 0.",
            acceptance_desc="[2,4,6,8]->5.0; [-3]->-3.0; empty->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0.0:f32)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "loop(%i: i64, %acc: f32):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %acc2: f32 = add.f32 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  %nf: f32 = sitofp.f32 %n\n"
                "  %r: f32 = div.f32 %acc, %nf\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [9.0], "n": 0},
                    {"a": [9.0], "n": -1},
                    {"a": [-3.0], "n": 1},
                    {"a": [2.0, 4.0, 6.0, 8.0], "n": 4},
                    {"a": [-2.5, 1.5, 4.0, -1.0, 3.0], "n": 5},
                ],
                lambda tc: 0.0 if tc["n"] <= 0 else sum(tc["a"][: tc["n"]]) / float(tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_variance_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_variance_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Compute the population variance `(1 / %n) * sum_{i=0..%n-1} (a[i] - mean)^2` of f32 array %a in two passes (LayerNorm variance). Return 0.0:f32 if %n <= 0.",
            acceptance_desc="[2,4,4,4,5,5,7,9]->4.0; [5]->0.0; empty->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, p1(0:i64, 0.0:f32)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "p1(%i: i64, %s: f32):\n"
                "  %go1: bool = lt.i64 %i, %n\n"
                "  br %go1, p1_s, p1_end\n"
                "p1_s:\n"
                "  %o: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %o\n"
                "  %v: f32 = load.f32 %p\n"
                "  %s2: f32 = add.f32 %s, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br p1(%i2, %s2)\n"
                "p1_end:\n"
                "  %nf: f32 = sitofp.f32 %n\n"
                "  %mu: f32 = div.f32 %s, %nf\n"
                "  br p2(0:i64, 0.0:f32, %mu, %nf)\n"
                "p2(%j: i64, %vs: f32, %m: f32, %den: f32):\n"
                "  %go2: bool = lt.i64 %j, %n\n"
                "  br %go2, p2_s, done\n"
                "p2_s:\n"
                "  %oj: i64 = mul.i64 %j, 4:i64\n"
                "  %pj: ptr = ptradd.ptr %a, %oj\n"
                "  %vj: f32 = load.f32 %pj\n"
                "  %d: f32 = sub.f32 %vj, %m\n"
                "  %vs2: f32 = fma.f32 %d, %d, %vs\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br p2(%j2, %vs2, %m, %den)\n"
                "done:\n"
                "  %r: f32 = div.f32 %vs, %den\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [3.0], "n": 0},
                    {"a": [3.0], "n": -1},
                    {"a": [5.0], "n": 1},
                    {"a": [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], "n": 8},
                    {"a": [-3.0, -1.0, 1.0, 3.0], "n": 4},
                ],
                lambda tc: _var_f32(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_center_f32_inplace",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_center_f32_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Mean-center f32 array %a[0..%n) in place: compute mean mu = sum(a)/%n, then set a[i] = a[i] - mu for each i. Do nothing if %n <= 0.",
            acceptance_desc="[2,4,6]->[-2,0,2]; [5]->[0]; empty->no-op.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, p1(0:i64, 0.0:f32)\n"
                "p1(%i: i64, %s: f32):\n"
                "  %go1: bool = lt.i64 %i, %n\n"
                "  br %go1, p1_s, p1_end\n"
                "p1_s:\n"
                "  %o: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %o\n"
                "  %v: f32 = load.f32 %p\n"
                "  %s2: f32 = add.f32 %s, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br p1(%i2, %s2)\n"
                "p1_end:\n"
                "  %nf: f32 = sitofp.f32 %n\n"
                "  %mu: f32 = div.f32 %s, %nf\n"
                "  br p2(0:i64, %mu)\n"
                "p2(%j: i64, %m: f32):\n"
                "  %go2: bool = lt.i64 %j, %n\n"
                "  br %go2, p2_s, done\n"
                "p2_s:\n"
                "  %oj: i64 = mul.i64 %j, 4:i64\n"
                "  %pj: ptr = ptradd.ptr %a, %oj\n"
                "  %vj: f32 = load.f32 %pj\n"
                "  %c: f32 = sub.f32 %vj, %m\n"
                "  store.f32 %pj, %c\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br p2(%j2, %m)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "inplace_f32",
                [
                    {"a": [1.0, 2.0], "n": 0},
                    {"a": [1.0, 2.0], "n": -1},
                    {"a": [5.0], "n": 1},
                    {"a": [2.0, 4.0, 6.0, 8.0], "n": 4},
                    {"a": [-1.0, 3.0, 4.0], "n": 3},
                ],
                lambda tc: tc["a"] if tc["n"] <= 0 else [x - (sum(tc["a"][: tc["n"]]) / tc["n"]) for x in tc["a"][: tc["n"]]],
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_l2_normalize_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_l2_normalize_f32",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%eps", "f32")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="L2-normalize f32 vector %src[0..%n) into %dst: compute `inv = 1.0 / sqrt.f32(sum(src[i]^2) + %eps)`, then set `dst[i] = src[i] * inv`. Do nothing if %n <= 0.",
            acceptance_desc="[3,4],eps=0 -> [0.6,0.8]; [0,0],eps=0.25 -> [0,0]; n<=0 no-op.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, p1(0:i64, 0.0:f32)\n"
                "p1(%i: i64, %ss: f32):\n"
                "  %go1: bool = lt.i64 %i, %n\n"
                "  br %go1, p1_s, p1_end\n"
                "p1_s:\n"
                "  %o: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %src, %o\n"
                "  %v: f32 = load.f32 %p\n"
                "  %ss2: f32 = fma.f32 %v, %v, %ss\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br p1(%i2, %ss2)\n"
                "p1_end:\n"
                "  %se: f32 = add.f32 %ss, %eps\n"
                "  %rt: f32 = sqrt.f32 %se\n"
                "  %inv: f32 = div.f32 1.0:f32, %rt\n"
                "  br p2(0:i64, %inv)\n"
                "p2(%j: i64, %sc: f32):\n"
                "  %go2: bool = lt.i64 %j, %n\n"
                "  br %go2, p2_s, done\n"
                "p2_s:\n"
                "  %oj: i64 = mul.i64 %j, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %oj\n"
                "  %pd: ptr = ptradd.ptr %dst, %oj\n"
                "  %vj: f32 = load.f32 %ps\n"
                "  %out: f32 = mul.f32 %vj, %sc\n"
                "  store.f32 %pd, %out\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br p2(%j2, %sc)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [
                    {"a": [1.0, 2.0], "n": 0, "extra_f32": (0.25,)},
                    {"a": [1.0, 2.0], "n": -1, "extra_f32": (0.25,)},
                    {"a": [2.0], "n": 1, "extra_f32": (5.0,)},
                    {"a": [3.0, -4.0], "n": 2, "extra_f32": (0.0,)},
                    {"a": [1.0, 2.0, -2.0], "n": 3, "extra_f32": (7.0,)},
                ],
                lambda tc: _l2_norm(tc["a"], tc["n"], tc["extra_f32"][0]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_hard_swish_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_hard_swish_f32",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute the MobileNetV3 HardSwish activation elementwise: `dst[i] = src[i] * min(max(src[i] + 3.0, 0.0), 6.0) / 6.0` for %n f32 elements. Do nothing if %n <= 0.",
            acceptance_desc="[-4,-1.5,0,1.5,4] -> [0,-0.375,0,1.125,4].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %x: f32 = load.f32 %ps\n"
                "  %xp3: f32 = add.f32 %x, 3.0:f32\n"
                "  %c0: f32 = max.f32 %xp3, 0.0:f32\n"
                "  %c6: f32 = min.f32 %c0, 6.0:f32\n"
                "  %p: f32 = mul.f32 %x, %c6\n"
                "  %r: f32 = div.f32 %p, 6.0:f32\n"
                "  store.f32 %pd, %r\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [
                    {"a": [1.0], "n": 0},
                    {"a": [1.0], "n": -1},
                    {"a": [-4.0], "n": 1},
                    {"a": [-4.0, -3.0, -1.5, 0.0, 1.5, 3.0, 5.0], "n": 7},
                ],
                lambda tc: [-777.25] * len(tc["a"]) if tc["n"] <= 0 else [x * min(6.0, max(0.0, x + 3.0)) / 6.0 for x in tc["a"][: tc["n"]]],
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_huber_loss_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_huber_loss_f32",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Compute the summed Huber loss (delta=1.0) over f32 arrays %a and %b of length %n: for each i, d=|a[i]-b[i]|, add `0.5*d*d` if d <= 1.0:f32 else `d - 0.5`. Return 0.0:f32 if %n <= 0.",
            acceptance_desc="d=[0.5, 1.0, 2.5] -> 0.125 + 0.5 + 2.0 = 2.625.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0.0:f32)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "loop(%i: i64, %acc: f32):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %diff: f32 = sub.f32 %va, %vb\n"
                "  %d: f32 = abs.f32 %diff\n"
                "  %le1: bool = le.f32 %d, 1.0:f32\n"
                "  %d2: f32 = mul.f32 %d, %d\n"
                "  %quad: f32 = mul.f32 %d2, 0.5:f32\n"
                "  %lin: f32 = sub.f32 %d, 0.5:f32\n"
                "  %loss: f32 = select.f32 %le1, %quad, %lin\n"
                "  %acc2: f32 = add.f32 %acc, %loss\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dot_f32",
                [
                    {"a": [1.0], "b": [2.0], "n": 0},
                    {"a": [1.0], "b": [2.0], "n": -1},
                    {"a": [2.5], "b": [0.0], "n": 1},
                    {"a": [1.0, 2.0, 5.0, -1.0], "b": [0.5, 1.0, 2.5, -1.25], "n": 4},
                ],
                lambda tc: _huber_sum(tc["a"], tc["b"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_ema_scan_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_ema_scan_f32",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64"), ("%alpha", "f32")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute the exponential moving average of f32 array %src[0..%n) into %dst: `dst[0] = src[0]`, and for i >= 1 `dst[i] = %alpha * src[i] + (1.0 - %alpha) * dst[i - 1]`. Do nothing if %n <= 0.",
            acceptance_desc="[4,8,0,4], alpha=0.5 -> [4,6,3,3.5].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, init\n"
                "init:\n"
                "  %v0: f32 = load.f32 %src\n"
                "  store.f32 %dst, %v0\n"
                "  %oma: f32 = sub.f32 1.0:f32, %alpha\n"
                "  br loop(1:i64, %v0, %oma)\n"
                "loop(%i: i64, %prev: f32, %beta: f32):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %x: f32 = load.f32 %ps\n"
                "  %t: f32 = mul.f32 %beta, %prev\n"
                "  %y: f32 = fma.f32 %alpha, %x, %t\n"
                "  store.f32 %pd, %y\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %y, %beta)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [
                    {"a": [4.0], "n": 0, "extra_f32": (0.5,)},
                    {"a": [4.0], "n": -1, "extra_f32": (0.5,)},
                    {"a": [4.0], "n": 1, "extra_f32": (0.5,)},
                    {"a": [4.0, 8.0, 0.0, 4.0], "n": 4, "extra_f32": (0.5,)},
                    {"a": [1.0, 5.0, -3.0, 9.0, 2.0], "n": 5, "extra_f32": (0.25,)},
                ],
                lambda tc: _ema(tc["a"], tc["n"], tc["extra_f32"][0]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_conv1d_3tap_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_conv1d_3tap_f32",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Apply a zero-padded 3-tap binomial 1D convolution `[0.25, 0.5, 0.25]` over f32 array %src[0..%n) into %dst: `dst[i] = 0.25*left + 0.5*src[i] + 0.25*right` where out-of-bounds neighbors (i==0 left, i==%n-1 right) are 0.0:f32. Do nothing if %n <= 0.",
            acceptance_desc="[4,0,4] -> [2.0, 2.0, 2.0]; [8] -> [4.0]; n<=0 no-op.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %has_l: bool = gt.i64 %i, 0:i64\n"
                "  br %has_l, ld_l, no_l\n"
                "ld_l:\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %ol: i64 = mul.i64 %im1, 4:i64\n"
                "  %pl: ptr = ptradd.ptr %src, %ol\n"
                "  %vl: f32 = load.f32 %pl\n"
                "  br chk_r(%vl)\n"
                "no_l:\n"
                "  br chk_r(0.0:f32)\n"
                "chk_r(%left: f32):\n"
                "  %ip1: i64 = add.i64 %i, 1:i64\n"
                "  %has_r: bool = lt.i64 %ip1, %n\n"
                "  br %has_r, ld_r, no_r\n"
                "ld_r:\n"
                "  %or: i64 = mul.i64 %ip1, 4:i64\n"
                "  %pr: ptr = ptradd.ptr %src, %or\n"
                "  %vr: f32 = load.f32 %pr\n"
                "  br emit(%vr)\n"
                "no_r:\n"
                "  br emit(0.0:f32)\n"
                "emit(%right: f32):\n"
                "  %oc: i64 = mul.i64 %i, 4:i64\n"
                "  %pc: ptr = ptradd.ptr %src, %oc\n"
                "  %pd: ptr = ptradd.ptr %dst, %oc\n"
                "  %vc: f32 = load.f32 %pc\n"
                "  %lr: f32 = add.f32 %left, %right\n"
                "  %t1: f32 = mul.f32 %lr, 0.25:f32\n"
                "  %out: f32 = fma.f32 %vc, 0.5:f32, %t1\n"
                "  store.f32 %pd, %out\n"
                "  br loop(%ip1)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [
                    {"a": [4.0], "n": 0},
                    {"a": [4.0], "n": -1},
                    {"a": [8.0], "n": 1},
                    {"a": [4.0, 0.0, 4.0], "n": 3},
                    {"a": [2.0, -4.0, 6.0, 8.0, -2.0], "n": 5},
                ],
                lambda tc: _conv3(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_cosine_sim_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_cosine_sim_f32",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Compute guarded cosine similarity `dot(a, b) / sqrt.f32(dot(a, a) * dot(b, b) + 1e-6:f32)` for f32 vectors %a and %b of length %n. Return 0.0:f32 if %n <= 0.",
            acceptance_desc="[1,0]&[1,0]->1.0; [1,0]&[0,1]->0.0; [2,0]&[-2,0]->-1.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0.0:f32, 0.0:f32, 0.0:f32)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "loop(%i: i64, %ab: f32, %aa: f32, %bb: f32):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %ab2: f32 = fma.f32 %va, %vb, %ab\n"
                "  %aa2: f32 = fma.f32 %va, %va, %aa\n"
                "  %bb2: f32 = fma.f32 %vb, %vb, %bb\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %ab2, %aa2, %bb2)\n"
                "done:\n"
                "  %prod: f32 = fma.f32 %aa, %bb, 0.000001:f32\n"
                "  %den: f32 = sqrt.f32 %prod\n"
                "  %r: f32 = div.f32 %ab, %den\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dot_f32",
                [
                    {"a": [1.0], "b": [1.0], "n": 0},
                    {"a": [1.0], "b": [1.0], "n": -1},
                    {"a": [2.0], "b": [-2.0], "n": 1},
                    {"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0], "n": 3},
                    {"a": [1.0, 0.0, -1.0], "b": [0.0, 5.0, 0.0], "n": 3},
                    {"a": [3.0, 4.0], "b": [4.0, -3.0], "n": 2},
                    {"a": [1.0, 2.0, -1.0, 3.0], "b": [-2.0, 3.0, 1.0, 2.0], "n": 4},
                ],
                lambda tc: _cos_sim(tc["a"], tc["b"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_softmax_denom_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_softmax_denom_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("pure", "no_alloc"),
            imports=("std/math.rig",),
            helper_signatures=("fn exp_f32(%x: f32) -> f32 effects [pure]",),
            contract="Compute the numerically stable softmax denominator `sum_{i=0..%n-1} exp_f32(a[i] - max(a))` using `exp_f32` from `std/math.rig` (2 passes: first find max(a), then sum exp(a[i] - max)). Return 0.0:f32 if %n <= 0.",
            acceptance_desc="[100,100]->2.0; [1,2,3]->1+e^-1+e^-2; empty->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "init:\n"
                "  %m0: f32 = load.f32 %a\n"
                "  br p1(1:i64, %m0)\n"
                "p1(%i: i64, %mx: f32):\n"
                "  %go1: bool = lt.i64 %i, %n\n"
                "  br %go1, p1_s, p2(0:i64, 0.0:f32, %mx)\n"
                "p1_s:\n"
                "  %o: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %o\n"
                "  %v: f32 = load.f32 %p\n"
                "  %mx2: f32 = max.f32 %mx, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br p1(%i2, %mx2)\n"
                "p2(%j: i64, %acc: f32, %mval: f32):\n"
                "  %go2: bool = lt.i64 %j, %n\n"
                "  br %go2, p2_s, done\n"
                "p2_s:\n"
                "  %oj: i64 = mul.i64 %j, 4:i64\n"
                "  %pj: ptr = ptradd.ptr %a, %oj\n"
                "  %vj: f32 = load.f32 %pj\n"
                "  %sh: f32 = sub.f32 %vj, %mval\n"
                "  %ev: f32 = call exp_f32(%sh)\n"
                "  %acc2: f32 = add.f32 %acc, %ev\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br p2(%j2, %acc2, %mval)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [1.0], "n": 0},
                    {"a": [1.0], "n": -1},
                    {"a": [-5.0], "n": 1},
                    {"a": [100.0, 100.0], "n": 2},
                    {"a": [-2.0, 0.0, 1.0, -1.0], "n": 4},
                ],
                lambda tc: _softmax_denom(tc["a"], tc["n"]),
                tol=1e-3,
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_silu_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_silu_f32",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc"),
            imports=("std/math.rig",),
            helper_signatures=("fn exp_f32(%x: f32) -> f32 effects [pure]",),
            contract="Compute the SiLU / Swish activation elementwise: `dst[i] = src[i] / (1.0 + exp_f32(-src[i]))` for %n f32 elements using `exp_f32` from `std/math.rig`. Do nothing if %n <= 0.",
            acceptance_desc="x=0->0; x=2->1.7616; x=-2->-0.2384; n<=0 no-op.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %x: f32 = load.f32 %ps\n"
                "  %nx: f32 = sub.f32 0.0:f32, %x\n"
                "  %e: f32 = call exp_f32(%nx)\n"
                "  %den: f32 = add.f32 1.0:f32, %e\n"
                "  %y: f32 = div.f32 %x, %den\n"
                "  store.f32 %pd, %y\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_src_n",
                [
                    {"a": [1.0], "n": 0},
                    {"a": [1.0], "n": -1},
                    {"a": [2.0], "n": 1},
                    {"a": [-3.0, -1.0, 0.0, 1.0, 3.0], "n": 5},
                ],
                lambda tc: [-777.25] * len(tc["a"]) if tc["n"] <= 0 else [x / (1.0 + math.exp(-x)) for x in tc["a"][: tc["n"]]],
                tol=1e-3,
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_quantize_sym_i8",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_quantize_sym_i8",
            params=(("%dst_i8", "ptr"), ("%src_f32", "ptr"), ("%inv_scale", "f32"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Symmetric FP32->INT8 quantization: for each i in [0, %n), scale `src_f32[i] * %inv_scale`, round to nearest integer (`round.f32`), clamp into [-127.0, 127.0], convert via `fptosi.i64`, and store the low byte with `store8.i64` into `dst_i8[i]`. Do nothing if %n <= 0.",
            acceptance_desc="[0.0, 1.2, -1.8, 200.0, -200.0] * 10 -> [0, 12, -18 (238), 127, -127 (129)].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %fo: i64 = mul.i64 %i, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %src_f32, %fo\n"
                "  %pd: ptr = ptradd.ptr %dst_i8, %i\n"
                "  %x: f32 = load.f32 %ps\n"
                "  %sc: f32 = mul.f32 %x, %inv_scale\n"
                "  %rd: f32 = round.f32 %sc\n"
                "  %c0: f32 = max.f32 %rd, -127.0:f32\n"
                "  %c1: f32 = min.f32 %c0, 127.0:f32\n"
                "  %qi: i64 = fptosi.i64 %c1\n"
                "  store8.i64 %pd, %qi\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: _make_quant_f32_to_i8_oracle(
                cn, fn,
                [
                    {"a": [1.0, 2.0], "inv_scale": 10.0, "n": 0},
                    {"a": [1.0, 2.0], "inv_scale": 10.0, "n": -1},
                    {"a": [-2.3], "inv_scale": 10.0, "n": 1},
                    {"a": [0.0, 1.2, -1.8, 200.0, -200.0, 12.7], "inv_scale": 10.0, "n": 6},
                ],
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_dequant_q4_nibble_sum",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_dequant_q4_nibble_sum",
            params=(("%packed", "ptr"), ("%scale", "f32"), ("%n_bytes", "i64")),
            ret="f32",
            effects=("pure", "no_alloc", "leaf"),
            contract="Unpack %n_bytes packed Q4_0 bytes at %packed: each byte holds low nibble `(b & 15) - 8` and high nibble `(b >>> 4) - 8` (2 signed 4-bit weights per byte). Sum all unpacked integer weights, convert to f32, and multiply by %scale. Return 0.0:f32 if %n_bytes <= 0.",
            acceptance_desc="[0x88] (0,0)->0.0; [0x97] (-1,+1)->0.0; [0xAF] (+7,+2),scale=0.5->4.5.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n_bytes, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n_bytes\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %p: ptr = ptradd.ptr %packed, %i\n"
                "  %b: i64 = load8.i64 %p\n"
                "  %lo: i64 = and.i64 %b, 15:i64\n"
                "  %hi: i64 = shr.i64 %b, 4:i64\n"
                "  %slo: i64 = sub.i64 %lo, 8:i64\n"
                "  %shi: i64 = sub.i64 %hi, 8:i64\n"
                "  %pair: i64 = add.i64 %slo, %shi\n"
                "  %acc2: i64 = add.i64 %acc, %pair\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  %sf: f32 = sitofp.f32 %acc\n"
                "  %r: f32 = mul.f32 %sf, %scale\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: _make_q4_nibble_sum_oracle(
                cn, fn,
                [
                    {"bytes": [0xFF], "scale": 0.5, "n": 0},
                    {"bytes": [0xFF], "scale": 0.5, "n": -1},
                    {"bytes": [0xAF], "scale": 0.5, "n": 1},
                    {"bytes": [0x88, 0x97, 0x00, 0xFF], "scale": 0.25, "n": 4},
                    {"bytes": [0x12, 0x34, 0xF0], "scale": 0.125, "n": 3},
                ],
            ),
        ),
        V3TaskDef(
            task_id="h4_nq_affine_u8_dequant_f32",
            stratum="num_quant",
            category="implement",
            fn_name="h4_nq_affine_u8_dequant_f32",
            params=(("%dst", "ptr"), ("%src_u8", "ptr"), ("%zp", "f32"), ("%scale", "f32"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Asymmetric affine uint8->f32 dequantization: for each i in [0, %n), load unsigned byte `load8.i64`, convert via `sitofp.f32`, compute `(float(u8[i]) - %zp) * %scale`, and `store.f32` to `dst[i]`. Do nothing if %n <= 0.",
            acceptance_desc="[0,128,255], zp=128.0, scale=0.25 -> [-32.0, 0.0, 31.75].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %ps: ptr = ptradd.ptr %src_u8, %i\n"
                "  %do: i64 = mul.i64 %i, 4:i64\n"
                "  %pd: ptr = ptradd.ptr %dst, %do\n"
                "  %b: i64 = load8.i64 %ps\n"
                "  %bf: f32 = sitofp.f32 %b\n"
                "  %sh: f32 = sub.f32 %bf, %zp\n"
                "  %out: f32 = mul.f32 %sh, %scale\n"
                "  store.f32 %pd, %out\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: _make_affine_u8_dequant_oracle(
                cn, fn,
                [
                    {"u8": [10, 20], "zp": 128.0, "scale": 0.25, "n": 0},
                    {"u8": [10, 20], "zp": 128.0, "scale": 0.25, "n": -1},
                    {"u8": [200], "zp": 128.0, "scale": 0.5, "n": 1},
                    {"u8": [0, 128, 255, 64, 192], "zp": 128.0, "scale": 0.25, "n": 5},
                ],
            ),
        ),
    ]


# ===========================================================================
# Strata 7-8: repair_compile (12) + repair_semantic (12) -> 24 SEALED tasks
# ===========================================================================

def holdout_v4_repair_defs() -> list[V3TaskDef]:
    return [
        # --- repair_compile (12) ---
        V3TaskDef(
            task_id="h4_rc_redefined_ssa",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_redefined_ssa",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the SSA redefinition error so the function returns sum_{k=1..%n} (2*k - 1) (equals %n*%n for %n >= 0, 0 if %n <= 0).",
            acceptance_desc="0->0, 1->1, 4->16, 7->49, -2->0.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %k, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %odd: i64 = mul.i64 %k, 2:i64\n"
                "  %odd: i64 = sub.i64 %odd, 1:i64\n"
                "  %acc: i64 = add.i64 %acc, %odd\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%k2, %acc)\n"
                "done:\n"
                "  ret %acc"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %k, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %tw: i64 = mul.i64 %k, 2:i64\n"
                "  %odd: i64 = sub.i64 %tw, 1:i64\n"
                "  %acc2: i64 = add.i64 %acc, %odd\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%k2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (4,), (7,), (12,)],
                lambda n: 0 if n <= 0 else n * n,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_type_mismatch_sel",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_type_mismatch_sel",
            params=(("%flag", "i64"), ("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the type_mismatch on `select.i64` (condition must be `bool`): return %a if %flag != 0, else %b.",
            acceptance_desc="(1,10,20)->10; (0,10,20)->20; (-5,10,20)->10.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = select.i64 %flag, %a, %b\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %nz: bool = ne.i64 %flag, 0:i64\n"
                "  %r: i64 = select.i64 %nz, %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(0, 10, 20), (1, 10, 20), (-5, 10, 20), (99, -3, 7)],
                lambda f, a, b: a if f != 0 else b,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_bad_op_mod",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_bad_op_mod",
            params=(("%x", "i64"), ("%d", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the invalid `mod.i64` opcode: return signed remainder `%x % %d` (0:i64 if %d == 0).",
            acceptance_desc="(17,5)->2; (-17,5)->-2; (10,0)->0.",
            stub_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %d, 0:i64\n"
                "  br %z, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %r: i64 = mod.i64 %x, %d\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %d, 0:i64\n"
                "  br %z, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %r: i64 = rem.i64 %x, %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(10, 0), (17, 5), (-17, 5), (15, 5), (-15, 5), (7, -4)],
                lambda x, d: 0 if d == 0 else x - int(x / d) * d,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_undef_var",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_undef_var",
            params=(("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Fix the undefined value `%low` so the function returns 1:bool iff `%lo <= %x && %x <= %hi`.",
            acceptance_desc="(5,1,10)->1; (1,1,10)->1; (10,1,10)->1; (0,1,10)->0; (11,1,10)->0.",
            stub_body=(
                "entry:\n"
                "  %c1: bool = ge.i64 %x, %low\n"
                "  %c2: bool = le.i64 %x, %hi\n"
                "  %r: bool = and.bool %c1, %c2\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %c1: bool = ge.i64 %x, %lo\n"
                "  %c2: bool = le.i64 %x, %hi\n"
                "  %r: bool = and.bool %c1, %c2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "bool",
                [(5, 1, 10), (1, 1, 10), (10, 1, 10), (0, 1, 10), (-5, 1, 10), (5, -10, -1), (11, 1, 10), (-3, -5, -1)],
                lambda x, lo, hi: lo <= x <= hi,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_dom_leak",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_dom_leak",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the dominance violation (`%val` defined only in `pos` branch used in `merge`): return `2 * %x + 1` if %x >= 0 else `1 - %x`.",
            acceptance_desc="5->11; 0->1; -4->5.",
            stub_body=(
                "entry:\n"
                "  %ge0: bool = ge.i64 %x, 0:i64\n"
                "  br %ge0, pos, neg\n"
                "pos:\n"
                "  %val: i64 = mul.i64 %x, 2:i64\n"
                "  br merge\n"
                "neg:\n"
                "  %nv: i64 = sub.i64 0:i64, %x\n"
                "  br merge\n"
                "merge:\n"
                "  %r: i64 = add.i64 %val, 1:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %ge0: bool = ge.i64 %x, 0:i64\n"
                "  br %ge0, pos, neg\n"
                "pos:\n"
                "  %val: i64 = mul.i64 %x, 2:i64\n"
                "  br merge(%val)\n"
                "neg:\n"
                "  %nv: i64 = sub.i64 0:i64, %x\n"
                "  br merge(%nv)\n"
                "merge(%m: i64):\n"
                "  %r: i64 = add.i64 %m, 1:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-10,), (-4,), (-1,), (0,), (1,), (5,)],
                lambda x: (2 * x + 1) if x >= 0 else (1 - x),
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_block_arg_count",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_block_arg_count",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the block argument arity mismatch on the backedge `br loop(%i2)` so the function returns `sum_{i=1..%n} (i * 3)` (0 if %n <= 0).",
            acceptance_desc="0->0, 1->3, 4->30, -1->0.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %t: i64 = mul.i64 %i, 3:i64\n"
                "  %acc2: i64 = add.i64 %acc, %t\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret %acc"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %t: i64 = mul.i64 %i, 3:i64\n"
                "  %acc2: i64 = add.i64 %acc, %t\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (4,), (10,)],
                lambda n: 0 if n <= 0 else 3 * n * (n + 1) // 2,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_effect_no_alloc",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_effect_no_alloc",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Fix the `no_alloc`/`pure` effect violation (remove the unnecessary `alloca`/`store`/`load` scratch slot) so the function purely returns `(%a + %b) * (%a - %b)`.",
            acceptance_desc="(5,3)->16; (2,5)->-21; (4,4)->0.",
            stub_body=(
                "entry:\n"
                "  %tmp: ptr = alloca 8:i64\n"
                "  %s: i64 = add.i64 %a, %b\n"
                "  store.i64 %tmp, %s\n"
                "  %s2: i64 = load.i64 %tmp\n"
                "  %d: i64 = sub.i64 %a, %b\n"
                "  %r: i64 = mul.i64 %s2, %d\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %s: i64 = add.i64 %a, %b\n"
                "  %d: i64 = sub.i64 %a, %b\n"
                "  %r: i64 = mul.i64 %s, %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(5, 3), (2, 5), (4, 4), (-3, 2), (0, 7)],
                lambda a, b: (a + b) * (a - b),
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_effect_leaf_call",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_effect_leaf_call",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            neighbors_source=(
                "fn h4_nbr_inc5(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %r: i64 = add.i64 %v, 5:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("h4_nbr_inc5",),
            contract="Fix the `leaf` effect violation by inlining `h4_nbr_inc5` (`%x + 5`) instead of calling it, returning `(%x + 5) * 2`.",
            acceptance_desc="0->10; 3->16; -5->0.",
            stub_body=(
                "entry:\n"
                "  %t: i64 = call h4_nbr_inc5(%x)\n"
                "  %r: i64 = mul.i64 %t, 2:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %t: i64 = add.i64 %x, 5:i64\n"
                "  %r: i64 = mul.i64 %t, 2:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (3,), (-5,), (-10,), (7,)],
                lambda x: (x + 5) * 2,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_missing_ret",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_missing_ret",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the missing terminator in block `pos` so the function returns `%x * 3` when %x > 0 and `-%x` when %x <= 0.",
            acceptance_desc="4->12; 0->0; -7->7.",
            stub_body=(
                "entry:\n"
                "  %gt0: bool = gt.i64 %x, 0:i64\n"
                "  br %gt0, pos, neg\n"
                "pos:\n"
                "  %p: i64 = mul.i64 %x, 3:i64\n"
                "neg:\n"
                "  %n: i64 = sub.i64 0:i64, %x\n"
                "  ret %n"
            ),
            reference_body=(
                "entry:\n"
                "  %gt0: bool = gt.i64 %x, 0:i64\n"
                "  br %gt0, pos, neg\n"
                "pos:\n"
                "  %p: i64 = mul.i64 %x, 3:i64\n"
                "  ret %p\n"
                "neg:\n"
                "  %n: i64 = sub.i64 0:i64, %x\n"
                "  ret %n"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-7,), (-1,), (0,), (1,), (4,)],
                lambda x: 3 * x if x > 0 else -x,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_untyped_const_f32",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_untyped_const_f32",
            params=(("%x", "f32"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Fix the untyped float literals so the function returns `2.5 * %x + 1.0` in f32.",
            acceptance_desc="0.0->1.0; 2.0->6.0; -4.0->-9.0.",
            stub_body=(
                "entry:\n"
                "  %r: f32 = fma.f32 %x, 2.5, 1.0\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: f32 = fma.f32 %x, 2.5:f32, 1.0:f32\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "f32",
                [(0.0,), (2.0,), (-4.0,), (0.5,)],
                lambda x: 2.5 * x + 1.0,
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_cast_missing_sext",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_cast_missing_sext",
            params=(("%a", "i64"), ("%b", "i32")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the i64/i32 type mismatch by sign-extending %b (`sext.i64`) before adding to %a.",
            acceptance_desc="(100,-5)->95; (0,-1)->-1; (10,20)->30.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = add.i64 %a, %b\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %wb: i64 = sext.i64 %b\n"
                "  %r: i64 = add.i64 %a, %wb\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i64", "i32"), "i64",
                [(100, -5), (0, -1), (10, 20), (-50, -25), (10000000000, -1)],
                lambda a, b: a + _s32(b),
            ),
        ),
        V3TaskDef(
            task_id="h4_rc_wrong_lit_type_f32",
            stratum="repair_compile",
            category="repair",
            fn_name="h4_rc_wrong_lit_type_f32",
            params=(("%x", "f32"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Fix the literal type mismatch (`0:i64` used in `max.f32`) so the function returns `max.f32(%x, 0.0:f32)` (ReLU).",
            acceptance_desc="-2.5->0.0; 0.0->0.0; 3.25->3.25.",
            stub_body=(
                "entry:\n"
                "  %r: f32 = max.f32 %x, 0:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: f32 = max.f32 %x, 0.0:f32\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "f32",
                [(-2.5,), (-0.01,), (0.0,), (3.25,)],
                lambda x: max(0.0, x),
            ),
        ),
        # --- repair_semantic (12) ---
        V3TaskDef(
            task_id="h4_rs_off_by_one_lt_le",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_off_by_one_lt_le",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the off-by-one loop condition so the function returns sum_{k=1..%n} k inclusive (0 if %n <= 0).",
            acceptance_desc="0->0; 1->1; 5->15; 10->55; -2->0.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %k, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %acc2: i64 = add.i64 %acc, %k\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%k2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(1:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %k, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %acc2: i64 = add.i64 %acc, %k\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br loop(%k2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (2,), (5,), (10,)],
                lambda n: 0 if n <= 0 else n * (n + 1) // 2,
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_wrong_stride_i64_4",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_wrong_stride_i64_4",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Fix the wrong element byte stride (4 instead of 8 for i64) so the function returns the sum of i64 array %a[0..%n) (0 if %n <= 0).",
            acceptance_desc="[10,20,30]->60; [-5,12]->7; empty->0.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = add.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = add.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [10], "n": 0}, {"a": [10], "n": -1}, {"a": [7], "n": 1}, {"a": [10, 20, 30], "n": 3}, {"a": [-5, 12, -3, 8], "n": 4}],
                lambda tc: sum(tc["a"][: max(0, tc["n"])]),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_sar_vs_shr_u64",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_sar_vs_shr_u64",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the shift bug (`sar.i64` sign-extends negative inputs) so the function returns the logical unsigned right shift `%x >>> 8`.",
            acceptance_desc="-1 -> 0x00FFFFFFFFFFFFFF; 0x1234 -> 0x12.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = sar.i64 %x, 8:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: i64 = shr.i64 %x, 8:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (0x1234,), (-1,), (-256,), (-9223372036854775808,), (0x7FFFFFFFFFFFFFFF,)],
                lambda x: _s64(_u64(x) >> 8),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_inverted_select_min",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_inverted_select_min",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the swapped select operands so the function returns the signed MINIMUM `min(%a, %b)`.",
            acceptance_desc="(3,9)->3; (9,3)->3; (-8,-2)->-8.",
            stub_body=(
                "entry:\n"
                "  %lt: bool = lt.i64 %a, %b\n"
                "  %r: i64 = select.i64 %lt, %b, %a\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %lt: bool = lt.i64 %a, %b\n"
                "  %r: i64 = select.i64 %lt, %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(3, 9), (9, 3), (-8, -2), (-2, -8), (5, 5), (-1, 1)],
                lambda a, b: min(a, b),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_wrong_init_max_zero",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_wrong_init_max_zero",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Fix the accumulator initialization bug (initialized to 0 instead of a[0], breaking all-negative arrays) so the function returns the maximum element of i64 array %a[0..%n) (0 if %n <= 0).",
            acceptance_desc="[-10,-3,-7]->-3; [4,9,2]->9; empty->0.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %best: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %gt: bool = gt.i64 %v, %best\n"
                "  %best2: i64 = select.i64 %gt, %v, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %best2)\n"
                "done:\n"
                "  ret %best"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br loop(1:i64, %v0)\n"
                "loop(%i: i64, %best: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %gt: bool = gt.i64 %v, %best\n"
                "  %best2: i64 = select.i64 %gt, %v, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %best2)\n"
                "done:\n"
                "  ret %best"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [-5], "n": 0}, {"a": [-5], "n": -1}, {"a": [-5], "n": 1}, {"a": [-10, -3, -7], "n": 3}, {"a": [4, 9, 2], "n": 3}],
                lambda tc: 0 if tc["n"] <= 0 else max(tc["a"][: tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_signed_vs_unsigned_rem",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_signed_vs_unsigned_rem",
            params=(("%u", "i64"), ("%m", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the signed/unsigned remainder bug (`rem.i64` instead of `urem.i64`) so unsigned 64-bit `%u urem %m` works for values with bit 63 set (0:i64 if %m == 0).",
            acceptance_desc="(-1, 10)->5 (2^64-1 mod 10 = 5); (17,5)->2; (9,0)->0.",
            stub_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %m, 0:i64\n"
                "  br %z, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %r: i64 = rem.i64 %u, %m\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %m, 0:i64\n"
                "  br %z, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %r: i64 = urem.i64 %u, %m\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(9, 0), (17, 5), (-1, 10), (-1, 7), (-9223372036854775808, 3), (-2, 16)],
                lambda u, m: 0 if m == 0 else _s64(_u64(u) % _u64(m)),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_missing_zero_div_guard",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_missing_zero_div_guard",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the crash on %b == 0 (the stub evaluates `div.i64` eagerly before `select.i64`!) by branching on `%b == 0` so safe division returns 0:i64 when %b == 0 else `%a / %b`.",
            acceptance_desc="(10,2)->5; (-9,4)->-2; (7,0)->0.",
            stub_body=(
                "entry:\n"
                "  %q: i64 = div.i64 %a, %b\n"
                "  %z: bool = eq.i64 %b, 0:i64\n"
                "  %r: i64 = select.i64 %z, 0:i64, %q\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %b, 0:i64\n"
                "  br %z, ret0, calc\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "calc:\n"
                "  %q: i64 = div.i64 %a, %b\n"
                "  ret %q"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(7, 0), (0, 0), (10, 2), (-9, 4), (15, -3), (-20, -4)],
                lambda a, b: 0 if b == 0 else int(a / b),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_wrong_load_width_byte",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_wrong_load_width_byte",
            params=(("%p", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Fix the wrong load width (`load.i64` reads 8 bytes instead of 1 unsigned byte!) so the function returns the sum of the first %n unsigned bytes at %p using `load8.i64` (0 if %n <= 0).",
            acceptance_desc="'ABC'->65+66+67=198; empty->0.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %b: i64 = load.i64 %bp\n"
                "  %acc2: i64 = add.i64 %acc, %b\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %b: i64 = load8.i64 %bp\n"
                "  %acc2: i64 = add.i64 %acc, %b\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice_ret", "i64",
                [{"s": "ABC", "n": 0}, {"s": "ABC", "n": -1}, {"s": "A", "n": 1}, {"s": "ABC"}, {"s": "rigai"}],
                lambda tc: sum(ord(c) for c in tc["s"][: max(0, tc.get("n", len(tc["s"])))]),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_wrong_bit_extract",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_wrong_bit_extract",
            params=(("%x", "i64"), ("%k", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the bit-extraction bug (the stub computes `%x & %k` instead of extracting bit `(%k & 63)`) so the function returns `(%x >>> (%k & 63)) & 1`.",
            acceptance_desc="(8,3)->1; (8,2)->0; (-1,63)->1; (1,64)->1.",
            stub_body=(
                "entry:\n"
                "  %km: i64 = and.i64 %k, 63:i64\n"
                "  %r: i64 = and.i64 %x, %km\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %km: i64 = and.i64 %k, 63:i64\n"
                "  %s: i64 = shr.i64 %x, %km\n"
                "  %r: i64 = and.i64 %s, 1:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(8, 3), (8, 2), (0, 0), (1, 0), (1, 64), (-1, 63), (-9223372036854775808, 63), (0x100, 8)],
                lambda x, k: (_u64(x) >> (k & 63)) & 1,
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_stale_loop_acc",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_stale_loop_acc",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Fix the backedge bug (passes stale `%acc` instead of `%acc2`) so the function returns `%n!` (factorial of %n; 1 if %n <= 1).",
            acceptance_desc="0->1; 1->1; 5->120; 7->5040.",
            stub_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, ret1, loop(2:i64, 1:i64)\n"
                "ret1:\n"
                "  ret 1:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %acc2: i64 = mul.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc)\n"
                "done:\n"
                "  ret %acc"
            ),
            reference_body=(
                "entry:\n"
                "  %le1: bool = le.i64 %n, 1:i64\n"
                "  br %le1, ret1, loop(2:i64, 1:i64)\n"
                "ret1:\n"
                "  ret 1:i64\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %go: bool = le.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %acc2: i64 = mul.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (5,), (7,), (10,)],
                lambda n: 1 if n <= 1 else math.factorial(n),
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_wrong_fma_sign",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_wrong_fma_sign",
            params=(("%a", "f32"), ("%b", "f32"), ("%c", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Fix the sign bug so the function returns `%a * %b - %c` in f32 (the stub computes `%a * %b + %c`).",
            acceptance_desc="(3,4,5)->7.0; (2,-3,4)->-10.0; (1,1,-2)->3.0.",
            stub_body=(
                "entry:\n"
                "  %r: f32 = fma.f32 %a, %b, %c\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %nc: f32 = sub.f32 0.0:f32, %c\n"
                "  %r: f32 = fma.f32 %a, %b, %nc\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(3.0, 4.0, 5.0), (2.0, -3.0, 4.0), (1.0, 1.0, -2.0), (0.5, 6.0, 3.0)],
                lambda a, b, c: a * b - c,
            ),
        ),
        V3TaskDef(
            task_id="h4_rs_wrong_ptr_stride_f32",
            stratum="repair_semantic",
            category="repair",
            fn_name="h4_rs_wrong_ptr_stride_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Fix the pointer offset bug (advances by %i bytes instead of `%i * 4` bytes) so the function negates every f32 element in %a[0..%n) in place (`a[i] = -a[i]`; no-op if %n <= 0).",
            acceptance_desc="[1.5,-2.0,0.0,4.25] -> [-1.5,2.0,0.0,-4.25].",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %p: ptr = ptradd.ptr %a, %i\n"
                "  %v: f32 = load.f32 %p\n"
                "  %nv: f32 = sub.f32 0.0:f32, %v\n"
                "  store.f32 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %nv: f32 = sub.f32 0.0:f32, %v\n"
                "  store.f32 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "inplace_f32",
                [
                    {"a": [1.0, 2.0], "n": 0},
                    {"a": [1.0, 2.0], "n": -1},
                    {"a": [3.5], "n": 1},
                    {"a": [1.5, -2.0, 0.0, 4.25], "n": 4},
                ],
                lambda tc: tc["a"] if tc["n"] <= 0 else [-x for x in tc["a"][: tc["n"]]],
            ),
        ),
    ]


# ===========================================================================
# Stratum 9: gpu_kernel (12 SEALED v4 SPIR-V `kernel fn` tasks)
# ===========================================================================

def holdout_v4_gpu_kernel_defs() -> list[V3TaskDef]:
    n1 = 23  # Non-multiple of workgroup=16 to guard bounds check!
    x1 = [float(i - 10) * 0.5 for i in range(n1)]
    y1 = [float(20 - i) * 0.25 for i in range(n1)]
    z1 = [float((i % 5) - 2) * 1.25 for i in range(n1)]
    i32_a = [-1, 0, 1, -2, 2] + [(i * 17 - 100) for i in range(n1 - 5)]
    i64_a = [(i * 100000 - 500000) for i in range(n1)]
    w2d, h2d = 5, 3  # Rectangular 5x3 (15 elems, non-square!)
    a2d = [float(i + 1) * 0.5 for i in range(w2d * h2d)]
    b2d = [float(15 - i) * 0.25 for i in range(w2d * h2d)]
    m_rows, m_cols = 3, 5  # Rectangular 3x5 -> transposed 5x3!
    mat_in = [i * 3 - 10 for i in range(m_rows * m_cols)]
    mat_t = [mat_in[r * m_cols + c] for c in range(m_cols) for r in range(m_rows)]

    return [
        V3TaskDef(
            task_id="h4_k_saxpy_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_saxpy_f32",
            params=(("%out", "ptr"), ("%x", "ptr"), ("%y", "ptr"), ("%alpha", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = %alpha * x[gid] + y[gid]` (f32, 4-byte stride), else return.",
            acceptance_desc="23-elem f32 SAXPY with 8 sentinel tail guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %px: ptr = ptradd.ptr %x, %off\n"
                "  %py: ptr = ptradd.ptr %y, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vx: f32 = load.f32 %px\n"
                "  %vy: f32 = load.f32 %py\n"
                "  %r: f32 = fma.f32 %alpha, %vx, %vy\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 8,
                [("out_buf", None), ("in_f32", x1), ("in_f32", y1), ("f32", -2.5), ("i64", n1)],
                (2, 1, 1),
                [-2.5 * a + b for a, b in zip(x1, y1)],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_square_diff_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_square_diff_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = (a[gid] - b[gid])^2` in f32, else return.",
            acceptance_desc="23-elem squared difference with 8 sentinel tail guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %d: f32 = sub.f32 %va, %vb\n"
                "  %r: f32 = mul.f32 %d, %d\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 8,
                [("out_buf", None), ("in_f32", x1), ("in_f32", y1), ("i64", n1)],
                (2, 1, 1),
                [(a - b) ** 2 for a, b in zip(x1, y1)],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_relu_bias_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_relu_bias_f32",
            params=(("%out", "ptr"), ("%x", "ptr"), ("%bias", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = max.f32(0.0:f32, x[gid] + %bias)`, else return.",
            acceptance_desc="23-elem fused bias+ReLU with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %px: ptr = ptradd.ptr %x, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vx: f32 = load.f32 %px\n"
                "  %s: f32 = add.f32 %vx, %bias\n"
                "  %r: f32 = max.f32 %s, 0.0:f32\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 8,
                [("out_buf", None), ("in_f32", x1), ("f32", 1.25), ("i64", n1)],
                (2, 1, 1),
                [max(0.0, a + 1.25) for a in x1],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_reciprocal_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_reciprocal_f32",
            params=(("%out", "ptr"), ("%x", "ptr"), ("%eps", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = 1.0:f32 / (abs.f32(x[gid]) + %eps)`, else return.",
            acceptance_desc="23-elem guarded reciprocal with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %px: ptr = ptradd.ptr %x, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vx: f32 = load.f32 %px\n"
                "  %ax: f32 = abs.f32 %vx\n"
                "  %den: f32 = add.f32 %ax, %eps\n"
                "  %r: f32 = div.f32 1.0:f32, %den\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 8,
                [("out_buf", None), ("in_f32", x1), ("f32", 0.5), ("i64", n1)],
                (2, 1, 1),
                [1.0 / (abs(a) + 0.5) for a in x1],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_blend_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_blend_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%w", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = a[gid] * %w + b[gid] * (1.0:f32 - %w)`, else return.",
            acceptance_desc="23-elem weighted blend (w=0.25) with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %omw: f32 = sub.f32 1.0:f32, %w\n"
                "  %tb: f32 = mul.f32 %vb, %omw\n"
                "  %r: f32 = fma.f32 %va, %w, %tb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 8,
                [("out_buf", None), ("in_f32", x1), ("in_f32", y1), ("f32", 0.25), ("i64", n1)],
                (2, 1, 1),
                [a * 0.25 + b * 0.75 for a, b in zip(x1, y1)],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_bit_and_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_bit_and_i32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%mask", "i32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = a[gid] & %mask` (i32, 4-byte stride), else return.",
            acceptance_desc="23-elem i32 bitwise AND with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: i32 = load.i32 %pa\n"
                "  %r: i32 = and.i32 %va, %mask\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 8,
                [("out_buf", None), ("in_i32", i32_a), ("i32", 0x5A), ("i64", n1)],
                (2, 1, 1),
                [_s32(a & 0x5A) for a in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_abs_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_abs_i32",
            params=(("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` store signed absolute value `|x[gid]|` (i32, 4-byte stride) into `out[gid]`, else return.",
            acceptance_desc="23-elem signed i32 abs with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %px: ptr = ptradd.ptr %x, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vx: i32 = load.i32 %px\n"
                "  %neg: bool = lt.i32 %vx, 0:i32\n"
                "  %nx: i32 = sub.i32 0:i32, %vx\n"
                "  %r: i32 = select.i32 %neg, %nx, %vx\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 8,
                [("out_buf", None), ("in_i32", i32_a), ("i64", n1)],
                (2, 1, 1),
                [abs(a) for a in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_sub_const_i64",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_sub_const_i64",
            params=(("%out", "ptr"), ("%x", "ptr"), ("%c", "i64"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute `out[gid] = x[gid] - %c` (i64, 8-byte stride), else return.",
            acceptance_desc="23-elem i64 subtract constant with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 8:i64\n"
                "  %px: ptr = ptradd.ptr %x, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vx: i64 = load.i64 %px\n"
                "  %r: i64 = sub.i64 %vx, %c\n"
                "  store.i64 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i64", n1, 8,
                [("out_buf", None), ("in_i64", i64_a), ("i64", 12345), ("i64", n1)],
                (2, 1, 1),
                [a - 12345 for a in i64_a],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_select_pos_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_select_pos_f32",
            params=(("%out", "ptr"), ("%cond", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` store `a[gid]` if `cond[gid] > 0.0:f32` else `b[gid]` into `out[gid]`, else return.",
            acceptance_desc="23-elem f32 masked select with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %pc: ptr = ptradd.ptr %cond, %off\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vc: f32 = load.f32 %pc\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %pos: bool = gt.f32 %vc, 0.0:f32\n"
                "  %r: f32 = select.f32 %pos, %va, %vb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 8,
                [("out_buf", None), ("in_f32", z1), ("in_f32", x1), ("in_f32", y1), ("i64", n1)],
                (2, 1, 1),
                [a if c > 0.0 else b for c, a, b in zip(z1, x1, y1)],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_mul_shift_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_mul_shift_i32",
            params=(("%out", "ptr"), ("%x", "ptr"), ("%scale", "i32"), ("%shift", "i32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(16, 1, 1),
            contract="SPIR-V GPU compute kernel (`workgroup [16, 1, 1]`): for `gid = global_id 0:i64`, if `gid < %n` compute fixed-point rescale `out[gid] = sar.i32(mul.i32(x[gid], %scale), %shift)` (i32, 4-byte stride), else return.",
            acceptance_desc="23-elem signed fixed-point mul+sar with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gid: i64 = global_id 0:i64\n"
                "  %ok: bool = lt.i64 %gid, %n\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %off: i64 = mul.i64 %gid, 4:i64\n"
                "  %px: ptr = ptradd.ptr %x, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %vx: i32 = load.i32 %px\n"
                "  %p: i32 = mul.i32 %vx, %scale\n"
                "  %r: i32 = sar.i32 %p, %shift\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 8,
                [("out_buf", None), ("in_i32", i32_a), ("i32", 5), ("i32", 2), ("i64", n1)],
                (2, 1, 1),
                [_s32(_s32(a * 5) >> 2) for a in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_2d_add_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_2d_add_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%w", "i64"), ("%h", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(4, 4, 1),
            contract="2D SPIR-V GPU kernel (`workgroup [4, 4, 1]`): read `gx = global_id 0:i64` and `gy = global_id 1:i64`; if `gx < %w` AND `gy < %h`, set `idx = gy * %w + gx` and store `out[idx] = a[idx] + b[idx]` (f32, 4-byte stride), else return.",
            acceptance_desc="Rectangular 5x3 grid dispatched as 2x1 workgroups with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %gx: i64 = global_id 0:i64\n"
                "  %gy: i64 = global_id 1:i64\n"
                "  %okx: bool = lt.i64 %gx, %w\n"
                "  %oky: bool = lt.i64 %gy, %h\n"
                "  %ok: bool = and.bool %okx, %oky\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %row: i64 = mul.i64 %gy, %w\n"
                "  %idx: i64 = add.i64 %row, %gx\n"
                "  %off: i64 = mul.i64 %idx, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %r: f32 = add.f32 %va, %vb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", w2d * h2d, 8,
                [("out_buf", None), ("in_f32", a2d), ("in_f32", b2d), ("i64", w2d), ("i64", h2d)],
                (2, 1, 1),
                [a + b for a, b in zip(a2d, b2d)],
            ),
        ),
        V3TaskDef(
            task_id="h4_k_2d_transpose_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h4_k_2d_transpose_i32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%rows", "i64"), ("%cols", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(4, 4, 1),
            contract="2D SPIR-V GPU matrix transpose kernel (`workgroup [4, 4, 1]`): read `col = global_id 0:i64` and `row = global_id 1:i64`; if `col < %cols` AND `row < %rows`, copy `out[col * %rows + row] = inp[row * %cols + col]` (i32, 4-byte stride), else return.",
            acceptance_desc="Rectangular 3x5 -> 5x3 i32 transpose with 8 sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %c: i64 = global_id 0:i64\n"
                "  %r: i64 = global_id 1:i64\n"
                "  %okc: bool = lt.i64 %c, %cols\n"
                "  %okr: bool = lt.i64 %r, %rows\n"
                "  %ok: bool = and.bool %okc, %okr\n"
                "  br %ok, body, done\n"
                "body:\n"
                "  %rc: i64 = mul.i64 %r, %cols\n"
                "  %si: i64 = add.i64 %rc, %c\n"
                "  %so: i64 = mul.i64 %si, 4:i64\n"
                "  %cr: i64 = mul.i64 %c, %rows\n"
                "  %di: i64 = add.i64 %cr, %r\n"
                "  %do: i64 = mul.i64 %di, 4:i64\n"
                "  %ps: ptr = ptradd.ptr %inp, %so\n"
                "  %pd: ptr = ptradd.ptr %out, %do\n"
                "  %v: i32 = load.i32 %ps\n"
                "  store.i32 %pd, %v\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", m_rows * m_cols, 8,
                [("out_buf", None), ("in_i32", mat_in), ("i64", m_rows), ("i64", m_cols)],
                (2, 1, 1),
                mat_t,
            ),
        ),
    ]


# ===========================================================================
# Stratum 10: clarify (16 SEALED v4 genuinely ambiguous tasks)
# ===========================================================================

def holdout_v4_clarify_defs() -> list[V3TaskDef]:
    specs = [
        (
            "h4_clar_empty_mean_f32",
            (("%a", "ptr"), ("%n", "i64")),
            "f32",
            ("pure", "no_alloc", "leaf"),
            "Return the average of the %n f32 values at %a. (The caller has not specified what value to return when %n <= 0: 0.0, NaN, or a sentinel.)",
            "Should empty/non-positive length (%n <= 0) return 0.0:f32, NaN, or another sentinel value?",
        ),
        (
            "h4_clar_quant_round_mode",
            (("%dst", "ptr"), ("%src", "ptr"), ("%scale", "f32"), ("%n", "i64")),
            "void",
            ("no_syscall", "no_alloc", "leaf"),
            "Quantize f32 values in %src into signed 8-bit integers in %dst using %scale.",
            "Should %scale be multiplied or divided, what rounding mode should be used (ties-to-even, away-from-zero, truncate), and should clamping use [-127, 127] or [-128, 127]?",
        ),
        (
            "h4_clar_conv_border_mode",
            (("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            "void",
            ("no_syscall", "no_alloc", "leaf"),
            "Apply a 3-tap smoothing filter [0.25, 0.5, 0.25] to the f32 signal %src of length %n and write to %dst.",
            "What boundary handling should be used at i=0 and i=%n-1: zero-padding, clamp-to-edge replication, mirror reflection, or valid-only output?",
        ),
        (
            "h4_clar_softmax_temp",
            (("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            "void",
            ("no_syscall", "no_alloc"),
            "Compute temperature-scaled softmax probabilities over the %n logits in %src and write them to %dst.",
            "What softmax temperature value should be used, and what should happen when %n <= 0?",
        ),
        (
            "h4_clar_percentile_interp",
            (("%a", "ptr"), ("%n", "i64"), ("%p", "f32")),
            "f32",
            ("pure", "no_alloc", "leaf"),
            "Return the %p-th percentile of sorted ascending f32 array %a of length %n.",
            "Is %p in [0, 1] or [0, 100], which interpolation method should be used (linear, nearest, lower, upper), and what should be returned when %n <= 0?",
        ),
        (
            "h4_clar_bit_order_msb_lsb",
            (("%flags", "ptr"),),
            "i64",
            ("pure", "no_alloc", "leaf"),
            "Pack 8 boolean bytes from %flags into a single 8-bit integer.",
            "Does %flags[0] map to bit 0 (LSB-first) or bit 7 (MSB-first), and are non-zero bytes treated as true or only 1?",
        ),
        (
            "h4_clar_csv_quote_escape",
            (("%buf", "ptr"), ("%n", "i64")),
            "i64",
            ("pure", "no_alloc", "leaf"),
            "Count the number of fields in a delimited record buffer %buf of length %n.",
            "Which delimiter byte separates fields (comma, tab, etc.), should quoted delimiters be ignored, and how should an empty buffer be counted (0 or 1)?",
        ),
        (
            "h4_clar_datetime_epoch",
            (("%ts", "i64"),),
            "i64",
            ("pure", "leaf"),
            "Convert an integer timestamp %ts into a day-of-week index (0..6).",
            "What are the units and epoch of %ts (Unix seconds vs milliseconds vs days since 1970-01-01), and does 0 represent Sunday or Monday?",
        ),
        (
            "h4_clar_color_space_luma",
            (("%r", "f32"), ("%g", "f32"), ("%b", "f32")),
            "f32",
            ("pure", "leaf"),
            "Convert an RGB color (%r, %g, %b) to grayscale luminance.",
            "Which luminance coefficients should be used: BT.601 (0.299/0.587/0.114), BT.709 (0.2126/0.7152/0.0722), BT.2020, or equal-weight average?",
        ),
        (
            "h4_clar_sparse_tie_break",
            (("%a", "ptr"), ("%n", "i64"), ("%k", "i64")),
            "i64",
            ("pure", "no_alloc", "leaf"),
            "Return the index of the %k-th largest element in i64 array %a of length %n.",
            "Is %k 0-based or 1-based, how should duplicate values be ordered/tie-broken, and what should be returned when %k is out of range?",
        ),
        (
            "h4_clar_crc_polynomial",
            (("%p", "ptr"), ("%n", "i64")),
            "i64",
            ("pure", "no_alloc", "leaf"),
            "Compute a 32-bit CRC checksum over the %n bytes at %p.",
            "Which CRC-32 variant/polynomial (IEEE 0xEDB88320, Castagnoli CRC-32C 0x82F63B78, etc.), initial seed, reflection, and final XOR mask should be used?",
        ),
        (
            "h4_clar_matrix_storage_order",
            (("%mat", "ptr"), ("%rows", "i64"), ("%cols", "i64"), ("%idx", "i64")),
            "f32",
            ("pure", "no_alloc", "leaf"),
            "Return the sum of slice %idx of a %rows x %cols f32 matrix stored in flat buffer %mat.",
            "Is %mat stored in row-major or column-major order, and does %idx select a row or a column?",
        ),
        (
            "h4_clar_neg_modulus_sign",
            (("%a", "i64"), ("%b", "i64")),
            "i64",
            ("pure", "leaf"),
            "Compute the modulus of signed integers %a and %b.",
            "For negative %a or %b, should the result follow truncated (C/Rig `rem`), floored (Python), or non-negative Euclidean convention, and what should happen when %b == 0?",
        ),
        (
            "h4_clar_bloom_hash_count",
            (("%bits", "ptr"), ("%size", "i64"), ("%key", "i64")),
            "void",
            ("no_syscall", "no_alloc", "leaf"),
            "Insert integer %key into the Bloom filter bitset at %bits of size %size.",
            "Is %size measured in bits or bytes, how many hash probes k should be set, and which hash function(s) should be used?",
        ),
        (
            "h4_clar_audio_clip_policy",
            (("%a", "i32"), ("%b", "i32")),
            "i32",
            ("pure", "leaf"),
            "Mix two audio PCM samples %a and %b into one output sample.",
            "Should mixing sum-and-saturate, average `(a+b)/2`, or wrap, and if saturating what PCM bit width (16-bit [-32768, 32767] vs 32-bit) applies?",
        ),
        (
            "h4_clar_kernel_out_of_grid",
            (("%out", "ptr"), ("%inp", "ptr"), ("%w", "i64"), ("%h", "i64")),
            "void",
            (),
            "2D GPU kernel (`workgroup [8, 8, 1]`): apply an image filter to a %w x %h f32 image.",
            "Which exact image filter formula should be applied (and what radius/weights), and should threads with gx >= %w or gy >= %h skip writes or clamp coordinates?",
        ),
    ]

    out: list[V3TaskDef] = []
    for tid, params, ret, effs, contract, ref_q in specs:
        is_k = tid == "h4_clar_kernel_out_of_grid"
        out.append(
            V3TaskDef(
                task_id=tid,
                stratum="clarify",
                category="clarify",
                fn_name=tid,
                params=params,
                ret=ret,
                effects=effs,
                contract=contract,
                acceptance_desc="Contract is underspecified; worker must ask a concise clarification question via CLARIFY: instead of guessing.",
                stub_body=default_stub_for(ret),
                reference_body=None,
                reference_clarification=ref_q,
                is_kernel=is_k,
                workgroup=(8, 8, 1) if is_k else None,
                oracle_factory=None,
            )
        )
    return out
