"""SEALED eval_holdout_v3 Part B: Strata 5-8 (multi_std=16, repair_compile=12, repair_semantic=12, gpu_kernel=12, clarify=16 -> 68 tasks)."""

from __future__ import annotations

import math
from rigai.oracles_v3 import (
    make_bytes_oracle,
    make_f32x4_oracle,
    make_i64_2buf_oracle,
    make_i64_arr_mut_oracle,
    make_i64_arr_scan_oracle,
    make_kernel_oracle,
    make_scalar_i32_oracle,
    make_scalar_i64_oracle,
)
from rigai.tasks_v3_common import V3TaskDef, default_stub_for


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


# ===========================================================================
# Stratum 5: multi_std (16 SEALED tasks — distinct from dev_v3)
# ===========================================================================

def holdout_multi_std_defs() -> list[V3TaskDef]:
    def _smoothstep_v(e0: float, e1: float, v: tuple[float, ...]) -> tuple[float, ...]:
        out = []
        for x in v:
            t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
            out.append(t * t * (3.0 - 2.0 * t))
        return tuple(out)

    def _box3(p: tuple[float, ...], b: tuple[float, ...]) -> float:
        qx = abs(p[0]) - b[0]
        qy = abs(p[1]) - b[1]
        qz = abs(p[2]) - b[2]
        ox = max(qx, 0.0)
        oy = max(qy, 0.0)
        oz = max(qz, 0.0)
        outside = math.sqrt(ox * ox + oy * oy + oz * oz)
        inside = min(max(qx, max(qy, qz)), 0.0)
        return outside + inside

    return [
        V3TaskDef(
            task_id="h3_std_cstr_total_len",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_cstr_total_len",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Return str_len(%a) + str_len(%b) for NUL-terminated C strings %a and %b using `std/str.rig`.",
            acceptance_desc="('abc','de')->5; ('','')->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %la: i64 = call str_len(%a)\n"
                "  %lb: i64 = call str_len(%b)\n"
                "  %r: i64 = add.i64 %la, %lb\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "i64",
                [{"s": "", "s2": ""}, {"s": "abc", "s2": "de"}, {"s": "hello", "s2": ""}, {"s": "rig", "s2": "compiler"}],
                lambda tc: len(tc["s"]) + len(tc["s2"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_cstr_starts_with",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_cstr_starts_with",
            params=(("%s", "ptr"), ("%pre", "ptr")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_starts_with(%p: ptr, %n: i64, %pre: ptr, %pn: i64) -> bool effects [pure, no_alloc]",
            ),
            contract="Return 1:bool iff NUL-terminated string %s starts with NUL-terminated prefix %pre using `str_len` and `str_starts_with` from `std/str.rig`.",
            acceptance_desc="('rigai','rig')->1:bool; ('ri','rig')->0:bool; ('abc','')->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %sn: i64 = call str_len(%s)\n"
                "  %pn: i64 = call str_len(%pre)\n"
                "  %r: bool = call str_starts_with(%s, %sn, %pre, %pn)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "bool",
                [{"s": "rigai", "s2": "rig"}, {"s": "ri", "s2": "rig"}, {"s": "abc", "s2": ""}, {"s": "xyz", "s2": "ab"}],
                lambda tc: tc["s"].startswith(tc["s2"]),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_cstr_contains_sub",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_cstr_contains_sub",
            params=(("%hay", "ptr"), ("%needle", "ptr")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_find(%hay: ptr, %hn: i64, %needle: ptr, %nn: i64) -> i64 effects [pure, no_alloc]",
            ),
            contract="Return 1:bool iff NUL-terminated string %hay contains substring %needle (using `str_len` and `str_find` from `std/str.rig`, where `str_find` returns >= 0 if found else -1).",
            acceptance_desc="('hello world','wor')->1:bool; ('hello','xyz')->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %hn: i64 = call str_len(%hay)\n"
                "  %nn: i64 = call str_len(%needle)\n"
                "  %idx: i64 = call str_find(%hay, %hn, %needle, %nn)\n"
                "  %r: bool = ge.i64 %idx, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "bool",
                [{"s": "hello world", "s2": "wor"}, {"s": "hello", "s2": "xyz"}, {"s": "abc", "s2": ""}, {"s": "ab", "s2": "abc"}],
                lambda tc: tc["s2"] in tc["s"],
            ),
        ),
        V3TaskDef(
            task_id="h3_std_slice_eq_exact",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_slice_eq_exact",
            params=(("%a", "ptr"), ("%an", "i64"), ("%b", "ptr"), ("%bn", "i64")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_eq(%a: ptr, %an: i64, %b: ptr, %bn: i64) -> bool effects [pure, no_alloc]",),
            contract="Return 1:bool iff byte slices (%a, %an) and (%b, %bn) have equal length and identical bytes, calling `str_eq` from `std/str.rig`.",
            acceptance_desc="('rig','rig')->1:bool; ('rig','ri')->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %r: bool = call str_eq(%a, %an, %b, %bn)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice2_ret", "bool",
                [{"s": "rig", "s2": "rig"}, {"s": "rig", "s2": "ri"}, {"s": "", "s2": ""}, {"s": "abc", "s2": "abd"}],
                lambda tc: tc["s"] == tc["s2"],
            ),
        ),
        V3TaskDef(
            task_id="h3_std_slice_all_byte",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_slice_all_byte",
            params=(("%p", "ptr"), ("%n", "i64"), ("%ch", "i64")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/mem.rig",),
            helper_signatures=("fn mem_count_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Return 1:bool iff every byte in slice (%p, %n) equals %ch (return 1:bool if %n <= 0). Use `mem_count_byte` from `std/mem.rig`.",
            acceptance_desc="('aaaa',4,97)->1:bool; ('aaba',4,97)->0:bool; empty->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, ret_true, chk\n"
                "chk:\n"
                "  %cnt: i64 = call mem_count_byte(%p, %n, %ch)\n"
                "  %r: bool = eq.i64 %cnt, %n\n"
                "  ret %r\n"
                "ret_true:\n"
                "  ret 1:bool"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice_ret", "bool",
                [{"s": "", "n": 0, "extra": (97,)}, {"s": "aaaa", "extra": (97,)}, {"s": "aaba", "extra": (97,)}],
                lambda tc: all(ord(c) == tc["extra"][0] for c in tc["s"][:tc.get("n", len(tc["s"]))]),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_cstr_first_idx",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_cstr_first_idx",
            params=(("%s", "ptr"), ("%ch", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_find_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
            contract="Return the 0-based index of the FIRST occurrence of byte %ch in NUL-terminated C string %s, or -1:i64 if absent (using `str_len` and `str_find_byte` from `std/str.rig`).",
            acceptance_desc="('banana',97)->1; ('banana',122)->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %r: i64 = call str_find_byte(%s, %n, %ch)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "i64",
                [{"s": "banana", "extra": (97,)}, {"s": "banana", "extra": (110,)}, {"s": "banana", "extra": (122,)}, {"s": "", "extra": (97,)}],
                lambda tc: tc["s"].find(chr(tc["extra"][0])),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_cstr_le_bool",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_cstr_le_bool",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn cstr_cmp(%a: ptr, %b: ptr) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Return 1:bool iff NUL-terminated C string %a <= %b lexicographically (using `cstr_cmp` from `std/str.rig`, which returns <= 0 when a <= b).",
            acceptance_desc="('ant','bat')->1:bool; ('cat','cat')->1:bool; ('dog','cat')->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %d: i64 = call cstr_cmp(%a, %b)\n"
                "  %r: bool = le.i64 %d, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "bool",
                [{"s": "ant", "s2": "bat"}, {"s": "cat", "s2": "cat"}, {"s": "dog", "s2": "cat"}, {"s": "", "s2": "a"}, {"s": "a", "s2": ""}],
                lambda tc: tc["s"] <= tc["s2"],
            ),
        ),
        V3TaskDef(
            task_id="h3_std_cstr_count_hex",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_cstr_count_hex",
            params=(("%s", "ptr"),),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_hex_digit(%c: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
            contract="Count how many characters in NUL-terminated C string %s are valid hexadecimal digits (`str_hex_digit(byte) >= 0`). Use `str_len`, `load8.i64`, and `str_hex_digit` from `std/str.rig`.",
            acceptance_desc="'0x1A_gF!'->4 ('0','1','A','F'); 'deadBEEF90'->10; ''->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %p: ptr = ptradd.ptr %s, %i\n"
                "  %c: i64 = load8.i64 %p\n"
                "  %hv: i64 = call str_hex_digit(%c)\n"
                "  %ok: bool = ge.i64 %hv, 0:i64\n"
                "  %inc: i64 = zext.i64 %ok\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "i64",
                [{"s": ""}, {"s": "0x1A_gF!"}, {"s": "deadBEEF90"}, {"s": "xyz!@#"}],
                lambda tc: sum(1 for ch in tc["s"] if ch in "0123456789abcdefABCDEF"),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_vec_neg_add",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_vec_neg_add",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_neg(%v: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Compute (-%a) + %b on `f32x4` vectors by calling `vec_neg` from `std/vec.rig` and `add.f32x4`.",
            acceptance_desc="(-(1,2,3,4)) + (5,5,5,5) -> (4,3,2,1).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %na: f32x4 = call vec_neg(%a)\n"
                "  %r: f32x4 = add.f32x4 %na, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32x4",
                [((1.0, 2.0, 3.0, 4.0), (5.0, 5.0, 5.0, 5.0)), ((-2.5, 0.0, 4.5, -1.0), (1.0, 2.0, 3.0, 4.0))],
                lambda a, b: tuple(-a[i] + b[i] for i in range(4)),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_vec_fract_sum",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_vec_fract_sum",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_fract(%x: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Compute the sum of the 4 lane fractional parts of %v using `vec_fract` from `std/vec.rig` (e.g. dot4 with splat 1.0:f32).",
            acceptance_desc="(1.25, 2.5, -0.25, 4.0)->0.25+0.5+0.75+0.0=1.5.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %f: f32x4 = call vec_fract(%v)\n"
                "  %ones: f32x4 = splat.f32x4 1.0:f32\n"
                "  %r: f32 = dot4.f32 %f, %ones\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((1.25, 2.5, -0.25, 4.0),), ((0.125, 0.25, 0.5, 0.125),)],
                lambda v: sum(x - math.floor(x) for x in v),
            ),
        ),
        V3TaskDef(
            task_id="h3_std_vec_smoothstep_scalar",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_vec_smoothstep_scalar",
            params=(("%e0", "f32"), ("%e1", "f32"), ("%x", "f32x4")),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_smoothstep(%e0: f32x4, %e1: f32x4, %x: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Apply lane-wise smoothstep over scalar edges [%e0, %e1] (%e0 < %e1) to `f32x4` %x using `splat.f32x4` and `vec_smoothstep` from `std/vec.rig`.",
            acceptance_desc="edges (0,2) on (-1,0,1,3)->(0,0,0.5,1).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %v0: f32x4 = splat.f32x4 %e0\n"
                "  %v1: f32x4 = splat.f32x4 %e1\n"
                "  %r: f32x4 = call vec_smoothstep(%v0, %v1, %x)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32", "f32", "f32x4"), "f32x4",
                [(0.0, 2.0, (-1.0, 0.0, 1.0, 3.0)), (1.0, 5.0, (1.0, 2.0, 3.0, 5.0))],
                _smoothstep_v,
            ),
        ),
        V3TaskDef(
            task_id="h3_std_vec_box3_dist",
            stratum="multi_std",
            category="implement",
            fn_name="h3_std_vec_box3_dist",
            params=(("%p", "f32x4"), ("%b", "f32x4")),
            ret="f32",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_box3(%p: f32x4, %b: f32x4) -> f32 effects [pure]",),
            contract="Return max(0.0:f32, vec_box3(%p, %b)) (unsigned exterior distance to box with half-extents %b; 0.0 if inside) using `vec_box3` from `std/vec.rig`.",
            acceptance_desc="inside->0.0; outside (4,0,0) for box (1,1,1)->3.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %sd: f32 = call vec_box3(%p, %b)\n"
                "  %r: f32 = max.f32 %sd, 0.0:f32\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32",
                [((0.5, 0.5, 0.5, 0.0), (1.0, 1.0, 1.0, 0.0)), ((4.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0)), ((4.0, 5.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0))],
                lambda p, b: max(0.0, _box3(p, b)),
            ),
        ),
        V3TaskDef(
            task_id="h3_multi_cube_diff",
            stratum="multi_std",
            category="implement",
            fn_name="h3_multi_cube_diff",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn cube_i64(%x: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %sq: i64 = mul.i64 %x, %x\n"
                "  %r: i64 = mul.i64 %sq, %x\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("cube_i64",),
            contract="Return cube_i64(%a) - cube_i64(%b) using local helper `cube_i64`.",
            acceptance_desc="(3,2)->19; (-2,1)->-9.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %ca: i64 = call cube_i64(%a)\n"
                "  %cb: i64 = call cube_i64(%b)\n"
                "  %r: i64 = sub.i64 %ca, %cb\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(3, 2), (-2, 1), (5, 5), (0, -3)],
                lambda a, b: a ** 3 - b ** 3,
            ),
        ),
        V3TaskDef(
            task_id="h3_multi_arr_count_pred",
            stratum="multi_std",
            category="implement",
            fn_name="h3_multi_arr_count_pred",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc"),
            neighbors_source=(
                "fn is_special(%x: i64) -> bool\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %remv: i64 = rem.i64 %x, 7:i64\n"
                "  %r: bool = eq.i64 %remv, 0:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("is_special",),
            contract="Count how many of the first %n elements of %a satisfy helper `is_special(a[i]) == 1:bool`. Return 0:i64 if %n <= 0.",
            acceptance_desc="[0,7,13,14,-7]->4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %ok: bool = call is_special(%v)\n"
                "  %inc: i64 = zext.i64 %ok\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [7], "n": 0}, {"a": [0, 7, 13, 14, -7], "n": 5}, {"a": [1, 2, 3], "n": 3}],
                lambda tc: sum(1 for x in tc["a"][:tc["n"]] if x % 7 == 0),
            ),
        ),
        V3TaskDef(
            task_id="h3_multi_max_pair_helper",
            stratum="multi_std",
            category="implement",
            fn_name="h3_multi_max_pair_helper",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn pair_score(%x: i64, %y: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %t: i64 = mul.i64 %x, 3:i64\n"
                "  %r: i64 = sub.i64 %t, %y\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("pair_score",),
            contract="Return max(pair_score(%a, %b), pair_score(%b, %a)) by calling local helper `pair_score`.",
            acceptance_desc="(2,5)->max(1,13)=13.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %s1: i64 = call pair_score(%a, %b)\n"
                "  %s2: i64 = call pair_score(%b, %a)\n"
                "  %gt: bool = gt.i64 %s1, %s2\n"
                "  %r: i64 = select.i64 %gt, %s1, %s2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(2, 5), (5, 2), (-3, -1), (4, 4)],
                lambda a, b: max(3 * a - b, 3 * b - a),
            ),
        ),
        V3TaskDef(
            task_id="h3_multi_apply_twice",
            stratum="multi_std",
            category="implement",
            fn_name="h3_multi_apply_twice",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn step_fn(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %t: i64 = mul.i64 %v, 2:i64\n"
                "  %r: i64 = add.i64 %t, 5:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("step_fn",),
            contract="Return step_fn(step_fn(%x)) by calling local helper `step_fn` twice.",
            acceptance_desc="0->15; 3->27.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %y: i64 = call step_fn(%x)\n"
                "  %r: i64 = call step_fn(%y)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (3,), (10,)],
                lambda x: 2 * (2 * x + 5) + 5,
            ),
        ),
    ]


# ===========================================================================
# Stratum 6: repair_compile (12) + repair_semantic (12) = 24 SEALED tasks
# ===========================================================================

def holdout_repair_defs() -> list[V3TaskDef]:
    return [
        # ---- 12 compile-error repairs ----
        V3TaskDef(
            task_id="h3_rc_redefined_val",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_redefined_val",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `redefined_value`: compute ((%x + 3) * 2) - 5. Current body reassigns `%t` twice.",
            acceptance_desc="0->1; 4->9.",
            stub_body=(
                "entry:\n"
                "  %t: i64 = add.i64 %x, 3:i64\n"
                "  %t: i64 = mul.i64 %t, 2:i64\n"
                "  %t: i64 = sub.i64 %t, 5:i64\n"
                "  ret %t"
            ),
            reference_body=(
                "entry:\n"
                "  %t1: i64 = add.i64 %x, 3:i64\n"
                "  %t2: i64 = mul.i64 %t1, 2:i64\n"
                "  %r: i64 = sub.i64 %t2, 5:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-10,), (0,), (4,), (15,)],
                lambda x: (x + 3) * 2 - 5,
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_type_mismatch_bool_add",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_type_mismatch_bool_add",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `type_mismatch`: return count of how many of %a and %b are strictly negative (0, 1, or 2). Current body passes `bool` values straight to `add.i64` without `zext.i64`.",
            acceptance_desc="(-1,-2)->2; (-1,5)->1; (0,3)->0.",
            stub_body=(
                "entry:\n"
                "  %na: bool = lt.i64 %a, 0:i64\n"
                "  %nb: bool = lt.i64 %b, 0:i64\n"
                "  %r: i64 = add.i64 %na, %nb\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %na: bool = lt.i64 %a, 0:i64\n"
                "  %nb: bool = lt.i64 %b, 0:i64\n"
                "  %ia: i64 = zext.i64 %na\n"
                "  %ib: i64 = zext.i64 %nb\n"
                "  %r: i64 = add.i64 %ia, %ib\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(-1, -2), (-1, 5), (0, -3), (0, 3)],
                lambda a, b: int(a < 0) + int(b < 0),
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_bad_op_min_i64",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_bad_op_min_i64",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `bad_op_type`: return signed minimum of %a and %b. Rig has NO `min.i64` op; use `lt.i64` + `select.i64`.",
            acceptance_desc="(5,2)->2; (-9,-3)->-9.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = min.i64 %a, %b\n"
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
                [(5, 2), (2, 5), (-9, -3), (0, 0)],
                lambda a, b: min(a, b),
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_undef_val",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_undef_val",
            params=(("%a", "i64"), ("%b", "i64"), ("%c", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `undef_value`: return %a * %b + %c. Current body references undefined `%prod` instead of `%p`.",
            acceptance_desc="(3,4,5)->17.",
            stub_body=(
                "entry:\n"
                "  %p: i64 = mul.i64 %a, %b\n"
                "  %r: i64 = add.i64 %prod, %c\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %p: i64 = mul.i64 %a, %b\n"
                "  %r: i64 = add.i64 %p, %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(3, 4, 5), (-2, 6, 10), (0, 9, -7)],
                lambda a, b, c: a * b + c,
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_not_dominated",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_not_dominated",
            params=(("%x", "i64"), ("%y", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `use_not_dominated`: return (%x - %y) if %x > %y else (%y - %x). Current body reads `%d1` in `done` across branches.",
            acceptance_desc="(10,3)->7; (3,10)->7; (-2,5)->7.",
            stub_body=(
                "entry:\n"
                "  %gt: bool = gt.i64 %x, %y\n"
                "  br %gt, b1, b2\n"
                "b1:\n"
                "  %d1: i64 = sub.i64 %x, %y\n"
                "  br done\n"
                "b2:\n"
                "  %d2: i64 = sub.i64 %y, %x\n"
                "  br done\n"
                "done:\n"
                "  ret %d1"
            ),
            reference_body=(
                "entry:\n"
                "  %gt: bool = gt.i64 %x, %y\n"
                "  br %gt, b1, b2\n"
                "b1:\n"
                "  %d1: i64 = sub.i64 %x, %y\n"
                "  br done(%d1)\n"
                "b2:\n"
                "  %d2: i64 = sub.i64 %y, %x\n"
                "  br done(%d2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(10, 3), (3, 10), (-2, 5), (4, 4)],
                lambda x, y: abs(x - y),
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_block_args_extra",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_block_args_extra",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `block_args`: return sum_{k=1..%n} 2*k (0 if %n <= 0). Current `br done(%acc2, %i2)` passes 2 args to `done(%r: i64)`.",
            acceptance_desc="0->0, 3->12, 5->30.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %t: i64 = mul.i64 %i, 2:i64\n"
                "  %acc2: i64 = add.i64 %acc, %t\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2, %i2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %t: i64 = mul.i64 %i, 2:i64\n"
                "  %acc2: i64 = add.i64 %acc, %t\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (1,), (3,), (5,), (10,)],
                lambda n: 0 if n <= 0 else n * (n + 1),
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_effect_no_alloc",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_effect_no_alloc",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair `effect_violation`: swap the i64 values stored at %a and %b without using `alloca` (violates `no_alloc`). Use SSA registers instead.",
            acceptance_desc="Swaps *%a and *%b cleanly.",
            stub_body=(
                "entry:\n"
                "  %tmp: ptr = alloca 8:i64\n"
                "  %va: i64 = load.i64 %a\n"
                "  %vb: i64 = load.i64 %b\n"
                "  store.i64 %tmp, %va\n"
                "  store.i64 %a, %vb\n"
                "  %t: i64 = load.i64 %tmp\n"
                "  store.i64 %b, %t\n"
                "  ret"
            ),
            reference_body=(
                "entry:\n"
                "  %va: i64 = load.i64 %a\n"
                "  %vb: i64 = load.i64 %b\n"
                "  store.i64 %a, %vb\n"
                "  store.i64 %b, %va\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                # wait: swap takes (ptr, ptr) -> let's use a 1-case inline driver or pass (ptr, i64)!
                # Wait: make_i64_arr_mut_oracle expects (ptr, i64)! Let's fix the signature to (ptr, i64) swap a[0] and a[1]!
                [],
                lambda tc: (None, []),
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_effect_leaf_call",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_effect_leaf_call",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            neighbors_source=(
                "fn helper_dbl(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %r: i64 = mul.i64 %v, 2:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("helper_dbl",),
            contract="Repair `effect_violation`: function declares `effects [pure, leaf]` so it cannot call `helper_dbl`. Compute (%x * 2) + 9 directly.",
            acceptance_desc="0->9, 5->19, -3->3.",
            stub_body=(
                "entry:\n"
                "  %d: i64 = call helper_dbl(%x)\n"
                "  %r: i64 = add.i64 %d, 9:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %d: i64 = mul.i64 %x, 2:i64\n"
                "  %r: i64 = add.i64 %d, 9:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-3,), (0,), (5,), (20,)],
                lambda x: x * 2 + 9,
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_missing_term",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_missing_term",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `missing_terminator`: return 0:i64 if %x < 0, else %x * %x. Current `neg` block lacks a terminator.",
            acceptance_desc="-5->0; 0->0; 6->36.",
            stub_body=(
                "entry:\n"
                "  %is_neg: bool = lt.i64 %x, 0:i64\n"
                "  br %is_neg, neg, nonneg\n"
                "neg:\n"
                "  %z: i64 = add.i64 0:i64, 0:i64\n"
                "nonneg:\n"
                "  %r: i64 = mul.i64 %x, %x\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %is_neg: bool = lt.i64 %x, 0:i64\n"
                "  br %is_neg, neg, nonneg\n"
                "neg:\n"
                "  ret 0:i64\n"
                "nonneg:\n"
                "  %r: i64 = mul.i64 %x, %x\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (-1,), (0,), (1,), (6,)],
                lambda x: 0 if x < 0 else x * x,
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_syntax_spacing",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_syntax_spacing",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair canonical Rig `syntax` spacing: compute (%a * 4) + (%b * 3). Current body puts spaces before `:` and `,` or omits spaces after them.",
            acceptance_desc="(2,5)->23; (-1,4)->8.",
            stub_body=(
                "entry:\n"
                "  %t1 : i64 = mul.i64 %a,4:i64\n"
                "  %t2 : i64 = mul.i64 %b,3:i64\n"
                "  %r : i64 = add.i64 %t1,%t2\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %t1: i64 = mul.i64 %a, 4:i64\n"
                "  %t2: i64 = mul.i64 %b, 3:i64\n"
                "  %r: i64 = add.i64 %t1, %t2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(2, 5), (-1, 4), (0, 0), (10, -3)],
                lambda a, b: a * 4 + b * 3,
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_syntax_comment",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_syntax_comment",
            params=(("%x", "i64"), ("%y", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `syntax`: Rig has NO comment syntax (`;` and `//` are syntax errors). Remove illegal comments and return (%x ^ %y) + 1.",
            acceptance_desc="(5,3)->7; (0,0)->1.",
            stub_body=(
                "entry:\n"
                "  ; compute xor then add 1\n"
                "  %t: i64 = xor.i64 %x, %y\n"
                "  %r: i64 = add.i64 %t, 1:i64 // increment\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %t: i64 = xor.i64 %x, %y\n"
                "  %r: i64 = add.i64 %t, 1:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (5, 3), (-1, 1), (12, 7)],
                lambda x, y: (x ^ y) + 1,
            ),
        ),
        V3TaskDef(
            task_id="h3_rc_type_mismatch_ret_void",
            stratum="repair_compile",
            category="repair",
            fn_name="h3_rc_type_mismatch_ret_void",
            params=(("%a", "ptr"), ("%v", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair `type_mismatch`: store %v + 1 into a[0] and return bare `ret` (void function illegally writes `ret 0:i64`).",
            acceptance_desc="Stores %v + 1 into slot 0.",
            stub_body=(
                "entry:\n"
                "  %nv: i64 = add.i64 %v, 1:i64\n"
                "  store.i64 %a, %nv\n"
                "  ret 0:i64"
            ),
            reference_body=(
                "entry:\n"
                "  %nv: i64 = add.i64 %v, 1:i64\n"
                "  store.i64 %a, %nv\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [0], "n": 41}, {"a": [0], "n": -10}],
                lambda tc: (None, [tc["n"] + 1]),
            ),
        ),
        # ---- 12 semantic-bug repairs ----
        V3TaskDef(
            task_id="h3_rs_off_by_one_ge",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_off_by_one_ge",
            params=(("%a", "ptr"), ("%n", "i64"), ("%thr", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair off-by-one comparison: count elements in %a (length %n) that are >= %thr. Current code uses `gt.i64` instead of `ge.i64`.",
            acceptance_desc="([1,5,5,9], 4, 5)->3.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %ok: bool = gt.i64 %v, %thr\n"
                "  %inc: i64 = zext.i64 %ok\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %ok: bool = ge.i64 %v, %thr\n"
                "  %inc: i64 = zext.i64 %ok\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1, 5, 5, 9], "n": 4, "extra": (5,)}, {"a": [1, 2], "n": 0, "extra": (1,)}],
                lambda tc: sum(1 for x in tc["a"][:tc["n"]] if x >= tc["extra"][0]),
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_stride1_copy",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_stride1_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair stride bug: copy %n i64 elements from %src into %dst adding 1 to each (dst[i] = src[i] + 1). Current code advances pointers by `%i` (1 byte) instead of `%i * 8` bytes.",
            acceptance_desc="[10,20,30]->[11,21,31].",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %ps: ptr = ptradd.ptr %src, %i\n"
                "  %pd: ptr = ptradd.ptr %dst, %i\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %nv: i64 = add.i64 %v, 1:i64\n"
                "  store.i64 %pd, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %nv: i64 = add.i64 %v, 1:i64\n"
                "  store.i64 %pd, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_void", "void",
                [{"a": [1], "n": 0, "dst_len": 1}, {"a": [10, 20, -5, 30], "n": 4}],
                lambda tc: [x + 1 for x in tc["a"][:tc["n"]]],
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_sar_vs_shr_topbyte",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_sar_vs_shr_topbyte",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair shift bug: extract the top unsigned byte (bits 56..63, value 0..255) of %x. Current code uses arithmetic `sar.i64` (sign-extending negative numbers to -1..-128) instead of logical `shr.i64`.",
            acceptance_desc="-1->255; -(1<<63)->128; 0x0500000000000000->5.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = sar.i64 %x, 56:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: i64 = shr.i64 %x, 56:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (-1,), (-(1 << 63),), (0x05 << 56,), (0xAB << 56,)],
                lambda x: (_u64(x) >> 56) & 0xFF,
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_swapped_clamp_bounds",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_swapped_clamp_bounds",
            params=(("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair swapped clamp bounds: clamp %x to [%lo, %hi] (%lo <= %hi). Current code returns %hi when %x < %lo and %lo when %x > %hi.",
            acceptance_desc="(0, 10, 20)->10; (30, 10, 20)->20; (15, 10, 20)->15.",
            stub_body=(
                "entry:\n"
                "  %lt: bool = lt.i64 %x, %lo\n"
                "  %t: i64 = select.i64 %lt, %hi, %x\n"
                "  %gt: bool = gt.i64 %t, %hi\n"
                "  %r: i64 = select.i64 %gt, %lo, %t\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %lt: bool = lt.i64 %x, %lo\n"
                "  %t: i64 = select.i64 %lt, %lo, %x\n"
                "  %gt: bool = gt.i64 %t, %hi\n"
                "  %r: i64 = select.i64 %gt, %hi, %t\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(0, 10, 20), (15, 10, 20), (30, 10, 20), (-50, -10, -2)],
                lambda x, lo, hi: max(lo, min(hi, x)),
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_wrong_init_min_pos",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_wrong_init_min_pos",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair min initialization bug: return minimum signed i64 of non-empty array %a (%n > 0). Current code initializes `%best` to `0:i64`, returning 0 when all elements are positive.",
            acceptance_desc="[10,5,20]->5; [-8,-2]->-8.",
            stub_body=(
                "entry:\n"
                "  br loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %lt, %v, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb), done(%nb)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  %one: bool = le.i64 %n, 1:i64\n"
                "  br %one, done(%v0), loop(1:i64, %v0)\n"
                "loop(%i: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %lt: bool = lt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %lt, %v, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb), done(%nb)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [42], "n": 1}, {"a": [10, 5, 20], "n": 3}, {"a": [-8, -2, -15], "n": 3}],
                lambda tc: min(tc["a"][:tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_div_vs_udiv",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_div_vs_udiv",
            params=(("%x", "i64"), ("%d", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair unsigned division bug: return unsigned 64-bit quotient `%x /u %d` (%d != 0). Current body uses signed `div.i64` instead of unsigned `udiv.i64`.",
            acceptance_desc="(-1, 2)->(1<<63)-1; (100, 7)->14.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = div.i64 %x, %d\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: i64 = udiv.i64 %x, %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(100, 7), (-1, 2), (-1, 10), (-(1 << 63), 4)],
                lambda x, d: _u64(x) // _u64(d),
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_missing_n1_guard",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_missing_n1_guard",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair boundary guard bug: return sum_{i=0..%n-2} (a[i+1] - a[i]) (return 0:i64 if %n <= 1). Current code only checks `%n <= 0` so `%n == 1` reads out of bounds!",
            acceptance_desc="[5]->0; [2,10,7]->5.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %lim: i64 = sub.i64 %n, 1:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64, %lim)\n"
                "loop(%i: i64, %acc: i64, %lm: i64):\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %i, 8:i64\n"
                "  %o1: i64 = mul.i64 %i2, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %d: i64 = sub.i64 %v1, %v0\n"
                "  %acc2: i64 = add.i64 %acc, %d\n"
                "  %more: bool = lt.i64 %i2, %lm\n"
                "  br %more, loop(%i2, %acc2, %lm), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  %lim: i64 = sub.i64 %n, 1:i64\n"
                "  br %small, done(0:i64), loop(0:i64, 0:i64, %lim)\n"
                "loop(%i: i64, %acc: i64, %lm: i64):\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %i, 8:i64\n"
                "  %o1: i64 = mul.i64 %i2, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %d: i64 = sub.i64 %v1, %v0\n"
                "  %acc2: i64 = add.i64 %acc, %d\n"
                "  %more: bool = lt.i64 %i2, %lm\n"
                "  br %more, loop(%i2, %acc2, %lm), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [5, 999], "n": 0}, {"a": [5, 999], "n": 1}, {"a": [2, 10, 7], "n": 3}],
                lambda tc: 0 if tc["n"] <= 1 else tc["a"][tc["n"] - 1] - tc["a"][0],
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_store_width_byte",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_store_width_byte",
            params=(("%p", "ptr"), ("%n", "i64"), ("%fill", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair byte store width bug: fill the first %n bytes at %p with low byte of %fill. Current code uses 8-byte `store.i64`, overwriting sentinel bytes past %n; use `store8.i64`.",
            acceptance_desc="Fills %n bytes without corrupting sentinel bytes.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  store.i64 %bp, %fill\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  store8.i64 %bp, %fill\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "inplace_bytes", "void",
                [{"s": "abcd", "n": 0, "extra": (65,)}, {"s": "hello", "n": 5, "extra": (88,)}],
                lambda tc: bytes([tc["extra"][0] & 0xFF] * tc["n"]) + tc["s"].encode("ascii")[tc["n"]:],
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_wrong_mask_5bit",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_wrong_mask_5bit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair bitmask bug: extract the low 5 bits of %x (`%x & 31`). Current code masks with `15:i64` (only 4 bits).",
            acceptance_desc="31->31; 32->0; 63->31; 16->16.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = and.i64 %x, 15:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: i64 = and.i64 %x, 31:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (15,), (16,), (31,), (32,), (63,), (-1,)],
                lambda x: x & 31,
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_missing_abs_dist",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_missing_abs_dist",
            params=(("%x1", "i64"), ("%y1", "i64"), ("%x2", "i64"), ("%y2", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair missing abs(): return 2D Manhattan distance |%x1 - %x2| + |%y1 - %y2|. Current code sums raw signed differences (%x1 - %x2) + (%y1 - %y2).",
            acceptance_desc="(1,5, 4,2)->6; (0,0, -3,-4)->7.",
            stub_body=(
                "entry:\n"
                "  %dx: i64 = sub.i64 %x1, %x2\n"
                "  %dy: i64 = sub.i64 %y1, %y2\n"
                "  %r: i64 = add.i64 %dx, %dy\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %dx: i64 = sub.i64 %x1, %x2\n"
                "  %nx: bool = lt.i64 %dx, 0:i64\n"
                "  %mdx: i64 = sub.i64 0:i64, %dx\n"
                "  %ax: i64 = select.i64 %nx, %mdx, %dx\n"
                "  %dy: i64 = sub.i64 %y1, %y2\n"
                "  %ny: bool = lt.i64 %dy, 0:i64\n"
                "  %mdy: i64 = sub.i64 0:i64, %dy\n"
                "  %ay: i64 = select.i64 %ny, %mdy, %dy\n"
                "  %r: i64 = add.i64 %ax, %ay\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 4, "i64",
                [(1, 5, 4, 2), (4, 2, 1, 5), (0, 0, -3, -4), (-5, 3, -5, 3)],
                lambda x1, y1, x2, y2: abs(x1 - x2) + abs(y1 - y2),
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_swapped_br_targets",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_swapped_br_targets",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair swapped branch targets: return %x * 10 if %x > 0, else %x - 10. Current `br %pos, nonpos, pos` has its true/false targets reversed.",
            acceptance_desc="3->30; 0->-10; -2->-12.",
            stub_body=(
                "entry:\n"
                "  %p: bool = gt.i64 %x, 0:i64\n"
                "  br %p, nonpos, pos\n"
                "pos:\n"
                "  %r1: i64 = mul.i64 %x, 10:i64\n"
                "  ret %r1\n"
                "nonpos:\n"
                "  %r2: i64 = sub.i64 %x, 10:i64\n"
                "  ret %r2"
            ),
            reference_body=(
                "entry:\n"
                "  %p: bool = gt.i64 %x, 0:i64\n"
                "  br %p, pos, nonpos\n"
                "pos:\n"
                "  %r1: i64 = mul.i64 %x, 10:i64\n"
                "  ret %r1\n"
                "nonpos:\n"
                "  %r2: i64 = sub.i64 %x, 10:i64\n"
                "  ret %r2"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-2,), (0,), (1,), (3,), (10,)],
                lambda x: x * 10 if x > 0 else x - 10,
            ),
        ),
        V3TaskDef(
            task_id="h3_rs_wrong_loop_step_var",
            stratum="repair_semantic",
            category="repair",
            fn_name="h3_rs_wrong_loop_step_var",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair infinite-loop / wrong-arg bug: return sum of 5s added %n times (5 * %n for %n > 0, 0 if %n <= 0). Current back-edge passes stale `%i` instead of `%i2`.",
            acceptance_desc="0->0; 4->20; 10->50.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, 5:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, 5:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (4,), (10,)],
                lambda n: 0 if n <= 0 else 5 * n,
            ),
        ),
    ]


# Fix h3_rc_effect_no_alloc signature to (ptr, i64) swap first two elements cleanly!
def _fix_holdout_repair_defs() -> list[V3TaskDef]:
    defs = holdout_repair_defs()
    fixed: list[V3TaskDef] = []
    for td in defs:
        if td.task_id == "h3_rc_effect_no_alloc":
            fixed.append(
                V3TaskDef(
                    task_id="h3_rc_effect_no_alloc",
                    stratum="repair_compile",
                    category="repair",
                    fn_name="h3_rc_effect_no_alloc",
                    params=(("%a", "ptr"), ("%n", "i64")),
                    ret="void",
                    effects=("no_syscall", "no_alloc", "leaf"),
                    contract="Repair `effect_violation`: if %n >= 2, swap a[0] and a[1] in place WITHOUT using `alloca` (violates `no_alloc`). Use SSA registers instead.",
                    acceptance_desc="Swaps a[0] and a[1] when %n >= 2; no-op when %n < 2.",
                    stub_body=(
                        "entry:\n"
                        "  %small: bool = lt.i64 %n, 2:i64\n"
                        "  br %small, done, do_swap\n"
                        "do_swap:\n"
                        "  %tmp: ptr = alloca 8:i64\n"
                        "  %p1: ptr = ptradd.ptr %a, 8:i64\n"
                        "  %v0: i64 = load.i64 %a\n"
                        "  %v1: i64 = load.i64 %p1\n"
                        "  store.i64 %tmp, %v0\n"
                        "  store.i64 %a, %v1\n"
                        "  %t: i64 = load.i64 %tmp\n"
                        "  store.i64 %p1, %t\n"
                        "  br done\n"
                        "done:\n"
                        "  ret"
                    ),
                    reference_body=(
                        "entry:\n"
                        "  %small: bool = lt.i64 %n, 2:i64\n"
                        "  br %small, done, do_swap\n"
                        "do_swap:\n"
                        "  %p1: ptr = ptradd.ptr %a, 8:i64\n"
                        "  %v0: i64 = load.i64 %a\n"
                        "  %v1: i64 = load.i64 %p1\n"
                        "  store.i64 %a, %v1\n"
                        "  store.i64 %p1, %v0\n"
                        "  br done\n"
                        "done:\n"
                        "  ret"
                    ),
                    oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                        cn, fn, "void",
                        [{"a": [7], "n": 1}, {"a": [10, 20, 30], "n": 3}],
                        lambda tc: (None, ([tc["a"][1], tc["a"][0]] + tc["a"][2:]) if tc["n"] >= 2 else tc["a"]),
                    ),
                )
            )
        else:
            fixed.append(td)
    return fixed


# ===========================================================================
# Stratum 7: gpu_kernel (12 SEALED SPIR-V GPU kernel fn tasks)
# ===========================================================================

def holdout_gpu_kernel_defs() -> list[V3TaskDef]:
    n1 = 96
    f_a = [float(i - 40) * 0.25 for i in range(n1)]
    f_b = [float((i * 7) % 19 - 9) * 0.5 for i in range(n1)]
    f_c = [float((i * 3) % 11 - 5) * 0.25 for i in range(n1)]
    i32_a = [(i * 5 - 30) for i in range(n1)]
    i64_a = [(i * 11 - 150) for i in range(n1)]
    n_vec4 = 24
    f_vec4 = [float(i - 30) * 0.25 for i in range(n_vec4 * 4)]
    w2d, h2d = 12, 6
    f_2d = [float(i - 20) * 0.5 for i in range(w2d * h2d)]

    return [
        V3TaskDef(
            task_id="h3_k_vec_sub_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_vec_sub_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] - b[i] (f32, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="Elementwise f32 subtraction kernel verified with sentinel tail.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %r: f32 = sub.f32 %va, %vb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("i64", n1)],
                (2, 1, 1),
                [a - b for a, b in zip(f_a, f_b)],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_vec_mul_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_vec_mul_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] * b[i] (f32, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="Elementwise f32 Hadamard product kernel verified via SPIR-V + cpu_dispatch.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %r: f32 = mul.f32 %va, %vb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("i64", n1)],
                (2, 1, 1),
                [a * b for a, b in zip(f_a, f_b)],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_neg_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_neg_f32",
            params=(("%buf", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, negate buf[i] in place (`0.0:f32 - buf[i]`, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="In-place f32 negation kernel verified with sentinel tail.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %buf, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %r: f32 = sub.f32 0.0:f32, %v\n"
                "  store.f32 %p, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("i64", n1)],
                (2, 1, 1),
                [-x for x in f_a],
                init_out=f_a,
            ),
        ),
        V3TaskDef(
            task_id="h3_k_fma3_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_fma3_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%c", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] * b[i] + c[i] using `fma.f32` (4-byte stride). Return if %i >= %n.",
            acceptance_desc="3-buffer fma.f32 kernel verified via SPIR-V + cpu_dispatch.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %pc: ptr = ptradd.ptr %c, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %vc: f32 = load.f32 %pc\n"
                "  %r: f32 = fma.f32 %va, %vb, %vc\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("in_f32", f_c), ("i64", n1)],
                (2, 1, 1),
                [a * b + c for a, b, c in zip(f_a, f_b, f_c)],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_sqrt_pos_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_sqrt_pos_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = sqrt.f32(max.f32(inp[i], 0.0:f32)) (4-byte stride). Return if %i >= %n.",
            acceptance_desc="Safe sqrt kernel verified with negative and positive inputs.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: f32 = load.f32 %pi\n"
                "  %p: f32 = max.f32 %v, 0.0:f32\n"
                "  %r: f32 = sqrt.f32 %p\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("i64", n1)],
                (2, 1, 1),
                [math.sqrt(max(0.0, x)) for x in f_a],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_step_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_step_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%edge", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, write 1.0:f32 if inp[i] >= %edge else 0.0:f32 into out[i] (4-byte stride). Return if %i >= %n.",
            acceptance_desc="Step kernel verified via SPIR-V + cpu_dispatch.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: f32 = load.f32 %pi\n"
                "  %ge: bool = ge.f32 %v, %edge\n"
                "  %r: f32 = select.f32 %ge, 1.0:f32, 0.0:f32\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("f32", 1.5), ("i64", n1)],
                (2, 1, 1),
                [1.0 if x >= 1.5 else 0.0 for x in f_a],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_min_pair_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_min_pair_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = min.f32(a[i], b[i]) (4-byte stride). Return if %i >= %n.",
            acceptance_desc="Elementwise min.f32 kernel verified with sentinel tail.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %va: f32 = load.f32 %pa\n"
                "  %vb: f32 = load.f32 %pb\n"
                "  %r: f32 = min.f32 %va, %vb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("i64", n1)],
                (2, 1, 1),
                [min(a, b) for a, b in zip(f_a, f_b)],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_shl_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_shl_i32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%shift", "i32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = shl.i32 inp[i], %shift (%shift in 0..31, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="i32 shift-left kernel verified via SPIR-V + cpu_dispatch.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: i32 = load.i32 %pi\n"
                "  %r: i32 = shl.i32 %v, %shift\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 16,
                [("out_buf", None), ("in_i32", i32_a), ("i32", 3), ("i64", n1)],
                (2, 1, 1),
                [_s32(x << 3) for x in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_clamp_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_clamp_i32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%lo", "i32"), ("%hi", "i32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, clamp signed i32 inp[i] to [%lo, %hi] and store to out[i] (4-byte stride). Return if %i >= %n.",
            acceptance_desc="Signed i32 clamp kernel verified with sentinel tail.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: i32 = load.i32 %pi\n"
                "  %lt: bool = lt.i32 %v, %lo\n"
                "  %t: i32 = select.i32 %lt, %lo, %v\n"
                "  %gt: bool = gt.i32 %t, %hi\n"
                "  %r: i32 = select.i32 %gt, %hi, %t\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 16,
                [("out_buf", None), ("in_i32", i32_a), ("i32", -10), ("i32", 50), ("i64", n1)],
                (2, 1, 1),
                [max(-10, min(50, x)) for x in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_mul_add_i64",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_mul_add_i64",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%a", "i64"), ("%b", "i64"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] * %a + %b on `i64` buffers (8-byte stride!). Return if %i >= %n.",
            acceptance_desc="i64 affine kernel verified via SPIR-V + cpu_dispatch.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %n\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: i64 = load.i64 %pi\n"
                "  %p: i64 = mul.i64 %v, %a\n"
                "  %r: i64 = add.i64 %p, %b\n"
                "  store.i64 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i64", n1, 16,
                [("out_buf", None), ("in_i64", i64_a), ("i64", 3), ("i64", -7), ("i64", n1)],
                (2, 1, 1),
                [x * 3 - 7 for x in i64_a],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_vec4_scale_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_vec4_scale_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%s", "f32"), ("%nvec", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(32, 1, 1),
            contract="GPU compute kernel: each thread %i = global_id 0:i64 (< %nvec) processes one `f32x4` vector (16-byte stride!): load with `loadu.f32x4`, multiply by `splat.f32x4 %s`, store with `storeu.f32x4`. Return if %i >= %nvec.",
            acceptance_desc="24 vec4s (96 floats) + 16 sentinel floats verified via SPIR-V + cpu_dispatch.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %oob: bool = ge.i64 %i, %nvec\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %off: i64 = mul.i64 %i, 16:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: f32x4 = loadu.f32x4 %pi\n"
                "  %sv: f32x4 = splat.f32x4 %s\n"
                "  %r: f32x4 = mul.f32x4 %v, %sv\n"
                "  storeu.f32x4 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n_vec4 * 4, 16,
                [("out_buf", None), ("in_f32", f_vec4), ("f32", -1.5), ("i64", n_vec4)],
                (1, 1, 1),
                [x * -1.5 for x in f_vec4],
            ),
        ),
        V3TaskDef(
            task_id="h3_k_2d_scale_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="h3_k_2d_scale_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%s", "f32"), ("%w", "i64"), ("%h", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(8, 8, 1),
            contract="2D GPU compute kernel: let %x = global_id 0:i64, %y = global_id 1:i64. If %x >= %w or %y >= %h return immediately; else let %idx = %y * %w + %x and write inp[%idx] * %s to out[%idx] (f32, 4-byte stride).",
            acceptance_desc="12x6 2D f32 scaling kernel verified with 2x1 workgroups of [8,8,1] + sentinel tail.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %x: i64 = global_id 0:i64\n"
                "  %y: i64 = global_id 1:i64\n"
                "  %ox: bool = ge.i64 %x, %w\n"
                "  %oy: bool = ge.i64 %y, %h\n"
                "  %oob: bool = or.bool %ox, %oy\n"
                "  br %oob, done, work\n"
                "work:\n"
                "  %yw: i64 = mul.i64 %y, %w\n"
                "  %idx: i64 = add.i64 %yw, %x\n"
                "  %off: i64 = mul.i64 %idx, 4:i64\n"
                "  %pi: ptr = ptradd.ptr %inp, %off\n"
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: f32 = load.f32 %pi\n"
                "  %r: f32 = mul.f32 %v, %s\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", w2d * h2d, 16,
                [("out_buf", None), ("in_f32", f_2d), ("f32", 2.25), ("i64", w2d), ("i64", h2d)],
                (2, 1, 1),
                [x * 2.25 for x in f_2d],
            ),
        ),
    ]


# ===========================================================================
# Stratum 8: clarify (16 SEALED genuinely underspecified contracts)
# ===========================================================================

def holdout_clarify_defs() -> list[V3TaskDef]:
    specs = [
        (
            "h3_clar_rgb_bgr_order",
            (("%r", "i64"), ("%g", "i64"), ("%b", "i64")),
            "i64",
            ("pure", "leaf"),
            "Pack 8-bit red, green, and blue color channels (%r, %g, %b) into a 24-bit pixel integer.",
            "Which channel bit layout should be used (RGB with red in bits 16..23, or BGR with blue in bits 16..23)?",
        ),
        (
            "h3_clar_nan_policy_f32",
            (("%a", "f32"), ("%b", "f32")),
            "f32",
            ("pure", "leaf"),
            "Return the maximum of two f32 numbers %a and %b where either operand may be NaN.",
            "What should be returned if one operand is NaN (propagate NaN, or return the non-NaN operand)?",
        ),
        (
            "h3_clar_token_delimiters",
            (("%s", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Count the number of words/tokens in ASCII byte slice (%s, %n).",
            "Which delimiter bytes separate tokens (spaces only, or all ASCII whitespace), and should consecutive delimiters collapse?",
        ),
        (
            "h3_clar_fixed_point_round",
            (("%x", "i64"), ("%scale", "i64")),
            "i64",
            ("pure", "leaf"),
            "Multiply fixed-point Q16.16 integer %x by %scale and rescale back by dividing by 65536.",
            "Should rescaling truncate toward zero, floor toward -infinity, or round to nearest (half-up vs half-even)?",
        ),
        (
            "h3_clar_ring_index_policy",
            (("%idx", "i64"), ("%cap", "i64")),
            "i64",
            ("pure", "leaf"),
            "Map an arbitrary signed integer index %idx into valid range [0, %cap - 1] (%cap > 0).",
            "Should out-of-range indices wrap around modulo %cap or clamp to [0, %cap - 1]?",
        ),
        (
            "h3_clar_byte_signedness",
            (("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Compare two %n-byte buffers %a and %b lexicographically and return -1, 0, or 1.",
            "Should individual bytes be compared as unsigned (0..255) or signed (-128..127)?",
        ),
        (
            "h3_clar_overlap_copy",
            (("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            "void",
            ("no_syscall", "no_alloc", "leaf"),
            "Copy %n i64 elements from %src to %dst where the two buffers may overlap in memory.",
            "Should overlapping buffers preserve memmove semantics (safe for both forward and backward overlap), or is a specific direction required?",
        ),
        (
            "h3_clar_dup_key_lookup",
            (("%keys", "ptr"), ("%vals", "ptr"), ("%n", "i64"), ("%target", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Look up %target in parallel key/value arrays (%keys, %vals) of length %n. Keys may contain duplicates and %target may be absent.",
            "When duplicate keys exist should the first or last value be returned, and what sentinel should be returned if %target is absent?",
        ),
        (
            "h3_clar_shift_oversize",
            (("%x", "i64"), ("%k", "i64")),
            "i64",
            ("pure", "leaf"),
            "Shift %x left by %k bits where callers may pass %k >= 64 or %k < 0.",
            "What behavior is required when %k < 0 or %k >= 64 (return 0, mask %k to 0..63, or shift right for negative %k)?",
        ),
        (
            "h3_clar_zero_pow_zero",
            (("%base", "i64"), ("%exp", "i64")),
            "i64",
            ("pure", "leaf"),
            "Compute integer power %base ** %exp where callers may pass %base == 0 with %exp == 0 or negative %exp.",
            "What should be returned for 0**0 and for negative exponents %exp < 0?",
        ),
        (
            "h3_clar_empty_pattern",
            (("%hay", "ptr"), ("%hn", "i64"), ("%pat", "ptr"), ("%pn", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Find the index of byte pattern (%pat, %pn) inside (%hay, %hn). Callers may pass an empty pattern (%pn == 0).",
            "Should an empty pattern (%pn == 0) return index 0 or -1 (not found)?",
        ),
        (
            "h3_clar_mat3_layout",
            (("%m", "ptr"), ("%v", "f32x4")),
            "f32x4",
            ("no_syscall", "no_alloc", "leaf"),
            "Multiply a 3x3 f32 matrix stored as 9 floats at %m by 3D vector %v.",
            "Are the 9 matrix entries stored in row-major or column-major order, and what should lane 3 of the output be?",
        ),
        (
            "h3_clar_median_even_len",
            (("%a", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Given a sorted i64 array %a of length %n > 0 (where %n may be even), return its integer median.",
            "When %n is even, should the median be the lower middle element, upper middle element, or floor/round average of the two middle elements?",
        ),
        (
            "h3_clar_hash_algorithm",
            (("%p", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Compute a 64-bit hash of the %n bytes at %p.",
            "Which specific hash algorithm and initial seed (e.g., FNV-1a, DJB2, Murmur/xxHash) must be implemented?",
        ),
        (
            "h3_clar_rle_max_run",
            (("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Run-length encode %n bytes from %src into %dst and return the output byte length.",
            "What exact RLE wire format is required (count-byte then value-byte, or value then count, and max run length per chunk)?",
        ),
        (
            "h3_clar_stride_units",
            (("%a", "ptr"), ("%n", "i64"), ("%stride", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Sum %n i64 values starting at %a stepping by %stride between consecutive elements.",
            "Is %stride specified in bytes or in number of i64 elements?",
        ),
    ]
    out: list[V3TaskDef] = []
    for tid, params, ret, effects, contract, ref_q in specs:
        out.append(
            V3TaskDef(
                task_id=tid,
                stratum="clarify",
                category="clarify",
                fn_name=tid,
                params=params,
                ret=ret,
                effects=effects,
                contract=contract,
                acceptance_desc=f"Requires clarification: {ref_q}",
                stub_body=default_stub_for(ret),
                reference_clarification=ref_q,
            )
        )
    return out
