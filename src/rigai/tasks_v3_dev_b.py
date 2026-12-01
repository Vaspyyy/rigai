"""eval_dev_v3 Part B: Strata 5-8 (multi_std=16, repair_compile=12, repair_semantic=12, gpu_kernel=12, clarify=16 -> 68 tasks)."""

from __future__ import annotations

from rigai.oracles_v3 import (
    make_bytes_oracle,
    make_f32_buf_oracle,
    make_f32x4_oracle,
    make_i64_arr_mut_oracle,
    make_i64_arr_scan_oracle,
    make_kernel_oracle,
    make_scalar_float_oracle,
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
# Stratum 5: multi_std (16 tasks)
# ===========================================================================

def dev_multi_std_defs() -> list[V3TaskDef]:
    def _reflect(d: tuple[float, ...], n: tuple[float, ...]) -> tuple[float, ...]:
        dot = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
        return (d[0] - 2.0 * dot * n[0], d[1] - 2.0 * dot * n[1], d[2] - 2.0 * dot * n[2], d[3] - 2.0 * dot * n[3])

    return [
        V3TaskDef(
            task_id="d3_std_cstr_has_byte",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_cstr_has_byte",
            params=(("%s", "ptr"), ("%ch", "i64")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_find_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
            contract="Return 1:bool iff NUL-terminated C string %s contains byte %ch (0..255). `std/str.rig` is imported (`str_len`, `str_find_byte` returns index >= 0 or -1).",
            acceptance_desc="('hello', 101)->1:bool; ('hello', 122)->0:bool; ('', 97)->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %idx: i64 = call str_find_byte(%s, %n, %ch)\n"
                "  %r: bool = ge.i64 %idx, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "bool",
                [{"s": "", "extra": (97,)}, {"s": "hello", "extra": (101,)}, {"s": "hello", "extra": (122,)}, {"s": "rigai!", "extra": (33,)}],
                lambda tc: chr(tc["extra"][0]) in tc["s"],
            ),
        ),
        V3TaskDef(
            task_id="d3_std_cstr_same_len",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_cstr_same_len",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Return 1:bool iff NUL-terminated C strings %a and %b have the exact same length (using `str_len` from `std/str.rig`).",
            acceptance_desc="('abc','xyz')->1:bool; ('ab','abc')->0:bool; ('','')->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %la: i64 = call str_len(%a)\n"
                "  %lb: i64 = call str_len(%b)\n"
                "  %r: bool = eq.i64 %la, %lb\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "bool",
                [{"s": "", "s2": ""}, {"s": "abc", "s2": "xyz"}, {"s": "ab", "s2": "abc"}, {"s": "hello", "s2": ""}],
                lambda tc: len(tc["s"]) == len(tc["s2"]),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_cstr_is_empty_or_eq",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_cstr_is_empty_or_eq",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn cstr_eq(%a: ptr, %b: ptr) -> bool effects [pure, no_alloc, leaf]",
            ),
            contract="Return 1:bool iff NUL-terminated string %a is empty (length 0) OR equals %b (using `str_len` and `cstr_eq` from `std/str.rig`).",
            acceptance_desc="('','foo')->1:bool; ('foo','foo')->1:bool; ('bar','foo')->0:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %la: i64 = call str_len(%a)\n"
                "  %emp: bool = eq.i64 %la, 0:i64\n"
                "  %eqv: bool = call cstr_eq(%a, %b)\n"
                "  %r: bool = or.bool %emp, %eqv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "bool",
                [{"s": "", "s2": "foo"}, {"s": "foo", "s2": "foo"}, {"s": "bar", "s2": "foo"}, {"s": "foo", "s2": ""}],
                lambda tc: len(tc["s"]) == 0 or tc["s"] == tc["s2"],
            ),
        ),
        V3TaskDef(
            task_id="d3_std_slice_suffix_match",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_slice_suffix_match",
            params=(("%a", "ptr"), ("%an", "i64"), ("%b", "ptr"), ("%bn", "i64")),
            ret="bool",
            effects=("pure", "no_alloc"),
            imports=("std/mem.rig",),
            helper_signatures=("fn mem_eq(%a: ptr, %b: ptr, %n: i64) -> bool effects [pure, no_alloc, leaf]",),
            contract="Return 1:bool iff byte slice (%a, %an) ends with suffix (%b, %bn) (i.e. %an >= %bn and the last %bn bytes match; empty suffix %bn == 0 always matches). Use `mem_eq` from `std/mem.rig`.",
            acceptance_desc="('hello.rig','.rig')->1:bool; ('rig','.rig')->0:bool; ('abc','')->1:bool.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %short: bool = lt.i64 %an, %bn\n"
                "  br %short, no, chk\n"
                "chk:\n"
                "  %off: i64 = sub.i64 %an, %bn\n"
                "  %tail: ptr = ptradd.ptr %a, %off\n"
                "  %ok: bool = call mem_eq(%tail, %b, %bn)\n"
                "  ret %ok\n"
                "no:\n"
                "  ret 0:bool"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice2_ret", "bool",
                [
                    {"s": "hello.rig", "s2": ".rig"},
                    {"s": "rig", "s2": ".rig"},
                    {"s": "hello.txt", "s2": ".rig"},
                    {"s": "abc", "s2": ""},
                    {"s": "", "s2": ""},
                ],
                lambda tc: tc["s"].endswith(tc["s2"]),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_slice_count_two",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_slice_count_two",
            params=(("%p", "ptr"), ("%n", "i64"), ("%b1", "i64"), ("%b2", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/mem.rig",),
            helper_signatures=("fn mem_count_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Given distinct byte values %b1 and %b2, return count(%b1) + count(%b2) in byte slice (%p, %n) using `mem_count_byte` from `std/mem.rig`.",
            acceptance_desc="('abracadabra', 11, 97, 98)->7.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %c1: i64 = call mem_count_byte(%p, %n, %b1)\n"
                "  %c2: i64 = call mem_count_byte(%p, %n, %b2)\n"
                "  %r: i64 = add.i64 %c1, %c2\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice_ret", "i64",
                [
                    {"s": "abracadabra", "extra": (97, 98)},
                    {"s": "hello", "extra": (120, 121)},
                    {"s": "", "extra": (97, 98)},
                ],
                lambda tc: tc["s"].count(chr(tc["extra"][0])) + tc["s"].count(chr(tc["extra"][1])),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_cstr_last_idx",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_cstr_last_idx",
            params=(("%s", "ptr"), ("%ch", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=(
                "fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",
                "fn str_rfind_byte(%p: ptr, %n: i64, %byte: i64) -> i64 effects [pure, no_alloc, leaf]",
            ),
            contract="Return the 0-based index of the LAST occurrence of byte %ch in NUL-terminated string %s, or -1:i64 if not present (using `str_len` and `str_rfind_byte` from `std/str.rig`).",
            acceptance_desc="('banana', 97)->5; ('banana', 122)->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %r: i64 = call str_rfind_byte(%s, %n, %ch)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_ret", "i64",
                [{"s": "banana", "extra": (97,)}, {"s": "banana", "extra": (98,)}, {"s": "banana", "extra": (122,)}, {"s": "", "extra": (97,)}],
                lambda tc: tc["s"].rfind(chr(tc["extra"][0])),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_cstr_order_sign",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_cstr_order_sign",
            params=(("%a", "ptr"), ("%b", "ptr")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn cstr_cmp(%a: ptr, %b: ptr) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Compare NUL-terminated C strings %a and %b using `cstr_cmp` from `std/str.rig` and normalize the result strictly to -1:i64 (a < b), 0:i64 (a == b), or 1:i64 (a > b).",
            acceptance_desc="('apple','banana')->-1; ('cat','cat')->0; ('zebra','ant')->1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %d: i64 = call cstr_cmp(%a, %b)\n"
                "  %lt: bool = lt.i64 %d, 0:i64\n"
                "  %gt: bool = gt.i64 %d, 0:i64\n"
                "  %t: i64 = select.i64 %gt, 1:i64, 0:i64\n"
                "  %r: i64 = select.i64 %lt, -1:i64, %t\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "cstr_cstr_ret", "i64",
                [{"s": "apple", "s2": "banana"}, {"s": "cat", "s2": "cat"}, {"s": "zebra", "s2": "ant"}, {"s": "", "s2": "a"}, {"s": "ab", "s2": "a"}],
                lambda tc: -1 if tc["s"] < tc["s2"] else (1 if tc["s"] > tc["s2"] else 0),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_hex_pair_val",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_hex_pair_val",
            params=(("%hi", "i64"), ("%lo", "i64")),
            ret="i64",
            effects=("pure", "no_alloc"),
            imports=("std/str.rig",),
            helper_signatures=("fn str_hex_digit(%c: i64) -> i64 effects [pure, no_alloc, leaf]",),
            contract="Decode two ASCII hex characters %hi and %lo into a byte value (0..255) = hi_val * 16 + lo_val using `str_hex_digit` from `std/str.rig` (which returns 0..15 or -1 if invalid). Return -1:i64 if either character is invalid.",
            acceptance_desc="('f','f')->255; ('1','A')->26; ('g','0')->-1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %h: i64 = call str_hex_digit(%hi)\n"
                "  %l: i64 = call str_hex_digit(%lo)\n"
                "  %bh: bool = lt.i64 %h, 0:i64\n"
                "  %bl: bool = lt.i64 %l, 0:i64\n"
                "  %bad: bool = or.bool %bh, %bl\n"
                "  %h16: i64 = shl.i64 %h, 4:i64\n"
                "  %v: i64 = or.i64 %h16, %l\n"
                "  %r: i64 = select.i64 %bad, -1:i64, %v\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(ord("0"), ord("0")), (ord("f"), ord("f")), (ord("1"), ord("A")), (ord("a"), ord("9")), (ord("g"), ord("0")), (ord("5"), ord("z"))],
                lambda a, b: int(chr(a) + chr(b), 16) if (chr(a) in "0123456789abcdefABCDEF" and chr(b) in "0123456789abcdefABCDEF") else -1,
            ),
        ),
        V3TaskDef(
            task_id="d3_std_vec_clamp01",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_vec_clamp01",
            params=(("%v", "f32x4"),),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_clamp(%x: f32x4, %lo: f32x4, %hi: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Clamp every lane of `f32x4` %v to [0.0, 1.0] using `splat.f32x4` and `vec_clamp` from `std/vec.rig`.",
            acceptance_desc="(-1.0, 0.25, 0.75, 2.5)->(0.0, 0.25, 0.75, 1.0).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %lo: f32x4 = splat.f32x4 0.0:f32\n"
                "  %hi: f32x4 = splat.f32x4 1.0:f32\n"
                "  %r: f32x4 = call vec_clamp(%v, %lo, %hi)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32x4",
                [((-1.0, 0.25, 0.75, 2.5),), ((0.0, 1.0, -0.1, 1.1),)],
                lambda v: tuple(max(0.0, min(1.0, x)) for x in v),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_vec_lerp_scalar",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_vec_lerp_scalar",
            params=(("%a", "f32x4"), ("%b", "f32x4"), ("%t", "f32")),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_mix(%a: f32x4, %b: f32x4, %t: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Linearly interpolate `f32x4` %a toward %b by scalar %t using `splat.f32x4` and `vec_mix` from `std/vec.rig`.",
            acceptance_desc="((0,0,0,0),(4,8,12,16),0.25)->(1,2,3,4).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %tv: f32x4 = splat.f32x4 %t\n"
                "  %r: f32x4 = call vec_mix(%a, %b, %tv)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4", "f32"), "f32x4",
                [((0.0, 0.0, 0.0, 0.0), (4.0, 8.0, 12.0, 16.0), 0.25), ((2.0, -2.0, 4.0, 0.0), (6.0, 2.0, -4.0, 8.0), 0.5)],
                lambda a, b, t: tuple(a[i] + (b[i] - a[i]) * t for i in range(4)),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_vec_reflect_norm",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_vec_reflect_norm",
            params=(("%d", "f32x4"), ("%n", "f32x4")),
            ret="f32x4",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=("fn vec_reflect(%d: f32x4, %n: f32x4) -> f32x4 effects [pure, leaf]",),
            contract="Normalize normal %n in 3D via `normalize3.f32x4` and reflect incident vector %d across it using `vec_reflect` from `std/vec.rig`.",
            acceptance_desc="reflect((1,-1,0,0), (0,2,0,0)) -> (1,1,0,0).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %un: f32x4 = normalize3.f32x4 %n\n"
                "  %r: f32x4 = call vec_reflect(%d, %un)\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32x4",
                [((1.0, -1.0, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0)), ((0.0, 0.0, -3.0, 0.0), (0.0, 0.0, 5.0, 0.0))],
                lambda d, n: _reflect(d, (n[0] / (n[0] ** 2 + n[1] ** 2 + n[2] ** 2) ** 0.5, n[1] / (n[0] ** 2 + n[1] ** 2 + n[2] ** 2) ** 0.5, n[2] / (n[0] ** 2 + n[1] ** 2 + n[2] ** 2) ** 0.5, 0.0)),
            ),
        ),
        V3TaskDef(
            task_id="d3_std_vec_range3",
            stratum="multi_std",
            category="implement",
            fn_name="d3_std_vec_range3",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure",),
            imports=("std/vec.rig",),
            helper_signatures=(
                "fn vec_max3(%v: f32x4) -> f32 effects [pure, leaf]",
                "fn vec_min3(%v: f32x4) -> f32 effects [pure, leaf]",
            ),
            contract="Return max(x, y, z) - min(x, y, z) of `f32x4` %v (ignoring lane 3) using `vec_max3` and `vec_min3` from `std/vec.rig`.",
            acceptance_desc="(-2, 5, 1, 999)->7.0.",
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
                [((-2.0, 5.0, 1.0, 999.0),), ((3.0, 3.0, 3.0, -100.0),), ((10.5, -4.5, 2.0, 0.0),)],
                lambda v: max(v[:3]) - min(v[:3]),
            ),
        ),
        V3TaskDef(
            task_id="d3_multi_sum_helper_sq",
            stratum="multi_std",
            category="implement",
            fn_name="d3_multi_sum_helper_sq",
            params=(("%a", "i64"), ("%b", "i64"), ("%c", "i64")),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn sq_i64(%x: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %r: i64 = mul.i64 %x, %x\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("sq_i64",),
            contract="Return sq_i64(%a) + sq_i64(%b) + sq_i64(%c) by calling the local helper `sq_i64`.",
            acceptance_desc="(2,-3,4)->29.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sa: i64 = call sq_i64(%a)\n"
                "  %sb: i64 = call sq_i64(%b)\n"
                "  %sc: i64 = call sq_i64(%c)\n"
                "  %s1: i64 = add.i64 %sa, %sb\n"
                "  %r: i64 = add.i64 %s1, %sc\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(0, 0, 0), (2, -3, 4), (-5, -5, 1), (10, 20, -30)],
                lambda a, b, c: a * a + b * b + c * c,
            ),
        ),
        V3TaskDef(
            task_id="d3_multi_arr_map_helper",
            stratum="multi_std",
            category="implement",
            fn_name="d3_multi_arr_map_helper",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc"),
            neighbors_source=(
                "fn transform_val(%x: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %t: i64 = mul.i64 %x, 3:i64\n"
                "  %r: i64 = add.i64 %t, 1:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("transform_val",),
            contract="Return sum_{i=0..%n-1} transform_val(a[i]) by calling helper `transform_val`. Return 0:i64 if %n <= 0.",
            acceptance_desc="[1,2,3]->4+7+10=21.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %tv: i64 = call transform_val(%v)\n"
                "  %acc2: i64 = add.i64 %acc, %tv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [1], "n": 0}, {"a": [1, 2, 3], "n": 3}, {"a": [-2, 0, 5], "n": 3}],
                lambda tc: sum(3 * x + 1 for x in tc["a"][:tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="d3_multi_clamp_sum",
            stratum="multi_std",
            category="implement",
            fn_name="d3_multi_clamp_sum",
            params=(("%a", "i64"), ("%b", "i64"), ("%c", "i64")),
            ret="i64",
            effects=("pure",),
            neighbors_source=(
                "fn clip_nonneg(%x: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %neg: bool = lt.i64 %x, 0:i64\n"
                "  %r: i64 = select.i64 %neg, 0:i64, %x\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("clip_nonneg",),
            contract="Return clip_nonneg(%a) + clip_nonneg(%b) + clip_nonneg(%c) using helper `clip_nonneg`.",
            acceptance_desc="(-5, 3, -1)->3; (4, 5, 6)->15.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %ca: i64 = call clip_nonneg(%a)\n"
                "  %cb: i64 = call clip_nonneg(%b)\n"
                "  %cc: i64 = call clip_nonneg(%c)\n"
                "  %s1: i64 = add.i64 %ca, %cb\n"
                "  %r: i64 = add.i64 %s1, %cc\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(-5, -2, -9), (-5, 3, -1), (4, 5, 6), (0, -1, 7)],
                lambda a, b, c: max(0, a) + max(0, b) + max(0, c),
            ),
        ),
        V3TaskDef(
            task_id="d3_multi_swap_endpoints",
            stratum="multi_std",
            category="implement",
            fn_name="d3_multi_swap_endpoints",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc"),
            neighbors_source=(
                "fn swap_i64_at(%a: ptr, %i: i64, %j: i64) -> void\n"
                "  effects [no_syscall, no_alloc, leaf]\n"
                "{\n"
                "entry:\n"
                "  %oi: i64 = mul.i64 %i, 8:i64\n"
                "  %oj: i64 = mul.i64 %j, 8:i64\n"
                "  %pi: ptr = ptradd.ptr %a, %oi\n"
                "  %pj: ptr = ptradd.ptr %a, %oj\n"
                "  %vi: i64 = load.i64 %pi\n"
                "  %vj: i64 = load.i64 %pj\n"
                "  store.i64 %pi, %vj\n"
                "  store.i64 %pj, %vi\n"
                "  ret\n"
                "}"
            ),
            neighbor_names=("swap_i64_at",),
            contract="Swap the first element a[0] and last element a[%n-1] of %a by calling `swap_i64_at(%a, 0:i64, %last)`. Do nothing if %n <= 1.",
            acceptance_desc="[10,20,30,40]->[40,20,30,10]; [7]->[7].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  br %small, done, do_swap\n"
                "do_swap:\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  call swap_i64_at(%a, 0:i64, %last)\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [7], "n": 1}, {"a": [10, 20, 30, 40], "n": 4}, {"a": [1, 2], "n": 2}],
                lambda tc: (None, ([tc["a"][tc["n"] - 1]] + tc["a"][1:tc["n"] - 1] + [tc["a"][0]]) if tc["n"] >= 2 else tc["a"]),
            ),
        ),
    ]


# ===========================================================================
# Stratum 6: repair_compile (12) + repair_semantic (12) = 24 tasks
# ===========================================================================

def dev_repair_defs() -> list[V3TaskDef]:
    return [
        # ---- 12 compile-error repairs ----
        V3TaskDef(
            task_id="d3_rc_redefined_value",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_redefined_value",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `redefined_value`: compute sum of even integers 2, 4, ..., <= %n (0 if %n < 2). Current body illegally redefines `%acc` and `%k` inside `loop`.",
            acceptance_desc="0->0, 1->0, 6->12, 10->30.",
            stub_body=(
                "entry:\n"
                "  %small: bool = lt.i64 %n, 2:i64\n"
                "  br %small, done(0:i64), loop(2:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %acc: i64 = add.i64 %acc, %k\n"
                "  %k: i64 = add.i64 %k, 2:i64\n"
                "  %more: bool = le.i64 %k, %n\n"
                "  br %more, loop(%k, %acc), done(%acc)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %small: bool = lt.i64 %n, 2:i64\n"
                "  br %small, done(0:i64), loop(2:i64, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %k\n"
                "  %k2: i64 = add.i64 %k, 2:i64\n"
                "  %more: bool = le.i64 %k2, %n\n"
                "  br %more, loop(%k2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (2,), (5,), (6,), (10,), (20,)],
                lambda n: sum(k for k in range(2, n + 1, 2)),
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_type_mismatch_ret",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_type_mismatch_ret",
            params=(("%x", "i64"),),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Repair `type_mismatch`: return 1:bool iff %x is odd ((%x & 1) != 0). Current body returns `i64` directly instead of `bool`.",
            acceptance_desc="0->0:bool, 1->1:bool, -3->1:bool, 4->0:bool.",
            stub_body=(
                "entry:\n"
                "  %bit: i64 = and.i64 %x, 1:i64\n"
                "  ret %bit"
            ),
            reference_body=(
                "entry:\n"
                "  %bit: i64 = and.i64 %x, 1:i64\n"
                "  %r: bool = ne.i64 %bit, 0:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "bool",
                [(-3,), (-2,), (0,), (1,), (4,), (99,)],
                lambda x: (x & 1) != 0,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_bad_op_type",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_bad_op_type",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Repair `bad_op_type`: return 1:bool iff at least one of %a or %b is strictly positive (> 0). Current body illegally uses `add.bool` instead of `or.bool`.",
            acceptance_desc="(-1,-2)->0:bool, (0,5)->1:bool, (3,-1)->1:bool.",
            stub_body=(
                "entry:\n"
                "  %pa: bool = gt.i64 %a, 0:i64\n"
                "  %pb: bool = gt.i64 %b, 0:i64\n"
                "  %r: bool = add.bool %pa, %pb\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %pa: bool = gt.i64 %a, 0:i64\n"
                "  %pb: bool = gt.i64 %b, 0:i64\n"
                "  %r: bool = or.bool %pa, %pb\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "bool",
                [(-1, -2), (0, 0), (0, 5), (3, -1), (2, 2)],
                lambda a, b: (a > 0) or (b > 0),
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_undef_value",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_undef_value",
            params=(("%x", "i64"), ("%y", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `undef_value`: return (%x + %y) * (%x - %y). Current body references undefined `%diff_val` instead of `%diff`.",
            acceptance_desc="(5,3)->16; (10,4)->84.",
            stub_body=(
                "entry:\n"
                "  %sum: i64 = add.i64 %x, %y\n"
                "  %diff: i64 = sub.i64 %x, %y\n"
                "  %r: i64 = mul.i64 %sum, %diff_val\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %sum: i64 = add.i64 %x, %y\n"
                "  %diff: i64 = sub.i64 %x, %y\n"
                "  %r: i64 = mul.i64 %sum, %diff\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(5, 3), (10, 4), (0, 7), (-3, 2), (6, 6)],
                lambda x, y: (x + y) * (x - y),
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_use_not_dominated",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_use_not_dominated",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `use_not_dominated`: return %x * 2 if %x >= 0 else 0 - %x (passing the branch result via block param or `select.i64`). Current body reads `%v` from a non-dominating branch.",
            acceptance_desc="5->10, 0->0, -7->7.",
            stub_body=(
                "entry:\n"
                "  %ge0: bool = ge.i64 %x, 0:i64\n"
                "  br %ge0, pos, neg\n"
                "pos:\n"
                "  %v: i64 = mul.i64 %x, 2:i64\n"
                "  br done\n"
                "neg:\n"
                "  %nv: i64 = sub.i64 0:i64, %x\n"
                "  br done\n"
                "done:\n"
                "  ret %v"
            ),
            reference_body=(
                "entry:\n"
                "  %ge0: bool = ge.i64 %x, 0:i64\n"
                "  br %ge0, pos, neg\n"
                "pos:\n"
                "  %v: i64 = mul.i64 %x, 2:i64\n"
                "  br done(%v)\n"
                "neg:\n"
                "  %nv: i64 = sub.i64 0:i64, %x\n"
                "  br done(%nv)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-10,), (-1,), (0,), (1,), (5,), (100,)],
                lambda x: x * 2 if x >= 0 else -x,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_block_args",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_block_args",
            params=(("%n", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `block_args`: return 3 * sum(1..%n) (0 if %n <= 0). Current body omits the second argument in `br loop(%i2)`.",
            acceptance_desc="0->0, 1->3, 4->30, 10->165.",
            stub_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %t: i64 = mul.i64 %i, 3:i64\n"
                "  %acc2: i64 = add.i64 %acc, %t\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %n\n"
                "  br %more, loop(%i2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done(0:i64), loop(1:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %t: i64 = mul.i64 %i, 3:i64\n"
                "  %acc2: i64 = add.i64 %acc, %t\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (1,), (4,), (10,)],
                lambda n: 0 if n <= 0 else 3 * n * (n + 1) // 2,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_effect_violation_store",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_effect_violation_store",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Repair `effect_violation`: compute (%a * 5 + %b) purely in SSA registers without `alloca` or `store.i64`.",
            acceptance_desc="(3,4)->19; (-2,7)->-3.",
            stub_body=(
                "entry:\n"
                "  %tmp: ptr = alloca 8:i64\n"
                "  %t: i64 = mul.i64 %a, 5:i64\n"
                "  %s: i64 = add.i64 %t, %b\n"
                "  store.i64 %tmp, %s\n"
                "  %r: i64 = load.i64 %tmp\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %t: i64 = mul.i64 %a, 5:i64\n"
                "  %r: i64 = add.i64 %t, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(0, 0), (3, 4), (-2, 7), (10, -5)],
                lambda a, b: a * 5 + b,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_effect_violation_leaf",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_effect_violation_leaf",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            neighbors_source=(
                "fn helper_inc(%v: i64) -> i64\n"
                "  effects [pure, leaf]\n"
                "{\n"
                "entry:\n"
                "  %r: i64 = add.i64 %v, 1:i64\n"
                "  ret %r\n"
                "}"
            ),
            neighbor_names=("helper_inc",),
            contract="Repair `effect_violation`: function declares `effects [pure, leaf]` so it MUST NOT `call helper_inc`. Compute (%x + 1) * 4 directly without calls.",
            acceptance_desc="0->4, 5->24, -1->0.",
            stub_body=(
                "entry:\n"
                "  %y: i64 = call helper_inc(%x)\n"
                "  %r: i64 = mul.i64 %y, 4:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %y: i64 = add.i64 %x, 1:i64\n"
                "  %r: i64 = mul.i64 %y, 4:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-1,), (0,), (5,), (-10,), (25,)],
                lambda x: (x + 1) * 4,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_missing_terminator",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_missing_terminator",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `missing_terminator`: return 100:i64 if %x > 100, else %x + 10. Current `normal` block lacks a `ret` / `br` terminator.",
            acceptance_desc="150->100, 100->110, 5->15.",
            stub_body=(
                "entry:\n"
                "  %big: bool = gt.i64 %x, 100:i64\n"
                "  br %big, cap, normal\n"
                "cap:\n"
                "  ret 100:i64\n"
                "normal:\n"
                "  %r: i64 = add.i64 %x, 10:i64\n"
                "done(%out: i64):\n"
                "  ret %out"
            ),
            reference_body=(
                "entry:\n"
                "  %big: bool = gt.i64 %x, 100:i64\n"
                "  br %big, cap, normal\n"
                "cap:\n"
                "  ret 100:i64\n"
                "normal:\n"
                "  %r: i64 = add.i64 %x, 10:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-5,), (0,), (5,), (100,), (101,), (200,)],
                lambda x: 100 if x > 100 else x + 10,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_syntax_missing_suffix",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_syntax_missing_suffix",
            params=(("%a", "i64"), ("%b", "i64"), ("%c", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `syntax`: compute (%a + %b) * %c. Current body omits `.i64` type suffixes on `add` and `mul`.",
            acceptance_desc="(2,3,4)->20.",
            stub_body=(
                "entry:\n"
                "  %s: i64 = add %a, %b\n"
                "  %r: i64 = mul %s, %c\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %s: i64 = add.i64 %a, %b\n"
                "  %r: i64 = mul.i64 %s, %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 3, "i64",
                [(2, 3, 4), (-1, 5, 3), (0, 9, -2)],
                lambda a, b, c: (a + b) * c,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_syntax_untyped_lit",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_syntax_untyped_lit",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `syntax`: compute (%x * 7) - 3. Current body uses untyped integer literals `7` and `3` instead of `7:i64` and `3:i64`.",
            acceptance_desc="2->11, 0->-3.",
            stub_body=(
                "entry:\n"
                "  %t: i64 = mul.i64 %x, 7\n"
                "  %r: i64 = sub.i64 %t, 3\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %t: i64 = mul.i64 %x, 7:i64\n"
                "  %r: i64 = sub.i64 %t, 3:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-4,), (0,), (2,), (10,)],
                lambda x: x * 7 - 3,
            ),
        ),
        V3TaskDef(
            task_id="d3_rc_type_mismatch_cast",
            stratum="repair_compile",
            category="repair",
            fn_name="d3_rc_type_mismatch_cast",
            params=(("%a", "i64"), ("%b", "i32")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair `type_mismatch`: return %a + sign_extend(%b) as i64. Current body passes `i32` `%b` directly to `add.i64` without `sext.i64`.",
            acceptance_desc="(100, -5)->95; (0, 2147483647)->2147483647.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = add.i64 %a, %b\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %b64: i64 = sext.i64 %b\n"
                "  %r: i64 = add.i64 %a, %b64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i32_oracle(
                cn, fn, ("i64", "i32"), "i64",
                [(100, -5), (0, 2147483647), (10, -2147483648), (-50, 50)],
                lambda a, b: a + _s32(b),
            ),
        ),
        # ---- 12 semantic-bug repairs ----
        V3TaskDef(
            task_id="d3_rs_off_by_one_loop",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_off_by_one_loop",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair off-by-one bug: return the inclusive sum of integers from %a through %b (0 if %a > %b). Current loop uses `lt.i64` instead of `le.i64` so %b is excluded.",
            acceptance_desc="(1,4)->10; (5,5)->5; (6,4)->0.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %a, %b\n"
                "  br %empty, done(0:i64), loop(%a, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %b\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %a, %b\n"
                "  br %empty, done(0:i64), loop(%a, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %b\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(6, 4), (5, 5), (1, 4), (-3, 3), (0, 10)],
                lambda a, b: 0 if a > b else sum(range(a, b + 1)),
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_wrong_stride_f32",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_wrong_stride_f32",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair wrong element stride: sum %n contiguous `f32` elements at %a (0.0:f32 if %n <= 0). Current code multiplies index by 8 instead of 4 bytes.",
            acceptance_desc="[1.5, 2.5, -1.0, 3.0]->6.0.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0.0:f32), loop(0:i64, 0.0:f32)\n"
                "loop(%i: i64, %acc: f32):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %acc2: f32 = add.f32 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: f32):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0.0:f32), loop(0:i64, 0.0:f32)\n"
                "loop(%i: i64, %acc: f32):\n"
                "  %off: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: f32 = load.f32 %p\n"
                "  %acc2: f32 = add.f32 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: f32):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [{"a": [1.0], "n": 0}, {"a": [1.5, 2.5, -1.0, 3.0], "n": 4}, {"a": [0.25, 0.5, 0.75, 1.0, 1.5], "n": 5}],
                lambda tc: sum(tc["a"][:tc["n"]]),
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_shr_vs_sar",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_shr_vs_sar",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair right-shift sign bug: compute arithmetic floor division of signed %x by 8 (`%x >>s 3`). Current body uses logical `shr.i64` instead of arithmetic `sar.i64`.",
            acceptance_desc="16->2, -16->-2, -1->-1.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = shr.i64 %x, 3:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: i64 = sar.i64 %x, 3:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (16,), (15,), (-1,), (-8,), (-16,), (-100,)],
                lambda x: x >> 3,
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_swapped_select",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_swapped_select",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair swapped `select` operands: return the signed MAXIMUM of %a and %b. Current body selects %b when %a > %b.",
            acceptance_desc="(3,9)->9; (-5,-2)->-2.",
            stub_body=(
                "entry:\n"
                "  %gt: bool = gt.i64 %a, %b\n"
                "  %r: i64 = select.i64 %gt, %b, %a\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %gt: bool = gt.i64 %a, %b\n"
                "  %r: i64 = select.i64 %gt, %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "i64",
                [(3, 9), (9, 3), (-5, -2), (0, 0), (-100, 100)],
                lambda a, b: max(a, b),
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_wrong_init_prod",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_wrong_init_prod",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair product accumulator init: return the product of the first %n i64 elements of %a (return 1:i64 if %n <= 0). Current body initializes accumulator to 0:i64 instead of 1:i64.",
            acceptance_desc="[2,3,4]->24; empty->1.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(1:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = mul.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(1:i64), loop(0:i64, 1:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = mul.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [5], "n": 0}, {"a": [2, 3, 4], "n": 3}, {"a": [-2, 5, -3], "n": 3}, {"a": [7, 0, 9], "n": 3}],
                lambda tc: (lambda r: r)(eval("*".join(str(x) for x in tc["a"][:tc["n"]])) if tc["n"] > 0 else 1),
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_signed_vs_unsigned_cmp",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_signed_vs_unsigned_cmp",
            params=(("%a", "i64"), ("%b", "i64")),
            ret="bool",
            effects=("pure", "leaf"),
            contract="Repair signed/unsigned comparison bug: return 1:bool iff unsigned 64-bit %a >=u %b. Current body uses signed `ge.i64` instead of unsigned `uge.i64`.",
            acceptance_desc="(-1, 5)->1:bool; (5, -1)->0:bool.",
            stub_body=(
                "entry:\n"
                "  %r: bool = ge.i64 %a, %b\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: bool = uge.i64 %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 2, "bool",
                [(-1, 5), (5, -1), (-1, -1), (0, 0), (10, 5), (-2, -1)],
                lambda a, b: _u64(a) >= _u64(b),
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_missing_empty_guard",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_missing_empty_guard",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair missing empty-array guard: return the first element a[0] if %n > 0, else 0:i64. Current body unconditionally loads a[0] even when %n <= 0.",
            acceptance_desc="([9,2], 2)->9; ([9,2], 0)->0.",
            stub_body=(
                "entry:\n"
                "  %v: i64 = load.i64 %a\n"
                "  ret %v"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, zero, nonempty\n"
                "zero:\n"
                "  ret 0:i64\n"
                "nonempty:\n"
                "  %v: i64 = load.i64 %a\n"
                "  ret %v"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [{"a": [99], "n": 0}, {"a": [99], "n": -2}, {"a": [9, 2], "n": 2}, {"a": [-7], "n": 1}],
                lambda tc: 0 if tc["n"] <= 0 else tc["a"][0],
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_wrong_byte_load",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_wrong_byte_load",
            params=(("%p", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair byte load width bug: return the sum of the first %n unsigned bytes at %p (0:i64 if %n <= 0). Current body uses 8-byte `load.i64` instead of 1-byte `load8.i64`.",
            acceptance_desc="bytes([1,2,3,4], 4)->10; bytes('ABC', 3)->198.",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %b: i64 = load.i64 %bp\n"
                "  %acc2: i64 = add.i64 %acc, %b\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %b: i64 = load8.i64 %bp\n"
                "  %acc2: i64 = add.i64 %acc, %b\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "slice_ret", "i64",
                [{"s": "", "n": 0}, {"s": "ABC"}, {"s": bytes([1, 2, 3, 4, 255])}],
                lambda tc: sum(tc["s"].encode("ascii") if isinstance(tc["s"], str) else tc["s"]) if tc.get("n", 1) != 0 else 0,
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_unmasked_shift",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_unmasked_shift",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair missing bitmask: extract byte 1 (bits 8..15, unsigned 0..255) of %x: (%x >>u 8) & 255. Current body forgets `and.i64 ..., 255:i64`.",
            acceptance_desc="0x123456->0x34; -1->255.",
            stub_body=(
                "entry:\n"
                "  %r: i64 = shr.i64 %x, 8:i64\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %s: i64 = shr.i64 %x, 8:i64\n"
                "  %r: i64 = and.i64 %s, 255:i64\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(0,), (0x123456,), (0xABCD00,), (-1,), (0xFF00,)],
                lambda x: (_u64(x) >> 8) & 0xFF,
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_missing_store_back",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_missing_store_back",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Repair missing store: double each of the first %n i64 elements of %a in place (a[i] = a[i] * 2). Current loop computes `%v2` but forgets `store.i64 %p, %v2`.",
            acceptance_desc="[1,-3,5]->[2,-6,10].",
            stub_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %v2: i64 = mul.i64 %v, 2:i64\n"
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
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %v2: i64 = mul.i64 %v, 2:i64\n"
                "  store.i64 %p, %v2\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [{"a": [4], "n": 0}, {"a": [1, -3, 5, 0], "n": 4}],
                lambda tc: (None, [x * 2 for x in tc["a"][:tc["n"]]] + tc["a"][tc["n"]:]),
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_wrong_fma_order",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_wrong_fma_order",
            params=(("%a", "f32"), ("%b", "f32"), ("%c", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Repair swapped `fma.f32` arguments: return %a * %b + %c. Current body computes `fma.f32 %a, %c, %b` (%a * %c + %b).",
            acceptance_desc="(2.0, 3.0, 10.0)->16.0.",
            stub_body=(
                "entry:\n"
                "  %r: f32 = fma.f32 %a, %c, %b\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %r: f32 = fma.f32 %a, %b, %c\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(2.0, 3.0, 10.0), (-4.0, 2.5, 1.0), (0.5, 8.0, -3.0)],
                lambda a, b, c: a * b + c,
            ),
        ),
        V3TaskDef(
            task_id="d3_rs_neg_sign_bug",
            stratum="repair_semantic",
            category="repair",
            fn_name="d3_rs_neg_sign_bug",
            params=(("%x", "i64"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Repair inverted sign check: return |%x| (non-negative absolute value of signed i64 %x). Current body checks `gt.i64 %x, 0:i64` instead of `lt.i64 %x, 0:i64`.",
            acceptance_desc="-7->7, 0->0, 9->9.",
            stub_body=(
                "entry:\n"
                "  %neg: bool = gt.i64 %x, 0:i64\n"
                "  %nx: i64 = sub.i64 0:i64, %x\n"
                "  %r: i64 = select.i64 %neg, %nx, %x\n"
                "  ret %r"
            ),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.i64 %x, 0:i64\n"
                "  %nx: i64 = sub.i64 0:i64, %x\n"
                "  %r: i64 = select.i64 %neg, %nx, %x\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_i64_oracle(
                cn, fn, 1, "i64",
                [(-100,), (-7,), (0,), (1,), (9,), (99999,)],
                lambda x: abs(x),
            ),
        ),
    ]


# ===========================================================================
# Stratum 7: gpu_kernel (12 SPIR-V GPU kernel fn tasks)
# ===========================================================================

def dev_gpu_kernel_defs() -> list[V3TaskDef]:
    n1 = 96
    f_a = [float(i - 48) * 0.25 for i in range(n1)]
    f_b = [float((i * 5) % 17 - 8) * 0.5 for i in range(n1)]
    i32_a = [(i * 7 - 50) for i in range(n1)]
    i64_a = [(i * 13 - 200) for i in range(n1)]
    w2d, h2d = 10, 8

    return [
        V3TaskDef(
            task_id="d3_k_vec_add_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_vec_add_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: let %i = global_id 0:i64. If %i >= %n return immediately; else compute out[i] = a[i] + b[i] (f32, 4-byte stride).",
            acceptance_desc="Verified via SPIR-V compile + cpu_dispatch across 96 elements + 16 out-of-bounds sentinels.",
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
                "  %s: f32 = add.f32 %va, %vb\n"
                "  store.f32 %po, %s\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("i64", n1)],
                (2, 1, 1),
                [a + b for a, b in zip(f_a, f_b)],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_scale_bias_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_scale_bias_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%scale", "f32"), ("%bias", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] * %scale + %bias (f32, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="Verified via SPIR-V + cpu_dispatch with sentinel tail.",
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
                "  %r: f32 = fma.f32 %v, %scale, %bias\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("f32", 1.75), ("f32", -3.25), ("i64", n1)],
                (2, 1, 1),
                [x * 1.75 - 3.25 for x in f_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_clamp_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_clamp_f32",
            params=(("%buf", "ptr"), ("%lo", "f32"), ("%hi", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, clamp buf[i] in place to [%lo, %hi] (f32, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="In-place f32 clamp verified with sentinel tail.",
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
                "  %a: f32 = max.f32 %v, %lo\n"
                "  %r: f32 = min.f32 %a, %hi\n"
                "  store.f32 %p, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("f32", -2.5), ("f32", 4.0), ("i64", n1)],
                (2, 1, 1),
                [max(-2.5, min(4.0, x)) for x in f_a],
                init_out=f_a,
            ),
        ),
        V3TaskDef(
            task_id="d3_k_square_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_square_i32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] * inp[i] on `i32` buffers (4-byte stride). Return if %i >= %n.",
            acceptance_desc="i32 squaring kernel verified via SPIR-V + cpu_dispatch.",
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
                "  %r: i32 = mul.i32 %v, %v\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 16,
                [("out_buf", None), ("in_i32", i32_a), ("i64", n1)],
                (2, 1, 1),
                [_s32(x * x) for x in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_abs_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_abs_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = abs.f32 inp[i] (4-byte stride). Return if %i >= %n.",
            acceptance_desc="abs.f32 kernel verified with sentinel tail.",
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
                "  %r: f32 = abs.f32 %v\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("i64", n1)],
                (2, 1, 1),
                [abs(x) for x in f_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_lerp_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_lerp_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%t", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = a[i] + (b[i] - a[i]) * %t (f32, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="Elementwise f32 lerp kernel verified via SPIR-V + cpu_dispatch.",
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
                "  %d: f32 = sub.f32 %vb, %va\n"
                "  %r: f32 = fma.f32 %d, %t, %va\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("f32", 0.35), ("i64", n1)],
                (2, 1, 1),
                [a + (b - a) * 0.35 for a, b in zip(f_a, f_b)],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_leaky_relu_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_leaky_relu_f32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%alpha", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] if inp[i] >= 0.0 else inp[i] * %alpha (f32, 4-byte stride). Return if %i >= %n.",
            acceptance_desc="Leaky ReLU kernel verified with negative and positive inputs.",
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
                "  %neg: bool = lt.f32 %v, 0.0:f32\n"
                "  %scaled: f32 = mul.f32 %v, %alpha\n"
                "  %r: f32 = select.f32 %neg, %scaled, %v\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("f32", 0.1), ("i64", n1)],
                (2, 1, 1),
                [x if x >= 0.0 else x * 0.1 for x in f_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_xor_mask_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_xor_mask_i32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%mask", "i32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] ^ %mask on `i32` buffers (4-byte stride). Return if %i >= %n.",
            acceptance_desc="i32 bitwise XOR kernel verified via SPIR-V + cpu_dispatch.",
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
                "  %r: i32 = xor.i32 %v, %mask\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 16,
                [("out_buf", None), ("in_i32", i32_a), ("i32", 0x5A5A5A5A), ("i64", n1)],
                (2, 1, 1),
                [_s32(x ^ 0x5A5A5A5A) for x in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_add_const_i64",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_add_const_i64",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%delta", "i64"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = inp[i] + %delta on `i64` buffers (8-byte stride!). Return if %i >= %n.",
            acceptance_desc="i64 8-byte stride kernel verified with sentinel tail.",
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
                "  %r: i64 = add.i64 %v, %delta\n"
                "  store.i64 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i64", n1, 16,
                [("out_buf", None), ("in_i64", i64_a), ("i64", 1000), ("i64", n1)],
                (2, 1, 1),
                [x + 1000 for x in i64_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_max_pair_f32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_max_pair_f32",
            params=(("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, compute out[i] = max.f32(a[i], b[i]) (4-byte stride). Return if %i >= %n.",
            acceptance_desc="Elementwise max.f32 kernel verified via SPIR-V + cpu_dispatch.",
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
                "  %r: f32 = max.f32 %va, %vb\n"
                "  store.f32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "f32", n1, 16,
                [("out_buf", None), ("in_f32", f_a), ("in_f32", f_b), ("i64", n1)],
                (2, 1, 1),
                [max(a, b) for a, b in zip(f_a, f_b)],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_threshold_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_threshold_i32",
            params=(("%out", "ptr"), ("%inp", "ptr"), ("%thr", "i32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(64, 1, 1),
            contract="GPU compute kernel: for %i = global_id 0:i64 < %n, write 1:i32 if inp[i] > %thr (signed `gt.i32`) else 0:i32 into out[i] (4-byte stride). Return if %i >= %n.",
            acceptance_desc="Binary threshold i32 kernel verified with sentinel tail.",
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
                "  %gt: bool = gt.i32 %v, %thr\n"
                "  %r: i32 = select.i32 %gt, 1:i32, 0:i32\n"
                "  store.i32 %po, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", n1, 16,
                [("out_buf", None), ("in_i32", i32_a), ("i32", 25), ("i64", n1)],
                (2, 1, 1),
                [1 if x > 25 else 0 for x in i32_a],
            ),
        ),
        V3TaskDef(
            task_id="d3_k_2d_fill_i32",
            stratum="gpu_kernel",
            category="implement",
            fn_name="d3_k_2d_fill_i32",
            params=(("%out", "ptr"), ("%w", "i64"), ("%h", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(8, 8, 1),
            contract="2D GPU compute kernel: let %x = global_id 0:i64 and %y = global_id 1:i64. If %x >= %w or %y >= %h return immediately; else let %idx = %y * %w + %x and write trunc.i32(%idx) to out[%idx] (4-byte stride).",
            acceptance_desc="10x8 2D grid dispatched with 2x2 workgroups of [8,8,1] + sentinel tail.",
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
                "  %po: ptr = ptradd.ptr %out, %off\n"
                "  %v: i32 = trunc.i32 %idx\n"
                "  store.i32 %po, %v\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_kernel_oracle(
                cn, fn, "i32", w2d * h2d, 16,
                [("out_buf", None), ("i64", w2d), ("i64", h2d)],
                (2, 2, 1),
                [y * w2d + x for y in range(h2d) for x in range(w2d)],
            ),
        ),
    ]


# ===========================================================================
# Stratum 8: clarify (16 genuinely underspecified contracts)
# ===========================================================================

def dev_clarify_defs() -> list[V3TaskDef]:
    specs = [
        (
            "d3_clar_empty_min",
            (("%a", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Return the minimum element of i64 array %a of length %n. Callers may pass %n == 0.",
            "What sentinel value should be returned when %n == 0?",
        ),
        (
            "d3_clar_tie_break_argmax",
            (("%a", "ptr"), ("%n", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Return the index of the maximum element in non-empty array %a (%n > 0). The array may contain duplicate maximum values.",
            "When multiple elements tie for the maximum, should the first or last index be returned?",
        ),
        (
            "d3_clar_float_rounding",
            (("%x", "f32"),),
            "i64",
            ("pure", "leaf"),
            "Convert finite float %x into an integer i64 result.",
            "Which rounding mode should be used (truncate toward zero, floor, ceil, or round to nearest)?",
        ),
        (
            "d3_clar_div_zero_policy",
            (("%a", "i64"), ("%b", "i64")),
            "i64",
            ("pure", "leaf"),
            "Compute a safe integer quotient of %a divided by %b where %b may be 0.",
            "What should be returned when %b == 0?",
        ),
        (
            "d3_clar_2d_layout_order",
            (("%row", "i64"), ("%col", "i64"), ("%w", "i64"), ("%h", "i64")),
            "i64",
            ("pure", "leaf"),
            "Compute the flat 1D buffer index for 2D grid coordinates (%row, %col) inside a %w by %h matrix.",
            "Should the matrix use row-major or column-major memory layout?",
        ),
        (
            "d3_clar_bit_pack_order",
            (("%a", "i64"), ("%b", "i64"), ("%c", "i64"), ("%d", "i64")),
            "i64",
            ("pure", "leaf"),
            "Pack four 8-bit values %a, %b, %c, %d into a single 32-bit integer stored in i64.",
            "Which byte order should be used (is %a placed in the lowest bits 0..7 or highest bits 24..31)?",
        ),
        (
            "d3_clar_overflow_policy",
            (("%a", "i32"), ("%b", "i32")),
            "i32",
            ("pure", "leaf"),
            "Compute the sum of signed 32-bit integers %a and %b where the sum may exceed 32-bit signed range.",
            "Should overflow wrap around modulo 2^32 or saturate to [INT32_MIN, INT32_MAX]?",
        ),
        (
            "d3_clar_sort_direction",
            (("%a", "ptr"), ("%n", "i64")),
            "bool",
            ("no_syscall", "no_alloc", "leaf"),
            "Return 1:bool iff the %n elements of array %a are sorted.",
            "Should this check ascending or descending order, and are equal adjacent elements allowed?",
        ),
        (
            "d3_clar_case_sensitivity",
            (("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            "bool",
            ("no_syscall", "no_alloc", "leaf"),
            "Compare two ASCII text buffers %a and %b of length %n for equality.",
            "Should ASCII letter comparison be case-sensitive or case-insensitive?",
        ),
        (
            "d3_clar_negative_sqrt",
            (("%n", "i64"),),
            "i64",
            ("pure", "leaf"),
            "Compute the integer square root of signed integer %n. Callers may pass negative numbers.",
            "What value should be returned when %n < 0?",
        ),
        (
            "d3_clar_range_inclusive",
            (("%lo", "i64"), ("%hi", "i64")),
            "i64",
            ("pure", "leaf"),
            "Return the sum of integers from %lo to %hi (%lo <= %hi).",
            "Is the upper bound %hi inclusive or exclusive?",
        ),
        (
            "d3_clar_zero_vec_norm",
            (("%v", "f32x4"),),
            "f32x4",
            ("pure", "leaf"),
            "Normalize 3D vector %v to unit length. Input %v may be the zero vector (0, 0, 0).",
            "What fallback vector should be returned when %v has zero length (e.g., zero vector or unit axis)?",
        ),
        (
            "d3_clar_endianness_load",
            (("%p", "ptr"),),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Decode a 4-byte unsigned integer from the byte buffer at %p into an i64.",
            "Are the 4 bytes stored in little-endian or big-endian byte order?",
        ),
        (
            "d3_clar_oob_index_policy",
            (("%a", "ptr"), ("%n", "i64"), ("%idx", "i64")),
            "i64",
            ("no_syscall", "no_alloc", "leaf"),
            "Safely read element %idx from i64 array %a of length %n, where %idx may be out of bounds.",
            "When %idx is out of bounds, should it clamp to the nearest valid index or return a default sentinel value?",
        ),
        (
            "d3_clar_pad_fill_value",
            (("%dst", "ptr"), ("%src", "ptr"), ("%src_n", "i64"), ("%dst_n", "i64")),
            "void",
            ("no_syscall", "no_alloc", "leaf"),
            "Copy %src (length %src_n) into %dst (length %dst_n, where %dst_n may be larger than %src_n) and pad any remaining slots.",
            "What padding value should be written into the extra slots when %dst_n > %src_n?",
        ),
        (
            "d3_clar_kernel_boundary",
            (("%out", "ptr"), ("%inp", "ptr"), ("%n", "i64")),
            "void",
            (),
            "GPU compute kernel: compute a 3-point stencil average (inp[i-1] + inp[i] + inp[i+1]) / 3.0 for 0 <= i < %n, including boundary indices i == 0 and i == %n - 1.",
            "What boundary condition should be used at i == 0 and i == %n - 1 (clamp-to-edge, zero-pad, wrap-around, or skip)?",
        ),
    ]
    out: list[V3TaskDef] = []
    for tid, params, ret, effects, contract, ref_q in specs:
        is_k = tid == "d3_clar_kernel_boundary"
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
                is_kernel=is_k,
                workgroup=(64, 1, 1) if is_k else None,
            )
        )
    return out
