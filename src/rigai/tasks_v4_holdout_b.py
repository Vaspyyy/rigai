"""SEALED eval_holdout_v4 Part B: Strata 3-4 (mem_ptr=24, float_simd=20 -> 44 tasks).

Strictly disjoint in algorithm families and identifiers from dev_v3, holdout_v3,
riginfer_block.rig, and ALL training corpora. Audited via §8.1 RigMutant and SEALED.
"""

from __future__ import annotations

import math
from typing import Any

from rigai.oracles_v3 import (
    make_bytes_oracle,
    make_f32_buf_oracle,
    make_f32x4_oracle,
    make_i64_2buf_oracle,
    make_i64_arr_mut_oracle,
    make_i64_arr_scan_oracle,
    make_scalar_float_oracle,
)
from rigai.tasks_v3_common import V3TaskDef, default_stub_for


# ===========================================================================
# Stratum 3: mem_ptr (24 SEALED v4 tasks)
# ===========================================================================

def holdout_v4_mem_ptr_defs() -> list[V3TaskDef]:
    def _upper_bound(arr: list[int], n: int, tgt: int) -> int:
        if n <= 0:
            return 0
        lo, hi = 0, n
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            if arr[mid] <= tgt:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _min_abs_elem(arr: list[int], n: int) -> int:
        if n <= 0:
            return 0
        best = arr[0]
        best_a = abs(best)
        for x in arr[1:n]:
            ax = abs(x)
            if ax < best_a or (ax == best_a and x < best):
                best = x
                best_a = ax
        return best

    def _equilibrium(arr: list[int], n: int) -> int:
        if n <= 0:
            return -1
        total = sum(arr[:n])
        left = 0
        for i in range(n):
            if left == total - left - arr[i]:
                return i
            left += arr[i]
        return -1

    def _boyer_moore(arr: list[int], n: int) -> int:
        if n <= 0:
            return 0
        cand = 0
        cnt = 0
        for x in arr[:n]:
            if cnt == 0:
                cand = x
                cnt = 1
            elif x == cand:
                cnt += 1
            else:
                cnt -= 1
        return cand

    def _bubble_pass(arr: list[int], n: int) -> list[int]:
        out = list(arr)
        for i in range(max(0, n - 1)):
            if out[i] > out[i + 1]:
                out[i], out[i + 1] = out[i + 1], out[i]
        return out

    def _partition_neg(arr: list[int], n: int) -> tuple[int, list[int]]:
        if n <= 0:
            return 0, []
        negs = [x for x in arr[:n] if x < 0]
        nonnegs = [x for x in arr[:n] if x >= 0]
        return len(negs), negs + nonnegs

    def _rot13_lower(s: str, n: int) -> bytes:
        b = bytearray(s.encode("ascii"))
        for i in range(max(0, n)):
            if 97 <= b[i] <= 122:
                b[i] = 97 + ((b[i] - 97 + 13) % 26)
        return bytes(b)

    return [
        V3TaskDef(
            task_id="h4_arr_sum_even_idx",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_sum_even_idx",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the sum of elements at EVEN indices (0, 2, 4, ...) < %n in i64 array %a. Return 0:i64 if %n <= 0.",
            acceptance_desc="[10,20,30,40,50]->90; [7]->7; empty->0.",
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
                "  %acc2: i64 = add.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 2:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [99], "n": 0},
                    {"a": [99], "n": -2},
                    {"a": [7], "n": 1},
                    {"a": [5, 100], "n": 2},
                    {"a": [10, 20, 30, 40, 50], "n": 5},
                    {"a": [-3, 9, 4, -8, 11, 2], "n": 6},
                ],
                lambda tc: sum(tc["a"][i] for i in range(0, max(0, tc["n"]), 2)),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_xor_all",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_xor_all",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the bitwise XOR of all %n i64 elements at %a. Return 0:i64 if %n <= 0.",
            acceptance_desc="[5,3,5]->3; [7]->7; empty->0.",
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
                "  %acc2: i64 = xor.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [42], "n": 0},
                    {"a": [42], "n": -1},
                    {"a": [7], "n": 1},
                    {"a": [5, 3, 5], "n": 3},
                    {"a": [1, 2, 4, 8, -1], "n": 5},
                    {"a": [100, 200, 100, 200], "n": 4},
                ],
                lambda tc: (lambda r: r)(eval("0" if tc["n"] <= 0 else "^".join(str(x) for x in tc["a"][:tc["n"]]))),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_count_valleys",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_count_valleys",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Count strict interior local minima ('valleys') in i64 array %a of length %n: indices i in [1, %n - 2] where a[i] < a[i - 1] and a[i] < a[i + 1]. Return 0:i64 if %n < 3.",
            acceptance_desc="[5,2,6,1,4]->2; [3,3,3]->0; [2,1]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sm: bool = lt.i64 %n, 3:i64\n"
                "  br %sm, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  %lim: i64 = sub.i64 %n, 1:i64\n"
                "  br loop(1:i64, 0:i64, %lim)\n"
                "loop(%i: i64, %cnt: i64, %lim_v: i64):\n"
                "  %go: bool = lt.i64 %i, %lim_v\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %ip1: i64 = add.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %im1, 8:i64\n"
                "  %o1: i64 = mul.i64 %i, 8:i64\n"
                "  %o2: i64 = mul.i64 %ip1, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %p2: ptr = ptradd.ptr %a, %o2\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %v2: i64 = load.i64 %p2\n"
                "  %c1: bool = lt.i64 %v1, %v0\n"
                "  %c2: bool = lt.i64 %v1, %v2\n"
                "  %ok: bool = and.bool %c1, %c2\n"
                "  %inc: i64 = zext.i64 %ok\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  br loop(%ip1, %cnt2, %lim_v)\n"
                "done:\n"
                "  ret %cnt"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [1, 2], "n": 0},
                    {"a": [1, 2], "n": 2},
                    {"a": [5, 1, 5], "n": 3},
                    {"a": [5, 5, 5], "n": 3},
                    {"a": [5, 2, 6, 1, 4], "n": 5},
                    {"a": [2, -3, 1, 4, -5, 0], "n": 6},
                    {"a": [-1, -5, -2, -9, -3, -3, -4, 0], "n": 8},
                ],
                lambda tc: sum(
                    1 for i in range(1, tc["n"] - 1)
                    if tc["a"][i] < tc["a"][i - 1] and tc["a"][i] < tc["a"][i + 1]
                ),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_first_gt_target",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_first_gt_target",
            params=(("%a", "ptr"), ("%n", "i64"), ("%tgt", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the 0-based index of the FIRST element in i64 array %a[0..%n) strictly greater than %tgt, or -1:i64 if none exists (or %n <= 0).",
            acceptance_desc="[1,5,5,9],tgt=5 -> 3; [1,2],tgt=5 -> -1; empty -> -1.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, nf, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, nf\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %hit: bool = gt.i64 %v, %tgt\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %hit, found(%i), loop(%i2)\n"
                "found(%idx: i64):\n"
                "  ret %idx\n"
                "nf:\n"
                "  ret -1:i64"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [10], "n": 0, "extra": (5,)},
                    {"a": [10], "n": -1, "extra": (5,)},
                    {"a": [10], "n": 1, "extra": (5,)},
                    {"a": [1, 5, 5, 9], "n": 4, "extra": (5,)},
                    {"a": [-10, -5, -2, -1], "n": 4, "extra": (-4,)},
                    {"a": [1, 2, 3], "n": 3, "extra": (3,)},
                ],
                lambda tc: next((i for i in range(max(0, tc["n"])) if tc["a"][i] > tc["extra"][0]), -1),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_upper_bound",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_upper_bound",
            params=(("%a", "ptr"), ("%n", "i64"), ("%tgt", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Given a sorted ascending i64 array %a of length %n, return the upper_bound index: the smallest i in [0, %n] such that a[i] > %tgt (returning %n if all elements <= %tgt, or 0:i64 if %n <= 0).",
            acceptance_desc="[1,3,3,7],tgt=3->3; [1,3,3,7],tgt=0->0; [1,3,3,7],tgt=9->4.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, %n)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%lo: i64, %hi: i64):\n"
                "  %go: bool = lt.i64 %lo, %hi\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %diff: i64 = sub.i64 %hi, %lo\n"
                "  %half: i64 = shr.i64 %diff, 1:i64\n"
                "  %mid: i64 = add.i64 %lo, %half\n"
                "  %off: i64 = mul.i64 %mid, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %le: bool = le.i64 %v, %tgt\n"
                "  %m1: i64 = add.i64 %mid, 1:i64\n"
                "  %lo2: i64 = select.i64 %le, %m1, %lo\n"
                "  %hi2: i64 = select.i64 %le, %hi, %mid\n"
                "  br loop(%lo2, %hi2)\n"
                "done:\n"
                "  ret %lo"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [1], "n": 0, "extra": (1,)},
                    {"a": [1], "n": -2, "extra": (1,)},
                    {"a": [5], "n": 1, "extra": (5,)},
                    {"a": [5], "n": 1, "extra": (4,)},
                    {"a": [1, 3, 3, 7], "n": 4, "extra": (3,)},
                    {"a": [1, 3, 3, 7], "n": 4, "extra": (0,)},
                    {"a": [1, 3, 3, 7], "n": 4, "extra": (9,)},
                    {"a": [-10, -5, -5, 0, 2, 8], "n": 6, "extra": (-5,)},
                ],
                lambda tc: _upper_bound(tc["a"], tc["n"], tc["extra"][0]),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_max_window2_sum",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_max_window2_sum",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the maximum sum of any two adjacent elements a[i] + a[i + 1] (0 <= i < %n - 1) in i64 array %a (handles all-negative arrays!). Return 0:i64 if %n < 2.",
            acceptance_desc="[1,9,-2,8,3]->11; [-10,-2,-5,-8]->-7; [5]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sm: bool = lt.i64 %n, 2:i64\n"
                "  br %sm, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  %p1: ptr = ptradd.ptr %a, 8:i64\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %b0: i64 = add.i64 %v0, %v1\n"
                "  br loop(2:i64, %v1, %b0)\n"
                "loop(%i: i64, %prev: i64, %best: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %cur: i64 = load.i64 %p\n"
                "  %s: i64 = add.i64 %prev, %cur\n"
                "  %gt: bool = gt.i64 %s, %best\n"
                "  %best2: i64 = select.i64 %gt, %s, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %cur, %best2)\n"
                "done:\n"
                "  ret %best"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [5], "n": 0},
                    {"a": [5], "n": 1},
                    {"a": [3, 4], "n": 2},
                    {"a": [1, 9, -2, 8, 3], "n": 5},
                    {"a": [-10, -2, -5, -8], "n": 4},
                    {"a": [10, 1, 1, 12], "n": 4},
                ],
                lambda tc: 0 if tc["n"] < 2 else max(tc["a"][i] + tc["a"][i + 1] for i in range(tc["n"] - 1)),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_min_abs_elem",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_min_abs_elem",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the element of i64 array %a[0..%n) with the smallest absolute value |a[i]|; if two elements tie on |a[i]|, choose the smaller signed value (e.g. -3 beats +3). Return 0:i64 if %n <= 0.",
            acceptance_desc="[5,-3,3,-8]->-3; [4,-2,0,1]->0; [-9]->-9; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  %n0: bool = lt.i64 %v0, 0:i64\n"
                "  %nv0: i64 = sub.i64 0:i64, %v0\n"
                "  %a0: i64 = select.i64 %n0, %nv0, %v0\n"
                "  br loop(1:i64, %v0, %a0)\n"
                "loop(%i: i64, %best: i64, %babs: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %vn: bool = lt.i64 %v, 0:i64\n"
                "  %nv: i64 = sub.i64 0:i64, %v\n"
                "  %av: i64 = select.i64 %vn, %nv, %v\n"
                "  %less: bool = lt.i64 %av, %babs\n"
                "  %tie: bool = eq.i64 %av, %babs\n"
                "  %sless: bool = lt.i64 %v, %best\n"
                "  %tiewin: bool = and.bool %tie, %sless\n"
                "  %upd: bool = or.bool %less, %tiewin\n"
                "  %best2: i64 = select.i64 %upd, %v, %best\n"
                "  %babs2: i64 = select.i64 %upd, %av, %babs\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %best2, %babs2)\n"
                "done:\n"
                "  ret %best"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [5], "n": 0},
                    {"a": [5], "n": -1},
                    {"a": [-9], "n": 1},
                    {"a": [5, 3, -3, -8], "n": 4},
                    {"a": [5, -3, 3, -8], "n": 4},
                    {"a": [4, -2, 0, 1], "n": 4},
                    {"a": [-10, -4, 7, 2], "n": 4},
                ],
                lambda tc: _min_abs_elem(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_equilibrium_idx",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_equilibrium_idx",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the smallest index i in [0, %n) such that sum(a[0..i)) == sum(a[i+1..%n)), or -1:i64 if none exists (or %n <= 0).",
            acceptance_desc="[1,7,3,6,5,6]->3; [2,1,-1]->0; [1,2,3]->-1; [9]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, nf, sum_l(0:i64, 0:i64)\n"
                "sum_l(%i: i64, %tot: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, sum_s, scan(0:i64, 0:i64, %tot)\n"
                "sum_s:\n"
                "  %o: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %o\n"
                "  %v: i64 = load.i64 %p\n"
                "  %tot2: i64 = add.i64 %tot, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br sum_l(%i2, %tot2)\n"
                "scan(%j: i64, %left: i64, %total: i64):\n"
                "  %go2: bool = lt.i64 %j, %n\n"
                "  br %go2, chk, nf\n"
                "chk:\n"
                "  %oj: i64 = mul.i64 %j, 8:i64\n"
                "  %pj: ptr = ptradd.ptr %a, %oj\n"
                "  %vj: i64 = load.i64 %pj\n"
                "  %rem1: i64 = sub.i64 %total, %left\n"
                "  %right: i64 = sub.i64 %rem1, %vj\n"
                "  %eq: bool = eq.i64 %left, %right\n"
                "  %left2: i64 = add.i64 %left, %vj\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br %eq, hit(%j), scan(%j2, %left2, %total)\n"
                "hit(%idx: i64):\n"
                "  ret %idx\n"
                "nf:\n"
                "  ret -1:i64"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [1], "n": 0},
                    {"a": [1], "n": -1},
                    {"a": [9], "n": 1},
                    {"a": [1, 7, 3, 6, 5, 6], "n": 6},
                    {"a": [2, 1, -1], "n": 3},
                    {"a": [-1, 1, 5], "n": 3},
                    {"a": [1, 2, 3], "n": 3},
                ],
                lambda tc: _equilibrium(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_has_dup_adj",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_has_dup_adj",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="bool",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return 1:bool iff any two adjacent elements in i64 array %a[0..%n) are equal (a[i] == a[i+1]). Return 0:bool if %n < 2.",
            acceptance_desc="[1,2,2,3]->1; [1,2,1,2]->0; [5]->0; empty->0.",
            stub_body=default_stub_for("bool"),
            reference_body=(
                "entry:\n"
                "  %sm: bool = lt.i64 %n, 2:i64\n"
                "  br %sm, ret_f, init\n"
                "ret_f:\n"
                "  ret 0:bool\n"
                "ret_t:\n"
                "  ret 1:bool\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br loop(1:i64, %v0)\n"
                "loop(%i: i64, %prev: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, ret_f\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %cur: i64 = load.i64 %p\n"
                "  %eq: bool = eq.i64 %cur, %prev\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %eq, ret_t, loop(%i2, %cur)"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "bool",
                [
                    {"a": [5, 5], "n": 0},
                    {"a": [5, 5], "n": 1},
                    {"a": [5, 5], "n": 2},
                    {"a": [1, 2, 2, 3], "n": 4},
                    {"a": [1, 2, 1, 2], "n": 4},
                    {"a": [9, 8, 7, 7], "n": 4},
                ],
                lambda tc: any(tc["a"][i] == tc["a"][i + 1] for i in range(max(0, tc["n"] - 1))),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_majority_cand",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_majority_cand",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Run the Boyer-Moore majority vote pass over i64 array %a[0..%n) (init cand=0, count=0; if count==0 set cand=v, count=1; else if v==cand count+=1 else count-=1) and return cand (0:i64 if %n <= 0).",
            acceptance_desc="[2,2,1,1,1,2,2]->2; [-3,5,-3,-3,1]->-3; empty->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, loop(0:i64, 0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "loop(%i: i64, %cand: i64, %cnt: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %is0: bool = eq.i64 %cnt, 0:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %is0, reset, vote\n"
                "reset:\n"
                "  br loop(%i2, %v, 1:i64)\n"
                "vote:\n"
                "  %same: bool = eq.i64 %v, %cand\n"
                "  %cp: i64 = add.i64 %cnt, 1:i64\n"
                "  %cm: i64 = sub.i64 %cnt, 1:i64\n"
                "  %cnt2: i64 = select.i64 %same, %cp, %cm\n"
                "  br loop(%i2, %cand, %cnt2)\n"
                "done:\n"
                "  ret %cand"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [7], "n": 0},
                    {"a": [7], "n": -1},
                    {"a": [7], "n": 1},
                    {"a": [1, 2, 3, 3, 3], "n": 5},
                    {"a": [5, 5, 1, 1, 1, 2, 1], "n": 7},
                    {"a": [2, 2, 1, 1, 1, 2, 2], "n": 7},
                    {"a": [-3, 5, -3, -3, 1], "n": 5},
                    {"a": [9, 8, 9, 7, 9, 6, 9], "n": 7},
                ],
                lambda tc: _boyer_moore(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_sum_gt_prev",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_sum_gt_prev",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the sum of all elements a[i] (for 1 <= i < %n) that are strictly greater than their immediate predecessor a[i - 1]. Return 0:i64 if %n < 2.",
            acceptance_desc="[3,5,2,7,7,9]->21 (5+7+9); [5,4,3]->0; [10]->0.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %sm: bool = lt.i64 %n, 2:i64\n"
                "  br %sm, ret0, init\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "init:\n"
                "  %v0: i64 = load.i64 %a\n"
                "  br loop(1:i64, %v0, 0:i64)\n"
                "loop(%i: i64, %prev: i64, %acc: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %cur: i64 = load.i64 %p\n"
                "  %gt: bool = gt.i64 %cur, %prev\n"
                "  %addv: i64 = select.i64 %gt, %cur, 0:i64\n"
                "  %acc2: i64 = add.i64 %acc, %addv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %cur, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_scan_oracle(
                cn, fn, "i64",
                [
                    {"a": [1, 9], "n": 0},
                    {"a": [1, 9], "n": 1},
                    {"a": [-3, 2], "n": 2},
                    {"a": [2, -3], "n": 2},
                    {"a": [3, 5, 2, 7, 7, 9], "n": 6},
                    {"a": [5, 4, 3, 2], "n": 4},
                    {"a": [-9, -5, -8, -1], "n": 4},
                ],
                lambda tc: sum(tc["a"][i] for i in range(1, max(0, tc["n"])) if tc["a"][i] > tc["a"][i - 1]),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_prefix_max_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_prefix_max_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Replace each element a[i] in i64 array %a[0..%n) in place with max(a[0], ..., a[i]) (handles negative arrays). Do nothing if %n <= 0.",
            acceptance_desc="[3,1,4,2,5]->[3,3,4,4,5]; [-5,-8,-2,-9]->[-5,-5,-2,-2].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, init\n"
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
                "  store.i64 %p, %best2\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %best2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [
                    {"a": [5, 2], "n": 0},
                    {"a": [5, 2], "n": -1},
                    {"a": [-4], "n": 1},
                    {"a": [3, 1, 4, 2, 5], "n": 5},
                    {"a": [-5, -8, -2, -9], "n": 4},
                ],
                lambda tc: (
                    None,
                    tc["a"] if tc["n"] <= 0 else [max(tc["a"][: i + 1]) for i in range(tc["n"])] + tc["a"][tc["n"] :],
                ),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_reverse_pairs_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_reverse_pairs_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Swap adjacent pairs (a[0],a[1]), (a[2],a[3]), ... in i64 array %a[0..%n) in place; leave the last element untouched if %n is odd. Do nothing if %n < 2.",
            acceptance_desc="[1,2,3,4,5]->[2,1,4,3,5]; [10,20]->[20,10]; [7]->[7].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %ip1: i64 = add.i64 %i, 1:i64\n"
                "  %go: bool = lt.i64 %ip1, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %o0: i64 = mul.i64 %i, 8:i64\n"
                "  %o1: i64 = mul.i64 %ip1, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  store.i64 %p0, %v1\n"
                "  store.i64 %p1, %v0\n"
                "  %i2: i64 = add.i64 %i, 2:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [
                    {"a": [1, 2], "n": 0},
                    {"a": [7], "n": 1},
                    {"a": [10, 20], "n": 2},
                    {"a": [1, 2, 3, 4, 5], "n": 5},
                    {"a": [9, 8, 7, 6], "n": 4},
                ],
                lambda tc: (
                    None,
                    (lambda xs: [xs[i + 1] if i % 2 == 0 and i + 1 < tc["n"] else (xs[i - 1] if i % 2 == 1 and i < tc["n"] else xs[i]) for i in range(len(xs))])(tc["a"]),
                ),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_shift_right_zero",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_shift_right_zero",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Shift i64 array %a[0..%n) right by 1 position in place: set a[i] = a[i - 1] for i = %n - 1 down to 1, and set a[0] = 0:i64. Do nothing if %n <= 0.",
            acceptance_desc="[1,2,3,4]->[0,1,2,3]; [9]->[0]; empty->no-op.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, init\n"
                "init:\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  br loop(%last)\n"
                "loop(%i: i64):\n"
                "  %go: bool = gt.i64 %i, 0:i64\n"
                "  br %go, step, set0\n"
                "step:\n"
                "  %im1: i64 = sub.i64 %i, 1:i64\n"
                "  %os: i64 = mul.i64 %im1, 8:i64\n"
                "  %od: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %a, %os\n"
                "  %pd: ptr = ptradd.ptr %a, %od\n"
                "  %v: i64 = load.i64 %ps\n"
                "  store.i64 %pd, %v\n"
                "  br loop(%im1)\n"
                "set0:\n"
                "  store.i64 %a, 0:i64\n"
                "  ret\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [
                    {"a": [5, 6], "n": 0},
                    {"a": [5, 6], "n": -1},
                    {"a": [9], "n": 1},
                    {"a": [1, 2, 3, 4], "n": 4},
                    {"a": [-3, 7, 11], "n": 3},
                ],
                lambda tc: (
                    None,
                    tc["a"] if tc["n"] <= 0 else [0] + tc["a"][: tc["n"] - 1] + tc["a"][tc["n"] :],
                ),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_scale_add_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_scale_add_inplace",
            params=(("%a", "ptr"), ("%n", "i64"), ("%scale", "i64"), ("%bias", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Update each element of i64 array %a[0..%n) in place to `a[i] * %scale + %bias`. Do nothing if %n <= 0.",
            acceptance_desc="[1,-2,3],scale=3,bias=-1 -> [2,-7,8].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %m: i64 = mul.i64 %v, %scale\n"
                "  %nv: i64 = add.i64 %m, %bias\n"
                "  store.i64 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [
                    {"a": [5], "n": 0, "extra": (3, 1)},
                    {"a": [5], "n": -1, "extra": (3, 1)},
                    {"a": [4], "n": 1, "extra": (-2, 5)},
                    {"a": [1, -2, 3, 0, -5], "n": 5, "extra": (3, -1)},
                ],
                lambda tc: (
                    None,
                    tc["a"] if tc["n"] <= 0 else [x * tc["extra"][0] + tc["extra"][1] for x in tc["a"][: tc["n"]]] + tc["a"][tc["n"] :],
                ),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_zero_neg_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_zero_neg_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Replace every negative element (< 0) in i64 array %a[0..%n) with 0:i64 in place (ReLU on i64). Do nothing if %n <= 0.",
            acceptance_desc="[-3,0,5,-1,2]->[0,0,5,0,2]; [-7]->[0].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %neg: bool = lt.i64 %v, 0:i64\n"
                "  %nv: i64 = select.i64 %neg, 0:i64, %v\n"
                "  store.i64 %p, %nv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [
                    {"a": [-5], "n": 0},
                    {"a": [-5], "n": -1},
                    {"a": [-7], "n": 1},
                    {"a": [-3, 0, 5, -1, 2], "n": 5},
                ],
                lambda tc: (
                    None,
                    tc["a"] if tc["n"] <= 0 else [max(0, x) for x in tc["a"][: tc["n"]]] + tc["a"][tc["n"] :],
                ),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_bubble_pass_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_bubble_pass_inplace",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Perform a SINGLE left-to-right bubble-sort pass over i64 array %a[0..%n): for i = 0 .. %n - 2, if a[i] > a[i + 1] swap them. Do nothing if %n < 2.",
            acceptance_desc="[4,2,5,1,3]->[2,4,1,3,5]; [1,2]->[1,2]; [9]->[9].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %sm: bool = lt.i64 %n, 2:i64\n"
                "  br %sm, done, init\n"
                "init:\n"
                "  %lim: i64 = sub.i64 %n, 1:i64\n"
                "  br loop(0:i64, %lim)\n"
                "loop(%i: i64, %lim_v: i64):\n"
                "  %go: bool = lt.i64 %i, %lim_v\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %ip1: i64 = add.i64 %i, 1:i64\n"
                "  %o0: i64 = mul.i64 %i, 8:i64\n"
                "  %o1: i64 = mul.i64 %ip1, 8:i64\n"
                "  %p0: ptr = ptradd.ptr %a, %o0\n"
                "  %p1: ptr = ptradd.ptr %a, %o1\n"
                "  %v0: i64 = load.i64 %p0\n"
                "  %v1: i64 = load.i64 %p1\n"
                "  %gt: bool = gt.i64 %v0, %v1\n"
                "  %lo: i64 = select.i64 %gt, %v1, %v0\n"
                "  %hi: i64 = select.i64 %gt, %v0, %v1\n"
                "  store.i64 %p0, %lo\n"
                "  store.i64 %p1, %hi\n"
                "  br loop(%ip1, %lim_v)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_arr_mut_oracle(
                cn, fn, "void",
                [
                    {"a": [4, 1], "n": 0},
                    {"a": [9], "n": 1},
                    {"a": [5, 2], "n": 2},
                    {"a": [4, 2, 5, 1, 3], "n": 5},
                    {"a": [-1, -5, 3, -2], "n": 4},
                ],
                lambda tc: (None, _bubble_pass(tc["a"], tc["n"])),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_partition_neg_copy",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_partition_neg_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Stably partition i64 array %src[0..%n) into %dst: first write all strictly negative elements (< 0) in original order, then all non-negative elements (>= 0) in original order, and return the count of negative elements (0:i64 if %n <= 0).",
            acceptance_desc="[3,-1,0,-4,2]->dst=[-1,-4,3,0,2], ret=2.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, p1(0:i64, 0:i64)\n"
                "ret0:\n"
                "  ret 0:i64\n"
                "p1(%i: i64, %w: i64):\n"
                "  %go1: bool = lt.i64 %i, %n\n"
                "  br %go1, p1_s, p2(0:i64, %w, %w)\n"
                "p1_s:\n"
                "  %os: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %os\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %neg: bool = lt.i64 %v, 0:i64\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br %neg, p1_w, p1(%i2, %w)\n"
                "p1_w:\n"
                "  %od: i64 = mul.i64 %w, 8:i64\n"
                "  %pd: ptr = ptradd.ptr %dst, %od\n"
                "  store.i64 %pd, %v\n"
                "  %w2: i64 = add.i64 %w, 1:i64\n"
                "  br p1(%i2, %w2)\n"
                "p2(%j: i64, %wp: i64, %ncnt: i64):\n"
                "  %go2: bool = lt.i64 %j, %n\n"
                "  br %go2, p2_s, done(%ncnt)\n"
                "p2_s:\n"
                "  %os2: i64 = mul.i64 %j, 8:i64\n"
                "  %ps2: ptr = ptradd.ptr %src, %os2\n"
                "  %v2: i64 = load.i64 %ps2\n"
                "  %ge0: bool = ge.i64 %v2, 0:i64\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br %ge0, p2_w, p2(%j2, %wp, %ncnt)\n"
                "p2_w:\n"
                "  %od2: i64 = mul.i64 %wp, 8:i64\n"
                "  %pd2: ptr = ptradd.ptr %dst, %od2\n"
                "  store.i64 %pd2, %v2\n"
                "  %wp2: i64 = add.i64 %wp, 1:i64\n"
                "  br p2(%j2, %wp2, %ncnt)\n"
                "done(%res: i64):\n"
                "  ret %res"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_ret", "i64",
                [
                    {"a": [1, -2], "n": 0, "dst_len": 2},
                    {"a": [1, -2], "n": -1, "dst_len": 2},
                    {"a": [-5], "n": 1, "dst_len": 1},
                    {"a": [3, -1, 0, -4, 2], "n": 5, "dst_len": 5},
                    {"a": [-2, -9, -1], "n": 3, "dst_len": 3},
                    {"a": [4, 0, 7], "n": 3, "dst_len": 3},
                ],
                lambda tc: _partition_neg(tc["a"], tc["n"]),
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_zip_min",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_zip_min",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute elementwise minimum dst[i] = min(a[i], b[i]) for %n signed i64 elements. Do nothing if %n <= 0.",
            acceptance_desc="[5,-2,8],[3,1,-9]->[3,-2,-9].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %lt: bool = lt.i64 %va, %vb\n"
                "  %mv: i64 = select.i64 %lt, %va, %vb\n"
                "  store.i64 %pd, %mv\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_a_b_n_void", "void",
                [
                    {"a": [1, 2], "b": [3, 4], "n": 0, "dst_len": 2},
                    {"a": [1, 2], "b": [3, 4], "n": -1, "dst_len": 2},
                    {"a": [7], "b": [-2], "n": 1, "dst_len": 1},
                    {"a": [5, -2, 8, 0], "b": [3, 1, -9, 0], "n": 4, "dst_len": 4},
                ],
                lambda tc: [] if tc["n"] <= 0 else [min(tc["a"][i], tc["b"][i]) for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_zip_select_pos",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_zip_select_pos",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="For each i in [0, %n), set dst[i] = a[i] if a[i] > 0 else b[i]. Do nothing if %n <= 0.",
            acceptance_desc="a=[4,0,-3,2], b=[9,8,7,6] -> [4,8,7,2].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %pos: bool = gt.i64 %va, 0:i64\n"
                "  %r: i64 = select.i64 %pos, %va, %vb\n"
                "  store.i64 %pd, %r\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_a_b_n_void", "void",
                [
                    {"a": [1], "b": [2], "n": 0, "dst_len": 1},
                    {"a": [1], "b": [2], "n": -1, "dst_len": 1},
                    {"a": [4, 0, -3, 2], "b": [9, 8, 7, 6], "n": 4, "dst_len": 4},
                    {"a": [-1, 1], "b": [-5, -6], "n": 2, "dst_len": 2},
                ],
                lambda tc: [] if tc["n"] <= 0 else [tc["a"][i] if tc["a"][i] > 0 else tc["b"][i] for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_running_min_copy",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_running_min_copy",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Write the running minimum dst[i] = min(src[0], ..., src[i]) for %n signed i64 elements (handles all-positive & all-negative inputs). Do nothing if %n <= 0.",
            acceptance_desc="[5,3,4,1,2]->[5,3,3,1,1]; [-2,-1,-9]->[-2,-2,-9].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, init\n"
                "init:\n"
                "  %v0: i64 = load.i64 %src\n"
                "  store.i64 %dst, %v0\n"
                "  br loop(1:i64, %v0)\n"
                "loop(%i: i64, %curmin: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %off\n"
                "  %pd: ptr = ptradd.ptr %dst, %off\n"
                "  %v: i64 = load.i64 %ps\n"
                "  %lt: bool = lt.i64 %v, %curmin\n"
                "  %m2: i64 = select.i64 %lt, %v, %curmin\n"
                "  store.i64 %pd, %m2\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2, %m2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_void", "void",
                [
                    {"a": [5, 3], "n": 0, "dst_len": 2},
                    {"a": [5, 3], "n": -1, "dst_len": 2},
                    {"a": [8], "n": 1, "dst_len": 1},
                    {"a": [5, 3, 4, 1, 2], "n": 5, "dst_len": 5},
                    {"a": [-2, -1, -9, -4], "n": 4, "dst_len": 4},
                ],
                lambda tc: [] if tc["n"] <= 0 else [min(tc["a"][: i + 1]) for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_copy_stride3_gather",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_copy_stride3_gather",
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Gather every 3rd i64 element: for i in [0, %n), copy dst[i] = src[3 * i] (src has at least 3 * %n elements). Do nothing if %n <= 0.",
            acceptance_desc="src=[10,1,2,20,3,4,30,5,6], n=3 -> dst=[10,20,30].",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %sidx: i64 = mul.i64 %i, 3:i64\n"
                "  %so: i64 = mul.i64 %sidx, 8:i64\n"
                "  %do: i64 = mul.i64 %i, 8:i64\n"
                "  %ps: ptr = ptradd.ptr %src, %so\n"
                "  %pd: ptr = ptradd.ptr %dst, %do\n"
                "  %v: i64 = load.i64 %ps\n"
                "  store.i64 %pd, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "dst_src_n_void", "void",
                [
                    {"a": [10, 1, 2], "n": 0, "dst_len": 1},
                    {"a": [10, 1, 2], "n": -1, "dst_len": 1},
                    {"a": [42, 1, 2], "n": 1, "dst_len": 1},
                    {"a": [10, 1, 2, 20, 3, 4, 30, 5, 6, -40, 7, 8], "n": 4, "dst_len": 4},
                ],
                lambda tc: [] if tc["n"] <= 0 else [tc["a"][3 * i] for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h4_arr_weighted_dot",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_arr_weighted_dot",
            params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="i64",
            effects=("pure", "no_alloc", "leaf"),
            contract="Return the index-weighted dot product sum_{i=0..%n-1} (i + 1) * a[i] * b[i] over two i64 arrays of length %n. Return 0:i64 if %n <= 0.",
            acceptance_desc="[2,3,4],[5,1,-2]-> 1*10 + 2*3 + 3*(-8) = -8.",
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
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %p: i64 = mul.i64 %va, %vb\n"
                "  %w: i64 = add.i64 %i, 1:i64\n"
                "  %wp: i64 = mul.i64 %w, %p\n"
                "  %acc2: i64 = add.i64 %acc, %wp\n"
                "  br loop(%w, %acc2)\n"
                "done:\n"
                "  ret %acc"
            ),
            oracle_factory=lambda cn, fn: make_i64_2buf_oracle(
                cn, fn, "a_b_n_ret", "i64",
                [
                    {"a": [5], "b": [5], "n": 0},
                    {"a": [5], "b": [5], "n": -1},
                    {"a": [3], "b": [4], "n": 1},
                    {"a": [2, 3, 4], "b": [5, 1, -2], "n": 3},
                    {"a": [-1, 2, -3, 4], "b": [2, 2, 2, 2], "n": 4},
                ],
                lambda tc: sum((i + 1) * tc["a"][i] * tc["b"][i] for i in range(max(0, tc["n"]))),
            ),
        ),
        V3TaskDef(
            task_id="h4_bytes_rot13_ascii_inplace",
            stratum="mem_ptr",
            category="implement",
            fn_name="h4_bytes_rot13_ascii_inplace",
            params=(("%p", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Apply ROT13 in place to lowercase ASCII letters 'a'..'z' (bytes 97..122) in the first %n bytes at %p using `load8.i64`/`store8.i64`; leave all other bytes unchanged. Do nothing if %n <= 0.",
            acceptance_desc="'abc-xyz123'->'nop-klm123'; 'AZ'->'AZ'; empty->no-op.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, loop(0:i64)\n"
                "loop(%i: i64):\n"
                "  %go: bool = lt.i64 %i, %n\n"
                "  br %go, step, done\n"
                "step:\n"
                "  %bp: ptr = ptradd.ptr %p, %i\n"
                "  %b: i64 = load8.i64 %bp\n"
                "  %ge_a: bool = ge.i64 %b, 97:i64\n"
                "  %le_z: bool = le.i64 %b, 122:i64\n"
                "  %is_lo: bool = and.bool %ge_a, %le_z\n"
                "  %rel: i64 = sub.i64 %b, 97:i64\n"
                "  %sh: i64 = add.i64 %rel, 13:i64\n"
                "  %wrap: bool = ge.i64 %sh, 26:i64\n"
                "  %shm: i64 = sub.i64 %sh, 26:i64\n"
                "  %mod: i64 = select.i64 %wrap, %shm, %sh\n"
                "  %rot: i64 = add.i64 %mod, 97:i64\n"
                "  %out: i64 = select.i64 %is_lo, %rot, %b\n"
                "  store8.i64 %bp, %out\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  br loop(%i2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_bytes_oracle(
                cn, fn, "inplace_bytes", "void",
                [
                    {"s": "abc", "n": 0},
                    {"s": "abc", "n": -1},
                    {"s": "a", "n": 1},
                    {"s": "amnz-AZ09`{", "n": 11},
                    {"s": "rigai_nano3", "n": 11},
                ],
                lambda tc: _rot13_lower(tc["s"], tc["n"]),
            ),
        ),
    ]


# ===========================================================================
# Stratum 4: float_simd (20 SEALED v4 tasks)
# ===========================================================================

def holdout_v4_float_simd_defs() -> list[V3TaskDef]:
    return [
        V3TaskDef(
            task_id="h4_f32_quadratic_bezier",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_quadratic_bezier",
            params=(("%p0", "f32"), ("%p1", "f32"), ("%p2", "f32"), ("%t", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Evaluate 1D quadratic Bezier curve B(%t) = (1 - %t)^2 * %p0 + 2 * (1 - %t) * %t * %p1 + %t^2 * %p2 in f32.",
            acceptance_desc="t=0->p0; t=1->p2; t=0.5->0.25*p0+0.5*p1+0.25*p2.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %u: f32 = sub.f32 1.0:f32, %t\n"
                "  %u2: f32 = mul.f32 %u, %u\n"
                "  %t2: f32 = mul.f32 %t, %t\n"
                "  %ut: f32 = mul.f32 %u, %t\n"
                "  %ut2: f32 = mul.f32 %ut, 2.0:f32\n"
                "  %a: f32 = mul.f32 %u2, %p0\n"
                "  %b: f32 = fma.f32 %ut2, %p1, %a\n"
                "  %r: f32 = fma.f32 %t2, %p2, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32", "f32"), "f32",
                [(0.0, 4.0, 2.0, 0.0), (0.0, 4.0, 2.0, 1.0), (0.0, 4.0, 2.0, 0.5), (-3.0, 5.0, 1.0, 0.25), (2.0, -4.0, 6.0, 0.75)],
                lambda p0, p1, p2, t: (1.0 - t) ** 2 * p0 + 2.0 * (1.0 - t) * t * p1 + t * t * p2,
            ),
        ),
        V3TaskDef(
            task_id="h4_f32_squareplus",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_squareplus",
            params=(("%x", "f32"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Compute the smooth squareplus activation `0.5 * (%x + sqrt.f32(%x * %x + 1.0))` in f32.",
            acceptance_desc="x=0->0.5; x=3->0.5*(3+sqrt(10)); x=-3->0.5*(-3+sqrt(10)).",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %sq1: f32 = fma.f32 %x, %x, 1.0:f32\n"
                "  %rt: f32 = sqrt.f32 %sq1\n"
                "  %s: f32 = add.f32 %x, %rt\n"
                "  %r: f32 = mul.f32 %s, 0.5:f32\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "f32",
                [(0.0,), (1.0,), (-1.0,), (3.0,), (-3.0,), (0.5,), (-4.5,)],
                lambda x: 0.5 * (x + math.sqrt(x * x + 1.0)),
            ),
        ),
        V3TaskDef(
            task_id="h4_f32_reciprocal_safe",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_reciprocal_safe",
            params=(("%x", "f32"), ("%eps", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return `1.0:f32 / %x` if `abs.f32(%x) > %eps`, otherwise return `0.0:f32`.",
            acceptance_desc="(2.0,0.01)->0.5; (-4.0,0.01)->-0.25; (0.005,0.01)->0.0; (0.01,0.01)->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %ax: f32 = abs.f32 %x\n"
                "  %ok: bool = gt.f32 %ax, %eps\n"
                "  br %ok, calc, ret0\n"
                "calc:\n"
                "  %r: f32 = div.f32 1.0:f32, %x\n"
                "  ret %r\n"
                "ret0:\n"
                "  ret 0.0:f32"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(2.0, 0.01), (-4.0, 0.01), (0.0, 0.01), (0.005, 0.01), (-0.005, 0.01), (0.01, 0.01), (0.25, 0.1)],
                lambda x, eps: (1.0 / x) if abs(x) > eps else 0.0,
            ),
        ),
        V3TaskDef(
            task_id="h4_f32_catmull_mid",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_catmull_mid",
            params=(("%p0", "f32"), ("%p1", "f32"), ("%p2", "f32"), ("%p3", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Compute the uniform Catmull-Rom cubic midpoint interpolation between %p1 and %p2: `0.5625 * (%p1 + %p2) - 0.0625 * (%p0 + %p3)` in f32.",
            acceptance_desc="(0,1,2,3)->1.5; (0,4,4,0)->4.5; (1,0,0,1)->-0.125.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %in_s: f32 = add.f32 %p1, %p2\n"
                "  %out_s: f32 = add.f32 %p0, %p3\n"
                "  %a: f32 = mul.f32 %in_s, 0.5625:f32\n"
                "  %b: f32 = mul.f32 %out_s, 0.0625:f32\n"
                "  %r: f32 = sub.f32 %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32", "f32"), "f32",
                [(0.0, 1.0, 2.0, 3.0), (0.0, 4.0, 4.0, 0.0), (1.0, 0.0, 0.0, 1.0), (-2.0, 3.0, -1.0, 5.0)],
                lambda p0, p1, p2, p3: 0.5625 * (p1 + p2) - 0.0625 * (p0 + p3),
            ),
        ),
        V3TaskDef(
            task_id="h4_f32_tri_area_heron",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_tri_area_heron",
            params=(("%a", "f32"), ("%b", "f32"), ("%c", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Compute the area of a triangle with positive side lengths (%a, %b, %c) using Heron's formula: s = 0.5*(a+b+c), area = sqrt.f32(max.f32(s*(s-a)*(s-b)*(s-c), 0.0:f32)).",
            acceptance_desc="(3,4,5)->6.0; (5,5,6)->12.0; (1,1,10)->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %ab: f32 = add.f32 %a, %b\n"
                "  %p: f32 = add.f32 %ab, %c\n"
                "  %s: f32 = mul.f32 %p, 0.5:f32\n"
                "  %da: f32 = sub.f32 %s, %a\n"
                "  %db: f32 = sub.f32 %s, %b\n"
                "  %dc: f32 = sub.f32 %s, %c\n"
                "  %t1: f32 = mul.f32 %s, %da\n"
                "  %t2: f32 = mul.f32 %db, %dc\n"
                "  %prod: f32 = mul.f32 %t1, %t2\n"
                "  %cl: f32 = max.f32 %prod, 0.0:f32\n"
                "  %r: f32 = sqrt.f32 %cl\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32", "f32"), "f32",
                [(3.0, 4.0, 5.0), (5.0, 5.0, 6.0), (7.0, 8.0, 9.0), (1.0, 1.0, 10.0), (2.0, 3.0, 5.0)],
                lambda a, b, c: math.sqrt(max(0.0, (0.5 * (a + b + c)) * (0.5 * (a + b + c) - a) * (0.5 * (a + b + c) - b) * (0.5 * (a + b + c) - c))),
            ),
        ),
        V3TaskDef(
            task_id="h4_f32_trunc_to_i64",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_trunc_to_i64",
            params=(("%x", "f32"),),
            ret="i64",
            effects=("pure", "leaf"),
            contract="Truncate finite f32 %x toward zero and convert to signed i64 (`fptosi.i64 %x`).",
            acceptance_desc="3.9->3; -3.9->-3; 0.5->0; -0.5->0; 12.0->12.",
            stub_body=default_stub_for("i64"),
            reference_body=(
                "entry:\n"
                "  %r: i64 = fptosi.i64 %x\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32",), "i64",
                [(0.0,), (0.9,), (-0.9,), (3.7,), (-3.7,), (12.0,), (-42.25,), (1000.99,)],
                lambda x: int(x),
            ),
        ),
        V3TaskDef(
            task_id="h4_f32_sign_mul",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32_sign_mul",
            params=(("%a", "f32"), ("%b", "f32")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return +%a if %b >= 0.0:f32, else -%a (implemented via `lt.f32 %b, 0.0:f32`, `sub.f32 0.0:f32, %a`, and `select.f32`).",
            acceptance_desc="(3.5, 2.0)->3.5; (3.5, 0.0)->3.5; (3.5, -0.1)->-3.5; (-2.0, -5.0)->2.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %neg: bool = lt.f32 %b, 0.0:f32\n"
                "  %na: f32 = sub.f32 0.0:f32, %a\n"
                "  %r: f32 = select.f32 %neg, %na, %a\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f32", "f32"), "f32",
                [(3.5, 2.0), (3.5, 0.0), (3.5, -0.1), (-2.0, -5.0), (-2.0, 4.0), (0.0, -3.0)],
                lambda a, b: -a if b < 0.0 else a,
            ),
        ),
        V3TaskDef(
            task_id="h4_f64_harmonic_mean2",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f64_harmonic_mean2",
            params=(("%a", "f64"), ("%b", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Return the harmonic mean `2.0 * %a * %b / (%a + %b)` of two positive f64 numbers (return 0.0:f64 if `%a + %b <= 0.0`).",
            acceptance_desc="(2,6)->3.0; (4,4)->4.0; (1,3)->1.5; (0,0)->0.0.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %s: f64 = add.f64 %a, %b\n"
                "  %bad: bool = le.f64 %s, 0.0:f64\n"
                "  br %bad, ret0, calc\n"
                "ret0:\n"
                "  ret 0.0:f64\n"
                "calc:\n"
                "  %p: f64 = mul.f64 %a, %b\n"
                "  %num: f64 = mul.f64 %p, 2.0:f64\n"
                "  %r: f64 = div.f64 %num, %s\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64"), "f64",
                [(0.25, 0.25), (0.5, 0.25), (2.0, 6.0), (4.0, 4.0), (1.0, 3.0), (10.0, 40.0), (0.0, 0.0), (-2.0, -2.0), (-1.0, 0.5), (0.5, -1.0), (4.0, -3.5)],
                lambda a, b: 0.0 if (a + b) <= 0.0 else (2.0 * a * b) / (a + b),
                tol=1e-7,
            ),
        ),
        V3TaskDef(
            task_id="h4_f64_horner3",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f64_horner3",
            params=(("%x", "f64"), ("%c3", "f64"), ("%c2", "f64"), ("%c1", "f64"), ("%c0", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Evaluate the cubic polynomial `((%c3 * %x + %c2) * %x + %c1) * %x + %c0` in f64 using three `fma.f64` instructions.",
            acceptance_desc="x=2, c=[1,-2,3,-4] -> 8 - 8 + 6 - 4 = 2.0.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %t1: f64 = fma.f64 %c3, %x, %c2\n"
                "  %t2: f64 = fma.f64 %t1, %x, %c1\n"
                "  %r: f64 = fma.f64 %t2, %x, %c0\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64", "f64", "f64", "f64"), "f64",
                [(2.0, 1.0, -2.0, 3.0, -4.0), (0.0, 5.0, 6.0, 7.0, 8.0), (-1.5, 2.0, 0.5, -1.0, 3.0)],
                lambda x, c3, c2, c1, c0: ((c3 * x + c2) * x + c1) * x + c0,
                tol=1e-7,
            ),
        ),
        V3TaskDef(
            task_id="h4_f64_rel_err",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f64_rel_err",
            params=(("%a", "f64"), ("%b", "f64"), ("%eps", "f64")),
            ret="f64",
            effects=("pure", "leaf"),
            contract="Return the guarded relative error `abs.f64(%a - %b) / max.f64(abs.f64(%b), %eps)` in f64.",
            acceptance_desc="(10.5,10.0,0.001)->0.05; (0.5,0.0,1.0)->0.5; (-5.0,-4.0,0.01)->0.25.",
            stub_body=default_stub_for("f64"),
            reference_body=(
                "entry:\n"
                "  %d: f64 = sub.f64 %a, %b\n"
                "  %ad: f64 = abs.f64 %d\n"
                "  %ab: f64 = abs.f64 %b\n"
                "  %den: f64 = max.f64 %ab, %eps\n"
                "  %r: f64 = div.f64 %ad, %den\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_scalar_float_oracle(
                cn, fn, ("f64", "f64", "f64"), "f64",
                [(10.5, 10.0, 0.001), (0.5, 0.0, 1.0), (-5.0, -4.0, 0.01), (3.0, 3.0, 0.001), (2.0, -2.0, 0.5)],
                lambda a, b, eps: abs(a - b) / max(abs(b), eps),
                tol=1e-7,
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_lerp_t",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_lerp_t",
            params=(("%a", "f32x4"), ("%b", "f32x4"), ("%t", "f32")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Linearly interpolate two `f32x4` vectors by scalar %t: `%a + (%b - %a) * splat.f32x4(%t)` using `sub.f32x4`, `splat.f32x4`, and `fma.f32x4`.",
            acceptance_desc="t=0->a; t=1->b; t=0.25->0.75a+0.25b.",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %d: f32x4 = sub.f32x4 %b, %a\n"
                "  %tv: f32x4 = splat.f32x4 %t\n"
                "  %r: f32x4 = fma.f32x4 %d, %tv, %a\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4", "f32"), "f32x4",
                [
                    ((1.0, 2.0, 3.0, 4.0), (5.0, 6.0, -1.0, 0.0), 0.25),
                    ((-2.0, 0.0, 4.0, 8.0), (2.0, 4.0, 0.0, -8.0), 0.75),
                ],
                lambda a, b, t: tuple(ai + (bi - ai) * t for ai, bi in zip(a, b)),
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_clamp_scalar",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_clamp_scalar",
            params=(("%v", "f32x4"), ("%lo", "f32"), ("%hi", "f32")),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Clamp every lane of `f32x4` %v into [%lo, %hi] using `splat.f32x4`, `max.f32x4`, and `min.f32x4`.",
            acceptance_desc="(-2, 0.5, 3, -0.5) clamped to [-1, 2] -> (-1, 0.5, 2, -0.5).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %lv: f32x4 = splat.f32x4 %lo\n"
                "  %hv: f32x4 = splat.f32x4 %hi\n"
                "  %t: f32x4 = max.f32x4 %v, %lv\n"
                "  %r: f32x4 = min.f32x4 %t, %hv\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32", "f32"), "f32x4",
                [
                    ((-2.0, 0.5, 3.0, -0.5), -1.0, 2.0),
                    ((10.0, -10.0, 0.0, 1.5), 0.0, 5.0),
                ],
                lambda v, lo, hi: tuple(min(hi, max(lo, x)) for x in v),
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_max_elem",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_max_elem",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the maximum across all 4 lanes max(x, y, z, w) of `f32x4` %v using `extract.f32` and `max.f32`.",
            acceptance_desc="(1,-5,9,2)->9; (-9,-3,-7,-4)->-3.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %x: f32 = extract.f32 %v, 0:i64\n"
                "  %y: f32 = extract.f32 %v, 1:i64\n"
                "  %z: f32 = extract.f32 %v, 2:i64\n"
                "  %w: f32 = extract.f32 %v, 3:i64\n"
                "  %m0: f32 = max.f32 %x, %y\n"
                "  %m1: f32 = max.f32 %z, %w\n"
                "  %r: f32 = max.f32 %m0, %m1\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((1.0, -5.0, 9.0, 2.0),), ((-9.0, -3.0, -7.0, -4.0),), ((7.0, 1.0, 2.0, 3.0),), ((1.0, 2.0, 3.0, 8.0),)],
                lambda v: max(v),
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_l1_norm4",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_l1_norm4",
            params=(("%v", "f32x4"),),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the 4D L1 norm |x| + |y| + |z| + |w| of `f32x4` %v using `abs.f32x4`, `splat.f32x4 1.0:f32`, and `dot4.f32`.",
            acceptance_desc="(-1,2,-3,4)->10.0; (0,0,0,0)->0.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %av: f32x4 = abs.f32x4 %v\n"
                "  %ones: f32x4 = splat.f32x4 1.0:f32\n"
                "  %r: f32 = dot4.f32 %av, %ones\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32",
                [((-1.0, 2.0, -3.0, 4.0),), ((0.0, 0.0, 0.0, 0.0),), ((-2.5, -1.5, -0.5, -3.5),)],
                lambda v: sum(abs(x) for x in v),
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_dot_masked3",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_dot_masked3",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the 3D dot product `a.x*b.x + a.y*b.y + a.z*b.z` of the first 3 lanes of `f32x4` %a and %b (ignoring lane 3 w) using `dot3.f32`.",
            acceptance_desc="(1,2,3,99) dot3 (4,5,6,-99) -> 32.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %r: f32 = dot3.f32 %a, %b\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32",
                [((1.0, 2.0, 3.0, 99.0), (4.0, 5.0, 6.0, -99.0)), ((-2.0, 0.5, 4.0, 7.0), (3.0, -4.0, 1.5, 8.0))],
                lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_swizzle_yxwz",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_swizzle_yxwz",
            params=(("%v", "f32x4"),),
            ret="f32x4",
            effects=("pure", "leaf"),
            contract="Swap lane pairs (0<->1) and (2<->3) of `f32x4` %v, returning `(v.y, v.x, v.w, v.z)` using `extract.f32` and `vec4.f32x4`.",
            acceptance_desc="(1,2,3,4)->(2,1,4,3).",
            stub_body=default_stub_for("f32x4"),
            reference_body=(
                "entry:\n"
                "  %x: f32 = extract.f32 %v, 0:i64\n"
                "  %y: f32 = extract.f32 %v, 1:i64\n"
                "  %z: f32 = extract.f32 %v, 2:i64\n"
                "  %w: f32 = extract.f32 %v, 3:i64\n"
                "  %r: f32x4 = vec4.f32x4 %y, %x, %w, %z\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4",), "f32x4",
                [((1.0, 2.0, 3.0, 4.0),), ((-5.5, 0.25, 9.0, -1.5),)],
                lambda v: (v[1], v[0], v[3], v[2]),
            ),
        ),
        V3TaskDef(
            task_id="h4_vec4_sqr_dist4",
            stratum="float_simd",
            category="implement",
            fn_name="h4_vec4_sqr_dist4",
            params=(("%a", "f32x4"), ("%b", "f32x4")),
            ret="f32",
            effects=("pure", "leaf"),
            contract="Return the squared 4D Euclidean distance `dot4.f32(%a - %b, %a - %b)` between `f32x4` %a and %b.",
            acceptance_desc="(1,2,3,4)&(2,4,0,8)-> 1+4+9+16=30.0.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %d: f32x4 = sub.f32x4 %a, %b\n"
                "  %r: f32 = dot4.f32 %d, %d\n"
                "  ret %r"
            ),
            oracle_factory=lambda cn, fn: make_f32x4_oracle(
                cn, fn, ("f32x4", "f32x4"), "f32",
                [((1.0, 2.0, 3.0, 4.0), (2.0, 4.0, 0.0, 8.0)), ((-1.0, 1.0, -1.0, 1.0), (-1.0, 1.0, -1.0, 1.0))],
                lambda a, b: sum((ai - bi) ** 2 for ai, bi in zip(a, b)),
            ),
        ),
        V3TaskDef(
            task_id="h4_f32x8_affine_inplace",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32x8_affine_inplace",
            params=(("%a", "ptr"), ("%n", "i64"), ("%alpha", "f32"), ("%beta", "f32")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Update %n contiguous f32 elements at %a in place: `a[i] = a[i] * %alpha + %beta` for ANY %n >= 0 (use `f32x8` AVX2 chunks for `i + 8 <= %n` plus scalar cleanup loop for remainder; no-op if %n <= 0).",
            acceptance_desc="Tested on n=0, -1, 1, 7, 8, 13 with sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, init\n"
                "init:\n"
                "  %av: f32x8 = splat.f32x8 %alpha\n"
                "  %bv: f32x8 = splat.f32x8 %beta\n"
                "  br vloop(0:i64)\n"
                "vloop(%i: i64):\n"
                "  %i8: i64 = add.i64 %i, 8:i64\n"
                "  %ok8: bool = le.i64 %i8, %n\n"
                "  br %ok8, vstep, sloop(%i)\n"
                "vstep:\n"
                "  %vo: i64 = mul.i64 %i, 4:i64\n"
                "  %vp: ptr = ptradd.ptr %a, %vo\n"
                "  %vx: f32x8 = loadu.f32x8 %vp\n"
                "  %vy: f32x8 = fma.f32x8 %vx, %av, %bv\n"
                "  storeu.f32x8 %vp, %vy\n"
                "  br vloop(%i8)\n"
                "sloop(%j: i64):\n"
                "  %go: bool = lt.i64 %j, %n\n"
                "  br %go, sstep, done\n"
                "sstep:\n"
                "  %so: i64 = mul.i64 %j, 4:i64\n"
                "  %sp: ptr = ptradd.ptr %a, %so\n"
                "  %sx: f32 = load.f32 %sp\n"
                "  %sy: f32 = fma.f32 %sx, %alpha, %beta\n"
                "  store.f32 %sp, %sy\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br sloop(%j2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "inplace_f32",
                [
                    {"a": [1.0, 2.0], "n": 0, "extra_f32": (2.0, 1.0)},
                    {"a": [1.0, 2.0], "n": -1, "extra_f32": (2.0, 1.0)},
                    {"a": [3.0], "n": 1, "extra_f32": (-2.0, 5.0)},
                    {"a": [float(i - 3) * 0.5 for i in range(13)], "n": 13, "extra_f32": (1.5, -0.75)},
                    {"a": [float(i + 1) * 0.25 for i in range(8)], "n": 8, "extra_f32": (-0.5, 2.0)},
                ],
                lambda tc: tc["a"] if tc["n"] <= 0 else [x * tc["extra_f32"][0] + tc["extra_f32"][1] for x in tc["a"][: tc["n"]]],
            ),
        ),
        V3TaskDef(
            task_id="h4_f32x8_mul_arrays",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32x8_mul_arrays",
            params=(("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
            ret="void",
            effects=("no_syscall", "no_alloc", "leaf"),
            contract="Compute elementwise product `dst[i] = a[i] * b[i]` for %n contiguous f32 elements (handling arbitrary %n >= 0 via `f32x8` chunks + scalar tail; no-op if %n <= 0).",
            acceptance_desc="Tested on n=0, -1, 1, 8, 11 with sentinel guards.",
            stub_body=default_stub_for("void"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, done, vloop(0:i64)\n"
                "vloop(%i: i64):\n"
                "  %i8: i64 = add.i64 %i, 8:i64\n"
                "  %ok8: bool = le.i64 %i8, %n\n"
                "  br %ok8, vstep, sloop(%i)\n"
                "vstep:\n"
                "  %vo: i64 = mul.i64 %i, 4:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %vo\n"
                "  %pb: ptr = ptradd.ptr %b, %vo\n"
                "  %pd: ptr = ptradd.ptr %dst, %vo\n"
                "  %va: f32x8 = loadu.f32x8 %pa\n"
                "  %vb: f32x8 = loadu.f32x8 %pb\n"
                "  %vp: f32x8 = mul.f32x8 %va, %vb\n"
                "  storeu.f32x8 %pd, %vp\n"
                "  br vloop(%i8)\n"
                "sloop(%j: i64):\n"
                "  %go: bool = lt.i64 %j, %n\n"
                "  br %go, sstep, done\n"
                "sstep:\n"
                "  %so: i64 = mul.i64 %j, 4:i64\n"
                "  %spa: ptr = ptradd.ptr %a, %so\n"
                "  %spb: ptr = ptradd.ptr %b, %so\n"
                "  %spd: ptr = ptradd.ptr %dst, %so\n"
                "  %sa: f32 = load.f32 %spa\n"
                "  %sb: f32 = load.f32 %spb\n"
                "  %sp: f32 = mul.f32 %sa, %sb\n"
                "  store.f32 %spd, %sp\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br sloop(%j2)\n"
                "done:\n"
                "  ret"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "dst_a_b_n",
                [
                    {"a": [1.0, 2.0], "b": [3.0, 4.0], "n": 0},
                    {"a": [1.0, 2.0], "b": [3.0, 4.0], "n": -1},
                    {"a": [2.5], "b": [-4.0], "n": 1},
                    {"a": [float(i - 4) * 0.5 for i in range(11)], "b": [float(10 - i) * 0.25 for i in range(11)], "n": 11},
                    {"a": [float(i + 1) for i in range(8)], "b": [0.5] * 8, "n": 8},
                ],
                lambda tc: [-777.25] * len(tc["a"]) if tc["n"] <= 0 else [tc["a"][i] * tc["b"][i] for i in range(tc["n"])],
            ),
        ),
        V3TaskDef(
            task_id="h4_f32x8_l2_sq_reduce",
            stratum="float_simd",
            category="implement",
            fn_name="h4_f32x8_l2_sq_reduce",
            params=(("%a", "ptr"), ("%n", "i64")),
            ret="f32",
            effects=("no_syscall", "leaf"),
            contract="Return the sum of squares sum_{i=0..%n-1} a[i]^2 for %n contiguous f32 elements (arbitrary %n >= 0; return 0.0:f32 if %n <= 0; may use `f32x8` + scalar tail).",
            acceptance_desc="Tested on n=0, -1, 1, 5, 8, 13 with flanking poison sentinels.",
            stub_body=default_stub_for("f32"),
            reference_body=(
                "entry:\n"
                "  %le0: bool = le.i64 %n, 0:i64\n"
                "  br %le0, ret0, init\n"
                "ret0:\n"
                "  ret 0.0:f32\n"
                "init:\n"
                "  %z8: f32x8 = splat.f32x8 0.0:f32\n"
                "  br vloop(0:i64, %z8)\n"
                "vloop(%i: i64, %acc: f32x8):\n"
                "  %i8: i64 = add.i64 %i, 8:i64\n"
                "  %ok8: bool = le.i64 %i8, %n\n"
                "  br %ok8, vstep, hsum(%i, %acc)\n"
                "vstep:\n"
                "  %vo: i64 = mul.i64 %i, 4:i64\n"
                "  %vp: ptr = ptradd.ptr %a, %vo\n"
                "  %vx: f32x8 = loadu.f32x8 %vp\n"
                "  %acc2: f32x8 = fma.f32x8 %vx, %vx, %acc\n"
                "  br vloop(%i8, %acc2)\n"
                "hsum(%rem_i: i64, %fv: f32x8):\n"
                "  %tmp: ptr = alloca 32:i64\n"
                "  store.f32x8 %tmp, %fv\n"
                "  br red(0:i64, 0.0:f32, %tmp, %rem_i)\n"
                "red(%k: i64, %s: f32, %tp: ptr, %ri: i64):\n"
                "  %rgo: bool = lt.i64 %k, 8:i64\n"
                "  br %rgo, rstep, tail(%ri, %s)\n"
                "rstep:\n"
                "  %ko: i64 = mul.i64 %k, 4:i64\n"
                "  %kp: ptr = ptradd.ptr %tp, %ko\n"
                "  %kv: f32 = load.f32 %kp\n"
                "  %s2: f32 = add.f32 %s, %kv\n"
                "  %k2: i64 = add.i64 %k, 1:i64\n"
                "  br red(%k2, %s2, %tp, %ri)\n"
                "tail(%j: i64, %ts: f32):\n"
                "  %tgo: bool = lt.i64 %j, %n\n"
                "  br %tgo, tstep, done(%ts)\n"
                "tstep:\n"
                "  %jo: i64 = mul.i64 %j, 4:i64\n"
                "  %jp: ptr = ptradd.ptr %a, %jo\n"
                "  %jv: f32 = load.f32 %jp\n"
                "  %ts2: f32 = fma.f32 %jv, %jv, %ts\n"
                "  %j2: i64 = add.i64 %j, 1:i64\n"
                "  br tail(%j2, %ts2)\n"
                "done(%res: f32):\n"
                "  ret %res"
            ),
            oracle_factory=lambda cn, fn: make_f32_buf_oracle(
                cn, fn, "reduce_f32",
                [
                    {"a": [5.0], "n": 0},
                    {"a": [5.0], "n": -1},
                    {"a": [-3.0], "n": 1},
                    {"a": [1.0, -2.0, 3.0, -4.0, 0.5], "n": 5},
                    {"a": [float(i - 3) * 0.5 for i in range(8)], "n": 8},
                    {"a": [float(i - 5) * 0.25 for i in range(13)], "n": 13},
                ],
                lambda tc: 0.0 if tc["n"] <= 0 else sum(x * x for x in tc["a"][: tc["n"]]),
            ),
        ),
    ]
