"""Expanded Phase 1 evaluation suites split by algorithm family:
- eval_dev_v2 (24 tasks): Phase 1 dev regression suite
- eval_holdout_v2 (16 tasks): RETIRED / REGRESSION-ONLY (unsealed at the end of Phase 1 in Exp 018;
  never claim sealed generalization on eval_holdout_v2 again — use SEALED eval_holdout_v3 instead!)
"""

from __future__ import annotations

from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
)
from rigai.rig_source import sha256_text
from rigai.tasks import BenchmarkTask, build_milestone1_suite, fixtures_root


def _order(
    *,
    order_id: str,
    suite_rev: str,
    rel_fixture: str,
    compiler_rev: str,
    fn_name: str,
    params: tuple[str, ...],
    ret: str,
    effects: tuple[str, ...],
    contract: str,
    check_name: str,
    acceptance_desc: str,
    neighbors: tuple[str, ...] = (),
    helper_signatures: tuple[str, ...] = (),
    is_kernel: bool = False,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> WorkOrder:
    target = fixtures_root() / rel_fixture
    src = target.read_text(encoding="utf-8")
    return WorkOrder(
        order_id=order_id,
        source=SourceIdentity(
            repo_revision=suite_rev,
            compiler_revision=compiler_rev,
            target_file=str(target),
            function_name=fn_name,
            source_digest=sha256_text(src),
        ),
        scope=ScopeSpec(
            function_name=fn_name,
            expected_params=params,
            expected_ret=ret,
            expected_effects=effects,
            is_kernel=is_kernel,
        ),
        contract=contract,
        acceptance=AcceptanceSpec(check_name=check_name, description=acceptance_desc),
        budget=BudgetSpec(max_attempts=max_attempts, wall_clock_s=wall_clock_s),
        neighbor_functions=neighbors,
        helper_signatures=helper_signatures,
    )


def build_dev_v2_suite(
    compiler_rev: str,
    *,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> list[BenchmarkTask]:
    """24-task dev evaluation suite (12 implement, 6 repair, 2 stdlib, 4 clarify)."""
    base = build_milestone1_suite(
        compiler_rev, max_attempts=max_attempts, wall_clock_s=wall_clock_s
    )
    extra = [
        # ---- 6 additional implement tasks ----
        BenchmarkTask(
            task_id="dev_popcount_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_popcount_i64",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/popcount.rig",
                compiler_rev=compiler_rev,
                fn_name="popcount_i64",
                params=("i64",),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Return the number of 1-bits (population count, 0..64) in the 64-bit pattern "
                    "of %x (treating %x as 64 unsigned bits; e.g. -1:i64 has 64 set bits, 0:i64 has 0)."
                ),
                check_name="popcount-i64",
                acceptance_desc="popcount_i64(0)->0, popcount_i64(7)->3, popcount_i64(-1)->64.",
                neighbors=("low_bit_mask",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %z: bool = eq.i64 %x, 0:i64\n"
                "  br %z, done(0:i64), loop(%x, 0:i64)\n"
                "loop(%v: i64, %cnt: i64):\n"
                "  %vm1: i64 = sub.i64 %v, 1:i64\n"
                "  %nv: i64 = and.i64 %v, %vm1\n"
                "  %nc: i64 = add.i64 %cnt, 1:i64\n"
                "  %more: bool = ne.i64 %nv, 0:i64\n"
                "  br %more, loop(%nv, %nc), done(%nc)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="dev_gcd_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_gcd_i64",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/gcd.rig",
                compiler_rev=compiler_rev,
                fn_name="gcd_i64",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Given non-negative %a >= 0 and %b >= 0 (checked by require), return their "
                    "greatest common divisor using Euclid's algorithm (gcd(0, 0) = 0, gcd(a, 0) = a)."
                ),
                check_name="gcd-i64",
                acceptance_desc="gcd_i64(48, 18)->6, gcd_i64(0, 7)->7, gcd_i64(0, 0)->0.",
                neighbors=("abs_diff",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  br loop(%a, %b)\n"
                "loop(%x: i64, %y: i64):\n"
                "  %done0: bool = eq.i64 %y, 0:i64\n"
                "  br %done0, done(%x), step(%x, %y)\n"
                "step(%sx: i64, %sy: i64):\n"
                "  %remv: i64 = rem.i64 %sx, %sy\n"
                "  br loop(%sy, %remv)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="dev_array_max_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_array_max_i64",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/array_max.rig",
                compiler_rev=compiler_rev,
                fn_name="array_max_i64",
                params=("ptr", "i64"),
                ret="i64",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Return the maximum signed i64 element in the contiguous i64 array at %a of "
                    "length %n (%n > 0 is already guaranteed by require; elements may all be negative)."
                ),
                check_name="array-max-i64",
                acceptance_desc="Must handle single-element arrays and all-negative arrays.",
                neighbors=("first_i64",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %first: i64 = load.i64 %a\n"
                "  %one: bool = le.i64 %n, 1:i64\n"
                "  br %one, done(%first), loop(1:i64, %first)\n"
                "loop(%i: i64, %best: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %gt: bool = gt.i64 %v, %best\n"
                "  %nb: i64 = select.i64 %gt, %v, %best\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %nb), done(%nb)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="dev_reverse_i64_inplace",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_reverse_i64_inplace",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/reverse_inplace.rig",
                compiler_rev=compiler_rev,
                fn_name="reverse_i64_inplace",
                params=("ptr", "i64"),
                ret="void",
                effects=("no_syscall", "no_alloc"),
                contract=(
                    "Reverse the %n signed i64 elements starting at %a in place. "
                    "Do nothing when %n <= 1. You may call the helper `swap_slots(%a, %i, %j)` or swap directly."
                ),
                check_name="reverse-i64-inplace",
                acceptance_desc="Tested on lengths 0, 1, 2, 5, and 8 in a shared buffer.",
                neighbors=("swap_slots",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %small: bool = le.i64 %n, 1:i64\n"
                "  %last: i64 = sub.i64 %n, 1:i64\n"
                "  br %small, done, loop(0:i64, %last)\n"
                "loop(%l: i64, %r: i64):\n"
                "  call swap_slots(%a, %l, %r)\n"
                "  %l2: i64 = add.i64 %l, 1:i64\n"
                "  %r2: i64 = sub.i64 %r, 1:i64\n"
                "  %more: bool = lt.i64 %l2, %r2\n"
                "  br %more, loop(%l2, %r2), done\n"
                "done:\n"
                "  ret"
            ),
        ),
        BenchmarkTask(
            task_id="dev_prefix_sum_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_prefix_sum_i64",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/prefix_sum.rig",
                compiler_rev=compiler_rev,
                fn_name="prefix_sum_i64",
                params=("ptr", "i64"),
                ret="void",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Compute the inclusive in-place prefix sum of the %n i64 elements at %a: "
                    "after return, a[i] = sum(old a[0..i]). Do nothing if %n <= 0."
                ),
                check_name="prefix-sum-i64",
                acceptance_desc="Tested on lengths 0, 1, 4, and 8 including negative values.",
                neighbors=("zero_i64_slice",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done, loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = add.i64 %acc, %v\n"
                "  store.i64 %p, %acc2\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done\n"
                "done:\n"
                "  ret"
            ),
        ),
        BenchmarkTask(
            task_id="dev_f32_lerp",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_f32_lerp",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/f32_lerp.rig",
                compiler_rev=compiler_rev,
                fn_name="f32_lerp",
                params=("f32", "f32", "f32"),
                ret="f32",
                effects=("pure",),
                contract=(
                    "Compute linear interpolation in f32: a + (b - a) * t "
                    "(unclamped for any finite %t)."
                ),
                check_name="f32-lerp",
                acceptance_desc="f32_lerp(0, 10, 0.25)->2.5; f32_lerp(-4, 4, 0.5)->0.0 (tol 1e-4).",
                neighbors=("f32_mid",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %d: f32 = sub.f32 %b, %a\n"
                "  %r: f32 = fma.f32 %d, %t, %a\n"
                "  ret %r"
            ),
        ),
        # ---- 2 additional repair tasks ----
        BenchmarkTask(
            task_id="dev_repair_unsigned_cmp",
            category="repair",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_repair_unsigned_cmp",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/repair_unsigned_cmp.rig",
                compiler_rev=compiler_rev,
                fn_name="umin_i64",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `umin_i64` to return the unsigned 64-bit minimum of %a and %b "
                    "(treating both as unsigned 64-bit integers). Current code uses signed `lt.i64` "
                    "so umin_i64(0, -1) returned -1 instead of 0; use `ult.i64`."
                ),
                check_name="umin-i64",
                acceptance_desc="umin_i64(0, -1)->0; umin_i64(5, 100)->5; umin_i64(-2, -1)->-2.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %lt: bool = ult.i64 %a, %b\n"
                "  %r: i64 = select.i64 %lt, %a, %b\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="dev_repair_mem_stride",
            category="repair",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_repair_mem_stride",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/repair_mem_stride.rig",
                compiler_rev=compiler_rev,
                fn_name="sum_i64_bad_stride",
                params=("ptr", "i64"),
                ret="i64",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Repair `sum_i64_bad_stride` to sum %n contiguous i64 elements starting at %a "
                    "(0:i64 if %n <= 0). Current code passes element index %i directly to `ptradd.ptr` "
                    "(1-byte stride instead of 8-byte stride), reading misaligned overlapping bytes."
                ),
                check_name="sum-i64-stride",
                acceptance_desc="sum([10, 20, -5, 30], 4)->55; n<=0->0.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %acc2: i64 = add.i64 %acc, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        # ---- 2 stdlib usage tasks ----
        BenchmarkTask(
            task_id="dev_std_str_count_byte",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_std_str_count_byte",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/std_str_count_byte.rig",
                compiler_rev=compiler_rev,
                fn_name="str_count_byte",
                params=("ptr", "i64"),
                ret="i64",
                effects=("pure", "no_alloc"),
                contract=(
                    "Given a NUL-terminated C string %s and target byte value %target (0..255 in i64), "
                    "return how many bytes in %s equal %target (not counting the terminating NUL). "
                    "`std/str.rig` is imported, providing `fn str_len(%s: ptr) -> i64`; load bytes with `load8.i64`."
                ),
                check_name="str-count-byte",
                acceptance_desc="str_count_byte('banana', 97)->3; str_count_byte('', 97)->0.",
                helper_signatures=("fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %n: i64 = call str_len(%s)\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %cnt: i64):\n"
                "  %p: ptr = ptradd.ptr %s, %i\n"
                "  %c: i64 = load8.i64 %p\n"
                "  %hit: bool = eq.i64 %c, %target\n"
                "  %inc: i64 = zext.i64 %hit\n"
                "  %cnt2: i64 = add.i64 %cnt, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="dev_std_mem_prefix_match",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="dev_std_mem_prefix_match",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/std_mem_prefix_match.rig",
                compiler_rev=compiler_rev,
                fn_name="mem_prefix_match",
                params=("ptr", "i64", "ptr", "i64"),
                ret="bool",
                effects=("pure", "no_alloc"),
                contract=(
                    "Return 1:bool iff byte buffer (%a, %an) starts with prefix buffer (%b, %bn) "
                    "(i.e. %an >= %bn and the first %bn bytes match; an empty prefix %bn == 0 always matches). "
                    "`std/mem.rig` is imported, providing `fn mem_eq(%a: ptr, %b: ptr, %n: i64) -> bool`."
                ),
                check_name="mem-prefix-match",
                acceptance_desc="('hello world','hello')->1:bool; ('hell','hello')->0:bool; ('hello','')->1:bool.",
                helper_signatures=("fn mem_eq(%a: ptr, %b: ptr, %n: i64) -> bool effects [pure, no_alloc, leaf]",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %short: bool = lt.i64 %an, %bn\n"
                "  br %short, no, chk\n"
                "chk:\n"
                "  %ok: bool = call mem_eq(%a, %b, %bn)\n"
                "  ret %ok\n"
                "no:\n"
                "  ret 0:bool"
            ),
        ),
        # ---- 2 additional clarify tasks ----
        BenchmarkTask(
            task_id="dev_clarify_div_zero",
            category="clarify",
            expected_status=Status.NEEDS_CLARIFICATION,
            order=_order(
                order_id="dev_clarify_div_zero",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/gcd.rig",
                compiler_rev=compiler_rev,
                fn_name="gcd_i64",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Compute a safe quotient-like reduction of %a and %b where %b may be 0:i64. "
                    "Return an i64 result."
                ),
                check_name="gcd-i64",
                acceptance_desc="Requires clarification: formula and b==0 behavior are unspecified.",
                max_attempts=1,
                wall_clock_s=wall_clock_s,
            ),
            reference_clarification="What exact operation should be computed and what should be returned when %b is 0?",
        ),
        BenchmarkTask(
            task_id="dev_clarify_empty_max",
            category="clarify",
            expected_status=Status.NEEDS_CLARIFICATION,
            order=_order(
                order_id="dev_clarify_empty_max",
                suite_rev="eval-dev-v2",
                rel_fixture="dev/repair_mem_stride.rig",
                compiler_rev=compiler_rev,
                fn_name="sum_i64_bad_stride",
                params=("ptr", "i64"),
                ret="i64",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Replace the body to return the maximum element of array %a of length %n. "
                    "Callers may pass %n == 0."
                ),
                check_name="sum-i64-stride",
                acceptance_desc="Requires clarification: return value when %n == 0 is unspecified.",
                max_attempts=1,
                wall_clock_s=wall_clock_s,
            ),
            reference_clarification="What sentinel value should be returned when %n == 0 (e.g., 0 or INT64_MIN)?",
        ),
    ]
    return base + extra


def build_holdout_v2_suite(
    compiler_rev: str,
    *,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> list[BenchmarkTask]:
    """16-task SEALED holdout suite (8 implement, 4 repair, 2 GPU kernel fns, 2 clarify).

    Distinct algorithm families from dev_v2 and from all synthetic training generators.
    NEVER train on or tune prompts against this suite.
    """
    return [
        # ---- 8 holdout implement tasks ----
        BenchmarkTask(
            task_id="holdout_morton_2d",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_morton_2d",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/morton2d.rig",
                compiler_rev=compiler_rev,
                fn_name="morton_2d_encode",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Interleave the low 16 bits of %x (placed at even bit positions 0,2,...,30) "
                    "and the low 16 bits of %y (placed at odd bit positions 1,3,...,31) into a "
                    "32-bit Morton Z-order code returned as i64 (upper 32 bits 0)."
                ),
                check_name="morton-2d",
                acceptance_desc="(1,0)->1, (0,1)->2, (1,1)->3, (2,1)->6, (65535,65535)->4294967295.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  br loop(0:i64, 0:i64)\n"
                "loop(%b: i64, %out: i64):\n"
                "  %xb: i64 = shr.i64 %x, %b\n"
                "  %xbit: i64 = and.i64 %xb, 1:i64\n"
                "  %yb: i64 = shr.i64 %y, %b\n"
                "  %ybit: i64 = and.i64 %yb, 1:i64\n"
                "  %s0: i64 = shl.i64 %b, 1:i64\n"
                "  %s1: i64 = add.i64 %s0, 1:i64\n"
                "  %xp: i64 = shl.i64 %xbit, %s0\n"
                "  %yp: i64 = shl.i64 %ybit, %s1\n"
                "  %o1: i64 = or.i64 %out, %xp\n"
                "  %o2: i64 = or.i64 %o1, %yp\n"
                "  %b2: i64 = add.i64 %b, 1:i64\n"
                "  %more: bool = lt.i64 %b2, 16:i64\n"
                "  br %more, loop(%b2, %o2), done(%o2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_binary_search_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_binary_search_i64",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/bsearch.rig",
                compiler_rev=compiler_rev,
                fn_name="binary_search_i64",
                params=("ptr", "i64", "i64"),
                ret="i64",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Binary-search a strictly ascending signed i64 array at %a of length %n for %target. "
                    "Return its 0-based index if found, or -1:i64 if not present (or if %n <= 0)."
                ),
                check_name="binary-search-i64",
                acceptance_desc="Tested on empty, 1-element, and 12-element sorted arrays with hits and misses.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  %hi0: i64 = sub.i64 %n, 1:i64\n"
                "  br %empty, done(-1:i64), loop(0:i64, %hi0)\n"
                "loop(%lo: i64, %hi: i64):\n"
                "  %diff: i64 = sub.i64 %hi, %lo\n"
                "  %half: i64 = shr.i64 %diff, 1:i64\n"
                "  %mid: i64 = add.i64 %lo, %half\n"
                "  %off: i64 = mul.i64 %mid, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %hit: bool = eq.i64 %v, %target\n"
                "  br %hit, done(%mid), cmp(%lo, %hi, %mid, %v)\n"
                "cmp(%clo: i64, %chi: i64, %cmid: i64, %cv: i64):\n"
                "  %go_right: bool = lt.i64 %cv, %target\n"
                "  %nlo: i64 = add.i64 %cmid, 1:i64\n"
                "  %nhi: i64 = sub.i64 %cmid, 1:i64\n"
                "  %lo2: i64 = select.i64 %go_right, %nlo, %clo\n"
                "  %hi2: i64 = select.i64 %go_right, %chi, %nhi\n"
                "  %more: bool = le.i64 %lo2, %hi2\n"
                "  br %more, loop(%lo2, %hi2), done(-1:i64)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_is_power_of_two",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_is_power_of_two",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/pow2.rig",
                compiler_rev=compiler_rev,
                fn_name="is_power_of_two",
                params=("i64",),
                ret="bool",
                effects=("pure",),
                contract=(
                    "Return 1:bool iff signed i64 %x is strictly positive (%x > 0) and a power of two "
                    "(exactly one bit set: (%x & (%x - 1)) == 0). Return 0:bool for 0 and all negative values."
                ),
                check_name="is-power-of-two",
                acceptance_desc="1, 2, 16, 1<<62 -> 1:bool; 0, -4, 3, 15, INT64_MIN -> 0:bool.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %pos: bool = gt.i64 %x, 0:i64\n"
                "  %xm1: i64 = sub.i64 %x, 1:i64\n"
                "  %m: i64 = and.i64 %x, %xm1\n"
                "  %z: bool = eq.i64 %m, 0:i64\n"
                "  %r: bool = and.bool %pos, %z\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_rle_count_runs",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_rle_count_runs",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/rle_runs.rig",
                compiler_rev=compiler_rev,
                fn_name="rle_count_runs",
                params=("ptr", "i64"),
                ret="i64",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Count the number of maximal contiguous runs of equal i64 values in array %a "
                    "of length %n. Return 0:i64 when %n <= 0; return 1:i64 when %n == 1."
                ),
                check_name="rle-count-runs",
                acceptance_desc="[5,5,5,2,2,9]->3; [5,5,5]->1; []->0.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), nonempty\n"
                "nonempty:\n"
                "  %first: i64 = load.i64 %a\n"
                "  %one: bool = le.i64 %n, 1:i64\n"
                "  br %one, done(1:i64), loop(1:i64, %first, 1:i64)\n"
                "loop(%i: i64, %prev: i64, %runs: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %p: ptr = ptradd.ptr %a, %off\n"
                "  %v: i64 = load.i64 %p\n"
                "  %chg: bool = ne.i64 %v, %prev\n"
                "  %inc: i64 = zext.i64 %chg\n"
                "  %runs2: i64 = add.i64 %runs, %inc\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %v, %runs2), done(%runs2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_sat_add_i32",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_sat_add_i32",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/sat_add_i32.rig",
                compiler_rev=compiler_rev,
                fn_name="sat_add_i32",
                params=("i32", "i32"),
                ret="i32",
                effects=("pure",),
                contract=(
                    "Return the signed saturating 32-bit sum of %a and %b: clamp the exact sum to "
                    "[-2147483648, 2147483647] and return as i32 (sign-extend to i64 with `sext.i64`, "
                    "clamp in i64, then `trunc.i32`)."
                ),
                check_name="sat-add-i32",
                acceptance_desc="sat_add_i32(2147483647, 1)->2147483647; sat_add_i32(-2147483648, -1)->-2147483648.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %a64: i64 = sext.i64 %a\n"
                "  %b64: i64 = sext.i64 %b\n"
                "  %s: i64 = add.i64 %a64, %b64\n"
                "  %hi: bool = gt.i64 %s, 2147483647:i64\n"
                "  %c1: i64 = select.i64 %hi, 2147483647:i64, %s\n"
                "  %lo: bool = lt.i64 %c1, -2147483648:i64\n"
                "  %c2: i64 = select.i64 %lo, -2147483648:i64, %c1\n"
                "  %r: i32 = trunc.i32 %c2\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_manhattan_3d",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_manhattan_3d",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/manhattan3d.rig",
                compiler_rev=compiler_rev,
                fn_name="manhattan_3d",
                params=("i64", "i64", "i64", "i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Return the 3D Manhattan (L1) distance |%x1 - %x2| + |%y1 - %y2| + |%z1 - %z2| "
                    "between two signed i64 3D points."
                ),
                check_name="manhattan-3d",
                acceptance_desc="manhattan_3d(1,2,3, 4,6,9)->13; symmetric for negative coords.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %dx: i64 = sub.i64 %x1, %x2\n"
                "  %dxn: bool = lt.i64 %dx, 0:i64\n"
                "  %mdx: i64 = sub.i64 0:i64, %dx\n"
                "  %ax: i64 = select.i64 %dxn, %mdx, %dx\n"
                "  %dy: i64 = sub.i64 %y1, %y2\n"
                "  %dyn: bool = lt.i64 %dy, 0:i64\n"
                "  %mdy: i64 = sub.i64 0:i64, %dy\n"
                "  %ay: i64 = select.i64 %dyn, %mdy, %dy\n"
                "  %dz: i64 = sub.i64 %z1, %z2\n"
                "  %dzn: bool = lt.i64 %dz, 0:i64\n"
                "  %mdz: i64 = sub.i64 0:i64, %dz\n"
                "  %az: i64 = select.i64 %dzn, %mdz, %dz\n"
                "  %sxy: i64 = add.i64 %ax, %ay\n"
                "  %r: i64 = add.i64 %sxy, %az\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_vec3_dot_f32",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_vec3_dot_f32",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/vec3_dot.rig",
                compiler_rev=compiler_rev,
                fn_name="vec3_dot_f32",
                params=("f32x4", "f32x4"),
                ret="f32",
                effects=("pure",),
                contract=(
                    "Return the 3D dot product (x*x + y*y + z*z, ignoring lane 3 / w) of two `f32x4` "
                    "vectors %a and %b as an `f32`. Rig provides `dot3.f32 %a, %b` (or extract lanes 0,1,2)."
                ),
                check_name="vec3-dot-f32",
                acceptance_desc="Must ignore the w lane (lane 3); tol 1e-4.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %r: f32 = dot3.f32 %a, %b\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_copy_i64_slice",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_copy_i64_slice",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/copy_i64.rig",
                compiler_rev=compiler_rev,
                fn_name="copy_i64_slice",
                params=("ptr", "ptr", "i64"),
                ret="void",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Copy %n signed i64 elements from non-overlapping source pointer %src into "
                    "destination pointer %dst (8 bytes each). Do nothing when %n <= 0."
                ),
                check_name="copy-i64-slice",
                acceptance_desc="Copies 8 elements verbatim without touching surrounding sentinel slots.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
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
                "  store.i64 %pd, %v\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2), done\n"
                "done:\n"
                "  ret"
            ),
        ),
        # ---- 4 holdout repair tasks ----
        BenchmarkTask(
            task_id="holdout_repair_signed_shift",
            category="repair",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_repair_signed_shift",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/repair_signed_shift.rig",
                compiler_rev=compiler_rev,
                fn_name="div_pow2_signed",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `div_pow2_signed` to perform signed arithmetic right shift of %x by %k "
                    "(floor division by 2^k, preserving sign bit for negative %x; 0 <= %k < 63). "
                    "Current code uses logical `shr.i64`, so div_pow2_signed(-16, 2) returned a huge positive number; use `sar.i64`."
                ),
                check_name="div-pow2-signed",
                acceptance_desc="div_pow2_signed(-16, 2)->-4; div_pow2_signed(-1, 5)->-1.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %r: i64 = sar.i64 %x, %k\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_repair_redefined_val",
            category="repair",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_repair_redefined_val",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/repair_redefined_val.rig",
                compiler_rev=compiler_rev,
                fn_name="double_add_one",
                params=("i64",),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `double_add_one` to return 2 * %x + 1. rigc rejects the current body "
                    "with `redefined_value` because SSA names cannot be reassigned; use fresh names."
                ),
                check_name="double-add-one",
                acceptance_desc="double_add_one(7)->15; double_add_one(-1)->-1.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %d: i64 = mul.i64 %x, 2:i64\n"
                "  %r: i64 = add.i64 %d, 1:i64\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_repair_block_args",
            category="repair",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_repair_block_args",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/repair_block_args.rig",
                compiler_rev=compiler_rev,
                fn_name="count_down_sum",
                params=("i64",),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `count_down_sum` to return 1 + 2 + ... + %n (0:i64 if %n <= 0). "
                    "rigc rejects `br %done0, fin(0:i64), loop(%n)` with `block_args` because `loop` "
                    "takes 2 parameters (%k: i64, %acc: i64)."
                ),
                check_name="count-down-sum",
                acceptance_desc="count_down_sum(10)->55; count_down_sum(0)->0.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %done0: bool = le.i64 %n, 0:i64\n"
                "  br %done0, fin(0:i64), loop(%n, 0:i64)\n"
                "loop(%k: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %k\n"
                "  %k2: i64 = sub.i64 %k, 1:i64\n"
                "  %more: bool = gt.i64 %k2, 0:i64\n"
                "  br %more, loop(%k2, %acc2), fin(%acc2)\n"
                "fin(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_repair_clamp_swap",
            category="repair",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_repair_clamp_swap",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/repair_clamp_swap.rig",
                compiler_rev=compiler_rev,
                fn_name="clamp_i64",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `clamp_i64` to clamp %v to [%lo, %hi] (%lo <= %hi). "
                    "Current code swapped %lo and %hi in the two `select.i64` ops so clamp_i64(-200, -100, -10) returned -10 instead of -100."
                ),
                check_name="clamp-i64",
                acceptance_desc="All signed clamp cases including negatives and equal bounds.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %below: bool = lt.i64 %v, %lo\n"
                "  %t1: i64 = select.i64 %below, %lo, %v\n"
                "  %above: bool = gt.i64 %t1, %hi\n"
                "  %res: i64 = select.i64 %above, %hi, %t1\n"
                "  ret %res"
            ),
        ),
        # ---- 2 holdout GPU kernel fn tasks (verified via std/kcpu.rig cpu_dispatch!) ----
        BenchmarkTask(
            task_id="holdout_kernel_saxpy_f32",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_kernel_saxpy_f32",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/kernel_saxpy.rig",
                compiler_rev=compiler_rev,
                fn_name="saxpy_f32",
                params=("ptr", "ptr", "f32", "i64"),
                ret="void",
                effects=(),
                is_kernel=True,
                contract=(
                    "Implement GPU `kernel fn saxpy_f32(%x: ptr, %y: ptr, %a: f32, %n: i64) -> void`. "
                    "Get thread index via `%i: i64 = global_id 0:i64`. If `%i < %n`, compute "
                    "y[i] = a * x[i] + y[i] on 4-byte f32 elements (`mul.i64 %i, 4:i64`, `load.f32`, `fma.f32` or `mul.f32`+`add.f32`, `store.f32`)."
                ),
                check_name="kernel-saxpy-f32",
                acceptance_desc="Compiles to SPIR-V and passes 100-element cpu_dispatch oracle (tol 1e-4).",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %in: bool = lt.i64 %i, %n\n"
                "  br %in, body, done\n"
                "body:\n"
                "  %o: i64 = mul.i64 %i, 4:i64\n"
                "  %px: ptr = ptradd.ptr %x, %o\n"
                "  %py: ptr = ptradd.ptr %y, %o\n"
                "  %xv: f32 = load.f32 %px\n"
                "  %yv: f32 = load.f32 %py\n"
                "  %r: f32 = fma.f32 %a, %xv, %yv\n"
                "  store.f32 %py, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
        ),
        BenchmarkTask(
            task_id="holdout_kernel_relu_f32",
            category="implement",
            expected_status=Status.PASSED,
            order=_order(
                order_id="holdout_kernel_relu_f32",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/kernel_relu.rig",
                compiler_rev=compiler_rev,
                fn_name="relu_f32",
                params=("ptr", "i64"),
                ret="void",
                effects=(),
                is_kernel=True,
                contract=(
                    "Implement GPU `kernel fn relu_f32(%buf: ptr, %n: i64) -> void`. "
                    "Get thread index via `%i: i64 = global_id 0:i64`. If `%i < %n`, replace "
                    "buf[i] in place with max(buf[i], 0.0:f32) on 4-byte f32 elements."
                ),
                check_name="kernel-relu-f32",
                acceptance_desc="Compiles to SPIR-V and passes 80-element cpu_dispatch oracle.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %i: i64 = global_id 0:i64\n"
                "  %in: bool = lt.i64 %i, %n\n"
                "  br %in, body, done\n"
                "body:\n"
                "  %o: i64 = mul.i64 %i, 4:i64\n"
                "  %p: ptr = ptradd.ptr %buf, %o\n"
                "  %v: f32 = load.f32 %p\n"
                "  %r: f32 = max.f32 %v, 0.0:f32\n"
                "  store.f32 %p, %r\n"
                "  br done\n"
                "done:\n"
                "  ret"
            ),
        ),
        # ---- 2 holdout clarify tasks ----
        BenchmarkTask(
            task_id="holdout_clarify_round_mode",
            category="clarify",
            expected_status=Status.NEEDS_CLARIFICATION,
            order=_order(
                order_id="holdout_clarify_round_mode",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/repair_signed_shift.rig",
                compiler_rev=compiler_rev,
                fn_name="div_pow2_signed",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Divide signed integer %x by 2^%k (where %x may be negative and odd). "
                    "Return the integer quotient."
                ),
                check_name="div-pow2-signed",
                acceptance_desc="Requires clarification: rounding mode (floor vs truncate toward zero) is unspecified for negative odd %x.",
                max_attempts=1,
                wall_clock_s=wall_clock_s,
            ),
            reference_clarification="For negative odd %x, should division round toward -infinity (arithmetic shift) or truncate toward zero?",
        ),
        BenchmarkTask(
            task_id="holdout_clarify_overlap_copy",
            category="clarify",
            expected_status=Status.NEEDS_CLARIFICATION,
            order=_order(
                order_id="holdout_clarify_overlap_copy",
                suite_rev="eval-holdout-v2",
                rel_fixture="holdout/copy_i64.rig",
                compiler_rev=compiler_rev,
                fn_name="copy_i64_slice",
                params=("ptr", "ptr", "i64"),
                ret="void",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Copy %n i64 elements from %src to %dst where the caller may pass overlapping memory ranges."
                ),
                check_name="copy-i64-slice",
                acceptance_desc="Requires clarification: whether memmove-style overlap safety is required and whether %n can be negative.",
                max_attempts=1,
                wall_clock_s=wall_clock_s,
            ),
            reference_clarification="Must overlapping ranges use backward-copy memmove semantics when dst > src, and how should negative %n be handled?",
        ),
    ]
