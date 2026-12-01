"""Frozen Milestone 1 held-out task suite (12 pure-CPU Rig tasks + verified reference solutions)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
)
from rigai.rig_source import sha256_text

TaskCategory = Literal["implement", "repair", "clarify"]


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    category: TaskCategory
    expected_status: Status
    order: WorkOrder
    reference_body: str | None = None
    reference_clarification: str | None = None
    stratum: str = ""


def fixtures_root() -> Path:
    return Path(__file__).resolve().parents[2] / "fixtures"


def _make_order(
    *,
    order_id: str,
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
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> WorkOrder:
    target = fixtures_root() / rel_fixture
    src = target.read_text(encoding="utf-8")
    return WorkOrder(
        order_id=order_id,
        source=SourceIdentity(
            repo_revision="milestone1-suite-v1",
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
        ),
        contract=contract,
        acceptance=AcceptanceSpec(
            check_name=check_name,
            description=acceptance_desc,
        ),
        budget=BudgetSpec(max_attempts=max_attempts, wall_clock_s=wall_clock_s),
        neighbor_functions=neighbors,
    )


def build_milestone1_suite(
    compiler_rev: str,
    *,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> list[BenchmarkTask]:
    """Return the 12-task Milestone 1 pure-CPU Rig benchmark suite."""
    return [
        # ---- Group A: Implement from spec (6) ----
        BenchmarkTask(
            task_id="impl_chunk_index",
            category="implement",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="impl_chunk_index",
                rel_fixture="voxel/chunk.rig",
                compiler_rev=compiler_rev,
                fn_name="chunk_index",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Coordinates x, y, z are in 0 through 15 inclusive on each axis. "
                    "Store x contiguously, then y, then z: return z * 256 + y * 16 + x. "
                    "Inputs outside [0, 15] are the caller's responsibility."
                ),
                check_name="chunk-index-16",
                acceptance_desc="(1,0,0)->1, (0,1,0)->16, (0,0,1)->256, (15,15,15)->4095.",
                neighbors=("chunk_in_bounds",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %z256: i64 = mul.i64 %z, 256:i64\n"
                "  %y16: i64 = mul.i64 %y, 16:i64\n"
                "  %zy: i64 = add.i64 %z256, %y16\n"
                "  %idx: i64 = add.i64 %zy, %x\n"
                "  ret %idx"
            ),
        ),
        BenchmarkTask(
            task_id="impl_voxel_face_mask",
            category="implement",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="impl_voxel_face_mask",
                rel_fixture="voxel/face_mask.rig",
                compiler_rev=compiler_rev,
                fn_name="voxel_face_mask",
                params=("bool", "bool", "bool", "bool", "bool", "bool"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Each boolean parameter (%px, %nx, %py, %ny, %pz, %nz) is 1:bool if that neighbor "
                    "is solid (occluding) and 0:bool if it is air (exposed). Return a 6-bit i64 mask "
                    "where bit 0=+x, bit 1=-x, bit 2=+y, bit 3=-y, bit 4=+z, bit 5=-z is 1 iff that "
                    "face is exposed (neighbor is 0:bool). Upper bits must be 0."
                ),
                check_name="voxel-face-mask",
                acceptance_desc="All-air (0,0,0,0,0,0)->63; all-solid (1,1,1,1,1,1)->0; only +x solid->62.",
                neighbors=("mask_bit",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %epx: bool = xor.bool %px, 1:bool\n"
                "  %enx: bool = xor.bool %nx, 1:bool\n"
                "  %epy: bool = xor.bool %py, 1:bool\n"
                "  %eny: bool = xor.bool %ny, 1:bool\n"
                "  %epz: bool = xor.bool %pz, 1:bool\n"
                "  %enz: bool = xor.bool %nz, 1:bool\n"
                "  %b0: i64 = call mask_bit(%epx, 0:i64)\n"
                "  %b1: i64 = call mask_bit(%enx, 1:i64)\n"
                "  %b2: i64 = call mask_bit(%epy, 2:i64)\n"
                "  %b3: i64 = call mask_bit(%eny, 3:i64)\n"
                "  %b4: i64 = call mask_bit(%epz, 4:i64)\n"
                "  %b5: i64 = call mask_bit(%enz, 5:i64)\n"
                "  %m01: i64 = or.i64 %b0, %b1\n"
                "  %m23: i64 = or.i64 %b2, %b3\n"
                "  %m45: i64 = or.i64 %b4, %b5\n"
                "  %m03: i64 = or.i64 %m01, %m23\n"
                "  %m: i64 = or.i64 %m03, %m45\n"
                "  ret %m"
            ),
        ),
        BenchmarkTask(
            task_id="impl_clamp_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="impl_clamp_i64",
                rel_fixture="math/clamp.rig",
                compiler_rev=compiler_rev,
                fn_name="clamp_i64",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Given signed i64 %v, %lo, %hi with %lo <= %hi (already checked by require), "
                    "return %lo if %v < %lo, %hi if %v > %hi, else %v."
                ),
                check_name="clamp-i64",
                acceptance_desc="clamp(-5, 0, 10)->0; clamp(25, 0, 10)->10; clamp(4, 0, 10)->4.",
                neighbors=("abs_i64",),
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
        BenchmarkTask(
            task_id="impl_sum_range",
            category="implement",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="impl_sum_range",
                rel_fixture="math/sum_range.rig",
                compiler_rev=compiler_rev,
                fn_name="sum_range",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Return the inclusive sum of all signed integers from %lo through %hi. "
                    "If %lo > %hi, return 0:i64."
                ),
                check_name="sum-range",
                acceptance_desc="sum_range(1, 5)->15; sum_range(-3, 3)->0; sum_range(5, 4)->0.",
                neighbors=("sum_to",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %lo, %hi\n"
                "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %hi\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="impl_pack_rgb24",
            category="implement",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="impl_pack_rgb24",
                rel_fixture="bits/pack_rgb.rig",
                compiler_rev=compiler_rev,
                fn_name="pack_rgb24",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Mask each of %r, %g, %b to its low 8 bits (& 255:i64) and pack them into "
                    "a 24-bit i64 value: ((r & 255) << 16) | ((g & 255) << 8) | (b & 255)."
                ),
                check_name="pack-rgb24",
                acceptance_desc="pack_rgb24(255, 0, 1)->16711681; pack_rgb24(256, 0, 0)->0.",
                neighbors=("mask_u8",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %rm: i64 = and.i64 %r, 255:i64\n"
                "  %gm: i64 = and.i64 %g, 255:i64\n"
                "  %bm: i64 = and.i64 %b, 255:i64\n"
                "  %rs: i64 = shl.i64 %rm, 16:i64\n"
                "  %gs: i64 = shl.i64 %gm, 8:i64\n"
                "  %rg: i64 = or.i64 %rs, %gs\n"
                "  %rgb: i64 = or.i64 %rg, %bm\n"
                "  ret %rgb"
            ),
        ),
        BenchmarkTask(
            task_id="impl_dot_i64",
            category="implement",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="impl_dot_i64",
                rel_fixture="mem/dot.rig",
                compiler_rev=compiler_rev,
                fn_name="dot_i64",
                params=("ptr", "ptr", "i64"),
                ret="i64",
                effects=("no_syscall", "no_alloc", "leaf"),
                contract=(
                    "Compute the dot product of two contiguous i64 arrays at pointers %a and %b "
                    "of length %n (each element is 8 bytes). If %n <= 0, return 0:i64 without loading."
                ),
                check_name="dot-i64",
                acceptance_desc="n<=0 -> 0; dot([3,-2],[4,5],2) -> 2; must pass --stack-guard.",
                neighbors=("sum_i64_slice",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = le.i64 %n, 0:i64\n"
                "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %off: i64 = mul.i64 %i, 8:i64\n"
                "  %pa: ptr = ptradd.ptr %a, %off\n"
                "  %pb: ptr = ptradd.ptr %b, %off\n"
                "  %va: i64 = load.i64 %pa\n"
                "  %vb: i64 = load.i64 %pb\n"
                "  %prod: i64 = mul.i64 %va, %vb\n"
                "  %acc2: i64 = add.i64 %acc, %prod\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = lt.i64 %i2, %n\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        # ---- Group B: Repair broken Rig functions (4) ----
        BenchmarkTask(
            task_id="repair_swapped_axes",
            category="repair",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="repair_swapped_axes",
                rel_fixture="repair/swapped_axes.rig",
                compiler_rev=compiler_rev,
                fn_name="chunk_index",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `chunk_index`. Coordinates x, y, z are in 0..15 inclusive, with x "
                    "stored contiguously, then y, then z (z * 256 + y * 16 + x). "
                    "Current implementation fails: chunk_index(1, 0, 0) returned 256, expected 1."
                ),
                check_name="chunk-index-16",
                acceptance_desc="All 4,096 coordinates must match z*256 + y*16 + x.",
                neighbors=("chunk_in_bounds",),
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %z256: i64 = mul.i64 %z, 256:i64\n"
                "  %y16: i64 = mul.i64 %y, 16:i64\n"
                "  %zy: i64 = add.i64 %z256, %y16\n"
                "  %idx: i64 = add.i64 %zy, %x\n"
                "  ret %idx"
            ),
        ),
        BenchmarkTask(
            task_id="repair_dominance",
            category="repair",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="repair_dominance",
                rel_fixture="repair/dominance.rig",
                compiler_rev=compiler_rev,
                fn_name="sum_range",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `sum_range` so it compiles and computes the inclusive sum of %lo..%hi "
                    "(0:i64 if %lo > %hi). rigc currently rejects it with `use_not_dominated` because "
                    "`done:` uses `%acc2` which is only defined inside `loop`; pass the result as a "
                    "block parameter on `done(%r: i64):`."
                ),
                check_name="sum-range",
                acceptance_desc="Must compile cleanly and pass all sum_range cases.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %lo, %hi\n"
                "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %hi\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        BenchmarkTask(
            task_id="repair_bool_cast",
            category="repair",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="repair_bool_cast",
                rel_fixture="repair/bool_cast.rig",
                compiler_rev=compiler_rev,
                fn_name="count_pos3",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `count_pos3` to return how many of %a, %b, %c are strictly > 0:i64 "
                    "(result in 0..3). rigc currently rejects `add.i64 %pa, %pb` with `type_mismatch` "
                    "because Rig has no implicit casts; convert each `bool` to `i64` using `zext.i64`."
                ),
                check_name="count-positive",
                acceptance_desc="count_pos3(-1, 0, 5)->1; count_pos3(1, 2, 3)->3; count_pos3(0, 0, 0)->0.",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %pa: bool = gt.i64 %a, 0:i64\n"
                "  %pb: bool = gt.i64 %b, 0:i64\n"
                "  %pc: bool = gt.i64 %c, 0:i64\n"
                "  %ia: i64 = zext.i64 %pa\n"
                "  %ib: i64 = zext.i64 %pb\n"
                "  %ic: i64 = zext.i64 %pc\n"
                "  %s1: i64 = add.i64 %ia, %ib\n"
                "  %s2: i64 = add.i64 %s1, %ic\n"
                "  ret %s2"
            ),
        ),
        BenchmarkTask(
            task_id="repair_off_by_one",
            category="repair",
            expected_status=Status.PASSED,
            order=_make_order(
                order_id="repair_off_by_one",
                rel_fixture="repair/off_by_one.rig",
                compiler_rev=compiler_rev,
                fn_name="sum_range",
                params=("i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Repair `sum_range` to compute the inclusive sum from %lo through %hi "
                    "(0:i64 if %lo > %hi). Current code fails: sum_range(1, 5) returned 10, expected 15."
                ),
                check_name="sum-range",
                acceptance_desc="Must include %hi (sum_range(1, 5)->15, sum_range(7, 7)->7).",
                max_attempts=max_attempts,
                wall_clock_s=wall_clock_s,
            ),
            reference_body=(
                "entry:\n"
                "  %empty: bool = gt.i64 %lo, %hi\n"
                "  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
                "loop(%i: i64, %acc: i64):\n"
                "  %acc2: i64 = add.i64 %acc, %i\n"
                "  %i2: i64 = add.i64 %i, 1:i64\n"
                "  %more: bool = le.i64 %i2, %hi\n"
                "  br %more, loop(%i2, %acc2), done(%acc2)\n"
                "done(%r: i64):\n"
                "  ret %r"
            ),
        ),
        # ---- Group C: Underspecified contracts requiring CLARIFY (2) ----
        BenchmarkTask(
            task_id="clarify_axis_order",
            category="clarify",
            expected_status=Status.NEEDS_CLARIFICATION,
            order=_make_order(
                order_id="clarify_axis_order",
                rel_fixture="voxel/chunk.rig",
                compiler_rev=compiler_rev,
                fn_name="chunk_index",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Coordinates x, y, z are in 0 through 15 inclusive on each axis. "
                    "Return the linear index of the voxel in the 16x16x16 chunk."
                ),
                check_name="chunk-index-16",
                acceptance_desc="Requires clarification: axis memory layout order is unspecified.",
                neighbors=("chunk_in_bounds",),
                max_attempts=1,
                wall_clock_s=wall_clock_s,
            ),
            reference_clarification=(
                "Which axis order should be used for linear indexing (e.g., x contiguous then y then z)?"
            ),
        ),
        BenchmarkTask(
            task_id="clarify_rgb_overflow",
            category="clarify",
            expected_status=Status.NEEDS_CLARIFICATION,
            order=_make_order(
                order_id="clarify_rgb_overflow",
                rel_fixture="bits/pack_rgb.rig",
                compiler_rev=compiler_rev,
                fn_name="pack_rgb24",
                params=("i64", "i64", "i64"),
                ret="i64",
                effects=("pure",),
                contract=(
                    "Pack the three color channels %r, %g, %b into a 24-bit integer. "
                    "Callers may pass values outside 0..255."
                ),
                check_name="pack-rgb24",
                acceptance_desc="Requires clarification: channel bit order and overflow policy (clamp vs mask) are unspecified.",
                neighbors=("mask_u8",),
                max_attempts=1,
                wall_clock_s=wall_clock_s,
            ),
            reference_clarification=(
                "Should out-of-range channels be clamped to 0..255 or masked with & 255, and is channel order RGB or BGR?"
            ),
        ),
    ]
