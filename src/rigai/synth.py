"""Procedural compiler-verified Rig synthetic corpus generator (strictly disjoint from dev & holdout).

Generates SFT + compiler-repair + semantic-repair + clarification training pairs,
compiling every positive Rig program through real `rigc --stack-guard` so zero
invalid Rig code enters training.
"""

from __future__ import annotations

import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper
from rigai.protocol import (
    AcceptanceSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.rig_source import parse_functions, replace_function_body, sha256_text
from rigai.workers import PromptVersion, build_worker_messages

# Algorithm / function names reserved exclusively for eval_dev_v2 and eval_holdout_v2.
FORBIDDEN_EVAL_NAMES = frozenset(
    {
        # dev_v2
        "chunk_index",
        "chunk_in_bounds",
        "voxel_face_mask",
        "mask_bit",
        "clamp_i64",
        "sum_range",
        "pack_rgb24",
        "dot_i64",
        "count_pos3",
        "popcount_i64",
        "gcd_i64",
        "array_max_i64",
        "reverse_i64_inplace",
        "prefix_sum_i64",
        "f32_lerp",
        "umin_i64",
        "sum_i64_bad_stride",
        "str_count_byte",
        "mem_prefix_match",
        # holdout_v2
        "morton_2d_encode",
        "binary_search_i64",
        "is_power_of_two",
        "rle_count_runs",
        "sat_add_i32",
        "manhattan_3d",
        "vec3_dot_f32",
        "copy_i64_slice",
        "div_pow2_signed",
        "double_add_one",
        "count_down_sum",
        "saxpy_f32",
        "relu_f32",
    }
)


@dataclass(frozen=True)
class SynthSpec:
    family: str
    fn_name: str
    params: list[tuple[str, str]]  # [(%name, type), ...]
    ret: str
    effects: tuple[str, ...]
    contract: str
    body: str
    stub_body: str
    neighbor_source: str = ""
    imports: tuple[str, ...] = ()
    require_clause: str = ""
    is_kernel: bool = False
    acceptance_desc: str = ""
    helper_signatures: tuple[str, ...] = ()


def _render_fn(
    name: str,
    params: list[tuple[str, str]],
    ret: str,
    effects: tuple[str, ...],
    body: str,
    *,
    require_clause: str = "",
    is_kernel: bool = False,
) -> str:
    prefix = "kernel fn" if is_kernel else "fn"
    p_str = ", ".join(f"{n}: {t}" for n, t in params)
    lines = [f"{prefix} {name}({p_str}) -> {ret}"]
    if effects:
        lines.append(f"  effects [{', '.join(effects)}]")
    if require_clause:
        lines.append(require_clause.rstrip())
    lines.append("{")
    lines.append(body.strip("\n"))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _default_stub(ret: str) -> str:
    if ret == "void":
        return "entry:\n  ret"
    if ret == "bool":
        return "entry:\n  ret 0:bool"
    if ret == "f32":
        return "entry:\n  ret 0.0:f32"
    if ret == "f64":
        return "entry:\n  ret 0.0:f64"
    if ret == "i32":
        return "entry:\n  ret 0:i32"
    if ret == "ptr":
        return "entry:\n  ret 0:ptr"
    return "entry:\n  ret 0:i64"


def _build_file_text(spec: SynthSpec, body: str) -> str:
    parts: list[str] = []
    for imp in spec.imports:
        parts.append(f'import "{imp}"')
    if spec.imports:
        parts.append("")
    if spec.neighbor_source:
        parts.append(spec.neighbor_source.strip())
        parts.append("")
    parts.append(
        _render_fn(
            spec.fn_name,
            spec.params,
            spec.ret,
            spec.effects,
            body,
            require_clause=spec.require_clause,
            is_kernel=spec.is_kernel,
        ).strip()
    )
    return "\n".join(parts) + "\n"


def _make_worker_context(
    spec: SynthSpec,
    current_body: str,
    *,
    attempt: int = 1,
    feedback: RepairFeedback | None = None,
) -> WorkerContext:
    file_src = _build_file_text(spec, current_body)
    fns = parse_functions(file_src)
    target = fns[spec.fn_name]
    neighbors = tuple(fn.full_text for k, fn in fns.items() if k != spec.fn_name)
    helpers = spec.helper_signatures or tuple(
        fn.signature_summary for k, fn in fns.items() if k != spec.fn_name
    )
    wo = WorkOrder(
        order_id=f"synth_{spec.family}_{spec.fn_name}",
        source=SourceIdentity(
            repo_revision="synth-v1",
            compiler_revision="f51bb95",
            target_file=f"{spec.fn_name}.rig",
            function_name=spec.fn_name,
            source_digest=sha256_text(file_src),
        ),
        scope=ScopeSpec(
            function_name=spec.fn_name,
            expected_params=tuple(t for _, t in spec.params),
            expected_ret=spec.ret,
            expected_effects=spec.effects,
            is_kernel=spec.is_kernel,
        ),
        contract=spec.contract,
        acceptance=AcceptanceSpec(check_name="synth-check", description=spec.acceptance_desc),
    )
    return WorkerContext(
        work_order=wo,
        target_header=target.header,
        current_function_source=target.full_text,
        neighbor_sources=neighbors,
        helper_signatures=helpers,
        attempt=attempt,
        feedback=feedback,
    )


def _gen_affine(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["grid2d", "linear3", "quad", "box_vol", "seconds", "weighted"])
    if kind == "grid2d":
        w = rng.choice([7, 8, 10, 12, 20, 24, 32, 40, 64, 100, 128])
        row_major = rng.choice([True, False])
        fn = f"grid_offset_{idx}"
        if row_major:
            contract = (
                f"Coordinates %x in 0..{w - 1} and %y >= 0. Store x contiguously in rows of width {w}: "
                f"return %y * {w} + %x. Out-of-range inputs are the caller's responsibility."
            )
            body = (
                f"entry:\n"
                f"  %row: i64 = mul.i64 %y, {w}:i64\n"
                f"  %res: i64 = add.i64 %row, %x\n"
                f"  ret %res"
            )
        else:
            contract = (
                f"Coordinates %x >= 0 and %y in 0..{w - 1}. Store y contiguously in columns of height {w}: "
                f"return %x * {w} + %y. Out-of-range inputs are the caller's responsibility."
            )
            body = (
                f"entry:\n"
                f"  %col: i64 = mul.i64 %x, {w}:i64\n"
                f"  %res: i64 = add.i64 %col, %y\n"
                f"  ret %res"
            )
        return SynthSpec("affine", fn, [("%x", "i64"), ("%y", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "linear3":
        a, b, c = rng.randint(2, 19), rng.randint(2, 19), rng.randint(-50, 50)
        fn = f"affine_mix_{idx}"
        contract = f"Return {a} * %u + {b} * %v + ({c}) as signed i64."
        body = (
            f"entry:\n"
            f"  %au: i64 = mul.i64 %u, {a}:i64\n"
            f"  %bv: i64 = mul.i64 %v, {b}:i64\n"
            f"  %s: i64 = add.i64 %au, %bv\n"
            f"  %r: i64 = add.i64 %s, {c}:i64\n"
            f"  ret %r"
        )
        return SynthSpec("affine", fn, [("%u", "i64"), ("%v", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "quad":
        a, b, c = rng.randint(1, 9), rng.randint(-12, 12), rng.randint(-30, 30)
        fn = f"eval_quad_{idx}"
        contract = f"Evaluate the quadratic polynomial {a} * %x * %x + ({b}) * %x + ({c}) in signed i64."
        body = (
            f"entry:\n"
            f"  %x2: i64 = mul.i64 %x, %x\n"
            f"  %t2: i64 = mul.i64 %x2, {a}:i64\n"
            f"  %t1: i64 = mul.i64 %x, {b}:i64\n"
            f"  %s1: i64 = add.i64 %t2, %t1\n"
            f"  %r: i64 = add.i64 %s1, {c}:i64\n"
            f"  ret %r"
        )
        return SynthSpec("affine", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "box_vol":
        fn = f"rect_area_{idx}"
        contract = (
            "Given axis-aligned rectangle corners (%x0, %y0) and (%x1, %y1) with %x1 >= %x0 and %y1 >= %y0 "
            "(caller guarantees valid bounds), return (%x1 - %x0) * (%y1 - %y0)."
        )
        body = (
            "entry:\n"
            "  %dx: i64 = sub.i64 %x1, %x0\n"
            "  %dy: i64 = sub.i64 %y1, %y0\n"
            "  %area: i64 = mul.i64 %dx, %dy\n"
            "  ret %area"
        )
        return SynthSpec(
            "affine", fn, [("%x0", "i64"), ("%y0", "i64"), ("%x1", "i64"), ("%y1", "i64")],
            "i64", ("pure",), contract, body, _default_stub("i64"),
        )

    if kind == "seconds":
        fn = f"hms_to_sec_{idx}"
        contract = "Convert hours %h, minutes %m, seconds %s to total seconds: %h * 3600 + %m * 60 + %s."
        body = (
            "entry:\n"
            "  %hs: i64 = mul.i64 %h, 3600:i64\n"
            "  %ms: i64 = mul.i64 %m, 60:i64\n"
            "  %hm: i64 = add.i64 %hs, %ms\n"
            "  %tot: i64 = add.i64 %hm, %s\n"
            "  ret %tot"
        )
        return SynthSpec(
            "affine", fn, [("%h", "i64"), ("%m", "i64"), ("%s", "i64")],
            "i64", ("pure",), contract, body, _default_stub("i64"),
        )

    # weighted 3-term linear combination
    w0, w1, w2 = rng.choice([(4, 2, 1), (100, 10, 1), (64, 8, 1), (12, 4, 1), (9, 3, 1)])
    fn = f"weighted3_{idx}"
    contract = f"Compute weighted sum {w0} * %a + {w1} * %b + {w2} * %c in signed i64."
    body = (
        f"entry:\n"
        f"  %p0: i64 = mul.i64 %a, {w0}:i64\n"
        f"  %p1: i64 = mul.i64 %b, {w1}:i64\n"
        f"  %p2: i64 = mul.i64 %c, {w2}:i64\n"
        f"  %s01: i64 = add.i64 %p0, %p1\n"
        f"  %r: i64 = add.i64 %s01, %p2\n"
        f"  ret %r"
    )
    return SynthSpec("affine", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))


def _gen_bitwise(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["extract_field", "set_bit", "clear_bit", "align_up", "pack_u16", "flag_mask4", "test_bit"])
    if kind == "extract_field":
        lo = rng.choice([2, 4, 6, 8, 12, 16, 24])
        width = rng.choice([3, 4, 5, 6, 8])
        mask = (1 << width) - 1
        fn = f"bitfield_{idx}"
        contract = f"Extract the {width}-bit unsigned field starting at bit {lo} of %x: (%x >> {lo}) & {mask} (logical right shift)."
        body = (
            f"entry:\n"
            f"  %sh: i64 = shr.i64 %x, {lo}:i64\n"
            f"  %r: i64 = and.i64 %sh, {mask}:i64\n"
            f"  ret %r"
        )
        return SynthSpec("bitwise", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "set_bit":
        fn = f"set_bit_{idx}"
        contract = "Return %x with bit %k (0 <= %k < 63) set to 1: %x | (1 << %k)."
        body = (
            "entry:\n"
            "  %m: i64 = shl.i64 1:i64, %k\n"
            "  %r: i64 = or.i64 %x, %m\n"
            "  ret %r"
        )
        return SynthSpec("bitwise", fn, [("%x", "i64"), ("%k", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "clear_bit":
        fn = f"clear_bit_{idx}"
        contract = "Return %x with bit %k (0 <= %k < 63) cleared to 0: %x & ~(1 << %k) (invert mask using `xor.i64 %m, -1:i64`)."
        body = (
            "entry:\n"
            "  %m: i64 = shl.i64 1:i64, %k\n"
            "  %inv: i64 = xor.i64 %m, -1:i64\n"
            "  %r: i64 = and.i64 %x, %inv\n"
            "  ret %r"
        )
        return SynthSpec("bitwise", fn, [("%x", "i64"), ("%k", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "align_up":
        align = rng.choice([8, 16, 32, 64, 4096])
        m = align - 1
        inv = ~m
        fn = f"align_up_{align}_{idx}"
        contract = f"Round non-negative %n up to the next multiple of {align}: (%n + {m}) & {inv}."
        body = (
            f"entry:\n"
            f"  %t: i64 = add.i64 %n, {m}:i64\n"
            f"  %r: i64 = and.i64 %t, {inv}:i64\n"
            f"  ret %r"
        )
        return SynthSpec("bitwise", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "pack_u16":
        fn = f"pack_pair16_{idx}"
        contract = "Mask %hi and %lo to 16 bits (& 65535) and return ((%hi & 65535) << 16) | (%lo & 65535)."
        body = (
            "entry:\n"
            "  %hm: i64 = and.i64 %hi, 65535:i64\n"
            "  %lm: i64 = and.i64 %lo, 65535:i64\n"
            "  %hs: i64 = shl.i64 %hm, 16:i64\n"
            "  %r: i64 = or.i64 %hs, %lm\n"
            "  ret %r"
        )
        return SynthSpec("bitwise", fn, [("%hi", "i64"), ("%lo", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "flag_mask4":
        invert = rng.choice([True, False])
        fn = f"pack_flags4_{idx}"
        if invert:
            contract = (
                "Pack 4 inverted boolean flags into bits 0..3 of an i64: bit 0 is 1 iff %f0 is 0:bool, "
                "bit 1 iff %f1 is 0:bool, bit 2 iff %f2 is 0:bool, bit 3 iff %f3 is 0:bool."
            )
            body = (
                "entry:\n"
                "  %n0: bool = xor.bool %f0, 1:bool\n"
                "  %n1: bool = xor.bool %f1, 1:bool\n"
                "  %n2: bool = xor.bool %f2, 1:bool\n"
                "  %n3: bool = xor.bool %f3, 1:bool\n"
                "  %b0: i64 = zext.i64 %n0\n"
                "  %i1: i64 = zext.i64 %n1\n"
                "  %b1: i64 = shl.i64 %i1, 1:i64\n"
                "  %i2: i64 = zext.i64 %n2\n"
                "  %b2: i64 = shl.i64 %i2, 2:i64\n"
                "  %i3: i64 = zext.i64 %n3\n"
                "  %b3: i64 = shl.i64 %i3, 3:i64\n"
                "  %m01: i64 = or.i64 %b0, %b1\n"
                "  %m23: i64 = or.i64 %b2, %b3\n"
                "  %r: i64 = or.i64 %m01, %m23\n"
                "  ret %r"
            )
        else:
            contract = (
                "Pack 4 boolean flags into bits 0..3 of an i64: bit 0=%f0, bit 1=%f1, bit 2=%f2, bit 3=%f3."
            )
            body = (
                "entry:\n"
                "  %b0: i64 = zext.i64 %f0\n"
                "  %i1: i64 = zext.i64 %f1\n"
                "  %b1: i64 = shl.i64 %i1, 1:i64\n"
                "  %i2: i64 = zext.i64 %f2\n"
                "  %b2: i64 = shl.i64 %i2, 2:i64\n"
                "  %i3: i64 = zext.i64 %f3\n"
                "  %b3: i64 = shl.i64 %i3, 3:i64\n"
                "  %m01: i64 = or.i64 %b0, %b1\n"
                "  %m23: i64 = or.i64 %b2, %b3\n"
                "  %r: i64 = or.i64 %m01, %m23\n"
                "  ret %r"
            )
        return SynthSpec(
            "bitwise", fn, [("%f0", "bool"), ("%f1", "bool"), ("%f2", "bool"), ("%f3", "bool")],
            "i64", ("pure",), contract, body, _default_stub("i64"),
        )

    fn = f"has_bit_{idx}"
    contract = "Return 1:bool iff bit %k (0 <= %k < 63) of %x is 1, else 0:bool."
    body = (
        "entry:\n"
        "  %sh: i64 = shr.i64 %x, %k\n"
        "  %bit: i64 = and.i64 %sh, 1:i64\n"
        "  %r: bool = ne.i64 %bit, 0:i64\n"
        "  ret %r"
    )
    return SynthSpec("bitwise", fn, [("%x", "i64"), ("%k", "i64")], "bool", ("pure",), contract, body, _default_stub("bool"))


def _gen_branch_select(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["min3", "max3", "signum", "umax", "sat_sub_u64", "in_half_open", "count_neg2", "widen_mul_i32"])
    if kind == "min3":
        fn = f"min3_i64_{idx}"
        contract = "Return the signed minimum of %a, %b, %c."
        body = (
            "entry:\n"
            "  %ab: bool = lt.i64 %a, %b\n"
            "  %m1: i64 = select.i64 %ab, %a, %b\n"
            "  %mc: bool = lt.i64 %m1, %c\n"
            "  %r: i64 = select.i64 %mc, %m1, %c\n"
            "  ret %r"
        )
        return SynthSpec("branch_select", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "max3":
        fn = f"max3_i64_{idx}"
        contract = "Return the signed maximum of %a, %b, %c."
        body = (
            "entry:\n"
            "  %ab: bool = gt.i64 %a, %b\n"
            "  %m1: i64 = select.i64 %ab, %a, %b\n"
            "  %mc: bool = gt.i64 %m1, %c\n"
            "  %r: i64 = select.i64 %mc, %m1, %c\n"
            "  ret %r"
        )
        return SynthSpec("branch_select", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "signum":
        fn = f"signum_{idx}"
        contract = "Return -1:i64 if %x < 0, 1:i64 if %x > 0, and 0:i64 if %x == 0."
        body = (
            "entry:\n"
            "  %pos: bool = gt.i64 %x, 0:i64\n"
            "  %neg: bool = lt.i64 %x, 0:i64\n"
            "  %pi: i64 = zext.i64 %pos\n"
            "  %ni: i64 = zext.i64 %neg\n"
            "  %r: i64 = sub.i64 %pi, %ni\n"
            "  ret %r"
        )
        return SynthSpec("branch_select", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "umax":
        fn = f"umax_i64_{idx}"
        contract = "Return the unsigned 64-bit maximum of %a and %b using `ugt.i64`."
        body = (
            "entry:\n"
            "  %gt: bool = ugt.i64 %a, %b\n"
            "  %r: i64 = select.i64 %gt, %a, %b\n"
            "  ret %r"
        )
        return SynthSpec("branch_select", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "sat_sub_u64":
        fn = f"sat_sub_u64_{idx}"
        contract = "Unsigned saturating subtraction: return %a - %b if %a >u %b (unsigned `ugt.i64`), else 0:i64."
        body = (
            "entry:\n"
            "  %gt: bool = ugt.i64 %a, %b\n"
            "  %d: i64 = sub.i64 %a, %b\n"
            "  %r: i64 = select.i64 %gt, %d, 0:i64\n"
            "  ret %r"
        )
        return SynthSpec("branch_select", fn, [("%a", "i64"), ("%b", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "in_half_open":
        fn = f"in_span_{idx}"
        contract = "Return 1:bool iff %lo <= %x and %x < %hi (signed i64)."
        body = (
            "entry:\n"
            "  %g0: bool = ge.i64 %x, %lo\n"
            "  %l1: bool = lt.i64 %x, %hi\n"
            "  %r: bool = and.bool %g0, %l1\n"
            "  ret %r"
        )
        return SynthSpec("branch_select", fn, [("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")], "bool", ("pure",), contract, body, _default_stub("bool"))

    if kind == "count_neg2":
        fn = f"count_neg4_{idx}"
        contract = "Return how many of %a, %b, %c, %d are strictly negative (< 0:i64), as an i64 in 0..4."
        body = (
            "entry:\n"
            "  %na: bool = lt.i64 %a, 0:i64\n"
            "  %nb: bool = lt.i64 %b, 0:i64\n"
            "  %nc: bool = lt.i64 %c, 0:i64\n"
            "  %nd: bool = lt.i64 %d, 0:i64\n"
            "  %ia: i64 = zext.i64 %na\n"
            "  %ib: i64 = zext.i64 %nb\n"
            "  %ic: i64 = zext.i64 %nc\n"
            "  %id: i64 = zext.i64 %nd\n"
            "  %s01: i64 = add.i64 %ia, %ib\n"
            "  %s23: i64 = add.i64 %ic, %id\n"
            "  %r: i64 = add.i64 %s01, %s23\n"
            "  ret %r"
        )
        return SynthSpec(
            "branch_select", fn, [("%a", "i64"), ("%b", "i64"), ("%c", "i64"), ("%d", "i64")],
            "i64", ("pure",), contract, body, _default_stub("i64"),
        )

    fn = f"mul_i32_wide_{idx}"
    contract = "Sign-extend i32 %a and %b to i64 using `sext.i64` and return their 64-bit product."
    body = (
        "entry:\n"
        "  %a64: i64 = sext.i64 %a\n"
        "  %b64: i64 = sext.i64 %b\n"
        "  %r: i64 = mul.i64 %a64, %b64\n"
        "  ret %r"
    )
    return SynthSpec("branch_select", fn, [("%a", "i32"), ("%b", "i32")], "i64", ("pure",), contract, body, _default_stub("i64"))


def _gen_ssa_loop(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["factorial", "int_pow", "sum_sq", "sum_step", "fib", "ilog2", "count_mult", "digit_sum"])
    if kind == "factorial":
        fn = f"factorial_{idx}"
        contract = "Compute %n! (product 1..%n). Return 1:i64 when %n <= 1. Caller ensures no overflow."
        body = (
            "entry:\n"
            "  %base: bool = le.i64 %n, 1:i64\n"
            "  br %base, done(1:i64), loop(2:i64, 1:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %acc2: i64 = mul.i64 %acc, %i\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = le.i64 %i2, %n\n"
            "  br %more, loop(%i2, %acc2), done(%acc2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "int_pow":
        fn = f"ipow_{idx}"
        contract = "Compute %base raised to non-negative exponent %exp (return 1:i64 if %exp <= 0)."
        body = (
            "entry:\n"
            "  %z: bool = le.i64 %exp, 0:i64\n"
            "  br %z, done(1:i64), loop(0:i64, 1:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %acc2: i64 = mul.i64 %acc, %base\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %exp\n"
            "  br %more, loop(%i2, %acc2), done(%acc2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%base", "i64"), ("%exp", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "sum_sq":
        fn = f"sum_squares_{idx}"
        contract = "Return the sum of squares 1*1 + 2*2 + ... + %n*%n (0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %z: bool = le.i64 %n, 0:i64\n"
            "  br %z, done(0:i64), loop(1:i64, 0:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %sq: i64 = mul.i64 %i, %i\n"
            "  %acc2: i64 = add.i64 %acc, %sq\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = le.i64 %i2, %n\n"
            "  br %more, loop(%i2, %acc2), done(%acc2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "sum_step":
        step = rng.choice([2, 3, 4, 5])
        fn = f"sum_stride_{step}_{idx}"
        contract = f"Return the sum of values starting at %lo incrementing by {step} while <= %hi (0:i64 if %lo > %hi)."
        body = (
            f"entry:\n"
            f"  %empty: bool = gt.i64 %lo, %hi\n"
            f"  br %empty, done(0:i64), loop(%lo, 0:i64)\n"
            f"loop(%i: i64, %acc: i64):\n"
            f"  %acc2: i64 = add.i64 %acc, %i\n"
            f"  %i2: i64 = add.i64 %i, {step}:i64\n"
            f"  %more: bool = le.i64 %i2, %hi\n"
            f"  br %more, loop(%i2, %acc2), done(%acc2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%lo", "i64"), ("%hi", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "fib":
        fn = f"fib_iter_{idx}"
        contract = "Compute the %n-th Fibonacci number iteratively: fib(0)=0, fib(1)=1, fib(n)=fib(n-1)+fib(n-2) (0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %le0: bool = le.i64 %n, 0:i64\n"
            "  br %le0, done(0:i64), chk1\n"
            "chk1:\n"
            "  %is1: bool = eq.i64 %n, 1:i64\n"
            "  br %is1, done(1:i64), loop(1:i64, 0:i64, 1:i64)\n"
            "loop(%i: i64, %a: i64, %b: i64):\n"
            "  %nxt: i64 = add.i64 %a, %b\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %b, %nxt), done(%nxt)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "ilog2":
        fn = f"ilog2_floor_{idx}"
        contract = "Return floor(log2(%x)) for %x >= 1 (return 0:i64 if %x <= 1)."
        body = (
            "entry:\n"
            "  %small: bool = le.i64 %x, 1:i64\n"
            "  br %small, done(0:i64), loop(%x, 0:i64)\n"
            "loop(%v: i64, %k: i64):\n"
            "  %v2: i64 = shr.i64 %v, 1:i64\n"
            "  %k2: i64 = add.i64 %k, 1:i64\n"
            "  %more: bool = gt.i64 %v2, 1:i64\n"
            "  br %more, loop(%v2, %k2), done(%k2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%x", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "count_mult":
        fn = f"count_divisible_{idx}"
        contract = "Count integers i in 1..%n inclusive where i % %d == 0 (return 0:i64 if %n <= 0 or %d <= 0)."
        body = (
            "entry:\n"
            "  %badn: bool = le.i64 %n, 0:i64\n"
            "  %badd: bool = le.i64 %d, 0:i64\n"
            "  %bad: bool = or.bool %badn, %badd\n"
            "  br %bad, done(0:i64), loop(1:i64, 0:i64)\n"
            "loop(%i: i64, %cnt: i64):\n"
            "  %rm: i64 = rem.i64 %i, %d\n"
            "  %hit: bool = eq.i64 %rm, 0:i64\n"
            "  %inc: i64 = zext.i64 %hit\n"
            "  %cnt2: i64 = add.i64 %cnt, %inc\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = le.i64 %i2, %n\n"
            "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("ssa_loop", fn, [("%n", "i64"), ("%d", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    fn = f"digit_sum10_{idx}"
    contract = "Return the sum of base-10 digits of non-negative %n (return 0:i64 if %n <= 0)."
    body = (
        "entry:\n"
        "  %z: bool = le.i64 %n, 0:i64\n"
        "  br %z, done(0:i64), loop(%n, 0:i64)\n"
        "loop(%v: i64, %s: i64):\n"
        "  %d: i64 = rem.i64 %v, 10:i64\n"
        "  %s2: i64 = add.i64 %s, %d\n"
        "  %v2: i64 = div.i64 %v, 10:i64\n"
        "  %more: bool = gt.i64 %v2, 0:i64\n"
        "  br %more, loop(%v2, %s2), done(%s2)\n"
        "done(%r: i64):\n"
        "  ret %r"
    )
    return SynthSpec("ssa_loop", fn, [("%n", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))


def _gen_mem_loop(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["array_min", "count_eq", "find_first", "fill_i64", "scale_inplace", "add_arr", "xor_bytes", "is_sorted"])
    eff = ("no_syscall", "no_alloc", "leaf")
    if kind == "array_min":
        fn = f"array_min_i64_{idx}"
        contract = "Return the minimum signed i64 in contiguous array %a of length %n (%n > 0 guaranteed by require)."
        req = "  require {\n    %pos: bool = gt.i64 %n, 0:i64\n    check %pos\n  }"
        body = (
            "entry:\n"
            "  %first: i64 = load.i64 %a\n"
            "  %one: bool = le.i64 %n, 1:i64\n"
            "  br %one, done(%first), loop(1:i64, %first)\n"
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
        )
        return SynthSpec("mem_loop", fn, [("%a", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"), require_clause=req)

    if kind == "count_eq":
        fn = f"count_val_{idx}"
        contract = "Count how many elements in i64 array %a of length %n equal %val (return 0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %cnt: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %eq: bool = eq.i64 %v, %val\n"
            "  %inc: i64 = zext.i64 %eq\n"
            "  %cnt2: i64 = add.i64 %cnt, %inc\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("mem_loop", fn, [("%a", "ptr"), ("%n", "i64"), ("%val", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "find_first":
        fn = f"find_linear_{idx}"
        contract = "Return the first 0-based index in i64 array %a of length %n equal to %val, or -1:i64 if not found (or %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(-1:i64), loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %hit: bool = eq.i64 %v, %val\n"
            "  br %hit, done(%i), next(%i)\n"
            "next(%ci: i64):\n"
            "  %i2: i64 = add.i64 %ci, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done(-1:i64)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("mem_loop", fn, [("%a", "ptr"), ("%n", "i64"), ("%val", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    if kind == "fill_i64":
        fn = f"fill_slice_{idx}"
        contract = "Store %val into all %n i64 slots starting at %dst (8 bytes each). Do nothing when %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %dst, %off\n"
            "  store.i64 %p, %val\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("mem_loop", fn, [("%dst", "ptr"), ("%n", "i64"), ("%val", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "scale_inplace":
        fn = f"scale_i64_{idx}"
        contract = "Multiply each of the %n i64 elements at %a in place by %k. Do nothing if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %nv: i64 = mul.i64 %v, %k\n"
            "  store.i64 %p, %nv\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("mem_loop", fn, [("%a", "ptr"), ("%n", "i64"), ("%k", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "add_arr":
        fn = f"vec_add_i64_{idx}"
        contract = "Compute dst[i] = a[i] + b[i] for i in 0..%n-1 (non-overlapping 8-byte i64 slices). Do nothing if %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %pa: ptr = ptradd.ptr %a, %off\n"
            "  %pb: ptr = ptradd.ptr %b, %off\n"
            "  %pd: ptr = ptradd.ptr %dst, %off\n"
            "  %va: i64 = load.i64 %pa\n"
            "  %vb: i64 = load.i64 %pb\n"
            "  %s: i64 = add.i64 %va, %vb\n"
            "  store.i64 %pd, %s\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("mem_loop", fn, [("%dst", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")], "void", eff, contract, body, _default_stub("void"))

    if kind == "xor_bytes":
        fn = f"xor_checksum_{idx}"
        contract = "Compute XOR checksum of %n bytes starting at %p using `load8.i64` (return 0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %acc: i64):\n"
            "  %q: ptr = ptradd.ptr %p, %i\n"
            "  %b: i64 = load8.i64 %q\n"
            "  %acc2: i64 = xor.i64 %acc, %b\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %acc2), done(%acc2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("mem_loop", fn, [("%p", "ptr"), ("%n", "i64")], "i64", eff, contract, body, _default_stub("i64"))

    fn = f"is_nondec_{idx}"
    contract = "Return 1:bool iff i64 array %a of length %n is non-decreasing (a[i-1] <= a[i] for all i); arrays of length <= 1 return 1:bool."
    body = (
        "entry:\n"
        "  %triv: bool = le.i64 %n, 1:i64\n"
        "  br %triv, done(1:bool), start\n"
        "start:\n"
        "  %v0: i64 = load.i64 %a\n"
        "  br loop(1:i64, %v0)\n"
        "loop(%i: i64, %prev: i64):\n"
        "  %off: i64 = mul.i64 %i, 8:i64\n"
        "  %p: ptr = ptradd.ptr %a, %off\n"
        "  %cur: i64 = load.i64 %p\n"
        "  %bad: bool = lt.i64 %cur, %prev\n"
        "  br %bad, done(0:bool), next(%i, %cur)\n"
        "next(%ci: i64, %ccur: i64):\n"
        "  %i2: i64 = add.i64 %ci, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %n\n"
        "  br %more, loop(%i2, %ccur), done(1:bool)\n"
        "done(%r: bool):\n"
        "  ret %r"
    )
    return SynthSpec("mem_loop", fn, [("%a", "ptr"), ("%n", "i64")], "bool", eff, contract, body, _default_stub("bool"))


def _gen_float_kernel_std(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["f32_poly", "f32_dist2", "f32_clamp", "kernel_scale", "kernel_add", "std_str_eq_len"])
    if kind == "f32_poly":
        fn = f"f32_smooth_poly_{idx}"
        contract = "Compute %t * %t * (3.0 - 2.0 * %t) in f32."
        body = (
            "entry:\n"
            "  %t2: f32 = mul.f32 %t, %t\n"
            "  %two_t: f32 = mul.f32 %t, 2.0:f32\n"
            "  %k: f32 = sub.f32 3.0:f32, %two_t\n"
            "  %r: f32 = mul.f32 %t2, %k\n"
            "  ret %r"
        )
        return SynthSpec("float_vec", fn, [("%t", "f32")], "f32", ("pure",), contract, body, _default_stub("f32"))

    if kind == "f32_dist2":
        fn = f"f32_dist2_2d_{idx}"
        contract = "Compute squared 2D Euclidean distance (%x1 - %x0)^2 + (%y1 - %y0)^2 in f32."
        body = (
            "entry:\n"
            "  %dx: f32 = sub.f32 %x1, %x0\n"
            "  %dy: f32 = sub.f32 %y1, %y0\n"
            "  %dx2: f32 = mul.f32 %dx, %dx\n"
            "  %r: f32 = fma.f32 %dy, %dy, %dx2\n"
            "  ret %r"
        )
        return SynthSpec(
            "float_vec", fn, [("%x0", "f32"), ("%y0", "f32"), ("%x1", "f32"), ("%y1", "f32")],
            "f32", ("pure",), contract, body, _default_stub("f32"),
        )

    if kind == "f32_clamp":
        fn = f"f32_saturate_{idx}"
        contract = "Clamp f32 %x into [0.0, 1.0] using `max.f32` and `min.f32`."
        body = (
            "entry:\n"
            "  %lo: f32 = max.f32 %x, 0.0:f32\n"
            "  %r: f32 = min.f32 %lo, 1.0:f32\n"
            "  ret %r"
        )
        return SynthSpec("float_vec", fn, [("%x", "f32")], "f32", ("pure",), contract, body, _default_stub("f32"))

    if kind == "kernel_scale":
        fn = f"k_scale_f32_{idx}"
        contract = (
            "Implement GPU `kernel fn`: get `%i: i64 = global_id 0:i64`. If `%i < %n`, multiply "
            "4-byte f32 element buf[i] in place by %s."
        )
        body = (
            "entry:\n"
            "  %i: i64 = global_id 0:i64\n"
            "  %in: bool = lt.i64 %i, %n\n"
            "  br %in, body, done\n"
            "body:\n"
            "  %o: i64 = mul.i64 %i, 4:i64\n"
            "  %p: ptr = ptradd.ptr %buf, %o\n"
            "  %v: f32 = load.f32 %p\n"
            "  %r: f32 = mul.f32 %v, %s\n"
            "  store.f32 %p, %r\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec(
            "gpu_kernel", fn, [("%buf", "ptr"), ("%s", "f32"), ("%n", "i64")],
            "void", (), contract, body, _default_stub("void"), is_kernel=True,
        )

    if kind == "kernel_add":
        fn = f"k_add_f32_{idx}"
        contract = (
            "Implement GPU `kernel fn`: get `%i: i64 = global_id 0:i64`. If `%i < %n`, store "
            "a[i] + b[i] into out[i] (4-byte f32 elements)."
        )
        body = (
            "entry:\n"
            "  %i: i64 = global_id 0:i64\n"
            "  %in: bool = lt.i64 %i, %n\n"
            "  br %in, body, done\n"
            "body:\n"
            "  %o: i64 = mul.i64 %i, 4:i64\n"
            "  %pa: ptr = ptradd.ptr %a, %o\n"
            "  %pb: ptr = ptradd.ptr %b, %o\n"
            "  %po: ptr = ptradd.ptr %out, %o\n"
            "  %va: f32 = load.f32 %pa\n"
            "  %vb: f32 = load.f32 %pb\n"
            "  %r: f32 = add.f32 %va, %vb\n"
            "  store.f32 %po, %r\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec(
            "gpu_kernel", fn, [("%a", "ptr"), ("%b", "ptr"), ("%out", "ptr"), ("%n", "i64")],
            "void", (), contract, body, _default_stub("void"), is_kernel=True,
        )

    fn = f"cstr_same_len_{idx}"
    contract = (
        "Given two NUL-terminated C strings %a and %b, return 1:bool iff they have the same length. "
        "`std/str.rig` is imported, providing `fn str_len(%s: ptr) -> i64`."
    )
    body = (
        "entry:\n"
        "  %la: i64 = call str_len(%a)\n"
        "  %lb: i64 = call str_len(%b)\n"
        "  %eq: bool = eq.i64 %la, %lb\n"
        "  ret %eq"
    )
    return SynthSpec(
        "stdlib", fn, [("%a", "ptr"), ("%b", "ptr")], "bool", ("pure", "no_alloc"),
        contract, body, _default_stub("bool"),
        imports=("std/str.rig",),
        helper_signatures=("fn str_len(%s: ptr) -> i64 effects [pure, no_alloc, leaf]",),
    )


def _corrupt_for_compiler_repair(spec: SynthSpec, rng: random.Random) -> str | None:
    """Create a realistic broken Rig body that rigc will reject with a structured JSON error."""
    lines = spec.body.splitlines()
    mode = rng.choice(["redefined", "undef", "bad_literal", "missing_zext", "dominance"])

    if mode == "redefined":
        # Reassign first parameter name in an instruction if possible
        p0 = spec.params[0][0]
        for i, ln in enumerate(lines):
            if ln.startswith("  %") and " = " in ln and f": {spec.params[0][1]} =" in ln:
                rhs = ln.split(" = ", 1)[1]
                out = list(lines)
                out[i] = f"  {p0}: {spec.params[0][1]} = {rhs}"
                return "\n".join(out)

    if mode == "undef":
        for i, ln in enumerate(lines):
            if ln.startswith("  %") and " = " in ln:
                out = list(lines)
                out[i] = ln + "_typo"
                if out[i] != ln:
                    # Only replace an operand token, not literal
                    parts = ln.split(" = ", 1)
                    if "%" in parts[1]:
                        out[i] = parts[0] + " = " + parts[1].replace("%", "%missing_", 1)
                        return "\n".join(out)

    if mode == "bad_literal":
        for i, ln in enumerate(lines):
            if ":i64" in ln:
                out = list(lines)
                out[i] = ln.replace(":i64", "", 1)
                return "\n".join(out)

    if mode == "missing_zext":
        for i, ln in enumerate(lines):
            if " = zext.i64 " in ln:
                lhs = ln.split(":", 1)[0].strip()
                src_bool = ln.split(" = zext.i64 ", 1)[1].strip()
                out = [l.replace(lhs, src_bool) for k, l in enumerate(lines) if k != i]
                return "\n".join(out)

    if mode == "dominance":
        if "done(%r: i64):" in spec.body and "done(%acc2)" in spec.body:
            broken = (
                spec.body.replace("done(%r: i64):", "done:")
                .replace("done(0:i64)", "done")
                .replace("done(1:i64)", "done")
                .replace("done(%acc2)", "done")
                .replace("ret %r", "ret %acc2")
            )
            if broken != spec.body:
                return broken
    return None


_CLARIFY_TEMPLATES = [
    (
        "coord_order",
        [("%a", "i64"), ("%b", "i64"), ("%c", "i64")],
        "i64",
        "Compute a flat index for 3D coordinates (%a, %b, %c) in a 10x10x10 grid.",
        "Which axis should be contiguous (e.g., %a fastest then %b then %c, or %c fastest)?",
    ),
    (
        "endian_pack",
        [("%b0", "i64"), ("%b1", "i64")],
        "i64",
        "Pack two 8-bit values %b0 and %b1 into a 16-bit integer.",
        "Should %b0 be placed in the low byte (little-endian) or the high byte (big-endian), and should inputs > 255 be masked or clamped?",
    ),
    (
        "empty_sentinel",
        [("%arr", "ptr"), ("%n", "i64")],
        "i64",
        "Return the minimum element in i64 array %arr of length %n. Callers may pass %n == 0.",
        "What sentinel value should be returned when %n == 0 (e.g., 0:i64 or INT64_MAX)?",
    ),
    (
        "inclusive_bound",
        [("%x", "i64"), ("%lo", "i64"), ("%hi", "i64")],
        "bool",
        "Check whether %x falls between %lo and %hi.",
        "Should the interval bounds %lo and %hi be inclusive or exclusive?",
    ),
    (
        "overflow_policy",
        [("%x", "i32"), ("%y", "i32")],
        "i32",
        "Multiply signed 32-bit integers %x and %y where the product may exceed i32 range.",
        "Should overflow wrap modulo 2^32 or saturate to [INT32_MIN, INT32_MAX]?",
    ),
    (
        "tie_break",
        [("%a", "ptr"), ("%n", "i64"), ("%target", "i64")],
        "i64",
        "Find an index where array %a equals %target; duplicates may exist and %target may be absent.",
        "When duplicates exist, should the first or last matching index be returned, and what value indicates not found?",
    ),
    (
        "neg_div_policy",
        [("%a", "i64"), ("%b", "i64")],
        "i64",
        "Divide signed %a by %b where %b may be 0 and %a may be negative.",
        "What should be returned when %b == 0, and should negative quotients truncate toward zero or floor toward -infinity?",
    ),
    (
        "scale_round",
        [("%x", "i64"), ("%num", "i64"), ("%den", "i64")],
        "i64",
        "Scale integer %x by rational %num / %den and return an integer.",
        "Should non-exact quotients truncate toward zero, floor, or round to nearest, and what if %den == 0?",
    ),
]


def _corrupt_for_semantic_repair(spec: SynthSpec, rng: random.Random) -> tuple[str, RepairFeedback] | None:
    """Create a syntactically valid Rig body with a realistic semantic bug + failing example."""
    body = spec.body
    # 1. Off-by-one loop bound (`le.i64` -> `lt.i64`)
    if " = le.i64 %i2, " in body:
        broken = body.replace(" = le.i64 %i2, ", " = lt.i64 %i2, ", 1)
        fb = RepairFeedback(
            kind="oracle_mismatch",
            summary=f"{spec.fn_name} missed the upper bound element (off-by-one loop condition)",
            failing_input={"note": "boundary inclusive check"},
            expected="inclusive upper bound result",
            actual="result missing final iteration",
        )
        return broken, fb
    # 2. Unsigned vs signed comparison (`ugt.i64` -> `gt.i64`)
    if " = ugt.i64 " in body:
        broken = body.replace(" = ugt.i64 ", " = gt.i64 ", 1)
        fb = RepairFeedback(
            kind="oracle_mismatch",
            summary=f"{spec.fn_name}(0, -1) used signed comparison instead of unsigned `ugt.i64`",
            failing_input={"a": 0, "b": -1},
            expected=-1,
            actual=0,
        )
        return broken, fb
    # 3. Byte stride instead of 8-byte i64 stride (`mul.i64 %i, 8:i64` -> `mul.i64 %i, 1:i64`)
    if " = mul.i64 %i, 8:i64" in body:
        broken = body.replace(" = mul.i64 %i, 8:i64", " = mul.i64 %i, 1:i64", 1)
        fb = RepairFeedback(
            kind="oracle_mismatch",
            summary=f"{spec.fn_name} read wrong memory offset (1-byte stride instead of 8-byte i64 stride)",
            failing_input={"i": 1},
            expected="a[1] at byte offset 8",
            actual="misaligned load at byte offset 1",
        )
        return broken, fb
    # 4. Swapped select branches (`select.i64 %ab, %a, %b` -> `select.i64 %ab, %b, %a`)
    if "select.i64 %ab, %a, %b" in body:
        broken = body.replace("select.i64 %ab, %a, %b", "select.i64 %ab, %b, %a", 1)
        fb = RepairFeedback(
            kind="oracle_mismatch",
            summary=f"{spec.fn_name} swapped the true/false operands of `select.i64`",
            failing_input={"a": 1, "b": 5, "c": 3},
            expected=1 if "min" in spec.fn_name else 5,
            actual=5 if "min" in spec.fn_name else 1,
        )
        return broken, fb
    # 5. Swapped axes in grid2d (`mul.i64 %y,` <-> `mul.i64 %x,`)
    if spec.family == "affine" and "grid_offset" in spec.fn_name:
        if "mul.i64 %y," in body and "add.i64 %row, %x" in body:
            broken = body.replace("mul.i64 %y,", "mul.i64 %x,").replace("add.i64 %row, %x", "add.i64 %row, %y")
            fb = RepairFeedback(
                kind="oracle_mismatch",
                summary=f"{spec.fn_name}(1, 0) returned row stride instead of 1 (axes swapped)",
                failing_input={"x": 1, "y": 0},
                expected=1,
                actual="row_width",
            )
            return broken, fb
    return None


def generate_verified_corpus(
    *,
    num_implement: int = 1200,
    num_repair: int = 500,
    num_semantic_repair: int = 250,
    num_clarify: int = 160,
    seed: int = 42,
    prompt_version: PromptVersion = "v2",
    rigc_bin: Path | None = None,
    out_path: Path,
) -> dict[str, Any]:
    """Generate and compiler-verify a strictly leak-free Rig SFT/Repair/Clarify JSONL dataset."""
    rng = random.Random(seed)
    rigc = rigc_bin or default_rigc_bin()
    generators = [_gen_affine, _gen_bitwise, _gen_branch_select, _gen_ssa_loop, _gen_mem_loop, _gen_float_kernel_std]

    records: list[dict[str, Any]] = []
    verified_specs: list[SynthSpec] = []
    compile_failures = 0

    with tempfile.TemporaryDirectory(prefix="rigai_synth_") as tmp:
        tmp_dir = Path(tmp)
        bin_path = tmp_dir / "check_bin"

        # 1. Verified implementation examples
        for i in range(num_implement):
            gen = generators[i % len(generators)]
            spec = gen(rng, i)
            assert spec.fn_name not in FORBIDDEN_EVAL_NAMES, f"Leakage guard tripped: {spec.fn_name}"

            src_path = tmp_dir / f"{spec.fn_name}.rig"
            full_src = _build_file_text(spec, spec.body)
            src_path.write_text(full_src, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, src_path)
            comp = compile_rig(rigc, entry, bin_path, stack_guard=True)
            if not comp.ok:
                compile_failures += 1
                continue

            verified_specs.append(spec)
            ctx = _make_worker_context(spec, spec.stub_body, attempt=1)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            assistant_text = f"```rig\n{spec.body.strip()}\n```"
            records.append(
                {
                    "id": f"impl_{i}",
                    "kind": "implement",
                    "family": spec.family,
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": assistant_text}],
                }
            )

        # 2. Authentic compiler-error repair trajectories (verified through real rigc!)
        repair_count = 0
        for r_idx in range(num_repair * 2):
            if repair_count >= num_repair or not verified_specs:
                break
            spec = rng.choice(verified_specs)
            broken = _corrupt_for_compiler_repair(spec, rng)
            if not broken:
                continue

            src_path = tmp_dir / f"rep_{r_idx}.rig"
            broken_src = _build_file_text(spec, broken)
            src_path.write_text(broken_src, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, src_path)
            comp = compile_rig(rigc, entry, bin_path, stack_guard=True)
            if comp.ok or not comp.diagnostic:
                continue

            diag = comp.diagnostic
            fb = RepairFeedback(
                kind="compile_error",
                summary=f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}",
                diagnostic=diag,
                source_excerpt=comp.source_excerpt,
            )
            ctx = _make_worker_context(spec, broken, attempt=2, feedback=fb)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            assistant_text = f"```rig\n{spec.body.strip()}\n```"
            records.append(
                {
                    "id": f"repair_{repair_count}",
                    "kind": "repair",
                    "family": f"repair_{diag.get('err', 'err')}",
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": assistant_text}],
                }
            )
            repair_count += 1

        # 2b. Semantic oracle-mismatch repair trajectories (valid Rig with logic bug -> exact fix)
        sem_count = 0
        for s_idx in range(num_semantic_repair * 4):
            if sem_count >= num_semantic_repair or not verified_specs:
                break
            spec = rng.choice(verified_specs)
            sem = _corrupt_for_semantic_repair(spec, rng)
            if sem is None:
                continue
            broken_body, fb = sem
            ctx = _make_worker_context(spec, broken_body, attempt=2, feedback=fb)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            assistant_text = f"```rig\n{spec.body.strip()}\n```"
            records.append(
                {
                    "id": f"sem_repair_{sem_count}",
                    "kind": "repair",
                    "family": f"sem_repair_{spec.family}",
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": assistant_text}],
                }
            )
            sem_count += 1

    # 3. Clarification examples (balanced so model learns WHEN to clarify without false alarms)
    for c_idx in range(num_clarify):
        tag, params, ret, contract, question = _CLARIFY_TEMPLATES[c_idx % len(_CLARIFY_TEMPLATES)]
        fn_name = f"ambig_{tag}_{c_idx}"
        spec = SynthSpec(
            family=f"clarify_{tag}",
            fn_name=fn_name,
            params=params,
            ret=ret,
            effects=("pure",) if all(t != "ptr" for _, t in params) else ("no_syscall", "no_alloc", "leaf"),
            contract=contract,
            body=_default_stub(ret),
            stub_body=_default_stub(ret),
        )
        ctx = _make_worker_context(spec, spec.stub_body, attempt=1)
        msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
        records.append(
            {
                "id": f"clarify_{c_idx}",
                "kind": "clarify",
                "family": spec.family,
                "fn_name": fn_name,
                "messages": msgs + [{"role": "assistant", "content": f"CLARIFY: {question}"}],
            }
        )

    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    manifest = {
        "seed": seed,
        "prompt_version": prompt_version,
        "total_records": len(records),
        "implement_records": sum(1 for r in records if r["kind"] == "implement"),
        "repair_records": sum(1 for r in records if r["kind"] == "repair"),
        "clarify_records": sum(1 for r in records if r["kind"] == "clarify"),
        "compile_failures_skipped": compile_failures,
        "out_path": str(out_path),
    }
    (out_path.parent / f"{out_path.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
