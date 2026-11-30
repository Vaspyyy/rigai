#!/usr/bin/env python3
"""Build Corpus v2 (data/rig_sft_v3_diverse.jsonl): high-diversity, 100% rigc-verified, leak-free.

Combines:
1. Random compositional Rig SSA DAGs, branch/select trees, strided loops, memory loops,
   byte loops, f32/f32x4 ops, i32 ops, stdlib calls, and GPU `kernel fn`s with varied
   parameter names, SSA naming styles, and natural-language contract phrasings.
2. Authentic mined functions from ~/Projekte/rigc/{std,tests/rig,tests/std,tests/gpu,bench}
   (strictly filtered against FORBIDDEN_EVAL_NAMES).
3. Authentic compiler-error repairs (real `rigc` JSON diagnostics + excerpts) and
   authentic semantic-bug repairs (with real numeric failing input/expected/actual).
4. Balanced ambiguous-contract clarification vs unambiguous negative examples.
"""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper  # noqa: E402
from rigai.protocol import RepairFeedback  # noqa: E402
from rigai.rig_source import RigSourceError, parse_functions, sha256_text  # noqa: E402
from rigai.synth import (  # noqa: E402
    FORBIDDEN_EVAL_NAMES,
    SynthSpec,
    _CLARIFY_TEMPLATES,
    _build_file_text,
    _corrupt_for_compiler_repair,
    _default_stub,
    _make_worker_context,
)
from rigai.workers import PromptVersion, build_worker_messages  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Compositional Random Arithmetic & Bitwise Expression Tree Generator
# ---------------------------------------------------------------------------

def _gen_random_i64_dag(rng: random.Random, idx: int) -> tuple[SynthSpec, Callable[..., int]]:
    n_params = rng.choice([2, 3, 4])
    name_pools = [
        ["%a", "%b", "%c", "%d"],
        ["%x", "%y", "%z", "%w"],
        ["%p", "%q", "%r", "%s"],
        ["%u", "%v", "%k", "%m"],
    ]
    pnames = rng.choice(name_pools)[:n_params]
    params = [(p, "i64") for p in pnames]
    fn_name = f"expr_dag_{idx}"

    # Track symbolic expressions + exact Python evaluators
    env_expr: dict[str, str] = {p: p for p in pnames}
    env_fn: dict[str, Callable[[dict[str, int]], int]] = {
        p: (lambda d, _p=p: d[_p]) for p in pnames
    }
    defined = list(pnames)
    lines = ["entry:"]
    n_ops = rng.randint(3, 7)

    ops = [
        ("add.i64", "+", lambda a, b: a + b),
        ("sub.i64", "-", lambda a, b: a - b),
        ("mul.i64", "*", lambda a, b: a * b),
        ("and.i64", "&", lambda a, b: a & b),
        ("or.i64", "|", lambda a, b: a | b),
        ("xor.i64", "^", lambda a, b: a ^ b),
    ]
    tmp_prefix = rng.choice(["%t", "%v", "%n", "%tmp"])

    for step in range(n_ops):
        op_rig, op_sym, op_py = rng.choice(ops)
        lhs = rng.choice(defined)
        use_const = rng.random() < 0.45
        if use_const:
            if op_rig in ("and.i64", "or.i64", "xor.i64"):
                cval = rng.choice([1, 3, 7, 15, 31, 63, 255, 1023, 65535])
            elif op_rig == "mul.i64":
                cval = rng.choice([2, 3, 4, 5, 7, 8, 10, 12, 16, 32, 64, 100])
            else:
                cval = rng.randint(-50, 100)
            rhs_rig = f"{cval}:i64"
            rhs_expr = str(cval)
            rhs_fn = lambda _d, _c=cval: _c
        else:
            rhs = rng.choice(defined)
            rhs_rig = rhs
            rhs_expr = env_expr[rhs]
            rhs_fn = env_fn[rhs]

        out = f"{tmp_prefix}{step}"
        lines.append(f"  {out}: i64 = {op_rig} {lhs}, {rhs_rig}")
        env_expr[out] = f"({env_expr[lhs]} {op_sym} {rhs_expr})"
        lfn = env_fn[lhs]
        env_fn[out] = lambda d, _l=lfn, _r=rhs_fn, _op=op_py: _op(_l(d), _r(d))
        defined.append(out)

    # Optionally finish with a shift or select
    final_var = defined[-1]
    if rng.random() < 0.35:
        sh = rng.choice([1, 2, 3, 4, 8])
        sh_op, sh_sym = rng.choice([("shl.i64", "<<"), ("sar.i64", ">>")])
        out = f"{tmp_prefix}_sh"
        lines.append(f"  {out}: i64 = {sh_op} {final_var}, {sh}:i64")
        env_expr[out] = f"({env_expr[final_var]} {sh_sym} {sh})"
        lfn = env_fn[final_var]
        env_fn[out] = (
            (lambda d, _l=lfn, _s=sh: _l(d) << _s)
            if sh_op == "shl.i64"
            else (lambda d, _l=lfn, _s=sh: _l(d) >> _s)
        )
        final_var = out

    lines.append(f"  ret {final_var}")
    body = "\n".join(lines)
    formula = env_expr[final_var]
    phrasing = rng.choice(
        [
            f"Compute the signed i64 expression: {formula}. All intermediate operations use 64-bit wrapping integer arithmetic.",
            f"Return {formula} in signed i64 (where `>>` denotes arithmetic right shift `sar.i64`).",
            f"Evaluate and return the exact i64 formula: {formula}. No overflow checks are needed.",
        ]
    )
    spec = SynthSpec("rand_dag", fn_name, params, "i64", ("pure",), phrasing, body, _default_stub("i64"))
    return spec, lambda *args, _p=pnames, _f=env_fn[final_var]: _f(dict(zip(_p, args)))


def _gen_random_select_piecewise(rng: random.Random, idx: int) -> SynthSpec:
    p = rng.choice(["%x", "%v", "%val", "%n"])
    t1 = rng.randint(-50, 20)
    t2 = t1 + rng.randint(5, 80)
    v_lo, v_mid, v_hi = rng.randint(-20, 20), rng.randint(-20, 50), rng.randint(10, 100)
    fn = f"piecewise_{idx}"
    use_br = rng.random() < 0.45
    if use_br:
        body = (
            f"entry:\n"
            f"  %c1: bool = lt.i64 {p}, {t1}:i64\n"
            f"  br %c1, b_lo, chk2\n"
            f"b_lo:\n"
            f"  ret {v_lo}:i64\n"
            f"chk2:\n"
            f"  %c2: bool = le.i64 {p}, {t2}:i64\n"
            f"  br %c2, b_mid, b_hi\n"
            f"b_mid:\n"
            f"  ret {v_mid}:i64\n"
            f"b_hi:\n"
            f"  ret {v_hi}:i64"
        )
    else:
        body = (
            f"entry:\n"
            f"  %c1: bool = lt.i64 {p}, {t1}:i64\n"
            f"  %c2: bool = le.i64 {p}, {t2}:i64\n"
            f"  %m: i64 = select.i64 %c2, {v_mid}:i64, {v_hi}:i64\n"
            f"  %r: i64 = select.i64 %c1, {v_lo}:i64, %m\n"
            f"  ret %r"
        )
    contract = rng.choice(
        [
            f"Classify signed i64 {p}: return {v_lo} if {p} < {t1}, {v_mid} if {t1} <= {p} <= {t2}, else {v_hi}.",
            f"Piecewise step function on {p}: ({p} < {t1}) -> {v_lo}; ({p} <= {t2}) -> {v_mid}; otherwise -> {v_hi}.",
        ]
    )
    return SynthSpec("piecewise", fn, [(p, "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))


def _gen_random_loop_acc(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["arith_prog", "count_pred", "mem_filter_sum", "mem_transform", "byte_count_lt", "i32_loop", "f32_arr_sum"])
    eff_mem = ("no_syscall", "no_alloc", "leaf")

    if kind == "arith_prog":
        a, b = rng.randint(1, 7), rng.randint(-10, 15)
        step = rng.choice([1, 2, 3])
        fn = f"sum_affine_loop_{idx}"
        contract = (
            f"Sum ({a} * i + ({b})) for i starting at %start incrementing by {step} while i < %end "
            f"(exclusive upper bound; return 0:i64 if %start >= %end)."
        )
        body = (
            f"entry:\n"
            f"  %empty: bool = ge.i64 %start, %end\n"
            f"  br %empty, done(0:i64), loop(%start, 0:i64)\n"
            f"loop(%i: i64, %acc: i64):\n"
            f"  %ai: i64 = mul.i64 %i, {a}:i64\n"
            f"  %term: i64 = add.i64 %ai, {b}:i64\n"
            f"  %acc2: i64 = add.i64 %acc, %term\n"
            f"  %i2: i64 = add.i64 %i, {step}:i64\n"
            f"  %more: bool = lt.i64 %i2, %end\n"
            f"  br %more, loop(%i2, %acc2), done(%acc2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("rand_loop", fn, [("%start", "i64"), ("%end", "i64")], "i64", ("pure",), contract, body, _default_stub("i64"))

    if kind == "count_pred":
        cmp_rig, cmp_txt = rng.choice([("gt.i64", ">"), ("ge.i64", ">="), ("lt.i64", "<"), ("ne.i64", "!=")])
        fn = f"arr_count_cmp_{idx}"
        contract = f"Count elements in i64 array %buf of length %len satisfying buf[i] {cmp_txt} %thresh (0:i64 if %len <= 0)."
        body = (
            f"entry:\n"
            f"  %empty: bool = le.i64 %len, 0:i64\n"
            f"  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            f"loop(%i: i64, %cnt: i64):\n"
            f"  %off: i64 = mul.i64 %i, 8:i64\n"
            f"  %p: ptr = ptradd.ptr %buf, %off\n"
            f"  %v: i64 = load.i64 %p\n"
            f"  %ok: bool = {cmp_rig} %v, %thresh\n"
            f"  %inc: i64 = zext.i64 %ok\n"
            f"  %cnt2: i64 = add.i64 %cnt, %inc\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, %len\n"
            f"  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("rand_mem", fn, [("%buf", "ptr"), ("%len", "i64"), ("%thresh", "i64")], "i64", eff_mem, contract, body, _default_stub("i64"))

    if kind == "mem_filter_sum":
        fn = f"sum_above_{idx}"
        contract = "Sum all elements in i64 array %a of length %n that are strictly greater than %cut (0:i64 if %n <= 0)."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            "loop(%i: i64, %s: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %a, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %keep: bool = gt.i64 %v, %cut\n"
            "  %addv: i64 = select.i64 %keep, %v, 0:i64\n"
            "  %s2: i64 = add.i64 %s, %addv\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %s2), done(%s2)\n"
            "done(%r: i64):\n"
            "  ret %r"
        )
        return SynthSpec("rand_mem", fn, [("%a", "ptr"), ("%n", "i64"), ("%cut", "i64")], "i64", eff_mem, contract, body, _default_stub("i64"))

    if kind == "mem_transform":
        fn = f"affine_inplace_{idx}"
        contract = "Transform each of the %n i64 elements at %arr in place: arr[i] = arr[i] * %scale + %bias. Do nothing when %n <= 0."
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done, loop(0:i64)\n"
            "loop(%i: i64):\n"
            "  %off: i64 = mul.i64 %i, 8:i64\n"
            "  %p: ptr = ptradd.ptr %arr, %off\n"
            "  %v: i64 = load.i64 %p\n"
            "  %mv: i64 = mul.i64 %v, %scale\n"
            "  %nv: i64 = add.i64 %mv, %bias\n"
            "  store.i64 %p, %nv\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2), done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("rand_mem", fn, [("%arr", "ptr"), ("%n", "i64"), ("%scale", "i64"), ("%bias", "i64")], "void", eff_mem, contract, body, _default_stub("void"))

    if kind == "byte_count_lt":
        fn = f"count_ascii_range_{idx}"
        lo_b, hi_b = rng.choice([(65, 90), (97, 122), (48, 57), (32, 126)])
        contract = (
            f"Count bytes in buffer %p of length %n (using `load8.i64`) whose unsigned byte value "
            f"lies in [{lo_b}, {hi_b}] inclusive (return 0:i64 if %n <= 0)."
        )
        body = (
            f"entry:\n"
            f"  %empty: bool = le.i64 %n, 0:i64\n"
            f"  br %empty, done(0:i64), loop(0:i64, 0:i64)\n"
            f"loop(%i: i64, %cnt: i64):\n"
            f"  %q: ptr = ptradd.ptr %p, %i\n"
            f"  %b: i64 = load8.i64 %q\n"
            f"  %g0: bool = ge.i64 %b, {lo_b}:i64\n"
            f"  %l1: bool = le.i64 %b, {hi_b}:i64\n"
            f"  %ok: bool = and.bool %g0, %l1\n"
            f"  %inc: i64 = zext.i64 %ok\n"
            f"  %cnt2: i64 = add.i64 %cnt, %inc\n"
            f"  %i2: i64 = add.i64 %i, 1:i64\n"
            f"  %more: bool = lt.i64 %i2, %n\n"
            f"  br %more, loop(%i2, %cnt2), done(%cnt2)\n"
            f"done(%r: i64):\n"
            f"  ret %r"
        )
        return SynthSpec("rand_bytes", fn, [("%p", "ptr"), ("%n", "i64")], "i64", eff_mem, contract, body, _default_stub("i64"))

    if kind == "i32_loop":
        fn = f"hash_i32_arr_{idx}"
        contract = (
            "Compute a wrapping 32-bit hash over %n i32 elements at %p (4 bytes each): start %h = 2166136261:i32 "
            "(or -2128831035:i32), and for each element do h = (h ^ v) * 16777619:i32. Return 0:i32 if %n <= 0."
        )
        body = (
            "entry:\n"
            "  %empty: bool = le.i64 %n, 0:i64\n"
            "  br %empty, done(0:i32), loop(0:i64, -2128831035:i32)\n"
            "loop(%i: i64, %h: i32):\n"
            "  %off: i64 = mul.i64 %i, 4:i64\n"
            "  %q: ptr = ptradd.ptr %p, %off\n"
            "  %v: i32 = load.i32 %q\n"
            "  %x: i32 = xor.i32 %h, %v\n"
            "  %h2: i32 = mul.i32 %x, 16777619:i32\n"
            "  %i2: i64 = add.i64 %i, 1:i64\n"
            "  %more: bool = lt.i64 %i2, %n\n"
            "  br %more, loop(%i2, %h2), done(%h2)\n"
            "done(%r: i32):\n"
            "  ret %r"
        )
        return SynthSpec("rand_i32", fn, [("%p", "ptr"), ("%n", "i64")], "i32", eff_mem, contract, body, _default_stub("i32"))

    fn = f"sum_f32_arr_{idx}"
    contract = "Return the sum of %n contiguous f32 values at %p (4 bytes each), or 0.0:f32 if %n <= 0."
    body = (
        "entry:\n"
        "  %empty: bool = le.i64 %n, 0:i64\n"
        "  br %empty, done(0.0:f32), loop(0:i64, 0.0:f32)\n"
        "loop(%i: i64, %acc: f32):\n"
        "  %off: i64 = mul.i64 %i, 4:i64\n"
        "  %q: ptr = ptradd.ptr %p, %off\n"
        "  %v: f32 = load.f32 %q\n"
        "  %acc2: f32 = add.f32 %acc, %v\n"
        "  %i2: i64 = add.i64 %i, 1:i64\n"
        "  %more: bool = lt.i64 %i2, %n\n"
        "  br %more, loop(%i2, %acc2), done(%acc2)\n"
        "done(%r: f32):\n"
        "  ret %r"
    )
    return SynthSpec("rand_f32", fn, [("%p", "ptr"), ("%n", "i64")], "f32", eff_mem, contract, body, _default_stub("f32"))


def _gen_simd_and_kernel(rng: random.Random, idx: int) -> SynthSpec:
    kind = rng.choice(["vec4_scale_add", "vec4_len3", "vec4_cross", "kernel_bias", "kernel_sq", "kernel_clamp_f32"])
    if kind == "vec4_scale_add":
        fn = f"vec4_fma_s_{idx}"
        contract = "Compute a * splat.f32x4(%s) + b on f32x4 vectors %a, %b and scalar f32 %s."
        body = (
            "entry:\n"
            "  %vs: f32x4 = splat.f32x4 %s\n"
            "  %r: f32x4 = fma.f32x4 %a, %vs, %b\n"
            "  ret %r"
        )
        return SynthSpec("simd", fn, [("%a", "f32x4"), ("%b", "f32x4"), ("%s", "f32")], "f32x4", ("pure",), contract, body, "entry:\n  ret %a")

    if kind == "vec4_len3":
        fn = f"vec3_len_{idx}"
        contract = "Return the 3D Euclidean length of the xyz lanes of f32x4 %v using `length3.f32`."
        body = "entry:\n  %r: f32 = length3.f32 %v\n  ret %r"
        return SynthSpec("simd", fn, [("%v", "f32x4")], "f32", ("pure",), contract, body, _default_stub("f32"))

    if kind == "vec4_cross":
        fn = f"vec3_cross_{idx}"
        contract = "Return the 3D cross product of f32x4 %a and %b using `cross3.f32x4`."
        body = "entry:\n  %r: f32x4 = cross3.f32x4 %a, %b\n  ret %r"
        return SynthSpec("simd", fn, [("%a", "f32x4"), ("%b", "f32x4")], "f32x4", ("pure",), contract, body, "entry:\n  ret %a")

    if kind == "kernel_bias":
        fn = f"k_bias_f32_{idx}"
        contract = (
            "GPU `kernel fn`: get `%i: i64 = global_id 0:i64`. If `%i < %n`, add %bias to "
            "4-byte f32 element buf[i] in place."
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
            "  %r: f32 = add.f32 %v, %bias\n"
            "  store.f32 %p, %r\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("gpu_kernel", fn, [("%buf", "ptr"), ("%bias", "f32"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True)

    if kind == "kernel_sq":
        fn = f"k_square_f32_{idx}"
        contract = (
            "GPU `kernel fn`: get `%i: i64 = global_id 0:i64`. If `%i < %n`, store "
            "in[i] * in[i] into out[i] (4-byte f32 elements)."
        )
        body = (
            "entry:\n"
            "  %i: i64 = global_id 0:i64\n"
            "  %in: bool = lt.i64 %i, %n\n"
            "  br %in, body, done\n"
            "body:\n"
            "  %o: i64 = mul.i64 %i, 4:i64\n"
            "  %pi: ptr = ptradd.ptr %src, %o\n"
            "  %po: ptr = ptradd.ptr %dst, %o\n"
            "  %v: f32 = load.f32 %pi\n"
            "  %r: f32 = mul.f32 %v, %v\n"
            "  store.f32 %po, %r\n"
            "  br done\n"
            "done:\n"
            "  ret"
        )
        return SynthSpec("gpu_kernel", fn, [("%src", "ptr"), ("%dst", "ptr"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True)

    fn = f"k_clamp01_f32_{idx}"
    contract = (
        "GPU `kernel fn`: get `%i: i64 = global_id 0:i64`. If `%i < %n`, clamp 4-byte f32 "
        "element buf[i] in place to [0.0, 1.0] using `max.f32` and `min.f32`."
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
        "  %lo: f32 = max.f32 %v, 0.0:f32\n"
        "  %r: f32 = min.f32 %lo, 1.0:f32\n"
        "  store.f32 %p, %r\n"
        "  br done\n"
        "done:\n"
        "  ret"
    )
    return SynthSpec("gpu_kernel", fn, [("%buf", "ptr"), ("%n", "i64")], "void", (), contract, body, _default_stub("void"), is_kernel=True)


# ---------------------------------------------------------------------------
# 2. Mine real idiomatic functions from ~/Projekte/rigc for repair & style diversity
# ---------------------------------------------------------------------------

def _mine_rigc_repair_examples(
    rigc_repo: Path,
    rigc_bin: Path,
    rng: random.Random,
    prompt_version: PromptVersion,
    max_examples: int = 400,
) -> list[dict[str, Any]]:
    """Mine real functions from rigc std/tests/bench, corrupt them, run real rigc, and pair with exact fix."""
    candidates: list[tuple[Path, str, Any]] = []
    for sub in ("std", "tests/rig", "bench"):
        d = rigc_repo / sub
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.rig")):
            try:
                src = f.read_text(encoding="utf-8")
                fns = parse_functions(src)
            except Exception:
                continue
            for name, fn in fns.items():
                if name == "main" or name in FORBIDDEN_EVAL_NAMES:
                    continue
                if len(fn.body.splitlines()) > 40 or len(fn.body.splitlines()) < 3:
                    continue
                if fn.is_kernel:
                    continue
                candidates.append((f, src, fn))

    rng.shuffle(candidates)
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rigai_mine_") as tmp:
        tmp_dir = Path(tmp)
        bin_path = tmp_dir / "b"
        for idx, (orig_path, src, fn) in enumerate(candidates):
            if len(out) >= max_examples:
                break
            body = fn.body.strip("\n")
            lines = body.splitlines()
            # Apply one authentic corruption
            broken: str | None = None
            mode = rng.choice(["undef", "bad_lit", "redefined"])
            if mode == "bad_lit":
                for i, ln in enumerate(lines):
                    if ":i64" in ln:
                        cp = list(lines)
                        cp[i] = ln.replace(":i64", "", 1)
                        broken = "\n".join(cp)
                        break
            elif mode == "undef":
                for i, ln in enumerate(lines):
                    if ln.startswith("  %") and " = " in ln:
                        l, r = ln.split(" = ", 1)
                        if "%" in r:
                            cp = list(lines)
                            cp[i] = l + " = " + r.replace("%", "%bad_", 1)
                            broken = "\n".join(cp)
                            break
            elif mode == "redefined":
                # Find first %param name from header
                m = re.search(r"(%[A-Za-z0-9_]+):\s*(i64|i32|f32|f64|bool|ptr)", fn.header)
                if m:
                    pname, ptype = m.group(1), m.group(2)
                    for i, ln in enumerate(lines):
                        if ln.startswith("  %") and f": {ptype} = " in ln:
                            rhs = ln.split(" = ", 1)[1]
                            cp = list(lines)
                            cp[i] = f"  {pname}: {ptype} = {rhs}"
                            broken = "\n".join(cp)
                            break
            if not broken or broken == body:
                continue

            patched_broken = src[: fn.body_open + 1] + "\n" + broken + "\n" + src[fn.body_close :]
            p = tmp_dir / orig_path.name
            p.write_text(patched_broken, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, p)
            comp = compile_rig(rigc_bin, entry, bin_path, stack_guard=True)
            if comp.ok or not comp.diagnostic:
                continue

            diag = comp.diagnostic
            fb = RepairFeedback(
                kind="compile_error",
                summary=f"rigc rejected patch with '{diag.get('err')}' at line {diag.get('line')}",
                diagnostic=diag,
                source_excerpt=comp.source_excerpt,
            )
            broken_fn_text = fn.header + "\n" + broken + "\n}"
            from rigai.protocol import AcceptanceSpec, ScopeSpec, SourceIdentity, WorkOrder, WorkerContext

            wo = WorkOrder(
                order_id=f"mine_{orig_path.stem}_{fn.name}_{idx}",
                source=SourceIdentity("rigc-mined", "f51bb95", orig_path.name, fn.name, sha256_text(patched_broken)),
                scope=ScopeSpec(fn.name, fn.params, fn.ret, fn.effects),
                contract=f"Repair `{fn.name}` so it compiles cleanly under rigc while preserving its intended logic.",
                acceptance=AcceptanceSpec("rigc-compile", "Must compile with zero errors."),
            )
            ctx = WorkerContext(
                work_order=wo,
                target_header=fn.header,
                current_function_source=broken_fn_text,
                neighbor_sources=(),
                helper_signatures=(),
                attempt=2,
                feedback=fb,
            )
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            out.append(
                {
                    "id": f"mined_repair_{len(out)}",
                    "kind": "repair",
                    "family": f"mined_{diag.get('err', 'err')}",
                    "fn_name": fn.name,
                    "messages": msgs + [{"role": "assistant", "content": f"```rig\n{body}\n```"}],
                }
            )
    return out


def main() -> int:
    rng = random.Random(2026)
    rigc_bin = default_rigc_bin()
    rigc_repo = rigc_bin.resolve().parent.parent
    prompt_version: PromptVersion = "nano"
    out_path = ROOT / "data" / "rig_sft_v3_diverse.jsonl"

    # Start with base verified procedural corpus (v2_nano)
    from rigai.synth import generate_verified_corpus

    base_path = ROOT / "data" / "_tmp_base_v3.jsonl"
    m_base = generate_verified_corpus(
        num_implement=1400,
        num_repair=500,
        num_semantic_repair=300,
        num_clarify=220,
        seed=101,
        prompt_version=prompt_version,
        out_path=base_path,
    )
    records = [json.loads(ln) for ln in base_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_path.unlink()

    # Add high-diversity compositional DAGs, piecewise, random loops, SIMD/kernels
    extra_specs: list[SynthSpec] = []
    for i in range(600):
        spec, _ = _gen_random_i64_dag(rng, i)
        extra_specs.append(spec)
    for i in range(250):
        extra_specs.append(_gen_random_select_piecewise(rng, i))
    for i in range(700):
        extra_specs.append(_gen_random_loop_acc(rng, i))
    for i in range(250):
        extra_specs.append(_gen_simd_and_kernel(rng, i))

    verified_extra: list[SynthSpec] = []
    skipped = 0
    with tempfile.TemporaryDirectory(prefix="rigai_v3_") as tmp:
        tmp_dir = Path(tmp)
        bin_path = tmp_dir / "b"
        for idx, spec in enumerate(extra_specs):
            assert spec.fn_name not in FORBIDDEN_EVAL_NAMES
            p = tmp_dir / f"{spec.fn_name}.rig"
            p.write_text(_build_file_text(spec, spec.body), encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, p)
            comp = compile_rig(rigc_bin, entry, bin_path, stack_guard=True)
            if not comp.ok:
                skipped += 1
                continue
            verified_extra.append(spec)
            ctx = _make_worker_context(spec, spec.stub_body, attempt=1)
            msgs = build_worker_messages(ctx, raw_output=False, prompt_version=prompt_version)
            records.append(
                {
                    "id": f"v3_impl_{idx}",
                    "kind": "implement",
                    "family": spec.family,
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": f"```rig\n{spec.body.strip()}\n```"}],
                }
            )

        # Also generate compiler-repair pairs from the diverse compositional specs
        rep_extra = 0
        for r_idx in range(800):
            if rep_extra >= 350 or not verified_extra:
                break
            spec = rng.choice(verified_extra)
            broken = _corrupt_for_compiler_repair(spec, rng)
            if not broken:
                continue
            p = tmp_dir / f"v3rep_{r_idx}.rig"
            p.write_text(_build_file_text(spec, broken), encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, p)
            comp = compile_rig(rigc_bin, entry, bin_path, stack_guard=True)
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
            records.append(
                {
                    "id": f"v3_rep_{rep_extra}",
                    "kind": "repair",
                    "family": f"v3_rep_{diag.get('err', 'err')}",
                    "fn_name": spec.fn_name,
                    "messages": msgs + [{"role": "assistant", "content": f"```rig\n{spec.body.strip()}\n```"}],
                }
            )
            rep_extra += 1

    # Add authentic mined rigc std/tests/bench repair pairs
    mined = _mine_rigc_repair_examples(rigc_repo, rigc_bin, rng, prompt_version, max_examples=300)
    records.extend(mined)

    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    manifest = {
        "base_manifest": m_base,
        "extra_verified": len(verified_extra),
        "extra_skipped": skipped,
        "extra_repairs": rep_extra,
        "mined_rigc_repairs": len(mined),
        "total_records": len(records),
        "out_path": str(out_path),
    }
    (out_path.parent / "rig_sft_v3_diverse_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
