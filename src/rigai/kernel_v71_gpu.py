"""`v7.1-Kernel` families: Vulkan 1.2 `kernel fn`s (category `gpu_vulkan`).

Every kernel here is compiled with `rigc --spirv`, validated by `spirv-val --target-env
vulkan1.2` and executed on the CPU through `std/kcpu.rig` `cpu_dispatch` (subgroup size 32,
barriers and shared memory emulated). No GPU is touched.

Kernel parameters are `ptr` / `i64` only; an `f32` constant arrives as its raw IEEE bits in an
`i64` and is recovered with `bitcast.f32`.
"""

from __future__ import annotations

import math
import random

from rigai.kernel_v71_core import (
    GUARD_BYTE_NEG,
    Brief,
    Driver,
    FamilyDef,
    KernelProblemSpecV71,
    f32_bits,
    guard_value,
    make_spec,
    pick_aliases,
    pk_f16,
    pk_f32,
    pk_i64,
    pk_u32,
    pk_u8,
    r16,
    r32,
    rand_f16,
    rand_f32,
)

_MATH = ("std/math.rig",)
_T_GPU = ("gpu_kernel_isa", "global_id_bounds_guard")
_T_SG = _T_GPU + ("group_shared_hallucination", "sg_id_operand_hallucination", "subgroup_lds_barrier")
_T_HALF = _T_GPU + ("f16_vector_type_hallucination",)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# 1. gpu_vec4_act: f32x4 element-wise fused activations
# ---------------------------------------------------------------------------

def gen_gpu_vec4_act(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("axpb_relu", "gated_sigmoid", "exp_decay", "fma_clamp")[idx % 4]
    n4 = rng.choice((37, 70, 90))
    n = n4 * 4
    x = rand_f32(rng, n, -2.0, 2.0)
    fn_name = f"{rng.choice(('gpu_vec4', 'gpu_quad_act', 'gpu_simd4'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, kernel=True, imports=_MATH)
    head = """entry:
  %gid: i64 = global_id 0:i64
  %oob: bool = ge.i64 %gid, %n4
  br %oob, done, work
work:
  %off: i64 = shl.i64 %gid, 4:i64
  %xp: ptr = ptradd.ptr %x, %off
  %xv: f32x4 = load.f32x4 %xp"""
    tail = """  %op: ptr = ptradd.ptr %out, %off
  store.f32x4 %op, %y
  br done
done:
  ret"""
    common_layout = (
        "`%x` and `%out` are `f32` buffers of 4 * `%n4` elements, 16-byte aligned; thread g owns elements 4g .. 4g+3 (byte offset 16 * g)",
        "one thread per group of 4 floats: g = `global_id 0:i64`",
    )
    edge = ("a thread with g >= `%n4` must return without reading or writing (the dispatch is rounded up to whole workgroups of 64)",)
    lanes = lambda src, pre: "\n".join(f"  %{pre}{k}: f32 = extract.f32 {src}, {k}:i64" for k in range(4))  # noqa: E731

    if variant == "axpb_relu":
        a, b = r32(round(rng.uniform(-2.0, 2.0), 2)), r32(round(rng.uniform(-1.0, 1.0), 2))
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n4", "i64"), ("%a_bits", "i64"), ("%b_bits", "i64")]
        body = f"""{head}
  %a: f32 = bitcast.f32 %a_bits
  %b: f32 = bitcast.f32 %b_bits
  %av: f32x4 = splat.f32x4 %a
  %bv: f32x4 = splat.f32x4 %b
  %t: f32x4 = fma.f32x4 %xv, %av, %bv
  %z: f32x4 = splat.f32x4 0.0:f32
  %y: f32x4 = max.f32x4 %t, %z
{tail}"""
        exp = [max(v * a + b, 0.0) for v in x]
        brief = Brief(
            summary="Vulkan kernel: fused scale-shift-ReLU over an `f32` buffer, four elements per thread",
            formula="`%out`[i] = max(`%x`[i] * a + b, 0) with a = the `f32` whose bits are `%a_bits` and b = the `f32` whose bits are `%b_bits`",
            layout=common_layout + ("`%a_bits` and `%b_bits` are `i64` values holding raw IEEE-754 single bits",),
            steps=(
                "read the thread index and return early when it is out of range",
                "load 4 floats with `load.f32x4`",
                "recover a and b with `bitcast.f32` and broadcast them with `splat.f32x4`",
                "compute `fma.f32x4 x, a, b`, clamp below at zero with `max.f32x4` against a splatted 0.0, and `store.f32x4`",
            ),
            edges=edge,
            result="The kernel returns nothing: `%out`[0 .. 4 * `%n4` - 1] is written",
            isa=("vector ops only: `load.f32x4`, `fma.f32x4`, `max.f32x4`, `store.f32x4`", "kernel params cannot be `f32`: constants come as bits and need `bitcast.f32`"),
        )
        extra_bufs: list[bytes] = []
        tail_args: list[str | int] = [n4, f32_bits(a), f32_bits(b)]
    elif variant == "gated_sigmoid":
        g = rand_f32(rng, n, -3.0, 3.0)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%g", "ptr"), ("%n4", "i64")]
        exps = "\n".join(f"  %m{k}: f32 = sub.f32 0.0:f32, %g{k}\n  %e{k}: f32 = exp.f32 %m{k}" for k in range(4))
        body = f"""{head}
  %gp: ptr = ptradd.ptr %g, %off
  %gv: f32x4 = load.f32x4 %gp
{lanes("%gv", "g")}
{exps}
  %ev: f32x4 = vec4.f32x4 %e0, %e1, %e2, %e3
  %one: f32x4 = splat.f32x4 1.0:f32
  %den: f32x4 = add.f32x4 %ev, %one
  %y: f32x4 = div.f32x4 %xv, %den
{tail}"""
        exp = [v / (1.0 + math.exp(-t)) for v, t in zip(x, g)]
        brief = Brief(
            summary="Vulkan kernel: sigmoid-gated copy, four elements per thread",
            formula="`%out`[i] = `%x`[i] * sigmoid(`%g`[i]) = `%x`[i] / (1 + exp(-`%g`[i]))",
            layout=common_layout + ("`%g` is the gate buffer, same shape and alignment as `%x`",),
            steps=(
                "read the thread index and return early when it is out of range",
                "load 4 inputs and 4 gates with `load.f32x4`",
                "`exp.f32` is scalar: `extract.f32` each gate lane, negate it, exponentiate, and rebuild a vector with `vec4.f32x4`",
                "add a splatted 1.0, divide the inputs by it with `div.f32x4`, and `store.f32x4`",
            ),
            edges=edge,
            result="The kernel returns nothing: `%out`[0 .. 4 * `%n4` - 1] is written",
            isa=("there is no vector `exp`: go through `extract.f32`, `exp.f32` and `vec4.f32x4`",),
        )
        extra_bufs = [pk_f32(g)]
        tail_args = [n4]
    elif variant == "exp_decay":
        k = r32(round(rng.uniform(0.2, 1.5), 2))
        t = rand_f32(rng, n, 0.0, 3.0)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%t", "ptr"), ("%n4", "i64"), ("%k_bits", "i64")]
        exps = "\n".join(f"  %a{j}: f32 = mul.f32 %t{j}, %nk\n  %e{j}: f32 = exp.f32 %a{j}" for j in range(4))
        body = f"""{head}
  %tp: ptr = ptradd.ptr %t, %off
  %tv: f32x4 = load.f32x4 %tp
  %k: f32 = bitcast.f32 %k_bits
  %nk: f32 = sub.f32 0.0:f32, %k
{lanes("%tv", "t")}
{exps}
  %ev: f32x4 = vec4.f32x4 %e0, %e1, %e2, %e3
  %y: f32x4 = mul.f32x4 %xv, %ev
{tail}"""
        exp = [v * math.exp(-k * tt) for v, tt in zip(x, t)]
        brief = Brief(
            summary="Vulkan kernel: exponential decay of an `f32` buffer by per-element ages, four elements per thread",
            formula="`%out`[i] = `%x`[i] * exp(-k * `%t`[i]) with k = the `f32` whose bits are `%k_bits`",
            layout=common_layout + ("`%t` is the age buffer, same shape and alignment as `%x`", "`%k_bits` is an `i64` holding raw IEEE-754 single bits"),
            steps=(
                "read the thread index and return early when it is out of range",
                "load 4 inputs and 4 ages with `load.f32x4`; recover k with `bitcast.f32` and negate it",
                "per lane: `extract.f32` the age, multiply by -k, `exp.f32`; rebuild the factor vector with `vec4.f32x4`",
                "multiply with `mul.f32x4` and `store.f32x4`",
            ),
            edges=edge,
            result="The kernel returns nothing: `%out`[0 .. 4 * `%n4` - 1] is written",
            isa=("there is no vector `exp`: go through `extract.f32`, `exp.f32` and `vec4.f32x4`", "kernel params cannot be `f32`: k comes as bits"),
        )
        extra_bufs = [pk_f32(t)]
        tail_args = [n4, f32_bits(k)]
    else:
        lo, hi = r32(round(rng.uniform(-1.5, -0.2), 2)), r32(round(rng.uniform(0.2, 1.5), 2))
        w = rand_f32(rng, n, -1.5, 1.5)
        b = rand_f32(rng, n, -1.0, 1.0)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%w", "ptr"), ("%b", "ptr"), ("%n4", "i64"), ("%lo_bits", "i64"), ("%hi_bits", "i64")]
        body = f"""{head}
  %wp: ptr = ptradd.ptr %w, %off
  %wv: f32x4 = load.f32x4 %wp
  %bp: ptr = ptradd.ptr %b, %off
  %bv: f32x4 = load.f32x4 %bp
  %t: f32x4 = fma.f32x4 %xv, %wv, %bv
  %lo: f32 = bitcast.f32 %lo_bits
  %hi: f32 = bitcast.f32 %hi_bits
  %lov: f32x4 = splat.f32x4 %lo
  %hiv: f32x4 = splat.f32x4 %hi
  %c: f32x4 = max.f32x4 %t, %lov
  %y: f32x4 = min.f32x4 %c, %hiv
{tail}"""
        exp = [min(max(v * ww + bb, lo), hi) for v, ww, bb in zip(x, w, b)]
        brief = Brief(
            summary="Vulkan kernel: element-wise multiply-add followed by a hard clamp, four elements per thread",
            formula="`%out`[i] = min(max(`%x`[i] * `%w`[i] + `%b`[i], lo), hi), lo / hi = the `f32` values whose bits are `%lo_bits` / `%hi_bits`",
            layout=common_layout + ("`%w` and `%b` have the same shape and alignment as `%x`", "`%lo_bits` and `%hi_bits` are `i64` values holding raw IEEE-754 single bits"),
            steps=(
                "read the thread index and return early when it is out of range",
                "load 4 elements of `%x`, `%w` and `%b` with `load.f32x4` and combine them with `fma.f32x4 x, w, b`",
                "recover lo and hi with `bitcast.f32` and broadcast them with `splat.f32x4`",
                "clamp with `max.f32x4` (lower bound) then `min.f32x4` (upper bound) and `store.f32x4`",
            ),
            edges=edge,
            result="The kernel returns nothing: `%out`[0 .. 4 * `%n4` - 1] is written",
            isa=("vector ops only: `load.f32x4`, `fma.f32x4`, `max.f32x4`, `min.f32x4`, `store.f32x4`",),
        )
        extra_bufs = [pk_f32(w), pk_f32(b)]
        tail_args = [n4, f32_bits(lo), f32_bits(hi)]

    # The buffer ends exactly at 4 * n4 floats: the thread with g == n4 would write into the guard.
    pout = drv.zeros(n * 4)
    # Negative poison after the input: whatever the stray thread computes from it differs from the guard.
    px = drv.ro(pk_f32(x), poison=GUARD_BYTE_NEG)
    extras = [drv.ro(raw) for raw in extra_bufs]
    drv.dispatch([pout, px, *extras, *tail_args], _ceil_div(n4, 64))
    drv.dump(pout, "f32", exp)
    aliases = {"%x": ("%x", "%src", "%inp"), "%out": ("%out", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv, is_kernel=True, workgroup=(64, 1, 1),
        acceptance=f"spirv-val (vulkan1.2) + cpu_dispatch on {n} floats; the guard bytes after the buffer must be untouched.",
    )


# ---------------------------------------------------------------------------
# 2. gpu_sg_lds_norm: subgroup + LDS workgroup reductions that feed a normalisation
# ---------------------------------------------------------------------------

_LDS4 = """  %p0: f32 = lds_load.f32 {b0}:i32
  %p1: f32 = lds_load.f32 {b1}:i32
  %p2: f32 = lds_load.f32 {b2}:i32
  %p3: f32 = lds_load.f32 {b3}:i32"""


def gen_gpu_sg_lds_norm(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("maxabs_scale", "minmax_rescale", "wg_softmax")[idx % 3]
    n = rng.choice((128, 256, 384))
    fn_name = f"{rng.choice(('gpu_wg', 'gpu_lds', 'gpu_subgroup'))}_{variant}_{idx}"

    def dataset(hi_sg: int, lo_sg: int) -> list[float]:
        """Random values with the global maximum planted in subgroup `hi_sg` and the minimum in `lo_sg`.

        Element i belongs to subgroup (i % 128) / 32. Two datasets with the extremes in different
        subgroups make every one of the four LDS slots decide a result at least once.
        """
        vals = rand_f32(rng, n, -3.0, 3.0)
        vals[hi_sg * 32 + 7] = 6.5 if variant != "wg_softmax" else 150.0
        vals[lo_sg * 32 + 9] = -7.5 if variant != "wg_softmax" else -120.0
        return vals

    datasets = [dataset(1, 3), dataset(2, 0)]
    if variant == "wg_softmax":
        # Planted extremes make one element carry all the weight; ordinary logits check the sums.
        datasets.append(rand_f32(rng, n, -3.0, 3.0))
    drv = Driver(fn_name, fn_name, kernel=True, imports=_MATH)
    params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")]
    wg_layout = (
        "one workgroup of 128 threads (`workgroup [128, 1, 1]`) = 4 subgroups of 32 lanes; thread `local_id 0:i64` = L handles elements L, L + 128, L + 256, ... below `%n`",
        "`%x` and `%out` are `f32` arrays of `%n` elements; `%n` is a positive multiple of 128",
    )
    sg_isa = (
        "`sg_id` and `sg_lane` take NO operand and yield `i32`",
        "workgroup-shared memory is reached only with `lds_store.f32 OFFSET:i32, value` and `lds_load.f32 OFFSET:i32` (byte offsets); there is no `group_shared` instruction",
        "`barrier` must run in every thread between the LDS writes and the LDS reads",
    )

    if variant == "maxabs_scale":
        shared = 16
        body = f"""entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  br mchk(%lid, 0.0:f32)
mchk(%i: i64, %m: f32):
  %more: bool = lt.i64 %i, %n
  br %more, mbody(%i, %m), mred(%m)
mbody(%ib: i64, %mb: f32):
  %xp: ptr = elem_ptr.f32 %x, %ib
  %v: f32 = load.f32 %xp
  %av: f32 = abs.f32 %v
  %m2: f32 = max.f32 %mb, %av
  %i2: i64 = add.i64 %ib, 128:i64
  br mchk(%i2, %m2)
mred(%part: f32):
  %sgm: f32 = sg_max.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st(%sgm), sync
st(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync
sync:
  barrier
{_LDS4.format(b0=0, b1=4, b2=8, b3=12)}
  %m01: f32 = max.f32 %p0, %p1
  %m23: f32 = max.f32 %p2, %p3
  %gm: f32 = max.f32 %m01, %m23
  %safe: f32 = max.f32 %gm, 1e-20:f32
  %inv: f32 = div.f32 1.0:f32, %safe
  br wchk(%lid)
wchk(%j: i64):
  %wm: bool = lt.i64 %j, %n
  br %wm, wbody(%j), done
wbody(%jb: i64):
  %xjp: ptr = elem_ptr.f32 %x, %jb
  %xj: f32 = load.f32 %xjp
  %y: f32 = mul.f32 %xj, %inv
  %ojp: ptr = elem_ptr.f32 %out, %jb
  store.f32 %ojp, %y
  %j2: i64 = add.i64 %jb, 128:i64
  br wchk(%j2)
done:
  ret"""
        def ref(x: list[float]) -> list[float]:
            gm = max(abs(v) for v in x)
            return [v / gm for v in x]

        brief = Brief(
            summary="Vulkan workgroup kernel: scale a vector by its largest absolute value, found with a subgroup reduction and workgroup-shared memory",
            formula="`%out`[i] = `%x`[i] / max(M, 1e-20), M = max over j of |`%x`[j]|",
            layout=wg_layout + ("`shared [16]`: four `f32` slots, slot s at byte offset 4 * s holds the maximum of subgroup s",),
            steps=(
                "each thread folds |x| over its own strided elements into a local maximum (start at 0.0)",
                "`sg_max.f32` combines the 32 lanes of a subgroup; lane 0 of each subgroup stores the result at LDS byte offset 4 * `sg_id`",
                "`barrier`, then every thread loads the 4 slots and takes their maximum",
                "each thread writes its strided elements multiplied by 1 / max(M, 1e-20)",
            ),
            edges=("the loops are strided by 128, so a thread whose first index is already >= `%n` does nothing in them but still runs the subgroup op and the barrier",),
            result="The kernel returns nothing: `%out`[0 .. `%n`-1] is written",
            isa=sg_isa + ("use `abs.f32`, `max.f32` and `sg_max.f32`",),
        )
    elif variant == "minmax_rescale":
        shared = 32
        body = f"""entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  br mchk(%lid, 1e30:f32, -1e30:f32)
mchk(%i: i64, %lo: f32, %hi: f32):
  %more: bool = lt.i64 %i, %n
  br %more, mbody(%i, %lo, %hi), mred(%lo, %hi)
mbody(%ib: i64, %lob: f32, %hib: f32):
  %xp: ptr = elem_ptr.f32 %x, %ib
  %v: f32 = load.f32 %xp
  %lo2: f32 = min.f32 %lob, %v
  %hi2: f32 = max.f32 %hib, %v
  %i2: i64 = add.i64 %ib, 128:i64
  br mchk(%i2, %lo2, %hi2)
mred(%plo: f32, %phi: f32):
  %sglo: f32 = sg_min.f32 %plo
  %sghi: f32 = sg_max.f32 %phi
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st(%sglo, %sghi), sync
st(%slo: f32, %shi: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %slo
  %so2: i32 = add.i32 %so, 16:i32
  lds_store.f32 %so2, %shi
  br sync
sync:
  barrier
{_LDS4.format(b0=0, b1=4, b2=8, b3=12)}
  %q0: f32 = lds_load.f32 16:i32
  %q1: f32 = lds_load.f32 20:i32
  %q2: f32 = lds_load.f32 24:i32
  %q3: f32 = lds_load.f32 28:i32
  %l01: f32 = min.f32 %p0, %p1
  %l23: f32 = min.f32 %p2, %p3
  %gmin: f32 = min.f32 %l01, %l23
  %h01: f32 = max.f32 %q0, %q1
  %h23: f32 = max.f32 %q2, %q3
  %gmax: f32 = max.f32 %h01, %h23
  %span: f32 = sub.f32 %gmax, %gmin
  %safe: f32 = max.f32 %span, 1e-20:f32
  %inv: f32 = div.f32 1.0:f32, %safe
  br wchk(%lid)
wchk(%j: i64):
  %wm: bool = lt.i64 %j, %n
  br %wm, wbody(%j), done
wbody(%jb: i64):
  %xjp: ptr = elem_ptr.f32 %x, %jb
  %xj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %xj, %gmin
  %y: f32 = mul.f32 %d, %inv
  %ojp: ptr = elem_ptr.f32 %out, %jb
  store.f32 %ojp, %y
  %j2: i64 = add.i64 %jb, 128:i64
  br wchk(%j2)
done:
  ret"""
        def ref(x: list[float]) -> list[float]:
            mn, mx = min(x), max(x)
            return [(v - mn) / (mx - mn) for v in x]

        brief = Brief(
            summary="Vulkan workgroup kernel: min-max rescale a vector to [0, 1] using two subgroup reductions and workgroup-shared memory",
            formula="`%out`[i] = (`%x`[i] - lo) / max(hi - lo, 1e-20), lo = min over j of `%x`[j], hi = max over j of `%x`[j]",
            layout=wg_layout + ("`shared [32]`: slots 0..3 (byte offsets 0, 4, 8, 12) hold the per-subgroup minima, slots 4..7 (byte offsets 16, 20, 24, 28) the per-subgroup maxima",),
            steps=(
                "each thread folds its strided elements into a local minimum (start `1e30:f32`) and a local maximum (start `-1e30:f32`) in one loop",
                "`sg_min.f32` and `sg_max.f32` combine the lanes; lane 0 of each subgroup stores the minimum at 4 * `sg_id` and the maximum at 16 + 4 * `sg_id`",
                "`barrier`, then every thread loads all 8 slots and reduces them to the global minimum and maximum",
                "each thread writes (x - lo) * (1 / max(hi - lo, 1e-20)) for its strided elements",
            ),
            edges=("the loops are strided by 128, so a thread whose first index is already >= `%n` does nothing in them but still runs the subgroup ops and the barrier",),
            result="The kernel returns nothing: `%out`[0 .. `%n`-1] is written",
            isa=sg_isa + ("LDS offsets are `i32`: compute them with `shl.i32` / `add.i32` from `sg_id`",),
        )
    else:
        shared = 32
        body = f"""entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  %is0: bool = eq.i32 %ln32, 0:i32
  %so: i32 = shl.i32 %sg32, 2:i32
  br mchk(%lid, -1e30:f32)
mchk(%i: i64, %m: f32):
  %more: bool = lt.i64 %i, %n
  br %more, mbody(%i, %m), mred(%m)
mbody(%ib: i64, %mb: f32):
  %xp: ptr = elem_ptr.f32 %x, %ib
  %v: f32 = load.f32 %xp
  %m2: f32 = max.f32 %mb, %v
  %i2: i64 = add.i64 %ib, 128:i64
  br mchk(%i2, %m2)
mred(%part: f32):
  %sgm: f32 = sg_max.f32 %part
  br %is0, st1(%sgm), sync1
st1(%sv: f32):
  lds_store.f32 %so, %sv
  br sync1
sync1:
  barrier
{_LDS4.format(b0=0, b1=4, b2=8, b3=12)}
  %m01: f32 = max.f32 %p0, %p1
  %m23: f32 = max.f32 %p2, %p3
  %gm: f32 = max.f32 %m01, %m23
  br echk(%lid, 0.0:f32)
echk(%j: i64, %s: f32):
  %emore: bool = lt.i64 %j, %n
  br %emore, ebody(%j, %s), ered(%s)
ebody(%jb: i64, %sb: f32):
  %xjp: ptr = elem_ptr.f32 %x, %jb
  %xj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %xj, %gm
  %e: f32 = exp.f32 %d
  %ojp: ptr = elem_ptr.f32 %out, %jb
  store.f32 %ojp, %e
  %s2: f32 = add.f32 %sb, %e
  %j2: i64 = add.i64 %jb, 128:i64
  br echk(%j2, %s2)
ered(%spart: f32):
  %sgs: f32 = sg_add.f32 %spart
  br %is0, st2(%sgs), sync2
st2(%ssv: f32):
  %so2: i32 = add.i32 %so, 16:i32
  lds_store.f32 %so2, %ssv
  br sync2
sync2:
  barrier
  %t0: f32 = lds_load.f32 16:i32
  %t1: f32 = lds_load.f32 20:i32
  %t2: f32 = lds_load.f32 24:i32
  %t3: f32 = lds_load.f32 28:i32
  %t01: f32 = add.f32 %t0, %t1
  %t23: f32 = add.f32 %t2, %t3
  %tot: f32 = add.f32 %t01, %t23
  br nchk(%lid)
nchk(%k: i64):
  %nmore: bool = lt.i64 %k, %n
  br %nmore, nbody(%k), done
nbody(%kb: i64):
  %okp: ptr = elem_ptr.f32 %out, %kb
  %ek: f32 = load.f32 %okp
  %pk: f32 = div.f32 %ek, %tot
  store.f32 %okp, %pk
  %k2: i64 = add.i64 %kb, 128:i64
  br nchk(%k2)
done:
  ret"""
        def ref(x: list[float]) -> list[float]:
            m = max(x)
            e = [math.exp(v - m) for v in x]
            tot = sum(e)
            return [v / tot for v in e]

        brief = Brief(
            summary="Vulkan workgroup kernel: numerically stable softmax of a vector across one workgroup, with two subgroup reductions and two barriers",
            formula="`%out`[i] = exp(`%x`[i] - m) / sum over j of exp(`%x`[j] - m), m = max over j of `%x`[j]",
            layout=wg_layout + ("`shared [32]`: slots 0..3 (byte offsets 0..12) hold the per-subgroup maxima, slots 4..7 (byte offsets 16..28) the per-subgroup sums",),
            steps=(
                "phase 1: each thread takes the maximum of its strided elements (start `-1e30:f32`); `sg_max.f32`; lane 0 stores it at 4 * `sg_id`; `barrier`; every thread reduces the 4 slots to the global maximum",
                "phase 2: each thread stores exp(x - max) into `%out` for its strided elements and sums them; `sg_add.f32`; lane 0 stores the sum at 16 + 4 * `sg_id`; `barrier`; every thread adds the 4 slots",
                "phase 3: each thread divides its strided elements of `%out` by the total",
            ),
            edges=("both barriers and all three subgroup ops run in every thread, also in threads whose strided range is empty",),
            result="The kernel returns nothing: `%out`[0 .. `%n`-1] holds probabilities that sum to 1",
            isa=sg_isa + ("use `exp.f32`, `sg_max.f32` and `sg_add.f32`; there is no softmax or maximum helper to call",),
        )

    step = max(1, n // 16)
    picks = sorted(set(range(0, n, step)) | {n - 1, 127, 39, 41, 71, 73, 105})
    for x in datasets:
        exp = ref(x)
        pout = drv.zeros(n * 4, fill=255)
        drv.dispatch([pout, drv.ro(pk_f32(x)), n], 1)
        for i in picks:
            drv.dump(drv.offset(pout, 4 * i), "f32", [exp[i]])
        # The element after the last one is guard memory: a write loop that runs one step too far hits it.
        drv.dump(drv.offset(pout, 4 * n), "f32", [guard_value("f32")])
    aliases = {"%x": ("%x", "%src", "%vals"), "%out": ("%out", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv, is_kernel=True, workgroup=(128, 1, 1),
        shared_bytes=shared,
        acceptance=f"spirv-val (vulkan1.2) + cpu_dispatch of one 128-thread workgroup on two n={n} vectors with the extremes planted in different subgroups; {len(picks)} sampled outputs each.",
    )


# ---------------------------------------------------------------------------
# 3. gpu_pack_sg_dot: packed 8-bit / 4-bit subgroup dot and row-GEMV with i32x4 shifts
# ---------------------------------------------------------------------------

def gen_gpu_pack_sg_dot(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("q8_u8_rows", "q8_s8_rows_f16", "q8_wg_lds_dot", "q4_rows_zp")[idx % 4]
    fn_name = f"{rng.choice(('gpu_pack', 'gpu_quant', 'gpu_bytes'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, kernel=True)
    sg_isa = ("`sg_id` and `sg_lane` take NO operand and yield `i32`: widen them with `zext.i64` before index arithmetic",)
    shared: int | None = None

    if variant in ("q8_u8_rows", "q8_s8_rows_f16", "q4_rows_zp"):
        rows = rng.choice((3, 4, 5))
        params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")]
        row_head = """entry:
  %wg: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %row0: i64 = shl.i64 %wg, 1:i64
  %row: i64 = add.i64 %row0, %sg
  %oob: bool = ge.i64 %row, %rows
  br %oob, done, active
active:
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32"""
        if variant == "q4_rows_zp":
            cols = rng.choice((256, 512))
            zp = rng.choice((6, 7, 9))
            q = [[rng.randint(0, 15) for _ in range(cols)] for _ in range(rows)]
            sc = [r32(round(rng.uniform(0.05, 0.5), 3)) for _ in range(rows)]
            words = []
            for row in q:
                for i in range(0, cols, 8):
                    words.append(sum((row[i + j] & 15) << (4 * j) for j in range(8)))
            w_raw = pk_u32(words)
            sc_raw = pk_f32(sc)
            x = rand_f32(rng, cols, -1.5, 1.5)
            exp = [sc[r] * sum((q[r][c] - zp) * x[c] for c in range(cols)) for r in range(rows)]
            body = f"""{row_head}
  %nw: i64 = shr.i64 %cols, 3:i64
  %rwi: i64 = mul.i64 %row, %nw
  %rw: ptr = elem_ptr.i32 %w, %rwi
  %sh_lo: i32x4 = vec4.i32x4 0:i32, 4:i32, 8:i32, 12:i32
  %sh_hi: i32x4 = vec4.i32x4 16:i32, 20:i32, 24:i32, 28:i32
  %m15: i32x4 = splat.i32x4 15:i32
  %zpv: i32x4 = splat.i32x4 {zp}:i32
  br chk(%lane, 0.0:f32)
chk(%wi: i64, %acc: f32):
  %more: bool = lt.i64 %wi, %nw
  br %more, step(%wi, %acc), red(%acc)
step(%wb: i64, %ab: f32):
  %wp: ptr = elem_ptr.i32 %rw, %wb
  %w32: i32 = load.i32 %wp
  %wv: i32x4 = splat.i32x4 %w32
  %lo: i32x4 = shr.i32x4 %wv, %sh_lo
  %hi: i32x4 = shr.i32x4 %wv, %sh_hi
  %n0: i32x4 = and.i32x4 %lo, %m15
  %n1: i32x4 = and.i32x4 %hi, %m15
  %q0: i32x4 = sub.i32x4 %n0, %zpv
  %q1: i32x4 = sub.i32x4 %n1, %zpv
  %f0: f32x4 = sitofp.f32x4 %q0
  %f1: f32x4 = sitofp.f32x4 %q1
  %xo: i64 = shl.i64 %wb, 5:i64
  %xp0: ptr = ptradd.ptr %x, %xo
  %xv0: f32x4 = load.f32x4 %xp0
  %xp1: ptr = ptradd.ptr %xp0, 16:i64
  %xv1: f32x4 = load.f32x4 %xp1
  %d0: f32 = dot4.f32 %f0, %xv0
  %d1: f32 = dot4.f32 %f1, %xv1
  %d: f32 = add.f32 %d0, %d1
  %na: f32 = add.f32 %ab, %d
  %wb2: i64 = add.i64 %wb, 32:i64
  br chk(%wb2, %na)
red(%part: f32):
  %sum: f32 = sg_add.f32 %part
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, store_r(%sum), done
store_r(%val: f32):
  %sp: ptr = elem_ptr.f32 %sc, %row
  %s: f32 = load.f32 %sp
  %y: f32 = mul.f32 %val, %s
  %op: ptr = elem_ptr.f32 %out, %row
  store.f32 %op, %y
  br done
done:
  ret"""
            brief = Brief(
                summary="Vulkan subgroup kernel: 4-bit row-major matrix times `f32` vector, one matrix row per 32-lane subgroup, nibbles unpacked with `i32x4` shifts",
                formula=f"`%out`[r] = scale[r] * sum over c < `%cols` of (nib(r, c) - {zp}) * `%x`[c], nib(r, c) = (word[r][c / 8] >> (4 * (c % 8))) & 15",
                layout=(
                    "`workgroup [64, 1, 1]` = 2 subgroups; subgroup `sg_id` of workgroup `group_id 0:i64` owns row r = 2 * group + `sg_id`",
                    "`%w` holds `%rows` * `%cols`/8 `u32` words (`load.i32`); row r starts at word r * (`%cols` >> 3); 8 nibbles per word, lowest first",
                    "`%sc` is an `f32` array with one scale per row; `%x` has `%cols` `f32` elements (16-byte aligned, `%cols` a multiple of 256)",
                    "lane L of a subgroup handles words L, L + 32, L + 64, ... of its row",
                ),
                steps=(
                    "compute the row; a subgroup whose row is >= `%rows` returns at once",
                    "per word: `splat.i32x4`, shift right by the per-lane counts (0,4,8,12) and (16,20,24,28), mask with 15, subtract the zero-point as integers, `sitofp.f32x4`",
                    "`dot4.f32` each half with the matching `load.f32x4` of `%x` and add both into the lane's partial sum",
                    "`sg_add.f32` across the subgroup; lane 0 multiplies by the row scale and stores `%out`[r]",
                ),
                edges=("rows beyond `%rows` are skipped by the whole subgroup (subgroup-uniform early return)",),
                result="The kernel returns nothing: `%out`[0 .. `%rows`-1] is written",
                isa=sg_isa + ("build the shift counts with `vec4.i32x4`; `shr.i32x4` takes a per-lane count vector",),
            )
        else:
            cols = rng.choice((128, 192, 256))
            x = rand_f32(rng, cols, -1.5, 1.5)
            signed = variant == "q8_s8_rows_f16"
            if signed:
                q = [[rng.randint(-128, 127) for _ in range(cols)] for _ in range(rows)]
                sc = [r16(round(rng.uniform(0.005, 0.03), 4)) for _ in range(rows)]
                w_raw = pk_u8([v & 255 for row in q for v in row])
                sc_raw = pk_f16(sc)
                exp = [sc[r] * sum(q[r][c] * x[c] for c in range(cols)) for r in range(rows)]
                consts = "  %lsh: i32x4 = vec4.i32x4 24:i32, 16:i32, 8:i32, 0:i32"
                unpack = "  %up: i32x4 = shl.i32x4 %wv, %lsh\n  %q: i32x4 = sar.i32x4 %up, 24:i64"
                scale_load = "  %so: i64 = shl.i64 %row, 1:i64\n  %sp: ptr = ptradd.ptr %sc, %so\n  %s: f32 = load16.f32 %sp"
            else:
                zp = rng.choice((96, 120, 128, 140))
                qu = [[rng.randint(0, 255) for _ in range(cols)] for _ in range(rows)]
                sc = [r32(round(rng.uniform(0.005, 0.03), 4)) for _ in range(rows)]
                w_raw = pk_u8([v for row in qu for v in row])
                sc_raw = pk_f32(sc)
                exp = [sc[r] * sum((qu[r][c] - zp) * x[c] for c in range(cols)) for r in range(rows)]
                consts = (
                    "  %shv: i32x4 = vec4.i32x4 0:i32, 8:i32, 16:i32, 24:i32\n"
                    "  %m255: i32x4 = splat.i32x4 255:i32\n"
                    f"  %zpv: i32x4 = splat.i32x4 {zp}:i32"
                )
                unpack = "  %sh: i32x4 = shr.i32x4 %wv, %shv\n  %by: i32x4 = and.i32x4 %sh, %m255\n  %q: i32x4 = sub.i32x4 %by, %zpv"
                scale_load = "  %sp: ptr = elem_ptr.f32 %sc, %row\n  %s: f32 = load.f32 %sp"
            body = f"""{row_head}
  %nw: i64 = shr.i64 %cols, 2:i64
  %rwo: i64 = mul.i64 %row, %cols
  %rw: ptr = ptradd.ptr %w, %rwo
{consts}
  br chk(%lane, 0.0:f32)
chk(%wi: i64, %acc: f32):
  %more: bool = lt.i64 %wi, %nw
  br %more, step(%wi, %acc), red(%acc)
step(%wb: i64, %ab: f32):
  %wp: ptr = elem_ptr.i32 %rw, %wb
  %w32: i32 = load.i32 %wp
  %wv: i32x4 = splat.i32x4 %w32
{unpack}
  %qf: f32x4 = sitofp.f32x4 %q
  %xo: i64 = shl.i64 %wb, 4:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %xv: f32x4 = load.f32x4 %xp
  %d: f32 = dot4.f32 %qf, %xv
  %na: f32 = add.f32 %ab, %d
  %wb2: i64 = add.i64 %wb, 32:i64
  br chk(%wb2, %na)
red(%part: f32):
  %sum: f32 = sg_add.f32 %part
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, store_r(%sum), done
store_r(%val: f32):
{scale_load}
  %y: f32 = mul.f32 %val, %s
  %op: ptr = elem_ptr.f32 %out, %row
  store.f32 %op, %y
  br done
done:
  ret"""
            brief = Brief(
                summary=("Vulkan subgroup kernel: signed 8-bit row-major matrix times `f32` vector, one row per 32-lane subgroup, bytes sign-extended with `i32x4` shifts" if signed else
                         "Vulkan subgroup kernel: unsigned 8-bit row-major matrix times `f32` vector, one row per 32-lane subgroup, bytes unpacked with `i32x4` shifts"),
                formula=("`%out`[r] = scale[r] * sum over c < `%cols` of q[r][c] * `%x`[c], q = the byte read as a two's-complement int8" if signed else
                         f"`%out`[r] = scale[r] * sum over c < `%cols` of (u[r][c] - {zp}) * `%x`[c], u = the unsigned byte"),
                layout=(
                    "`workgroup [64, 1, 1]` = 2 subgroups; subgroup `sg_id` of workgroup `group_id 0:i64` owns row r = 2 * group + `sg_id`",
                    "`%w` holds `%rows` * `%cols` bytes; row r starts at byte r * `%cols`; read 4 bytes at a time as one `i32` word (`load.i32`), byte k of the word in bits 8k..8k+7",
                    ("`%sc` holds one IEEE half-float scale per row (`load16.f32`, 2 bytes each)" if signed else "`%sc` is an `f32` array with one scale per row"),
                    "`%x` has `%cols` `f32` elements, 16-byte aligned; `%cols` is a multiple of 64",
                    "lane L of a subgroup handles words L, L + 32, L + 64, ... of its row (word w covers columns 4w .. 4w+3)",
                ),
                steps=(
                    "compute the row; a subgroup whose row is >= `%rows` returns at once",
                    ("per word: `splat.i32x4`, shift left by the per-lane counts (24,16,8,0) so each lane has its byte on top, then arithmetic shift right by the literal 24 to sign-extend" if signed else
                     "per word: `splat.i32x4`, shift right by the per-lane counts (0,8,16,24), mask with 255, subtract the zero-point as integers"),
                    "`sitofp.f32x4`, then `dot4.f32` with `load.f32x4` of the 4 matching elements of `%x`; add to the lane's partial sum",
                    "`sg_add.f32` across the subgroup; lane 0 multiplies by the row scale and stores `%out`[r]",
                ),
                edges=("rows beyond `%rows` are skipped by the whole subgroup (subgroup-uniform early return)",),
                result="The kernel returns nothing: `%out`[0 .. `%rows`-1] is written",
                isa=sg_isa + (("`shl.i32x4` takes a per-lane count vector, `sar.i32x4` here takes the literal count `24:i64`", "the scale is an `f32` read with `load16.f32`") if signed else
                              ("build the shift counts with `vec4.i32x4`; `shr.i32x4` takes a per-lane count vector",)),
            )
        # One workgroup more than needed: its subgroups own rows >= `rows` and must write nothing.
        pout = drv.zeros(rows * 4, fill=255)
        pw, psc, px = drv.ro(w_raw), drv.ro(sc_raw), drv.ro(pk_f32(x))
        drv.dispatch([pout, pw, psc, px, rows, cols], _ceil_div(rows, 2) + 1)
        drv.dump(pout, "f32", exp)
        wg = (64, 1, 1)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch on a {rows}x{cols} matrix with one surplus workgroup; the guard bytes after the last row must be untouched."
        tol = 2e-3
    else:
        groups = rng.choice((2, 3))
        cols = rng.choice((256, 320))
        zp = rng.choice((100, 128, 131))
        qu = [[rng.randint(0, 255) for _ in range(cols)] for _ in range(groups)]
        sc = [r32(round(rng.uniform(0.005, 0.03), 4)) for _ in range(groups)]
        x = rand_f32(rng, cols, -1.5, 1.5)
        exp = [sc[g] * sum((qu[g][c] - zp) * x[c] for c in range(cols)) for g in range(groups)]
        params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")]
        shared = 8
        body = f"""entry:
  %row: i64 = group_id 0:i64
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  %oob: bool = ge.i64 %row, %rows
  br %oob, done, active
active:
  %nw: i64 = shr.i64 %cols, 2:i64
  %rwo: i64 = mul.i64 %row, %cols
  %rw: ptr = ptradd.ptr %w, %rwo
  %shv: i32x4 = vec4.i32x4 0:i32, 8:i32, 16:i32, 24:i32
  %m255: i32x4 = splat.i32x4 255:i32
  %zpv: i32x4 = splat.i32x4 {zp}:i32
  br chk(%lid, 0.0:f32)
chk(%wi: i64, %acc: f32):
  %more: bool = lt.i64 %wi, %nw
  br %more, step(%wi, %acc), red(%acc)
step(%wb: i64, %ab: f32):
  %wp: ptr = elem_ptr.i32 %rw, %wb
  %w32: i32 = load.i32 %wp
  %wv: i32x4 = splat.i32x4 %w32
  %sh: i32x4 = shr.i32x4 %wv, %shv
  %by: i32x4 = and.i32x4 %sh, %m255
  %q: i32x4 = sub.i32x4 %by, %zpv
  %qf: f32x4 = sitofp.f32x4 %q
  %xo: i64 = shl.i64 %wb, 4:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %xv: f32x4 = load.f32x4 %xp
  %d: f32 = dot4.f32 %qf, %xv
  %na: f32 = add.f32 %ab, %d
  %wb2: i64 = add.i64 %wb, 64:i64
  br chk(%wb2, %na)
red(%part: f32):
  %sum: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st(%sum), sync
st(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync
sync:
  barrier
  %first: bool = eq.i64 %lid, 0:i64
  br %first, wr, done
wr:
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %tot: f32 = add.f32 %p0, %p1
  %sp: ptr = elem_ptr.f32 %sc, %row
  %s: f32 = load.f32 %sp
  %y: f32 = mul.f32 %tot, %s
  %op: ptr = elem_ptr.f32 %out, %row
  store.f32 %op, %y
  br done
done:
  ret"""
        brief = Brief(
            summary="Vulkan workgroup kernel: one whole 64-thread workgroup computes the dot product of one unsigned 8-bit matrix row with an `f32` vector, merging its two subgroups through shared memory",
            formula=f"`%out`[r] = scale[r] * sum over c < `%cols` of (u[r][c] - {zp}) * `%x`[c], r = `group_id 0:i64`",
            layout=(
                "`workgroup [64, 1, 1]`, `shared [8]`: workgroup r handles row r; thread `local_id 0:i64` = L handles words L, L + 64, L + 128, ... of the row",
                "`%w` holds `%rows` * `%cols` unsigned bytes; row r starts at byte r * `%cols`; read 4 bytes at a time as one `i32` word (`load.i32`), byte k in bits 8k..8k+7",
                "`%sc` is an `f32` array with one scale per row; `%x` has `%cols` `f32` elements, 16-byte aligned; `%cols` is a multiple of 64",
                "shared memory: two `f32` slots, subgroup s writes its sum at byte offset 4 * s",
            ),
            steps=(
                "a workgroup whose row is >= `%rows` returns at once",
                "per word: `splat.i32x4`, shift right by (0,8,16,24), mask with 255, subtract the zero-point, `sitofp.f32x4`, `dot4.f32` with 4 elements of `%x`",
                "`sg_add.f32` across the subgroup; lane 0 of each subgroup stores the subgroup sum with `lds_store.f32`",
                "`barrier`; the thread with local id 0 loads both slots, adds them, multiplies by the row scale and stores `%out`[r]",
            ),
            edges=("every thread of an active workgroup reaches the `barrier`, including threads that had no word to process",),
            result="The kernel returns nothing: `%out`[0 .. `%rows`-1] is written",
            isa=sg_isa + ("shared memory is reached only through `lds_store.f32` / `lds_load.f32` with `i32` byte offsets; there is no `group_shared` instruction",),
        )
        pout = drv.zeros(groups * 4, fill=255)
        pw, psc, px = drv.ro(pk_u8([v for row in qu for v in row])), drv.ro(pk_f32(sc)), drv.ro(pk_f32(x))
        drv.dispatch([pout, pw, psc, px, groups, cols], groups + 1)
        drv.dump(pout, "f32", exp)
        wg = (64, 1, 1)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch of {groups + 1} workgroups on a {groups}x{cols} matrix (the extra workgroup must write nothing)."
        tol = 2e-3

    aliases = {"%out": ("%out", "%y", "%dst"), "%w": ("%w", "%wq", "%mat"), "%x": ("%x", "%vec"), "%sc": ("%sc", "%row_scale")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv, is_kernel=True, workgroup=wg,
        shared_bytes=shared, acceptance=acc, tol=tol,
    )


# ---------------------------------------------------------------------------
# 4. gpu_f16_quads: strided FP16 gather / copy / append with load16.f32x4 / store16.f32x4
# ---------------------------------------------------------------------------

def gen_gpu_f16_quads(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("scaled_copy", "append_row", "gather_rows", "heads_2d_append")[idx % 4]
    fn_name = f"{rng.choice(('gpu_f16', 'gpu_half', 'gpu_kvhalf'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, kernel=True)
    wg = (64, 1, 1)
    tol = 1e-3
    half_isa = (
        "four halves move at once: `load16.f32x4` reads 8 bytes into an `f32x4`, `store16.f32x4` writes an `f32x4` as 8 bytes",
        "there is no `f16` or `f16x4` type: the value type is always `f32x4`",
    )

    if variant == "scaled_copy":
        n4 = rng.choice((40, 70, 100))
        scale = r32(rng.choice((0.5, 0.25, 2.0, -0.5, 1.5)))
        src = rand_f16(rng, n4 * 4, -2.0, 2.0)
        params = [("%dst16", "ptr"), ("%src16", "ptr"), ("%n4", "i64"), ("%scale_bits", "i64")]
        body = """entry:
  %gid: i64 = global_id 0:i64
  %oob: bool = ge.i64 %gid, %n4
  br %oob, done, work
work:
  %off: i64 = shl.i64 %gid, 3:i64
  %sp: ptr = ptradd.ptr %src16, %off
  %v: f32x4 = load16.f32x4 %sp
  %s: f32 = bitcast.f32 %scale_bits
  %sv: f32x4 = splat.f32x4 %s
  %y: f32x4 = mul.f32x4 %v, %sv
  %dp: ptr = ptradd.ptr %dst16, %off
  store16.f32x4 %dp, %y
  br done
done:
  ret"""
        exp = [r16(v * scale) for v in src]
        brief = Brief(
            summary="Vulkan kernel: copy a half-float buffer to another one while multiplying by a constant, four halves per thread",
            formula="dst[i] = src[i] * s rounded to IEEE half, for i < 4 * `%n4`, with s = the `f32` whose bits are `%scale_bits`",
            layout=(
                "`%src16` and `%dst16` hold 4 * `%n4` IEEE half-floats (2 bytes each); thread g = `global_id 0:i64` owns halves 4g .. 4g+3 at byte offset 8 * g",
                "`%scale_bits` is an `i64` holding raw IEEE-754 single bits",
            ),
            steps=(
                "return early when g >= `%n4`",
                "`load16.f32x4` the 4 source halves",
                "recover the scale with `bitcast.f32`, broadcast it with `splat.f32x4` and multiply with `mul.f32x4`",
                "`store16.f32x4` to the same byte offset in the destination",
            ),
            edges=("a thread with g >= `%n4` must not read or write (the dispatch is rounded up to whole workgroups of 64)",),
            result="The kernel returns nothing: the destination holds the scaled halves",
            isa=half_isa,
        )
        pdst = drv.zeros(n4 * 8)
        psrc = drv.ro(pk_f16(src))
        drv.dispatch([pdst, psrc, n4, f32_bits(scale)], _ceil_div(n4, 64))
        drv.dump(pdst, "f16", exp)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch on {n4 * 4} halves; the guard bytes after the buffer must be untouched."
    elif variant == "append_row":
        dim4 = rng.choice((5, 9, 20))
        max_pos = rng.choice((3, 4))
        pos = rng.randrange(1, max_pos)
        src = rand_f32(rng, dim4 * 4, -2.0, 2.0)
        old = rand_f16(rng, max_pos * dim4 * 4, -1.0, 1.0)
        params = [("%cache16", "ptr"), ("%src", "ptr"), ("%pos", "i64"), ("%dim4", "i64"), ("%max_pos", "i64")]
        body = """entry:
  %j: i64 = global_id 0:i64
  %j_bad: bool = ge.i64 %j, %dim4
  %neg: bool = lt.i64 %pos, 0:i64
  %full: bool = ge.i64 %pos, %max_pos
  %b1: bool = or.bool %j_bad, %neg
  %bad: bool = or.bool %b1, %full
  br %bad, done, work
work:
  %so: i64 = shl.i64 %j, 4:i64
  %sp: ptr = ptradd.ptr %src, %so
  %v: f32x4 = load.f32x4 %sp
  %rq: i64 = mul.i64 %pos, %dim4
  %q: i64 = add.i64 %rq, %j
  %co: i64 = shl.i64 %q, 3:i64
  %cp: ptr = ptradd.ptr %cache16, %co
  store16.f32x4 %cp, %v
  br done
done:
  ret"""
        new = list(old)
        for i, v in enumerate(src):
            new[pos * dim4 * 4 + i] = r16(v)
        brief = Brief(
            summary="Vulkan kernel: append one `f32` row to a half-float cache laid out `[position][4 * dim4]`, one quad of 4 values per thread",
            formula="cache[`%pos`][4j + k] = `%src`[4j + k] rounded to IEEE half, for quad j < `%dim4` and k < 4",
            layout=(
                "`%src` is an `f32` array of 4 * `%dim4` elements, 16-byte aligned: quad j at byte offset 16 * j",
                "`%cache16` holds `%max_pos` rows of 4 * `%dim4` IEEE half-floats: quad j of row p at byte offset 8 * (p * `%dim4` + j)",
                "thread j = `global_id 0:i64` copies quad j",
            ),
            steps=(
                "return early when the quad index or the position is out of range",
                "`load.f32x4` the source quad",
                "compute the cache quad index `%pos` * `%dim4` + j and its byte offset (times 8)",
                "`store16.f32x4` the quad",
            ),
            edges=("a thread with j >= `%dim4` does nothing", "`%pos` < 0 or `%pos` >= `%max_pos`: no thread writes anything"),
            result="The kernel returns nothing: row `%pos` of the cache is overwritten, all other rows are untouched",
            isa=half_isa,
        )
        pc = drv.buf(pk_f16(old))
        ps = drv.ro(pk_f32(src))
        drv.dispatch([pc, ps, pos, dim4, max_pos], _ceil_div(dim4, 64))
        drv.dispatch([pc, ps, max_pos, dim4, max_pos], _ceil_div(dim4, 64))
        drv.dispatch([pc, ps, -1, dim4, max_pos], _ceil_div(dim4, 64))
        drv.dump(pc, "f16", new)
        pc0 = drv.buf(pk_f16(old))
        new0 = list(old)
        for i, v in enumerate(src):
            new0[i] = r16(v)
        drv.dispatch([pc0, ps, 0, dim4, max_pos], _ceil_div(dim4, 64))
        drv.dump(pc0, "f16", new0)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch: the whole {max_pos}-row cache is read back; a second dispatch with an out-of-range position must change nothing."
    elif variant == "gather_rows":
        dim4, rows, count = rng.choice((3, 5)), rng.choice((4, 6)), rng.choice((4, 5))
        idxs = [rng.randrange(rows) for _ in range(count)]
        idxs[0], idxs[1], idxs[2] = -1, rows - 1, rows
        table = rand_f16(rng, rows * dim4 * 4, -2.0, 2.0)
        params = [("%out16", "ptr"), ("%table16", "ptr"), ("%idx", "ptr"), ("%count", "i64"), ("%rows", "i64"), ("%dim4", "i64")]
        body = """entry:
  %gid: i64 = global_id 0:i64
  %total: i64 = mul.i64 %count, %dim4
  %oob: bool = ge.i64 %gid, %total
  br %oob, done, work
work:
  %k: i64 = div.i64 %gid, %dim4
  %kq: i64 = mul.i64 %k, %dim4
  %j: i64 = sub.i64 %gid, %kq
  %ip: ptr = elem_ptr.i64 %idx, %k
  %r: i64 = load.i64 %ip
  %oo: i64 = shl.i64 %gid, 3:i64
  %op: ptr = ptradd.ptr %out16, %oo
  %lo_ok: bool = ge.i64 %r, 0:i64
  %hi_ok: bool = lt.i64 %r, %rows
  %ok: bool = and.bool %lo_ok, %hi_ok
  br %ok, copy, blank
copy:
  %rq: i64 = mul.i64 %r, %dim4
  %q: i64 = add.i64 %rq, %j
  %to: i64 = shl.i64 %q, 3:i64
  %tp: ptr = ptradd.ptr %table16, %to
  %v: f32x4 = load16.f32x4 %tp
  store16.f32x4 %op, %v
  br done
blank:
  %z: f32x4 = splat.f32x4 0.0:f32
  store16.f32x4 %op, %z
  br done
done:
  ret"""
        exp = []
        for r in idxs:
            exp += table[r * dim4 * 4:(r + 1) * dim4 * 4] if 0 <= r < rows else [0.0] * (dim4 * 4)
        brief = Brief(
            summary="Vulkan kernel: gather rows of a half-float table into a dense half-float matrix, one quad of 4 halves per thread; invalid row numbers give zero rows",
            formula="out[k][4j + m] = table[`%idx`[k]][4j + m] if 0 <= `%idx`[k] < `%rows`, else 0, for k < `%count`, quad j < `%dim4`, m < 4",
            layout=(
                "`%table16` holds `%rows` rows and `%out16` holds `%count` rows of 4 * `%dim4` IEEE half-floats; quad j of row r at byte offset 8 * (r * `%dim4` + j)",
                "`%idx` is an `i64` array of `%count` row numbers (stride 8 bytes)",
                "thread g = `global_id 0:i64` writes output quad g: output row k = g / `%dim4`, quad j = g - k * `%dim4`",
            ),
            steps=(
                "return early when g >= `%count` * `%dim4`",
                "split g into the output row k and the quad j, and load the source row number for k",
                "valid row number: `load16.f32x4` the table quad and `store16.f32x4` it to output quad g",
                "invalid row number: `store16.f32x4` a splatted 0.0",
            ),
            edges=("a thread beyond the last output quad does nothing", "a negative or too-large row number produces zeros for that whole output row"),
            result="The kernel returns nothing: all `%count` output rows are written",
            isa=half_isa + ("the range test is two `bool` comparisons joined with `and.bool`",),
        )
        pout = drv.zeros(count * dim4 * 8, fill=255)
        pt, pi = drv.ro(pk_f16(table)), drv.ro(pk_i64(idxs))
        drv.dispatch([pout, pt, pi, count, rows, dim4], _ceil_div(count * dim4, 64))
        drv.dump(pout, "f16", exp)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch gathering {count} rows (two of them invalid) from a {rows}-row FP16 table."
    else:
        heads, max_pos, dim4 = rng.choice((3, 5)), rng.choice((2, 3)), rng.choice((5, 18))
        pos = rng.randrange(max_pos)
        src = rand_f16(rng, heads * dim4 * 4, -2.0, 2.0)
        old = rand_f16(rng, heads * max_pos * dim4 * 4, -1.0, 1.0)
        wg = (16, 4, 1)
        params = [("%dst16", "ptr"), ("%src16", "ptr"), ("%pos", "i64"), ("%heads", "i64"), ("%max_pos", "i64"), ("%dim4", "i64")]
        body = """entry:
  %j: i64 = global_id 0:i64
  %h: i64 = global_id 1:i64
  %j_bad: bool = ge.i64 %j, %dim4
  %h_bad: bool = ge.i64 %h, %heads
  %bad: bool = or.bool %j_bad, %h_bad
  br %bad, done, work
work:
  %sq: i64 = mul.i64 %h, %dim4
  %sj: i64 = add.i64 %sq, %j
  %so: i64 = shl.i64 %sj, 3:i64
  %sp: ptr = ptradd.ptr %src16, %so
  %v: f32x4 = load16.f32x4 %sp
  %hp: i64 = mul.i64 %h, %max_pos
  %slot: i64 = add.i64 %hp, %pos
  %dq: i64 = mul.i64 %slot, %dim4
  %dj: i64 = add.i64 %dq, %j
  %do: i64 = shl.i64 %dj, 3:i64
  %dp: ptr = ptradd.ptr %dst16, %do
  store16.f32x4 %dp, %v
  br done
done:
  ret"""
        new = list(old)
        for h in range(heads):
            for i in range(dim4 * 4):
                new[(h * max_pos + pos) * dim4 * 4 + i] = src[h * dim4 * 4 + i]
        brief = Brief(
            summary="Vulkan 2D kernel: copy one half-float row per head into a strided `[head][position][4 * dim4]` cache, one quad per thread",
            formula="dst[h][`%pos`][4j + m] = src[h][4j + m] for head h < `%heads`, quad j < `%dim4`, m < 4",
            layout=(
                "`workgroup [16, 4, 1]`: `global_id 0:i64` is the quad j, `global_id 1:i64` is the head h",
                "`%src16` is laid out `[head][4 * dim4]` in IEEE half-floats: quad j of head h at byte offset 8 * (h * `%dim4` + j)",
                "`%dst16` is laid out `[head][position][4 * dim4]`: quad j of head h, position p at byte offset 8 * ((h * `%max_pos` + p) * `%dim4` + j)",
                "0 <= `%pos` < `%max_pos` is guaranteed by the caller",
            ),
            steps=(
                "return early when j >= `%dim4` or h >= `%heads`",
                "`load16.f32x4` the source quad of head h",
                "compute the destination quad index ((h * `%max_pos` + `%pos`) * `%dim4` + j) and its byte offset (times 8)",
                "`store16.f32x4` the quad",
            ),
            edges=("threads outside the `%dim4` x `%heads` grid do nothing (both dispatch dimensions are rounded up to whole workgroups)",),
            result="The kernel returns nothing: position `%pos` of every head is overwritten, other positions are untouched",
            isa=half_isa + ("two-dimensional thread ids: `global_id 0:i64` and `global_id 1:i64`",),
        )
        pd = drv.buf(pk_f16(old))
        ps = drv.ro(pk_f16(src))
        drv.dispatch([pd, ps, pos, heads, max_pos, dim4], _ceil_div(dim4, 16), _ceil_div(heads, 4))
        drv.dump(pd, "f16", new)
        acc = f"spirv-val (vulkan1.2) + 2D cpu_dispatch over {heads} heads x {dim4} quads; the whole strided cache is read back."

    aliases = {"%dst16": ("%dst16", "%out_half", "%kv16"), "%src16": ("%src16", "%in_half"), "%src": ("%src", "%row_f32"), "%cache16": ("%cache16", "%kv_half")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv, is_kernel=True, workgroup=wg,
        acceptance=acc, tol=tol,
    )


# ---------------------------------------------------------------------------
# 5. gpu_tile_head_reduce (validation family): 2D tiled / multi-head reductions
# ---------------------------------------------------------------------------

def gen_gpu_tile_head_reduce(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("tile_sum", "tile_max", "tile_l2", "head_col_mean")[idx % 4]
    fn_name = f"{rng.choice(('gpu_tile', 'gpu_multihead', 'gpu_grid'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, kernel=True)
    heads = rng.choice((2, 3))

    if variant == "head_col_mean":
        rows, cols = rng.choice((3, 5)), rng.choice((20, 40, 64))
        x = rand_f32(rng, heads * rows * cols, -2.0, 2.0)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%heads", "i64"), ("%rows", "i64"), ("%cols", "i64")]
        shared = None
        body = """entry:
  %h: i64 = group_id 0:i64
  %col: i64 = local_id 0:i64
  %h_bad: bool = ge.i64 %h, %heads
  %c_bad: bool = ge.i64 %col, %cols
  %bad: bool = or.bool %h_bad, %c_bad
  br %bad, done, active
active:
  %hr: i64 = mul.i64 %h, %rows
  br chk(0:i64, 0.0:f32)
chk(%r: i64, %acc: f32):
  %more: bool = lt.i64 %r, %rows
  br %more, step(%r, %acc), fin(%acc)
step(%rb: i64, %ab: f32):
  %ri: i64 = add.i64 %hr, %rb
  %e0: i64 = mul.i64 %ri, %cols
  %e: i64 = add.i64 %e0, %col
  %ep: ptr = elem_ptr.f32 %x, %e
  %v: f32 = load.f32 %ep
  %na: f32 = add.f32 %ab, %v
  %rb2: i64 = add.i64 %rb, 1:i64
  br chk(%rb2, %na)
fin(%tot: f32):
  %rf: f32 = sitofp.f32 %rows
  %mu: f32 = div.f32 %tot, %rf
  %oh: i64 = mul.i64 %h, %cols
  %oi: i64 = add.i64 %oh, %col
  %op: ptr = elem_ptr.f32 %out, %oi
  store.f32 %op, %mu
  br done
done:
  ret"""
        exp = [sum(x[(h * rows + r) * cols + c] for r in range(rows)) / rows for h in range(heads) for c in range(cols)]
        brief = Brief(
            summary="Vulkan kernel: per-head column means of a `[head][row][col]` tensor, one workgroup per head and one thread per column",
            formula="`%out`[h * `%cols` + c] = (1 / `%rows`) * sum over r < `%rows` of `%x`[(h * `%rows` + r) * `%cols` + c]",
            layout=(
                "`workgroup [64, 1, 1]`: `group_id 0:i64` is the head h and `local_id 0:i64` is the column c (so `%cols` <= 64)",
                "`%x` is an `f32` tensor `[head][row][col]`, row-major; `%out` is an `f32` matrix `[head][col]`",
            ),
            steps=(
                "return early when the head or the column is out of range",
                "loop over the rows of this head, adding the element in this thread's column",
                "divide by `%rows` converted with `sitofp.f32` and store at `%out`[h * `%cols` + c]",
            ),
            edges=("threads with local id >= `%cols` do nothing", "workgroups with group id >= `%heads` do nothing"),
            result="The kernel returns nothing: `%out` holds `%heads` * `%cols` means",
            isa=("index with `group_id` and `local_id`, not `global_id`: the column restarts at 0 in every workgroup",),
        )
        pout = drv.zeros(heads * cols * 4 + 16)
        px = drv.ro(pk_f32(x))
        drv.dispatch([pout, px, heads, rows, cols], heads + 1)
        drv.dump(pout, "f32", exp + [0.0] * 4)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch of {heads + 1} workgroups over a {heads}x{rows}x{cols} tensor; the slots after the output must stay zero."
    else:
        tiles, tw = rng.choice((2, 3)), rng.choice((64, 128, 192))
        x = rand_f32(rng, heads * tiles * tw, -2.0, 2.0)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%heads", "i64"), ("%tiles", "i64"), ("%tw", "i64")]
        shared = 8
        op = variant.split("_")[1]
        init = "-1e30:f32" if op == "max" else "0.0:f32"
        fold = {"sum": "  %na: f32 = add.f32 %ab, %v", "max": "  %na: f32 = max.f32 %ab, %v", "l2": "  %na: f32 = fma.f32 %v, %v, %ab"}[op]
        sg_op = "sg_max.f32" if op == "max" else "sg_add.f32"
        merge = {
            "sum": "  %res: f32 = add.f32 %p0, %p1",
            "max": "  %res: f32 = max.f32 %p0, %p1",
            "l2": "  %ss: f32 = add.f32 %p0, %p1\n  %res: f32 = sqrt.f32 %ss",
        }[op]
        body = f"""entry:
  %h: i64 = group_id 0:i64
  %t: i64 = group_id 1:i64
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  %h_bad: bool = ge.i64 %h, %heads
  %t_bad: bool = ge.i64 %t, %tiles
  %oob: bool = or.bool %h_bad, %t_bad
  br %oob, done, active
active:
  %ht: i64 = mul.i64 %h, %tiles
  %cell: i64 = add.i64 %ht, %t
  %base: i64 = mul.i64 %cell, %tw
  %bp: ptr = elem_ptr.f32 %x, %base
  br chk(%lid, {init})
chk(%c: i64, %acc: f32):
  %more: bool = lt.i64 %c, %tw
  br %more, step(%c, %acc), red(%acc)
step(%cb: i64, %ab: f32):
  %ep: ptr = elem_ptr.f32 %bp, %cb
  %v: f32 = load.f32 %ep
{fold}
  %c2: i64 = add.i64 %cb, 64:i64
  br chk(%c2, %na)
red(%part: f32):
  %sgr: f32 = {sg_op} %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st(%sgr), sync
st(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync
sync:
  barrier
  %first: bool = eq.i64 %lid, 0:i64
  br %first, wr, done
wr:
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
{merge}
  %op: ptr = elem_ptr.f32 %out, %cell
  store.f32 %op, %res
  br done
done:
  ret"""

        def red(seg: list[float]) -> float:
            return {"sum": sum(seg), "max": max(seg), "l2": math.sqrt(sum(v * v for v in seg))}[op]

        exp = [red(x[(h * tiles + t) * tw:(h * tiles + t + 1) * tw]) for h in range(heads) for t in range(tiles)]
        what = {"sum": "sum", "max": "maximum", "l2": "Euclidean norm (square root of the sum of squares)"}[op]
        brief = Brief(
            summary=f"Vulkan 2D-dispatch kernel: one workgroup per (head, tile) cell computes the {what} of that cell's `%tw` values, merging its two subgroups through shared memory",
            formula=f"`%out`[h * `%tiles` + t] = {what} of `%x`[(h * `%tiles` + t) * `%tw` + c] over c < `%tw`",
            layout=(
                "`workgroup [64, 1, 1]`, `shared [8]`: `group_id 0:i64` is the head h, `group_id 1:i64` is the tile t",
                "thread `local_id 0:i64` = L handles columns L, L + 64, L + 128, ... of its cell (`%tw` is a multiple of 64)",
                "`%x` is an `f32` tensor `[head][tile][tw]`, row-major; `%out` is an `f32` matrix `[head][tile]`",
                "shared memory: two `f32` slots, subgroup s writes at byte offset 4 * s",
            ),
            steps=(
                "a workgroup whose head or tile is out of range returns at once",
                f"each thread folds its strided columns into a local value (start `{init}`)",
                f"`{sg_op}` across the subgroup; lane 0 of each subgroup stores the result with `lds_store.f32`",
                "`barrier`; the thread with local id 0 loads both slots, merges them" + (" and takes `sqrt.f32`" if op == "l2" else "") + ", and stores `%out`[h * `%tiles` + t]",
            ),
            edges=("out-of-range cells are skipped by the whole workgroup, before any subgroup op or barrier", "every thread of an active workgroup reaches the `barrier`"),
            result="The kernel returns nothing: `%out` holds `%heads` * `%tiles` values",
            isa=(
                "`sg_id` and `sg_lane` take NO operand and yield `i32`",
                "shared memory is reached only through `lds_store.f32` / `lds_load.f32` with `i32` byte offsets; there is no `group_shared` instruction",
                "two dispatch dimensions: `group_id 0:i64` and `group_id 1:i64`",
            ),
        )
        pout = drv.zeros(heads * tiles * 4 + 16)
        px = drv.ro(pk_f32(x))
        drv.dispatch([pout, px, heads, tiles, tw], heads + 1, tiles + 1)
        drv.dump(pout, "f32", exp + [0.0] * 4)
        acc = f"spirv-val (vulkan1.2) + cpu_dispatch of a {heads + 1}x{tiles + 1} workgroup grid over {heads}x{tiles} cells of {tw} values; out-of-range workgroups must write nothing."

    aliases = {"%x": ("%x", "%tens", "%acts"), "%out": ("%out", "%cells", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv, is_kernel=True, workgroup=(64, 1, 1),
        shared_bytes=shared, acceptance=acc, tol=2e-3,
    )


FAMILIES: tuple[FamilyDef, ...] = (
    FamilyDef("gpu_vec4_act", "gpu_vulkan", "train", _T_GPU + ("f32x4_vector_ops",), gen_gpu_vec4_act),
    FamilyDef("gpu_sg_lds_norm", "gpu_vulkan", "train", _T_SG, gen_gpu_sg_lds_norm),
    FamilyDef("gpu_pack_sg_dot", "gpu_vulkan", "train", _T_SG + ("q4_nibble_unpack",), gen_gpu_pack_sg_dot),
    FamilyDef("gpu_f16_quads", "gpu_vulkan", "train", _T_HALF, gen_gpu_f16_quads),
    FamilyDef("gpu_tile_head_reduce", "gpu_vulkan", "val", _T_SG, gen_gpu_tile_head_reduce),
)
