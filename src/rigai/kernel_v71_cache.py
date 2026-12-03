"""`v7.1-Kernel` families: descriptor structs, FP16 strided caches, and tree / scan control flow.

- `meta_descriptor`: `meta_desc_affine`, `meta_view_reduce`
- `fp16_strided`: `cache_f16_rows`, `cache_rope_pairs`, `cache_causal_attn`
- `tree_scan`: `tree_path_accept`, `scan_prefix`, `scan_mask_compact`
"""

from __future__ import annotations

import math
import random
import struct

from rigai.kernel_v71_core import (
    Brief,
    Driver,
    FamilyDef,
    KernelProblemSpecV71,
    make_spec,
    pick_aliases,
    pk_f16,
    pk_f32,
    pk_i64,
    pk_u8,
    r16,
    r32,
    rand_f16,
    rand_f32,
)

_MATH = ("std/math.rig",)
_T_META = ("two_operand_load", "meta_struct_field_offsets", "empty_sentinel")
_T_F16 = ("f16_scalar_type_hallucination", "strided_index_arithmetic", "bool_vs_i64_guard_typing")
_T_TREE = ("loop_termination", "redefined_value", "data_dependent_control_flow")


def _softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _field(name: str, ty: str, off: int, base: str = "%meta") -> str:
    """Load one descriptor field: `ptradd.ptr` to it (unless it sits at offset 0), then a one-operand load."""
    if off == 0:
        return f"  %{name}: {ty} = load.{ty} {base}"
    return f"  %p_{name}: ptr = ptradd.ptr {base}, {off}:i64\n  %{name}: {ty} = load.{ty} %p_{name}"


# ---------------------------------------------------------------------------
# 1. meta_desc_affine: strided affine transform driven by a 32-byte descriptor
# ---------------------------------------------------------------------------

def gen_meta_desc_affine(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    layouts = {
        "nfbs": {"n": 0, "flags": 8, "bias": 16, "stride": 24},
        "sbnf": {"stride": 0, "bias": 8, "n": 16, "flags": 24},
        "fnsb": {"flags": 0, "n": 8, "stride": 16, "bias": 24},
        "bsfn": {"bias": 0, "stride": 8, "flags": 16, "n": 24},
    }
    variant = tuple(layouts)[idx % 4]
    off = layouts[variant]
    sentinel = (-1, 0, -1, -2)[idx % 4]
    bias_bit, act_bit = ((1, 2), (2, 1), (1, 4), (4, 1))[idx % 4]
    act = ("relu", "neg", "relu", "abs")[(idx // 4 + idx) % 4]
    act_line = {
        "relu": "  %r: f32 = max.f32 %t, 0.0:f32",
        "neg": "  %r: f32 = sub.f32 0.0:f32, %t",
        "abs": "  %r: f32 = abs.f32 %t",
    }[act]
    act_txt = {"relu": "max(t, 0)", "neg": "-t (computed as 0 - t)", "abs": "|t|"}[act]
    n = rng.choice((5, 6, 8))
    stride = rng.choice((1, 2, 3))
    x = rand_f32(rng, n * stride, -2.0, 2.0)
    bias = rand_f32(rng, n, -1.0, 1.0)
    fn_name = f"{rng.choice(('meta_affine', 'meta_desc_map', 'meta_strided_apply'))}_{variant}_{act}_{idx}"
    fields = "\n".join(_field(k, "ptr" if k == "bias" else "i64", off[k]) for k in sorted(off, key=lambda k: off[k]))
    body = f"""entry:
{fields}
  %n_bad: bool = le.i64 %n, 0:i64
  %s_bad: bool = le.i64 %stride, 0:i64
  %bad: bool = or.bool %n_bad, %s_bad
  br %bad, fail, setup
setup:
  %fb: i64 = and.i64 %flags, {bias_bit}:i64
  %use_b: bool = ne.i64 %fb, 0:i64
  %fa: i64 = and.i64 %flags, {act_bit}:i64
  %use_a: bool = ne.i64 %fa, 0:i64
  %step: i64 = shl.i64 %stride, 2:i64
  br loop(0:i64, %x)
loop(%i: i64, %p: ptr):
  %v: f32 = load.f32 %p
  br %use_b, addb, act(%v)
addb:
  %bp: ptr = elem_ptr.f32 %bias, %i
  %bv: f32 = load.f32 %bp
  %vb: f32 = add.f32 %v, %bv
  br act(%vb)
act(%t: f32):
{act_line}
  %y: f32 = select.f32 %use_a, %r, %t
  %op: ptr = elem_ptr.f32 %out, %i
  store.f32 %op, %y
  %p2: ptr = ptradd.ptr %p, %step
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %p2), fin
fail:
  ret {sentinel}:i64
fin:
  ret %n"""

    def ref(flags: int) -> list[float]:
        out = []
        for i in range(n):
            t = x[i * stride] + (bias[i] if flags & bias_bit else 0.0)
            if flags & act_bit:
                t = {"relu": max(t, 0.0), "neg": -t, "abs": abs(t)}[act]
            out.append(t)
        return out

    order = sorted(off, key=lambda k: off[k])
    desc = {"n": "`i64` element count n", "flags": "`i64` flag word", "bias": "`ptr` to an `f32` bias array", "stride": "`i64` input stride in elements"}
    brief = Brief(
        summary="Apply a descriptor-driven strided transform: read the shape and options from the packed struct `%meta`, then map `%x` into `%out`",
        formula=f"`%out`[i] = act(`%x`[i * stride] + (bias[i] if flag bit {bias_bit} is set else 0)) for i < n, where act(t) = {act_txt} if flag bit {act_bit} is set, else t",
        layout=tuple(f"`%meta` + {off[k]}: {desc[k]}" for k in order) + (
            "`%x` is an `f32` buffer read at byte offset 4 * i * stride; `%out` is a dense `f32` array of n elements",
            f"the flag bits are tested with `and.i64`: value {bias_bit} = add the bias, value {act_bit} = apply the activation",
            "the bias pointer may be null when the bias flag is clear, so bias[i] may only be loaded when that flag is set",
        ),
        steps=(
            "load the four descriptor fields: `ptradd.ptr %meta, OFFSET` then a one-operand `load.i64` / `load.ptr` (the field at offset 0 loads from `%meta` directly)",
            "decode the two flags once, before the loop",
            "for each i load `%x`[i * stride]; branch to a block that adds bias[i] only when the bias flag is set",
            "apply the activation when its flag is set and store the result at `%out`[i]",
        ),
        edges=(f"n <= 0 or stride <= 0 returns the sentinel `{sentinel}:i64` without writing",),
        result="Return n (the number of elements written) as `i64`",
        isa=("`load.i64` and `load.ptr` take exactly one operand: there is no `load.i64 %meta, 8:i64`",),
    )
    params = [("%meta", "ptr"), ("%x", "ptr"), ("%out", "ptr")]
    drv = Driver(fn_name, fn_name)
    px, pb = drv.ro(pk_f32(x)), drv.ro(pk_f32(bias))

    def meta(nv: int, flags: int, sv: int, with_bias: bool) -> str:
        vals = {"n": nv, "flags": flags, "bias": 0, "stride": sv}
        pm = drv.buf(struct.pack("<4q", *(vals[k] for k in order)))
        if with_bias:
            drv.store_ptr(pm, off["bias"], pb)
        return pm

    for flags, with_bias in ((bias_bit | act_bit, True), (act_bit, False), (bias_bit, True), (0, False)):
        pout = drv.zeros(n * 4)
        drv.call_emit([meta(n, flags, stride, with_bias), px, pout], "i64", n)
        drv.dump(pout, "f32", ref(flags))
    pz = drv.buf(pk_f32([5.0, 6.0]))
    drv.call_emit([meta(0, bias_bit, stride, True), px, pz], "i64", sentinel)
    drv.call_emit([meta(n, bias_bit, 0, True), px, pz], "i64", sentinel)
    drv.dump(pz, "f32", [5.0, 6.0])
    aliases = {"%meta": ("%meta", "%desc", "%hdr"), "%x": ("%x", "%src", "%inp"), "%out": ("%out", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=f"{variant}_{act}", phrasing=phrasing, rng=rng, params=p2, ret="i64",
        brief=brief2, body=body2, stub="entry:\n  ret 0:i64" if sentinel != 0 else "entry:\n  ret 1:i64", driver=drv,
        acceptance=f"Native oracle: all four flag combinations (null bias pointer when unused) on n={n}, stride={stride}, plus both sentinel cases.",
    )


# ---------------------------------------------------------------------------
# 2. meta_view_reduce: reduce one row of a 2D view described by a struct
# ---------------------------------------------------------------------------

def gen_meta_view_reduce(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("sum_drcs", "max_rcsd", "sumsq_csdr", "mean_two_level")[idx % 4]
    op = variant.split("_")[0]
    rows, cols = rng.choice((3, 4)), rng.choice((4, 5, 6))
    stride_b = cols * 4 + rng.choice((4, 8, 12))
    mat = [rand_f32(rng, cols, -2.0, 2.0) for _ in range(rows)]
    raw = b"".join(pk_f32(r) + pk_f32([99.0] * ((stride_b - cols * 4) // 4)) for r in mat)
    fn_name = f"{rng.choice(('meta_view', 'meta_row_reduce', 'meta_tensor_row'))}_{variant}_{idx}"
    two = variant == "mean_two_level"
    if two:
        off = {"shape": 0, "data": 8, "stride": 16}
        fields = "\n".join((
            _field("shape", "ptr", 0),
            _field("data", "ptr", 8),
            _field("stride", "i64", 16),
            "  %rows: i64 = load.i64 %shape",
            "  %p_cols: ptr = ptradd.ptr %shape, 8:i64",
            "  %cols: i64 = load.i64 %p_cols",
        ))
        layout = (
            "`%meta` + 0: `ptr` to a 16-byte shape record (`i64` rows at offset 0, `i64` cols at offset 8)",
            "`%meta` + 8: `ptr` to the `f32` data",
            "`%meta` + 16: `i64` row stride in BYTES (at least 4 * cols; the extra bytes are padding)",
        )
    else:
        perm = {"sum_drcs": ("data", "rows", "cols", "stride"), "max_rcsd": ("rows", "cols", "stride", "data"),
                "sumsq_csdr": ("cols", "stride", "data", "rows")}[variant]
        off = {k: 8 * i for i, k in enumerate(perm)}
        fields = "\n".join(_field(k, "ptr" if k == "data" else "i64", off[k]) for k in perm)
        desc = {"data": "`ptr` to the `f32` data", "rows": "`i64` row count", "cols": "`i64` column count",
                "stride": "`i64` row stride in BYTES (at least 4 * cols; the extra bytes are padding)"}
        layout = tuple(f"`%meta` + {off[k]}: {desc[k]}" for k in perm)
    init = "-1e30:f32" if op == "max" else "0.0:f32"
    acc_line = {
        "sum": "  %acc2: f32 = add.f32 %acc, %v",
        "mean": "  %acc2: f32 = add.f32 %acc, %v",
        "max": "  %acc2: f32 = max.f32 %acc, %v",
        "sumsq": "  %acc2: f32 = fma.f32 %v, %v, %acc",
    }[op]
    fin = "fin(%r: f32):\n  ret %r"
    if op == "mean":
        fin = "fin(%r: f32):\n  %cf: f32 = sitofp.f32 %cols\n  %mu: f32 = div.f32 %r, %cf\n  ret %mu"
    oob_val, empty_val = (-1.0, -1e30) if op == "max" else (-1.0, 0.0)
    oob_lit = "-1.0:f32"
    body = f"""entry:
{fields}
  %neg: bool = lt.i64 %row, 0:i64
  %hi: bool = ge.i64 %row, %rows
  %oob: bool = or.bool %neg, %hi
  br %oob, bad, chk
chk:
  %empty: bool = le.i64 %cols, 0:i64
  br %empty, none, setup
setup:
  %ro: i64 = mul.i64 %row, %stride
  %rp: ptr = ptradd.ptr %data, %ro
  br loop(0:i64, {init})
loop(%c: i64, %acc: f32):
  %ep: ptr = elem_ptr.f32 %rp, %c
  %v: f32 = load.f32 %ep
{acc_line}
  %c2: i64 = add.i64 %c, 1:i64
  %m: bool = lt.i64 %c2, %cols
  br %m, loop(%c2, %acc2), fin(%acc2)
bad:
  ret {oob_lit}
none:
  ret {init}
{fin}"""

    def ref(r: int) -> float:
        if r < 0 or r >= rows:
            return oob_val
        v = mat[r]
        return {"sum": sum(v), "mean": sum(v) / cols, "max": max(v), "sumsq": sum(t * t for t in v)}[op]

    what = {"sum": "the sum", "mean": "the arithmetic mean", "max": "the maximum", "sumsq": "the sum of squares"}[op]
    brief = Brief(
        summary=f"Return {what} of one row of a 2D `f32` view whose shape and data pointer live in the struct `%meta`",
        formula=f"result = {what} of the `f32` elements at data + `%row` * stride + 4 * c, for c < cols",
        layout=layout + ("the row stride is in bytes and may be larger than 4 * cols: never read past column cols - 1",),
        steps=(
            "load every descriptor field with `ptradd.ptr` to its offset followed by a one-operand load" + (" (the shape record needs a second hop through its pointer)" if two else ""),
            "check `%row` against the row count, then the column count",
            "point at the row: data + `%row` * stride bytes",
            f"reduce the cols elements of the row ({'start the running maximum at `-1e30:f32`' if op == 'max' else 'start the accumulator at 0'})" + ("; divide by cols converted with `sitofp.f32`" if op == "mean" else ""),
        ),
        edges=(
            f"`%row` < 0 or `%row` >= rows returns the sentinel `{oob_lit}`",
            f"cols <= 0 (with a valid row) returns `{init}`",
        ),
        result="Return the reduction as `f32`",
        isa=("`load.i64` and `load.ptr` take exactly one operand: add the field offset with `ptradd.ptr` first",),
    )
    params = [("%meta", "ptr"), ("%row", "i64")]
    drv = Driver(fn_name, fn_name)
    pdata = drv.ro(raw)

    def meta(rv: int, cv: int) -> str:
        if two:
            ps = drv.buf(struct.pack("<2q", rv, cv))
            pm = drv.buf(struct.pack("<3q", 0, 0, stride_b))
            drv.store_ptr(pm, 0, ps)
            drv.store_ptr(pm, 8, pdata)
            return pm
        vals = {"data": 0, "rows": rv, "cols": cv, "stride": stride_b}
        pm = drv.buf(struct.pack("<4q", *(vals[k] for k in sorted(off, key=lambda k: off[k]))))
        drv.store_ptr(pm, off["data"], pdata)
        return pm

    pm = meta(rows, cols)
    for r in (0, rows - 1, 1, rows, -1):
        drv.call_emit([pm, f"{r}:i64"], "f32", ref(r))
    drv.call_emit([meta(rows, 0), "0:i64"], "f32", empty_val)
    aliases = {"%meta": ("%meta", "%view", "%desc"), "%row": ("%row", "%r_idx")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="f32",
        brief=brief2, body=body2, stub="entry:\n  ret 0.0:f32", driver=drv,
        acceptance=f"Native oracle on a {rows}x{cols} view with padded rows: three valid rows, both out-of-range rows and the empty-column case.",
    )


# ---------------------------------------------------------------------------
# 3. cache_f16_rows: append / scatter / gather / ring writes into FP16 tensors
# ---------------------------------------------------------------------------

def gen_cache_f16_rows(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("append_hpd", "scatter_rows", "gather_rows", "ring_slot")[idx % 4]
    dim = rng.choice((3, 4, 6))
    fn_name = f"{rng.choice(('cache_f16', 'cache_half_store', 'tensor_f16'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name)

    if variant == "append_hpd":
        heads, max_pos = rng.choice((2, 3)), rng.choice((3, 4))
        pos = rng.randrange(1, max_pos)
        src = rand_f32(rng, heads * dim, -2.0, 2.0)
        old = rand_f16(rng, heads * max_pos * dim, -1.0, 1.0)
        params = [("%cache", "ptr"), ("%src", "ptr"), ("%pos", "i64"), ("%n_heads", "i64"), ("%max_pos", "i64"), ("%dim", "i64")]
        body = """entry:
  %neg: bool = lt.i64 %pos, 0:i64
  %full: bool = ge.i64 %pos, %max_pos
  %h_bad: bool = le.i64 %n_heads, 0:i64
  %d_bad: bool = le.i64 %dim, 0:i64
  %b1: bool = or.bool %neg, %full
  %b2: bool = or.bool %h_bad, %d_bad
  %bad: bool = or.bool %b1, %b2
  br %bad, fail, hloop(0:i64)
hloop(%h: i64):
  %hp: i64 = mul.i64 %h, %max_pos
  %slot: i64 = add.i64 %hp, %pos
  %e0: i64 = mul.i64 %slot, %dim
  %co: i64 = shl.i64 %e0, 1:i64
  %crow: ptr = ptradd.ptr %cache, %co
  %so: i64 = mul.i64 %h, %dim
  %srow: ptr = elem_ptr.f32 %src, %so
  br dloop(0:i64)
dloop(%d: i64):
  %sp: ptr = elem_ptr.f32 %srow, %d
  %v: f32 = load.f32 %sp
  %do: i64 = shl.i64 %d, 1:i64
  %cp: ptr = ptradd.ptr %crow, %do
  store16.f32 %cp, %v
  %d2: i64 = add.i64 %d, 1:i64
  %dc: bool = lt.i64 %d2, %dim
  br %dc, dloop(%d2), hnext
hnext:
  %h2: i64 = add.i64 %h, 1:i64
  %hc: bool = lt.i64 %h2, %n_heads
  br %hc, hloop(%h2), fin
fail:
  ret -1:i64
fin:
  %len: i64 = add.i64 %pos, 1:i64
  ret %len"""
        new = list(old)
        for h in range(heads):
            for d in range(dim):
                new[(h * max_pos + pos) * dim + d] = r16(src[h * dim + d])
        brief = Brief(
            summary="Append one time step for every head to a half-float cache laid out `[head][position][dim]`",
            formula="cache[(h * `%max_pos` + `%pos`) * `%dim` + d] = `%src`[h * `%dim` + d] rounded to IEEE half, for h < `%n_heads`, d < `%dim`",
            layout=(
                "`%cache` stores IEEE half-floats (2 bytes each): element index e lives at byte offset 2 * e",
                "the cache order is head-major: head h owns `%max_pos` consecutive positions, each `%dim` halves long",
                "`%src` is an `f32` array of `%n_heads` * `%dim` elements, head-major (stride 4 bytes)",
            ),
            steps=(
                "for each head h compute the first element index (h * `%max_pos` + `%pos`) * `%dim` and turn it into a byte offset (times 2)",
                "copy `%dim` values from the head's `f32` slice into the cache with `store16.f32`",
                "return the new length `%pos` + 1",
            ),
            edges=("`%pos` < 0, `%pos` >= `%max_pos`, `%n_heads` <= 0 or `%dim` <= 0 returns `-1:i64` without writing",),
            result="Return `%pos` + 1 as `i64`",
            isa=("halves are written with `store16.f32` from an `f32` value: there is no `f16` type", "the guard conditions are `bool`: combine them with `or.bool`"),
        )
        pc = drv.buf(pk_f16(old))
        ps = drv.ro(pk_f32(src))
        drv.call_emit([pc, ps, f"{pos}:i64", f"{heads}:i64", f"{max_pos}:i64", f"{dim}:i64"], "i64", pos + 1)
        drv.dump(pc, "f16", new)
        # Position 0 is valid; every guard must reject without writing.
        pc0 = drv.buf(pk_f16(old))
        new0 = list(old)
        for h in range(heads):
            for d in range(dim):
                new0[(h * max_pos) * dim + d] = r16(src[h * dim + d])
        drv.call_emit([pc0, ps, "0:i64", f"{heads}:i64", f"{max_pos}:i64", f"{dim}:i64"], "i64", 1)
        drv.dump(pc0, "f16", new0)
        for bad in ((max_pos, heads, dim), (-1, heads, dim), (pos, 0, dim), (pos, heads, 0)):
            drv.call_emit([pc0, ps, f"{bad[0]}:i64", f"{bad[1]}:i64", f"{max_pos}:i64", f"{bad[2]}:i64"], "i64", -1)
        drv.dump(pc0, "f16", new0)
        ret, stub = "i64", "entry:\n  ret 0:i64"
    elif variant in ("scatter_rows", "gather_rows"):
        rows, count = rng.choice((4, 5)), rng.choice((3, 4))
        idxs = [rng.randrange(rows) for _ in range(count)]
        # Both boundary values are invalid: -1 and exactly `rows`. The last entry is invalid so a
        # row written one element too long lands in the guard region.
        idxs[0] = -1
        idxs[count - 1] = rows
        idxs[1] = rows - 1
        valid = [0 <= r < rows for r in idxs]
        if variant == "scatter_rows":
            # Keep valid targets distinct so the result does not depend on write order.
            pool = rng.sample(range(rows - 1), rows - 1) + [rows - 1]
            idxs = [pool.pop() if ok else r for r, ok in zip(idxs, valid)]
            spare = pool.pop()
            src = rand_f32(rng, count * dim, -2.0, 2.0)
            old = rand_f16(rng, rows * dim, -1.0, 1.0)
            params = [("%cache", "ptr"), ("%src", "ptr"), ("%idx", "ptr"), ("%count", "i64"), ("%rows", "i64"), ("%dim", "i64")]
            body = """entry:
  br chk(0:i64, 0:i64)
chk(%k: i64, %done_n: i64):
  %more: bool = lt.i64 %k, %count
  br %more, pick, fin
pick:
  %ip: ptr = elem_ptr.i64 %idx, %k
  %r: i64 = load.i64 %ip
  %k2: i64 = add.i64 %k, 1:i64
  %lo_ok: bool = ge.i64 %r, 0:i64
  %hi_ok: bool = lt.i64 %r, %rows
  %ok: bool = and.bool %lo_ok, %hi_ok
  br %ok, copy, chk(%k2, %done_n)
copy:
  %ce: i64 = mul.i64 %r, %dim
  %co: i64 = shl.i64 %ce, 1:i64
  %crow: ptr = ptradd.ptr %cache, %co
  %se: i64 = mul.i64 %k, %dim
  %srow: ptr = elem_ptr.f32 %src, %se
  %none: bool = le.i64 %dim, 0:i64
  br %none, counted, dloop(0:i64)
dloop(%d: i64):
  %sp: ptr = elem_ptr.f32 %srow, %d
  %v: f32 = load.f32 %sp
  %do: i64 = shl.i64 %d, 1:i64
  %cp: ptr = ptradd.ptr %crow, %do
  store16.f32 %cp, %v
  %d2: i64 = add.i64 %d, 1:i64
  %dc: bool = lt.i64 %d2, %dim
  br %dc, dloop(%d2), counted
counted:
  %n2: i64 = add.i64 %done_n, 1:i64
  br chk(%k2, %n2)
fin:
  ret %done_n"""
            new = list(old)
            for k, r in enumerate(idxs):
                if 0 <= r < rows:
                    for d in range(dim):
                        new[r * dim + d] = r16(src[k * dim + d])
            brief = Brief(
                summary="Scatter `%count` `f32` rows into a half-float table at the row numbers listed in `%idx`, skipping invalid row numbers",
                formula="for each k < `%count` with 0 <= `%idx`[k] < `%rows`: table[`%idx`[k] * `%dim` + d] = `%src`[k * `%dim` + d] rounded to IEEE half, d < `%dim`",
                layout=(
                    "`%cache` is a table of `%rows` rows of `%dim` IEEE half-floats (2 bytes each, row-major)",
                    "`%src` is a row-major `f32` matrix of `%count` rows and `%dim` columns",
                    "`%idx` is an `i64` array of `%count` target row numbers (stride 8 bytes)",
                ),
                steps=(
                    "for each k load the target row number",
                    "if it is outside 0 .. `%rows`-1 go on to the next k without writing or counting",
                    "otherwise copy the `%dim` values of source row k into the target row with `store16.f32` and count the row",
                ),
                edges=("`%count` <= 0 returns 0", "an out-of-range row number (negative or >= `%rows`) is skipped", "`%dim` <= 0 writes nothing but a valid row still counts"),
                result="Return the number of rows written as `i64`",
                isa=("halves are written with `store16.f32`: there is no `f16` type", "the range test is two `bool` comparisons joined with `and.bool`"),
            )
            pc = drv.buf(pk_f16(old))
            # After the list comes one more VALID row number: reading one entry too many scatters a row.
            ps, pi = drv.ro(pk_f32(src)), drv.ro(pk_i64(idxs + [spare]), poison=None)
            drv.call_emit([pc, ps, pi, f"{count}:i64", f"{rows}:i64", f"{dim}:i64"], "i64", sum(valid))
            drv.dump(pc, "f16", new)
            drv.call_emit([pc, ps, pi, "0:i64", f"{rows}:i64", f"{dim}:i64"], "i64", 0)
            drv.call_emit([pc, ps, pi, f"{count}:i64", f"{rows}:i64", "0:i64"], "i64", sum(valid))
            drv.dump(pc, "f16", new)
            # Row 0 is a valid target.
            pc0 = drv.buf(pk_f16(old))
            new0 = [r16(v) for v in src[:dim]] + old[dim:]
            drv.call_emit([pc0, ps, drv.ro(pk_i64([0, spare]), poison=None), "1:i64", f"{rows}:i64", f"{dim}:i64"], "i64", 1)
            drv.dump(pc0, "f16", new0)
            ret, stub = "i64", "entry:\n  ret 0:i64"
        else:
            table = rand_f16(rng, rows * dim, -2.0, 2.0)
            params = [("%out", "ptr"), ("%table", "ptr"), ("%idx", "ptr"), ("%count", "i64"), ("%rows", "i64"), ("%dim", "i64")]
            body = """entry:
  %c_bad: bool = le.i64 %count, 0:i64
  %d_bad: bool = le.i64 %dim, 0:i64
  %bad: bool = or.bool %c_bad, %d_bad
  br %bad, zero, kloop(0:i64, 0:i64)
kloop(%k: i64, %hits: i64):
  %ip: ptr = elem_ptr.i64 %idx, %k
  %r: i64 = load.i64 %ip
  %lo_ok: bool = ge.i64 %r, 0:i64
  %hi_ok: bool = lt.i64 %r, %rows
  %ok: bool = and.bool %lo_ok, %hi_ok
  %oe: i64 = mul.i64 %k, %dim
  %orow: ptr = elem_ptr.f32 %out, %oe
  %hit: i64 = zext.i64 %ok
  %hits2: i64 = add.i64 %hits, %hit
  br %ok, copy(0:i64), fill(0:i64)
copy(%d: i64):
  %te: i64 = mul.i64 %r, %dim
  %ti: i64 = add.i64 %te, %d
  %to: i64 = shl.i64 %ti, 1:i64
  %tp: ptr = ptradd.ptr %table, %to
  %v: f32 = load16.f32 %tp
  %op: ptr = elem_ptr.f32 %orow, %d
  store.f32 %op, %v
  %d2: i64 = add.i64 %d, 1:i64
  %dc: bool = lt.i64 %d2, %dim
  br %dc, copy(%d2), knext
fill(%z: i64):
  %zp: ptr = elem_ptr.f32 %orow, %z
  store.f32 %zp, 0.0:f32
  %z2: i64 = add.i64 %z, 1:i64
  %zc: bool = lt.i64 %z2, %dim
  br %zc, fill(%z2), knext
knext:
  %k2: i64 = add.i64 %k, 1:i64
  %kc: bool = lt.i64 %k2, %count
  br %kc, kloop(%k2, %hits2), fin(%hits2)
zero:
  ret 0:i64
fin(%res: i64):
  ret %res"""
            exp = []
            for r in idxs:
                exp += table[r * dim:(r + 1) * dim] if 0 <= r < rows else [0.0] * dim
            brief = Brief(
                summary="Gather rows from a half-float table into a dense `f32` matrix, zero-filling the rows whose index is invalid",
                formula="`%out`[k * `%dim` + d] = table[`%idx`[k] * `%dim` + d] widened to `f32` if 0 <= `%idx`[k] < `%rows`, else 0.0, for k < `%count`, d < `%dim`",
                layout=(
                    "`%table` holds `%rows` rows of `%dim` IEEE half-floats (2 bytes each, row-major), read with `load16.f32`",
                    "`%idx` is an `i64` array of `%count` row numbers (stride 8 bytes)",
                    "`%out` is a row-major `f32` matrix of `%count` rows and `%dim` columns",
                ),
                steps=(
                    "for each k load the row number and test 0 <= row < `%rows`",
                    "valid: copy the `%dim` halves of that table row into output row k as `f32`",
                    "invalid: store `0.0:f32` into all `%dim` elements of output row k",
                    "count the valid rows",
                ),
                edges=("`%count` <= 0 or `%dim` <= 0 returns 0 without writing", "a negative or too-large row number produces a zero row and is not counted"),
                result="Return the number of valid rows as `i64`",
                isa=("turn the `bool` range test into `i64` with `zext.i64` before adding it to the count", "halves are read with `load16.f32` into `f32`"),
            )
            pout = drv.zeros(count * dim * 4, fill=255)
            pt, pi = drv.ro(pk_f16(table)), drv.ro(pk_i64(idxs + [1]), poison=None)
            drv.call_emit([pout, pt, pi, f"{count}:i64", f"{rows}:i64", f"{dim}:i64"], "i64", sum(valid))
            drv.dump(pout, "f32", exp)
            # A second list that starts with row 0 and ends with a valid row: the last copy loop
            # then borders the guard region, and index 0 must count as valid.
            idx2 = [0, rows, rows - 1]
            exp2 = table[:dim] + [0.0] * dim + table[(rows - 1) * dim:rows * dim]
            pout2 = drv.zeros(3 * dim * 4, fill=255)
            pi2 = drv.ro(pk_i64(idx2 + [1]), poison=None)
            drv.call_emit([pout2, pt, pi2, "3:i64", f"{rows}:i64", f"{dim}:i64"], "i64", 2)
            drv.dump(pout2, "f32", exp2)
            drv.call_emit([pout2, pt, pi2, "0:i64", f"{rows}:i64", f"{dim}:i64"], "i64", 0)
            drv.call_emit([pout2, pt, pi2, "3:i64", f"{rows}:i64", "0:i64"], "i64", 0)
            drv.dump(pout2, "f32", exp2)
            ret, stub = "i64", "entry:\n  ret 0:i64"
    else:
        cap = rng.choice((3, 4, 5))
        pos = cap + rng.randrange(1, cap)
        vec = rand_f32(rng, dim, -2.0, 2.0)
        old = rand_f16(rng, cap * dim, -1.0, 1.0)
        params = [("%ring", "ptr"), ("%vec", "ptr"), ("%pos", "i64"), ("%cap", "i64"), ("%dim", "i64")]
        body = """entry:
  %neg: bool = lt.i64 %pos, 0:i64
  %c_bad: bool = le.i64 %cap, 0:i64
  %d_bad: bool = le.i64 %dim, 0:i64
  %b1: bool = or.bool %neg, %c_bad
  %bad: bool = or.bool %b1, %d_bad
  br %bad, fail, setup
setup:
  %slot: i64 = rem.i64 %pos, %cap
  %e0: i64 = mul.i64 %slot, %dim
  %bo: i64 = shl.i64 %e0, 1:i64
  %row: ptr = ptradd.ptr %ring, %bo
  br loop(0:i64, %row, %vec)
loop(%d: i64, %dp: ptr, %sp: ptr):
  %v: f32 = load.f32 %sp
  store16.f32 %dp, %v
  %dp2: ptr = ptradd.ptr %dp, 2:i64
  %sp2: ptr = ptradd.ptr %sp, 4:i64
  %d2: i64 = add.i64 %d, 1:i64
  %c: bool = lt.i64 %d2, %dim
  br %c, loop(%d2, %dp2, %sp2), fin
fail:
  ret -1:i64
fin:
  ret %slot"""
        new = list(old)
        slot = pos % cap
        for d in range(dim):
            new[slot * dim + d] = r16(vec[d])
        brief = Brief(
            summary="Write one `f32` vector into a half-float ring buffer at the slot selected by the running position",
            formula="slot = `%pos` mod `%cap`; ring[slot * `%dim` + d] = `%vec`[d] rounded to IEEE half, for d < `%dim`; the return value is slot",
            layout=(
                "`%ring` holds `%cap` slots of `%dim` IEEE half-floats (2 bytes each, slot-major)",
                "`%vec` is an `f32` array of `%dim` elements (stride 4 bytes)",
            ),
            steps=(
                "compute slot = `rem.i64 %pos, %cap`",
                "point at the slot: byte offset 2 * slot * `%dim`",
                "copy the vector with two pointers: the destination advances by 2 bytes, the source by 4 bytes, storing with `store16.f32`",
            ),
            edges=("`%pos` < 0, `%cap` <= 0 or `%dim` <= 0 returns `-1:i64` without writing",),
            result="Return the slot number as `i64`",
            isa=("halves are written with `store16.f32` from an `f32`: there is no `f16` type",),
        )
        pr = drv.buf(pk_f16(old))
        pv = drv.ro(pk_f32(vec))
        drv.call_emit([pr, pv, f"{pos}:i64", f"{cap}:i64", f"{dim}:i64"], "i64", slot)
        drv.dump(pr, "f16", new)
        pr0 = drv.buf(pk_f16(old))
        new0 = list(old)
        for d in range(dim):
            new0[d] = r16(vec[d])
        drv.call_emit([pr0, pv, "0:i64", f"{cap}:i64", f"{dim}:i64"], "i64", 0)
        drv.dump(pr0, "f16", new0)
        drv.call_emit([pr0, pv, "-1:i64", f"{cap}:i64", f"{dim}:i64"], "i64", -1)
        drv.call_emit([pr0, pv, f"{pos}:i64", "0:i64", f"{dim}:i64"], "i64", -1)
        drv.call_emit([pr0, pv, f"{pos}:i64", f"{cap}:i64", "0:i64"], "i64", -1)
        drv.dump(pr0, "f16", new0)
        ret, stub = "i64", "entry:\n  ret 0:i64"

    aliases = {"%cache": ("%cache", "%kv", "%store"), "%src": ("%src", "%vec_in", "%rows_in"), "%out": ("%out", "%dst"), "%idx": ("%idx", "%row_ids")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance="Native oracle: the whole FP16 buffer is read back and compared, including untouched neighbours and the guard cases.",
    )


# ---------------------------------------------------------------------------
# 4. cache_rope_pairs: paired rotation over strided heads
# ---------------------------------------------------------------------------

def gen_cache_rope_pairs(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("f16_inplace_heads", "f32_split_halves", "f16_row_to_f32", "f32_pos_freq")[idx % 4]
    half = rng.choice((2, 3, 4))
    fn_name = f"{rng.choice(('cache_rope', 'cache_pair_rotate', 'tensor_rot2d'))}_{variant}_{idx}"
    ang = [rng.uniform(-2.5, 2.5) for _ in range(half)]
    cs = [r32(math.cos(a)) for a in ang]
    sn = [r32(math.sin(a)) for a in ang]
    rot = """  %ac: f32 = mul.f32 %a, %c
  %bs: f32 = mul.f32 %b, %s
  %na: f32 = sub.f32 %ac, %bs
  %as: f32 = mul.f32 %a, %s
  %nb: f32 = fma.f32 %b, %c, %as"""
    rot_txt = "(a, b) becomes (a * c - b * s, a * s + b * c)"
    tol = 1e-3
    imports: tuple[str, ...] = ()

    if variant == "f16_inplace_heads":
        heads = rng.choice((2, 3))
        x = rand_f16(rng, heads * 2 * half, -1.5, 1.5)
        params = [("%x16", "ptr"), ("%cs", "ptr"), ("%sn", "ptr"), ("%heads", "i64"), ("%half", "i64")]
        body = f"""entry:
  %h_bad: bool = le.i64 %heads, 0:i64
  %p_bad: bool = le.i64 %half, 0:i64
  %bad: bool = or.bool %h_bad, %p_bad
  br %bad, done, setup
setup:
  %hb: i64 = shl.i64 %half, 2:i64
  br hloop(0:i64)
hloop(%h: i64):
  %ho: i64 = mul.i64 %h, %hb
  %row: ptr = ptradd.ptr %x16, %ho
  br ploop(0:i64)
ploop(%p: i64):
  %po: i64 = shl.i64 %p, 2:i64
  %pa: ptr = ptradd.ptr %row, %po
  %pb: ptr = ptradd.ptr %pa, 2:i64
  %a: f32 = load16.f32 %pa
  %b: f32 = load16.f32 %pb
  %cp: ptr = elem_ptr.f32 %cs, %p
  %c: f32 = load.f32 %cp
  %sp: ptr = elem_ptr.f32 %sn, %p
  %s: f32 = load.f32 %sp
{rot}
  store16.f32 %pa, %na
  store16.f32 %pb, %nb
  %p2: i64 = add.i64 %p, 1:i64
  %pc: bool = lt.i64 %p2, %half
  br %pc, ploop(%p2), hnext
hnext:
  %h2: i64 = add.i64 %h, 1:i64
  %hc: bool = lt.i64 %h2, %heads
  br %hc, hloop(%h2), done
done:
  ret"""
        exp = list(x)
        for h in range(heads):
            for p in range(half):
                a, b = x[h * 2 * half + 2 * p], x[h * 2 * half + 2 * p + 1]
                exp[h * 2 * half + 2 * p] = a * cs[p] - b * sn[p]
                exp[h * 2 * half + 2 * p + 1] = a * sn[p] + b * cs[p]
        brief = Brief(
            summary="Rotate interleaved value pairs in place for every head of a half-float tensor laid out `[head][2 * half]`",
            formula=f"for head h and pair p < `%half`, with a = x[h][2p], b = x[h][2p + 1], c = `%cs`[p], s = `%sn`[p]: {rot_txt}",
            layout=(
                "`%x16` holds `%heads` * 2 * `%half` IEEE half-floats (2 bytes each): head h starts at byte offset 4 * h * `%half`",
                "pair p of a head is the two adjacent halves at element 2p and 2p + 1",
                "`%cs` and `%sn` are `f32` tables of `%half` cosines and sines, shared by all heads",
            ),
            steps=(
                "for each head point at its first half",
                "for each pair read both halves with `load16.f32` and load c and s for that pair",
                "compute the rotated pair and write both values back with `store16.f32`",
            ),
            edges=("`%heads` <= 0 or `%half` <= 0 returns without touching memory",),
            result="The function returns nothing: every pair of every head is rotated in place",
            isa=("halves are read with `load16.f32` and written with `store16.f32`; the arithmetic is `f32`",),
        )
        drv = Driver(fn_name, fn_name)
        px = drv.buf(pk_f16(x))
        pc, ps = drv.ro(pk_f32(cs)), drv.ro(pk_f32(sn))
        drv.call([px, pc, ps, f"{heads}:i64", f"{half}:i64"], "void")
        drv.dump(px, "f16", exp)
        pz = drv.buf(pk_f16([0.5, 0.25]))
        drv.call([pz, pc, ps, "0:i64", f"{half}:i64"], "void")
        drv.call([pz, pc, ps, f"{heads}:i64", "0:i64"], "void")
        drv.dump(pz, "f16", [0.5, 0.25])
        ret, stub, tol = "void", "entry:\n  ret", 4e-3
    elif variant == "f32_split_halves":
        heads = rng.choice((2, 3))
        x = rand_f32(rng, heads * 2 * half, -1.5, 1.5)
        params = [("%x", "ptr"), ("%cs", "ptr"), ("%sn", "ptr"), ("%heads", "i64"), ("%half", "i64")]
        body = f"""entry:
  %h_bad: bool = le.i64 %heads, 0:i64
  %p_bad: bool = le.i64 %half, 0:i64
  %bad: bool = or.bool %h_bad, %p_bad
  br %bad, done, setup
setup:
  %dim: i64 = shl.i64 %half, 1:i64
  br hloop(0:i64)
hloop(%h: i64):
  %he: i64 = mul.i64 %h, %dim
  %lo: ptr = elem_ptr.f32 %x, %he
  %hi: ptr = elem_ptr.f32 %lo, %half
  br ploop(0:i64)
ploop(%p: i64):
  %pa: ptr = elem_ptr.f32 %lo, %p
  %pb: ptr = elem_ptr.f32 %hi, %p
  %a: f32 = load.f32 %pa
  %b: f32 = load.f32 %pb
  %cp: ptr = elem_ptr.f32 %cs, %p
  %c: f32 = load.f32 %cp
  %sp: ptr = elem_ptr.f32 %sn, %p
  %s: f32 = load.f32 %sp
{rot}
  store.f32 %pa, %na
  store.f32 %pb, %nb
  %p2: i64 = add.i64 %p, 1:i64
  %pc: bool = lt.i64 %p2, %half
  br %pc, ploop(%p2), hnext
hnext:
  %h2: i64 = add.i64 %h, 1:i64
  %hc: bool = lt.i64 %h2, %heads
  br %hc, hloop(%h2), done
done:
  ret"""
        exp = list(x)
        for h in range(heads):
            for p in range(half):
                ia, ib = h * 2 * half + p, h * 2 * half + half + p
                a, b = x[ia], x[ib]
                exp[ia] = a * cs[p] - b * sn[p]
                exp[ib] = a * sn[p] + b * cs[p]
        brief = Brief(
            summary="Rotate split-half value pairs in place for every head of an `f32` tensor laid out `[head][2 * half]`",
            formula=f"for head h and pair p < `%half`, with a = x[h][p], b = x[h][p + `%half`], c = `%cs`[p], s = `%sn`[p]: {rot_txt}",
            layout=(
                "`%x` is an `f32` array of `%heads` * 2 * `%half` elements: head h starts at element 2 * h * `%half`",
                "pair p of a head joins element p of the head's first half with element p of its second half (NOT adjacent elements)",
                "`%cs` and `%sn` are `f32` tables of `%half` cosines and sines, shared by all heads",
            ),
            steps=(
                "for each head point at its first half and at its second half (`%half` elements later)",
                "for each pair load a from the first half, b from the second half, and c and s from the tables",
                "store the rotated a back into the first half and the rotated b into the second half",
            ),
            edges=("`%heads` <= 0 or `%half` <= 0 returns without touching memory",),
            result="The function returns nothing: every pair of every head is rotated in place",
            isa=("nested loops over heads and pairs with `elem_ptr.f32` addressing",),
        )
        drv = Driver(fn_name, fn_name)
        px = drv.buf(pk_f32(x))
        pc, ps = drv.ro(pk_f32(cs)), drv.ro(pk_f32(sn))
        drv.call([px, pc, ps, f"{heads}:i64", f"{half}:i64"], "void")
        drv.dump(px, "f32", exp)
        pz = drv.buf(pk_f32([0.5, 0.25]))
        drv.call([pz, pc, ps, f"{heads}:i64", "0:i64"], "void")
        drv.call([pz, pc, ps, "0:i64", f"{half}:i64"], "void")
        drv.dump(pz, "f32", [0.5, 0.25])
        ret, stub = "void", "entry:\n  ret"
    elif variant == "f16_row_to_f32":
        n_pos = rng.choice((3, 4))
        pos = rng.randrange(1, n_pos)
        cache = rand_f16(rng, n_pos * 2 * half, -1.5, 1.5)
        params = [("%out", "ptr"), ("%cache", "ptr"), ("%cs", "ptr"), ("%sn", "ptr"), ("%pos", "i64"), ("%half", "i64")]
        body = f"""entry:
  %neg: bool = lt.i64 %pos, 0:i64
  %p_bad: bool = le.i64 %half, 0:i64
  %bad: bool = or.bool %neg, %p_bad
  br %bad, fail, setup
setup:
  %re: i64 = mul.i64 %pos, %half
  %ro: i64 = shl.i64 %re, 2:i64
  %row: ptr = ptradd.ptr %cache, %ro
  br ploop(0:i64)
ploop(%p: i64):
  %po: i64 = shl.i64 %p, 2:i64
  %pa: ptr = ptradd.ptr %row, %po
  %pb: ptr = ptradd.ptr %pa, 2:i64
  %a: f32 = load16.f32 %pa
  %b: f32 = load16.f32 %pb
  %cp: ptr = elem_ptr.f32 %cs, %p
  %c: f32 = load.f32 %cp
  %sp: ptr = elem_ptr.f32 %sn, %p
  %s: f32 = load.f32 %sp
{rot}
  %oe: i64 = shl.i64 %p, 1:i64
  %oa: ptr = elem_ptr.f32 %out, %oe
  store.f32 %oa, %na
  %ob: ptr = ptradd.ptr %oa, 4:i64
  store.f32 %ob, %nb
  %p2: i64 = add.i64 %p, 1:i64
  %pc: bool = lt.i64 %p2, %half
  br %pc, ploop(%p2), fin
fail:
  ret 0:i64
fin:
  %cnt: i64 = shl.i64 %half, 1:i64
  ret %cnt"""
        exp = []
        for p in range(half):
            a, b = cache[pos * 2 * half + 2 * p], cache[pos * 2 * half + 2 * p + 1]
            exp += [a * cs[p] - b * sn[p], a * sn[p] + b * cs[p]]
        brief = Brief(
            summary="Read one position row from a half-float cache, rotate its interleaved pairs and write the result as `f32`",
            formula=f"with a = cache[`%pos`][2p], b = cache[`%pos`][2p + 1], c = `%cs`[p], s = `%sn`[p]: `%out`[2p] = a * c - b * s and `%out`[2p + 1] = a * s + b * c, for p < `%half`",
            layout=(
                "`%cache` is laid out `[position][2 * half]` in IEEE half-floats: row `%pos` starts at byte offset 4 * `%pos` * `%half`",
                "`%out` is an `f32` array of 2 * `%half` elements; the cache itself is not modified",
                "`%cs` and `%sn` are `f32` tables of `%half` cosines and sines",
            ),
            steps=(
                "point at the cache row of `%pos`",
                "for each pair read both halves with `load16.f32` and load c and s",
                "store the rotated pair into `%out`[2p] and `%out`[2p + 1] as `f32`",
            ),
            edges=("`%pos` < 0 or `%half` <= 0 writes nothing and returns `0:i64`",),
            result="Return the number of `f32` values written (2 * `%half`) as `i64`",
            isa=("halves are read with `load16.f32` into `f32`: there is no `f16` type",),
        )
        drv = Driver(fn_name, fn_name)
        pout = drv.zeros(2 * half * 4)
        pk, pc, ps = drv.ro(pk_f16(cache)), drv.ro(pk_f32(cs)), drv.ro(pk_f32(sn))
        drv.call_emit([pout, pk, pc, ps, f"{pos}:i64", f"{half}:i64"], "i64", 2 * half)
        drv.dump(pout, "f32", exp)
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, pk, pc, ps, "-1:i64", f"{half}:i64"], "i64", 0)
        drv.call_emit([pz, pk, pc, ps, f"{pos}:i64", "0:i64"], "i64", 0)
        drv.dump(pz, "f32", [5.0, 6.0])
        p0 = drv.zeros(2 * half * 4)
        exp0 = []
        for p in range(half):
            a, b = cache[2 * p], cache[2 * p + 1]
            exp0 += [a * cs[p] - b * sn[p], a * sn[p] + b * cs[p]]
        drv.call_emit([p0, pk, pc, ps, "0:i64", f"{half}:i64"], "i64", 2 * half)
        drv.dump(p0, "f32", exp0)
        ret, stub = "i64", "entry:\n  ret 0:i64"
    else:
        pos = rng.choice((1, 2, 3, 5))
        freq = [r32(round(rng.uniform(0.05, 0.9), 3)) for _ in range(half)]
        x = rand_f32(rng, 2 * half, -1.5, 1.5)
        params = [("%x", "ptr"), ("%freq", "ptr"), ("%pos", "i64"), ("%half", "i64")]
        imports = _MATH
        body = f"""entry:
  %p_bad: bool = le.i64 %half, 0:i64
  br %p_bad, done, setup
setup:
  %pf: f32 = sitofp.f32 %pos
  br ploop(0:i64)
ploop(%p: i64):
  %fp: ptr = elem_ptr.f32 %freq, %p
  %f: f32 = load.f32 %fp
  %th: f32 = mul.f32 %pf, %f
  %c: f32 = cos.f32 %th
  %s: f32 = sin.f32 %th
  %pe: i64 = shl.i64 %p, 1:i64
  %pa: ptr = elem_ptr.f32 %x, %pe
  %pb: ptr = ptradd.ptr %pa, 4:i64
  %a: f32 = load.f32 %pa
  %b: f32 = load.f32 %pb
{rot}
  store.f32 %pa, %na
  store.f32 %pb, %nb
  %p2: i64 = add.i64 %p, 1:i64
  %pc: bool = lt.i64 %p2, %half
  br %pc, ploop(%p2), done
done:
  ret"""
        exp = []
        for p in range(half):
            th = r32(pos * freq[p])
            a, b = x[2 * p], x[2 * p + 1]
            exp += [a * math.cos(th) - b * math.sin(th), a * math.sin(th) + b * math.cos(th)]
        brief = Brief(
            summary="Rotate the interleaved pairs of an `f32` vector in place by a position-dependent angle",
            formula=f"theta_p = `%pos` * `%freq`[p]; with a = `%x`[2p], b = `%x`[2p + 1], c = cos(theta_p), s = sin(theta_p): {rot_txt}",
            layout=(
                "`%x` is an `f32` array of 2 * `%half` elements, pair p = elements 2p and 2p + 1",
                "`%freq` is an `f32` array of `%half` angular frequencies",
                "`%pos` is an `i64` position",
            ),
            steps=(
                "convert `%pos` to `f32` once with `sitofp.f32`",
                "for each pair compute theta = position * frequency, then `cos.f32` and `sin.f32` of it",
                "load the pair, rotate it and store both values back",
            ),
            edges=("`%half` <= 0 returns without touching memory",),
            result="The function returns nothing: `%x` is rotated in place",
            isa=("`%pos` is `i64` and the frequency is `f32`: convert before multiplying", "use `cos.f32` and `sin.f32`"),
        )
        drv = Driver(fn_name, fn_name, imports=_MATH)
        px = drv.buf(pk_f32(x))
        pf = drv.ro(pk_f32(freq))
        drv.call([px, pf, f"{pos}:i64", f"{half}:i64"], "void")
        drv.dump(px, "f32", exp)
        pz = drv.buf(pk_f32([0.5, 0.25]))
        drv.call([pz, pf, f"{pos}:i64", "0:i64"], "void")
        drv.dump(pz, "f32", [0.5, 0.25])
        ret, stub = "void", "entry:\n  ret"

    aliases = {"%x": ("%x", "%qk", "%vecs"), "%cs": ("%cs", "%cos_tab"), "%sn": ("%sn", "%sin_tab"), "%out": ("%out", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv, imports=imports, tol=tol,
        acceptance=f"Native oracle on {half} pairs per row against a double-precision rotation, plus the guard case.",
    )


# ---------------------------------------------------------------------------
# 5. cache_causal_attn: causal-masked score weighting over an FP16 value cache
# ---------------------------------------------------------------------------

def gen_cache_causal_attn(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("two_pass_f16", "window_f16", "weights_only", "mask_bytes_f16")[idx % 4]
    seq = rng.choice((5, 6, 8))
    dim = rng.choice((3, 4))
    s = rand_f32(rng, seq, -2.5, 2.5)
    vals = rand_f16(rng, seq * dim, -2.0, 2.0)
    fn_name = f"{rng.choice(('cache_causal_mix', 'cache_attn_weighted', 'tensor_causal_blend'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, imports=_MATH)
    accum = """tloop(%t: i64, %l: f32):
  %sp: ptr = elem_ptr.f32 %scores, %t
  %sv: f32 = load.f32 %sp
  %ds: f32 = sub.f32 %sv, %m
  %w: f32 = exp.f32 %ds
  %l2: f32 = add.f32 %l, %w
  %te: i64 = mul.i64 %t, %dim
  %to: i64 = shl.i64 %te, 1:i64
  %vrow: ptr = ptradd.ptr %vals16, %to
  br dloop(0:i64)
dloop(%d: i64):
  %do: i64 = shl.i64 %d, 1:i64
  %vp: ptr = ptradd.ptr %vrow, %do
  %vv: f32 = load16.f32 %vp
  %op: ptr = elem_ptr.f32 %out, %d
  %ov: f32 = load.f32 %op
  %nv: f32 = fma.f32 %w, %vv, %ov
  store.f32 %op, %nv
  %d2: i64 = add.i64 %d, 1:i64
  %dc: bool = lt.i64 %d2, %dim
  br %dc, dloop(%d2), tnext"""
    norm = """norm(%q: i64, %lf: f32):
  %qp: ptr = elem_ptr.f32 %out, %q
  %qv: f32 = load.f32 %qp
  %qn: f32 = div.f32 %qv, %lf
  store.f32 %qp, %qn
  %q2: i64 = add.i64 %q, 1:i64
  %qc: bool = lt.i64 %q2, %dim
  br %qc, norm(%q2, %lf), fin"""
    zfill = """zfill(%z: i64):
  %zp: ptr = elem_ptr.f32 %out, %z
  store.f32 %zp, 0.0:f32
  %z2: i64 = add.i64 %z, 1:i64
  %zc: bool = lt.i64 %z2, %dim
  br %zc, zfill(%z2), {after}"""

    def blend(ts: list[int]) -> list[float]:
        w = _softmax([s[t] for t in ts])
        return [sum(w[k] * vals[t * dim + d] for k, t in enumerate(ts)) for d in range(dim)]

    val_layout = "`%vals16` is laid out `[position][dim]` in IEEE half-floats: row t starts at byte offset 2 * t * `%dim` (read with `load16.f32`)"
    isa = ("halves are read with `load16.f32` into `f32`: there is no `f16` type", "use `exp.f32` and `max.f32`; no helper function exists for the maximum or the softmax")

    if variant in ("two_pass_f16", "window_f16"):
        window = variant == "window_f16"
        pos = rng.randrange(2, seq)
        if window:
            win = rng.choice((2, 3))
            params = [("%out", "ptr"), ("%scores", "ptr"), ("%vals16", "ptr"), ("%pos", "i64"), ("%win", "i64"), ("%dim", "i64")]
            head = """entry:
  %neg: bool = lt.i64 %pos, 0:i64
  %w_bad: bool = le.i64 %win, 0:i64
  %d_bad: bool = le.i64 %dim, 0:i64
  %b1: bool = or.bool %neg, %w_bad
  %bad: bool = or.bool %b1, %d_bad
  br %bad, none, setup
setup:
  %lo0: i64 = sub.i64 %pos, %win
  %lo1: i64 = add.i64 %lo0, 1:i64
  %first: i64 = max.i64 %lo1, 0:i64
  %last: i64 = add.i64 %pos, 0:i64
  br mx(%first, -1e30:f32)"""
            ts = list(range(max(0, pos - win + 1), pos + 1))
            start = "%first"
        else:
            params = [("%out", "ptr"), ("%scores", "ptr"), ("%vals16", "ptr"), ("%pos", "i64"), ("%seq", "i64"), ("%dim", "i64")]
            head = """entry:
  %neg: bool = lt.i64 %pos, 0:i64
  %s_bad: bool = le.i64 %seq, 0:i64
  %d_bad: bool = le.i64 %dim, 0:i64
  %b1: bool = or.bool %neg, %s_bad
  %bad: bool = or.bool %b1, %d_bad
  br %bad, none, setup
setup:
  %cap: i64 = sub.i64 %seq, 1:i64
  %last: i64 = min.i64 %pos, %cap
  br mx(0:i64, -1e30:f32)"""
            ts = list(range(0, min(pos, seq - 1) + 1))
            start = "0:i64"
        body = f"""{head}
mx(%i: i64, %mr: f32):
  %mp: ptr = elem_ptr.f32 %scores, %i
  %mv: f32 = load.f32 %mp
  %mr2: f32 = max.f32 %mr, %mv
  %i2: i64 = add.i64 %i, 1:i64
  %ic: bool = le.i64 %i2, %last
  br %ic, mx(%i2, %mr2), got(%mr2)
got(%m: f32):
  br zfill(0:i64)
{zfill.format(after=f"tloop({start}, 0.0:f32)")}
{accum}
tnext:
  %t2: i64 = add.i64 %t, 1:i64
  %tc: bool = le.i64 %t2, %last
  br %tc, tloop(%t2, %l2), norm(0:i64, %l2)
{norm}
none:
  ret 0:i64
fin:
  %cnt0: i64 = sub.i64 %last, {start}
  %cnt: i64 = add.i64 %cnt0, 1:i64
  ret %cnt"""
        rng_txt = "t from max(0, `%pos` - `%win` + 1) to `%pos`" if window else "t from 0 to min(`%pos`, `%seq` - 1)"
        brief = Brief(
            summary=("Causal sliding-window attention blend: mix the last `%win` cached value rows up to `%pos` with softmax weights of their scores" if window else
                     "Causal attention blend: mix the cached value rows up to and including `%pos` with softmax weights of their scores"),
            formula=f"`%out`[d] = sum over visible t of softmax(visible scores)[t] * vals[t][d], visible = {rng_txt}; positions after `%pos` never contribute",
            layout=(
                "`%scores` is an `f32` array with one score per position (stride 4 bytes)",
                val_layout,
                "`%out` is an `f32` vector of `%dim` elements used as the accumulator",
            ),
            steps=(
                f"work out the visible range ({rng_txt})",
                "pass 1: maximum of the visible scores, starting the running maximum at `-1e30:f32`",
                "zero `%out`; pass 2: for each visible t take w = exp(score - max), add w to the weight sum and add w * vals[t][d] to `%out`[d] for every d",
                "pass 3: divide every `%out`[d] by the weight sum",
            ),
            edges=(
                ("`%pos` < 0, `%win` <= 0 or `%dim` <= 0 writes nothing and returns `0:i64`" if window else
                 "`%pos` < 0, `%seq` <= 0 or `%dim` <= 0 writes nothing and returns `0:i64`"),
                ("a window that would start before position 0 is cut off at 0 (`max.i64`)" if window else
                 "`%pos` beyond the last cached position is cut off at `%seq` - 1 (`min.i64`)"),
            ),
            result="Return the number of visible positions as `i64`",
            isa=isa,
        )
        # One spare slot with a plain sentinel after the `dim` outputs: an inner loop that runs one
        # column too far changes it.
        pout = drv.buf(pk_f32([7.25] * (dim + 1)))
        ps, pv = drv.ro(pk_f32(s)), drv.ro(pk_f16(vals))
        mid = f"{win}:i64" if window else f"{seq}:i64"
        drv.call_emit([pout, ps, pv, f"{pos}:i64", mid, f"{dim}:i64"], "i64", len(ts))
        drv.dump(pout, "f32", blend(ts) + [7.25])
        # Wide scores: the visible maximum is at the last, then the second-to-last, visible
        # position, and a larger score sits just after `pos`. A wrong pivot overflows `exp`; a
        # leaked future position changes the mix.
        for top in (ts[-1], ts[-2]):
            wide = list(s)
            wide[ts[0]] = -800.0
            wide[top] = 1000.0
            if pos + 1 < seq:
                wide[pos + 1] = 2000.0
            pout_w = drv.zeros(dim * 4, fill=255)
            drv.call_emit([pout_w, drv.ro(pk_f32(wide)), pv, f"{pos}:i64", mid, f"{dim}:i64"], "i64", len(ts))
            drv.dump(pout_w, "f32", [vals[top * dim + d] for d in range(dim)])
        if not window:
            p0 = drv.zeros(dim * 4, fill=255)
            drv.call_emit([p0, ps, pv, "0:i64", mid, f"{dim}:i64"], "i64", 1)
            drv.dump(p0, "f32", vals[:dim])
        pout2 = drv.zeros(dim * 4, fill=255)
        if window:
            drv.call_emit([pout2, ps, pv, "0:i64", mid, f"{dim}:i64"], "i64", 1)
            drv.dump(pout2, "f32", blend([0]))
        else:
            drv.call_emit([pout2, ps, pv, f"{seq + 3}:i64", mid, f"{dim}:i64"], "i64", seq)
            drv.dump(pout2, "f32", blend(list(range(seq))))
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, ps, pv, "-1:i64", mid, f"{dim}:i64"], "i64", 0)
        drv.call_emit([pz, ps, pv, f"{pos}:i64", "0:i64", f"{dim}:i64"], "i64", 0)
        drv.call_emit([pz, ps, pv, f"{pos}:i64", mid, "0:i64"], "i64", 0)
        drv.dump(pz, "f32", [5.0, 6.0])
        ret, stub = "i64", "entry:\n  ret 0:i64"
    elif variant == "weights_only":
        pos = rng.randrange(1, seq - 1)
        params = [("%w_out", "ptr"), ("%scores", "ptr"), ("%pos", "i64"), ("%seq", "i64")]
        body = """entry:
  %neg: bool = lt.i64 %pos, 0:i64
  %s_bad: bool = le.i64 %seq, 0:i64
  %bad: bool = or.bool %neg, %s_bad
  br %bad, none, setup
setup:
  %cap: i64 = sub.i64 %seq, 1:i64
  %last: i64 = min.i64 %pos, %cap
  br mx(0:i64, -1e30:f32)
mx(%i: i64, %mr: f32):
  %mp: ptr = elem_ptr.f32 %scores, %i
  %mv: f32 = load.f32 %mp
  %mr2: f32 = max.f32 %mr, %mv
  %i2: i64 = add.i64 %i, 1:i64
  %ic: bool = le.i64 %i2, %last
  br %ic, mx(%i2, %mr2), ex(0:i64, 0.0:f32, %mr2)
ex(%t: i64, %l: f32, %m: f32):
  %sp: ptr = elem_ptr.f32 %scores, %t
  %sv: f32 = load.f32 %sp
  %ds: f32 = sub.f32 %sv, %m
  %e: f32 = exp.f32 %ds
  %vis: bool = le.i64 %t, %last
  %w: f32 = select.f32 %vis, %e, 0.0:f32
  %wp: ptr = elem_ptr.f32 %w_out, %t
  store.f32 %wp, %w
  %l2: f32 = add.f32 %l, %w
  %t2: i64 = add.i64 %t, 1:i64
  %tc: bool = lt.i64 %t2, %seq
  br %tc, ex(%t2, %l2, %m), nm(0:i64, %l2)
nm(%q: i64, %lf: f32):
  %qp: ptr = elem_ptr.f32 %w_out, %q
  %qv: f32 = load.f32 %qp
  %qn: f32 = div.f32 %qv, %lf
  store.f32 %qp, %qn
  %q2: i64 = add.i64 %q, 1:i64
  %qc: bool = lt.i64 %q2, %seq
  br %qc, nm(%q2, %lf), fin
none:
  ret 0:i64
fin:
  %cnt: i64 = add.i64 %last, 1:i64
  ret %cnt"""
        last = min(pos, seq - 1)
        w = _softmax(s[: last + 1]) + [0.0] * (seq - last - 1)
        brief = Brief(
            summary="Write causal attention weights for ALL `%seq` positions: a softmax over the positions up to `%pos`, and exactly zero for every later position",
            formula="`%w_out`[t] = softmax(`%scores`[0 .. last])[t] for t <= last and 0.0 for t > last, with last = min(`%pos`, `%seq` - 1)",
            layout=("`%scores` and `%w_out` are `f32` arrays of `%seq` elements (stride 4 bytes)",),
            steps=(
                "last = min(`%pos`, `%seq` - 1)",
                "pass 1: maximum of the scores 0 .. last, starting the running maximum at `-1e30:f32`",
                "pass 2 over all `%seq` positions: store exp(score - max) if the position is visible (t <= last), else 0.0, and sum what was stored",
                "pass 3 over all `%seq` positions: divide by the sum",
            ),
            edges=("`%pos` < 0 or `%seq` <= 0 writes nothing and returns `0:i64`", "positions after `%pos` get weight exactly 0.0: they must not enter the maximum either"),
            result="Return the number of visible positions (last + 1) as `i64`",
            isa=("mask with `select.f32` on the `bool` visibility test", "use `exp.f32` and `max.f32`; no helper function exists"),
        )
        pw = drv.zeros(seq * 4, fill=255)
        ps = drv.ro(pk_f32(s))
        drv.call_emit([pw, ps, f"{pos}:i64", f"{seq}:i64"], "i64", last + 1)
        drv.dump(pw, "f32", w)
        wide = list(s)
        wide[0], wide[last], wide[last + 1] = -800.0, 1000.0, 2000.0
        pww = drv.zeros(seq * 4, fill=255)
        drv.call_emit([pww, drv.ro(pk_f32(wide)), f"{pos}:i64", f"{seq}:i64"], "i64", last + 1)
        drv.dump(pww, "f32", _softmax(wide[: last + 1]) + [0.0] * (seq - last - 1))
        pall = drv.zeros(seq * 4, fill=255)
        drv.call_emit([pall, ps, f"{seq + 2}:i64", f"{seq}:i64"], "i64", seq)
        drv.dump(pall, "f32", _softmax(s))
        p0 = drv.zeros(seq * 4, fill=255)
        drv.call_emit([p0, ps, "0:i64", f"{seq}:i64"], "i64", 1)
        drv.dump(p0, "f32", [1.0] + [0.0] * (seq - 1))
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, ps, "-1:i64", f"{seq}:i64"], "i64", 0)
        drv.call_emit([pz, ps, f"{pos}:i64", "0:i64"], "i64", 0)
        drv.dump(pz, "f32", [5.0, 6.0])
        ret, stub = "i64", "entry:\n  ret 0:i64"
    else:
        mask = [rng.randint(0, 1) for _ in range(seq)]
        mask[0], mask[1] = 0, 1
        params = [("%out", "ptr"), ("%scores", "ptr"), ("%vals16", "ptr"), ("%mask", "ptr"), ("%seq", "i64"), ("%dim", "i64")]
        body = f"""entry:
  %s_bad: bool = le.i64 %seq, 0:i64
  %d_bad: bool = le.i64 %dim, 0:i64
  %bad: bool = or.bool %s_bad, %d_bad
  br %bad, none, zfill(0:i64)
{zfill.format(after="mx(0:i64, -1e30:f32, 0:i64)")}
mx(%i: i64, %mr: f32, %kept: i64):
  %kp: ptr = ptradd.ptr %mask, %i
  %kb: i64 = load8.i64 %kp
  %keep: bool = ne.i64 %kb, 0:i64
  %mp: ptr = elem_ptr.f32 %scores, %i
  %mv: f32 = load.f32 %mp
  %me: f32 = select.f32 %keep, %mv, -1e30:f32
  %mr2: f32 = max.f32 %mr, %me
  %k1: i64 = zext.i64 %keep
  %kept2: i64 = add.i64 %kept, %k1
  %i2: i64 = add.i64 %i, 1:i64
  %ic: bool = lt.i64 %i2, %seq
  br %ic, mx(%i2, %mr2, %kept2), got(%mr2, %kept2)
got(%m: f32, %nk: i64):
  %any: bool = gt.i64 %nk, 0:i64
  br %any, tchk(0:i64, 0.0:f32), fin
tchk(%t: i64, %l: f32):
  %tp: ptr = ptradd.ptr %mask, %t
  %tb: i64 = load8.i64 %tp
  %tk: bool = ne.i64 %tb, 0:i64
  br %tk, row, tnext(%l)
row:
  %sp: ptr = elem_ptr.f32 %scores, %t
  %sv: f32 = load.f32 %sp
  %ds: f32 = sub.f32 %sv, %m
  %w: f32 = exp.f32 %ds
  %l2: f32 = add.f32 %l, %w
  %te: i64 = mul.i64 %t, %dim
  %to: i64 = shl.i64 %te, 1:i64
  %vrow: ptr = ptradd.ptr %vals16, %to
  br dloop(0:i64)
dloop(%d: i64):
  %do: i64 = shl.i64 %d, 1:i64
  %vp: ptr = ptradd.ptr %vrow, %do
  %vv: f32 = load16.f32 %vp
  %op: ptr = elem_ptr.f32 %out, %d
  %ov: f32 = load.f32 %op
  %nv: f32 = fma.f32 %w, %vv, %ov
  store.f32 %op, %nv
  %d2: i64 = add.i64 %d, 1:i64
  %dc: bool = lt.i64 %d2, %dim
  br %dc, dloop(%d2), tnext(%l2)
tnext(%ln: f32):
  %t2: i64 = add.i64 %t, 1:i64
  %tc: bool = lt.i64 %t2, %seq
  br %tc, tchk(%t2, %ln), norm(0:i64, %ln)
{norm}
none:
  ret 0:i64
fin:
  ret %nk"""
        ts = [t for t in range(seq) if mask[t]]
        brief = Brief(
            summary="Masked attention blend: mix the cached value rows whose mask byte is non-zero, weighted by the softmax of their scores",
            formula="`%out`[d] = sum over kept t of softmax(kept scores)[t] * vals[t][d], kept means `%mask`[t] != 0",
            layout=(
                "`%scores` is an `f32` array of `%seq` scores",
                val_layout,
                "`%mask` holds `%seq` bytes (`load8.i64`): 0 = the position is hidden",
                "`%out` is an `f32` vector of `%dim` elements used as the accumulator",
            ),
            steps=(
                "zero `%out`",
                "pass 1: maximum of the kept scores (a hidden position counts as `-1e30:f32`) and the number of kept positions",
                "pass 2: for each kept t take w = exp(score - max), add w to the weight sum and add w * vals[t][d] to `%out`[d]; hidden positions are skipped by a branch",
                "pass 3: divide every `%out`[d] by the weight sum",
            ),
            edges=("`%seq` <= 0 or `%dim` <= 0 writes nothing and returns `0:i64`", "if no position is kept, `%out` stays all zero and the result is 0 (no division)"),
            result="Return the number of kept positions as `i64`",
            isa=isa + ("turn the mask test into `i64` with `zext.i64` before adding it to the count",),
        )
        pout = drv.buf(pk_f32([7.25] * (dim + 1)))
        ps, pv, pm = drv.ro(pk_f32(s)), drv.ro(pk_f16(vals)), drv.ro(pk_u8(mask))
        drv.call_emit([pout, ps, pv, pm, f"{seq}:i64", f"{dim}:i64"], "i64", len(ts))
        drv.dump(pout, "f32", blend(ts) + [7.25])
        wide = list(s)
        wide[ts[0]], wide[ts[-1]], wide[0] = -800.0, 1000.0, 2000.0
        pout_w = drv.zeros(dim * 4, fill=255)
        drv.call_emit([pout_w, drv.ro(pk_f32(wide)), pv, pm, f"{seq}:i64", f"{dim}:i64"], "i64", len(ts))
        drv.dump(pout_w, "f32", blend(ts) if len(ts) < 2 else [vals[ts[-1] * dim + d] for d in range(dim)])
        pout2 = drv.zeros(dim * 4, fill=255)
        pm0 = drv.ro(pk_u8([0] * seq))
        drv.call_emit([pout2, ps, pv, pm0, f"{seq}:i64", f"{dim}:i64"], "i64", 0)
        drv.dump(pout2, "f32", [0.0] * dim)
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, ps, pv, pm, "0:i64", f"{dim}:i64"], "i64", 0)
        drv.call_emit([pz, ps, pv, pm, f"{seq}:i64", "0:i64"], "i64", 0)
        drv.dump(pz, "f32", [5.0, 6.0])
        ret, stub = "i64", "entry:\n  ret 1:i64"

    aliases = {"%out": ("%out", "%ctx", "%mix"), "%scores": ("%scores", "%logit", "%att"), "%vals16": ("%vals16", "%vcache", "%v_half")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv, imports=_MATH,
        acceptance=f"Native oracle on seq={seq}, dim={dim} against a double-precision softmax blend, plus the guard cases.",
    )


# ---------------------------------------------------------------------------
# 6. tree_path_accept: parent-array tree verification
# ---------------------------------------------------------------------------

def _make_tree(rng: random.Random, n: int) -> tuple[list[int], list[int], list[int]]:
    """A forest of two trees: root 0 mismatches (its whole subtree is rejected), root 1 matches.

    Node 2 hangs under root 0 and matches, so a body that forgets the parent rule, or that treats
    parent index 0 as "no parent", accepts it by mistake.
    """
    parent = [-1, -1, 0, 1] + [rng.randrange(0, i) for i in range(4, n)]
    want = [rng.randrange(1, 50) for _ in range(n)]
    draft = [w if rng.random() < 0.75 else w + 1 for w in want]
    draft[0] = want[0] + 1
    draft[1], draft[2], draft[3] = want[1], want[2], want[3]
    return parent, draft, want


def gen_tree_path_accept(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("flags_count", "depth_max", "walk_up_verify", "deepest_accepted")[idx % 4]
    n = rng.choice((7, 9, 12))
    parent, draft, want = _make_tree(rng, n)
    fn_name = f"{rng.choice(('tree_accept', 'tree_path_verify', 'tree_draft_check'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, mode="i64")
    load3 = """  %pp: ptr = elem_ptr.i64 %parent, %i
  %par: i64 = load.i64 %pp
  %dp: ptr = elem_ptr.i64 %draft, %i
  %dv: i64 = load.i64 %dp
  %wp: ptr = elem_ptr.i64 %want, %i
  %wv: i64 = load.i64 %wp
  %match: bool = eq.i64 %dv, %wv
  %is_root: bool = lt.i64 %par, 0:i64"""
    tree_layout = (
        "`%parent`, `%draft` and `%want` are `i64` arrays of `%n` elements (stride 8 bytes)",
        "`%parent`[i] is the index of node i's parent, or a negative value for a root; a parent always has a smaller index than its child",
        "node i matches when `%draft`[i] == `%want`[i]",
    )
    acc_rule = "node i is accepted when it matches AND (it is a root OR its parent is accepted)"

    def flags() -> list[int]:
        out: list[int] = []
        for i in range(n):
            pa = 1 if parent[i] < 0 else out[parent[i]]
            out.append(pa & int(draft[i] == want[i]))
        return out

    def depths(m: int = n) -> list[int]:
        out: list[int] = []
        for i in range(m):
            pd = 0 if parent[i] < 0 else out[parent[i]]
            ok = draft[i] == want[i] and (parent[i] < 0 or pd > 0)
            out.append(pd + 1 if ok else 0)
        return out

    if variant == "flags_count":
        params = [("%out", "ptr"), ("%parent", "ptr"), ("%draft", "ptr"), ("%want", "ptr"), ("%n", "i64")]
        body = f"""entry:
  br chk(0:i64, 0:i64)
chk(%i: i64, %cnt: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
{load3}
  br %is_root, join(1:i64), lookup
lookup:
  %ap: ptr = elem_ptr.i64 %out, %par
  %pa: i64 = load.i64 %ap
  br join(%pa)
join(%pacc: i64):
  %m64: i64 = zext.i64 %match
  %acc: i64 = and.i64 %pacc, %m64
  %op: ptr = elem_ptr.i64 %out, %i
  store.i64 %op, %acc
  %cnt2: i64 = add.i64 %cnt, %acc
  %i2: i64 = add.i64 %i, 1:i64
  br chk(%i2, %cnt2)
done:
  ret %cnt"""
        f = flags()
        brief = Brief(
            summary="Mark which nodes of a draft tree are accepted and return how many are",
            formula=f"`%out`[i] = 1 if {acc_rule}, else 0; the return value is the sum of `%out`",
            layout=tree_layout + ("`%out` is an `i64` array of `%n` flags; because parents come first, `%out`[parent] is already final when node i is visited",),
            steps=(
                "visit the nodes in index order",
                "a root's parent flag is 1; otherwise load the parent's flag from `%out`",
                "flag = parent flag AND match (the `bool` match is widened with `zext.i64`)",
                "store the flag and add it to the count",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`", "a node under a rejected parent is rejected even if it matches"),
            result="Return the number of accepted nodes as `i64`",
            isa=("load the parent flag only for non-root nodes: branch, then merge through a block parameter", "`eq.i64` yields `bool`: use `zext.i64` before `and.i64`"),
        )
        pout = drv.zeros(n * 8, fill=255)
        pp, pd, pw = drv.ro(pk_i64(parent)), drv.ro(pk_i64(draft)), drv.ro(pk_i64(want))
        drv.call_emit([pout, pp, pd, pw, f"{n}:i64"], "i64", sum(f))
        drv.dump(pout, "i64", f)
        drv.call_emit([pout, pp, pd, pw, "0:i64"], "i64", 0)
        stub = "entry:\n  ret 0:i64"
    elif variant in ("depth_max", "deepest_accepted"):
        deepest = variant == "deepest_accepted"
        params = [("%out", "ptr"), ("%parent", "ptr"), ("%draft", "ptr"), ("%want", "ptr"), ("%n", "i64")]
        carry = "%best: i64, %bi: i64" if deepest else "%best: i64"
        init = "0:i64, -1:i64" if deepest else "0:i64"
        upd = (
            "  %deeper: bool = gt.i64 %dep, %best\n  %nb: i64 = select.i64 %deeper, %dep, %best\n  %ni: i64 = select.i64 %deeper, %i, %bi"
            if deepest else "  %nb: i64 = max.i64 %best, %dep"
        )
        nxt = "chk(%i2, %nb, %ni)" if deepest else "chk(%i2, %nb)"
        body = f"""entry:
  br chk(0:i64, {init})
chk(%i: i64, {carry}):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
{load3}
  br %is_root, join(0:i64, 1:bool), lookup
lookup:
  %ap: ptr = elem_ptr.i64 %out, %par
  %pd: i64 = load.i64 %ap
  %palive: bool = gt.i64 %pd, 0:i64
  br join(%pd, %palive)
join(%pdep: i64, %pok: bool):
  %ok: bool = and.bool %match, %pok
  %d1: i64 = add.i64 %pdep, 1:i64
  %dep: i64 = select.i64 %ok, %d1, 0:i64
  %op: ptr = elem_ptr.i64 %out, %i
  store.i64 %op, %dep
{upd}
  %i2: i64 = add.i64 %i, 1:i64
  br {nxt}
done:
  ret {'%bi' if deepest else '%best'}"""
        d = depths()
        best = max(d) if d else 0
        res = (d.index(best) if best > 0 else -1) if deepest else best
        brief = Brief(
            summary=("Compute the accepted depth of every node of a draft tree and return the index of the deepest accepted node" if deepest else
                     "Compute the accepted depth of every node of a draft tree and return the largest depth"),
            formula=f"`%out`[i] = depth of the parent + 1 if node i is accepted, else 0 (a root's parent depth is 0); {acc_rule}; "
                    + ("the return value is the lowest index with the largest positive depth, or -1" if deepest else "the return value is the maximum of `%out`"),
            layout=tree_layout + ("`%out` is an `i64` array of `%n` depths; a depth of 0 means the node is rejected",),
            steps=(
                "visit the nodes in index order",
                "a root has parent depth 0 and counts as having an accepted parent; otherwise load the parent's depth: the parent is accepted when that depth is > 0",
                "depth = parent depth + 1 if the node matches and its parent is accepted, else 0; store it",
                ("track the largest depth and its index, replacing them only on a strictly greater depth" if deepest else "track the largest depth with `max.i64`"),
            ),
            edges=(
                ("`%n` <= 0 returns `-1:i64`" if deepest else "`%n` <= 0 returns `0:i64`"),
                ("if no node is accepted the result is `-1:i64`" if deepest else "if no node is accepted the result is 0"),
            ) + (("ties: the lowest index wins",) if deepest else ()),
            result=("Return the node index as `i64`" if deepest else "Return the maximum depth as `i64`"),
            isa=("merge the root and non-root cases through a block with an `i64` and a `bool` parameter", "`select.i64` picks the depth"),
        )
        pout = drv.zeros(n * 8, fill=255)
        pp, pd, pw = drv.ro(pk_i64(parent)), drv.ro(pk_i64(draft)), drv.ro(pk_i64(want))
        drv.call_emit([pout, pp, pd, pw, f"{n}:i64"], "i64", res)
        drv.dump(pout, "i64", d)
        drv.call_emit([pout, pp, pd, pw, "0:i64"], "i64", -1 if deepest else 0)
        bad_draft = [w + 1 for w in want]
        drv.call_emit([pout, pp, drv.ro(pk_i64(bad_draft)), pw, f"{n}:i64"], "i64", -1 if deepest else 0)
        stub = "entry:\n  ret 0:i64" if not deepest else "entry:\n  ret 0:i64"
    else:
        params = [("%parent", "ptr"), ("%draft", "ptr"), ("%want", "ptr"), ("%leaf", "i64"), ("%n", "i64")]
        body = """entry:
  %neg: bool = lt.i64 %leaf, 0:i64
  %hi: bool = ge.i64 %leaf, %n
  %bad: bool = or.bool %neg, %hi
  br %bad, fail, walk(%leaf, 0:i64)
walk(%cur: i64, %cnt: i64):
  %dp: ptr = elem_ptr.i64 %draft, %cur
  %dv: i64 = load.i64 %dp
  %wp: ptr = elem_ptr.i64 %want, %cur
  %wv: i64 = load.i64 %wp
  %match: bool = eq.i64 %dv, %wv
  br %match, step, stop(%cnt)
step:
  %cnt2: i64 = add.i64 %cnt, 1:i64
  %pp: ptr = elem_ptr.i64 %parent, %cur
  %par: i64 = load.i64 %pp
  %at_root: bool = lt.i64 %par, 0:i64
  %spent: bool = ge.i64 %cnt2, %n
  %end: bool = or.bool %at_root, %spent
  br %end, stop(%cnt2), walk(%par, %cnt2)
fail:
  ret -1:i64
stop(%res: i64):
  ret %res"""

        def walk(leaf: int) -> int:
            if leaf < 0 or leaf >= n:
                return -1
            cur, cnt = leaf, 0
            while True:
                if draft[cur] != want[cur]:
                    return cnt
                cnt += 1
                if parent[cur] < 0 or cnt >= n:
                    return cnt
                cur = parent[cur]

        brief = Brief(
            summary="Walk from a leaf toward the root of a draft tree and count how many consecutive nodes match",
            formula="result = the number of nodes visited, starting at `%leaf` and following `%parent`, before the first node whose draft token differs from the wanted token (the root is the last node that can be counted)",
            layout=tree_layout,
            steps=(
                "start at `%leaf` with a count of 0",
                "if the current node does not match, stop and return the count",
                "otherwise add 1 to the count; if the node is a root (negative parent) or the count has reached `%n`, stop and return the count",
                "otherwise continue with the parent",
            ),
            edges=("`%leaf` < 0 or `%leaf` >= `%n` returns `-1:i64`", "the count can never exceed `%n`: that bound ends the walk even if the parent links were cyclic"),
            result="Return the number of matching nodes on the path as `i64`",
            isa=("a data-dependent loop: the next index comes from memory, not from a counter",),
        )
        pp, pd, pw = drv.ro(pk_i64(parent)), drv.ro(pk_i64(draft)), drv.ro(pk_i64(want))
        for leaf in (n - 1, n // 2, 0, n - 2, n, -1):
            drv.call_emit([pp, pd, pw, f"{leaf}:i64", f"{n}:i64"], "i64", walk(leaf))
        good = drv.ro(pk_i64(want))
        chain = drv.ro(pk_i64([-1] + list(range(n - 1))))
        drv.call_emit([chain, good, pw, f"{n - 1}:i64", f"{n}:i64"], "i64", n)
        # A cycle with no root: only the step bound ends the walk, after exactly n nodes.
        ring = drv.ro(pk_i64([(i + 1) % n for i in range(n)]))
        drv.call_emit([ring, good, pw, "0:i64", f"{n}:i64"], "i64", n)
        stub = "entry:\n  ret 0:i64"

    aliases = {"%parent": ("%parent", "%up", "%par_idx"), "%draft": ("%draft", "%guess", "%tok"), "%want": ("%want", "%target", "%truth"), "%out": ("%out", "%marks", "%state")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="i64",
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Exact integer oracle on a random {n}-node tree with about 30% mismatching nodes, plus the empty / out-of-range cases.",
    )


# ---------------------------------------------------------------------------
# 7. scan_prefix: inclusive / exclusive prefix scans
# ---------------------------------------------------------------------------

def gen_scan_prefix(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("incl_sum_i64", "excl_sum_i64", "incl_max_f32", "excl_xor_inplace_i64", "incl_sum_f32_strided")[idx % 5]
    n = rng.choice((6, 9, 12))
    fn_name = f"{rng.choice(('scan_running', 'scan_cumulative', 'vec_scan'))}_{variant}_{idx}"

    if variant in ("incl_sum_i64", "excl_sum_i64"):
        incl = variant.startswith("incl")
        x = [rng.randint(-20, 20) for _ in range(n)]
        drv = Driver(fn_name, fn_name, mode="i64")
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")]
        store = "  store.i64 %op, %acc2" if incl else "  store.i64 %op, %acc"
        body = f"""entry:
  br chk(0:i64, 0:i64)
chk(%i: i64, %acc: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %xp: ptr = elem_ptr.i64 %x, %i
  %v: i64 = load.i64 %xp
  %acc2: i64 = add.i64 %acc, %v
  %op: ptr = elem_ptr.i64 %out, %i
{store}
  %i2: i64 = add.i64 %i, 1:i64
  br chk(%i2, %acc2)
done:
  ret %acc"""
        tot, exp = 0, []
        for v in x:
            if incl:
                tot += v
                exp.append(tot)
            else:
                exp.append(tot)
                tot += v
        brief = Brief(
            summary=f"{'Inclusive' if incl else 'Exclusive'} prefix sum of an `i64` array",
            formula=("`%out`[i] = sum of `%x`[0 .. i]" if incl else "`%out`[i] = sum of `%x`[0 .. i-1] (so `%out`[0] = 0)") + "; the return value is the sum of all `%n` elements",
            layout=("`%x` and `%out` are `i64` arrays of `%n` elements (stride 8 bytes) that do not overlap",),
            steps=(
                "keep a running total that starts at 0",
                ("for each i add `%x`[i] to the total, then store the total at `%out`[i]" if incl else
                 "for each i store the total at `%out`[i] first, then add `%x`[i] to it"),
                "return the final total",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`",),
            result="Return the total as `i64`",
            isa=("the loop tests its bound before the body",),
        )
        pout = drv.zeros(n * 8, fill=255)
        px = drv.ro(pk_i64(x))
        drv.call_emit([pout, px, f"{n}:i64"], "i64", tot)
        drv.dump(pout, "i64", exp)
        drv.call_emit([pout, px, "0:i64"], "i64", 0)
        ret, stub = "i64", "entry:\n  ret 0:i64"
    elif variant == "incl_max_f32":
        x = rand_f32(rng, n, -3.0, 3.0)
        drv = Driver(fn_name, fn_name)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, loop(0:i64, -1e30:f32)
loop(%i: i64, %m: f32):
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %m2: f32 = max.f32 %m, %v
  %op: ptr = elem_ptr.f32 %out, %i
  store.f32 %op, %m2
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %m2), fin(%m2)
none:
  ret -1e30:f32
fin(%r: f32):
  ret %r"""
        exp, m = [], -1e30
        for v in x:
            m = max(m, v)
            exp.append(m)
        brief = Brief(
            summary="Running maximum of an `f32` array",
            formula="`%out`[i] = max of `%x`[0 .. i]; the return value is the maximum of the whole array",
            layout=("`%x` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes) that do not overlap",),
            steps=(
                "keep a running maximum that starts at `-1e30:f32`",
                "for each i fold `%x`[i] into it with `max.f32` and store the running maximum at `%out`[i]",
                "return the final running maximum",
            ),
            edges=("`%n` <= 0 writes nothing and returns the sentinel `-1e30:f32`",),
            result="Return the overall maximum as `f32`",
            isa=("one loop carrying an `f32` block parameter",),
        )
        pout = drv.zeros(n * 4)
        px = drv.ro(pk_f32(x))
        drv.call_emit([pout, px, f"{n}:i64"], "f32", m)
        drv.dump(pout, "f32", exp)
        drv.call_emit([pout, px, "0:i64"], "f32", -1e30)
        ret, stub = "f32", "entry:\n  ret 0.0:f32"
    elif variant == "excl_xor_inplace_i64":
        x = [rng.randrange(0, 1 << 16) for _ in range(n)]
        drv = Driver(fn_name, fn_name, mode="i64")
        params = [("%x", "ptr"), ("%n", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, loop(0:i64, %x, 0:i64)
loop(%i: i64, %p: ptr, %acc: i64):
  %v: i64 = load.i64 %p
  store.i64 %p, %acc
  %acc2: i64 = xor.i64 %acc, %v
  %p2: ptr = ptradd.ptr %p, 8:i64
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %p2, %acc2), fin(%acc2)
none:
  ret 0:i64
fin(%r: i64):
  ret %r"""
        acc, exp = 0, []
        for v in x:
            exp.append(acc)
            acc ^= v
        brief = Brief(
            summary="Exclusive XOR scan of an `i64` array, in place",
            formula="`%x`[i] becomes the XOR of the ORIGINAL elements 0 .. i-1 (so `%x`[0] becomes 0); the return value is the XOR of all original elements",
            layout=("`%x` is an `i64` array of `%n` elements (stride 8 bytes), overwritten in place",),
            steps=(
                "keep a running XOR that starts at 0",
                "for each element: load it, overwrite it with the running XOR, then fold the loaded value into the running XOR",
                "return the final running XOR",
            ),
            edges=("`%n` <= 0 touches nothing and returns `0:i64`",),
            result="Return the XOR of all original elements as `i64`",
            isa=("load before you store: the original value is needed after the slot is overwritten", "walk with a pointer that advances by 8 bytes"),
        )
        px = drv.buf(pk_i64(x))
        drv.call_emit([px, f"{n}:i64"], "i64", acc)
        drv.dump(px, "i64", exp)
        pz = drv.buf(pk_i64([5, 6]))
        drv.call_emit([pz, "0:i64"], "i64", 0)
        drv.dump(pz, "i64", [5, 6])
        ret, stub = "i64", "entry:\n  ret 0:i64"
    else:
        stride = rng.choice((2, 3))
        full = [rng.randint(-12, 12) * 0.25 for _ in range(n * stride)]
        drv = Driver(fn_name, fn_name)
        params = [("%x", "ptr"), ("%n", "i64"), ("%stride", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, setup
setup:
  %step: i64 = shl.i64 %stride, 2:i64
  br loop(0:i64, %x, 0.0:f32)
loop(%i: i64, %p: ptr, %acc: f32):
  %v: f32 = load.f32 %p
  %acc2: f32 = add.f32 %acc, %v
  store.f32 %p, %acc2
  %p2: ptr = ptradd.ptr %p, %step
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %p2, %acc2), fin(%acc2)
none:
  ret 0.0:f32
fin(%r: f32):
  ret %r"""
        exp = list(full)
        acc = 0.0
        for i in range(n):
            acc += full[i * stride]
            exp[i * stride] = acc
        brief = Brief(
            summary="Inclusive prefix sum along one strided column of an `f32` buffer, in place",
            formula="column element i (at `%x`[i * `%stride`]) becomes the sum of the original column elements 0 .. i; the return value is the column total",
            layout=(
                "column element i lives at byte offset 4 * i * `%stride` from `%x`",
                "`%stride` >= 1 is given in elements; the elements between column positions must not change",
            ),
            steps=(
                "keep a running sum that starts at 0",
                "for each column element add it to the running sum and write the sum back in its place",
                "advance the pointer by 4 * `%stride` bytes",
            ),
            edges=("`%n` <= 0 touches nothing and returns `0.0:f32`",),
            result="Return the column total as `f32`",
            isa=("walk the column with a pointer rather than recomputing the offset",),
        )
        px = drv.buf(pk_f32(full))
        drv.call_emit([px, f"{n}:i64", f"{stride}:i64"], "f32", acc)
        drv.dump(px, "f32", exp)
        drv.call_emit([px, "0:i64", f"{stride}:i64"], "f32", 0.0)
        ret, stub = "f32", "entry:\n  ret 0.0:f32"

    aliases = {"%x": ("%x", "%vals", "%seq"), "%out": ("%out", "%acc_out", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Native oracle: every scanned element and the return value on n={n}, plus the empty case.",
    )


# ---------------------------------------------------------------------------
# 8. scan_mask_compact (validation family): stream compaction
# ---------------------------------------------------------------------------

def gen_scan_mask_compact(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("bytes_mask_i64", "thresh_f32", "index_list", "nonzero_inplace_i64")[idx % 4]
    n = rng.choice((8, 10, 13))
    fn_name = f"{rng.choice(('scan_compact', 'scan_filter_pack', 'vec_keep_dense'))}_{variant}_{idx}"

    if variant == "bytes_mask_i64":
        x = [rng.randint(-99, 99) for _ in range(n)]
        mask = [rng.choice((0, 0, 1, 3)) for _ in range(n)]
        mask[1], mask[2] = 1, 0
        drv = Driver(fn_name, fn_name, mode="i64")
        params = [("%out", "ptr"), ("%x", "ptr"), ("%mask", "ptr"), ("%n", "i64")]
        body = """entry:
  br chk(0:i64, 0:i64)
chk(%i: i64, %k: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %mp: ptr = ptradd.ptr %mask, %i
  %mb: i64 = load8.i64 %mp
  %keep: bool = ne.i64 %mb, 0:i64
  %xp: ptr = elem_ptr.i64 %x, %i
  %v: i64 = load.i64 %xp
  %op: ptr = elem_ptr.i64 %out, %k
  %old: i64 = load.i64 %op
  %w: i64 = select.i64 %keep, %v, %old
  store.i64 %op, %w
  %inc: i64 = zext.i64 %keep
  %k2: i64 = add.i64 %k, %inc
  %i2: i64 = add.i64 %i, 1:i64
  br chk(%i2, %k2)
done:
  ret %k"""
        kept = [v for v, m in zip(x, mask) if m]
        brief = Brief(
            summary="Stream compaction: copy the elements of `%x` whose mask byte is non-zero into `%out`, densely and in order",
            formula="`%out`[0 .. k-1] = the kept elements of `%x` in their original order; kept means `%mask`[i] != 0; the return value is k",
            layout=(
                "`%x` is an `i64` array of `%n` elements (stride 8 bytes)",
                "`%mask` holds `%n` bytes (`load8.i64`)",
                "`%out` is an `i64` array with room for `%n` elements; slots at or after k must keep their old contents",
            ),
            steps=(
                "keep a write index k that starts at 0",
                "for each i: the value written to `%out`[k] is `%x`[i] if kept, otherwise the value already there (`select.i64`), so the store is unconditional",
                "advance k by the `bool` keep flag widened with `zext.i64`",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`", "if nothing is kept `%out` is unchanged"),
            result="Return the number of kept elements as `i64`",
            isa=("branch-free loop body: `select.i64` plus `zext.i64`, no conditional branch on the mask",),
        )
        pout = drv.buf(pk_i64([777] * n))
        px, pm = drv.ro(pk_i64(x)), drv.ro(pk_u8(mask))
        drv.call_emit([pout, px, pm, f"{n}:i64"], "i64", len(kept))
        drv.dump(pout, "i64", kept + [777] * (n - len(kept)))
        drv.call_emit([pout, px, pm, "0:i64"], "i64", 0)
        ret, stub = "i64", "entry:\n  ret 0:i64"
    elif variant == "thresh_f32":
        x = [rng.randint(-12, 12) * 0.25 for _ in range(n)]
        thr = rng.choice((-0.5, 0.0, 0.5))
        x[0] = thr
        drv = Driver(fn_name, fn_name)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64"), ("%thr", "f32")]
        body = """entry:
  br chk(0:i64, %out, 0:i64)
chk(%i: i64, %wp: ptr, %k: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %i2: i64 = add.i64 %i, 1:i64
  %keep: bool = gt.f32 %v, %thr
  br %keep, emit, chk(%i2, %wp, %k)
emit:
  store.f32 %wp, %v
  %wp2: ptr = ptradd.ptr %wp, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  br chk(%i2, %wp2, %k2)
done:
  ret %k"""
        kept = [v for v in x if v > thr]
        brief = Brief(
            summary="Threshold filter: copy the elements of `%x` that are strictly greater than `%thr` into `%out`, densely and in order",
            formula="`%out`[0 .. k-1] = the elements of `%x` with value > `%thr`, in their original order; the return value is k",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes)", "`%out` is an `f32` array with room for `%n` elements; slots at or after k are not written"),
            steps=(
                "keep a write pointer that starts at `%out` and a count that starts at 0",
                "for each element: if it is strictly greater than `%thr`, store it through the write pointer, advance the pointer by 4 bytes and add 1 to the count",
                "otherwise go on to the next element with the pointer and count unchanged",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`", "an element equal to `%thr` is dropped"),
            result="Return the number of kept elements as `i64`",
            isa=("the count is `i64` and the values are `f32`: carry the write pointer and the count as separate block parameters",),
        )
        pout = drv.buf(pk_f32([9.5] * n))
        px = drv.ro(pk_f32(x))
        drv.call_emit([pout, px, f"{n}:i64", f"{thr!r}:f32"], "i64", len(kept))
        drv.dump(pout, "f32", kept + [9.5] * (n - len(kept)))
        drv.call_emit([pout, px, "0:i64", f"{thr!r}:f32"], "i64", 0)
        ret, stub = "i64", "entry:\n  ret 0:i64"
    elif variant == "index_list":
        mask = [rng.choice((0, 1, 1, 2)) for _ in range(n)]
        mask[0], mask[n - 1] = 0, 1
        drv = Driver(fn_name, fn_name, mode="i64")
        params = [("%idx_out", "ptr"), ("%mask", "ptr"), ("%n", "i64")]
        body = """entry:
  br chk(0:i64, 0:i64)
chk(%i: i64, %k: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %mp: ptr = ptradd.ptr %mask, %i
  %mb: i64 = load8.i64 %mp
  %i2: i64 = add.i64 %i, 1:i64
  %set: bool = ne.i64 %mb, 0:i64
  br %set, emit, chk(%i2, %k)
emit:
  %op: ptr = elem_ptr.i64 %idx_out, %k
  store.i64 %op, %i
  %k2: i64 = add.i64 %k, 1:i64
  br chk(%i2, %k2)
done:
  ret %k"""
        hits = [i for i, m in enumerate(mask) if m]
        brief = Brief(
            summary="Build the list of positions whose mask byte is non-zero",
            formula="`%idx_out`[0 .. k-1] = the indices i < `%n` with `%mask`[i] != 0, in increasing order; the return value is k",
            layout=("`%mask` holds `%n` bytes (`load8.i64`)", "`%idx_out` is an `i64` array with room for `%n` indices; slots at or after k are not written"),
            steps=(
                "keep a write index k that starts at 0",
                "for each i: if the mask byte is non-zero, store i at `%idx_out`[k] and add 1 to k",
                "otherwise go on to the next i with k unchanged",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`",),
            result="Return the number of indices written as `i64`",
            isa=("store the index i itself (an `i64`), not the mask byte",),
        )
        pout = drv.buf(pk_i64([777] * n))
        pm = drv.ro(pk_u8(mask))
        drv.call_emit([pout, pm, f"{n}:i64"], "i64", len(hits))
        drv.dump(pout, "i64", hits + [777] * (n - len(hits)))
        drv.call_emit([pout, pm, "0:i64"], "i64", 0)
        ret, stub = "i64", "entry:\n  ret 0:i64"
    else:
        x = [rng.choice((0, 0, rng.randint(1, 60), -rng.randint(1, 60))) for _ in range(n)]
        # Zeros near the front and non-zero values at the end: the freed tail then holds stale
        # non-zero values that the second loop has to clear one by one.
        x[0], x[1], x[2], x[3] = 0, 17, 0, 0
        x[n - 3], x[n - 2], x[n - 1] = 31, -8, 5
        drv = Driver(fn_name, fn_name, mode="i64")
        params = [("%x", "ptr"), ("%n", "i64")]
        body = """entry:
  br chk(0:i64, 0:i64)
chk(%i: i64, %k: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, tail(%k)
body:
  %xp: ptr = elem_ptr.i64 %x, %i
  %v: i64 = load.i64 %xp
  %i2: i64 = add.i64 %i, 1:i64
  %nz: bool = ne.i64 %v, 0:i64
  br %nz, emit, chk(%i2, %k)
emit:
  %op: ptr = elem_ptr.i64 %x, %k
  store.i64 %op, %v
  %k2: i64 = add.i64 %k, 1:i64
  br chk(%i2, %k2)
tail(%z: i64):
  %zmore: bool = lt.i64 %z, %n
  br %zmore, zero, done
zero:
  %zp: ptr = elem_ptr.i64 %x, %z
  store.i64 %zp, 0:i64
  %z2: i64 = add.i64 %z, 1:i64
  br tail(%z2)
done:
  ret %k"""
        kept = [v for v in x if v != 0]
        brief = Brief(
            summary="Remove the zeros from an `i64` array in place, keeping the order of the other elements, and clear the freed tail",
            formula="after the call `%x`[0 .. k-1] holds the non-zero elements in their original order and `%x`[k .. `%n`-1] is 0; the return value is k",
            layout=("`%x` is an `i64` array of `%n` elements (stride 8 bytes), rewritten in place",),
            steps=(
                "pass 1: a read index i and a write index k both start at 0; every non-zero element is stored at `%x`[k] and k advances (k never passes i, so nothing unread is overwritten)",
                "pass 2: store 0 into `%x`[k .. `%n`-1]",
                "return k",
            ),
            edges=("`%n` <= 0 touches nothing and returns `0:i64`", "an array of only zeros stays all zero and returns 0"),
            result="Return the number of non-zero elements as `i64`",
            isa=("two loops that both test their bound before the body; the second starts at the first loop's final k",),
        )
        px = drv.buf(pk_i64(x))
        drv.call_emit([px, f"{n}:i64"], "i64", len(kept))
        drv.dump(px, "i64", kept + [0] * (n - len(kept)))
        pz = drv.buf(pk_i64([0, 0, 0]))
        drv.call_emit([pz, "3:i64"], "i64", 0)
        drv.call_emit([pz, "0:i64"], "i64", 0)
        ret, stub = "i64", "entry:\n  ret 1:i64"

    aliases = {"%x": ("%x", "%vals", "%items"), "%out": ("%out", "%dense", "%packed"), "%mask": ("%mask", "%keep_bytes", "%flags")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Native oracle: the whole output buffer (including the untouched tail) and the count on n={n}, plus the empty case.",
    )


FAMILIES: tuple[FamilyDef, ...] = (
    FamilyDef("meta_desc_affine", "meta_descriptor", "train", _T_META, gen_meta_desc_affine),
    FamilyDef("meta_view_reduce", "meta_descriptor", "train", _T_META, gen_meta_view_reduce),
    FamilyDef("cache_f16_rows", "fp16_strided", "train", _T_F16, gen_cache_f16_rows),
    FamilyDef("cache_rope_pairs", "fp16_strided", "train", _T_F16, gen_cache_rope_pairs),
    FamilyDef("cache_causal_attn", "fp16_strided", "train", _T_F16 + ("hallucinated_helper_call",), gen_cache_causal_attn),
    FamilyDef("tree_path_accept", "tree_scan", "train", _T_TREE, gen_tree_path_accept),
    FamilyDef("scan_prefix", "tree_scan", "train", _T_TREE, gen_scan_prefix),
    FamilyDef("scan_mask_compact", "tree_scan", "val", _T_TREE, gen_scan_mask_compact),
)
