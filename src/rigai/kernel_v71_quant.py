"""`v7.1-Kernel` families: scalar and AVX2 packed sub-byte quantisation (category `quant_subbyte`).

Five families. None of them reproduces the RigInfer `Q4_S64` evaluation layout (u32 words,
zero-point 8, one FP16 scale per 64 weights): block sizes, zero-points, nibble order, scale
storage and loop structure all differ, so the skill transfers but the solution does not.
"""

from __future__ import annotations

import random

from rigai.kernel_v71_core import (
    Brief,
    Driver,
    FamilyDef,
    KernelProblemSpecV71,
    make_spec,
    pick_aliases,
    pk_f16,
    pk_f32,
    pk_u32,
    pk_u8,
    r16,
    r32,
    rand_f32,
    rename_values,
)

_T_QUANT = ("f16_scalar_type_hallucination", "q4_nibble_unpack", "implicit_slot_drift_long_bodies")


def _nib_bytes(q: list[int], hi_first: bool) -> bytes:
    out = []
    for i in range(0, len(q), 2):
        a, b = q[i], q[i + 1]
        out.append((a << 4) | b if hi_first else (b << 4) | a)
    return pk_u8(out)


def _nib_words(q: list[int]) -> bytes:
    words = []
    for i in range(0, len(q), 8):
        w = 0
        for j in range(8):
            w |= (q[i + j] & 15) << (4 * j)
        words.append(w)
    return pk_u32(words)


def _nib_words64(q: list[int]) -> bytes:
    out = b""
    for i in range(0, len(q), 16):
        w = 0
        for j in range(16):
            w |= (q[i + j] & 15) << (4 * j)
        out += w.to_bytes(8, "little")
    return out


def _scales(rng: random.Random, n: int, *, half: bool) -> list[float]:
    vals = [round(rng.uniform(0.05, 0.6), 3) for _ in range(n)]
    return [r16(v) if half else r32(v) for v in vals]


# ---------------------------------------------------------------------------
# 1. quant_nib_dot: scalar 4-bit dot product, f32 result
# ---------------------------------------------------------------------------

def gen_quant_nib_dot(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("blk32_u32_sym_f16", "u64_b64_asym_f16", "byte_b32_asym_f32", "byte_sym_onescale")[idx % 4]
    wordwise = not variant.startswith("byte")
    block = 64 if "b64" in variant else 32
    asym = "asym" in variant
    zp = rng.choice((5, 6, 7, 9)) if asym else 8
    n = block * rng.choice((2, 3, 4))
    q = [rng.randint(0, 15) for _ in range(n)]
    x = rand_f32(rng, n, -1.5, 1.5)
    fn_name = f"{rng.choice(('quant_nibdot', 'pack_u4_inner', 'quant_q4_dot'))}_{variant}_{idx}"
    zp_op = "%zp" if asym else "8:i64"

    if wordwise:
        params = [("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%n", "i64")] + ([("%zp", "i64")] if asym else [])
        sc = _scales(rng, n // block, half=True)
        u64 = variant.startswith("u64")
        per_word = 16 if u64 else 8
        consume = f"""  %q1: i64 = and.i64 %rest, 15:i64
  %q2: i64 = sub.i64 %q1, {zp_op}
  %qf: f32 = sitofp.f32 %q2
  %xv: f32 = load.f32 %xq
  %part2: f32 = fma.f32 %qf, %xv, %part
  %rest2: i64 = shr.i64 %rest, 4:i64
  %xq2: ptr = ptradd.ptr %xq, 4:i64
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, {per_word}:i64"""
        if u64:
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
setup:
  %nw: i64 = shr.i64 %n, 4:i64
  br wloop(0:i64, 0.0:f32)
wloop(%wi: i64, %acc: f32):
  %wp: ptr = elem_ptr.i64 %w, %wi
  %word: i64 = load.i64 %wp
  %bi: i64 = shr.i64 %wi, 2:i64
  %so: i64 = shl.i64 %bi, 1:i64
  %sp: ptr = ptradd.ptr %sc, %so
  %s: f32 = load16.f32 %sp
  %xb: i64 = shl.i64 %wi, 6:i64
  %xp: ptr = ptradd.ptr %x, %xb
  br nib(0:i64, %word, %xp, 0.0:f32)
nib(%j: i64, %rest: i64, %xq: ptr, %part: f32):
{consume}
  br %jm, nib(%j2, %rest2, %xq2, %part2), wnext(%part2)
wnext(%pw: f32):
  %acc2: f32 = fma.f32 %pw, %s, %acc
  %wi2: i64 = add.i64 %wi, 1:i64
  %wm: bool = lt.i64 %wi2, %nw
  br %wm, wloop(%wi2, %acc2), done(%acc2)
zero:
  ret 0.0:f32
done(%r: f32):
  ret %r"""
            w_raw = _nib_words64(q)
            layout_w = (
                "`%w` holds `%n`/16 little-endian 64-bit words read with `load.i64` (stride 8 bytes)",
                "each word packs 16 nibbles, nibble j in bits 4j..4j+3 (lowest nibble first)",
            )
            steps = (
                f"for each 64-bit word wi load it and the scale of block wi / {block // 16}",
                f"consume the word 16 times: q = (rest & 15) - {'`%zp`' if asym else '8'}, then rest = rest >> 4, while a pointer into `%x` advances by 4 bytes",
                "accumulate q * x into a per-word partial sum, then add partial * scale to the total (`fma.f32 partial, scale, total`)",
            )
        else:
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
setup:
  %nblk: i64 = shr.i64 %n, 5:i64
  br bloop(0:i64, %w, %x, 0.0:f32)
bloop(%bi: i64, %wq: ptr, %xq0: ptr, %acc: f32):
  %so: i64 = shl.i64 %bi, 1:i64
  %sp: ptr = ptradd.ptr %sc, %so
  %s: f32 = load16.f32 %sp
  br wloop(0:i64, %wq, %xq0, 0.0:f32)
wloop(%k: i64, %wp: ptr, %xw: ptr, %bsum: f32):
  %word: i64 = load32.i64 %wp
  br nib(0:i64, %word, %xw, %bsum)
nib(%j: i64, %rest: i64, %xq: ptr, %part: f32):
{consume}
  br %jm, nib(%j2, %rest2, %xq2, %part2), wnext(%xq2, %part2)
wnext(%xn: ptr, %pw: f32):
  %wp2: ptr = ptradd.ptr %wp, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  %km: bool = lt.i64 %k2, 4:i64
  br %km, wloop(%k2, %wp2, %xn, %pw), bnext(%wp2, %xn, %pw)
bnext(%wn: ptr, %xb: ptr, %bs: f32):
  %acc2: f32 = fma.f32 %bs, %s, %acc
  %bi2: i64 = add.i64 %bi, 1:i64
  %bm: bool = lt.i64 %bi2, %nblk
  br %bm, bloop(%bi2, %wn, %xb, %acc2), done(%acc2)
zero:
  ret 0.0:f32
done(%r: f32):
  ret %r"""
            w_raw = _nib_words(q)
            layout_w = (
                "`%w` holds `%n`/8 little-endian `u32` words read with `load32.i64` (stride 4 bytes)",
                "each word packs 8 nibbles, nibble j in bits 4j..4j+3 (lowest nibble first)",
            )
            steps = (
                "loop over the 32-weight blocks: load the block's scale once, then visit its 4 words",
                "consume each word 8 times: q = (rest & 15) - 8, then rest = rest >> 4, while a pointer into `%x` advances by 4 bytes",
                "sum q * x over the whole block, then add block sum * scale to the total (`fma.f32 block_sum, scale, total`)",
            )
        sc_raw = pk_f16(sc)

        def ref(m: int) -> float:
            return sum(sc[i // block] * (q[i] - zp) * x[i] for i in range(m))

        brief = Brief(
            summary="Return the `f32` dot product of `%n` packed 4-bit weights with the `f32` vector `%x`",
            formula=(
                f"result = sum over i < `%n` of scale[i / {block}] * (nib(i) - zp) * `%x`[i], with "
                f"nib(i) = (word[i / {per_word}] >> (4 * (i % {per_word}))) & 15 and zp = {'`%zp`' if asym else '8'}"
            ),
            layout=layout_w + (
                f"`%sc` holds one IEEE half-float scale per {block} weights, read with `load16.f32` at byte offset 2 * block index",
                "`%x` is an `f32` array with stride 4 bytes",
                f"`%n` is a multiple of {block}",
            ),
            steps=steps,
            edges=("`%n` <= 0 returns `0.0:f32` without reading memory",),
            result="Return the total as `f32`",
            isa=("there is no `f16` type: the scale is an `f32` produced by `load16.f32`",),
        )
        aliases = {"%w": ("%w", "%packed", "%wts"), "%sc": ("%sc", "%scales", "%blk_scale"), "%x": ("%x", "%vec", "%act")}
        drv = Driver(fn_name, fn_name)
        pw, psc, px = drv.ro(w_raw), drv.ro(sc_raw), drv.ro(pk_f32(x))
        for m in (n, 0, block):
            args = [pw, psc, px, f"{m}:i64"] + ([f"{zp}:i64"] if asym else [])
            drv.call_emit(args, "f32", ref(m))
    else:
        hi_first = bool(rng.getrandbits(1))
        first, second = ("hi", "lo") if hi_first else ("lo", "hi")
        one = variant == "byte_sym_onescale"
        if one:
            params = [("%w", "ptr"), ("%x", "ptr"), ("%n", "i64"), ("%scale", "f32")]
            scale = r32(round(rng.uniform(0.05, 0.6), 3))
            sc = []
            tail_blk = "  %acc2: f32 = add.f32 %acc, %p01"
            done_blk = "done(%r: f32):\n  %y: f32 = mul.f32 %r, %scale\n  ret %y"
        else:
            params = [("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%n", "i64"), ("%zp", "i64")]
            sc = _scales(rng, n // block, half=False)
            scale = 1.0
            tail_blk = (
                "  %blk: i64 = shr.i64 %i, 4:i64\n"
                "  %sp: ptr = elem_ptr.f32 %sc, %blk\n"
                "  %s: f32 = load.f32 %sp\n"
                "  %acc2: f32 = fma.f32 %p01, %s, %acc"
            )
            done_blk = "done(%r: f32):\n  ret %r"
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, go
go:
  %nb: i64 = shr.i64 %n, 1:i64
  br loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %bp: ptr = ptradd.ptr %w, %i
  %b: i64 = load8.i64 %bp
  %lo: i64 = and.i64 %b, 15:i64
  %hi: i64 = shr.i64 %b, 4:i64
  %q0: i64 = sub.i64 %{first}, {zp_op}
  %q1: i64 = sub.i64 %{second}, {zp_op}
  %f0: f32 = sitofp.f32 %q0
  %f1: f32 = sitofp.f32 %q1
  %xo: i64 = shl.i64 %i, 3:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %x0: f32 = load.f32 %xp
  %xp1: ptr = ptradd.ptr %xp, 4:i64
  %x1: f32 = load.f32 %xp1
  %p0: f32 = mul.f32 %f0, %x0
  %p01: f32 = fma.f32 %f1, %x1, %p0
{tail_blk}
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %nb
  br %m, loop(%i2, %acc2), done(%acc2)
zero:
  ret 0.0:f32
{done_blk}"""
        w_raw = _nib_bytes(q, hi_first)

        def ref(m: int) -> float:
            if one:
                return scale * sum((q[i] - zp) * x[i] for i in range(m))
            return sum(sc[i // block] * (q[i] - zp) * x[i] for i in range(m))

        order = "high nibble first (weight 2k is the byte's top 4 bits)" if hi_first else "low nibble first (weight 2k is the byte's low 4 bits)"
        brief = Brief(
            summary="Return the `f32` dot product of `%n` byte-packed 4-bit weights with the `f32` vector `%x`",
            formula=(
                ("result = `%scale` * sum over i < `%n` of (nib(i) - 8) * `%x`[i]" if one else
                 f"result = sum over i < `%n` of scale[i / {block}] * (nib(i) - `%zp`) * `%x`[i]")
            ),
            layout=(
                "`%w` holds `%n`/2 bytes read with `load8.i64`, two weights per byte",
                f"within a byte the order is {order}",
                ("`%scale` is one `f32` applied to the whole sum" if one else
                 f"`%sc` is an `f32` array with one scale per {block} weights (stride 4 bytes)"),
                "`%x` is an `f32` array with stride 4 bytes",
                f"`%n` is a multiple of {block}",
            ),
            steps=(
                "for each byte index i in 0 .. `%n`/2 - 1 load the byte and split it into its two nibbles",
                f"subtract the zero-point {'8' if one else '`%zp`'} from each nibble and convert to `f32`",
                "multiply the pair with `%x`[2i] and `%x`[2i + 1] and add both products",
                ("add the pair sum to the total; multiply the total by `%scale` after the loop" if one else
                 f"multiply the pair sum by the scale of block i / {block // 2} and add it to the total"),
            ),
            edges=("`%n` <= 0 returns `0.0:f32` without reading memory",),
            result="Return the total as `f32`",
            isa=("unpack with `load8.i64`, `and.i64` and `shr.i64`",),
        )
        aliases = {"%w": ("%w", "%nibs", "%packed"), "%sc": ("%sc", "%scales"), "%x": ("%x", "%vec", "%rhs")}
        drv = Driver(fn_name, fn_name)
        pw, px = drv.ro(w_raw), drv.ro(pk_f32(x))
        psc = drv.ro(pk_f32(sc)) if not one else ""
        for m in (n, 0, block):
            if one:
                drv.call_emit([pw, px, f"{m}:i64", f"{scale!r}:f32"], "f32", ref(m))
            else:
                drv.call_emit([pw, psc, px, f"{m}:i64", f"{zp}:i64"], "f32", ref(m))

    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="f32",
        brief=brief2, body=body2, stub="entry:\n  ret 0.0:f32", driver=drv,
        acceptance=f"Native oracle: n={n}, n=0 and n={block} against an exact Python model.",
    )


# ---------------------------------------------------------------------------
# 2. quant_nib_dequant: unpack 4-bit weights into an f32 buffer, return the count
# ---------------------------------------------------------------------------

def gen_quant_nib_dequant(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("byte_lo_b32_sym", "byte_hi_b64_asym", "u64_affine_b32", "blk32_u32_z7")[idx % 4]
    block = 64 if "b64" in variant else 32
    n = block * rng.choice((2, 3, 4))
    q = [rng.randint(0, 15) for _ in range(n)]
    fn_name = f"{rng.choice(('quant_unpack4', 'pack_nib_expand', 'quant_q4_to_f32'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name)

    if variant.startswith("byte"):
        hi_first = "hi" in variant
        asym = "asym" in variant
        zp = rng.choice((6, 7, 9)) if asym else 8
        zp_op = "%zp" if asym else "8:i64"
        first, second = ("hi", "lo") if hi_first else ("lo", "hi")
        sc = _scales(rng, n // block, half=True)
        params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%n", "i64")] + ([("%zp", "i64")] if asym else [])
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, go
go:
  %nb: i64 = shr.i64 %n, 1:i64
  br loop(0:i64)
loop(%i: i64):
  %bp: ptr = ptradd.ptr %w, %i
  %b: i64 = load8.i64 %bp
  %lo: i64 = and.i64 %b, 15:i64
  %hi: i64 = shr.i64 %b, 4:i64
  %blk: i64 = shr.i64 %i, {4 if block == 32 else 5}:i64
  %so: i64 = shl.i64 %blk, 1:i64
  %sp: ptr = ptradd.ptr %sc, %so
  %s: f32 = load16.f32 %sp
  %q0: i64 = sub.i64 %{first}, {zp_op}
  %q1: i64 = sub.i64 %{second}, {zp_op}
  %f0: f32 = sitofp.f32 %q0
  %f1: f32 = sitofp.f32 %q1
  %y0: f32 = mul.f32 %f0, %s
  %y1: f32 = mul.f32 %f1, %s
  %oo: i64 = shl.i64 %i, 3:i64
  %op: ptr = ptradd.ptr %out, %oo
  store.f32 %op, %y0
  %op1: ptr = ptradd.ptr %op, 4:i64
  store.f32 %op1, %y1
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %nb
  br %m, loop(%i2), fin
none:
  ret 0:i64
fin:
  ret %n"""
        exp = [sc[i // block] * (q[i] - zp) for i in range(n)]
        w_raw = _nib_bytes(q, hi_first)
        order = "high nibble first" if hi_first else "low nibble first"
        brief = Brief(
            summary="Expand `%n` byte-packed 4-bit weights into the `f32` buffer `%out` and return how many were written",
            formula=f"`%out`[i] = scale[i / {block}] * (nib(i) - {'`%zp`' if asym else '8'}) for i < `%n`",
            layout=(
                f"`%w` holds `%n`/2 bytes (`load8.i64`), two weights per byte, {order}",
                f"`%sc` holds one IEEE half-float scale per {block} weights (`load16.f32`, 2 bytes each)",
                "`%out` is an `f32` buffer of `%n` elements (stride 4 bytes)",
                f"`%n` is a multiple of {block}",
            ),
            steps=(
                "walk the bytes i = 0 .. `%n`/2 - 1",
                "split byte i into its two nibbles in the stated order: they are weights 2i and 2i + 1",
                f"load the scale of block i / {block // 2}",
                f"store scale * (nibble - {'`%zp`' if asym else '8'}) into `%out`[2i] and `%out`[2i + 1]",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`",),
            result="Return `%n` (the number of weights written) as `i64`",
            isa=("the scale is read with `load16.f32` into an `f32`",),
        )
        pout = drv.zeros(n * 4)
        pw, psc = drv.ro(w_raw), drv.ro(pk_f16(sc))
        tail = [f"{zp}:i64"] if asym else []
        drv.call_emit([pout, pw, psc, f"{n}:i64"] + tail, "i64", n)
        drv.dump(pout, "f32", exp)
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, pw, psc, "0:i64"] + tail, "i64", 0)
        drv.dump(pz, "f32", [5.0, 6.0])
    else:
        affine = variant == "u64_affine_b32"
        if affine:
            pairs = [(r32(round(rng.uniform(0.05, 0.4), 3)), r32(round(rng.uniform(-2.0, 0.5), 3))) for _ in range(n // block)]
            params = [("%out", "ptr"), ("%w", "ptr"), ("%qp", "ptr"), ("%n", "i64")]
            load_blk = (
                "  %bo: i64 = shl.i64 %bi, 3:i64\n"
                "  %qpp: ptr = ptradd.ptr %qp, %bo\n"
                "  %s: f32 = load.f32 %qpp\n"
                "  %mp: ptr = ptradd.ptr %qpp, 4:i64\n"
                "  %lo: f32 = load.f32 %mp"
            )
            val_lines = "  %qf: f32 = sitofp.f32 %q1\n  %y: f32 = fma.f32 %qf, %s, %lo"
            exp = [pairs[i // block][1] + pairs[i // block][0] * q[i] for i in range(n)]
            side_raw = pk_f32([v for pr in pairs for v in pr])
        else:
            sc = _scales(rng, n // block, half=True)
            params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%n", "i64")]
            load_blk = (
                "  %so: i64 = shl.i64 %bi, 1:i64\n"
                "  %sp: ptr = ptradd.ptr %sc, %so\n"
                "  %s: f32 = load16.f32 %sp"
            )
            val_lines = "  %q2: i64 = sub.i64 %q1, 7:i64\n  %qf: f32 = sitofp.f32 %q2\n  %y: f32 = mul.f32 %qf, %s"
            exp = [sc[i // block] * (q[i] - 7) for i in range(n)]
            side_raw = pk_f16(sc)
        if affine:
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, go
go:
  %nw: i64 = shr.i64 %n, 4:i64
  br wloop(0:i64)
wloop(%wi: i64):
  %wp: ptr = elem_ptr.i64 %w, %wi
  %word: i64 = load.i64 %wp
  %bi: i64 = shr.i64 %wi, 1:i64
{load_blk}
  %ob: i64 = shl.i64 %wi, 6:i64
  %obase: ptr = ptradd.ptr %out, %ob
  br nib(0:i64, %word, %obase)
nib(%j: i64, %rest: i64, %oq: ptr):
  %q1: i64 = and.i64 %rest, 15:i64
{val_lines}
  store.f32 %oq, %y
  %rest2: i64 = shr.i64 %rest, 4:i64
  %oq2: ptr = ptradd.ptr %oq, 4:i64
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, 16:i64
  br %jm, nib(%j2, %rest2, %oq2), wnext
wnext:
  %wi2: i64 = add.i64 %wi, 1:i64
  %wm: bool = lt.i64 %wi2, %nw
  br %wm, wloop(%wi2), fin
none:
  ret 0:i64
fin:
  ret %n"""
            w_packed = _nib_words64(q)
        else:
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, go
go:
  %nblk: i64 = shr.i64 %n, 5:i64
  br bloop(0:i64, %w, %out)
bloop(%bi: i64, %wq: ptr, %oq0: ptr):
{load_blk}
  br wloop(0:i64, %wq, %oq0)
wloop(%k: i64, %wp: ptr, %ow: ptr):
  %word: i64 = load32.i64 %wp
  br nib(0:i64, %word, %ow)
nib(%j: i64, %rest: i64, %oq: ptr):
  %q1: i64 = and.i64 %rest, 15:i64
{val_lines}
  store.f32 %oq, %y
  %rest2: i64 = shr.i64 %rest, 4:i64
  %oq2: ptr = ptradd.ptr %oq, 4:i64
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, 8:i64
  br %jm, nib(%j2, %rest2, %oq2), wnext(%oq2)
wnext(%on: ptr):
  %wp2: ptr = ptradd.ptr %wp, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  %km: bool = lt.i64 %k2, 4:i64
  br %km, wloop(%k2, %wp2, %on), bnext(%wp2, %on)
bnext(%wn: ptr, %ob: ptr):
  %bi2: i64 = add.i64 %bi, 1:i64
  %bm: bool = lt.i64 %bi2, %nblk
  br %bm, bloop(%bi2, %wn, %ob), fin
none:
  ret 0:i64
fin:
  ret %n"""
            w_packed = _nib_words(q)
        brief = Brief(
            summary="Expand `%n` word-packed 4-bit codes into the `f32` buffer `%out` and return how many were written",
            formula=(
                "`%out`[i] = min[i / 32] + scale[i / 32] * nib(i), nib(i) = (word[i / 16] >> (4 * (i % 16))) & 15" if affine else
                "`%out`[i] = scale[i / 32] * (nib(i) - 7), nib(i) = (word[i / 8] >> (4 * (i % 8))) & 15"
            ),
            layout=(
                ("`%w` holds `%n`/16 little-endian 64-bit words (`load.i64`, stride 8 bytes), 16 nibbles per word, lowest nibble first" if affine else
                 "`%w` holds `%n`/8 little-endian `u32` words (`load32.i64`, stride 4 bytes), 8 nibbles per word, lowest nibble first"),
                ("`%qp` holds one 8-byte record per 32 codes: `f32` scale at offset 0, `f32` minimum at offset 4" if affine else
                 "`%sc` holds one IEEE half-float scale per 32 codes (`load16.f32`, 2 bytes each)"),
                "`%out` is an `f32` buffer of `%n` elements (stride 4 bytes)",
                "`%n` is a multiple of 32",
            ),
            steps=(
                ("for each 64-bit word wi load it and the record of block wi / 2" if affine else
                 "loop over the 32-code blocks: load the block's scale once, then visit its 4 words"),
                "consume the word nibble by nibble: take rest & 15, then rest = rest >> 4, while the output pointer advances by 4 bytes",
                ("compute minimum + scale * nibble (`fma.f32`)" if affine else "subtract the zero-point 7, convert to `f32` and multiply by the scale"),
                "store the value through the output pointer",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`",),
            result="Return `%n` as `i64`",
            isa=("unsigned codes: no sign extension of the nibble",) if affine else ("the scale is read with `load16.f32` into an `f32`",),
        )
        pout = drv.zeros(n * 4)
        pw, pside = drv.ro(w_packed), drv.ro(side_raw)
        drv.call_emit([pout, pw, pside, f"{n}:i64"], "i64", n)
        drv.dump(pout, "f32", exp)
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, pw, pside, "0:i64"], "i64", 0)
        drv.dump(pz, "f32", [5.0, 6.0])

    aliases = {"%out": ("%out", "%dst", "%dense"), "%w": ("%w", "%codes", "%packed"), "%sc": ("%sc", "%scales")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="i64",
        brief=brief2, body=body2, stub="entry:\n  ret 0:i64", driver=drv,
        acceptance=f"Native oracle: all {n} outputs and the return value, plus the n=0 no-write case.",
    )


# ---------------------------------------------------------------------------
# 3. mat_qpack_gemv: packed Q4/Q8 row-major matrix-vector multiply
# ---------------------------------------------------------------------------

def _q8_row_loop(zp_line: str) -> str:
    return f"""  %bp: ptr = ptradd.ptr %rw, %c
  %b: i64 = load8.i64 %bp
{zp_line}
  %qf: f32 = sitofp.f32 %q
  %xp: ptr = elem_ptr.f32 %x, %c
  %xv: f32 = load.f32 %xp
  %acc2: f32 = fma.f32 %qf, %xv, %acc"""


def gen_mat_qpack_gemv(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("q8_s8_rowscale_f32", "q8_u8zp_f16_bias", "q4_byte_rowscale_f16", "q4_u64_zp_f32")[idx % 4]
    rows = rng.choice((3, 4, 5))
    fn_name = f"{rng.choice(('mat_qgemv', 'mat_packed_mulvec', 'pack_rowmajor_gemv'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name)

    if variant.startswith("q8"):
        cols = rng.choice((12, 16, 20))
        signed = variant == "q8_s8_rowscale_f32"
        x = rand_f32(rng, cols, -1.5, 1.5)
        if signed:
            q = [[rng.randint(-128, 127) for _ in range(cols)] for _ in range(rows)]
            sc = [r32(round(rng.uniform(0.005, 0.03), 4)) for _ in range(rows)]
            w_raw = pk_u8([v & 255 for row in q for v in row])
            zp_line = "  %sx: i64 = shl.i64 %b, 56:i64\n  %q: i64 = sar.i64 %sx, 56:i64"
            params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")]
            scale_lines = "  %sp: ptr = elem_ptr.f32 %sc, %r\n  %s: f32 = load.f32 %sp"
            fin_lines = "  %y: f32 = mul.f32 %racc, %s"
            exp = [sc[r] * sum(q[r][c] * x[c] for c in range(cols)) for r in range(rows)]
            sc_raw = pk_f32(sc)
        else:
            zp = rng.choice((96, 120, 128, 140))
            qu = [[rng.randint(0, 255) for _ in range(cols)] for _ in range(rows)]
            sc = [r16(round(rng.uniform(0.005, 0.03), 4)) for _ in range(rows)]
            bias = rand_f32(rng, rows, -1.0, 1.0)
            w_raw = pk_u8([v for row in qu for v in row])
            zp_line = "  %q: i64 = sub.i64 %b, %zp"
            params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%zp", "i64")]
            scale_lines = "  %so: i64 = shl.i64 %r, 1:i64\n  %sp: ptr = ptradd.ptr %sc, %so\n  %s: f32 = load16.f32 %sp"
            fin_lines = (
                "  %bpp: ptr = elem_ptr.f32 %bias, %r\n"
                "  %bv: f32 = load.f32 %bpp\n"
                "  %y: f32 = fma.f32 %racc, %s, %bv"
            )
            exp = [sc[r] * sum((qu[r][c] - zp) * x[c] for c in range(cols)) + bias[r] for r in range(rows)]
            sc_raw = pk_f16(sc)
        # The unsigned variant gets its bias pointer and column count from a 16-byte header in front
        # of the scales, so it keeps to six integer arguments.
        if signed:
            pre = ""
            cols_op = "%cols"
        else:
            pre = (
                "  %cols: i64 = load.i64 %hdr\n"
                "  %bpp0: ptr = ptradd.ptr %hdr, 8:i64\n"
                "  %bias: ptr = load.ptr %bpp0\n"
            )
            cols_op = "%cols"
            params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%hdr", "ptr"), ("%zp", "i64")]
        rows_guard = "%rows" if signed else "%nrows"
        if not signed:
            pre += "  %rp: ptr = ptradd.ptr %hdr, 16:i64\n  %nrows: i64 = load.i64 %rp\n"
        body = f"""entry:
{pre}  %r_bad: bool = le.i64 {rows_guard}, 0:i64
  %c_bad: bool = le.i64 {cols_op}, 0:i64
  %bad: bool = or.bool %r_bad, %c_bad
  br %bad, done, rloop(0:i64)
rloop(%r: i64):
  %ro: i64 = mul.i64 %r, {cols_op}
  %rw: ptr = ptradd.ptr %w, %ro
{scale_lines}
  br cloop(0:i64, 0.0:f32)
cloop(%c: i64, %acc: f32):
{_q8_row_loop(zp_line)}
  %c2: i64 = add.i64 %c, 1:i64
  %cm: bool = lt.i64 %c2, {cols_op}
  br %cm, cloop(%c2, %acc2), rdone(%acc2)
rdone(%racc: f32):
{fin_lines}
  %op: ptr = elem_ptr.f32 %out, %r
  store.f32 %op, %y
  %r2: i64 = add.i64 %r, 1:i64
  %rm: bool = lt.i64 %r2, {rows_guard}
  br %rm, rloop(%r2), done
done:
  ret"""
        if signed:
            brief = Brief(
                summary="Multiply a row-major signed 8-bit matrix by the `f32` vector `%x` into `%out`",
                formula="`%out`[r] = scale[r] * sum over c < `%cols` of q[r][c] * `%x`[c], q = the byte read as a two's-complement int8",
                layout=(
                    "`%w` holds `%rows` * `%cols` bytes, row r starts at byte r * `%cols`",
                    "`load8.i64` zero-extends: turn the byte into a signed value with `shl.i64` by 56 then `sar.i64` by 56",
                    "`%sc` is an `f32` array with one scale per row",
                    "`%x` has `%cols` `f32` elements, `%out` has `%rows` `f32` elements",
                ),
                steps=(
                    "for each row r, point at its first byte and load its scale",
                    "for each column c, sign-extend byte c, convert it to `f32` and accumulate q * `%x`[c]",
                    "store scale * row sum at `%out`[r]",
                ),
                edges=("`%rows` <= 0 or `%cols` <= 0 returns without writing",),
                result="The function returns nothing: `%out`[0 .. `%rows`-1] holds the products",
                isa=("two nested loops with block parameters",),
            )
            pout = drv.zeros(rows * 4)
            pw, psc, px = drv.ro(w_raw), drv.ro(sc_raw), drv.ro(pk_f32(x))
            drv.call([pout, pw, psc, px, f"{rows}:i64", f"{cols}:i64"], "void")
            drv.dump(pout, "f32", exp)
            pz = drv.buf(pk_f32([5.0, 6.0]))
            drv.call([pz, pw, psc, px, "0:i64", f"{cols}:i64"], "void")
            drv.call([pz, pw, psc, px, f"{rows}:i64", "0:i64"], "void")
            drv.dump(pz, "f32", [5.0, 6.0])
        else:
            brief = Brief(
                summary="Multiply a row-major unsigned 8-bit matrix by the `f32` vector `%x`, add a per-row bias and write `%out`",
                formula="`%out`[r] = scale[r] * (sum over c < cols of (u[r][c] - `%zp`) * `%x`[c]) + bias[r]",
                layout=(
                    "`%hdr` is a 24-byte descriptor: `i64` cols at offset 0, `ptr` bias at offset 8, `i64` rows at offset 16",
                    "`%w` holds rows * cols unsigned bytes (`load8.i64`), row r starts at byte r * cols",
                    "`%sc` holds one IEEE half-float scale per row (`load16.f32`, 2 bytes each)",
                    "bias is an `f32` array with one element per row; `%x` has cols `f32` elements",
                ),
                steps=(
                    "load cols, the bias pointer and rows from `%hdr` (`ptradd.ptr` to the field, then a one-operand load)",
                    "for each row r load its half-float scale and accumulate (byte - `%zp`) * `%x`[c] over the columns",
                    "store `fma.f32 sum, scale, bias[r]` at `%out`[r]",
                ),
                edges=("rows <= 0 or cols <= 0 returns without writing",),
                result="The function returns nothing: `%out`[0 .. rows-1] holds the products",
                isa=("`load.i64` and `load.ptr` take exactly one operand", "the scale is an `f32` read with `load16.f32`"),
            )
            import struct as _st

            pout = drv.zeros(rows * 4)
            pw, psc, px, pb = drv.ro(w_raw), drv.ro(sc_raw), drv.ro(pk_f32(x)), drv.ro(pk_f32(bias))
            ph = drv.buf(_st.pack("<qqq", cols, 0, rows))
            drv.store_ptr(ph, 8, pb)
            drv.call([pout, pw, psc, px, ph, f"{zp}:i64"], "void")
            drv.dump(pout, "f32", exp)
            p1 = drv.zeros(4)
            ph1 = drv.buf(_st.pack("<qqq", cols, 0, 1))
            drv.store_ptr(ph1, 8, pb)
            drv.call([p1, pw, psc, px, ph1, f"{zp}:i64"], "void")
            drv.dump(p1, "f32", exp[:1])
            pz = drv.buf(pk_f32([5.0, 6.0]))
            for shape in ((cols, 0), (0, rows)):
                ph0 = drv.buf(_st.pack("<qqq", shape[0], 0, shape[1]))
                drv.store_ptr(ph0, 8, pb)
                drv.call([pz, pw, psc, px, ph0, f"{zp}:i64"], "void")
            drv.dump(pz, "f32", [5.0, 6.0])
        aliases = {"%out": ("%out", "%y", "%dst"), "%w": ("%w", "%mat", "%wq"), "%x": ("%x", "%vec"), "%hdr": ("%hdr", "%desc", "%shape")}
    else:
        bytewise = variant == "q4_byte_rowscale_f16"
        cols = rng.choice((16, 24, 32)) if bytewise else rng.choice((32, 48))
        x = rand_f32(rng, cols, -1.5, 1.5)
        q = [[rng.randint(0, 15) for _ in range(cols)] for _ in range(rows)]
        if bytewise:
            hi_first = bool(rng.getrandbits(1))
            first, second = ("hi", "lo") if hi_first else ("lo", "hi")
            sc = [r16(round(rng.uniform(0.05, 0.5), 3)) for _ in range(rows)]
            params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")]
            body = f"""entry:
  %r_bad: bool = le.i64 %rows, 0:i64
  %c_bad: bool = le.i64 %cols, 0:i64
  %bad: bool = or.bool %r_bad, %c_bad
  br %bad, done, setup
setup:
  %rb: i64 = shr.i64 %cols, 1:i64
  br rloop(0:i64)
rloop(%r: i64):
  %ro: i64 = mul.i64 %r, %rb
  %rw: ptr = ptradd.ptr %w, %ro
  %so: i64 = shl.i64 %r, 1:i64
  %sp: ptr = ptradd.ptr %sc, %so
  %s: f32 = load16.f32 %sp
  br bloop(0:i64, 0.0:f32)
bloop(%i: i64, %acc: f32):
  %bp: ptr = ptradd.ptr %rw, %i
  %b: i64 = load8.i64 %bp
  %lo: i64 = and.i64 %b, 15:i64
  %hi: i64 = shr.i64 %b, 4:i64
  %q0: i64 = sub.i64 %{first}, 8:i64
  %q1: i64 = sub.i64 %{second}, 8:i64
  %f0: f32 = sitofp.f32 %q0
  %f1: f32 = sitofp.f32 %q1
  %xo: i64 = shl.i64 %i, 3:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %x0: f32 = load.f32 %xp
  %xp1: ptr = ptradd.ptr %xp, 4:i64
  %x1: f32 = load.f32 %xp1
  %a1: f32 = fma.f32 %f0, %x0, %acc
  %a2: f32 = fma.f32 %f1, %x1, %a1
  %i2: i64 = add.i64 %i, 1:i64
  %im: bool = lt.i64 %i2, %rb
  br %im, bloop(%i2, %a2), rdone(%a2)
rdone(%racc: f32):
  %y: f32 = mul.f32 %racc, %s
  %op: ptr = elem_ptr.f32 %out, %r
  store.f32 %op, %y
  %r2: i64 = add.i64 %r, 1:i64
  %rm: bool = lt.i64 %r2, %rows
  br %rm, rloop(%r2), done
done:
  ret"""
            exp = [sc[r] * sum((q[r][c] - 8) * x[c] for c in range(cols)) for r in range(rows)]
            w_raw = b"".join(_nib_bytes(row, hi_first) for row in q)
            order = "high nibble first" if hi_first else "low nibble first"
            brief = Brief(
                summary="Multiply a row-major 4-bit matrix (two weights per byte) by the `f32` vector `%x` into `%out`",
                formula="`%out`[r] = scale[r] * sum over c < `%cols` of (nib(r, c) - 8) * `%x`[c]",
                layout=(
                    f"`%w` holds `%rows` * `%cols`/2 bytes; row r starts at byte r * (`%cols` >> 1); two weights per byte, {order}",
                    "`%sc` holds one IEEE half-float scale per row (`load16.f32`, 2 bytes each)",
                    "`%x` has `%cols` `f32` elements (`%cols` is even), `%out` has `%rows` `f32` elements",
                ),
                steps=(
                    "for each row r compute its byte offset r * (`%cols` >> 1) and load its scale",
                    "for each byte i of the row split the two nibbles, subtract 8 and convert to `f32`",
                    "accumulate both products with `%x`[2i] and `%x`[2i + 1]",
                    "store scale * row sum at `%out`[r]",
                ),
                edges=("`%rows` <= 0 or `%cols` <= 0 returns without writing",),
                result="The function returns nothing: `%out`[0 .. `%rows`-1] holds the products",
                isa=("the scale is an `f32` read with `load16.f32`",),
            )
            sc_raw = pk_f16(sc)
        else:
            zp = rng.choice((6, 7, 9))
            sc = [r32(round(rng.uniform(0.05, 0.5), 3)) for _ in range(rows)]
            params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")]
            body = f"""entry:
  %r_bad: bool = le.i64 %rows, 0:i64
  %c_bad: bool = le.i64 %cols, 0:i64
  %bad: bool = or.bool %r_bad, %c_bad
  br %bad, done, setup
setup:
  %nw: i64 = shr.i64 %cols, 4:i64
  br rloop(0:i64)
rloop(%r: i64):
  %rwi: i64 = mul.i64 %r, %nw
  %rw: ptr = elem_ptr.i64 %w, %rwi
  %sp: ptr = elem_ptr.f32 %sc, %r
  %s: f32 = load.f32 %sp
  br wloop(0:i64, 0.0:f32)
wloop(%wi: i64, %acc: f32):
  %wp: ptr = elem_ptr.i64 %rw, %wi
  %word: i64 = load.i64 %wp
  %xb: i64 = shl.i64 %wi, 6:i64
  %xp: ptr = ptradd.ptr %x, %xb
  br nib(0:i64, %word, %xp, %acc)
nib(%j: i64, %rest: i64, %xq: ptr, %a: f32):
  %q1: i64 = and.i64 %rest, 15:i64
  %q2: i64 = sub.i64 %q1, {zp}:i64
  %qf: f32 = sitofp.f32 %q2
  %xv: f32 = load.f32 %xq
  %a2: f32 = fma.f32 %qf, %xv, %a
  %rest2: i64 = shr.i64 %rest, 4:i64
  %xq2: ptr = ptradd.ptr %xq, 4:i64
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, 16:i64
  br %jm, nib(%j2, %rest2, %xq2, %a2), wnext(%a2)
wnext(%aw: f32):
  %wi2: i64 = add.i64 %wi, 1:i64
  %wm: bool = lt.i64 %wi2, %nw
  br %wm, wloop(%wi2, %aw), rdone(%aw)
rdone(%racc: f32):
  %y: f32 = mul.f32 %racc, %s
  %op: ptr = elem_ptr.f32 %out, %r
  store.f32 %op, %y
  %r2: i64 = add.i64 %r, 1:i64
  %rm: bool = lt.i64 %r2, %rows
  br %rm, rloop(%r2), done
done:
  ret"""
            exp = [sc[r] * sum((q[r][c] - zp) * x[c] for c in range(cols)) for r in range(rows)]
            w_raw = b"".join(_nib_words64(row) for row in q)
            brief = Brief(
                summary="Multiply a row-major 4-bit matrix packed in 64-bit words by the `f32` vector `%x` into `%out`",
                formula=f"`%out`[r] = scale[r] * sum over c < `%cols` of (nib(r, c) - {zp}) * `%x`[c], nib(r, c) = (word[r][c / 16] >> (4 * (c % 16))) & 15",
                layout=(
                    "`%w` holds `%rows` * `%cols`/16 little-endian 64-bit words (`load.i64`); row r starts at word r * (`%cols` >> 4)",
                    "each word packs 16 nibbles, lowest nibble first",
                    "`%sc` is an `f32` array with one scale per row",
                    "`%x` has `%cols` `f32` elements (`%cols` is a multiple of 16), `%out` has `%rows` `f32` elements",
                ),
                steps=(
                    "for each row r locate its first word and load its scale",
                    "for each word wi of the row load it once and point at `%x`[16 * wi]",
                    f"consume the word 16 times: q = (rest & 15) - {zp}, rest = rest >> 4, accumulate q * x while the `%x` pointer advances by 4 bytes",
                    "store scale * row sum at `%out`[r]",
                ),
                edges=("`%rows` <= 0 or `%cols` <= 0 returns without writing",),
                result="The function returns nothing: `%out`[0 .. `%rows`-1] holds the products",
                isa=("three nested loops (rows, words, nibbles) with block parameters",),
            )
            sc_raw = pk_f32(sc)
        pout = drv.zeros(rows * 4)
        pw, psc, px = drv.ro(w_raw), drv.ro(sc_raw), drv.ro(pk_f32(x))
        drv.call([pout, pw, psc, px, f"{rows}:i64", f"{cols}:i64"], "void")
        drv.dump(pout, "f32", exp)
        p1 = drv.zeros(4)
        drv.call([p1, pw, psc, px, "1:i64", f"{cols}:i64"], "void")
        drv.dump(p1, "f32", exp[:1])
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call([pz, pw, psc, px, "0:i64", f"{cols}:i64"], "void")
        drv.call([pz, pw, psc, px, f"{rows}:i64", "0:i64"], "void")
        drv.dump(pz, "f32", [5.0, 6.0])
        aliases = {"%out": ("%out", "%y", "%dst"), "%w": ("%w", "%mat", "%wq"), "%x": ("%x", "%vec"), "%sc": ("%sc", "%row_scale")}

    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv,
        acceptance=f"Native oracle: every output row of a {rows}x{cols} matrix, plus an empty-shape no-write case.",
    )


# ---------------------------------------------------------------------------
# 4. mat_fused2_gemv (validation family): two rows per pass share every load of x
# ---------------------------------------------------------------------------

def gen_mat_fused2_gemv(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("q8_pair_tail", "q4_pair_tail", "q8_pair_even", "q4_pair_even")[idx % 4]
    q4 = variant.startswith("q4")
    tail = variant.endswith("tail")
    rows = rng.choice((5, 7)) if tail else rng.choice((4, 6))
    cols = rng.choice((8, 12, 16))
    x = rand_f32(rng, cols, -1.5, 1.5)
    fn_name = f"{rng.choice(('mat_gemv_pair', 'mat_tworow_fused', 'pack_dualrow_mulvec'))}_{variant}_{idx}"
    params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")]

    if q4:
        q = [[rng.randint(0, 15) for _ in range(cols)] for _ in range(rows)]
        sc = [r16(round(rng.uniform(0.05, 0.5), 3)) for _ in range(rows)]
        w_raw = b"".join(_nib_bytes(row, False) for row in q)
        sc_raw = pk_f16(sc)
        exp = [sc[r] * sum((q[r][c] - 8) * x[c] for c in range(cols)) for r in range(rows)]
        row_bytes = "  %rb: i64 = shr.i64 %cols, 1:i64"
        n_inner = "%rb"

        def scale_load(tag: str, row: str) -> str:
            return f"  %so{tag}: i64 = shl.i64 {row}, 1:i64\n  %sp{tag}: ptr = ptradd.ptr %sc, %so{tag}\n  %s{tag}: f32 = load16.f32 %sp{tag}"

        def step(tag: str, base: str, acc: str) -> str:
            return f"""  %bp{tag}: ptr = ptradd.ptr {base}, %i
  %b{tag}: i64 = load8.i64 %bp{tag}
  %lo{tag}: i64 = and.i64 %b{tag}, 15:i64
  %hi{tag}: i64 = shr.i64 %b{tag}, 4:i64
  %ql{tag}: i64 = sub.i64 %lo{tag}, 8:i64
  %qh{tag}: i64 = sub.i64 %hi{tag}, 8:i64
  %fl{tag}: f32 = sitofp.f32 %ql{tag}
  %fh{tag}: f32 = sitofp.f32 %qh{tag}
  %t{tag}: f32 = fma.f32 %fl{tag}, %x0, {acc}
  %n{tag}: f32 = fma.f32 %fh{tag}, %x1, %t{tag}"""

        x_loads = """  %xo: i64 = shl.i64 %i, 3:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %x0: f32 = load.f32 %xp
  %xp1: ptr = ptradd.ptr %xp, 4:i64
  %x1: f32 = load.f32 %xp1"""
        layout_w = "`%w` holds `%rows` * `%cols`/2 bytes; row r starts at byte r * (`%cols` >> 1); two 4-bit weights per byte, low nibble first, zero-point 8"
        layout_s = "`%sc` holds one IEEE half-float scale per row (`load16.f32`, 2 bytes each)"
        formula = "`%out`[r] = scale[r] * sum over c < `%cols` of (nib(r, c) - 8) * `%x`[c]"
    else:
        q = [[rng.randint(-128, 127) for _ in range(cols)] for _ in range(rows)]
        sc = [r32(round(rng.uniform(0.005, 0.03), 4)) for _ in range(rows)]
        w_raw = pk_u8([v & 255 for row in q for v in row])
        sc_raw = pk_f32(sc)
        exp = [sc[r] * sum(q[r][c] * x[c] for c in range(cols)) for r in range(rows)]
        row_bytes = "  %rb: i64 = add.i64 %cols, 0:i64"
        n_inner = "%rb"

        def scale_load(tag: str, row: str) -> str:
            return f"  %sp{tag}: ptr = elem_ptr.f32 %sc, {row}\n  %s{tag}: f32 = load.f32 %sp{tag}"

        def step(tag: str, base: str, acc: str) -> str:
            return f"""  %bp{tag}: ptr = ptradd.ptr {base}, %i
  %b{tag}: i64 = load8.i64 %bp{tag}
  %sx{tag}: i64 = shl.i64 %b{tag}, 56:i64
  %q{tag}: i64 = sar.i64 %sx{tag}, 56:i64
  %f{tag}: f32 = sitofp.f32 %q{tag}
  %n{tag}: f32 = fma.f32 %f{tag}, %x0, {acc}"""

        x_loads = "  %xp: ptr = elem_ptr.f32 %x, %i\n  %x0: f32 = load.f32 %xp"
        layout_w = "`%w` holds `%rows` * `%cols` bytes, each a two's-complement int8 (`load8.i64`, then `shl.i64` 56 and `sar.i64` 56); row r starts at byte r * `%cols`"
        layout_s = "`%sc` is an `f32` array with one scale per row"
        formula = "`%out`[r] = scale[r] * sum over c < `%cols` of q[r][c] * `%x`[c]"

    pair_exit = "tail_chk(%r2)" if tail else "done"
    tail_blocks = ""
    if tail:
        tail_blocks = f"""tail_chk(%rt: i64):
  %has_tail: bool = lt.i64 %rt, %rows
  br %has_tail, tail_row(%rt), done
tail_row(%rl: i64):
  %rol: i64 = mul.i64 %rl, %rb
  %rwl: ptr = ptradd.ptr %w, %rol
{scale_load("L", "%rl")}
  br tloop(0:i64, 0.0:f32)
tloop(%i: i64, %accL: f32):
{x_loads}
{step("L", "%rwl", "%accL")}
  %i2: i64 = add.i64 %i, 1:i64
  %im: bool = lt.i64 %i2, {n_inner}
  br %im, tloop(%i2, %nL), tdone(%nL)
tdone(%rL: f32):
  %yL: f32 = mul.f32 %rL, %sL
  %opL: ptr = elem_ptr.f32 %out, %rl
  store.f32 %opL, %yL
  br done
"""
        # The tail loop reuses the names %i / %x0 of the pair loop, so give it its own.
        tail_blocks = rename_values(
            tail_blocks,
            {f"%{k}": f"%t{k}" for k in ("i", "i2", "im", "xo", "xp", "xp1", "x0", "x1")},
        )
    first_guard = "  %one: bool = lt.i64 %rows, 2:i64\n  br %one, tail_chk(0:i64), ploop(0:i64)" if tail else "  br ploop(0:i64)"
    body = f"""entry:
  %r_bad: bool = le.i64 %rows, 0:i64
  %c_bad: bool = le.i64 %cols, 0:i64
  %bad: bool = or.bool %r_bad, %c_bad
  br %bad, done, setup
setup:
{row_bytes}
{first_guard}
ploop(%r: i64):
  %rB: i64 = add.i64 %r, 1:i64
  %roA: i64 = mul.i64 %r, %rb
  %roB: i64 = add.i64 %roA, %rb
  %rwA: ptr = ptradd.ptr %w, %roA
  %rwB: ptr = ptradd.ptr %w, %roB
{scale_load("A", "%r")}
{scale_load("B", "%rB")}
  br iloop(0:i64, 0.0:f32, 0.0:f32)
iloop(%i: i64, %accA: f32, %accB: f32):
{x_loads}
{step("A", "%rwA", "%accA")}
{step("B", "%rwB", "%accB")}
  %i2: i64 = add.i64 %i, 1:i64
  %im: bool = lt.i64 %i2, {n_inner}
  br %im, iloop(%i2, %nA, %nB), pdone(%nA, %nB)
pdone(%rA: f32, %rBv: f32):
  %yA: f32 = mul.f32 %rA, %sA
  %yB: f32 = mul.f32 %rBv, %sB
  %opA: ptr = elem_ptr.f32 %out, %r
  store.f32 %opA, %yA
  %opB: ptr = ptradd.ptr %opA, 4:i64
  store.f32 %opB, %yB
  %r2: i64 = add.i64 %r, 2:i64
  %r3: i64 = add.i64 %r2, 1:i64
  %pm: bool = lt.i64 %r3, %rows
  br %pm, ploop(%r2), {pair_exit}
{tail_blocks}done:
  ret"""
    brief = Brief(
        summary="Fused two-row matrix-vector multiply: process the packed matrix two rows at a time so each element of `%x` is loaded once per pair",
        formula=formula,
        layout=(
            layout_w,
            layout_s,
            "`%x` has `%cols` `f32` elements, `%out` has `%rows` `f32` elements",
            ("`%rows` may be odd" if tail else "`%rows` is even"),
        ),
        steps=(
            "take rows r and r + 1 together while r + 1 < `%rows`: keep two accumulators in one inner loop",
            "inside the inner loop load the `%x` element(s) once and use them for both rows",
            "after the inner loop scale both sums and store `%out`[r] and `%out`[r + 1], then advance r by 2",
            ("if one row is left over, compute it alone with a single-accumulator loop" if tail else "an even row count leaves no remainder"),
        ),
        edges=(
            "`%rows` <= 0 or `%cols` <= 0 returns without writing",
            ("a single row (`%rows` = 1) goes straight to the leftover-row path" if tail else "`%rows` is guaranteed even, so no leftover-row path is needed"),
        ),
        result="The function returns nothing: `%out`[0 .. `%rows`-1] holds the products",
        isa=("the pair loop carries two `f32` accumulators as block parameters",),
    )
    drv = Driver(fn_name, fn_name)
    pout = drv.zeros(rows * 4)
    pw, psc, px = drv.ro(w_raw), drv.ro(sc_raw), drv.ro(pk_f32(x))
    drv.call([pout, pw, psc, px, f"{rows}:i64", f"{cols}:i64"], "void")
    drv.dump(pout, "f32", exp)
    # Every smaller row count the contract allows: each exercises a different pair / leftover path.
    for m in ((4, 3, 2, 1) if tail else (2,)):
        pm = drv.zeros(m * 4)
        drv.call([pm, pw, psc, px, f"{m}:i64", f"{cols}:i64"], "void")
        drv.dump(pm, "f32", exp[:m])
    pz = drv.buf(pk_f32([5.0, 6.0]))
    drv.call([pz, pw, psc, px, "0:i64", f"{cols}:i64"], "void")
    drv.call([pz, pw, psc, px, f"{rows}:i64", "0:i64"], "void")
    drv.dump(pz, "f32", [5.0, 6.0])
    aliases = {"%out": ("%out", "%y", "%dst"), "%w": ("%w", "%mat", "%wq"), "%x": ("%x", "%vec"), "%sc": ("%sc", "%row_scale")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="void",
        brief=brief2, body=body2, stub="entry:\n  ret", driver=drv,
        acceptance=f"Native oracle: every row of a {rows}x{cols} matrix, single-row and empty cases.",
    )


# ---------------------------------------------------------------------------
# 5. vec_avx2_nib: AVX2 i32x8 / f32x8 nibble kernels (dequant, axpy, energy)
# ---------------------------------------------------------------------------

_AVX2_SHIFT_TABLE = """  %sh_p: ptr = alloca 32:i64
  store32.i64 %sh_p, 0:i64
  %s1: ptr = ptradd.ptr %sh_p, 4:i64
  store32.i64 %s1, 4:i64
  %s2: ptr = ptradd.ptr %sh_p, 8:i64
  store32.i64 %s2, 8:i64
  %s3: ptr = ptradd.ptr %sh_p, 12:i64
  store32.i64 %s3, 12:i64
  %s4: ptr = ptradd.ptr %sh_p, 16:i64
  store32.i64 %s4, 16:i64
  %s5: ptr = ptradd.ptr %sh_p, 20:i64
  store32.i64 %s5, 20:i64
  %s6: ptr = ptradd.ptr %sh_p, 24:i64
  store32.i64 %s6, 24:i64
  %s7: ptr = ptradd.ptr %sh_p, 28:i64
  store32.i64 %s7, 28:i64
  %shifts: i32x8 = loadu.i32x8 %sh_p"""

_AVX2_HSUM = """  %hb: ptr = alloca 32:i64
  storeu.f32x8 %hb, %fin
  %h0: f32 = load.f32 %hb
  %hp1: ptr = ptradd.ptr %hb, 4:i64
  %h1: f32 = load.f32 %hp1
  %hp2: ptr = ptradd.ptr %hb, 8:i64
  %h2: f32 = load.f32 %hp2
  %hp3: ptr = ptradd.ptr %hb, 12:i64
  %h3: f32 = load.f32 %hp3
  %hp4: ptr = ptradd.ptr %hb, 16:i64
  %h4: f32 = load.f32 %hp4
  %hp5: ptr = ptradd.ptr %hb, 20:i64
  %h5: f32 = load.f32 %hp5
  %hp6: ptr = ptradd.ptr %hb, 24:i64
  %h6: f32 = load.f32 %hp6
  %hp7: ptr = ptradd.ptr %hb, 28:i64
  %h7: f32 = load.f32 %hp7
  %h01: f32 = add.f32 %h0, %h1
  %h23: f32 = add.f32 %h2, %h3
  %h45: f32 = add.f32 %h4, %h5
  %h67: f32 = add.f32 %h6, %h7
  %h03: f32 = add.f32 %h01, %h23
  %h47: f32 = add.f32 %h45, %h67
  %tot: f32 = add.f32 %h03, %h47"""


def gen_vec_avx2_nib(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("dequant8", "axpy8", "energy8")[idx % 3]
    zp = rng.choice((6, 7, 8, 9))
    n = 32 * rng.choice((2, 3))
    q = [rng.randint(0, 15) for _ in range(n)]
    sc = [r32(round(rng.uniform(0.05, 0.5), 3)) for _ in range(n // 32)]
    fn_name = f"{rng.choice(('vec_avx2_nib', 'vec_ymm_q4', 'pack_avx2_u4'))}_{variant}_z{zp}_{idx}"
    drv = Driver(fn_name, fn_name)
    unpack = f"""  %wp: ptr = elem_ptr.i32 %w, %wi
  %word: i64 = load32.i64 %wp
  %wv: i32x8 = splat.i32x8 %word
  %shv: i32x8 = shr.i32x8 %wv, %shifts
  %nib: i32x8 = and.i32x8 %shv, %m15
  %qv: i32x8 = sub.i32x8 %nib, %czp
  %qf: f32x8 = sitofp.f32x8 %qv
  %blk: i64 = shr.i64 %wi, 2:i64
  %sp: ptr = elem_ptr.f32 %sc, %blk
  %s: f32 = load.f32 %sp
  %sv: f32x8 = splat.f32x8 %s
  %dq: f32x8 = mul.f32x8 %qf, %sv"""
    common_layout = (
        "`%w` holds `%n`/8 little-endian `u32` words (`load32.i64`, stride 4 bytes), 8 nibbles per word, lowest nibble first",
        "`%sc` is an `f32` array with one scale per 32 weights (so per 4 words)",
        "`%n` is a multiple of 32",
    )
    isa = (
        "unpack all 8 nibbles of a word at once: `splat.i32x8` the word, `shr.i32x8` by a per-lane count vector (0, 4, ..., 28), `and.i32x8` with 15, `sub.i32x8` the zero-point, `sitofp.f32x8`",
        "build the count vector by writing eight `store32.i64` values into a 32-byte `alloca` and reading it with `loadu.i32x8`",
        "use `loadu`/`storeu` for `f32x8` memory access (the buffers are not 32-byte aligned)",
    )
    deq = [sc[i // 32] * (q[i] - zp) for i in range(n)]
    setup = f"""{_AVX2_SHIFT_TABLE}
  %m15: i32x8 = splat.i32x8 15:i64
  %czp: i32x8 = splat.i32x8 {zp}:i64
  %nw: i64 = shr.i64 %n, 3:i64"""

    if variant == "dequant8":
        params = [("%out", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%n", "i64")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, setup
setup:
{setup}
  br loop(0:i64)
loop(%wi: i64):
{unpack}
  %ob: i64 = shl.i64 %wi, 5:i64
  %op: ptr = ptradd.ptr %out, %ob
  storeu.f32x8 %op, %dq
  %wi2: i64 = add.i64 %wi, 1:i64
  %m: bool = lt.i64 %wi2, %nw
  br %m, loop(%wi2), fin
none:
  ret 0:i64
fin:
  ret %nw"""
        brief = Brief(
            summary="AVX2 dequantisation: expand `%n` 4-bit weights to `f32`, one `u32` word (8 weights) per `f32x8` store",
            formula=f"`%out`[i] = scale[i / 32] * (nib(i) - {zp}), nib(i) = (word[i / 8] >> (4 * (i % 8))) & 15",
            layout=common_layout + ("`%out` is an `f32` buffer of `%n` elements",),
            steps=(
                "build the shift-count vector and the splatted mask and zero-point once, before the loop",
                "for each word wi unpack its 8 nibbles into an `f32x8` and multiply by the splatted block scale",
                "`storeu.f32x8` the 8 values at `%out` + 32 * wi bytes",
            ),
            edges=("`%n` <= 0 writes nothing and returns `0:i64`",),
            result="Return the number of words processed (`%n` >> 3) as `i64`",
            isa=isa,
        )
        pout = drv.zeros(n * 4)
        pw, psc = drv.ro(_nib_words(q)), drv.ro(pk_f32(sc))
        drv.call_emit([pout, pw, psc, f"{n}:i64"], "i64", n // 8)
        drv.dump(pout, "f32", deq)
        pz = drv.zeros(64)
        drv.call_emit([pz, pw, psc, "0:i64"], "i64", 0)
        drv.dump(pz, "f32", [0.0] * 16)
        stub = "entry:\n  ret 0:i64"
        ret = "i64"
    elif variant == "axpy8":
        alpha = r32(round(rng.uniform(-1.5, 1.5), 2)) or 0.5
        y0 = rand_f32(rng, n, -1.0, 1.0)
        params = [("%y", "ptr"), ("%w", "ptr"), ("%sc", "ptr"), ("%n", "i64"), ("%alpha", "f32")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, fin, setup
setup:
{setup}
  %av: f32x8 = splat.f32x8 %alpha
  br loop(0:i64)
loop(%wi: i64):
{unpack}
  %ob: i64 = shl.i64 %wi, 5:i64
  %yp: ptr = ptradd.ptr %y, %ob
  %yv: f32x8 = loadu.f32x8 %yp
  %yn: f32x8 = fma.f32x8 %dq, %av, %yv
  storeu.f32x8 %yp, %yn
  %wi2: i64 = add.i64 %wi, 1:i64
  %m: bool = lt.i64 %wi2, %nw
  br %m, loop(%wi2), fin
fin:
  ret"""
        brief = Brief(
            summary="AVX2 quantised axpy: add `%alpha` times the dequantised 4-bit weights to the `f32` vector `%y` in place",
            formula=f"`%y`[i] = `%y`[i] + `%alpha` * scale[i / 32] * (nib(i) - {zp}), nib(i) = (word[i / 8] >> (4 * (i % 8))) & 15",
            layout=common_layout + ("`%y` is an `f32` buffer of `%n` elements, updated in place",),
            steps=(
                "build the shift-count vector, the mask, the zero-point and `splat.f32x8 %alpha` once",
                "for each word wi unpack its 8 nibbles into an `f32x8` and multiply by the splatted block scale",
                "load the 8 matching elements of `%y`, combine with `fma.f32x8 dequant, alpha, y` and store them back",
            ),
            edges=("`%n` <= 0 leaves `%y` untouched",),
            result="The function returns nothing: `%y` is updated in place",
            isa=isa,
        )
        py = drv.buf(pk_f32(y0))
        pw, psc = drv.ro(_nib_words(q)), drv.ro(pk_f32(sc))
        drv.call([py, pw, psc, f"{n}:i64", f"{alpha!r}:f32"], "void")
        drv.dump(py, "f32", [y0[i] + alpha * deq[i] for i in range(n)])
        pz = drv.buf(pk_f32(y0[:8]))
        drv.call([pz, pw, psc, "0:i64", f"{alpha!r}:f32"], "void")
        drv.dump(pz, "f32", y0[:8])
        stub = "entry:\n  ret"
        ret = "void"
    else:
        params = [("%w", "ptr"), ("%sc", "ptr"), ("%n", "i64")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
setup:
{setup}
  %z8: f32x8 = splat.f32x8 0.0:f32
  br loop(0:i64, %z8)
loop(%wi: i64, %acc: f32x8):
{unpack}
  %acc2: f32x8 = fma.f32x8 %dq, %dq, %acc
  %wi2: i64 = add.i64 %wi, 1:i64
  %m: bool = lt.i64 %wi2, %nw
  br %m, loop(%wi2, %acc2), hsum(%acc2)
zero:
  ret 0.0:f32
hsum(%fin: f32x8):
{_AVX2_HSUM}
  ret %tot"""
        brief = Brief(
            summary="AVX2 energy of a 4-bit weight vector: return the sum of squares of the dequantised weights",
            formula=f"result = sum over i < `%n` of (scale[i / 32] * (nib(i) - {zp}))^2, nib(i) = (word[i / 8] >> (4 * (i % 8))) & 15",
            layout=common_layout,
            steps=(
                "build the shift-count vector, the mask and the zero-point once; start an `f32x8` accumulator at zero",
                "for each word wi unpack its 8 nibbles into an `f32x8`, multiply by the splatted block scale and accumulate `fma.f32x8 d, d, acc`",
                "after the loop store the accumulator to a 32-byte `alloca` and add its 8 lanes pairwise: (0+1), (2+3), (4+5), (6+7), then the two halves",
            ),
            edges=("`%n` <= 0 returns `0.0:f32`",),
            result="Return the sum of squares as `f32`",
            isa=isa,
        )
        pw, psc = drv.ro(_nib_words(q)), drv.ro(pk_f32(sc))
        drv.call_emit([pw, psc, f"{n}:i64"], "f32", sum(v * v for v in deq))
        drv.call_emit([pw, psc, "0:i64"], "f32", 0.0)
        drv.call_emit([pw, psc, "32:i64"], "f32", sum(v * v for v in deq[:32]))
        stub = "entry:\n  ret 0.0:f32"
        ret = "f32"

    aliases = {"%out": ("%out", "%dst"), "%w": ("%w", "%codes", "%packed"), "%sc": ("%sc", "%scales"), "%y": ("%y", "%acc_vec")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Native AVX2 oracle on n={n} with zero-point {zp}, plus the empty case.",
    )


FAMILIES: tuple[FamilyDef, ...] = (
    FamilyDef("quant_nib_dot", "quant_subbyte", "train", _T_QUANT, gen_quant_nib_dot),
    FamilyDef("quant_nib_dequant", "quant_subbyte", "train", _T_QUANT, gen_quant_nib_dequant),
    FamilyDef("mat_qpack_gemv", "quant_subbyte", "train", _T_QUANT + ("two_operand_load",), gen_mat_qpack_gemv),
    FamilyDef("mat_fused2_gemv", "quant_subbyte", "val", _T_QUANT, gen_mat_fused2_gemv),
    FamilyDef("vec_avx2_nib", "quant_subbyte", "train", ("avx2_i32x8_unpack", "q4_nibble_unpack"), gen_vec_avx2_nib),
)
