"""`v7.1-Kernel` families: numerically stable multi-pass reductions (category `stable_reduction`).

Seven families: safe softmax, log-sum-exp, online-rescaled weighted sum, arg-select with tie
rules and an empty sentinel, top-2 selection, variance / LayerNorm, and RMSNorm.
"""

from __future__ import annotations

import math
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
    pk_i64,
    pk_u8,
    r16,
    r32,
    rand_f32,
)

_MATH = ("std/math.rig",)
_T_SOFT = ("hallucinated_helper_call", "multi_pass_reduction", "max_init_rule")
_T_ARG = ("type_mismatch_index_vs_value", "empty_sentinel", "tie_breaking")
_T_NORM = ("multi_pass_reduction", "f32_literal_and_cast_typing")


def _softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _wide(rng: random.Random, n: int, at: int = 1) -> list[float]:
    """Logits whose spread overflows or underflows `exp` unless the true maximum is subtracted.

    Softmax and log-sum-exp do not change when a wrong pivot is subtracted, as long as `exp`
    stays in range, so ordinary logits cannot tell a correct maximum pass from a broken one.
    Here the largest value (1000) sits at index `at` and the smallest (-800) at index 0.
    """
    vals = rand_f32(rng, n, -3.0, 3.0)
    vals[0] = -800.0
    vals[at] = 1000.0
    return vals


def _wides(rng: random.Random, n: int) -> list[list[float]]:
    """Two wide vectors with the maximum at the last and the second-to-last index.

    One of them is odd and one even, and both are at the end: a maximum scan that skips every
    other element, or stops one element early, misses the maximum in at least one of them.
    """
    return [_wide(rng, n, at=n - 1), _wide(rng, n, at=n - 2)]


# ---------------------------------------------------------------------------
# 1. norm_softmax3: three-pass safe softmax
# ---------------------------------------------------------------------------

def gen_norm_softmax3(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("out_neg1e30", "inplace_invt_first", "out_ret_max", "strided_inplace")[idx % 4]
    n = rng.choice((5, 7, 9, 12))
    x = rand_f32(rng, n, -3.0, 3.0)
    fn_name = f"{rng.choice(('norm_softmax', 'norm_prob_simplex', 'vec_softmax3'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, imports=_MATH)
    ret = "void"
    stub = "entry:\n  ret"

    if variant == "out_neg1e30":
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, mx(0:i64, -1e30:f32)
mx(%i: i64, %m: f32):
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %m2: f32 = max.f32 %m, %v
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, mx(%i2, %m2), ex(0:i64, 0.0:f32, %m2)
ex(%j: i64, %sum: f32, %mm: f32):
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %vj, %mm
  %e: f32 = exp.f32 %d
  %ojp: ptr = elem_ptr.f32 %out, %j
  store.f32 %ojp, %e
  %sum2: f32 = add.f32 %sum, %e
  %j2: i64 = add.i64 %j, 1:i64
  %c2: bool = lt.i64 %j2, %n
  br %c2, ex(%j2, %sum2, %mm), nm(0:i64, %sum2)
nm(%k: i64, %tot: f32):
  %okp: ptr = elem_ptr.f32 %out, %k
  %ek: f32 = load.f32 %okp
  %pk: f32 = div.f32 %ek, %tot
  store.f32 %okp, %pk
  %k2: i64 = add.i64 %k, 1:i64
  %c3: bool = lt.i64 %k2, %n
  br %c3, nm(%k2, %tot), done
done:
  ret"""
        brief = Brief(
            summary="Write the numerically stable softmax of `%x[0 .. %n-1]` into `%out` (the input is left untouched)",
            formula="`%out`[i] = exp(`%x`[i] - m) / sum over j of exp(`%x`[j] - m), with m = max over j of `%x`[j]",
            layout=("`%x` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes)", "`%x` and `%out` do not overlap"),
            steps=(
                "pass 1: find the maximum, starting the running maximum at `-1e30:f32` and scanning from index 0",
                "pass 2: store exp(`%x`[i] - max) into `%out`[i] and sum those values",
                "pass 3: divide every `%out`[i] by the sum",
            ),
            edges=("`%n` <= 0 returns without touching memory",),
            result="The function returns nothing: `%out` holds probabilities that sum to 1",
            isa=("use `exp.f32` and `max.f32`; there is no helper function to call for the maximum",),
        )
        pout = drv.zeros(n * 4)
        px = drv.ro(pk_f32(x))
        drv.call([pout, px, f"{n}:i64"], "void")
        drv.dump(pout, "f32", _softmax(x))
        for wide in _wides(rng, n):
            pw_out = drv.zeros(n * 4)
            drv.call([pw_out, drv.ro(pk_f32(wide)), f"{n}:i64"], "void")
            drv.dump(pw_out, "f32", _softmax(wide))
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call([pz, px, "0:i64"], "void")
        drv.dump(pz, "f32", [5.0, 6.0])
        p1 = drv.zeros(4)
        drv.call([p1, px, "1:i64"], "void")
        drv.dump(p1, "f32", [1.0])
    elif variant == "inplace_invt_first":
        inv_t = rng.choice((0.5, 0.75, 1.25, 2.0))
        params = [("%x", "ptr"), ("%n", "i64"), ("%inv_t", "f32")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, init
init:
  %x0: f32 = load.f32 %x
  %z0: f32 = mul.f32 %x0, %inv_t
  br mchk(1:i64, %z0)
mchk(%i: i64, %m: f32):
  %more: bool = lt.i64 %i, %n
  br %more, mbody, echk(0:i64, 0.0:f32)
mbody:
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %z: f32 = mul.f32 %v, %inv_t
  %m2: f32 = max.f32 %m, %z
  %i2: i64 = add.i64 %i, 1:i64
  br mchk(%i2, %m2)
echk(%j: i64, %sum: f32):
  %emore: bool = lt.i64 %j, %n
  br %emore, ebody, scale
ebody:
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %d: f32 = mul.f32 %vj, %inv_t
  %dd: f32 = sub.f32 %d, %m
  %e: f32 = exp.f32 %dd
  store.f32 %xjp, %e
  %sum2: f32 = add.f32 %sum, %e
  %j2: i64 = add.i64 %j, 1:i64
  br echk(%j2, %sum2)
scale:
  %inv: f32 = div.f32 1.0:f32, %sum
  br nchk(0:i64)
nchk(%k: i64):
  %nmore: bool = lt.i64 %k, %n
  br %nmore, nbody, done
nbody:
  %xkp: ptr = elem_ptr.f32 %x, %k
  %ek: f32 = load.f32 %xkp
  %pk: f32 = mul.f32 %ek, %inv
  store.f32 %xkp, %pk
  %k2: i64 = add.i64 %k, 1:i64
  br nchk(%k2)
done:
  ret"""
        brief = Brief(
            summary="Replace `%x[0 .. %n-1]` in place by the temperature-scaled softmax of its values",
            formula="`%x`[i] becomes exp(z_i - m) / sum over j of exp(z_j - m), with z_i = `%x`[i] * `%inv_t` and m = max over j of z_j",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), overwritten in place", "`%inv_t` is the inverse temperature, an `f32`"),
            steps=(
                "pass 1: start the running maximum at z_0 = `%x`[0] * `%inv_t` and scan indices 1 .. `%n`-1",
                "pass 2: overwrite `%x`[i] with exp(`%x`[i] * `%inv_t` - max) and sum those values",
                "pass 3: multiply every `%x`[i] by 1 / sum (one division, before the loop)",
            ),
            edges=("`%n` <= 0 returns without touching memory (check it before reading `%x`[0])", "`%n` = 1 stores `1.0`"),
            result="The function returns nothing: `%x` holds probabilities that sum to 1",
            isa=("every loop tests its bound before its body", "use `exp.f32` and `max.f32`; there is no helper function to call for the maximum"),
        )
        px = drv.buf(pk_f32(x))
        drv.call([px, f"{n}:i64", f"{inv_t!r}:f32"], "void")
        drv.dump(px, "f32", _softmax([v * inv_t for v in x]))
        for wide in _wides(rng, n):
            pwd = drv.buf(pk_f32(wide))
            drv.call([pwd, f"{n}:i64", f"{inv_t!r}:f32"], "void")
            drv.dump(pwd, "f32", _softmax([v * inv_t for v in wide]))
        p1 = drv.buf(pk_f32([x[0], 7.0]))
        drv.call([p1, "1:i64", f"{inv_t!r}:f32"], "void")
        drv.dump(p1, "f32", [1.0, 7.0])
        pz = drv.buf(pk_f32([3.0, 4.0]))
        drv.call([pz, "0:i64", f"{inv_t!r}:f32"], "void")
        drv.dump(pz, "f32", [3.0, 4.0])
    elif variant == "out_ret_max":
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")]
        body = """entry:
  br mchk(0:i64, -1e30:f32)
mchk(%i: i64, %m: f32):
  %more: bool = lt.i64 %i, %n
  br %more, mbody, mdone
mbody:
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %gt: bool = gt.f32 %v, %m
  %m2: f32 = select.f32 %gt, %v, %m
  %i2: i64 = add.i64 %i, 1:i64
  br mchk(%i2, %m2)
mdone:
  br echk(0:i64, 0.0:f32)
echk(%j: i64, %sum: f32):
  %emore: bool = lt.i64 %j, %n
  br %emore, ebody, edone
ebody:
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %vj, %m
  %e: f32 = exp.f32 %d
  %ojp: ptr = elem_ptr.f32 %out, %j
  store.f32 %ojp, %e
  %sum2: f32 = add.f32 %sum, %e
  %j2: i64 = add.i64 %j, 1:i64
  br echk(%j2, %sum2)
edone:
  br nchk(0:i64)
nchk(%k: i64):
  %nmore: bool = lt.i64 %k, %n
  br %nmore, nbody, fin
nbody:
  %okp: ptr = elem_ptr.f32 %out, %k
  %ek: f32 = load.f32 %okp
  %pk: f32 = div.f32 %ek, %sum
  store.f32 %okp, %pk
  %k2: i64 = add.i64 %k, 1:i64
  br nchk(%k2)
fin:
  ret %m"""
        ret = "f32"
        stub = "entry:\n  ret 0.0:f32"
        brief = Brief(
            summary="Write the stable softmax of `%x[0 .. %n-1]` into `%out` and return the largest input",
            formula="`%out`[i] = exp(`%x`[i] - m) / sum over j of exp(`%x`[j] - m), m = max over j of `%x`[j]; the return value is m",
            layout=("`%x` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes)", "`%x` and `%out` do not overlap"),
            steps=(
                "pass 1: find the maximum with a running value that starts at `-1e30:f32` (update only when an element is strictly greater)",
                "pass 2: store exp(`%x`[i] - max) into `%out`[i] and sum those values",
                "pass 3: divide every `%out`[i] by the sum",
            ),
            edges=("`%n` <= 0 writes nothing and returns `-1e30:f32` (the untouched running maximum)",),
            result="Return the maximum as `f32`",
            isa=("every loop tests its bound before the body, so an empty input needs no separate guard", "use `exp.f32`; there is no helper function to call for the maximum"),
        )
        pout = drv.zeros(n * 4)
        px = drv.ro(pk_f32(x))
        drv.call_emit([pout, px, f"{n}:i64"], "f32", max(x))
        drv.dump(pout, "f32", _softmax(x))
        for wide in _wides(rng, n):
            pw_out = drv.zeros(n * 4)
            drv.call_emit([pw_out, drv.ro(pk_f32(wide)), f"{n}:i64"], "f32", max(wide))
            drv.dump(pw_out, "f32", _softmax(wide))
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call_emit([pz, px, "0:i64"], "f32", -1e30)
        drv.dump(pz, "f32", [5.0, 6.0])
    else:
        stride = rng.choice((2, 3, 4))
        full = rand_f32(rng, n * stride, -3.0, 3.0)
        params = [("%x", "ptr"), ("%n", "i64"), ("%stride", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, setup
setup:
  %step: i64 = shl.i64 %stride, 2:i64
  br mx(0:i64, %x, -1e30:f32)
mx(%i: i64, %p: ptr, %m: f32):
  %v: f32 = load.f32 %p
  %m2: f32 = max.f32 %m, %v
  %p2: ptr = ptradd.ptr %p, %step
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, mx(%i2, %p2, %m2), ex(0:i64, %x, 0.0:f32, %m2)
ex(%j: i64, %q: ptr, %sum: f32, %mm: f32):
  %vj: f32 = load.f32 %q
  %d: f32 = sub.f32 %vj, %mm
  %e: f32 = exp.f32 %d
  store.f32 %q, %e
  %sum2: f32 = add.f32 %sum, %e
  %q2: ptr = ptradd.ptr %q, %step
  %j2: i64 = add.i64 %j, 1:i64
  %c2: bool = lt.i64 %j2, %n
  br %c2, ex(%j2, %q2, %sum2, %mm), nm(0:i64, %x, %sum2)
nm(%k: i64, %t: ptr, %tot: f32):
  %ek: f32 = load.f32 %t
  %pk: f32 = div.f32 %ek, %tot
  store.f32 %t, %pk
  %t2: ptr = ptradd.ptr %t, %step
  %k2: i64 = add.i64 %k, 1:i64
  %c3: bool = lt.i64 %k2, %n
  br %c3, nm(%k2, %t2, %tot), done
done:
  ret"""
        brief = Brief(
            summary="Apply a stable softmax in place to one strided column of an `f32` buffer",
            formula="with e_i = element `%x`[i * `%stride`]: e_i becomes exp(e_i - m) / sum over j of exp(e_j - m), m = max over j of e_j, for i < `%n`",
            layout=(
                "`%x` is an `f32` buffer; the column's element i lives at byte offset 4 * i * `%stride`",
                "elements between the column positions belong to other columns and must not change",
                "`%stride` >= 1 is given in elements, not bytes",
            ),
            steps=(
                "pass 1: find the column maximum, starting the running maximum at `-1e30:f32`",
                "pass 2: overwrite each column element with exp(element - max) and sum those values",
                "pass 3: divide each column element by the sum",
            ),
            edges=("`%n` <= 0 returns without touching memory",),
            result="The function returns nothing: the `%n` column elements sum to 1, all other elements are unchanged",
            isa=("walk the column with a pointer that advances by 4 * `%stride` bytes", "use `exp.f32` and `max.f32`"),
        )
        col = _softmax([full[i * stride] for i in range(n)])
        exp_full = list(full)
        for i in range(n):
            exp_full[i * stride] = col[i]
        px = drv.buf(pk_f32(full))
        drv.call([px, f"{n}:i64", f"{stride}:i64"], "void")
        drv.dump(px, "f32", exp_full)
        for wcol in _wides(rng, n):
            wfull = list(full)
            wexp = list(full)
            for i, p in enumerate(_softmax(wcol)):
                wfull[i * stride] = wcol[i]
                wexp[i * stride] = p
            pwd = drv.buf(pk_f32(wfull))
            drv.call([pwd, f"{n}:i64", f"{stride}:i64"], "void")
            drv.dump(pwd, "f32", wexp)
        pz = drv.buf(pk_f32([3.0, 4.0]))
        drv.call([pz, "0:i64", f"{stride}:i64"], "void")
        drv.dump(pz, "f32", [3.0, 4.0])

    aliases = {"%x": ("%x", "%logits", "%scores"), "%out": ("%out", "%probs", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv, imports=_MATH,
        acceptance=f"Native oracle on n={n} logits plus the empty and single-element cases.",
    )


# ---------------------------------------------------------------------------
# 2. norm_logsumexp (validation family)
# ---------------------------------------------------------------------------

def _lse(z: list[float]) -> float:
    m = max(z)
    return m + math.log(sum(math.exp(v - m) for v in z))


def gen_norm_logsumexp(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("plain_first", "scaled_neg1e30", "masked_bytes", "pair_out")[idx % 4]
    n = rng.choice((5, 8, 11))
    x = rand_f32(rng, n, -4.0, 4.0)
    fn_name = f"{rng.choice(('norm_logsumexp', 'norm_lse', 'vec_log_partition'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, imports=_MATH)
    ret = "f32"
    stub = "entry:\n  ret 0.0:f32"

    if variant == "plain_first":
        params = [("%x", "ptr"), ("%n", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, init
init:
  %x0: f32 = load.f32 %x
  br mchk(1:i64, %x0)
mchk(%i: i64, %m: f32):
  %more: bool = lt.i64 %i, %n
  br %more, mbody, sum(0:i64, 0.0:f32)
mbody:
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %m2: f32 = max.f32 %m, %v
  %i2: i64 = add.i64 %i, 1:i64
  br mchk(%i2, %m2)
sum(%j: i64, %s: f32):
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %vj, %m
  %e: f32 = exp.f32 %d
  %s2: f32 = add.f32 %s, %e
  %j2: i64 = add.i64 %j, 1:i64
  %c: bool = lt.i64 %j2, %n
  br %c, sum(%j2, %s2), fin(%s2)
none:
  ret -1e30:f32
fin(%tot: f32):
  %lg: f32 = log.f32 %tot
  %r: f32 = add.f32 %m, %lg
  ret %r"""
        brief = Brief(
            summary="Return the log-sum-exp of `%x[0 .. %n-1]`, computed without overflow",
            formula="result = m + log(sum over i of exp(`%x`[i] - m)), with m = max over i of `%x`[i]",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), read only",),
            steps=(
                "pass 1: start the maximum at `%x`[0] and scan indices 1 .. `%n`-1",
                "pass 2: sum exp(`%x`[i] - max) over all indices",
                "return max + log(sum)",
            ),
            edges=("`%n` <= 0 returns the sentinel `-1e30:f32`",),
            result="Return the log-sum-exp as `f32`",
            isa=("use `exp.f32`, `log.f32` and `max.f32`",),
        )
        px = drv.ro(pk_f32(x))
        drv.call_emit([px, f"{n}:i64"], "f32", _lse(x))
        for wide in _wides(rng, n):
            drv.call_emit([drv.ro(pk_f32(wide)), f"{n}:i64"], "f32", _lse(wide))
        drv.call_emit([px, "0:i64"], "f32", -1e30)
        drv.call_emit([px, "1:i64"], "f32", x[0])
    elif variant == "scaled_neg1e30":
        inv_t = rng.choice((0.5, 1.5, 2.0))
        params = [("%x", "ptr"), ("%n", "i64"), ("%inv_t", "f32")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, mx(0:i64, -1e30:f32)
mx(%i: i64, %m: f32):
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %z: f32 = mul.f32 %v, %inv_t
  %m2: f32 = max.f32 %m, %z
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, mx(%i2, %m2), sum(0:i64, 0.0:f32, %m2)
sum(%j: i64, %s: f32, %mm: f32):
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %zj: f32 = mul.f32 %vj, %inv_t
  %d: f32 = sub.f32 %zj, %mm
  %e: f32 = exp.f32 %d
  %s2: f32 = add.f32 %s, %e
  %j2: i64 = add.i64 %j, 1:i64
  %c2: bool = lt.i64 %j2, %n
  br %c2, sum(%j2, %s2, %mm), fin(%s2, %mm)
none:
  ret -1e30:f32
fin(%tot: f32, %mx_z: f32):
  %lg: f32 = log.f32 %tot
  %r: f32 = add.f32 %mx_z, %lg
  ret %r"""
        brief = Brief(
            summary="Return the log-sum-exp of the temperature-scaled values `%x[i] * %inv_t`",
            formula="result = m + log(sum over i of exp(z_i - m)), with z_i = `%x`[i] * `%inv_t` and m = max over i of z_i",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), read only", "`%inv_t` is a positive `f32`"),
            steps=(
                "pass 1: find the maximum of the scaled values, starting the running maximum at `-1e30:f32`",
                "pass 2: sum exp(z_i - max) over all indices, scaling each element again",
                "return max + log(sum)",
            ),
            edges=("`%n` <= 0 returns the sentinel `-1e30:f32`",),
            result="Return the log-sum-exp of the scaled values as `f32`",
            isa=("use `exp.f32`, `log.f32` and `max.f32`",),
        )
        px = drv.ro(pk_f32(x))
        drv.call_emit([px, f"{n}:i64", f"{inv_t!r}:f32"], "f32", _lse([v * inv_t for v in x]))
        for wide in _wides(rng, n):
            drv.call_emit([drv.ro(pk_f32(wide)), f"{n}:i64", f"{inv_t!r}:f32"], "f32", _lse([v * inv_t for v in wide]))
        drv.call_emit([px, "0:i64", f"{inv_t!r}:f32"], "f32", -1e30)
    elif variant == "masked_bytes":
        mask = [rng.randint(0, 1) for _ in range(n)]
        mask[rng.randrange(n)] = 1
        mask[rng.randrange(n)] = 0
        if not any(mask):
            mask[0] = 1
        params = [("%x", "ptr"), ("%mask", "ptr"), ("%n", "i64")]
        body = """entry:
  br mchk(0:i64, -1e30:f32, 0:i64)
mchk(%i: i64, %m: f32, %cnt: i64):
  %more: bool = lt.i64 %i, %n
  br %more, mbody, mdone
mbody:
  %mp: ptr = ptradd.ptr %mask, %i
  %mb: i64 = load8.i64 %mp
  %keep: bool = ne.i64 %mb, 0:i64
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %ve: f32 = select.f32 %keep, %v, -1e30:f32
  %m2: f32 = max.f32 %m, %ve
  %k1: i64 = zext.i64 %keep
  %cnt2: i64 = add.i64 %cnt, %k1
  %i2: i64 = add.i64 %i, 1:i64
  br mchk(%i2, %m2, %cnt2)
mdone:
  %any: bool = gt.i64 %cnt, 0:i64
  br %any, sum(0:i64, 0.0:f32), none
sum(%j: i64, %s: f32):
  %mjp: ptr = ptradd.ptr %mask, %j
  %mj: i64 = load8.i64 %mjp
  %kj: bool = ne.i64 %mj, 0:i64
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %vj, %m
  %e: f32 = exp.f32 %d
  %ee: f32 = select.f32 %kj, %e, 0.0:f32
  %s2: f32 = add.f32 %s, %ee
  %j2: i64 = add.i64 %j, 1:i64
  %c: bool = lt.i64 %j2, %n
  br %c, sum(%j2, %s2), fin(%s2)
none:
  ret -1e30:f32
fin(%tot: f32):
  %lg: f32 = log.f32 %tot
  %r: f32 = add.f32 %m, %lg
  ret %r"""
        brief = Brief(
            summary="Return the log-sum-exp over the entries of `%x` whose mask byte is non-zero",
            formula="result = m + log(sum over kept i of exp(`%x`[i] - m)), m = max over kept i of `%x`[i], kept means `%mask`[i] != 0",
            layout=(
                "`%x` is an `f32` array of `%n` elements (stride 4 bytes)",
                "`%mask` holds `%n` bytes (`load8.i64`): 0 = skip the entry, anything else = keep it",
            ),
            steps=(
                "pass 1: over all indices take the maximum of the kept values (treat a skipped entry as `-1e30:f32`) and count the kept entries",
                "pass 2: sum exp(`%x`[i] - max) over the kept entries (a skipped entry adds `0.0`)",
                "return max + log(sum)",
            ),
            edges=("`%n` <= 0 returns `-1e30:f32`", "if no entry is kept the result is `-1e30:f32`"),
            result="Return the masked log-sum-exp as `f32`",
            isa=("turn the mask test into `i64` with `zext.i64` before adding it to the count", "use `select.f32` to drop skipped entries, `exp.f32` and `log.f32`"),
        )
        px, pm = drv.ro(pk_f32(x)), drv.ro(pk_u8(mask))
        drv.call_emit([px, pm, f"{n}:i64"], "f32", _lse([v for v, k in zip(x, mask) if k]))
        # Wide logits: the largest kept value is at an odd index, a larger one is masked out.
        wide = _wide(rng, n, at=3)
        wide[2] = 400.0
        wmask = [1] * n
        wmask[2] = 0
        drv.call_emit([drv.ro(pk_f32(wide)), drv.ro(pk_u8(wmask)), f"{n}:i64"], "f32", _lse([v for v, k in zip(wide, wmask) if k]))
        # Two equal large kept logits force a nonzero log correction and
        # expose invalid running pivots even when the random mask keeps one.
        tied = drv.ro(pk_f32([160.0, 160.0]))
        both = drv.ro(pk_u8([1, 2]))
        drv.call_emit([tied, both, "2:i64"], "f32", _lse([160.0, 160.0]))
        drv.call_emit([px, pm, "0:i64"], "f32", -1e30)
        pm0 = drv.ro(pk_u8([0] * n))
        drv.call_emit([px, pm0, f"{n}:i64"], "f32", -1e30)
    else:
        y = rand_f32(rng, n, -4.0, 4.0)
        # Mixed signs catch an unshifted exp. Same-sign extremes catch the
        # plausible but unstable pivot a+b, which otherwise passes this driver.
        x[1], y[1] = 180.0, -40.0
        x[2], y[2] = -60.0, 170.0
        x[3], y[3] = 160.0, 159.0
        x[4], y[4] = -155.0, -156.0
        params = [("%out", "ptr"), ("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")]
        ret = "void"
        stub = "entry:\n  ret"
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %ap: ptr = elem_ptr.f32 %a, %i
  %av: f32 = load.f32 %ap
  %bp: ptr = elem_ptr.f32 %b, %i
  %bv: f32 = load.f32 %bp
  %m: f32 = max.f32 %av, %bv
  %da: f32 = sub.f32 %av, %m
  %db: f32 = sub.f32 %bv, %m
  %ea: f32 = exp.f32 %da
  %eb: f32 = exp.f32 %db
  %s: f32 = add.f32 %ea, %eb
  %lg: f32 = log.f32 %s
  %r: f32 = add.f32 %m, %lg
  %op: ptr = elem_ptr.f32 %out, %i
  store.f32 %op, %r
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2), done
done:
  ret"""
        brief = Brief(
            summary="Element-wise stable log-add-exp of two `f32` arrays",
            formula="`%out`[i] = m_i + log(exp(`%a`[i] - m_i) + exp(`%b`[i] - m_i)), with m_i = max(`%a`[i], `%b`[i])",
            layout=("`%a`, `%b` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes)",),
            steps=(
                "for each index take the larger of the two inputs as the pivot",
                "subtract the pivot from both inputs, exponentiate and add",
                "store pivot + log(sum)",
            ),
            edges=("`%n` <= 0 returns without writing",),
            result="The function returns nothing: `%out`[0 .. `%n`-1] is written",
            isa=("use `max.f32`, `exp.f32` and `log.f32`",),
        )
        # One spare slot holding a plain sentinel: a loop that runs one element too far writes it.
        pout = drv.buf(pk_f32([7.25] * (n + 1)))
        pa, pb = drv.ro(pk_f32(x)), drv.ro(pk_f32(y))
        drv.call([pout, pa, pb, f"{n}:i64"], "void")
        drv.dump(pout, "f32", [_lse([u, v]) for u, v in zip(x, y)] + [7.25])
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call([pz, pa, pb, "0:i64"], "void")
        drv.dump(pz, "f32", [5.0, 6.0])

    aliases = {"%x": ("%x", "%logits", "%energies"), "%out": ("%out", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv, imports=_MATH,
        acceptance=f"Native oracle on n={n} values plus the empty-input sentinel.",
    )


# ---------------------------------------------------------------------------
# 3. norm_online_wsum: single-pass online-rescaled softmax-weighted sum
# ---------------------------------------------------------------------------

def _online_ref(s: list[float], v: list[float]) -> float:
    if not s:
        return 0.0
    w = _softmax(s)
    return sum(a * b for a, b in zip(w, v))


def gen_norm_online_wsum(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("scalar_f32", "scalar_f16vals", "vec_dim", "scalar_masked")[idx % 4]
    n = rng.choice((5, 7, 10))
    s = rand_f32(rng, n, -3.0, 3.0)
    fn_name = f"{rng.choice(('norm_online_wsum', 'norm_stream_attn', 'vec_running_softavg'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, imports=_MATH)
    ret = "f32"
    stub = "entry:\n  ret 0.0:f32"
    core_steps = (
        "keep three running values: m (largest score so far, starts at `-1e30:f32`), l (sum of weights, starts at 0) and acc (weighted sum, starts at 0)",
        "for each score s: m_new = max(m, s); a = exp(m - m_new) rescales what was accumulated; w = exp(s - m_new) is the new weight",
        "update l = l * a + w and acc = acc * a + w * value, then m = m_new",
        "after the last element the result is acc / l",
    )

    if variant in ("scalar_f32", "scalar_f16vals"):
        half = variant == "scalar_f16vals"
        v = [r16(t) for t in rand_f32(rng, n, -2.0, 2.0)] if half else rand_f32(rng, n, -2.0, 2.0)
        vload = (
            "  %vo: i64 = shl.i64 %i, 1:i64\n  %vp: ptr = ptradd.ptr %v, %vo\n  %vi: f32 = load16.f32 %vp" if half else
            "  %vp: ptr = elem_ptr.f32 %v, %i\n  %vi: f32 = load.f32 %vp"
        )
        params = [("%s", "ptr"), ("%v", "ptr"), ("%n", "i64")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, loop(0:i64, -1e30:f32, 0.0:f32, 0.0:f32)
loop(%i: i64, %m: f32, %l: f32, %acc: f32):
  %sp: ptr = elem_ptr.f32 %s, %i
  %si: f32 = load.f32 %sp
  %m2: f32 = max.f32 %m, %si
  %dm: f32 = sub.f32 %m, %m2
  %a: f32 = exp.f32 %dm
  %ds: f32 = sub.f32 %si, %m2
  %w: f32 = exp.f32 %ds
  %l2: f32 = fma.f32 %l, %a, %w
{vload}
  %ra: f32 = mul.f32 %acc, %a
  %acc2: f32 = fma.f32 %w, %vi, %ra
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %m2, %l2, %acc2), fin(%l2, %acc2)
zero:
  ret 0.0:f32
fin(%lf: f32, %af: f32):
  %r: f32 = div.f32 %af, %lf
  ret %r"""
        brief = Brief(
            summary="Return the softmax-weighted average of `%v` under the scores `%s`, computed in ONE pass with online rescaling",
            formula="result = sum over i of softmax(`%s`)[i] * `%v`[i], for i < `%n`",
            layout=(
                "`%s` is an `f32` array of `%n` scores (stride 4 bytes)",
                ("`%v` holds `%n` IEEE half-floats (`load16.f32`, stride 2 bytes)" if half else "`%v` is an `f32` array of `%n` values (stride 4 bytes)"),
            ),
            steps=core_steps,
            edges=("`%n` <= 0 returns `0.0:f32`",),
            result="Return the weighted average as `f32`",
            isa=("a single loop: the maximum is not known in advance, so earlier sums are rescaled by exp(m_old - m_new)", "use `exp.f32` and `max.f32`"),
        )
        ps = drv.ro(pk_f32(s))
        pv = drv.ro(pk_f16(v) if half else pk_f32(v))
        drv.call_emit([ps, pv, f"{n}:i64"], "f32", _online_ref(s, v))
        drv.call_emit([ps, pv, "0:i64"], "f32", 0.0)
        drv.call_emit([ps, pv, "1:i64"], "f32", v[0])
    elif variant == "vec_dim":
        d = rng.choice((3, 4, 6))
        v = rand_f32(rng, n * d, -2.0, 2.0)
        params = [("%out", "ptr"), ("%s", "ptr"), ("%v", "ptr"), ("%n", "i64"), ("%d", "i64")]
        ret = "void"
        stub = "entry:\n  ret"
        body = """entry:
  %n_bad: bool = le.i64 %n, 0:i64
  %d_bad: bool = le.i64 %d, 0:i64
  %bad: bool = or.bool %n_bad, %d_bad
  br %bad, done, zfill(0:i64)
zfill(%z: i64):
  %zp: ptr = elem_ptr.f32 %out, %z
  store.f32 %zp, 0.0:f32
  %z2: i64 = add.i64 %z, 1:i64
  %zc: bool = lt.i64 %z2, %d
  br %zc, zfill(%z2), outer(0:i64, -1e30:f32, 0.0:f32)
outer(%i: i64, %m: f32, %l: f32):
  %sp: ptr = elem_ptr.f32 %s, %i
  %si: f32 = load.f32 %sp
  %m2: f32 = max.f32 %m, %si
  %dm: f32 = sub.f32 %m, %m2
  %a: f32 = exp.f32 %dm
  %ds: f32 = sub.f32 %si, %m2
  %w: f32 = exp.f32 %ds
  %l2: f32 = fma.f32 %l, %a, %w
  %ro: i64 = mul.i64 %i, %d
  %row: ptr = elem_ptr.f32 %v, %ro
  br inner(0:i64)
inner(%k: i64):
  %op: ptr = elem_ptr.f32 %out, %k
  %ov: f32 = load.f32 %op
  %vp: ptr = elem_ptr.f32 %row, %k
  %vv: f32 = load.f32 %vp
  %scaled: f32 = mul.f32 %ov, %a
  %nv: f32 = fma.f32 %w, %vv, %scaled
  store.f32 %op, %nv
  %k2: i64 = add.i64 %k, 1:i64
  %kc: bool = lt.i64 %k2, %d
  br %kc, inner(%k2), onext
onext:
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, outer(%i2, %m2, %l2), norm(0:i64, %l2)
norm(%q: i64, %lf: f32):
  %qp: ptr = elem_ptr.f32 %out, %q
  %qv: f32 = load.f32 %qp
  %qn: f32 = div.f32 %qv, %lf
  store.f32 %qp, %qn
  %q2: i64 = add.i64 %q, 1:i64
  %qc: bool = lt.i64 %q2, %d
  br %qc, norm(%q2, %lf), done
done:
  ret"""
        w = _softmax(s)
        exp_out = [sum(w[i] * v[i * d + k] for i in range(n)) for k in range(d)]
        brief = Brief(
            summary="Write the softmax-weighted average of `%n` row vectors into `%out`, visiting the rows once with online rescaling",
            formula="`%out`[k] = sum over i < `%n` of softmax(`%s`)[i] * `%v`[i * `%d` + k], for k < `%d`",
            layout=(
                "`%s` is an `f32` array of `%n` scores",
                "`%v` is a row-major `f32` matrix of `%n` rows and `%d` columns (row i starts at element i * `%d`)",
                "`%out` is an `f32` vector of `%d` elements that also serves as the running accumulator",
            ),
            steps=(
                "zero `%out`[0 .. `%d`-1]; keep m (largest score so far, starts at `-1e30:f32`) and l (sum of weights, starts at 0)",
                "for each row: m_new = max(m, s); a = exp(m - m_new); w = exp(s - m_new); l = l * a + w",
                "for every column k of that row: `%out`[k] = `%out`[k] * a + w * value",
                "after the last row divide every `%out`[k] by l",
            ),
            edges=("`%n` <= 0 or `%d` <= 0 returns without writing",),
            result="The function returns nothing: `%out` holds the weighted average vector",
            isa=("the rows are visited exactly once: no separate maximum pass", "use `exp.f32` and `max.f32`"),
        )
        pout = drv.zeros(d * 4, fill=255)
        ps, pv = drv.ro(pk_f32(s)), drv.ro(pk_f32(v))
        drv.call([pout, ps, pv, f"{n}:i64", f"{d}:i64"], "void")
        drv.dump(pout, "f32", exp_out)
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call([pz, ps, pv, "0:i64", f"{d}:i64"], "void")
        drv.call([pz, ps, pv, f"{n}:i64", "0:i64"], "void")
        drv.dump(pz, "f32", [5.0, 6.0])
    else:
        v = rand_f32(rng, n, -2.0, 2.0)
        mask = [rng.randint(0, 1) for _ in range(n)]
        mask[0] = 0
        mask[rng.randrange(1, n)] = 1
        params = [("%s", "ptr"), ("%v", "ptr"), ("%mask", "ptr"), ("%n", "i64")]
        body = """entry:
  br chk(0:i64, -1e30:f32, 0.0:f32, 0.0:f32)
chk(%i: i64, %m: f32, %l: f32, %acc: f32):
  %more: bool = lt.i64 %i, %n
  br %more, test, fin
test:
  %mp: ptr = ptradd.ptr %mask, %i
  %mb: i64 = load8.i64 %mp
  %keep: bool = ne.i64 %mb, 0:i64
  %i2: i64 = add.i64 %i, 1:i64
  br %keep, upd, chk(%i2, %m, %l, %acc)
upd:
  %sp: ptr = elem_ptr.f32 %s, %i
  %si: f32 = load.f32 %sp
  %m2: f32 = max.f32 %m, %si
  %dm: f32 = sub.f32 %m, %m2
  %a: f32 = exp.f32 %dm
  %ds: f32 = sub.f32 %si, %m2
  %w: f32 = exp.f32 %ds
  %l2: f32 = fma.f32 %l, %a, %w
  %vp: ptr = elem_ptr.f32 %v, %i
  %vi: f32 = load.f32 %vp
  %ra: f32 = mul.f32 %acc, %a
  %acc2: f32 = fma.f32 %w, %vi, %ra
  br chk(%i2, %m2, %l2, %acc2)
fin:
  %some: bool = gt.f32 %l, 0.0:f32
  br %some, div, zero
div:
  %r: f32 = div.f32 %acc, %l
  ret %r
zero:
  ret 0.0:f32"""
        ks = [a for a, k in zip(s, mask) if k]
        kv = [a for a, k in zip(v, mask) if k]
        brief = Brief(
            summary="Return the softmax-weighted average of `%v` over the unmasked positions only, in one pass with online rescaling",
            formula="result = sum over kept i of softmax(kept scores)[i] * `%v`[i], kept means `%mask`[i] != 0",
            layout=(
                "`%s` and `%v` are `f32` arrays of `%n` elements (stride 4 bytes)",
                "`%mask` holds `%n` bytes (`load8.i64`): 0 = skip the position entirely",
            ),
            steps=core_steps[:1] + ("skip a position whose mask byte is 0: branch straight to the next index with the running values unchanged",) + core_steps[1:],
            edges=("`%n` <= 0 returns `0.0:f32`", "if every position is masked (l stays 0) return `0.0:f32` instead of dividing"),
            result="Return the weighted average as `f32`",
            isa=("the loop tests its bound first, so the empty input needs no separate guard", "use `exp.f32` and `max.f32`"),
        )
        ps, pv, pm = drv.ro(pk_f32(s)), drv.ro(pk_f32(v)), drv.ro(pk_u8(mask))
        drv.call_emit([ps, pv, pm, f"{n}:i64"], "f32", _online_ref(ks, kv))
        drv.call_emit([ps, pv, pm, "0:i64"], "f32", 0.0)
        drv.call_emit([ps, pv, pm, "1:i64"], "f32", 0.0)

    aliases = {"%s": ("%s", "%scores", "%logit"), "%v": ("%v", "%vals", "%payload"), "%out": ("%out", "%ctx", "%dst")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv, imports=_MATH,
        acceptance=f"Native oracle on n={n} against a two-pass softmax reference, plus the empty case.",
    )


# ---------------------------------------------------------------------------
# 4. scan_argsel: argmax / argmin with tie rules and the -1 sentinel
# ---------------------------------------------------------------------------

def gen_scan_argsel(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("argmin_first_f32", "argmax_last_f32", "argmax_first_strided", "argmax_abs_i64", "argmin_last_i64")[idx % 5]
    n = rng.choice((6, 8, 11))
    is_max = "argmax" in variant
    last = "last" in variant
    fn_name = f"{rng.choice(('scan_argsel', 'scan_pick_index', 'vec_extreme_at'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name, mode="i64")
    tie = "highest" if last else "lowest"
    what = "largest" if is_max else "smallest"

    def pick(vals: list[float]) -> int:
        if not vals:
            return -1
        target = max(vals) if is_max else min(vals)
        hits = [i for i, v in enumerate(vals) if v == target]
        return hits[-1] if last else hits[0]

    def data(m: int, *, ints: bool = False) -> list[float]:
        vals = [float(rng.randint(-9, 9)) if ints else rng.randint(-12, 12) * 0.25 for _ in range(m)]
        target = (max(vals) + 1.0) if is_max else (min(vals) - 1.0)
        # Plant the extreme twice, both at odd indices: the tie rule decides the answer, and a
        # scan that skips elements or stops one short lands on a different index.
        vals[1] = target
        vals[m - 1 if (m - 1) % 2 else m - 2] = target
        return vals

    if variant in ("argmin_first_f32", "argmax_last_f32"):
        cmp_op = {"argmin_first_f32": "lt.f32", "argmax_last_f32": "ge.f32"}[variant]
        init = "1e30:f32" if not is_max else "-1e30:f32"
        params = [("%x", "ptr"), ("%n", "i64")]
        body = f"""entry:
  br chk(0:i64, {init}, -1:i64)
chk(%i: i64, %best: f32, %bi: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %take: bool = {cmp_op} %v, %best
  %nb: f32 = select.f32 %take, %v, %best
  %ni: i64 = select.i64 %take, %i, %bi
  %i2: i64 = add.i64 %i, 1:i64
  br chk(%i2, %nb, %ni)
done:
  ret %bi"""
        brief = Brief(
            summary=f"Return the index of the {what} element of the `f32` array `%x[0 .. %n-1]`",
            formula=f"result = the {tie} index i with `%x`[i] equal to the {'maximum' if is_max else 'minimum'} of the array",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), read only", f"all values lie strictly inside (-1e30, 1e30)"),
            steps=(
                f"start with best value `{init}` and best index -1",
                f"scan i = 0 .. `%n`-1; replace best value and best index when `{cmp_op} element, best` holds",
                "return the best index",
            ),
            edges=("`%n` <= 0 returns the sentinel `-1:i64`", f"ties: the {tie} index wins ({'a later equal element replaces the earlier one' if last else 'an equal element never replaces the current best'})"),
            result="Return the index as `i64` (an index, not the value: do not convert the `f32` best value)",
            isa=("the best value is `f32` and the best index is `i64`: carry both as separate block parameters", "the loop tests its bound before the body"),
        )
        a, b = data(n), data(n)
        drv.call_emit([drv.ro(pk_f32(a)), f"{n}:i64"], "i64", pick(a))
        pb = drv.ro(pk_f32(b))
        drv.call_emit([pb, f"{n}:i64"], "i64", pick(b))
        drv.call_emit([pb, "0:i64"], "i64", -1)
        drv.call_emit([pb, "1:i64"], "i64", 0)
    elif variant == "argmax_first_strided":
        stride = rng.choice((2, 3))
        params = [("%x", "ptr"), ("%n", "i64"), ("%stride", "i64")]
        body = """entry:
  %step: i64 = shl.i64 %stride, 2:i64
  br chk(0:i64, %x, -1e30:f32, -1:i64)
chk(%i: i64, %p: ptr, %best: f32, %bi: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %v: f32 = load.f32 %p
  %p2: ptr = ptradd.ptr %p, %step
  %i2: i64 = add.i64 %i, 1:i64
  %better: bool = gt.f32 %v, %best
  br %better, chk(%i2, %p2, %v, %i), chk(%i2, %p2, %best, %bi)
done:
  ret %bi"""
        brief = Brief(
            summary="Return the logical index of the largest element of a strided `f32` column",
            formula="result = the lowest i < `%n` whose element `%x`[i * `%stride`] equals the column maximum",
            layout=(
                "column element i lives at byte offset 4 * i * `%stride` from `%x`",
                "`%stride` >= 1 is given in elements, not bytes",
                "all values lie strictly above -1e30",
            ),
            steps=(
                "start with best value `-1e30:f32` and best index -1, and a pointer at `%x`",
                "for i = 0 .. `%n`-1 load through the pointer, then advance it by 4 * `%stride` bytes",
                "when the element is strictly greater than the best, continue the loop with the new best value and index; otherwise continue with the old ones",
            ),
            edges=("`%n` <= 0 returns the sentinel `-1:i64`", "ties: the lowest index wins (strict greater-than)"),
            result="Return the logical index i as `i64`, not the byte offset",
            isa=("update by branching to the loop header with different arguments, not with `select`",),
        )
        a, b = data(n), data(n)

        def spread(vals: list[float]) -> list[float]:
            out = []
            for v in vals:
                out += [v] + [99.0] * (stride - 1)
            return out

        drv.call_emit([drv.ro(pk_f32(spread(a))), f"{n}:i64", f"{stride}:i64"], "i64", pick(a))
        pb = drv.ro(pk_f32(spread(b)))
        drv.call_emit([pb, f"{n}:i64", f"{stride}:i64"], "i64", pick(b))
        drv.call_emit([pb, "0:i64", f"{stride}:i64"], "i64", -1)
    else:
        absmode = variant == "argmax_abs_i64"
        params = [("%x", "ptr"), ("%n", "i64")]
        if absmode:
            body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, none, init
init:
  %x0: i64 = load.i64 %x
  %a0: i64 = abs.i64 %x0
  br chk(1:i64, %a0, 0:i64)
chk(%i: i64, %best: i64, %bi: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %xp: ptr = elem_ptr.i64 %x, %i
  %v: i64 = load.i64 %xp
  %av: i64 = abs.i64 %v
  %take: bool = gt.i64 %av, %best
  %nb: i64 = select.i64 %take, %av, %best
  %ni: i64 = select.i64 %take, %i, %bi
  %i2: i64 = add.i64 %i, 1:i64
  br chk(%i2, %nb, %ni)
none:
  ret -1:i64
done:
  ret %bi"""
            brief = Brief(
                summary="Return the index of the element with the largest absolute value in the `i64` array `%x[0 .. %n-1]`",
                formula="result = the lowest index i with |`%x`[i]| equal to the maximum of |`%x`[j]| over j < `%n`",
                layout=("`%x` is an `i64` array of `%n` elements (stride 8 bytes), read only",),
                steps=(
                    "start with best = |`%x`[0]| and best index 0",
                    "scan i = 1 .. `%n`-1; replace both when |element| is strictly greater than best",
                    "return the best index",
                ),
                edges=("`%n` <= 0 returns the sentinel `-1:i64`", "ties: the lowest index wins"),
                result="Return the index as `i64`",
                isa=("take the absolute value with `abs.i64`",),
            )

            def pick_abs(vals: list[float]) -> int:
                if not vals:
                    return -1
                mx = max(abs(v) for v in vals)
                return [i for i, v in enumerate(vals) if abs(v) == mx][0]

            a = [float(rng.randint(-9, 9)) for _ in range(n)]
            mx = max(abs(v) for v in a) + 1.0
            a[2] = -mx
            a[n - 1 if (n - 1) % 2 else n - 2] = mx
            ia = [int(v) for v in a]
            pa = drv.ro(pk_i64(ia))
            drv.call_emit([pa, f"{n}:i64"], "i64", pick_abs(a))
            drv.call_emit([pa, "0:i64"], "i64", -1)
            drv.call_emit([pa, "1:i64"], "i64", 0)
            drv.call_emit([pa, f"{n - 2}:i64"], "i64", pick_abs(a[: n - 2]))
        else:
            body = """entry:
  br chk(0:i64, 4611686018427387904:i64, -1:i64)
chk(%i: i64, %best: i64, %bi: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, done
body:
  %xp: ptr = elem_ptr.i64 %x, %i
  %v: i64 = load.i64 %xp
  %i2: i64 = add.i64 %i, 1:i64
  %take: bool = le.i64 %v, %best
  br %take, chk(%i2, %v, %i), chk(%i2, %best, %bi)
done:
  ret %bi"""
            brief = Brief(
                summary="Return the index of the smallest element of the `i64` array `%x[0 .. %n-1]`, preferring the last one on ties",
                formula="result = the highest index i with `%x`[i] equal to the minimum of the array",
                layout=("`%x` is an `i64` array of `%n` elements (stride 8 bytes), read only", "all values are below 2^62"),
                steps=(
                    "start with best value `4611686018427387904:i64` (2^62) and best index -1",
                    "scan i = 0 .. `%n`-1; when the element is less than or equal to the best, continue with it as the new best",
                    "return the best index",
                ),
                edges=("`%n` <= 0 returns the sentinel `-1:i64`", "ties: the highest index wins (less-than-or-equal update)"),
                result="Return the index as `i64`",
                isa=("update by branching to the loop header with different arguments, not with `select`",),
            )
            a, b = data(n, ints=True), data(n, ints=True)
            drv.call_emit([drv.ro(pk_i64([int(v) for v in a])), f"{n}:i64"], "i64", pick(a))
            pb = drv.ro(pk_i64([int(v) for v in b]))
            drv.call_emit([pb, f"{n}:i64"], "i64", pick(b))
            drv.call_emit([pb, "0:i64"], "i64", -1)

    aliases = {"%x": ("%x", "%vals", "%col")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret="i64",
        brief=brief2, body=body2, stub="entry:\n  ret 0:i64", driver=drv,
        acceptance=f"Exact integer oracle with planted ties on n={n}, plus the empty sentinel.",
    )


# ---------------------------------------------------------------------------
# 5. scan_top2 (validation family)
# ---------------------------------------------------------------------------

def gen_scan_top2(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("idx_pair_f32", "second_val_f32", "idx_pair_i64", "gap_f32")[idx % 4]
    n = rng.choice((6, 8, 10))
    fn_name = f"{rng.choice(('scan_top2', 'scan_best_pair', 'vec_two_largest'))}_{variant}_{idx}"

    def top2(vals: list[float]) -> tuple[float, int, float, int]:
        b1, i1, b2, i2 = -1e30, -1, -1e30, -1
        for i, v in enumerate(vals):
            if v > b1:
                b2, i2, b1, i1 = b1, i1, v, i
            elif v > b2:
                b2, i2 = v, i
        return b1, i1, b2, i2

    vals = [rng.randint(-20, 20) * 0.25 for _ in range(n)]
    # Three copies of the top value at odd indices: the first is the best, the second the
    # runner-up, and the third must NOT replace the runner-up (strict comparison).
    top = max(vals) + 0.25
    vals[1] = vals[3] = vals[5] = top
    rule = (
        "an element strictly greater than the best becomes the best and the old best becomes the runner-up",
        "otherwise an element strictly greater than the runner-up becomes the runner-up",
    )

    if variant in ("idx_pair_f32", "idx_pair_i64"):
        ints = variant == "idx_pair_i64"
        ty = "i64" if ints else "f32"
        init = "-4611686018427387904:i64" if ints else "-1e30:f32"
        drv = Driver(fn_name, fn_name, mode="i64")
        params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")]
        body = f"""entry:
  br chk(0:i64, {init}, -1:i64, {init}, -1:i64)
chk(%i: i64, %b1: {ty}, %i1: i64, %b2: {ty}, %i2: i64):
  %more: bool = lt.i64 %i, %n
  br %more, body, fin
body:
  %xp: ptr = elem_ptr.{ty} %x, %i
  %v: {ty} = load.{ty} %xp
  %g1: bool = gt.{ty} %v, %b1
  %g2: bool = gt.{ty} %v, %b2
  %sv: {ty} = select.{ty} %g2, %v, %b2
  %nb2: {ty} = select.{ty} %g1, %b1, %sv
  %si: i64 = select.i64 %g2, %i, %i2
  %ni2: i64 = select.i64 %g1, %i1, %si
  %nb1: {ty} = select.{ty} %g1, %v, %b1
  %ni1: i64 = select.i64 %g1, %i, %i1
  %in: i64 = add.i64 %i, 1:i64
  br chk(%in, %nb1, %ni1, %nb2, %ni2)
fin:
  store.i64 %out, %i1
  %o1: ptr = ptradd.ptr %out, 8:i64
  store.i64 %o1, %i2
  %cnt: i64 = clamp.i64 %n, 0:i64, 2:i64
  ret %cnt"""
        brief = Brief(
            summary=f"Find the indices of the two largest elements of the `{ty}` array `%x[0 .. %n-1]`",
            formula="`%out`[0] = index of the largest element, `%out`[1] = index of the second largest; the return value is min(max(`%n`, 0), 2)",
            layout=(
                f"`%x` is a `{ty}` array of `%n` elements (stride {8 if ints else 4} bytes), read only",
                "`%out` is an `i64` array of 2 elements (stride 8 bytes)",
            ),
            steps=(
                f"start with best and runner-up values `{init}` and both indices -1",
                "scan i = 0 .. `%n`-1: " + rule[0],
                rule[1],
                "store the two indices and return how many of them are valid",
            ),
            edges=(
                "`%n` <= 0 stores -1 in both slots and returns 0",
                "`%n` = 1 stores index 0 and -1 and returns 1",
                "ties: the lowest index is the best; an equal later element becomes the runner-up",
            ),
            result="Return the number of valid indices (0, 1 or 2) as `i64`",
            isa=("branchless update with `select`: compute both comparisons first, then the new runner-up, then the new best", "`clamp.i64` gives the count"),
        )
        pout = drv.zeros(16, fill=7)
        raw = pk_i64([int(v * 4) for v in vals]) if ints else pk_f32(vals)
        cmpv = [float(int(v * 4)) for v in vals] if ints else vals
        _, i1, _, i2 = top2(cmpv)
        px = drv.ro(raw)
        drv.call_emit([pout, px, f"{n}:i64"], "i64", 2)
        drv.dump(pout, "i64", [i1, i2])
        drv.call_emit([pout, px, "1:i64"], "i64", 1)
        drv.dump(pout, "i64", [0, -1])
        drv.call_emit([pout, px, "0:i64"], "i64", 0)
        drv.dump(pout, "i64", [-1, -1])
        ret, stub = "i64", "entry:\n  ret 0:i64"
    else:
        gap = variant == "gap_f32"
        drv = Driver(fn_name, fn_name, mode="f32")
        params = [("%x", "ptr"), ("%n", "i64")]
        tail = (
            "fin:\n  %two: bool = ge.i64 %n, 2:i64\n  br %two, both, lone\nboth:\n  %g: f32 = sub.f32 %b1, %b2\n  ret %g\nlone:\n  ret 0.0:f32"
            if gap else "fin:\n  ret %b2"
        )
        body = f"""entry:
  br chk(0:i64, -1e30:f32, -1e30:f32)
chk(%i: i64, %b1: f32, %b2: f32):
  %more: bool = lt.i64 %i, %n
  br %more, body, fin
body:
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %in: i64 = add.i64 %i, 1:i64
  %g1: bool = gt.f32 %v, %b1
  br %g1, chk(%in, %v, %b1), second
second:
  %g2: bool = gt.f32 %v, %b2
  br %g2, chk(%in, %b1, %v), chk(%in, %b1, %b2)
{tail}"""
        b1, _, b2, _ = top2(vals)
        brief = Brief(
            summary=("Return the gap between the largest and the second largest element of `%x[0 .. %n-1]`" if gap else
                     "Return the second largest element of the `f32` array `%x[0 .. %n-1]`"),
            formula=("result = best - runner_up" if gap else "result = runner_up") + ", where best and runner_up are the two largest elements counted with multiplicity",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), read only", "all values lie strictly above -1e30"),
            steps=(
                "start with best and runner-up both at `-1e30:f32`",
                "scan i = 0 .. `%n`-1: " + rule[0],
                rule[1],
                ("return best - runner-up" if gap else "return the runner-up"),
            ),
            edges=(
                ("fewer than two elements (`%n` < 2) returns `0.0:f32`" if gap else "fewer than two elements (`%n` < 2) returns the sentinel `-1e30:f32`"),
                "a duplicate of the largest value counts as the runner-up" + (", so the gap is then 0" if gap else ""),
            ),
            result="Return the value as `f32`",
            isa=("update by branching: two compare-and-branch steps that jump back to the loop header with different arguments",),
        )
        px = drv.ro(pk_f32(vals))
        drv.call_emit([px, f"{n}:i64"], "f32", (b1 - b2) if gap else b2)
        distinct = sorted(set(vals), reverse=True)
        v2 = [distinct[0], distinct[-1], distinct[min(1, len(distinct) - 1)], distinct[-1]]
        c1, _, c2, _ = top2(v2)
        drv.call_emit([drv.ro(pk_f32(v2)), "4:i64"], "f32", (c1 - c2) if gap else c2)
        d1, _, d2, _ = top2(v2[:2])
        drv.call_emit([drv.ro(pk_f32(v2)), "2:i64"], "f32", (d1 - d2) if gap else d2)
        drv.call_emit([px, "1:i64"], "f32", 0.0 if gap else -1e30)
        drv.call_emit([px, "0:i64"], "f32", 0.0 if gap else -1e30)
        ret, stub = "f32", ("entry:\n  ret 1.0:f32" if gap else "entry:\n  ret 0.0:f32")

    aliases = {"%x": ("%x", "%vals", "%scores"), "%out": ("%out", "%pair", "%idx_out")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Native oracle on n={n} with a planted duplicate of the maximum, plus n=1 and n=0.",
    )


# ---------------------------------------------------------------------------
# 6. norm_layer_var: variance and LayerNorm
# ---------------------------------------------------------------------------

def gen_norm_layer_var(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("variance_ret", "layernorm_gb", "standardize_inplace", "var_strided_onepass")[idx % 4]
    n = rng.choice((6, 8, 12))
    x = rand_f32(rng, n, -2.5, 2.5)
    # Larger than a production epsilon on purpose: the oracle has to see whether it was added.
    eps = rng.choice((0.02, 0.05, 0.1))
    fn_name = f"{rng.choice(('norm_layer', 'norm_moments', 'vec_center_scale'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    sum_loop = """sum(%i: i64, %s: f32):
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %s2: f32 = add.f32 %s, %v
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, sum(%i2, %s2), mean(%s2)
mean(%tot: f32):
  %nf: f32 = sitofp.f32 %n
  %mu: f32 = div.f32 %tot, %nf
  br sq(0:i64, 0.0:f32)
sq(%j: i64, %q: f32):
  %xjp: ptr = elem_ptr.f32 %x, %j
  %vj: f32 = load.f32 %xjp
  %d: f32 = sub.f32 %vj, %mu
  %q2: f32 = fma.f32 %d, %d, %q
  %j2: i64 = add.i64 %j, 1:i64
  %c2: bool = lt.i64 %j2, %n
  br %c2, sq(%j2, %q2), var(%q2)
var(%qs: f32):
  %vr: f32 = div.f32 %qs, %nf"""
    two_pass = (
        "pass 1: sum the elements and divide by `%n` (converted with `sitofp.f32`) to get the mean",
        "pass 2: sum the squared deviations (element - mean)^2 and divide by `%n` to get the population variance",
    )

    if variant == "variance_ret":
        params = [("%x", "ptr"), ("%n", "i64")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, sum(0:i64, 0.0:f32)
{sum_loop}
  ret %vr
zero:
  ret 0.0:f32"""
        brief = Brief(
            summary="Return the population variance of the `f32` array `%x[0 .. %n-1]`",
            formula="result = (1 / `%n`) * sum over i of (`%x`[i] - mean)^2, with mean = (1 / `%n`) * sum over i of `%x`[i]",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), read only",),
            steps=two_pass + ("return the variance",),
            edges=("`%n` <= 0 returns `0.0:f32`",),
            result="Return the variance as `f32`",
            isa=("`%n` is `i64`: convert it with `sitofp.f32` before dividing an `f32` by it",),
        )
        px = drv.ro(pk_f32(x))
        drv.call_emit([px, f"{n}:i64"], "f32", var)
        drv.call_emit([px, "0:i64"], "f32", 0.0)
        m3 = sum(x[:3]) / 3
        drv.call_emit([px, "3:i64"], "f32", sum((v - m3) ** 2 for v in x[:3]) / 3)
        ret, stub = "f32", "entry:\n  ret 1.0:f32"
    elif variant == "layernorm_gb":
        g = rand_f32(rng, n, 0.5, 1.5)
        b = rand_f32(rng, n, -0.5, 0.5)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%g", "ptr"), ("%b", "ptr"), ("%n", "i64"), ("%eps", "f32")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, sum(0:i64, 0.0:f32)
{sum_loop}
  %ve: f32 = add.f32 %vr, %eps
  %inv: f32 = rsqrt.f32 %ve
  br wr(0:i64)
wr(%k: i64):
  %xkp: ptr = elem_ptr.f32 %x, %k
  %vk: f32 = load.f32 %xkp
  %ck: f32 = sub.f32 %vk, %mu
  %zk: f32 = mul.f32 %ck, %inv
  %gp: ptr = elem_ptr.f32 %g, %k
  %gv: f32 = load.f32 %gp
  %bp: ptr = elem_ptr.f32 %b, %k
  %bv: f32 = load.f32 %bp
  %yk: f32 = fma.f32 %zk, %gv, %bv
  %op: ptr = elem_ptr.f32 %out, %k
  store.f32 %op, %yk
  %k2: i64 = add.i64 %k, 1:i64
  %c3: bool = lt.i64 %k2, %n
  br %c3, wr(%k2), done
done:
  ret"""
        inv = 1.0 / math.sqrt(var + eps)
        brief = Brief(
            summary="LayerNorm: normalise `%x[0 .. %n-1]` to zero mean and unit variance, then apply a per-element gain and bias",
            formula="`%out`[i] = (`%x`[i] - mean) * rsqrt(var + `%eps`) * `%g`[i] + `%b`[i], with the population mean and variance of `%x`",
            layout=("`%x`, `%g`, `%b` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes)", "`%eps` is a small positive `f32`"),
            steps=two_pass + (
                "compute inv = `rsqrt.f32`(variance + `%eps`) once",
                "pass 3: store `fma.f32 (x - mean) * inv, gain, bias` for every element",
            ),
            edges=("`%n` <= 0 returns without writing",),
            result="The function returns nothing: `%out`[0 .. `%n`-1] is written",
            isa=("`%n` is `i64`: convert it with `sitofp.f32` before dividing", "three loops with block parameters"),
        )
        pout = drv.zeros(n * 4)
        px, pg, pb = drv.ro(pk_f32(x)), drv.ro(pk_f32(g)), drv.ro(pk_f32(b))
        drv.call([pout, px, pg, pb, f"{n}:i64", f"{eps!r}:f32"], "void")
        drv.dump(pout, "f32", [(x[i] - mean) * inv * g[i] + b[i] for i in range(n)])
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call([pz, px, pg, pb, "0:i64", f"{eps!r}:f32"], "void")
        drv.dump(pz, "f32", [5.0, 6.0])
        ret, stub = "void", "entry:\n  ret"
    elif variant == "standardize_inplace":
        params = [("%x", "ptr"), ("%n", "i64"), ("%eps", "f32")]
        body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, sum(0:i64, 0.0:f32)
{sum_loop}
  %ve: f32 = add.f32 %vr, %eps
  %sd: f32 = sqrt.f32 %ve
  br wr(0:i64)
wr(%k: i64):
  %xkp: ptr = elem_ptr.f32 %x, %k
  %vk: f32 = load.f32 %xkp
  %ck: f32 = sub.f32 %vk, %mu
  %zk: f32 = div.f32 %ck, %sd
  store.f32 %xkp, %zk
  %k2: i64 = add.i64 %k, 1:i64
  %c3: bool = lt.i64 %k2, %n
  br %c3, wr(%k2), fin
fin:
  ret %sd
zero:
  ret 0.0:f32"""
        sd = math.sqrt(var + eps)
        brief = Brief(
            summary="Standardise `%x[0 .. %n-1]` in place and return the standard deviation that was used",
            formula="sd = sqrt(var + `%eps`); `%x`[i] becomes (`%x`[i] - mean) / sd, with the population mean and variance of the original values",
            layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), overwritten in place", "`%eps` is a small positive `f32`"),
            steps=two_pass + ("compute sd = `sqrt.f32`(variance + `%eps`)", "pass 3: overwrite every element with (element - mean) / sd"),
            edges=("`%n` <= 0 leaves memory untouched and returns `0.0:f32`",),
            result="Return sd as `f32`",
            isa=("`%n` is `i64`: convert it with `sitofp.f32` before dividing",),
        )
        px = drv.buf(pk_f32(x))
        drv.call_emit([px, f"{n}:i64", f"{eps!r}:f32"], "f32", sd)
        drv.dump(px, "f32", [(v - mean) / sd for v in x])
        pz = drv.buf(pk_f32([3.0, 4.0]))
        drv.call_emit([pz, "0:i64", f"{eps!r}:f32"], "f32", 0.0)
        drv.dump(pz, "f32", [3.0, 4.0])
        ret, stub = "f32", "entry:\n  ret 0.0:f32"
    else:
        stride = rng.choice((2, 3))
        full = rand_f32(rng, n * stride, -2.5, 2.5)
        col = [full[i * stride] for i in range(n)]
        cm = sum(col) / n
        cvar = sum(v * v for v in col) / n - cm * cm
        params = [("%x", "ptr"), ("%n", "i64"), ("%stride", "i64")]
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
setup:
  %step: i64 = shl.i64 %stride, 2:i64
  br loop(0:i64, %x, 0.0:f32, 0.0:f32)
loop(%i: i64, %p: ptr, %s1: f32, %s2: f32):
  %v: f32 = load.f32 %p
  %a1: f32 = add.f32 %s1, %v
  %a2: f32 = fma.f32 %v, %v, %s2
  %p2: ptr = ptradd.ptr %p, %step
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, loop(%i2, %p2, %a1, %a2), fin(%a1, %a2)
fin(%t1: f32, %t2: f32):
  %nf: f32 = sitofp.f32 %n
  %mu: f32 = div.f32 %t1, %nf
  %ex2: f32 = div.f32 %t2, %nf
  %mu2: f32 = mul.f32 %mu, %mu
  %vr: f32 = sub.f32 %ex2, %mu2
  ret %vr
zero:
  ret 0.0:f32"""
        brief = Brief(
            summary="Return the population variance of one strided column of an `f32` buffer, in a single pass",
            formula="result = E[e^2] - (E[e])^2 over the `%n` column elements e_i = `%x`[i * `%stride`], with E[.] the average over i",
            layout=("column element i lives at byte offset 4 * i * `%stride` from `%x`", "`%stride` >= 1 is given in elements, not bytes"),
            steps=(
                "one loop accumulates the sum of the elements and the sum of their squares (`fma.f32 v, v, acc`)",
                "divide both sums by `%n` (converted with `sitofp.f32`)",
                "return mean_of_squares - mean * mean",
            ),
            edges=("`%n` <= 0 returns `0.0:f32`",),
            result="Return the variance as `f32`",
            isa=("walk the column with a pointer that advances by 4 * `%stride` bytes", "one loop only, carrying two `f32` accumulators"),
        )
        px = drv.ro(pk_f32(full))
        drv.call_emit([px, f"{n}:i64", f"{stride}:i64"], "f32", cvar)
        drv.call_emit([px, "0:i64", f"{stride}:i64"], "f32", 0.0)
        ret, stub = "f32", "entry:\n  ret 1.0:f32"

    aliases = {"%x": ("%x", "%acts", "%h"), "%out": ("%out", "%dst"), "%g": ("%g", "%gamma"), "%b": ("%b", "%beta")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Native oracle on n={n} against a double-precision reference, plus the empty case.",
    )


# ---------------------------------------------------------------------------
# 7. norm_rms_gain: RMSNorm variants
# ---------------------------------------------------------------------------

def gen_norm_rms_gain(fam: FamilyDef, rng: random.Random, idx: int, phrasing: str) -> KernelProblemSpecV71:
    variant = ("gain_f16", "inplace_ret_inv", "grouped", "clip_scale")[idx % 4]
    # Larger than a production epsilon on purpose: the oracle has to see whether it was added.
    eps = rng.choice((0.02, 0.05, 0.1))
    fn_name = f"{rng.choice(('norm_rms', 'norm_rootmeansq', 'vec_rms_scale'))}_{variant}_{idx}"
    drv = Driver(fn_name, fn_name)

    if variant == "grouped":
        groups, gs = rng.choice((2, 3)), rng.choice((4, 6))
        x = rand_f32(rng, groups * gs, -2.5, 2.5)
        params = [("%out", "ptr"), ("%x", "ptr"), ("%groups", "i64"), ("%gs", "i64"), ("%eps", "f32")]
        body = """entry:
  %g_bad: bool = le.i64 %groups, 0:i64
  %s_bad: bool = le.i64 %gs, 0:i64
  %bad: bool = or.bool %g_bad, %s_bad
  br %bad, done, setup
setup:
  %gsf: f32 = sitofp.f32 %gs
  br gloop(0:i64)
gloop(%g: i64):
  %go: i64 = mul.i64 %g, %gs
  %gx: ptr = elem_ptr.f32 %x, %go
  %gout: ptr = elem_ptr.f32 %out, %go
  br sq(0:i64, 0.0:f32)
sq(%i: i64, %ss: f32):
  %xp: ptr = elem_ptr.f32 %gx, %i
  %v: f32 = load.f32 %xp
  %ss2: f32 = fma.f32 %v, %v, %ss
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %gs
  br %c, sq(%i2, %ss2), scale(%ss2)
scale(%tot: f32):
  %ms: f32 = div.f32 %tot, %gsf
  %me: f32 = add.f32 %ms, %eps
  %inv: f32 = rsqrt.f32 %me
  br wr(0:i64)
wr(%k: i64):
  %xkp: ptr = elem_ptr.f32 %gx, %k
  %vk: f32 = load.f32 %xkp
  %yk: f32 = mul.f32 %vk, %inv
  %op: ptr = elem_ptr.f32 %gout, %k
  store.f32 %op, %yk
  %k2: i64 = add.i64 %k, 1:i64
  %c2: bool = lt.i64 %k2, %gs
  br %c2, wr(%k2), gnext
gnext:
  %g2: i64 = add.i64 %g, 1:i64
  %gc: bool = lt.i64 %g2, %groups
  br %gc, gloop(%g2), done
done:
  ret"""
        exp: list[float] = []
        for gi in range(groups):
            seg = x[gi * gs:(gi + 1) * gs]
            inv = 1.0 / math.sqrt(sum(v * v for v in seg) / gs + eps)
            exp += [v * inv for v in seg]
        brief = Brief(
            summary="Grouped RMS normalisation: split `%x` into `%groups` consecutive groups of `%gs` elements and normalise each group by its own root mean square",
            formula="for group g and k < `%gs`: `%out`[g * `%gs` + k] = `%x`[g * `%gs` + k] * rsqrt(mean of squares of group g + `%eps`)",
            layout=("`%x` and `%out` are `f32` arrays of `%groups` * `%gs` elements (stride 4 bytes)", "`%eps` is a small positive `f32`"),
            steps=(
                "for each group point at its first input and output element",
                "sum the squares of the group's `%gs` elements and divide by `%gs` (converted with `sitofp.f32`)",
                "compute inv = `rsqrt.f32`(mean square + `%eps`)",
                "write every element of the group multiplied by inv",
            ),
            edges=("`%groups` <= 0 or `%gs` <= 0 returns without writing",),
            result="The function returns nothing: `%out` is written group by group",
            isa=("nested loops: one group loop containing a sum-of-squares loop and a write loop",),
        )
        pout = drv.zeros(groups * gs * 4)
        px = drv.ro(pk_f32(x))
        drv.call([pout, px, f"{groups}:i64", f"{gs}:i64", f"{eps!r}:f32"], "void")
        drv.dump(pout, "f32", exp)
        pz = drv.buf(pk_f32([5.0, 6.0]))
        drv.call([pz, px, "0:i64", f"{gs}:i64", f"{eps!r}:f32"], "void")
        drv.call([pz, px, f"{groups}:i64", "0:i64", f"{eps!r}:f32"], "void")
        drv.dump(pz, "f32", [5.0, 6.0])
        ret, stub, n = "void", "entry:\n  ret", groups * gs
    else:
        n = rng.choice((6, 8, 12))
        x = rand_f32(rng, n, -2.5, 2.5)
        ms = sum(v * v for v in x) / n
        inv = 1.0 / math.sqrt(ms + eps)
        sq = """sq(%i: i64, %ss: f32):
  %xp: ptr = elem_ptr.f32 %x, %i
  %v: f32 = load.f32 %xp
  %ss2: f32 = fma.f32 %v, %v, %ss
  %i2: i64 = add.i64 %i, 1:i64
  %c: bool = lt.i64 %i2, %n
  br %c, sq(%i2, %ss2), scale(%ss2)
scale(%tot: f32):
  %nf: f32 = sitofp.f32 %n
  %ms: f32 = div.f32 %tot, %nf
  %me: f32 = add.f32 %ms, %eps
  %inv: f32 = rsqrt.f32 %me"""
        base_steps = (
            "pass 1: sum the squares of the elements (`fma.f32 v, v, acc`)",
            "divide by `%n` (converted with `sitofp.f32`), add `%eps` and take `rsqrt.f32`: that is the scale",
        )
        if variant == "gain_f16":
            g = [r16(v) for v in rand_f32(rng, n, 0.5, 1.5)]
            params = [("%out", "ptr"), ("%x", "ptr"), ("%g16", "ptr"), ("%n", "i64"), ("%eps", "f32")]
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, sq(0:i64, 0.0:f32)
{sq}
  br wr(0:i64)
wr(%k: i64):
  %xkp: ptr = elem_ptr.f32 %x, %k
  %vk: f32 = load.f32 %xkp
  %go: i64 = shl.i64 %k, 1:i64
  %gp: ptr = ptradd.ptr %g16, %go
  %gv: f32 = load16.f32 %gp
  %sk: f32 = mul.f32 %vk, %inv
  %yk: f32 = mul.f32 %sk, %gv
  %op: ptr = elem_ptr.f32 %out, %k
  store.f32 %op, %yk
  %k2: i64 = add.i64 %k, 1:i64
  %c2: bool = lt.i64 %k2, %n
  br %c2, wr(%k2), done
done:
  ret"""
            brief = Brief(
                summary="RMSNorm with a half-float gain: scale `%x` by the inverse root mean square and by a per-element gain stored as IEEE half-floats",
                formula="`%out`[i] = `%x`[i] * rsqrt(mean of squares of `%x` + `%eps`) * gain[i]",
                layout=(
                    "`%x` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes)",
                    "`%g16` holds `%n` IEEE half-floats (stride 2 bytes), read with `load16.f32`",
                    "`%eps` is a small positive `f32`",
                ),
                steps=base_steps + ("pass 2: store element * scale * gain for every index",),
                edges=("`%n` <= 0 returns without writing",),
                result="The function returns nothing: `%out`[0 .. `%n`-1] is written",
                isa=("there is no `f16` type: the gain is an `f32` produced by `load16.f32`",),
            )
            pout = drv.zeros(n * 4)
            px, pg = drv.ro(pk_f32(x)), drv.ro(pk_f16(g))
            drv.call([pout, px, pg, f"{n}:i64", f"{eps!r}:f32"], "void")
            drv.dump(pout, "f32", [x[i] * inv * g[i] for i in range(n)])
            pz = drv.buf(pk_f32([5.0, 6.0]))
            drv.call([pz, px, pg, "0:i64", f"{eps!r}:f32"], "void")
            drv.dump(pz, "f32", [5.0, 6.0])
            ret, stub = "void", "entry:\n  ret"
        elif variant == "inplace_ret_inv":
            params = [("%x", "ptr"), ("%n", "i64"), ("%eps", "f32")]
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, sq(0:i64, 0.0:f32)
{sq}
  br wr(0:i64, %x)
wr(%k: i64, %p: ptr):
  %vk: f32 = load.f32 %p
  %yk: f32 = mul.f32 %vk, %inv
  store.f32 %p, %yk
  %p2: ptr = ptradd.ptr %p, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  %c2: bool = lt.i64 %k2, %n
  br %c2, wr(%k2, %p2), fin
fin:
  ret %inv
zero:
  ret 0.0:f32"""
            brief = Brief(
                summary="RMS-normalise `%x[0 .. %n-1]` in place and return the scale factor that was applied",
                formula="scale = rsqrt(mean of squares of `%x` + `%eps`); `%x`[i] becomes `%x`[i] * scale; the return value is scale",
                layout=("`%x` is an `f32` array of `%n` elements (stride 4 bytes), overwritten in place", "`%eps` is a small positive `f32`"),
                steps=base_steps + ("pass 2: overwrite every element with element * scale, walking a pointer in steps of 4 bytes",),
                edges=("`%n` <= 0 leaves memory untouched and returns `0.0:f32`",),
                result="Return the scale as `f32`",
                isa=("`%n` is `i64`: convert it with `sitofp.f32` before dividing",),
            )
            px = drv.buf(pk_f32(x))
            drv.call_emit([px, f"{n}:i64", f"{eps!r}:f32"], "f32", inv)
            drv.dump(px, "f32", [v * inv for v in x])
            pz = drv.buf(pk_f32([3.0, 4.0]))
            drv.call_emit([pz, "0:i64", f"{eps!r}:f32"], "f32", 0.0)
            drv.dump(pz, "f32", [3.0, 4.0])
            ret, stub = "f32", "entry:\n  ret 0.0:f32"
        else:
            cap = r32(round(inv * rng.choice((0.6, 1.4)), 3))
            used = min(inv, cap)
            params = [("%out", "ptr"), ("%x", "ptr"), ("%n", "i64"), ("%eps", "f32"), ("%cap", "f32")]
            body = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, sq(0:i64, 0.0:f32)
{sq}
  %use: f32 = min.f32 %inv, %cap
  br wr(0:i64)
wr(%k: i64):
  %xkp: ptr = elem_ptr.f32 %x, %k
  %vk: f32 = load.f32 %xkp
  %yk: f32 = mul.f32 %vk, %use
  %op: ptr = elem_ptr.f32 %out, %k
  store.f32 %op, %yk
  %k2: i64 = add.i64 %k, 1:i64
  %c2: bool = lt.i64 %k2, %n
  br %c2, wr(%k2), fin
fin:
  ret %use
zero:
  ret 0.0:f32"""
            brief = Brief(
                summary="RMS normalisation with a capped scale: never amplify by more than `%cap`",
                formula="scale = min(rsqrt(mean of squares of `%x` + `%eps`), `%cap`); `%out`[i] = `%x`[i] * scale; the return value is scale",
                layout=("`%x` and `%out` are `f32` arrays of `%n` elements (stride 4 bytes)", "`%eps` and `%cap` are positive `f32` values"),
                steps=base_steps + ("limit the scale with `min.f32 scale, %cap`", "pass 2: store element * limited scale for every index"),
                edges=("`%n` <= 0 writes nothing and returns `0.0:f32`",),
                result="Return the scale that was applied as `f32`",
                isa=("`%n` is `i64`: convert it with `sitofp.f32` before dividing",),
            )
            pout = drv.zeros(n * 4)
            px = drv.ro(pk_f32(x))
            drv.call_emit([pout, px, f"{n}:i64", f"{eps!r}:f32", f"{cap!r}:f32"], "f32", used)
            drv.dump(pout, "f32", [v * used for v in x])
            pz = drv.buf(pk_f32([5.0, 6.0]))
            drv.call_emit([pz, px, "0:i64", f"{eps!r}:f32", f"{cap!r}:f32"], "f32", 0.0)
            drv.dump(pz, "f32", [5.0, 6.0])
            ret, stub = "f32", "entry:\n  ret 0.0:f32"

    aliases = {"%x": ("%x", "%acts", "%h"), "%out": ("%out", "%dst", "%y")}
    p2, body2, brief2 = pick_aliases(rng, params, body, brief, aliases)
    return make_spec(
        fam, fn_name=fn_name, variant=variant, phrasing=phrasing, rng=rng, params=p2, ret=ret,
        brief=brief2, body=body2, stub=stub, driver=drv,
        acceptance=f"Native oracle on {n} elements against a double-precision reference, plus the empty case.",
    )


FAMILIES: tuple[FamilyDef, ...] = (
    FamilyDef("norm_softmax3", "stable_reduction", "train", _T_SOFT, gen_norm_softmax3),
    FamilyDef("norm_logsumexp", "stable_reduction", "val", _T_SOFT, gen_norm_logsumexp),
    FamilyDef("norm_online_wsum", "stable_reduction", "train", _T_SOFT + ("online_rescaling",), gen_norm_online_wsum),
    FamilyDef("scan_argsel", "stable_reduction", "train", _T_ARG, gen_scan_argsel),
    FamilyDef("scan_top2", "stable_reduction", "val", _T_ARG, gen_scan_top2),
    FamilyDef("norm_layer_var", "stable_reduction", "train", _T_NORM, gen_norm_layer_var),
    FamilyDef("norm_rms_gain", "stable_reduction", "train", _T_NORM + ("f16_scalar_type_hallucination",), gen_norm_rms_gain),
)
