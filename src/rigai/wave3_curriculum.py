"""Wave-3 ISA co-evolution curriculum & rich-crash-repair SFT builder (train split, CPU only).

Eight parameterized TRAIN-only kernel families exercise the ten Wave-3 `rigc` ops
(`hsum.{f32x8,f32x4,i32x8,i32x4}`, `unpack_u4.i32x8`, `unpack_u4_{lo,hi}.i32x4`,
`load_u8x8.i32x8`, `load16.f32x8`, `store16.f32x8`). Every task carries:

- `reference_body`: the compact native Wave-3 implementation (hand written),
- `baseline_body`: the same algorithm with every Wave-3 op lowered to its Wave-2 equivalent
  (`lower_wave3_to_wave2`: alloca scratch + scalar loads/stores, `vec4`/`extract` for x4 ops),
  so it is valid, semantically identical and strictly longer,
- `stub_body`: a trivial stub (fresh Turn-1 rows), and a guard-byte oracle driver.

`build_wave3_sft_dataset` verifies BOTH bodies on the real Wave-3 `rigc --stack-guard` (and
`spirv-val --target-env vulkan1.2` for the GPU family) through the trainer's own verifier
`evaluate_task_candidate`, then emits (a) fresh stub -> Wave-3 rows, (b) Wave-2 -> Wave-3
profile-guided optimization rows (real `ir_profiler` counters), (c) semantic repair rows
(`inject_semantic_bugs`) and rich crash-repair rows from targeted OOB / SIMD-tail / bad-pointer
mutations whose real Wave-3 diagnostics are `stack_smash` (rc 134: fn, alloca, buf_size,
smash_offset, wrote_u32) or `segfault` (rc 139: fault_addr, rip).

STRICT ISOLATION (`assert_wave3_leak_free`, hard `ValueError("EVAL LEAKAGE BLOCKED: ...")`):
`split == "train"`, `guard_curriculum_fn_name`, no `riginfer_*` (any case), no
`FORBIDDEN_EVAL_NAMES_V3`/`V4` name, none of the 7 held-out val families, no
`opt_avx2_{dot,axpby}_vec8`, and `eval_structure_similarity < 0.80` on baseline AND reference.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, FORBIDDEN_EVAL_NAMES_V4
from rigai.iterative_engineer import CandidateLineage, OracleSummary, build_progressive_feedback
from rigai.kernel_v71_core import Driver, pk_f16, pk_f32, pk_i32, pk_u32, pk_u8, r16, r32, rand_f16, rand_f32
from rigai.rsi_ladder import _alpha_normalize_rig_body
from rigai.v73_trajectory_dataset import (
    AUTHENTIC_FAILURE_BLOCKED_FAMILIES,
    EvalFn,
    InjectedBug,
    _all_val_families,
    _node_at_level,
    _verified_patch_reply,
    assert_train_task_leak_free,
    build_profile_guided_opt_sft_records,
    build_synthetic_semantic_repair_pairs,
    build_task_user_prompt,
    make_rigc_evaluator,
    max_eval_similarity,
)
from rigai.kernel_curriculum_v71 import EVAL_SIMILARITY_LIMIT
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT

WAVE3_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave3-overnight/build/rigc")
WAVE3_OPS: tuple[str, ...] = (
    "hsum.f32x8", "hsum.f32x4", "hsum.i32x8", "hsum.i32x4", "unpack_u4.i32x8",
    "unpack_u4_lo.i32x4", "unpack_u4_hi.i32x4", "load_u8x8.i32x8", "load16.f32x8", "store16.f32x8",
)
WAVE3_FAMILIES: tuple[str, ...] = (
    "w3_hsum_weighted_dot", "w3_hsum_i32_energy", "w3_u4_nib_unpack_affine", "w3_u4_nib_block_dot",
    "w3_u8_byte_widen_stats", "w3_f16x8_transform", "w3_f16x8_reduce_norm", "w3_gpu_u4_hsum_kernel",
)
# fn-name prefixes the v7.2 generator uses for the two blocked near-copy families.
_BLOCKED_FN_PREFIXES: tuple[str, ...] = tuple(AUTHENTIC_FAILURE_BLOCKED_FAMILIES) + ("opt_vec8_f32_dot", "opt_vec8_axpby")

# Kept <= 120 extra tokens on the 32k Qwen2 tokenizer (every digit is its own token).
_W3_BULLETS = (
    "- Wave 2: `elem_ptr.T`, `min/max/abs/clamp.T`.\n"
    "- Wave 3: `hsum.f32x8/f32x4` (f32), `hsum.i32x8/i32x4` (i32), `unpack_u4.i32x8`, "
    "`unpack_u4_lo/hi.i32x4` (i32 arg), `load_u8x8.i32x8`, `load16/store16.f32x8`."
)
SYSTEM_PROMPT_V3_WAVE3 = _SYSTEM_PROMPT_V3_COMPACT.replace("\n\nOUTPUT:", "\n" + _W3_BULLETS + "\n\nOUTPUT:", 1)
SYSTEM_PROMPTS: dict[str, str] = {"wave3": SYSTEM_PROMPT_V3_WAVE3, "compact": _SYSTEM_PROMPT_V3_COMPACT}


def resolve_wave3_rigc(rigc_bin: Path | None = None) -> Path:
    if rigc_bin is not None:
        return Path(rigc_bin)
    return Path(os.environ.get("RIGC_WAVE3_BIN") or WAVE3_RIGC)


def body_lines(body: str) -> int:
    return sum(1 for ln in body.splitlines() if ln.strip())


# ---------------------------------------------------------------------------
# Wave-3 -> Wave-2 lowering (the slow but valid baseline)
# ---------------------------------------------------------------------------

_LOWER_RE = re.compile(
    r"^(\s+)(?:(%\w+): \w+ = )?(" + "|".join(re.escape(o) for o in WAVE3_OPS) + r") (.+)$"
)


def lower_wave3_to_wave2(body: str) -> str:
    """Rewrite every Wave-3 op as straight-line Wave-2 code with identical semantics.

    x8 ops go through a 32-byte `alloca` scratch (CPU only); x4 ops stay register-only
    (`vec4` / `extract`), so lowered `kernel fn` bodies remain valid SPIR-V.
    """
    used = set(re.findall(r"%\w+", body))
    out: list[str] = []

    def fresh(stem: str) -> str:
        name, k = f"%{stem}", 1
        while name in used:
            name, k = f"%{stem}{k}", k + 1
        used.add(name)
        return name

    for ln in body.strip("\n").splitlines():
        m = _LOWER_RE.match(ln)
        if not m:
            out.append(ln)
            continue
        ind, lhs, op, args = m.groups()
        a = [x.strip() for x in args.split(",")]
        stem = (lhs or fresh("st")).lstrip("%")
        emit = lambda s: out.append(ind + s)  # noqa: E731

        def tree(parts: list[str], et: str) -> None:
            while len(parts) > 1:
                nxt = []
                for i in range(0, len(parts), 2):
                    dst = lhs if len(parts) == 2 else fresh(f"{stem}_s")
                    emit(f"{dst}: {et} = add.{et} {parts[i]}, {parts[i + 1]}")
                    nxt.append(dst)
                parts = nxt

        def nibbles(w: str, shifts: Sequence[int]) -> list[str]:
            res = []
            for k, sh in enumerate(shifts):
                src = w
                if sh:
                    src = fresh(f"{stem}_h{k}")
                    emit(f"{src}: i32 = shr.i32 {w}, {sh}:i32")
                nb = fresh(f"{stem}_n{k}")
                emit(f"{nb}: i32 = and.i32 {src}, 15:i32")
                res.append(nb)
            return res

        def scratch_slot(t: str, et: str, k: int) -> str:
            if k == 0:
                return t
            p = fresh(f"{stem}_p{k}")
            emit(f"{p}: ptr = elem_ptr.{et} {t}, {k}:i64")
            return p

        def byte_ptr(base: str, off: int) -> str:
            if off == 0:
                return base
            q = fresh(f"{stem}_q{off}")
            emit(f"{q}: ptr = ptradd.ptr {base}, {off}:i64")
            return q

        if op in ("hsum.f32x8", "hsum.i32x8"):
            et = op[5:8]
            t = fresh(f"{stem}_t")
            emit(f"{t}: ptr = alloca 32:i64")
            emit(f"storeu.{op[5:]} {t}, {a[0]}")
            parts = []
            for k in range(8):
                e = fresh(f"{stem}_e{k}")
                emit(f"{e}: {et} = load.{et} {scratch_slot(t, et, k)}")
                parts.append(e)
            tree(parts, et)
        elif op in ("hsum.f32x4", "hsum.i32x4"):
            et = op[5:8]
            parts = []
            for k in range(4):
                e = fresh(f"{stem}_e{k}")
                emit(f"{e}: {et} = extract.{et} {a[0]}, {k}:i64")
                parts.append(e)
            tree(parts, et)
        elif op == "unpack_u4.i32x8":
            t = fresh(f"{stem}_t")
            emit(f"{t}: ptr = alloca 32:i64")
            for k, nb in enumerate(nibbles(a[0], range(0, 32, 4))):
                emit(f"store.i32 {scratch_slot(t, 'i32', k)}, {nb}")
            emit(f"{lhs}: i32x8 = loadu.i32x8 {t}")
        elif op in ("unpack_u4_lo.i32x4", "unpack_u4_hi.i32x4"):
            base = 0 if "_lo" in op else 16
            nbs = nibbles(a[0], range(base, base + 16, 4))
            emit(f"{lhs}: i32x4 = vec4.i32x4 {', '.join(nbs)}")
        elif op == "load_u8x8.i32x8":
            t = fresh(f"{stem}_t")
            emit(f"{t}: ptr = alloca 32:i64")
            for k in range(8):
                b = fresh(f"{stem}_b{k}")
                emit(f"{b}: i64 = load8.i64 {byte_ptr(a[0], k)}")
                c = fresh(f"{stem}_c{k}")
                emit(f"{c}: i32 = trunc.i32 {b}")
                emit(f"store.i32 {scratch_slot(t, 'i32', k)}, {c}")
            emit(f"{lhs}: i32x8 = loadu.i32x8 {t}")
        elif op == "load16.f32x8":
            t = fresh(f"{stem}_t")
            emit(f"{t}: ptr = alloca 32:i64")
            for k in range(8):
                e = fresh(f"{stem}_e{k}")
                emit(f"{e}: f32 = load16.f32 {byte_ptr(a[0], 2 * k)}")
                emit(f"store.f32 {scratch_slot(t, 'f32', k)}, {e}")
            emit(f"{lhs}: f32x8 = loadu.f32x8 {t}")
        else:  # store16.f32x8 %p, %v
            t = fresh(f"{stem}_t")
            emit(f"{t}: ptr = alloca 32:i64")
            emit(f"storeu.f32x8 {t}, {a[1]}")
            for k in range(8):
                e = fresh(f"{stem}_e{k}")
                emit(f"{e}: f32 = load.f32 {scratch_slot(t, 'f32', k)}")
                emit(f"store16.f32 {byte_ptr(a[0], 2 * k)}, {e}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Task spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3Spec:
    prob_id: str
    family: str
    variant: str
    fn_name: str
    params: tuple[tuple[str, str], ...]
    ret: str
    is_kernel: bool
    contract: str
    acceptance_desc: str
    reference_body: str
    driver: Driver
    tol: float = 2e-3

    @property
    def baseline_body(self) -> str:
        return lower_wave3_to_wave2(self.reference_body)

    @property
    def stub_body(self) -> str:
        lit = {"f32": "0.0:f32", "i64": "0:i64", "i32": "0:i32"}.get(self.ret)
        return f"entry:\n  ret {lit}" if lit else "entry:\n  ret"

    def header_line(self) -> str:
        ps = ", ".join(f"{n}: {t}" for n, t in self.params)
        kw = "kernel fn" if self.is_kernel else "fn"
        wg = " workgroup [64, 1, 1]" if self.is_kernel else ""
        return f"{kw} {self.fn_name}({ps}) -> {self.ret}{wg}"

    def to_record(self) -> dict[str, Any]:
        drv = self.driver
        if drv.mode == "f32":
            cases = [{"id": f"case_{i}", "expected_f32": e, "tol": self.tol} for i, e in enumerate(drv.expected)]
        else:
            cases = [{"id": f"case_{i}", "expected": int(e)} for i, e in enumerate(drv.expected)]
        driver_src = drv.render()
        base, ref = self.baseline_body, self.reference_body
        return {
            "prob_id": self.prob_id,
            "family": self.family,
            "variant": self.variant,
            "archetype": "wave3_isa",
            "category": "wave3_isa",
            "fn_name": self.fn_name,
            "params": [[n, t] for n, t in self.params],
            "ret": self.ret,
            "effects": [],
            "is_kernel": self.is_kernel,
            "workgroup": [64, 1, 1] if self.is_kernel else None,
            "shared_bytes": None,
            "imports": [],
            "contract": self.contract,
            "acceptance_desc": self.acceptance_desc,
            "stub_body": self.stub_body,
            "baseline_body": base,
            "reference_body": ref,
            "is_optimization_pair": True,
            "oracle_kind": "custom_driver",
            "oracle_driver_rig": driver_src,
            "oracle_payload": {"driver": driver_src, "mode": drv.mode, "cases": cases},
            "bench_driver": None,
            "curriculum": "wave3-isa",
            "split": "train",
            "phrasing": "wave3",
            "targets": ["wave3_isa", self.family],
            "wave3_ops": sorted(o for o in WAVE3_OPS if o in ref),
            "body_lines": body_lines(ref),
            "baseline_lines": body_lines(base),
        }


def _f(v: float) -> str:
    return f"{r32(v)!r}:f32"


def _pick(rng: random.Random, lo: float, hi: float) -> float:
    return r32(round(rng.uniform(lo, hi), 2))


_VTAIL = """vchk(%i: i64, %acc: {vt}):
  %i8: i64 = add.i64 %i, {w}:i64
  %ok: bool = le.i64 %i8, %n
  br %ok, vbody, vred
vbody:"""


# --- Family 1: f32x8 weighted dot + hsum.f32x8 ------------------------------------------------
def _gen_hsum_weighted_dot(rng: random.Random, idx: int) -> Wave3Spec:
    var = ("offset", "prescale")[idx % 2]
    fn = f"w3_wdot_{var}_{idx}"
    if var == "offset":
        pre, vec, tl, post = (
            "  %offv: f32x8 = splat.f32x8 %off\n",
            "  %vs: f32x8 = add.f32x8 %va, %offv\n  %acc2: f32x8 = fma.f32x8 %vs, %vb, %acc",
            "  %ts1: f32 = add.f32 %ta, %off\n  %ts2: f32 = fma.f32 %ts1, %tb, %ts",
            "  %res: f32 = mul.f32 %r, %scale",
        )
    else:
        pre, vec, tl, post = (
            "  %sv: f32x8 = splat.f32x8 %scale\n",
            "  %vs: f32x8 = mul.f32x8 %va, %sv\n  %acc2: f32x8 = fma.f32x8 %vs, %vb, %acc",
            "  %ts1: f32 = mul.f32 %ta, %scale\n  %ts2: f32 = fma.f32 %ts1, %tb, %ts",
            "  %res: f32 = add.f32 %r, %off",
        )
    ref = (
        f"entry:\n{pre}  %z: f32x8 = splat.f32x8 0.0:f32\n  br vchk(0:i64, %z)\n"
        + _VTAIL.format(vt="f32x8", w=8)
        + f"""
  %pa: ptr = elem_ptr.f32 %a, %i
  %pb: ptr = elem_ptr.f32 %b, %i
  %va: f32x8 = loadu.f32x8 %pa
  %vb: f32x8 = loadu.f32x8 %pb
{vec}
  br vchk(%i8, %acc2)
vred:
  %s: f32 = hsum.f32x8 %acc
  br tail(%i, %s)
tail(%t: i64, %ts: f32):
  %tm: bool = lt.i64 %t, %n
  br %tm, tbody, done(%ts)
tbody:
  %tpa: ptr = elem_ptr.f32 %a, %t
  %tpb: ptr = elem_ptr.f32 %b, %t
  %ta: f32 = load.f32 %tpa
  %tb: f32 = load.f32 %tpb
{tl}
  %t2: i64 = add.i64 %t, 1:i64
  br tail(%t2, %ts2)
done(%r: f32):
{post}
  ret %res"""
    )
    scale, off = _pick(rng, 0.25, 1.75), _pick(rng, -0.8, 0.8)
    drv = Driver(fn, fn, mode="f32")
    for n in (37, 32, 5, 0):
        xs, ys = rand_f32(rng, max(n, 1)), rand_f32(rng, max(n, 1))
        if var == "offset":
            exp = scale * sum((r32(x + off)) * y for x, y in zip(xs[:n], ys[:n]))
        else:
            exp = off + sum(r32(x * scale) * y for x, y in zip(xs[:n], ys[:n]))
        drv.call_emit([drv.ro(pk_f32(xs)), drv.ro(pk_f32(ys)), f"{n}:i64", _f(scale), _f(off)], "f32", exp)
    what = "`scale * sum((a[i] + off) * b[i])`" if var == "offset" else "`off + sum((a[i] * scale) * b[i])`"
    return Wave3Spec(
        fn, "w3_hsum_weighted_dot", var, fn,
        (("%a", "ptr"), ("%b", "ptr"), ("%n", "i64"), ("%scale", "f32"), ("%off", "f32")), "f32", False,
        f"Return {what} over `n` f32 elements. Use an AVX2 `f32x8` FMA main loop (`loadu.f32x8`, `fma.f32x8`), "
        "reduce the accumulator with `hsum.f32x8`, then a scalar tail for the last `n % 8` elements.",
        "Oracle n = 37, 32, 5, 0 (poisoned tails).", ref, drv,
    )


# --- Family 2: clamped squared i32 energy + hsum.i32x8 / hsum.i32x4 ---------------------------
def _gen_hsum_i32_energy(rng: random.Random, idx: int) -> Wave3Spec:
    w = (8, 4)[idx % 2]
    vt = f"i32x{w}"
    fn = f"w3_i32_energy_x{w}_{idx}"
    splat = (
        "  %lo64: i64 = sext.i64 %lo\n  %hi64: i64 = sext.i64 %hi\n"
        "  %lov: i32x8 = splat.i32x8 %lo64\n  %hiv: i32x8 = splat.i32x8 %hi64\n  %z: i32x8 = splat.i32x8 0:i64\n"
        if w == 8
        else "  %lov: i32x4 = splat.i32x4 %lo\n  %hiv: i32x4 = splat.i32x4 %hi\n  %z: i32x4 = splat.i32x4 0:i32\n"
    )
    ref = (
        f"entry:\n{splat}  br vchk(0:i64, %z)\n"
        + _VTAIL.format(vt=vt, w=w)
        + f"""
  %px: ptr = elem_ptr.i32 %x, %i
  %v: {vt} = loadu.{vt} %px
  %c1: {vt} = max.{vt} %v, %lov
  %c2: {vt} = min.{vt} %c1, %hiv
  %sq: {vt} = mul.{vt} %c2, %c2
  %acc2: {vt} = add.{vt} %acc, %sq
  br vchk(%i8, %acc2)
vred:
  %s: i32 = hsum.{vt} %acc
  br tail(%i, %s)
tail(%t: i64, %ts: i32):
  %tm: bool = lt.i64 %t, %n
  br %tm, tbody, done(%ts)
tbody:
  %tp: ptr = elem_ptr.i32 %x, %t
  %tv: i32 = load.i32 %tp
  %tc: i32 = clamp.i32 %tv, %lo, %hi
  %tsq: i32 = mul.i32 %tc, %tc
  %ts2: i32 = add.i32 %ts, %tsq
  %t2: i64 = add.i64 %t, 1:i64
  br tail(%t2, %ts2)
done(%r: i32):
  %r64: i64 = sext.i64 %r
  ret %r64"""
    )
    lo, hi = rng.randint(-200, -20), rng.randint(20, 200)
    drv = Driver(fn, fn, mode="i64")
    for n in (37, 16, 6, 0):
        xs = [rng.randint(-300, 300) for _ in range(max(n, 1))]
        exp = sum(min(max(v, lo), hi) ** 2 for v in xs[:n])
        drv.call_emit([drv.ro(pk_i32(xs)), f"{n}:i64", f"{lo}:i32", f"{hi}:i32"], "i64", exp)
    return Wave3Spec(
        fn, "w3_hsum_i32_energy", f"x{w}", fn,
        (("%x", "ptr"), ("%n", "i64"), ("%lo", "i32"), ("%hi", "i32")), "i64", False,
        f"Return `sum(clamp(x[i], lo, hi)^2)` over `n` i32 elements as i64 (the sum fits i32). Vectorize with "
        f"`{vt}` (`max`/`min`/`mul`/`add.{vt}`), reduce with `hsum.{vt}`, finish with a scalar `clamp.i32` tail.",
        "Exact integer oracle n = 37, 16, 6, 0.", ref, drv,
    )


# --- Family 3: packed u4 nibble unpack -> affine f32 ------------------------------------------
def _pack_u4(qs: Sequence[int]) -> bytes:
    words = []
    for i in range(0, max(len(qs), 1), 8):
        w = 0
        for j, q in enumerate(qs[i : i + 8]):
            w |= (q & 15) << (4 * j)
        words.append(w)
    return pk_u32(words)


def _gen_u4_nib_unpack_affine(rng: random.Random, idx: int) -> Wave3Spec:
    fn = f"w3_nib_unpack_affine_{idx}"
    ref = """entry:
  %nw: i64 = shr.i64 %n, 3:i64
  %zpf: f32 = sitofp.f32 %zp
  %zs: f32 = mul.f32 %zpf, %scale
  %nbias: f32 = sub.f32 0.0:f32, %zs
  %sv: f32x8 = splat.f32x8 %scale
  %bv: f32x8 = splat.f32x8 %nbias
  br wchk(0:i64)
wchk(%k: i64):
  %more: bool = lt.i64 %k, %nw
  br %more, wbody, tail
wbody:
  %wp: ptr = elem_ptr.i32 %packed, %k
  %w: i32 = load.i32 %wp
  %q: i32x8 = unpack_u4.i32x8 %w
  %qf: f32x8 = sitofp.f32x8 %q
  %y: f32x8 = fma.f32x8 %qf, %sv, %bv
  %k8: i64 = shl.i64 %k, 3:i64
  %dp: ptr = elem_ptr.f32 %dst, %k8
  storeu.f32x8 %dp, %y
  %k2: i64 = add.i64 %k, 1:i64
  br wchk(%k2)
tail:
  %base: i64 = shl.i64 %nw, 3:i64
  %rem: i64 = sub.i64 %n, %base
  %any: bool = gt.i64 %rem, 0:i64
  br %any, tload, done
tload:
  %tp: ptr = elem_ptr.i32 %packed, %nw
  %tw: i32 = load.i32 %tp
  br tloop(0:i64, %tw)
tloop(%j: i64, %bits: i32):
  %nb: i32 = and.i32 %bits, 15:i32
  %nf: f32 = sitofp.f32 %nb
  %ty: f32 = fma.f32 %nf, %scale, %nbias
  %ti: i64 = add.i64 %base, %j
  %tdp: ptr = elem_ptr.f32 %dst, %ti
  store.f32 %tdp, %ty
  %bits2: i32 = shr.i32 %bits, 4:i32
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, %rem
  br %jm, tloop(%j2, %bits2), done
done:
  ret"""
    scale, zp = _pick(rng, 0.05, 0.6), rng.randint(0, 15)
    drv = Driver(fn, fn, mode="f32")
    for n in (21, 16, 5, 0):
        qs = [rng.randint(0, 15) for _ in range(n)]
        o = drv.zeros(max(n, 1) * 4)
        drv.call([o, drv.ro(_pack_u4(qs)), f"{n}:i64", _f(scale), f"{zp}:i32"], "void")
        drv.dump(o, "f32", [(q - zp) * scale for q in qs] or [0.0])
    return Wave3Spec(
        fn, "w3_u4_nib_unpack_affine", "zp_scale", fn,
        (("%dst", "ptr"), ("%packed", "ptr"), ("%n", "i64"), ("%scale", "f32"), ("%zp", "i32")), "void", False,
        "Dequantize `n` unsigned 4-bit codes (8 per little-endian u32 word, low nibble first): "
        "`dst[i] = (q[i] - zp) * scale`. Full words: `unpack_u4.i32x8` + `sitofp.f32x8` + `fma.f32x8` + "
        "`storeu.f32x8`; the last `n % 8` codes need a scalar tail that never writes past `dst[n-1]`.",
        "Oracle n = 21, 16, 5, 0 with guard bytes after dst.", ref, drv,
    )


# --- Family 4: per-block scale/zero nibble block dot ------------------------------------------
def _gen_u4_nib_block_dot(rng: random.Random, idx: int) -> Wave3Spec:
    wpb = (2, 3, 4)[idx % 3]
    blk = 8 * wpb
    fn = f"w3_nib_blk{blk}_zdot_{idx}"
    ref = f"""entry:
  %z: f32x8 = splat.f32x8 0.0:f32
  %any: bool = gt.i64 %nblk, 0:i64
  br %any, blk(0:i64, %packed, %x, 0.0:f32), done(0.0:f32)
blk(%b: i64, %wp: ptr, %xp: ptr, %tot: f32):
  %zpp: ptr = ptradd.ptr %zeros, %b
  %zb: i64 = load8.i64 %zpp
  %zv: i32x8 = splat.i32x8 %zb
  %sp: ptr = elem_ptr.f32 %scales, %b
  %sc: f32 = load.f32 %sp
  br word(0:i64, %wp, %xp, %z)
word(%k: i64, %wq: ptr, %xq: ptr, %acc: f32x8):
  %w: i32 = load.i32 %wq
  %q: i32x8 = unpack_u4.i32x8 %w
  %qc: i32x8 = sub.i32x8 %q, %zv
  %qf: f32x8 = sitofp.f32x8 %qc
  %xv: f32x8 = loadu.f32x8 %xq
  %acc2: f32x8 = fma.f32x8 %qf, %xv, %acc
  %wq2: ptr = ptradd.ptr %wq, 4:i64
  %xq2: ptr = ptradd.ptr %xq, 32:i64
  %k2: i64 = add.i64 %k, 1:i64
  %km: bool = lt.i64 %k2, {wpb}:i64
  br %km, word(%k2, %wq2, %xq2, %acc2), bend(%wq2, %xq2, %acc2)
bend(%wn: ptr, %xn: ptr, %bacc: f32x8):
  %bs: f32 = hsum.f32x8 %bacc
  %tot2: f32 = fma.f32 %bs, %sc, %tot
  %b2: i64 = add.i64 %b, 1:i64
  %bm: bool = lt.i64 %b2, %nblk
  br %bm, blk(%b2, %wn, %xn, %tot2), done(%tot2)
done(%r: f32):
  ret %r"""
    drv = Driver(fn, fn, mode="f32")
    for nb in (1, 3, 2, 0):
        n = max(nb, 1) * blk
        qs = [rng.randint(0, 15) for _ in range(n)]
        zs = [rng.randint(0, 15) for _ in range(max(nb, 1))]
        sc = rand_f32(rng, max(nb, 1), -0.5, 0.5)
        xs = rand_f32(rng, n, -1.5, 1.5)
        exp = sum(sc[b] * sum((qs[b * blk + j] - zs[b]) * xs[b * blk + j] for j in range(blk)) for b in range(nb))
        args = [drv.ro(_pack_u4(qs)), drv.ro(pk_f32(sc)), drv.ro(pk_u8(zs)), drv.ro(pk_f32(xs)), f"{nb}:i64"]
        drv.call_emit(args, "f32", exp)
    return Wave3Spec(
        fn, "w3_u4_nib_block_dot", f"blk{blk}", fn,
        (("%packed", "ptr"), ("%scales", "ptr"), ("%zeros", "ptr"), ("%x", "ptr"), ("%nblk", "i64")), "f32", False,
        f"Blocks of {blk} unsigned 4-bit codes ({wpb} u32 words, low nibble first), one f32 scale and one u8 "
        "zero-point per block: return `sum_b scale[b] * sum_j (q[j] - zero[b]) * x[j]`. Per word use "
        "`load.i32` + `unpack_u4.i32x8` + `sub.i32x8` + `sitofp.f32x8` + `fma.f32x8`; flush each block with "
        "`hsum.f32x8`. Return `0.0` when `nblk <= 0`.",
        "Multi-block oracle nblk = 1, 3, 2, 0.", ref, drv, tol=3e-3,
    )


# --- Family 5: zero-extended byte stats (load_u8x8.i32x8) -------------------------------------
def _bytes_with_high(rng: random.Random, n: int) -> list[int]:
    bs = [rng.randint(0, 255) for _ in range(max(n, 1))]
    for i in range(0, n, 3):
        bs[i] = rng.randint(128, 255)  # make sure zero- (not sign-) extension matters
    return bs


def _gen_u8_byte_widen_stats(rng: random.Random, idx: int) -> Wave3Spec:
    var = ("sqdev_i32", "dequant_dot_f32")[idx % 2]
    fn = f"w3_u8_{var}_{idx}"
    zp = rng.randint(64, 192)
    if var == "sqdev_i32":
        vt, z0, ret = "i32x8", "  %z: i32x8 = splat.i32x8 0:i64\n", "i64"
        params = (("%src", "ptr"), ("%n", "i64"), ("%zp", "i64"))
        vec = "  %d: i32x8 = sub.i32x8 %u, %zv\n  %sq: i32x8 = mul.i32x8 %d, %d\n  %acc2: i32x8 = add.i32x8 %acc, %sq"
        red = "  %s32: i32 = hsum.i32x8 %acc\n  %s: i64 = sext.i64 %s32"
        tl = "  %td: i64 = sub.i64 %tb, %zp\n  %tsq: i64 = mul.i64 %td, %td\n  %ts2: i64 = add.i64 %ts, %tsq"
        post, acc_t = "  ret %r", "i64"
    else:
        vt, z0, ret = "f32x8", "  %z: f32x8 = splat.f32x8 0.0:f32\n", "f32"
        params = (("%src", "ptr"), ("%w", "ptr"), ("%n", "i64"), ("%zp", "i64"), ("%scale", "f32"))
        vec = (
            "  %d: i32x8 = sub.i32x8 %u, %zv\n  %df: f32x8 = sitofp.f32x8 %d\n"
            "  %pw: ptr = elem_ptr.f32 %w, %i\n  %wv: f32x8 = loadu.f32x8 %pw\n  %acc2: f32x8 = fma.f32x8 %df, %wv, %acc"
        )
        red = "  %s: f32 = hsum.f32x8 %acc"
        tl = (
            "  %td: i64 = sub.i64 %tb, %zp\n  %tf: f32 = sitofp.f32 %td\n  %tpw: ptr = elem_ptr.f32 %w, %t\n"
            "  %tw: f32 = load.f32 %tpw\n  %ts2: f32 = fma.f32 %tf, %tw, %ts"
        )
        post, acc_t = "  %res: f32 = mul.f32 %r, %scale\n  ret %res", "f32"
    ref = (
        f"entry:\n  %zv: i32x8 = splat.i32x8 %zp\n{z0}  br vchk(0:i64, %z)\n"
        + _VTAIL.format(vt=vt, w=8)
        + f"""
  %pu: ptr = ptradd.ptr %src, %i
  %u: i32x8 = load_u8x8.i32x8 %pu
{vec}
  br vchk(%i8, %acc2)
vred:
{red}
  br tail(%i, %s)
tail(%t: i64, %ts: {acc_t}):
  %tm: bool = lt.i64 %t, %n
  br %tm, tbody, done(%ts)
tbody:
  %tpu: ptr = ptradd.ptr %src, %t
  %tb: i64 = load8.i64 %tpu
{tl}
  %t2: i64 = add.i64 %t, 1:i64
  br tail(%t2, %ts2)
done(%r: {acc_t}):
{post}"""
    )
    drv = Driver(fn, fn, mode="i64" if ret == "i64" else "f32")
    scale = _pick(rng, 0.01, 0.05)
    for n in (29, 16, 7, 0):
        bs = _bytes_with_high(rng, n)
        if var == "sqdev_i32":
            drv.call_emit([drv.ro(pk_u8(bs)), f"{n}:i64", f"{zp}:i64"], "i64", sum((b - zp) ** 2 for b in bs[:n]))
        else:
            ws = rand_f32(rng, max(n, 1), -1.0, 1.0)
            exp = scale * sum((b - zp) * w for b, w in zip(bs[:n], ws[:n]))
            drv.call_emit([drv.ro(pk_u8(bs)), drv.ro(pk_f32(ws)), f"{n}:i64", f"{zp}:i64", _f(scale)], "f32", exp)
    what = (
        "`sum((u8[i] - zp)^2)` as i64 (fits i32)" if var == "sqdev_i32"
        else "`scale * sum((u8[i] - zp) * w[i])` as f32"
    )
    ops = "`sub/mul/add.i32x8` + `hsum.i32x8`" if var == "sqdev_i32" else "`sitofp.f32x8` + `fma.f32x8` + `hsum.f32x8`"
    return Wave3Spec(
        fn, "w3_u8_byte_widen_stats", var, fn, params, ret, False,
        f"Bytes are UNSIGNED (0..255, many >= 0x80). Return {what} over `n` bytes. Widen 8 bytes at a time with "
        f"`load_u8x8.i32x8`, then {ops}; finish the last `n % 8` bytes with a scalar `load8.i64` tail.",
        "Oracle n = 29, 16, 7, 0 including bytes >= 0x80.", ref, drv, tol=3e-3,
    )


# --- Family 6: binary16 affine + residual + clamp transform -----------------------------------
def _gen_f16x8_transform(rng: random.Random, idx: int) -> Wave3Spec:
    fn = f"w3_f16_resid_clamp_{idx}"
    lo, hi = _pick(rng, -1.5, -0.5), _pick(rng, 0.5, 1.5)
    ref = f"""entry:
  %sv: f32x8 = splat.f32x8 %s
  %lov: f32x8 = splat.f32x8 {_f(lo)}
  %hiv: f32x8 = splat.f32x8 {_f(hi)}
  br vchk(0:i64)
vchk(%i: i64):
  %i8: i64 = add.i64 %i, 8:i64
  %ok: bool = le.i64 %i8, %n
  br %ok, vbody, tail(%i)
vbody:
  %o: i64 = shl.i64 %i, 1:i64
  %px: ptr = ptradd.ptr %x, %o
  %pr: ptr = ptradd.ptr %res, %o
  %pd: ptr = ptradd.ptr %dst, %o
  %vx: f32x8 = load16.f32x8 %px
  %vr: f32x8 = load16.f32x8 %pr
  %y: f32x8 = fma.f32x8 %vx, %sv, %vr
  %y1: f32x8 = max.f32x8 %y, %lov
  %y2: f32x8 = min.f32x8 %y1, %hiv
  store16.f32x8 %pd, %y2
  br vchk(%i8)
tail(%t: i64):
  %tm: bool = lt.i64 %t, %n
  br %tm, tbody, done
tbody:
  %to: i64 = shl.i64 %t, 1:i64
  %tpx: ptr = ptradd.ptr %x, %to
  %tpr: ptr = ptradd.ptr %res, %to
  %tpd: ptr = ptradd.ptr %dst, %to
  %tx: f32 = load16.f32 %tpx
  %tr: f32 = load16.f32 %tpr
  %ty: f32 = fma.f32 %tx, %s, %tr
  %tc: f32 = clamp.f32 %ty, {_f(lo)}, {_f(hi)}
  store16.f32 %tpd, %tc
  %t2: i64 = add.i64 %t, 1:i64
  br tail(%t2)
done:
  ret"""
    s = _pick(rng, 0.25, 1.5)
    drv = Driver(fn, fn, mode="f32")
    for n in (21, 16, 3, 0):
        xs, rs = rand_f16(rng, max(n, 1), -2.0, 2.0), rand_f16(rng, max(n, 1), -1.0, 1.0)
        o = drv.zeros(max(n, 1) * 2)
        drv.call([o, drv.ro(pk_f16(xs)), drv.ro(pk_f16(rs)), f"{n}:i64", _f(s)], "void")
        exp = [r16(min(max(r32(r16(x) * s + r16(r)), r32(lo)), r32(hi))) for x, r in zip(xs[:n], rs[:n])]
        drv.dump(o, "f16", exp or [0.0])
    return Wave3Spec(
        fn, "w3_f16x8_transform", "resid_clamp", fn,
        (("%dst", "ptr"), ("%x", "ptr"), ("%res", "ptr"), ("%n", "i64"), ("%s", "f32")), "void", False,
        f"All three arrays hold IEEE binary16: `dst[i] = clamp(x[i] * s + res[i], {r32(lo)}, {r32(hi)})`. "
        "Process 8 halves per step with `load16.f32x8`, `fma.f32x8`, `max/min.f32x8`, `store16.f32x8`; the odd "
        "remainder uses a scalar `load16.f32` / `clamp.f32` / `store16.f32` tail.",
        "Oracle n = 21, 16, 3, 0 with guard bytes after dst.", ref, drv,
    )


# --- Family 7: binary16 RMS normalization (two passes) ----------------------------------------
def _gen_f16x8_reduce_norm(rng: random.Random, idx: int) -> Wave3Spec:
    fn = f"w3_f16_rms_scale_{idx}"
    ref = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, init
init:
  %z: f32x8 = splat.f32x8 0.0:f32
  br vchk(0:i64, %z)
vchk(%i: i64, %acc: f32x8):
  %i8: i64 = add.i64 %i, 8:i64
  %ok: bool = le.i64 %i8, %n
  br %ok, vbody, vred
vbody:
  %o: i64 = shl.i64 %i, 1:i64
  %p: ptr = ptradd.ptr %x, %o
  %v: f32x8 = load16.f32x8 %p
  %acc2: f32x8 = fma.f32x8 %v, %v, %acc
  br vchk(%i8, %acc2)
vred:
  %s: f32 = hsum.f32x8 %acc
  br stail(%i, %s)
stail(%t: i64, %ts: f32):
  %tm: bool = lt.i64 %t, %n
  br %tm, stb, fin(%ts)
stb:
  %to: i64 = shl.i64 %t, 1:i64
  %tp: ptr = ptradd.ptr %x, %to
  %tv: f32 = load16.f32 %tp
  %ts2: f32 = fma.f32 %tv, %tv, %ts
  %t2: i64 = add.i64 %t, 1:i64
  br stail(%t2, %ts2)
fin(%ss: f32):
  %nf: f32 = sitofp.f32 %n
  %ms: f32 = div.f32 %ss, %nf
  %me: f32 = add.f32 %ms, %eps
  %rt: f32 = sqrt.f32 %me
  %k: f32 = div.f32 %gain, %rt
  %kv: f32x8 = splat.f32x8 %k
  br wchk(0:i64)
wchk(%j: i64):
  %j8: i64 = add.i64 %j, 8:i64
  %wok: bool = le.i64 %j8, %n
  br %wok, wbody, wtail(%j)
wbody:
  %jo: i64 = shl.i64 %j, 1:i64
  %jp: ptr = ptradd.ptr %x, %jo
  %jd: ptr = ptradd.ptr %dst, %jo
  %jv: f32x8 = load16.f32x8 %jp
  %jy: f32x8 = mul.f32x8 %jv, %kv
  store16.f32x8 %jd, %jy
  br wchk(%j8)
wtail(%u: i64):
  %um: bool = lt.i64 %u, %n
  br %um, wtb, done
wtb:
  %uo: i64 = shl.i64 %u, 1:i64
  %up: ptr = ptradd.ptr %x, %uo
  %ud: ptr = ptradd.ptr %dst, %uo
  %uv: f32 = load16.f32 %up
  %uy: f32 = mul.f32 %uv, %k
  store16.f32 %ud, %uy
  %u2: i64 = add.i64 %u, 1:i64
  br wtail(%u2)
done:
  ret"""
    eps, gain = r32(1e-5), _pick(rng, 0.3, 0.8)
    drv = Driver(fn, fn, mode="f32")
    for n in (21, 16, 5, 0):
        xs = rand_f16(rng, max(n, 1), -2.0, 2.0)
        o = drv.zeros(max(n, 1) * 2)
        drv.call([o, drv.ro(pk_f16(xs)), f"{n}:i64", _f(eps), _f(gain)], "void")
        if n:
            k = gain / (sum(r16(x) ** 2 for x in xs[:n]) / n + eps) ** 0.5
            drv.dump(o, "f16", [r16(r32(r16(x) * k)) for x in xs[:n]])
        else:
            drv.dump(o, "f16", [0.0])
    return Wave3Spec(
        fn, "w3_f16x8_reduce_norm", "rms_gain", fn,
        (("%dst", "ptr"), ("%x", "ptr"), ("%n", "i64"), ("%eps", "f32"), ("%gain", "f32")), "void", False,
        "`x` and `dst` hold IEEE binary16. Write `dst[i] = x[i] * gain / sqrt(mean(x^2) + eps)`; do nothing when "
        "`n <= 0`. Pass 1: `load16.f32x8` + `fma.f32x8` + `hsum.f32x8` (+ scalar tail); pass 2: `mul.f32x8` + "
        "`store16.f32x8` (+ scalar `store16.f32` tail).",
        "Oracle n = 21, 16, 5, 0 with guard bytes after dst.", ref, drv, tol=5e-3,
    )


# --- Family 8: Vulkan kernel, unpack_u4_lo/hi.i32x4 + hsum.f32x4 / hsum.i32x4 ----------------
def _gen_gpu_u4_hsum_kernel(rng: random.Random, idx: int) -> Wave3Spec:
    fn = f"w3_gpu_nib_dot_{idx}"
    zp, scale, beta = rng.randint(4, 11), _pick(rng, 0.1, 0.9), _pick(rng, -0.05, 0.05)
    ref = f"""entry:
  %g: i64 = global_id 0:i64
  %ok: bool = lt.i64 %g, %n
  br %ok, work, done
work:
  %wo: i64 = shl.i64 %g, 2:i64
  %wp: ptr = ptradd.ptr %words, %wo
  %w: i32 = load.i32 %wp
  %lo: i32x4 = unpack_u4_lo.i32x4 %w
  %hi: i32x4 = unpack_u4_hi.i32x4 %w
  %zv: i32x4 = splat.i32x4 {zp}:i32
  %lc: i32x4 = sub.i32x4 %lo, %zv
  %hc: i32x4 = sub.i32x4 %hi, %zv
  %lf: f32x4 = sitofp.f32x4 %lc
  %hf: f32x4 = sitofp.f32x4 %hc
  %xo: i64 = shl.i64 %g, 5:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %xp2: ptr = ptradd.ptr %xp, 16:i64
  %xl: f32x4 = load.f32x4 %xp
  %xh: f32x4 = load.f32x4 %xp2
  %pl: f32x4 = mul.f32x4 %lf, %xl
  %d: f32x4 = fma.f32x4 %hf, %xh, %pl
  %s: f32 = hsum.f32x4 %d
  %lh: i32x4 = add.i32x4 %lo, %hi
  %cnt: i32 = hsum.i32x4 %lh
  %cf: f32 = sitofp.f32 %cnt
  %rs: f32 = mul.f32 %s, {_f(scale)}
  %r: f32 = fma.f32 %cf, {_f(beta)}, %rs
  %op: ptr = ptradd.ptr %out, %wo
  store.f32 %op, %r
  br done
done:
  ret"""
    nw = 32
    qs = [rng.randint(0, 15) for _ in range(nw * 8)]
    xs = rand_f32(rng, nw * 8, -1.5, 1.5)
    exp = []
    for g in range(nw):
        q, xv = qs[g * 8 : g * 8 + 8], xs[g * 8 : g * 8 + 8]
        exp.append(scale * sum((qq - zp) * xx for qq, xx in zip(q, xv)) + beta * sum(q))
    drv = Driver(fn, fn, mode="f32", kernel=True)
    o = drv.zeros(nw * 4)
    drv.dispatch([o, drv.ro(_pack_u4(qs)), drv.ro(pk_f32(xs)), nw], gx=1)
    drv.dump(o, "f32", exp)
    return Wave3Spec(
        fn, "w3_gpu_u4_hsum_kernel", "lohi_dot", fn,
        (("%out", "ptr"), ("%words", "ptr"), ("%x", "ptr"), ("%n", "i64")), "void", True,
        f"Vulkan 1.2 `kernel fn`, one thread per packed u32 word `g < n` (8 unsigned nibbles, low first) and 8 f32 "
        f"activations `x[8g..8g+7]`: `out[g] = {r32(scale)} * sum_j (q_j - {zp}) * x_j + {r32(beta)} * sum_j q_j`. "
        "Use `unpack_u4_lo.i32x4` / `unpack_u4_hi.i32x4`, `sitofp.f32x4`, `fma.f32x4`, `hsum.f32x4` and `hsum.i32x4`.",
        "spirv-val --target-env vulkan1.2 + CPU dispatch oracle (n = 32 words, guard bytes).", ref, drv,
    )


_GENERATORS: dict[str, Callable[[random.Random, int], Wave3Spec]] = dict(
    zip(
        WAVE3_FAMILIES,
        (
            _gen_hsum_weighted_dot, _gen_hsum_i32_energy, _gen_u4_nib_unpack_affine, _gen_u4_nib_block_dot,
            _gen_u8_byte_widen_stats, _gen_f16x8_transform, _gen_f16x8_reduce_norm, _gen_gpu_u4_hsum_kernel,
        ),
    )
)


# ---------------------------------------------------------------------------
# Zero-eval-leakage guard
# ---------------------------------------------------------------------------


def assert_wave3_leak_free(rec: dict[str, Any], *, similarity_limit: float = EVAL_SIMILARITY_LIMIT) -> float:
    """HARD block (ValueError "EVAL LEAKAGE BLOCKED: ...") any non-train or eval-adjacent task.

    Returns the highest eval-structure similarity of the baseline and reference bodies.
    """
    pid = rec.get("prob_id")
    if str(rec.get("split", "")).lower() != "train":
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {pid} is not split=='train'")
    fn = str(rec.get("fn_name", ""))
    low = fn.strip().lower()
    if low.startswith("riginfer_") or "riginfer" in low:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: riginfer function {fn}")
    if low in FORBIDDEN_EVAL_NAMES_V3 or low in FORBIDDEN_EVAL_NAMES_V4:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {fn} is a held-out eval name")
    assert_train_task_leak_free(rec)  # contaminated flag + guard_curriculum_fn_name
    fam = str(rec.get("family", ""))
    for vf in _all_val_families():
        if fam == vf or low.startswith(vf):
            raise ValueError(f"EVAL LEAKAGE BLOCKED: {pid} belongs to held-out val family {vf}")
    if fam in AUTHENTIC_FAILURE_BLOCKED_FAMILIES or low.startswith(_BLOCKED_FN_PREFIXES):
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {pid} ({fam}) is a near-copy of a Stage-1 eval reference")
    bodies = [b for b in (rec.get("baseline_body"), rec.get("reference_body")) if b]
    if len(bodies) < 2:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {pid} lacks a baseline or reference body to check")
    sim, name = max_eval_similarity(rec, bodies)
    if sim >= similarity_limit:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {pid} eval_structure_similarity {sim:.3f} >= {similarity_limit} ({name})")
    return sim


def generate_wave3_specs(*, per_family: int = 12, seed: int = 20261204) -> list[dict[str, Any]]:
    """`per_family` leak-checked train records for each of the 8 Wave-3 families (deterministic)."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fam, gen in _GENERATORS.items():
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{fam}".encode()).digest()[:8], "little"))
        for idx in range(per_family):
            rec = gen(rng, idx).to_record()
            if rec["prob_id"] in seen:
                raise ValueError(f"duplicate Wave-3 prob_id {rec['prob_id']}")
            seen.add(rec["prob_id"])
            rec["eval_similarity_max"] = round(assert_wave3_leak_free(rec), 4)
            out.append(rec)
    return out


def similarity_header(rec: dict[str, Any]) -> str:
    """Single-line header (kernel workgroup inline) for the wire codec and the constrained decoder."""
    ps = ", ".join(f"{p[0]}: {p[1]}" for p in rec["params"])
    if rec.get("is_kernel"):
        wg = rec.get("workgroup") or [64, 1, 1]
        return f"kernel fn {rec['fn_name']}({ps}) -> {rec['ret']} workgroup [{wg[0]}, {wg[1]}, {wg[2]}]"
    return f"fn {rec['fn_name']}({ps}) -> {rec['ret']}"


# ---------------------------------------------------------------------------
# Targeted crash mutations (stack_smash / segfault) on verified reference bodies
# ---------------------------------------------------------------------------

_DEF_RE = re.compile(r"^\s+(%\w+): (\w+) = (\S+) (.*)$")
_STORE_RE = re.compile(r"^\s+(?:store|storeu|store16|store8|store32)\.\w+ (%\w+),")
STACK_SMASH_RE = re.compile(
    r"\[stack_smash fn=(?P<fn>\S+) alloca=(?P<alloca>\S+) buf_size=(?P<buf_size>\d+) "
    r"smash_offset=(?P<smash_offset>\d+) \(\+(?P<past>-?\d+)B past end\) wrote_u32=(?P<wrote_u32>0x[0-9a-fA-F]+)\]"
)
SEGFAULT_RE = re.compile(r"\[segfault fault_addr=(?P<fault_addr>0x[0-9a-fA-F]+) rip=(?P<rip>0x[0-9a-fA-F]+)\]")


def wave3_crash_mutations(body: str, fn_params: Sequence[tuple[str, str]]) -> list[InjectedBug]:
    """Single-line OOB / SIMD-tail / bad-pointer mutations likely to crash under `--stack-guard`."""
    lines = body.strip("\n").splitlines()
    defs: dict[str, tuple[int, str, str, list[str]]] = {}
    for i, ln in enumerate(lines):
        m = _DEF_RE.match(ln)
        if m:
            defs[m.group(1)] = (i, m.group(2), m.group(3), [a.strip() for a in m.group(4).split(",")])
    ptr_params = [n for n, t in fn_params if t == "ptr"]
    stored_bases: dict[int, str] = {}
    for ln in lines:
        sm = _STORE_RE.match(ln)
        if sm and sm.group(1) in defs:
            i, _, opc, args = defs[sm.group(1)]
            if (opc.startswith("elem_ptr.") or opc == "ptradd.ptr") and args[0] in ptr_params:
                stored_bases[i] = args[0]
    read_only = [p for p in ptr_params if p not in set(stored_bases.values())]
    muts: list[tuple[str, int, str, str]] = []
    for i, ln in enumerate(lines):
        m = _DEF_RE.match(ln)
        if not m:
            continue
        lhs, opc, args = m.group(1), m.group(3), [a.strip() for a in m.group(4).split(",")]
        ind = ln[: len(ln) - len(ln.lstrip())]
        # SIMD tail overrun: `%i8 = add %i, 8; ok = le %i8, %n`  ->  `ok = le %i, %n` (one vector too many)
        if opc == "le.i64" and args[0] in defs:
            _, _, dop, dargs = defs[args[0]]
            if dop == "add.i64" and dargs[1] in ("8:i64", "4:i64"):
                muts.append(("simd_tail_overrun", i, f"{ind}{lhs}: bool = le.i64 {dargs[0]}, {args[1]}", "vector bound uses start index"))
        # Loop bound overrun: `lt.i64 %k, %count` -> `le.i64` (one extra trip)
        if opc == "lt.i64" and not args[1].endswith(":i64"):
            muts.append(("loop_bound_overrun", i, f"{ind}{lhs}: bool = le.i64 {args[0]}, {args[1]}", "lt->le on a variable bound"))
        # Bad pointer: the store address is computed from a READ-ONLY input buffer
        if i in stored_bases and read_only:
            new = ln.replace(f" {stored_bases[i]},", f" {read_only[0]},", 1)
            muts.append(("bad_ptr_readonly_store", i, new, f"store base {stored_bases[i]}->{read_only[0]}"))
        # Stride overrun: f16 index scaled like f32 (or f32 like f64); hits the canary past the buffer
        if opc == "shl.i64" and len(args) == 2 and args[1] in ("1:i64", "2:i64"):
            wider = int(args[1].split(":")[0]) + 1
            muts.append(("stride_overrun", i, f"{ind}{lhs}: i64 = shl.i64 {args[0]}, {wider}:i64", f"byte stride x2 ({args[1]})"))
        if i in stored_bases and opc in ("elem_ptr.f32", "elem_ptr.i32"):
            muts.append(("stride_overrun", i, ln.replace(f" {opc} ", " elem_ptr.i64 ", 1), "4-byte elements addressed as 8-byte"))
        # Bad pointer: byte-offset shift far too large
        sm = re.fullmatch(r"([1-5]):i64", args[1]) if opc == "shl.i64" and len(args) == 2 else None
        if sm:
            muts.append(("bad_ptr_index_overflow", i, f"{ind}{lhs}: i64 = shl.i64 {args[0]}, {int(sm.group(1)) + 32}:i64", "shift +32"))
        # Bad pointer: the element index is used as an absolute address (base pointer lost)
        if opc.startswith("elem_ptr.") and len(args) == 2 and args[1].startswith("%") and defs.get(args[1], (0, "i64"))[1] == "i64":
            muts.append(("bad_ptr_lost_base", i, f"{ind}{lhs}: ptr = inttoptr.ptr {args[1]}", "index used as address"))
    out, seen = [], {body.strip("\n")}
    for kind, i, new, note in muts:
        nl = list(lines)
        nl[i] = new
        nb = "\n".join(nl)
        if nb not in seen:
            seen.add(nb)
            out.append(InjectedBug((kind,), nb, (i + 1,), (note,)))
    return out


def parse_crash_diagnostic(o: OracleSummary) -> tuple[str, dict[str, Any]] | None:
    """`("stack_smash" | "segfault", fields)` decoded from a real Wave-3 rich diagnostic, else None."""
    txt = o.compile_error or ""
    if o.reason == "run_fail_rc134" and (m := STACK_SMASH_RE.search(txt)):
        d: dict[str, Any] = m.groupdict()
        for k in ("buf_size", "smash_offset", "past"):
            d[k] = int(d[k])
        return "stack_smash", d
    if o.reason == "run_fail_rc139" and (m := SEGFAULT_RE.search(txt)):
        return "segfault", m.groupdict()
    return None


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3BuildStats:
    tasks_seen: int
    tasks_verified: int
    failed_tasks: tuple[str, ...]
    avg_line_reduction_pct: float
    fresh_rows: int
    opt_rows: int
    semantic_repair_rows: int
    rich_crash_rows: int
    rigpatch_rows: int
    full_repair_rows: int
    rich_stack_smash_rows: int
    rich_segfault_rows: int
    spirv_validated: int
    records_written: int
    system_prompt_mode: str


def _retag(rows: list[dict[str, Any]], system: str, curriculum: str) -> list[dict[str, Any]]:
    for r in rows:
        r["messages"][0]["content"] = system
        r["source_builder"] = r.get("curriculum")
        r["curriculum"] = curriculum
    return rows


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.exists() else []


def build_rich_crash_repair_rows(
    recs: Sequence[dict[str, Any]],
    *,
    evaluate_fn: EvalFn,
    system_prompt: str = SYSTEM_PROMPT_V3_WAVE3,
    per_kind_per_task: int = 1,
    styles: Sequence[str] = ("rigpatch", "full"),
    feedback_levels: Sequence[str] = ("L1_concise", "L2_slice_trace"),
    max_patch_lines_ratio: float = 0.5,
    max_workers: int = 2,
) -> list[dict[str, Any]]:
    """Repair rows whose failing parent crashes with a REAL Wave-3 `stack_smash` / `segfault` JSON."""
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(2, max_workers))) as pool:
        for rec in recs:
            assert_wave3_leak_free(rec)
            ref = rec["reference_body"].strip("\n")
            fn_params = tuple((p[0], p[1]) for p in rec["params"])
            cands = wave3_crash_mutations(ref, fn_params)
            results = list(pool.map(lambda c: evaluate_fn(rec, c.body), cands))
            kept: dict[str, int] = {}
            ref_alpha = _alpha_normalize_rig_body(ref, fn_params)
            for cand, (o, _) in zip(cands, results):
                crash = parse_crash_diagnostic(o) if o.compile_ok and not o.oracle_ok else None
                if crash is None or kept.get(crash[0], 0) >= per_kind_per_task:
                    continue
                if _alpha_normalize_rig_body(cand.body, fn_params) == ref_alpha:
                    continue
                if max_eval_similarity(rec, [cand.body])[0] >= EVAL_SIMILARITY_LIMIT:
                    continue
                kept[crash[0]] = kept.get(crash[0], 0) + 1
                lin = CandidateLineage(
                    task_id=rec["prob_id"], fn_name=rec["fn_name"], fn_params=fn_params,
                    baseline_body=rec["stub_body"], baseline_oracle=OracleSummary(compile_ok=True),
                    split="train", family=rec["family"],
                )
                node = lin.add_candidate("c0", cand.body, o, edit_mode="full_rewrite")
                for style in styles:
                    reply = (
                        _verified_patch_reply(cand.body, ref, fn_params, max_patch_lines_ratio)
                        if style == "rigpatch" else f"```rig\n{ref}\n```"
                    )
                    if reply is None:
                        continue
                    seen_diag: set[str] = set()
                    for level in feedback_levels:
                        lvl, diag = build_progressive_feedback(
                            _node_at_level(node, level), parent=lin.root, is_gpu=bool(rec.get("is_kernel")),
                            localized_patch=(style == "rigpatch"), profile_guided=True,
                        )
                        key = diag.split("\n\n", 1)[-1]
                        if key in seen_diag:
                            continue
                        seen_diag.add(key)
                        rows.append({
                            "curriculum": "wave3-rich-crash-repair",
                            "task_id": rec["prob_id"], "family": rec["family"], "fn_name": rec["fn_name"],
                            "split": "train",
                            "edit_style": "localized_patch" if style == "rigpatch" else "full_repair",
                            "feedback_level": lvl, "bug_kinds": list(cand.kinds), "bug_lines": list(cand.changed_lines),
                            "oracle_reason": o.reason, "crash_kind": crash[0], "crash_diag": crash[1],
                            "buggy_body": cand.body, "repair_oracle_ok": True,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": build_task_user_prompt(rec, cand.body, include_body=False) + "\n\n" + diag},
                                {"role": "assistant", "content": reply},
                            ],
                        })
    return rows


def build_wave3_sft_dataset(
    out_jsonl: Path,
    *,
    specs: Sequence[dict[str, Any]] | None = None,
    rigc_bin: Path | None = None,
    spirv_val_bin: str | None = None,
    system_prompt_mode: str = "wave3",
    max_workers: int = 2,
    semantic_bugs_per_task: int = 1,
    crash_per_kind_per_task: int = 1,
    seed: int = 20261204,
) -> Wave3BuildStats:
    """Verify every Wave-3 task on the real Wave-3 `rigc`, then emit fresh / opt / repair SFT rows."""
    if system_prompt_mode not in SYSTEM_PROMPTS:
        raise ValueError(f"system_prompt_mode must be one of {sorted(SYSTEM_PROMPTS)}")
    system = SYSTEM_PROMPTS[system_prompt_mode]
    workers = max(1, min(2, max_workers))
    recs = list(specs) if specs is not None else generate_wave3_specs(seed=seed)
    for r in recs:
        assert_wave3_leak_free(r)
    rb = resolve_wave3_rigc(rigc_bin)
    spv = spirv_val_bin or shutil.which("spirv-val")
    if any(r.get("is_kernel") for r in recs) and not spv:
        raise FileNotFoundError("spirv-val is required to validate the Wave-3 GPU kernel family")
    ev = make_rigc_evaluator(rb, spirv_val_bin=spv, measure_perf=False)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(lambda r: (ev(r, r["baseline_body"])[0], ev(r, r["reference_body"])[0]), recs))
    verified, failed, spv_ok = [], [], 0
    for r, (bo, ro) in zip(recs, res):
        gpu_ok = (not r.get("is_kernel")) or (bo.spirv_ok is True and ro.spirv_ok is True)
        if bo.oracle_ok and ro.oracle_ok and gpu_ok:
            verified.append(r)
            spv_ok += int(bool(r.get("is_kernel")))
        else:
            failed.append(f"{r['prob_id']}: base={bo.reason} ref={ro.reason}")

    rows: list[dict[str, Any]] = []
    for r in verified:  # (a) fresh Turn-1 gold rows
        rows.append({
            "curriculum": "wave3-fresh", "task_id": r["prob_id"], "family": r["family"], "fn_name": r["fn_name"],
            "split": "train", "edit_style": "fresh", "eval_similarity_max": r.get("eval_similarity_max"),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": build_task_user_prompt(r, r["stub_body"])},
                {"role": "assistant", "content": f"```rig\n{r['reference_body'].strip()}\n```"},
            ],
        })
    n_fresh = len(rows)
    with tempfile.TemporaryDirectory(prefix="wave3_sft_") as td:
        opt_p, sem_p = Path(td) / "opt.jsonl", Path(td) / "sem.jsonl"
        build_profile_guided_opt_sft_records(verified, opt_p, styles=("rigpatch", "rig"), seed=seed)  # (b)
        opt_rows = _retag(_read_jsonl(opt_p), system, "wave3-profile-opt")
        build_synthetic_semantic_repair_pairs(  # (c) semantic bugs
            verified, sem_p, evaluate_fn=ev, seed=seed, bugs_per_task=semantic_bugs_per_task, max_workers=workers,
        )
        sem_rows = _retag(_read_jsonl(sem_p), system, "wave3-semantic-repair")
    crash_rows = build_rich_crash_repair_rows(  # (c) rich crash repair
        verified, evaluate_fn=ev, system_prompt=system, per_kind_per_task=crash_per_kind_per_task, max_workers=workers,
    )
    rows += opt_rows + sem_rows + crash_rows
    repair = sem_rows + crash_rows
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    red = [100.0 * (1 - r["body_lines"] / r["baseline_lines"]) for r in verified]
    return Wave3BuildStats(
        tasks_seen=len(recs),
        tasks_verified=len(verified),
        failed_tasks=tuple(failed),
        avg_line_reduction_pct=round(statistics.fmean(red), 2) if red else 0.0,
        fresh_rows=n_fresh,
        opt_rows=len(opt_rows),
        semantic_repair_rows=len(sem_rows),
        rich_crash_rows=len(crash_rows),
        rigpatch_rows=sum(r["edit_style"] == "localized_patch" for r in repair),
        full_repair_rows=sum(r["edit_style"] == "full_repair" for r in repair),
        rich_stack_smash_rows=sum(r["crash_kind"] == "stack_smash" for r in crash_rows),
        rich_segfault_rows=sum(r["crash_kind"] == "segfault" for r in crash_rows),
        spirv_validated=spv_ok,
        records_written=len(rows),
        system_prompt_mode=system_prompt_mode,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-family", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--rigc", type=Path, default=None, help="Wave-3 rigc (default: $RIGC_WAVE3_BIN or the wave3 worktree)")
    ap.add_argument("--system-prompt-mode", choices=sorted(SYSTEM_PROMPTS), default="wave3")
    ap.add_argument("--workers", type=int, default=2, help="verification workers (capped at 2)")
    ap.add_argument("--stats-json", type=Path, default=None)
    a = ap.parse_args(argv)
    stats = build_wave3_sft_dataset(
        a.out, specs=generate_wave3_specs(per_family=a.per_family, seed=a.seed), rigc_bin=a.rigc,
        system_prompt_mode=a.system_prompt_mode, max_workers=a.workers, seed=a.seed,
    )
    js = json.dumps(dataclasses.asdict(stats), indent=2)
    if a.stats_json:
        a.stats_json.write_text(js + "\n", encoding="utf-8")
    print(js)
    return 0 if not stats.failed_tasks else 1


if __name__ == "__main__":
    sys.exit(main())
