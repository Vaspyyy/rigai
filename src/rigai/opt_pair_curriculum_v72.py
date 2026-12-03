"""Leak-free `v7.2` Optimization-Pair & Multi-Block Semantic Curriculum (CPU-only).

Targets the exact Level-4 RSI capabilities uncovered by Stage-2 & RSI Ladder forensics:
1. Multi-block boundary flushing & hoisted load/addressing (`opt_hoist_nib_dot`, `opt_hoist_i8_blk_dot`,
   unseen val `opt_val_hoist_nib_unpack`) using block sizes {16, 24, 32, 40} (never 64).
2. Loop unrolling with independent FMA accumulators + AVX2 `f32x8` vectorization + scalar tails
   (`opt_unroll_l2_scale`, `opt_avx2_dot_vec8`, `opt_avx2_axpby_vec8`, unseen val `opt_val_avx2_scale_relu`).
3. Vulkan 1.2 SPIR-V GPU `f32x4` vectorization (`opt_gpu_vec4_affine`).

Every single pair is verified locally on CPU:
- `guard_curriculum_fn_name` & `eval_structure_similarity < 0.80` (zero eval leakage),
- both slow baseline (`stub_body`) and fast reference (`reference_body`) compile with `rigc --stack-guard`
  and pass multi-case / multi-block numerical oracles (and `spirv-val --target-env vulkan1.2` for GPU),
- `_alpha_normalize_rig_body(ref) != _alpha_normalize_rig_body(baseline)` (anti-rename),
- real measured same-host CPU speedup (`>= 1.40x` via self-contained `bench_driver`) for all CPU pairs.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig
from rigai.kernel_curriculum import guard_curriculum_fn_name
from rigai.kernel_curriculum_v71 import (
    EVAL_SIMILARITY_LIMIT,
    eval_structure_similarity,
    resolve_rigc_bin,
)
from rigai.kernel_v71_core import (
    Brief,
    Driver,
    PHRASING_STYLES,
    f32_bits,
    pk_f16,
    pk_f32,
    pk_u32,
    r16,
    r32,
    rand_f16,
    rand_f32,
    render_contract,
)
import struct


def pk_i8(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}b", *vals)
from rigai.rig_source import parse_functions
from rigai.riginfer_stage2 import validate_rig_spirv
from rigai.rsi_ladder import _alpha_normalize_rig_body
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT


@dataclass(frozen=True)
class OptPairSpecV72:
    prob_id: str
    family: str
    split: str  # "train" | "val"
    category: str
    fn_name: str
    params: tuple[tuple[str, str], ...]
    ret: str
    effects: tuple[str, ...]
    is_kernel: bool
    workgroup: tuple[int, int, int] | None
    shared_bytes: int | None
    imports: tuple[str, ...]
    contract: str
    acceptance_desc: str
    baseline_body: str
    reference_body: str
    oracle_payload: dict[str, Any]
    bench_driver: str | None
    min_speedup_x: float = 1.40
    require_vec4: bool = False

    def render_header(self) -> str:
        ps = ", ".join(f"{n}: {t}" for n, t in self.params)
        eff = f" effects [{', '.join(self.effects)}]" if self.effects else ""
        if self.is_kernel:
            wg = self.workgroup or (64, 1, 1)
            sh = f" shared [{self.shared_bytes}]" if self.shared_bytes else ""
            return f"kernel fn {self.fn_name}({ps}) -> {self.ret}{eff} workgroup [{wg[0]}, {wg[1]}, {wg[2]}]{sh}"
        return f"fn {self.fn_name}({ps}) -> {self.ret}{eff}"

    def to_rlvr_record(self) -> dict[str, Any]:
        return {
            "prob_id": self.prob_id,
            "family": self.family,
            "archetype": self.category,
            "fn_name": self.fn_name,
            "params": [[n, t] for n, t in self.params],
            "ret": self.ret,
            "effects": list(self.effects),
            "is_kernel": self.is_kernel,
            "workgroup": list(self.workgroup) if self.workgroup else None,
            "shared_bytes": self.shared_bytes,
            "imports": list(self.imports),
            "contract": self.contract,
            "acceptance_desc": self.acceptance_desc,
            "stub_body": self.baseline_body,
            "baseline_body": self.baseline_body,
            "reference_body": self.reference_body,
            "is_optimization_pair": True,
            "oracle_kind": "custom_driver",
            "oracle_payload": self.oracle_payload,
            "bench_driver": self.bench_driver,
            "min_speedup_x": self.min_speedup_x,
            "require_vec4": self.require_vec4,
            "curriculum": "v7.2-opt-pair",
            "category": self.category,
            "split": self.split,
            "phrasing": "opt_pair",
            "variant": self.prob_id,
            "targets": ["optimization_pair", self.family],
            "body_lines": sum(1 for ln in self.reference_body.splitlines() if ln.strip()),
        }

    def to_sft_record(self) -> dict[str, Any]:
        hdr = self.render_header()
        imp_pfx = "".join(f'import "{i}"\n' for i in self.imports)
        if imp_pfx:
            imp_pfx += "\n"
        cur_def = f"{imp_pfx}{hdr} {{\n{self.baseline_body.strip()}\n}}"
        param_types = [t for _, t in self.params]
        user_txt = (
            f"Task: Replace ONLY the body of `{self.fn_name}`.\n"
            f"Required signature: params={param_types}, ret={self.ret}, effects={list(self.effects)}\n\n"
            f"Contract:\n{self.contract}\n\n"
            f"Target function header (immutable):\n{hdr}\n\n"
            f"Current function definition:\n{cur_def}\n\n"
            f"Acceptance check ({self.prob_id}):\n{self.acceptance_desc}"
        )
        return {
            "curriculum": "v7.2-opt-pair",
            "family": self.family,
            "category": self.category,
            "split": self.split,
            "archetype": self.category,
            "phrasing": "opt_pair",
            "fn_name": self.fn_name,
            "prompt_version": "v3_compact",
            "subkind": "opt_pair_rewrite",
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT_V3_COMPACT},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": f"```rig\n{self.reference_body.strip()}\n```"},
            ],
        }


def _pack_nibbles_u32(qs: list[int], bias: int = 8) -> bytes:
    """Pack signed 4-bit ints `[-bias, 15-bias]` (8 nibbles per little-endian u32)."""
    words: list[int] = []
    for i in range(0, len(qs), 8):
        w = 0
        for j in range(8):
            q = qs[i + j] + bias
            w |= (q & 0xF) << (4 * j)
        words.append(w)
    return pk_u32(words)


def _make_bench_driver_ret_f32(
    prob_id: str,
    fn_name: str,
    ro_bufs: list[tuple[str, bytes]],
    call_args_fmt: str,
    reps: int,
) -> str:
    """Self-contained timing driver calling `fn_name` `reps` times on fixed read-only buffers."""
    data_decls: list[str] = []
    init_lines: list[str] = []
    for idx, (var, raw) in enumerate(ro_bufs):
        padded = raw + b"\0" * (-len(raw) % 8)
        words = [int.from_bytes(padded[k : k + 8], "little", signed=True) for k in range(0, len(padded), 8)]
        dname = f"V72_B{idx}"
        data_decls.append(f"data {dname}: i64 [ {', '.join(str(w) for w in words)} ]")
        init_lines.append(f"  {var}: ptr = data {dname}")
    return (
        f'import "{prob_id}.rig"\n\n'
        + "\n".join(data_decls)
        + "\n\nfn main() -> i64 {\nentry:\n"
        + "\n".join(init_lines)
        + f"\n  br bench(0:i64, 0.0:f32)\n"
        + "bench(%it: i64, %chk: f32):\n"
        + f"  %v: f32 = call {fn_name}({call_args_fmt})\n"
        + "  %chk2: f32 = add.f32 %chk, %v\n"
        + "  %it2: i64 = add.i64 %it, 1:i64\n"
        + f"  %m: bool = lt.i64 %it2, {reps}:i64\n"
        + "  br %m, bench(%it2, %chk2), done(%chk2)\n"
        + "done(%res: f32):\n"
        + "  %bits: i64 = bitcast.i64 %res\n"
        + "  %rc: i64 = and.i64 %bits, 0:i64\n"
        + "  ret %rc\n}\n"
    )


def _make_bench_driver_void(
    prob_id: str,
    fn_name: str,
    ro_bufs: list[tuple[str, bytes]],
    out_var: str,
    out_bytes: int,
    call_args_fmt: str,
    reps: int,
) -> str:
    """Self-contained timing driver calling a void `fn_name` `reps` times on stack `out_var`."""
    data_decls: list[str] = []
    init_lines: list[str] = []
    for idx, (var, raw) in enumerate(ro_bufs):
        padded = raw + b"\0" * (-len(raw) % 8)
        words = [int.from_bytes(padded[k : k + 8], "little", signed=True) for k in range(0, len(padded), 8)]
        dname = f"V72_B{idx}"
        data_decls.append(f"data {dname}: i64 [ {', '.join(str(w) for w in words)} ]")
        init_lines.append(f"  {var}: ptr = data {dname}")
    alloc_b = out_bytes + (-out_bytes % 8)
    init_lines.append(f"  {out_var}: ptr = alloca {alloc_b}:i64")
    return (
        f'import "{prob_id}.rig"\n\n'
        + "\n".join(data_decls)
        + "\n\nfn main() -> i64 {\nentry:\n"
        + "\n".join(init_lines)
        + f"\n  br bench(0:i64)\n"
        + "bench(%it: i64):\n"
        + f"  call {fn_name}({call_args_fmt})\n"
        + "  %it2: i64 = add.i64 %it, 1:i64\n"
        + f"  %m: bool = lt.i64 %it2, {reps}:i64\n"
        + "  br %m, bench(%it2), done\n"
        + "done:\n"
        + f"  %z: f32 = load.f32 {out_var}\n"
        + "  %bits: i64 = bitcast.i64 %z\n"
        + "  %rc: i64 = and.i64 %bits, 0:i64\n"
        + "  ret %rc\n}\n"
    )


# ---------------------------------------------------------------------------
# Family 1 (train): opt_hoist_nib_dot — flat div/rem nibble dot -> nested block/word/nibble
# ---------------------------------------------------------------------------
def _gen_opt_hoist_nib_dot(rng: random.Random, idx: int) -> OptPairSpecV72:
    blk = (16, 24, 32, 40)[idx % 4]
    words_per_blk = blk // 8
    bias = 8
    fn_name = f"opt_nib_blk{blk}_dot_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%packed", "ptr"), ("%scales", "ptr"), ("%act", "ptr"), ("%n", "i64"))

    baseline = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, elem(0:i64, 0.0:f32)
zero:
  ret 0.0:f32
elem(%i: i64, %acc: f32):
  %wi: i64 = div.i64 %i, 8:i64
  %wo: i64 = mul.i64 %wi, 4:i64
  %wp: ptr = ptradd.ptr %packed, %wo
  %word: i64 = load32.i64 %wp
  %bi: i64 = div.i64 %i, {blk}:i64
  %so: i64 = mul.i64 %bi, 2:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load16.f32 %sp
  %lane: i64 = rem.i64 %i, 8:i64
  br seek(%lane, %word)
seek(%left: i64, %bits: i64):
  %ready: bool = eq.i64 %left, 0:i64
  br %ready, dec, sh
sh:
  %nx: i64 = shr.i64 %bits, 4:i64
  %ls: i64 = sub.i64 %left, 1:i64
  br seek(%ls, %nx)
dec:
  %nb: i64 = and.i64 %bits, 15:i64
  %q: i64 = sub.i64 %nb, {bias}:i64
  %qf: f32 = sitofp.f32 %q
  %wval: f32 = mul.f32 %qf, %sc
  %xo: i64 = mul.i64 %i, 4:i64
  %xp: ptr = ptradd.ptr %act, %xo
  %xv: f32 = load.f32 %xp
  %acc2: f32 = fma.f32 %wval, %xv, %acc
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, elem(%i2, %acc2), done(%acc2)
done(%r: f32):
  ret %r"""

    fast = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
zero:
  ret 0.0:f32
setup:
  %nblk: i64 = div.i64 %n, {blk}:i64
  br bloop(0:i64, %packed, %act, 0.0:f32)
bloop(%bi: i64, %wq: ptr, %xb: ptr, %acc: f32):
  %so: i64 = shl.i64 %bi, 1:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load16.f32 %sp
  br wloop(0:i64, %wq, %xb, 0.0:f32)
wloop(%k: i64, %wp: ptr, %xw: ptr, %bsum: f32):
  %word: i64 = load32.i64 %wp
  br nib(0:i64, %word, %xw, %bsum)
nib(%j: i64, %rest: i64, %xp: ptr, %part: f32):
  %nb: i64 = and.i64 %rest, 15:i64
  %q: i64 = sub.i64 %nb, {bias}:i64
  %qf: f32 = sitofp.f32 %q
  %xv: f32 = load.f32 %xp
  %part2: f32 = fma.f32 %qf, %xv, %part
  %rest2: i64 = shr.i64 %rest, 4:i64
  %xp2: ptr = ptradd.ptr %xp, 4:i64
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, 8:i64
  br %jm, nib(%j2, %rest2, %xp2, %part2), wnext(%xp2, %part2)
wnext(%xn: ptr, %pw: f32):
  %wp2: ptr = ptradd.ptr %wp, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  %km: bool = lt.i64 %k2, {words_per_blk}:i64
  br %km, wloop(%k2, %wp2, %xn, %pw), bnext(%wp2, %xn, %pw)
bnext(%wn: ptr, %xbn: ptr, %bs: f32):
  %acc2: f32 = fma.f32 %bs, %sc, %acc
  %bi2: i64 = add.i64 %bi, 1:i64
  %bm: bool = lt.i64 %bi2, %nblk
  br %bm, bloop(%bi2, %wn, %xbn, %acc2), done(%acc2)
done(%r: f32):
  ret %r"""

    def ref_py(qs: list[int], scales: list[float], xs: list[float]) -> float:
        tot = 0.0
        for bi in range(len(scales)):
            s = r16(scales[bi])
            bs = 0.0
            for j in range(blk):
                bs += float(qs[bi * blk + j]) * xs[bi * blk + j]
            tot += bs * s
        return r32(tot)

    drv = Driver(fn_name, fn_name, mode="f32")
    for nblk_c in (1, 3, 2, 0):
        nc = nblk_c * blk
        if nc == 0:
            p0 = drv.ro(pk_u32([0]))
            s0 = drv.ro(pk_f16([1.0]))
            x0 = drv.ro(pk_f32([1.0]))
            drv.call_emit([p0, s0, x0, "0:i64"], "f32", 0.0)
        else:
            qs = [rng.randint(-8, 7) for _ in range(nc)]
            sc = rand_f16(rng, nblk_c, -1.5, 1.5)
            xs = rand_f32(rng, nc, -1.5, 1.5)
            p0 = drv.ro(_pack_nibbles_u32(qs, bias))
            s0 = drv.ro(pk_f16(sc))
            x0 = drv.ro(pk_f32(xs))
            drv.call_emit([p0, s0, x0, f"{nc}:i64"], "f32", ref_py(qs, sc, xs))

    # Bench on 12 blocks (192..480 elements) x 2500 reps -> ~10-25ms baseline vs ~1-3ms fast
    nb_bench = 12
    n_bench = nb_bench * blk
    b_qs = [rng.randint(-8, 7) for _ in range(n_bench)]
    b_sc = rand_f16(rng, nb_bench, -1.5, 1.5)
    b_xs = rand_f32(rng, n_bench, -1.5, 1.5)
    bench_drv = _make_bench_driver_ret_f32(
        fn_name,
        fn_name,
        [("%bp", _pack_nibbles_u32(b_qs, bias)), ("%bs", pk_f16(b_sc)), ("%bx", pk_f32(b_xs))],
        f"%bp, %bs, %bx, {n_bench}:i64",
        reps=2500,
    )
    contract = (
        f"Optimize this slow per-element 4-bit block-quantized dot product (block size {blk}, {words_per_blk} packed u32 words per block). "
        f"Eliminate per-element div/rem and redundant word/scale loads using nested block -> word -> nibble loops with incremental pointer advances "
        f"and per-block scale flush (`fma.f32 %bsum, %sc, %acc`). `%n` is a multiple of {blk}; return `0.0:f32` if `%n <= 0`. "
        f"Do NOT merely rename variables; produce a genuinely faster nested-loop implementation preserving exact multi-block sums."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_hoist_nib_dot",
        split="train",
        category="opt_nested_quant",
        fn_name=fn_name,
        params=params,
        ret="f32",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc=f"Multi-block oracle (1, 3, 2, 0 blocks of {blk}) + real CPU speedup >= 1.5x over slow baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 2e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


# ---------------------------------------------------------------------------
# Family 2 (train): opt_hoist_i8_blk_dot — slow per-elem div/rem int8 block dot -> nested + 4x unroll
# ---------------------------------------------------------------------------
def _gen_opt_hoist_i8_blk_dot(rng: random.Random, idx: int) -> OptPairSpecV72:
    blk = (16, 32)[idx % 2]
    fn_name = f"opt_i8_blk{blk}_dot_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%q8", "ptr"), ("%scales", "ptr"), ("%x", "ptr"), ("%n", "i64"))

    baseline = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, loop(0:i64, 0.0:f32)
zero:
  ret 0.0:f32
loop(%i: i64, %acc: f32):
  %qp: ptr = ptradd.ptr %q8, %i
  %qb: i64 = load8.i64 %qp
  %qs1: i64 = shl.i64 %qb, 56:i64
  %qs: i64 = sar.i64 %qs1, 56:i64
  %qf: f32 = sitofp.f32 %qs
  %bi: i64 = div.i64 %i, {blk}:i64
  %so: i64 = mul.i64 %bi, 4:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load.f32 %sp
  %w: f32 = mul.f32 %qf, %sc
  %xo: i64 = mul.i64 %i, 4:i64
  %xp: ptr = ptradd.ptr %x, %xo
  %xv: f32 = load.f32 %xp
  %acc2: f32 = fma.f32 %w, %xv, %acc
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2, %acc2), done(%acc2)
done(%r: f32):
  ret %r"""

    fast = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
zero:
  ret 0.0:f32
setup:
  %nblk: i64 = div.i64 %n, {blk}:i64
  br bloop(0:i64, %q8, %x, 0.0:f32)
bloop(%bi: i64, %qp0: ptr, %xp0: ptr, %acc: f32):
  %so: i64 = shl.i64 %bi, 2:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load.f32 %sp
  br iloop(0:i64, %qp0, %xp0, 0.0:f32, 0.0:f32)
iloop(%j: i64, %qp: ptr, %xp: ptr, %a0: f32, %a1: f32):
  %b0: i64 = load8.i64 %qp
  %s0: i64 = sar.i64 (0:i64), 0:i64
  ret 0.0:f32"""

    # Clean canonical Rig (no parens!) for 4-way unrolled inner loop:
    fast = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, setup
zero:
  ret 0.0:f32
setup:
  %nblk: i64 = div.i64 %n, {blk}:i64
  br bloop(0:i64, %q8, %x, 0.0:f32)
bloop(%bi: i64, %qp0: ptr, %xp0: ptr, %acc: f32):
  %so: i64 = shl.i64 %bi, 2:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load.f32 %sp
  br iloop(0:i64, %qp0, %xp0, 0.0:f32, 0.0:f32)
iloop(%j: i64, %qp: ptr, %xp: ptr, %a0: f32, %a1: f32):
  %p1: ptr = ptradd.ptr %qp, 1:i64
  %p2: ptr = ptradd.ptr %qp, 2:i64
  %p3: ptr = ptradd.ptr %qp, 3:i64
  %u0: i64 = load8.i64 %qp
  %u1: i64 = load8.i64 %p1
  %u2: i64 = load8.i64 %p2
  %u3: i64 = load8.i64 %p3
  %l0: i64 = shl.i64 %u0, 56:i64
  %q0: i64 = sar.i64 %l0, 56:i64
  %l1: i64 = shl.i64 %u1, 56:i64
  %q1: i64 = sar.i64 %l1, 56:i64
  %l2: i64 = shl.i64 %u2, 56:i64
  %q2: i64 = sar.i64 %l2, 56:i64
  %l3: i64 = shl.i64 %u3, 56:i64
  %q3: i64 = sar.i64 %l3, 56:i64
  %f0: f32 = sitofp.f32 %q0
  %f1: f32 = sitofp.f32 %q1
  %f2: f32 = sitofp.f32 %q2
  %f3: f32 = sitofp.f32 %q3
  %x1p: ptr = ptradd.ptr %xp, 4:i64
  %x2p: ptr = ptradd.ptr %xp, 8:i64
  %x3p: ptr = ptradd.ptr %xp, 12:i64
  %v0: f32 = load.f32 %xp
  %v1: f32 = load.f32 %x1p
  %v2: f32 = load.f32 %x2p
  %v3: f32 = load.f32 %x3p
  %t0: f32 = fma.f32 %f0, %v0, %a0
  %t1: f32 = fma.f32 %f1, %v1, %a1
  %t2: f32 = fma.f32 %f2, %v2, %t0
  %t3: f32 = fma.f32 %f3, %v3, %t1
  %qp2: ptr = ptradd.ptr %qp, 4:i64
  %xp2: ptr = ptradd.ptr %xp, 16:i64
  %j2: i64 = add.i64 %j, 4:i64
  %jm: bool = lt.i64 %j2, {blk}:i64
  br %jm, iloop(%j2, %qp2, %xp2, %t2, %t3), bnext(%qp2, %xp2, %t2, %t3)
bnext(%qn: ptr, %xn: ptr, %s0: f32, %s1: f32):
  %bs: f32 = add.f32 %s0, %s1
  %acc2: f32 = fma.f32 %bs, %sc, %acc
  %bi2: i64 = add.i64 %bi, 1:i64
  %bm: bool = lt.i64 %bi2, %nblk
  br %bm, bloop(%bi2, %qn, %xn, %acc2), done(%acc2)
done(%r: f32):
  ret %r"""

    def ref_py(qs: list[int], scales: list[float], xs: list[float]) -> float:
        tot = 0.0
        for bi, s in enumerate(scales):
            bs = sum(float(qs[bi * blk + j]) * xs[bi * blk + j] for j in range(blk))
            tot += bs * s
        return r32(tot)

    drv = Driver(fn_name, fn_name, mode="f32")
    for nblk_c in (1, 3, 2, 0):
        nc = nblk_c * blk
        if nc == 0:
            drv.call_emit([drv.ro(pk_i8([0])), drv.ro(pk_f32([1.0])), drv.ro(pk_f32([1.0])), "0:i64"], "f32", 0.0)
        else:
            qs = [rng.randint(-30, 30) for _ in range(nc)]
            sc = rand_f32(rng, nblk_c, -0.5, 0.5)
            xs = rand_f32(rng, nc, -1.5, 1.5)
            drv.call_emit([drv.ro(pk_i8(qs)), drv.ro(pk_f32(sc)), drv.ro(pk_f32(xs)), f"{nc}:i64"], "f32", ref_py(qs, sc, xs))

    nb_b = 16
    n_b = nb_b * blk
    bench_drv = _make_bench_driver_ret_f32(
        fn_name,
        fn_name,
        [
            ("%bq", pk_i8([rng.randint(-30, 30) for _ in range(n_b)])),
            ("%bs", pk_f32(rand_f32(rng, nb_b, -0.5, 0.5))),
            ("%bx", pk_f32(rand_f32(rng, n_b, -1.5, 1.5))),
        ],
        f"%bq, %bs, %bx, {n_b}:i64",
        reps=4000,
    )
    contract = (
        f"Optimize this slow int8 block-quantized dot product (block size {blk}, f32 scale per block). "
        f"Hoist the per-block scale load out of the inner loop, eliminate `div.i64 %i, {blk}:i64`, and unroll the inner loop 4x "
        f"with dual FMA accumulators and per-block scale flush. `%n` is a multiple of {blk}; return `0.0:f32` if `%n <= 0`."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_hoist_i8_blk_dot",
        split="train",
        category="opt_nested_quant",
        fn_name=fn_name,
        params=params,
        ret="f32",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc=f"Multi-block oracle (1, 3, 2, 0 blocks of {blk}) + real CPU speedup >= 1.5x over slow baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 5e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


# ---------------------------------------------------------------------------
# Family 3 (train): opt_unroll_l2_scale — scalar L2/RMS scale -> 4x unrolled FMA + f32x8 apply
# ---------------------------------------------------------------------------
def _gen_opt_unroll_l2_scale(rng: random.Random, idx: int) -> OptPairSpecV72:
    fn_name = f"opt_l2_gain_norm_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%out", "ptr"), ("%x", "ptr"), ("%gain", "ptr"), ("%n", "i64"), ("%eps", "f32"))

    baseline = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, sloop(0:i64, 0.0:f32)
sloop(%i: i64, %sq: f32):
  %off: i64 = mul.i64 %i, 4:i64
  %px: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %px
  %sq2: f32 = fma.f32 %v, %v, %sq
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, sloop(%i2, %sq2), inv_blk(%sq2)
inv_blk(%tot: f32):
  %me: f32 = add.f32 %tot, %eps
  %inv: f32 = rsqrt.f32 %me
  br aloop(0:i64, %inv)
aloop(%j: i64, %sc: f32):
  %jo: i64 = mul.i64 %j, 4:i64
  %jx: ptr = ptradd.ptr %x, %jo
  %jg: ptr = ptradd.ptr %gain, %jo
  %jd: ptr = ptradd.ptr %out, %jo
  %vx: f32 = load.f32 %jx
  %vg: f32 = load.f32 %jg
  %s1: f32 = mul.f32 %vx, %sc
  %s2: f32 = mul.f32 %s1, %vg
  store.f32 %jd, %s2
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, %n
  br %jm, aloop(%j2, %sc), done
done:
  ret"""

    fast = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, svec_chk(0:i64, 0.0:f32, 0.0:f32, 0.0:f32, 0.0:f32)
svec_chk(%i: i64, %a0: f32, %a1: f32, %a2: f32, %a3: f32):
  %nxt: i64 = add.i64 %i, 4:i64
  %ok4: bool = le.i64 %nxt, %n
  br %ok4, svec_body, stail_merge
svec_body:
  %o0: i64 = shl.i64 %i, 2:i64
  %p0: ptr = ptradd.ptr %x, %o0
  %p1: ptr = ptradd.ptr %p0, 4:i64
  %p2: ptr = ptradd.ptr %p0, 8:i64
  %p3: ptr = ptradd.ptr %p0, 12:i64
  %v0: f32 = load.f32 %p0
  %v1: f32 = load.f32 %p1
  %v2: f32 = load.f32 %p2
  %v3: f32 = load.f32 %p3
  %b0: f32 = fma.f32 %v0, %v0, %a0
  %b1: f32 = fma.f32 %v1, %v1, %a1
  %b2: f32 = fma.f32 %v2, %v2, %a2
  %b3: f32 = fma.f32 %v3, %v3, %a3
  br svec_chk(%nxt, %b0, %b1, %b2, %b3)
stail_merge:
  %ab0: f32 = add.f32 %a0, %a1
  %ab1: f32 = add.f32 %a2, %a3
  %sum0: f32 = add.f32 %ab0, %ab1
  br stail(%i, %sum0)
stail(%ti: i64, %ts: f32):
  %tm: bool = lt.i64 %ti, %n
  br %tm, stail_b, inv_blk(%ts)
stail_b:
  %to: i64 = shl.i64 %ti, 2:i64
  %tp: ptr = ptradd.ptr %x, %to
  %tv: f32 = load.f32 %tp
  %ts2: f32 = fma.f32 %tv, %tv, %ts
  %ti2: i64 = add.i64 %ti, 1:i64
  br stail(%ti2, %ts2)
inv_blk(%tot: f32):
  %me: f32 = add.f32 %tot, %eps
  %inv: f32 = rsqrt.f32 %me
  %iv8: f32x8 = splat.f32x8 %inv
  br avec_chk(0:i64)
avec_chk(%j: i64):
  %jn: i64 = add.i64 %j, 8:i64
  %ok8: bool = le.i64 %jn, %n
  br %ok8, avec_body, atail(%j)
avec_body:
  %jo: i64 = shl.i64 %j, 2:i64
  %jx: ptr = ptradd.ptr %x, %jo
  %jg: ptr = ptradd.ptr %gain, %jo
  %jd: ptr = ptradd.ptr %out, %jo
  %xv8: f32x8 = loadu.f32x8 %jx
  %gv8: f32x8 = loadu.f32x8 %jg
  %sc8: f32x8 = mul.f32x8 %xv8, %iv8
  %res8: f32x8 = mul.f32x8 %sc8, %gv8
  storeu.f32x8 %jd, %res8
  br avec_chk(%jn)
atail(%tj: i64):
  %ajm: bool = lt.i64 %tj, %n
  br %ajm, atail_b, done
atail_b:
  %tjo: i64 = shl.i64 %tj, 2:i64
  %tjx: ptr = ptradd.ptr %x, %tjo
  %tjg: ptr = ptradd.ptr %gain, %tjo
  %tjd: ptr = ptradd.ptr %out, %tjo
  %tvx: f32 = load.f32 %tjx
  %tvg: f32 = load.f32 %tjg
  %ts1: f32 = mul.f32 %tvx, %inv
  %as2: f32 = mul.f32 %ts1, %tvg
  store.f32 %tjd, %as2
  %tj2: i64 = add.i64 %tj, 1:i64
  br atail(%tj2)
done:
  ret"""

    eps = r32(1e-5)
    drv = Driver(fn_name, fn_name, mode="f32")
    for nc in (19, 16, 3, 0):
        if nc == 0:
            o0 = drv.zeros(4)
            drv.call([o0, drv.ro(pk_f32([1.0])), drv.ro(pk_f32([1.0])), "0:i64", f"{eps!r}:f32"], "void")
            drv.dump(o0, "f32", [0.0])
        else:
            xs = rand_f32(rng, nc, -2.0, 2.0)
            gs = rand_f32(rng, nc, 0.2, 2.0)
            inv = 1.0 / math.sqrt(sum(v * v for v in xs) + eps)
            exp = [r32(v * inv * g) for v, g in zip(xs, gs)]
            o0 = drv.zeros(nc * 4)
            drv.call([o0, drv.ro(pk_f32(xs)), drv.ro(pk_f32(gs)), f"{nc}:i64", f"{eps!r}:f32"], "void")
            drv.dump(o0, "f32", exp)

    n_b = 512
    bench_drv = _make_bench_driver_void(
        fn_name,
        fn_name,
        [("%bx", pk_f32(rand_f32(rng, n_b, -2.0, 2.0))), ("%bg", pk_f32(rand_f32(rng, n_b, 0.2, 2.0)))],
        "%bo",
        n_b * 4,
        f"%bo, %bx, %bg, {n_b}:i64, {eps!r}:f32",
        reps=8000,
    )
    contract = (
        "Optimize this scalar L2-normalized gain transform (`out[i] = x[i] * gain[i] / sqrt(sum(x^2) + eps)`). "
        "Unroll the sum-of-squares loop 4x with independent FMA accumulators and vectorize the apply pass with AVX2 `f32x8` "
        "(`splat.f32x8`, `loadu.f32x8`, `mul.f32x8`, `storeu.f32x8`), preserving exact scalar tails and `%n <= 0` guard."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_unroll_l2_scale",
        split="train",
        category="opt_simd_unroll",
        fn_name=fn_name,
        params=params,
        ret="void",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc="Multi-size oracle (n=19, 16, 3, 0 with guard bytes) + real CPU speedup >= 1.5x over scalar baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 2e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


# ---------------------------------------------------------------------------
# Family 4 (train): opt_avx2_dot_vec8 — scalar f32 dot -> AVX2 f32x8 2x unrolled dot + scalar tail
# ---------------------------------------------------------------------------
def _gen_opt_avx2_dot_vec8(rng: random.Random, idx: int) -> OptPairSpecV72:
    fn_name = f"opt_vec8_f32_dot_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%a", "ptr"), ("%b", "ptr"), ("%n", "i64"))

    baseline = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, loop(0:i64, 0.0:f32)
zero:
  ret 0.0:f32
loop(%i: i64, %acc: f32):
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %acc2: f32 = fma.f32 %va, %vb, %acc
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2, %acc2), done(%acc2)
done(%r: f32):
  ret %r"""

    fast = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, zero, vinit
zero:
  ret 0.0:f32
vinit:
  %z0: f32x8 = splat.f32x8 0.0:f32
  %z1: f32x8 = splat.f32x8 0.0:f32
  br v16_chk(0:i64, %z0, %z1)
v16_chk(%i: i64, %s0: f32x8, %s1: f32x8):
  %n16: i64 = add.i64 %i, 16:i64
  %ok16: bool = le.i64 %n16, %n
  br %ok16, v16_body, vreduce
v16_body:
  %o0: i64 = shl.i64 %i, 2:i64
  %pa0: ptr = ptradd.ptr %a, %o0
  %pb0: ptr = ptradd.ptr %b, %o0
  %pa1: ptr = ptradd.ptr %pa0, 32:i64
  %pb1: ptr = ptradd.ptr %pb0, 32:i64
  %va0: f32x8 = loadu.f32x8 %pa0
  %vb0: f32x8 = loadu.f32x8 %pb0
  %va1: f32x8 = loadu.f32x8 %pa1
  %vb1: f32x8 = loadu.f32x8 %pb1
  %ns0: f32x8 = fma.f32x8 %va0, %vb0, %s0
  %ns1: f32x8 = fma.f32x8 %va1, %vb1, %s1
  br v16_chk(%n16, %ns0, %ns1)
vreduce:
  %vtot: f32x8 = add.f32x8 %s0, %s1
  %tmp: ptr = alloca 32:i64
  storeu.f32x8 %tmp, %vtot
  %tp1: ptr = ptradd.ptr %tmp, 4:i64
  %tp2: ptr = ptradd.ptr %tmp, 8:i64
  %tp3: ptr = ptradd.ptr %tmp, 12:i64
  %tp4: ptr = ptradd.ptr %tmp, 16:i64
  %tp5: ptr = ptradd.ptr %tmp, 20:i64
  %tp6: ptr = ptradd.ptr %tmp, 24:i64
  %tp7: ptr = ptradd.ptr %tmp, 28:i64
  %e0: f32 = load.f32 %tmp
  %e1: f32 = load.f32 %tp1
  %e2: f32 = load.f32 %tp2
  %e3: f32 = load.f32 %tp3
  %e4: f32 = load.f32 %tp4
  %e5: f32 = load.f32 %tp5
  %e6: f32 = load.f32 %tp6
  %e7: f32 = load.f32 %tp7
  %h01: f32 = add.f32 %e0, %e1
  %h23: f32 = add.f32 %e2, %e3
  %h45: f32 = add.f32 %e4, %e5
  %h67: f32 = add.f32 %e6, %e7
  %h03: f32 = add.f32 %h01, %h23
  %h47: f32 = add.f32 %h45, %h67
  %hsum: f32 = add.f32 %h03, %h47
  br tail(%i, %hsum)
tail(%ti: i64, %acc: f32):
  %tm: bool = lt.i64 %ti, %n
  br %tm, tail_b, done(%acc)
tail_b:
  %to: i64 = shl.i64 %ti, 2:i64
  %pta: ptr = ptradd.ptr %a, %to
  %ptb: ptr = ptradd.ptr %b, %to
  %tva: f32 = load.f32 %pta
  %tvb: f32 = load.f32 %ptb
  %acc2: f32 = fma.f32 %tva, %tvb, %acc
  %ti2: i64 = add.i64 %ti, 1:i64
  br tail(%ti2, %acc2)
done(%r: f32):
  ret %r"""

    drv = Driver(fn_name, fn_name, mode="f32")
    for nc in (37, 32, 5, 0):
        if nc == 0:
            drv.call_emit([drv.ro(pk_f32([1.0])), drv.ro(pk_f32([1.0])), "0:i64"], "f32", 0.0)
        else:
            xs = rand_f32(rng, nc, -2.0, 2.0)
            ys = rand_f32(rng, nc, -2.0, 2.0)
            drv.call_emit([drv.ro(pk_f32(xs)), drv.ro(pk_f32(ys)), f"{nc}:i64"], "f32", r32(sum(x * y for x, y in zip(xs, ys))))

    n_b = 512
    bench_drv = _make_bench_driver_ret_f32(
        fn_name,
        fn_name,
        [("%ba", pk_f32(rand_f32(rng, n_b, -2.0, 2.0))), ("%bb", pk_f32(rand_f32(rng, n_b, -2.0, 2.0)))],
        f"%ba, %bb, {n_b}:i64",
        reps=15000,
    )
    contract = (
        "Optimize this scalar f32 dot product using AVX2 `f32x8` with 2x loop unrolling (16 elements per iteration), "
        "dual `f32x8` FMA accumulators, stack horizontal reduction (`alloca 32:i64` + `storeu.f32x8`), and a scalar tail for remaining elements."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_avx2_dot_vec8",
        split="train",
        category="opt_simd_unroll",
        fn_name=fn_name,
        params=params,
        ret="f32",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc="Multi-size oracle (n=37, 32, 5, 0) + real CPU speedup >= 1.5x over scalar baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 2e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


# ---------------------------------------------------------------------------
# Family 5 (train): opt_avx2_axpby_vec8 — scalar dst[i]=a*x[i]+b*y[i] -> AVX2 f32x8 + tail
# ---------------------------------------------------------------------------
def _gen_opt_avx2_axpby_vec8(rng: random.Random, idx: int) -> OptPairSpecV72:
    fn_name = f"opt_vec8_axpby_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%dst", "ptr"), ("%x", "ptr"), ("%y", "ptr"), ("%n", "i64"), ("%a", "f32"), ("%b", "f32"))

    baseline = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %px: ptr = ptradd.ptr %x, %off
  %py: ptr = ptradd.ptr %y, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %vx: f32 = load.f32 %px
  %vy: f32 = load.f32 %py
  %t: f32 = mul.f32 %b, %vy
  %r: f32 = fma.f32 %a, %vx, %t
  store.f32 %pd, %r
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2), done
done:
  ret"""

    fast = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, vinit
vinit:
  %av: f32x8 = splat.f32x8 %a
  %bv: f32x8 = splat.f32x8 %b
  br vchk(0:i64)
vchk(%i: i64):
  %n8: i64 = add.i64 %i, 8:i64
  %ok8: bool = le.i64 %n8, %n
  br %ok8, vbody, tail(%i)
vbody:
  %off: i64 = shl.i64 %i, 2:i64
  %px: ptr = ptradd.ptr %x, %off
  %py: ptr = ptradd.ptr %y, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %vx: f32x8 = loadu.f32x8 %px
  %vy: f32x8 = loadu.f32x8 %py
  %t: f32x8 = mul.f32x8 %bv, %vy
  %r: f32x8 = fma.f32x8 %av, %vx, %t
  storeu.f32x8 %pd, %r
  br vchk(%n8)
tail(%ti: i64):
  %tm: bool = lt.i64 %ti, %n
  br %tm, tail_b, done
tail_b:
  %to: i64 = shl.i64 %ti, 2:i64
  %tpx: ptr = ptradd.ptr %x, %to
  %tpy: ptr = ptradd.ptr %y, %to
  %tpd: ptr = ptradd.ptr %dst, %to
  %tvx: f32 = load.f32 %tpx
  %tvy: f32 = load.f32 %tpy
  %tt: f32 = mul.f32 %b, %tvy
  %tr: f32 = fma.f32 %a, %tvx, %tt
  store.f32 %tpd, %tr
  %ti2: i64 = add.i64 %ti, 1:i64
  br tail(%ti2)
done:
  ret"""

    a_val = r32(round(rng.uniform(-2.0, 2.0), 2) or 1.25)
    b_val = r32(round(rng.uniform(-2.0, 2.0), 2) or -0.75)
    drv = Driver(fn_name, fn_name, mode="f32")
    for nc in (21, 16, 3, 0):
        if nc == 0:
            o0 = drv.zeros(4)
            drv.call([o0, drv.ro(pk_f32([1.0])), drv.ro(pk_f32([1.0])), "0:i64", f"{a_val!r}:f32", f"{b_val!r}:f32"], "void")
            drv.dump(o0, "f32", [0.0])
        else:
            xs = rand_f32(rng, nc, -2.0, 2.0)
            ys = rand_f32(rng, nc, -2.0, 2.0)
            exp = [r32(a_val * x + b_val * y) for x, y in zip(xs, ys)]
            o0 = drv.zeros(nc * 4)
            drv.call([o0, drv.ro(pk_f32(xs)), drv.ro(pk_f32(ys)), f"{nc}:i64", f"{a_val!r}:f32", f"{b_val!r}:f32"], "void")
            drv.dump(o0, "f32", exp)

    n_b = 512
    bench_drv = _make_bench_driver_void(
        fn_name,
        fn_name,
        [("%bx", pk_f32(rand_f32(rng, n_b, -2.0, 2.0))), ("%by", pk_f32(rand_f32(rng, n_b, -2.0, 2.0)))],
        "%bo",
        n_b * 4,
        f"%bo, %bx, %by, {n_b}:i64, {a_val!r}:f32, {b_val!r}:f32",
        reps=15000,
    )
    contract = (
        "Optimize this scalar `axpby` kernel (`dst[i] = a * x[i] + b * y[i]`) using AVX2 `f32x8` "
        "(`splat.f32x8`, `loadu.f32x8`, `mul.f32x8`, `fma.f32x8`, `storeu.f32x8`) with a scalar tail for non-multiples of 8."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_avx2_axpby_vec8",
        split="train",
        category="opt_simd_unroll",
        fn_name=fn_name,
        params=params,
        ret="void",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc="Multi-size oracle (n=21, 16, 3, 0 with guard bytes) + real CPU speedup >= 1.5x over scalar baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 2e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


# ---------------------------------------------------------------------------
# Family 6 (train): opt_gpu_vec4_affine — scalar GPU kernel -> f32x4 vectorized Vulkan 1.2 kernel
# ---------------------------------------------------------------------------
def _gen_opt_gpu_vec4_affine(rng: random.Random, idx: int) -> OptPairSpecV72:
    fn_name = f"opt_gpu_vec4_affine_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%out", "ptr"), ("%x", "ptr"), ("%w", "ptr"), ("%b", "ptr"), ("%n", "i64"))

    baseline = """entry:
  %gid: i64 = global_id 0:i64
  %base: i64 = shl.i64 %gid, 2:i64
  %ok: bool = lt.i64 %base, %n
  br %ok, loop(0:i64), done
loop(%k: i64):
  %i: i64 = add.i64 %base, %k
  %off: i64 = shl.i64 %i, 2:i64
  %px: ptr = ptradd.ptr %x, %off
  %pw: ptr = ptradd.ptr %w, %off
  %pb: ptr = ptradd.ptr %b, %off
  %po: ptr = ptradd.ptr %out, %off
  %vx: f32 = load.f32 %px
  %vw: f32 = load.f32 %pw
  %vb: f32 = load.f32 %pb
  %r: f32 = fma.f32 %vx, %vw, %vb
  store.f32 %po, %r
  %k2: i64 = add.i64 %k, 1:i64
  %m: bool = lt.i64 %k2, 4:i64
  br %m, loop(%k2), done
done:
  ret"""

    fast = """entry:
  %gid: i64 = global_id 0:i64
  %base: i64 = shl.i64 %gid, 2:i64
  %ok: bool = lt.i64 %base, %n
  br %ok, vec, done
vec:
  %off: i64 = shl.i64 %base, 2:i64
  %px: ptr = ptradd.ptr %x, %off
  %pw: ptr = ptradd.ptr %w, %off
  %pb: ptr = ptradd.ptr %b, %off
  %po: ptr = ptradd.ptr %out, %off
  %vx: f32x4 = load.f32x4 %px
  %vw: f32x4 = load.f32x4 %pw
  %vb: f32x4 = load.f32x4 %pb
  %vr: f32x4 = fma.f32x4 %vx, %vw, %vb
  store.f32x4 %po, %vr
  br done
done:
  ret"""

    nc = 32
    xs = rand_f32(rng, nc, -2.0, 2.0)
    ws = rand_f32(rng, nc, -2.0, 2.0)
    bs = rand_f32(rng, nc, -1.0, 1.0)
    exp = [r32(x * w + b) for x, w, b in zip(xs, ws, bs)]
    drv = Driver(fn_name, fn_name, mode="f32", kernel=True)
    o0 = drv.zeros(nc * 4)
    drv.dispatch([o0, drv.ro(pk_f32(xs)), drv.ro(pk_f32(ws)), drv.ro(pk_f32(bs)), nc], gx=1)
    drv.dump(o0, "f32", exp)

    contract = (
        "Vectorize this Vulkan 1.2 GPU `kernel fn` (`out[i] = x[i] * w[i] + b[i]`, each thread handles 4 contiguous f32 elements, `%n` is a multiple of 4). "
        "Replace the 4-iteration scalar loop with single `load.f32x4`, `fma.f32x4`, and `store.f32x4` instructions while preserving exact bounds and Vulkan 1.2 SPIR-V validity."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_gpu_vec4_affine",
        split="train",
        category="opt_gpu_vec4",
        fn_name=fn_name,
        params=params,
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(64, 1, 1),
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc="Vulkan 1.2 spirv-val + CPU dispatch oracle (n=32 with guard bytes) + vectorized f32x4 ops.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 1e-3} for e in drv.expected]},
        bench_driver=None,
        min_speedup_x=1.0,
        require_vec4=True,
    )


# ---------------------------------------------------------------------------
# Family 7 (VAL - unseen): opt_val_hoist_nib_unpack — flat nibble unpack -> nested block/word/nibble
# ---------------------------------------------------------------------------
def _gen_opt_val_hoist_nib_unpack(rng: random.Random, idx: int) -> OptPairSpecV72:
    blk = (16, 24, 32)[idx % 3]
    words_per_blk = blk // 8
    fn_name = f"opt_val_nib_blk{blk}_unpack_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%dst", "ptr"), ("%packed", "ptr"), ("%scales", "ptr"), ("%n", "i64"))

    baseline = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, elem(0:i64)
elem(%i: i64):
  %wi: i64 = div.i64 %i, 8:i64
  %wo: i64 = mul.i64 %wi, 4:i64
  %wp: ptr = ptradd.ptr %packed, %wo
  %word: i64 = load32.i64 %wp
  %bi: i64 = div.i64 %i, {blk}:i64
  %so: i64 = mul.i64 %bi, 2:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load16.f32 %sp
  %lane: i64 = rem.i64 %i, 8:i64
  br seek(%lane, %word)
seek(%left: i64, %bits: i64):
  %ready: bool = eq.i64 %left, 0:i64
  br %ready, dec, sh
sh:
  %nx: i64 = shr.i64 %bits, 4:i64
  %ls: i64 = sub.i64 %left, 1:i64
  br seek(%ls, %nx)
dec:
  %nb: i64 = and.i64 %bits, 15:i64
  %q: i64 = sub.i64 %nb, 8:i64
  %qf: f32 = sitofp.f32 %q
  %val: f32 = mul.f32 %qf, %sc
  %do: i64 = mul.i64 %i, 4:i64
  %dp: ptr = ptradd.ptr %dst, %do
  store.f32 %dp, %val
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, elem(%i2), done
done:
  ret"""

    fast = f"""entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, setup
setup:
  %nblk: i64 = div.i64 %n, {blk}:i64
  br bloop(0:i64, %packed, %dst)
bloop(%bi: i64, %wq: ptr, %db: ptr):
  %so: i64 = shl.i64 %bi, 1:i64
  %sp: ptr = ptradd.ptr %scales, %so
  %sc: f32 = load16.f32 %sp
  br wloop(0:i64, %wq, %db)
wloop(%k: i64, %wp: ptr, %dw: ptr):
  %word: i64 = load32.i64 %wp
  br nib(0:i64, %word, %dw)
nib(%j: i64, %rest: i64, %dp: ptr):
  %nb: i64 = and.i64 %rest, 15:i64
  %q: i64 = sub.i64 %nb, 8:i64
  %qf: f32 = sitofp.f32 %q
  %val: f32 = mul.f32 %qf, %sc
  store.f32 %dp, %val
  %rest2: i64 = shr.i64 %rest, 4:i64
  %dp2: ptr = ptradd.ptr %dp, 4:i64
  %j2: i64 = add.i64 %j, 1:i64
  %jm: bool = lt.i64 %j2, 8:i64
  br %jm, nib(%j2, %rest2, %dp2), wnext(%dp2)
wnext(%dn: ptr):
  %wp2: ptr = ptradd.ptr %wp, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  %km: bool = lt.i64 %k2, {words_per_blk}:i64
  br %km, wloop(%k2, %wp2, %dn), bnext(%wp2, %dn)
bnext(%wn: ptr, %dbn: ptr):
  %bi2: i64 = add.i64 %bi, 1:i64
  %bm: bool = lt.i64 %bi2, %nblk
  br %bm, bloop(%bi2, %wn, %dbn), done
done:
  ret"""

    drv = Driver(fn_name, fn_name, mode="f32")
    for nblk_c in (2, 1, 0):
        nc = nblk_c * blk
        if nc == 0:
            o0 = drv.zeros(4)
            drv.call([o0, drv.ro(pk_u32([0])), drv.ro(pk_f16([1.0])), "0:i64"], "void")
            drv.dump(o0, "f32", [0.0])
        else:
            qs = [rng.randint(-8, 7) for _ in range(nc)]
            sc = rand_f16(rng, nblk_c, -1.5, 1.5)
            exp = [r32(float(qs[i]) * r16(sc[i // blk])) for i in range(nc)]
            o0 = drv.zeros(nc * 4)
            drv.call([o0, drv.ro(_pack_nibbles_u32(qs, 8)), drv.ro(pk_f16(sc)), f"{nc}:i64"], "void")
            drv.dump(o0, "f32", exp)

    nb_b = 12
    n_b = nb_b * blk
    bench_drv = _make_bench_driver_void(
        fn_name,
        fn_name,
        [("%bp", _pack_nibbles_u32([rng.randint(-8, 7) for _ in range(n_b)], 8)), ("%bs", pk_f16(rand_f16(rng, nb_b, -1.5, 1.5)))],
        "%bo",
        n_b * 4,
        f"%bo, %bp, %bs, {n_b}:i64",
        reps=2500,
    )
    contract = (
        f"Optimize this slow per-element 4-bit block dequantization (block size {blk}, {words_per_blk} packed u32 words per block). "
        f"Hoist word and f16 scale loads into nested block -> word -> nibble loops with incremental pointer advances. `%n` is a multiple of {blk}."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_val_hoist_nib_unpack",
        split="val",
        category="opt_nested_quant",
        fn_name=fn_name,
        params=params,
        ret="void",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc=f"Multi-block oracle (2, 1, 0 blocks of {blk}) + real CPU speedup >= 1.5x over slow baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 2e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


# ---------------------------------------------------------------------------
# Family 8 (VAL - unseen): opt_val_avx2_scale_relu — scalar max(0, x*w+c) -> AVX2 f32x8 + tail
# ---------------------------------------------------------------------------
def _gen_opt_val_avx2_scale_relu(rng: random.Random, idx: int) -> OptPairSpecV72:
    fn_name = f"opt_val_vec8_scale_relu_{idx}"
    guard_curriculum_fn_name(fn_name)
    params = (("%dst", "ptr"), ("%x", "ptr"), ("%w", "ptr"), ("%n", "i64"), ("%bias", "f32"))

    baseline = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %px: ptr = ptradd.ptr %x, %off
  %pw: ptr = ptradd.ptr %w, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %vx: f32 = load.f32 %px
  %vw: f32 = load.f32 %pw
  %t: f32 = fma.f32 %vx, %vw, %bias
  %r: f32 = max.f32 %t, 0.0:f32
  store.f32 %pd, %r
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2), done
done:
  ret"""

    fast = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, vinit
vinit:
  %bv: f32x8 = splat.f32x8 %bias
  %zv: f32x8 = splat.f32x8 0.0:f32
  br vchk(0:i64)
vchk(%i: i64):
  %n8: i64 = add.i64 %i, 8:i64
  %ok8: bool = le.i64 %n8, %n
  br %ok8, vbody, tail(%i)
vbody:
  %off: i64 = shl.i64 %i, 2:i64
  %px: ptr = ptradd.ptr %x, %off
  %pw: ptr = ptradd.ptr %w, %off
  %pd: ptr = ptradd.ptr %dst, %off
  %vx: f32x8 = loadu.f32x8 %px
  %vw: f32x8 = loadu.f32x8 %pw
  %t: f32x8 = fma.f32x8 %vx, %vw, %bv
  %r: f32x8 = max.f32x8 %t, %zv
  storeu.f32x8 %pd, %r
  br vchk(%n8)
tail(%ti: i64):
  %tm: bool = lt.i64 %ti, %n
  br %tm, tail_b, done
tail_b:
  %to: i64 = shl.i64 %ti, 2:i64
  %tpx: ptr = ptradd.ptr %x, %to
  %tpw: ptr = ptradd.ptr %w, %to
  %tpd: ptr = ptradd.ptr %dst, %to
  %tvx: f32 = load.f32 %tpx
  %tvw: f32 = load.f32 %tpw
  %tt: f32 = fma.f32 %tvx, %tvw, %bias
  %tr: f32 = max.f32 %tt, 0.0:f32
  store.f32 %tpd, %tr
  %ti2: i64 = add.i64 %ti, 1:i64
  br tail(%ti2)
done:
  ret"""

    bias_v = r32(round(rng.uniform(-0.8, 0.8), 2))
    drv = Driver(fn_name, fn_name, mode="f32")
    for nc in (21, 16, 3, 0):
        if nc == 0:
            o0 = drv.zeros(4)
            drv.call([o0, drv.ro(pk_f32([1.0])), drv.ro(pk_f32([1.0])), "0:i64", f"{bias_v!r}:f32"], "void")
            drv.dump(o0, "f32", [0.0])
        else:
            xs = rand_f32(rng, nc, -2.0, 2.0)
            ws = rand_f32(rng, nc, -2.0, 2.0)
            exp = [r32(max(0.0, x * w + bias_v)) for x, w in zip(xs, ws)]
            o0 = drv.zeros(nc * 4)
            drv.call([o0, drv.ro(pk_f32(xs)), drv.ro(pk_f32(ws)), f"{nc}:i64", f"{bias_v!r}:f32"], "void")
            drv.dump(o0, "f32", exp)

    n_b = 512
    bench_drv = _make_bench_driver_void(
        fn_name,
        fn_name,
        [("%bx", pk_f32(rand_f32(rng, n_b, -2.0, 2.0))), ("%bw", pk_f32(rand_f32(rng, n_b, -2.0, 2.0)))],
        "%bo",
        n_b * 4,
        f"%bo, %bx, %bw, {n_b}:i64, {bias_v!r}:f32",
        reps=15000,
    )
    contract = (
        "Optimize this scalar fused scale-bias-ReLU (`dst[i] = max(0.0, x[i] * w[i] + bias)`) using AVX2 `f32x8` "
        "(`splat.f32x8`, `loadu.f32x8`, `fma.f32x8`, `max.f32x8`, `storeu.f32x8`) with a scalar tail for non-multiples of 8."
    )
    return OptPairSpecV72(
        prob_id=fn_name,
        family="opt_val_avx2_scale_relu",
        split="val",
        category="opt_simd_unroll",
        fn_name=fn_name,
        params=params,
        ret="void",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc="Multi-size oracle (n=21, 16, 3, 0 with guard bytes) + real CPU speedup >= 1.5x over scalar baseline.",
        baseline_body=baseline,
        reference_body=fast,
        oracle_payload={"driver": drv.render(), "mode": "f32", "cases": [{"expected_f32": e, "tol": 2e-3} for e in drv.expected]},
        bench_driver=bench_drv,
        min_speedup_x=1.50,
    )


_OPT_GENERATORS = (
    _gen_opt_hoist_nib_dot,
    _gen_opt_hoist_i8_blk_dot,
    _gen_opt_unroll_l2_scale,
    _gen_opt_avx2_dot_vec8,
    _gen_opt_avx2_axpby_vec8,
    _gen_opt_gpu_vec4_affine,
    _gen_opt_val_hoist_nib_unpack,
    _gen_opt_val_avx2_scale_relu,
)


def generate_v72_opt_pairs(*, per_family: int = 10, seed: int = 20261203) -> list[OptPairSpecV72]:
    rng = random.Random(seed)
    specs: list[OptPairSpecV72] = []
    for gen in _OPT_GENERATORS:
        for i in range(per_family):
            specs.append(gen(rng, i))
    return specs


def verify_opt_pair(spec: OptPairSpecV72, rigc_bin: Path | None = None) -> dict[str, Any]:
    """Verify leakage guard, correctness of BOTH baseline and fast ref, anti-rename, and real speedup."""
    rigc = resolve_rigc_bin(rigc_bin)
    guard_curriculum_fn_name(spec.fn_name)

    sim, sim_ref = eval_structure_similarity(spec.reference_body, spec.render_header())
    if sim >= EVAL_SIMILARITY_LIMIT:
        raise ValueError(f"{spec.prob_id}: eval similarity {sim:.3f} >= {EVAL_SIMILARITY_LIMIT} ({sim_ref})")

    if _alpha_normalize_rig_body(spec.baseline_body, spec.params) == _alpha_normalize_rig_body(
        spec.reference_body, spec.params
    ):
        raise ValueError(f"{spec.prob_id}: reference is alpha-equivalent to baseline!")

    def _run_one(body: str, tdir: Path, tag: str) -> tuple[bool, Path]:
        hdr = spec.render_header()
        imp_pfx = "".join(f'import "{i}"\n' for i in spec.imports)
        mod_src = f"{imp_pfx}{hdr} {{\n{body.strip()}\n}}\n"
        (tdir / f"{spec.prob_id}.rig").write_text(mod_src, encoding="utf-8")
        drv_p = tdir / f"_drv_{tag}.rig"
        bin_p = tdir / f"bin_{tag}"
        drv_p.write_text(spec.oracle_payload["driver"], encoding="utf-8")
        cp = compile_rig(rigc, drv_p, bin_p, stack_guard=True)
        if not cp.ok:
            raise RuntimeError(f"{spec.prob_id} ({tag}) compile failed: {cp.stderr_raw}")
        if spec.is_kernel:
            spv = validate_rig_spirv(mod_src, rigc_bin=rigc)
            if not (spv.spirv_val_available and spv.spirv_val_ok):
                raise RuntimeError(f"{spec.prob_id} ({tag}) spirv-val failed: {spv.error}")
        rr = subprocess.run([str(bin_p)], cwd=tdir, capture_output=True, timeout=5.0, check=False)
        cases = spec.oracle_payload["cases"]
        if rr.returncode != 0 or len(rr.stdout) != len(cases) * 8:
            raise RuntimeError(f"{spec.prob_id} ({tag}) run failed rc={rr.returncode} bytes={len(rr.stdout)}")
        import struct

        raw_q = struct.unpack(f"<{len(cases)}q", rr.stdout)
        for idx_c, (qv, c) in enumerate(zip(raw_q, cases)):
            gf = struct.unpack("<f", struct.pack("<I", qv & 0xFFFFFFFF))[0]
            ef = float(c["expected_f32"])
            if not math.isfinite(gf) or abs(gf - ef) > float(c.get("tol", 2e-3)):
                raise RuntimeError(f"{spec.prob_id} ({tag}) case {idx_c} mismatch: got={gf} exp={ef}")
        return True, bin_p

    speedup_x: float | None = None
    with tempfile.TemporaryDirectory(prefix="v72_opt_") as td:
        tdir = Path(td)
        _run_one(spec.baseline_body, tdir, "base")
        _run_one(spec.reference_body, tdir, "fast")

        if spec.bench_driver is not None:
            def _time_body(body: str, tag: str) -> float:
                hdr = spec.render_header()
                imp_pfx = "".join(f'import "{i}"\n' for i in spec.imports)
                (tdir / f"{spec.prob_id}.rig").write_text(f"{imp_pfx}{hdr} {{\n{body.strip()}\n}}\n", encoding="utf-8")
                bp = tdir / f"_bench_{tag}.rig"
                bb = tdir / f"bench_{tag}"
                bp.write_text(spec.bench_driver, encoding="utf-8")
                cp = compile_rig(rigc, bp, bb, stack_guard=True)
                if not cp.ok:
                    raise RuntimeError(f"{spec.prob_id} bench ({tag}) compile failed: {cp.stderr_raw}")
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    rr = subprocess.run([str(bb)], cwd=tdir, capture_output=True, timeout=10.0, check=False)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if rr.returncode != 0:
                        raise RuntimeError(f"{spec.prob_id} bench ({tag}) rc={rr.returncode}")
                    ts.append(dt)
                return statistics.median(ts)

            base_ms = _time_body(spec.baseline_body, "base")
            fast_ms = _time_body(spec.reference_body, "fast")
            speedup_x = round(base_ms / max(1e-6, fast_ms), 3)
            if speedup_x < spec.min_speedup_x:
                raise RuntimeError(
                    f"{spec.prob_id}: speedup {speedup_x:.2f}x < min {spec.min_speedup_x:.2f}x "
                    f"(base={base_ms:.2f}ms fast={fast_ms:.2f}ms)"
                )

    return {
        "prob_id": spec.prob_id,
        "family": spec.family,
        "split": spec.split,
        "eval_sim": round(sim, 4),
        "speedup_x": speedup_x,
    }
