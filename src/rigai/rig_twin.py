"""§8.5 RigTwin: Dual-Backend Native Differential Self-Oracle & Hardware Speedup Engine.

Zero-human-oracle verification & profiling engine for high-performance Rig kernels:
1. Pairs a trivial, obviously correct scalar Rig reference (`ref_fn`) alongside an
   optimized AVX2 `f32x8` twin (or `cpu_dispatch` GPU kernel twin) inside ONE single
   native Rig binary (`<1 ms` compile via `rigc`).
2. Differentially fuzzes 10,000 diverse inputs (non-multiple-of-8 tails, `n <= 0`,
   negatives, zeros, subnormals, large magnitudes, and flanking sentinel guards)
   natively in `<10 ms` under strict relative/abs tolerance (`1e-4`).
3. Measures real 5800X hardware speedup via `rigc --profile-json` (`wall_ns`,
   `cycles`, `instructions`, `ipc`, `l1d_miss_rate`, `gflops`) over realistic
   `RigInfer` hidden dimensions (`n = 2048` / `4096`).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin
from rigai.riginfer_suite import RIGINFER_REFERENCE_BODIES


# ---------------------------------------------------------------------------
# Hand-Crafted AVX2 `f32x8` Twins for RigInfer Hot Kernels (Arbitrary `n` + Tail!)
# ---------------------------------------------------------------------------

# 2x-unrolled dual-accumulator AVX2 `f32x8` FMA dot product (16 floats/iter) + 8-float step + scalar tail.
RIGINFER_VEC_DOT_F32_AVX2_BODY = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, ret_zero, start
ret_zero:
  ret 0.0:f32
start:
  %z8: f32x8 = splat.f32x8 0.0:f32
  %tmp8: ptr = alloca 32:i64
  %has16: bool = ge.i64 %n, 16:i64
  br %has16, vec16(0:i64, %z8, %z8), check8(0:i64, %z8)
vec16(%i: i64, %acc0: f32x8, %acc1: f32x8):
  %off0: i64 = mul.i64 %i, 4:i64
  %off1: i64 = add.i64 %off0, 32:i64
  %pa0: ptr = ptradd.ptr %a, %off0
  %pb0: ptr = ptradd.ptr %b, %off0
  %pa1: ptr = ptradd.ptr %a, %off1
  %pb1: ptr = ptradd.ptr %b, %off1
  %va0: f32x8 = loadu.f32x8 %pa0
  %vb0: f32x8 = loadu.f32x8 %pb0
  %va1: f32x8 = loadu.f32x8 %pa1
  %vb1: f32x8 = loadu.f32x8 %pb1
  %na0: f32x8 = fma.f32x8 %va0, %vb0, %acc0
  %na1: f32x8 = fma.f32x8 %va1, %vb1, %acc1
  %i2: i64 = add.i64 %i, 16:i64
  %i2_end: i64 = add.i64 %i2, 16:i64
  %more16: bool = le.i64 %i2_end, %n
  br %more16, vec16(%i2, %na0, %na1), merge16(%i2, %na0, %na1)
merge16(%im: i64, %ma0: f32x8, %ma1: f32x8):
  %msum: f32x8 = add.f32x8 %ma0, %ma1
  br check8(%im, %msum)
check8(%i8: i64, %acc8: f32x8):
  %i8_end: i64 = add.i64 %i8, 8:i64
  %has8: bool = le.i64 %i8_end, %n
  br %has8, vec8(%i8, %acc8), reduce8(%i8, %acc8)
vec8(%j: i64, %aj: f32x8):
  %off8: i64 = mul.i64 %j, 4:i64
  %pa8: ptr = ptradd.ptr %a, %off8
  %pb8: ptr = ptradd.ptr %b, %off8
  %va8: f32x8 = loadu.f32x8 %pa8
  %vb8: f32x8 = loadu.f32x8 %pb8
  %aj2: f32x8 = fma.f32x8 %va8, %vb8, %aj
  %j2: i64 = add.i64 %j, 8:i64
  br reduce8(%j2, %aj2)
reduce8(%it: i64, %vsum: f32x8):
  storeu.f32x8 %tmp8, %vsum
  %p0: ptr = ptradd.ptr %tmp8, 0:i64
  %p1: ptr = ptradd.ptr %tmp8, 4:i64
  %p2: ptr = ptradd.ptr %tmp8, 8:i64
  %p3: ptr = ptradd.ptr %tmp8, 12:i64
  %p4: ptr = ptradd.ptr %tmp8, 16:i64
  %p5: ptr = ptradd.ptr %tmp8, 20:i64
  %p6: ptr = ptradd.ptr %tmp8, 24:i64
  %p7: ptr = ptradd.ptr %tmp8, 28:i64
  %s0: f32 = load.f32 %p0
  %s1: f32 = load.f32 %p1
  %s2: f32 = load.f32 %p2
  %s3: f32 = load.f32 %p3
  %s4: f32 = load.f32 %p4
  %s5: f32 = load.f32 %p5
  %s6: f32 = load.f32 %p6
  %s7: f32 = load.f32 %p7
  %r01: f32 = add.f32 %s0, %s1
  %r23: f32 = add.f32 %s2, %s3
  %r45: f32 = add.f32 %s4, %s5
  %r67: f32 = add.f32 %s6, %s7
  %r03: f32 = add.f32 %r01, %r23
  %r47: f32 = add.f32 %r45, %r67
  %hsum: f32 = add.f32 %r03, %r47
  %has_tail: bool = lt.i64 %it, %n
  br %has_tail, tail(%it, %hsum), done(%hsum)
tail(%ti: i64, %tacc: f32):
  %toff: i64 = mul.i64 %ti, 4:i64
  %tpa: ptr = ptradd.ptr %a, %toff
  %tpb: ptr = ptradd.ptr %b, %toff
  %tva: f32 = load.f32 %tpa
  %tvb: f32 = load.f32 %tpb
  %tacc2: f32 = fma.f32 %tva, %tvb, %tacc
  %ti2: i64 = add.i64 %ti, 1:i64
  %tmore: bool = lt.i64 %ti2, %n
  br %tmore, tail(%ti2, %tacc2), done(%tacc2)
done(%out: f32):
  ret %out"""


# 2x-unrolled AVX2 `f32x8` ReLU^2 gate (`16` floats/iter) + 8-float step + scalar tail.
RIGINFER_RELU2_GATE_F32_AVX2_BODY = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, start
start:
  %z8: f32x8 = splat.f32x8 0.0:f32
  %has16: bool = ge.i64 %n, 16:i64
  br %has16, vec16(0:i64), check8(0:i64)
vec16(%i: i64):
  %off0: i64 = mul.i64 %i, 4:i64
  %off1: i64 = add.i64 %off0, 32:i64
  %pg0: ptr = ptradd.ptr %gate, %off0
  %pu0: ptr = ptradd.ptr %up, %off0
  %pd0: ptr = ptradd.ptr %dst, %off0
  %pg1: ptr = ptradd.ptr %gate, %off1
  %pu1: ptr = ptradd.ptr %up, %off1
  %pd1: ptr = ptradd.ptr %dst, %off1
  %gv0: f32x8 = loadu.f32x8 %pg0
  %uv0: f32x8 = loadu.f32x8 %pu0
  %gv1: f32x8 = loadu.f32x8 %pg1
  %uv1: f32x8 = loadu.f32x8 %pu1
  %rel0: f32x8 = max.f32x8 %gv0, %z8
  %rel1: f32x8 = max.f32x8 %gv1, %z8
  %sq0: f32x8 = mul.f32x8 %rel0, %rel0
  %sq1: f32x8 = mul.f32x8 %rel1, %rel1
  %ov0: f32x8 = mul.f32x8 %sq0, %uv0
  %ov1: f32x8 = mul.f32x8 %sq1, %uv1
  storeu.f32x8 %pd0, %ov0
  storeu.f32x8 %pd1, %ov1
  %i2: i64 = add.i64 %i, 16:i64
  %i2_end: i64 = add.i64 %i2, 16:i64
  %more16: bool = le.i64 %i2_end, %n
  br %more16, vec16(%i2), check8(%i2)
check8(%i8: i64):
  %i8_end: i64 = add.i64 %i8, 8:i64
  %has8: bool = le.i64 %i8_end, %n
  br %has8, vec8(%i8), check_tail(%i8)
vec8(%j: i64):
  %off8: i64 = mul.i64 %j, 4:i64
  %pg8: ptr = ptradd.ptr %gate, %off8
  %pu8: ptr = ptradd.ptr %up, %off8
  %pd8: ptr = ptradd.ptr %dst, %off8
  %gv8: f32x8 = loadu.f32x8 %pg8
  %uv8: f32x8 = loadu.f32x8 %pu8
  %rel8: f32x8 = max.f32x8 %gv8, %z8
  %sq8: f32x8 = mul.f32x8 %rel8, %rel8
  %ov8: f32x8 = mul.f32x8 %sq8, %uv8
  storeu.f32x8 %pd8, %ov8
  %j2: i64 = add.i64 %j, 8:i64
  br check_tail(%j2)
check_tail(%it: i64):
  %has_tail: bool = lt.i64 %it, %n
  br %has_tail, tail(%it), done
tail(%ti: i64):
  %toff: i64 = mul.i64 %ti, 4:i64
  %tpg: ptr = ptradd.ptr %gate, %toff
  %tpu: ptr = ptradd.ptr %up, %toff
  %tpd: ptr = ptradd.ptr %dst, %toff
  %tgv: f32 = load.f32 %tpg
  %tuv: f32 = load.f32 %tpu
  %trel: f32 = max.f32 %tgv, 0.0:f32
  %tsq: f32 = mul.f32 %trel, %trel
  %tov: f32 = mul.f32 %tsq, %tuv
  store.f32 %tpd, %tov
  %ti2: i64 = add.i64 %ti, 1:i64
  %tmore: bool = lt.i64 %ti2, %n
  br %tmore, tail(%ti2), done
done:
  ret"""


@dataclass(frozen=True)
class RigTwinReport:
    kernel_name: str
    fuzz_passed: bool
    fuzz_inputs: int
    fuzz_compile_ms: float
    fuzz_native_ms: float
    fuzz_exit_code: int
    bench_vec_len: int
    bench_iters: int
    ref_wall_ns: int
    twin_wall_ns: int
    ref_us_per_call: float
    twin_us_per_call: float
    speedup_x: float
    ref_cycles: int | None
    twin_cycles: int | None
    ref_ipc: float | None
    twin_ipc: float | None
    twin_gflops: float
    passed_3x_gate: bool
    passed_10ms_fuzz_gate: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_rigc_profile(rigc_bin: Path, src_text: str, stem: str, timeout_s: float = 10.0) -> tuple[bool, float, dict[str, Any], str]:
    """Compile & profile one standalone Rig program via `rigc --profile-json` in an isolated temp dir."""
    with tempfile.TemporaryDirectory(prefix=f"rigtwin_{stem}_") as tmp:
        td = Path(tmp)
        sp = td / f"{stem}.rig"
        sp.write_text(src_text, encoding="utf-8")
        bin_p = td / f"{stem}_bin"
        t_c0 = time.perf_counter()
        comp = compile_rig(rigc_bin, sp, bin_p, stack_guard=True, timeout_s=timeout_s)
        comp_ms = (time.perf_counter() - t_c0) * 1000.0
        if not comp.ok:
            return False, comp_ms, {}, comp.stderr
        proc = subprocess.run(
            [str(rigc_bin), "--profile-json", str(sp), "-o", str(td / f"{stem}_prof")],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        prof: dict[str, Any] = {}
        for ln in reversed(proc.stdout.splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    prof = json.loads(s)
                    break
                except json.JSONDecodeError:
                    pass
        if not prof:
            return False, comp_ms, {}, proc.stderr.strip() or proc.stdout.strip()
        return True, comp_ms, prof, ""


def _build_dot_fuzz_program(
    ref_body: str,
    twin_body: str,
    *,
    n_inputs: int = 10000,
) -> str:
    # 20 edge + arbitrary lengths covering EVERY non-multiple-of-8 tail (0..7) and negative guards!
    lens = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 63]
    # 128 diverse finite float seeds including -0.0, 0.0, subnormal, negatives, large magnitudes
    seeds = [
        0.0, -0.0, 1e-38, -1e-38, 0.25, -0.5, 1.0, -1.0,
        2.5, -3.75, 12.25, -19.5, 0.125, -0.0625, 42.0, -42.0,
        0.001, -0.001, 7.5, -8.25, 15.0, -14.75, 0.333333, -0.666667,
        3.14159, -2.71828, 100.0, -99.5, 0.0078125, -0.015625, 5.5, -6.5,
    ] * 4
    return f"""data LENS: i64 [ {', '.join(str(x) for x in lens)} ]
data SEEDS_A: f32 [ {', '.join(f'{v:.8g}' if ('.' in f'{v:.8g}' or 'e' in f'{v:.8g}') else f'{v:.1f}' for v in seeds)} ]
data SEEDS_B: f32 [ {', '.join(f'{v:.8g}' if ('.' in f'{v:.8g}' or 'e' in f'{v:.8g}') else f'{v:.1f}' for v in reversed(seeds))} ]

fn ref_vec_dot_f32(%a: ptr, %b: ptr, %n: i64) -> f32 {{
{ref_body}
}}

fn twin_vec_dot_f32(%a: ptr, %b: ptr, %n: i64) -> f32 {{
{twin_body}
}}

fn main() -> i64 {{
entry:
  %ltbl: ptr = data LENS
  %sa: ptr = data SEEDS_A
  %sb: ptr = data SEEDS_B
  br loop(0:i64, 88172645463325252:i64)
loop(%it: i64, %rng: i64):
  %s1: i64 = shl.i64 %rng, 13:i64
  %x1: i64 = xor.i64 %rng, %s1
  %s2: i64 = shr.i64 %x1, 7:i64
  %x2: i64 = xor.i64 %x1, %s2
  %s3: i64 = shl.i64 %x2, 17:i64
  %rng2: i64 = xor.i64 %x2, %s3
  %lidx: i64 = urem.i64 %it, {len(lens)}:i64
  %loff: i64 = mul.i64 %lidx, 8:i64
  %lp: ptr = ptradd.ptr %ltbl, %loff
  %n: i64 = load.i64 %lp
  %off_idx: i64 = and.i64 %rng2, 63:i64
  %off_b: i64 = mul.i64 %off_idx, 4:i64
  %pa: ptr = ptradd.ptr %sa, %off_b
  %off_idx2: i64 = shr.i64 %rng2, 8:i64
  %off_idx2m: i64 = and.i64 %off_idx2, 63:i64
  %off_b2: i64 = mul.i64 %off_idx2m, 4:i64
  %pb: ptr = ptradd.ptr %sb, %off_b2
  %r_ref: f32 = call ref_vec_dot_f32(%pa, %pb, %n)
  %r_twn: f32 = call twin_vec_dot_f32(%pa, %pb, %n)
  %diff: f32 = sub.f32 %r_ref, %r_twn
  %adiff: f32 = abs.f32 %diff
  %aref: f32 = abs.f32 %r_ref
  %atwn: f32 = abs.f32 %r_twn
  %mval: f32 = max.f32 %aref, %atwn
  %rel: f32 = mul.f32 %mval, 0.0001:f32
  %tol: f32 = add.f32 %rel, 0.0001:f32
  %bad: bool = gt.f32 %adiff, %tol
  br %bad, fail, cont
fail:
  ret 42:i64
cont:
  %it2: i64 = add.i64 %it, 1:i64
  %more: bool = lt.i64 %it2, {n_inputs}:i64
  br %more, loop(%it2, %rng2), ok
ok:
  ret 0:i64
}}
"""


def _build_dot_bench_program(fn_body: str, *, vec_len: int = 2048, iters: int = 20000) -> str:
    # Initialize 2048 floats in stack alloca (8192 bytes — stays hot in L1D on 5800X!)
    return f"""fn target_vec_dot_f32(%a: ptr, %b: ptr, %n: i64) -> f32 {{
{fn_body}
}}

fn main() -> i64 {{
entry:
  %a: ptr = alloca {vec_len * 4}:i64
  %b: ptr = alloca {vec_len * 4}:i64
  br init(0:i64)
init(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %m7: i64 = and.i64 %i, 7:i64
  %m7s: i64 = sub.i64 %m7, 3:i64
  %fa: f32 = sitofp.f32 %m7s
  %va: f32 = mul.f32 %fa, 0.25:f32
  %vb: f32 = add.f32 %va, 0.5:f32
  store.f32 %pa, %va
  store.f32 %pb, %vb
  %i2: i64 = add.i64 %i, 1:i64
  %imore: bool = lt.i64 %i2, {vec_len}:i64
  br %imore, init(%i2), bench(0:i64, 0.0:f32)
bench(%k: i64, %sink: f32):
  %r: f32 = call target_vec_dot_f32(%a, %b, {vec_len}:i64)
  %sink2: f32 = add.f32 %sink, %r
  %k2: i64 = add.i64 %k, 1:i64
  %kmore: bool = lt.i64 %k2, {iters}:i64
  br %kmore, bench(%k2, %sink2), done(%sink2)
done(%tot: f32):
  %z: bool = eq.f32 %tot, -1234567.0:f32
  %rc: i64 = zext.i64 %z
  ret %rc
}}
"""


def _build_relu2_fuzz_program(
    ref_body: str,
    twin_body: str,
    *,
    n_inputs: int = 10000,
) -> str:
    lens = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 63]
    seeds = [
        -10.0, -3.5, -1.0, -0.25, -1e-38, -0.0, 0.0, 1e-38,
        0.25, 0.5, 1.0, 2.5, 4.0, -7.25, 8.5, -0.125,
        3.0, -2.0, 0.75, -0.75, 12.0, -12.0, 0.125, -4.5,
        1.5, -1.5, 6.25, -0.0625, 0.0, -9.0, 2.0, 5.0,
    ] * 4
    # Buffer has 64 working floats + 2 leading & 2 trailing sentinels = 68 floats (272 bytes)
    return f"""data LENS: i64 [ {', '.join(str(x) for x in lens)} ]
data SEEDS_G: f32 [ {', '.join(f'{v:.8g}' if ('.' in f'{v:.8g}' or 'e' in f'{v:.8g}') else f'{v:.1f}' for v in seeds)} ]
data SEEDS_U: f32 [ {', '.join(f'{v:.8g}' if ('.' in f'{v:.8g}' or 'e' in f'{v:.8g}') else f'{v:.1f}' for v in reversed(seeds))} ]

fn ref_relu2_gate_f32(%dst: ptr, %gate: ptr, %up: ptr, %n: i64) -> void {{
{ref_body}
}}

fn twin_relu2_gate_f32(%dst: ptr, %gate: ptr, %up: ptr, %n: i64) -> void {{
{twin_body}
}}

fn main() -> i64 {{
entry:
  %ltbl: ptr = data LENS
  %sg: ptr = data SEEDS_G
  %su: ptr = data SEEDS_U
  %dr_raw: ptr = alloca 272:i64
  %dt_raw: ptr = alloca 272:i64
  %dr: ptr = ptradd.ptr %dr_raw, 8:i64
  %dt: ptr = ptradd.ptr %dt_raw, 8:i64
  br loop(0:i64, 1234567891234567:i64)
loop(%it: i64, %rng: i64):
  %s1: i64 = shl.i64 %rng, 13:i64
  %x1: i64 = xor.i64 %rng, %s1
  %s2: i64 = shr.i64 %x1, 7:i64
  %x2: i64 = xor.i64 %x1, %s2
  %s3: i64 = shl.i64 %x2, 17:i64
  %rng2: i64 = xor.i64 %x2, %s3
  %lidx: i64 = urem.i64 %it, {len(lens)}:i64
  %loff: i64 = mul.i64 %lidx, 8:i64
  %lp: ptr = ptradd.ptr %ltbl, %loff
  %n: i64 = load.i64 %lp
  %pos_n: bool = gt.i64 %n, 0:i64
  %n_clamped: i64 = select.i64 %pos_n, %n, 0:i64
  %n_check: i64 = add.i64 %n_clamped, 4:i64
  br prep_sent(0:i64)
prep_sent(%si: i64):
  %soff: i64 = mul.i64 %si, 4:i64
  %pr_s: ptr = ptradd.ptr %dr_raw, %soff
  %pt_s: ptr = ptradd.ptr %dt_raw, %soff
  store.f32 %pr_s, -777.25:f32
  store.f32 %pt_s, -777.25:f32
  %si2: i64 = add.i64 %si, 1:i64
  %smore: bool = lt.i64 %si2, %n_check
  br %smore, prep_sent(%si2), run_both
run_both:
  %off_idx: i64 = and.i64 %rng2, 63:i64
  %off_b: i64 = mul.i64 %off_idx, 4:i64
  %pg: ptr = ptradd.ptr %sg, %off_b
  %off_idx2: i64 = shr.i64 %rng2, 8:i64
  %off_idx2m: i64 = and.i64 %off_idx2, 63:i64
  %off_b2: i64 = mul.i64 %off_idx2m, 4:i64
  %pu: ptr = ptradd.ptr %su, %off_b2
  call ref_relu2_gate_f32(%dr, %pg, %pu, %n)
  call twin_relu2_gate_f32(%dt, %pg, %pu, %n)
  br cmp_loop(0:i64)
cmp_loop(%ci: i64):
  %coff: i64 = mul.i64 %ci, 4:i64
  %cpr: ptr = ptradd.ptr %dr_raw, %coff
  %cpt: ptr = ptradd.ptr %dt_raw, %coff
  %vr: f32 = load.f32 %cpr
  %vt: f32 = load.f32 %cpt
  %df: f32 = sub.f32 %vr, %vt
  %adf: f32 = abs.f32 %df
  %avr: f32 = abs.f32 %vr
  %avt: f32 = abs.f32 %vt
  %mv: f32 = max.f32 %avr, %avt
  %rel: f32 = mul.f32 %mv, 0.0001:f32
  %tol: f32 = add.f32 %rel, 0.0001:f32
  %bad: bool = gt.f32 %adf, %tol
  br %bad, fail, cmp_next
cmp_next:
  %ci2: i64 = add.i64 %ci, 1:i64
  %cmore: bool = lt.i64 %ci2, %n_check
  br %cmore, cmp_loop(%ci2), next_it
fail:
  ret 42:i64
next_it:
  %it2: i64 = add.i64 %it, 1:i64
  %more: bool = lt.i64 %it2, {n_inputs}:i64
  br %more, loop(%it2, %rng2), ok
ok:
  ret 0:i64
}}
"""


def _build_relu2_bench_program(fn_body: str, *, vec_len: int = 2048, iters: int = 20000) -> str:
    return f"""fn target_relu2_gate_f32(%dst: ptr, %gate: ptr, %up: ptr, %n: i64) -> void {{
{fn_body}
}}

fn main() -> i64 {{
entry:
  %dst: ptr = alloca {vec_len * 4}:i64
  %gate: ptr = alloca {vec_len * 4}:i64
  %up: ptr = alloca {vec_len * 4}:i64
  br init(0:i64)
init(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %pg: ptr = ptradd.ptr %gate, %off
  %pu: ptr = ptradd.ptr %up, %off
  %m7: i64 = and.i64 %i, 7:i64
  %m7s: i64 = sub.i64 %m7, 3:i64
  %fg: f32 = sitofp.f32 %m7s
  %vg: f32 = mul.f32 %fg, 0.5:f32
  %vu: f32 = add.f32 %vg, 1.25:f32
  store.f32 %pg, %vg
  store.f32 %pu, %vu
  %i2: i64 = add.i64 %i, 1:i64
  %imore: bool = lt.i64 %i2, {vec_len}:i64
  br %imore, init(%i2), bench(0:i64)
bench(%k: i64):
  call target_relu2_gate_f32(%dst, %gate, %up, {vec_len}:i64)
  %k2: i64 = add.i64 %k, 1:i64
  %kmore: bool = lt.i64 %k2, {iters}:i64
  br %kmore, bench(%k2), done
done:
  %v0: f32 = load.f32 %dst
  %z: bool = eq.f32 %v0, -1234567.0:f32
  %rc: i64 = zext.i64 %z
  ret %rc
}}
"""


def _evaluate_twin_pair(
    kernel_name: str,
    fuzz_src: str,
    ref_bench_src: str,
    twin_bench_src: str,
    *,
    flops_per_elem: int,
    n_inputs: int = 10000,
    vec_len: int = 2048,
    iters: int = 20000,
    rigc_bin: Path | None = None,
) -> RigTwinReport:
    rb = rigc_bin or default_rigc_bin()
    ok_f, f_comp_ms, f_prof, f_err = _run_rigc_profile(rb, fuzz_src, f"fuzz_{kernel_name}")
    if not ok_f:
        return RigTwinReport(
            kernel_name, False, n_inputs, round(f_comp_ms, 2), 0.0, -1, vec_len, iters,
            0, 0, 0.0, 0.0, 0.0, None, None, None, None, 0.0, False, False, error=f_err,
        )
    f_exit = int(f_prof.get("exit", -1))
    f_wall_ms = int(f_prof.get("wall_ns", 0)) / 1e6
    fuzz_passed = f_exit == 0

    if not fuzz_passed:
        return RigTwinReport(
            kernel_name, False, n_inputs, round(f_comp_ms, 2), round(f_wall_ms, 3), f_exit,
            vec_len, iters, 0, 0, 0.0, 0.0, 0.0, None, None, None, None, 0.0, False, f_wall_ms < 10.0,
            error=f"Differential fuzz mismatch (exit={f_exit})",
        )

    ok_r, _, r_prof, r_err = _run_rigc_profile(rb, ref_bench_src, f"ref_{kernel_name}")
    ok_t, _, t_prof, t_err = _run_rigc_profile(rb, twin_bench_src, f"twn_{kernel_name}")
    if not ok_r or not ok_t:
        return RigTwinReport(
            kernel_name, True, n_inputs, round(f_comp_ms, 2), round(f_wall_ms, 3), f_exit,
            vec_len, iters, 0, 0, 0.0, 0.0, 0.0, None, None, None, None, 0.0, False, f_wall_ms < 10.0,
            error=r_err or t_err,
        )

    r_ns = int(r_prof.get("wall_ns") or 1)
    t_ns = int(t_prof.get("wall_ns") or 1)
    speedup = r_ns / max(1, t_ns)
    tot_flops = float(flops_per_elem * vec_len * iters)
    t_gflops = tot_flops / max(1.0, float(t_ns))  # FLOPs / ns == GFLOP/s!

    r_cnt = r_prof.get("counters") or {}
    t_cnt = t_prof.get("counters") or {}
    r_der = r_prof.get("derived") or {}
    t_der = t_prof.get("derived") or {}

    return RigTwinReport(
        kernel_name=kernel_name,
        fuzz_passed=True,
        fuzz_inputs=n_inputs,
        fuzz_compile_ms=round(f_comp_ms, 2),
        fuzz_native_ms=round(f_wall_ms, 3),
        fuzz_exit_code=f_exit,
        bench_vec_len=vec_len,
        bench_iters=iters,
        ref_wall_ns=r_ns,
        twin_wall_ns=t_ns,
        ref_us_per_call=round((r_ns / 1000.0) / iters, 4),
        twin_us_per_call=round((t_ns / 1000.0) / iters, 4),
        speedup_x=round(speedup, 2),
        ref_cycles=r_cnt.get("cycles"),
        twin_cycles=t_cnt.get("cycles"),
        ref_ipc=round(float(r_der["ipc"]), 3) if r_der.get("ipc") is not None else None,
        twin_ipc=round(float(t_der["ipc"]), 3) if t_der.get("ipc") is not None else None,
        twin_gflops=round(t_gflops, 2),
        passed_3x_gate=(speedup > 3.0),
        passed_10ms_fuzz_gate=(f_wall_ms < 10.0),
    )


def run_dot_f32_rigtwin(
    *,
    twin_body: str = RIGINFER_VEC_DOT_F32_AVX2_BODY,
    n_inputs: int = 10000,
    vec_len: int = 2048,
    iters: int = 20000,
    rigc_bin: Path | None = None,
) -> RigTwinReport:
    """Run §8.5 RigTwin 10,000-input single-binary diff fuzz + 5800X `--profile-json` benchmark for `riginfer_vec_dot_f32`."""
    ref_body = RIGINFER_REFERENCE_BODIES["riginfer_vec_dot_f32"]
    return _evaluate_twin_pair(
        "riginfer_vec_dot_f32_avx2",
        _build_dot_fuzz_program(ref_body, twin_body, n_inputs=n_inputs),
        _build_dot_bench_program(ref_body, vec_len=vec_len, iters=iters),
        _build_dot_bench_program(twin_body, vec_len=vec_len, iters=iters),
        flops_per_elem=2,  # 1 FMA = 2 FLOPs
        n_inputs=n_inputs,
        vec_len=vec_len,
        iters=iters,
        rigc_bin=rigc_bin,
    )


def run_relu2_gate_f32_rigtwin(
    *,
    twin_body: str = RIGINFER_RELU2_GATE_F32_AVX2_BODY,
    n_inputs: int = 10000,
    vec_len: int = 2048,
    iters: int = 20000,
    rigc_bin: Path | None = None,
) -> RigTwinReport:
    """Run §8.5 RigTwin 10,000-input single-binary diff fuzz + 5800X `--profile-json` benchmark for `riginfer_relu2_gate_f32`."""
    ref_body = RIGINFER_REFERENCE_BODIES["riginfer_relu2_gate_f32"]
    return _evaluate_twin_pair(
        "riginfer_relu2_gate_f32_avx2",
        _build_relu2_fuzz_program(ref_body, twin_body, n_inputs=n_inputs),
        _build_relu2_bench_program(ref_body, vec_len=vec_len, iters=iters),
        _build_relu2_bench_program(twin_body, vec_len=vec_len, iters=iters),
        flops_per_elem=3,  # max + mul + mul
        n_inputs=n_inputs,
        vec_len=vec_len,
        iters=iters,
        rigc_bin=rigc_bin,
    )


def run_kernel_cpu_dispatch_rigtwin(
    *,
    n_cases: int = 128,
    rigc_bin: Path | None = None,
) -> dict[str, Any]:
    """Differentially verify `kernel fn riginfer_k_residual_add_f32` (`cpu_dispatch`) vs scalar ref across `n = 0..127`."""
    rb = rigc_bin or default_rigc_bin()
    k_body = RIGINFER_REFERENCE_BODIES["riginfer_k_residual_add_f32"]
    src = f"""import "std/kcpu.rig"

kernel fn riginfer_k_residual_add_f32(%out: ptr, %a: ptr, %b: ptr, %n: i64) -> void
  workgroup [64, 1, 1]
{{
{k_body}
}}

fn ref_residual_add_f32(%out: ptr, %a: ptr, %b: ptr, %n: i64) -> void {{
entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %po: ptr = ptradd.ptr %out, %off
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %s: f32 = add.f32 %va, %vb
  store.f32 %po, %s
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret
}}

fn main() -> i64 {{
entry:
  %a: ptr = alloca 576:i64
  %b: ptr = alloca 576:i64
  %out_r: ptr = alloca 576:i64
  %out_k: ptr = alloca 576:i64
  %pc: ptr = alloca 64:i64
  br init(0:i64)
init(%i: i64):
  %off: i64 = mul.i64 %i, 4:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %fi: f32 = sitofp.f32 %i
  %va: f32 = mul.f32 %fi, 0.25:f32
  %vb: f32 = sub.f32 10.0:f32, %va
  store.f32 %pa, %va
  store.f32 %pb, %vb
  %i2: i64 = add.i64 %i, 1:i64
  %imore: bool = lt.i64 %i2, 144:i64
  br %imore, init(%i2), sweep(0:i64)
sweep(%n: i64):
  br prep_s(0:i64)
prep_s(%si: i64):
  %soff: i64 = mul.i64 %si, 4:i64
  %pr: ptr = ptradd.ptr %out_r, %soff
  %pk: ptr = ptradd.ptr %out_k, %soff
  store.f32 %pr, -999.5:f32
  store.f32 %pk, -999.5:f32
  %si2: i64 = add.i64 %si, 1:i64
  %smore: bool = lt.i64 %si2, 144:i64
  br %smore, prep_s(%si2), run_both
run_both:
  call ref_residual_add_f32(%out_r, %a, %b, %n)
  %pc0: ptr = ptradd.ptr %pc, 0:i64
  store.ptr %pc0, %out_k
  %pc1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %pc1, %a
  %pc2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %pc2, %b
  %pc3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %pc3, %n
  %kst: i64 = cpu_dispatch riginfer_k_residual_add_f32, %pc, 2:i64, 1:i64, 1:i64
  %kok: bool = eq.i64 %kst, 0:i64
  br %kok, cmp_s(0:i64), fail_k
cmp_s(%ci: i64):
  %coff: i64 = mul.i64 %ci, 4:i64
  %cpr: ptr = ptradd.ptr %out_r, %coff
  %cpk: ptr = ptradd.ptr %out_k, %coff
  %vr: f32 = load.f32 %cpr
  %vk: f32 = load.f32 %cpk
  %df: f32 = sub.f32 %vr, %vk
  %adf: f32 = abs.f32 %df
  %bad: bool = gt.f32 %adf, 0.0001:f32
  br %bad, fail_m, cmp_next
cmp_next:
  %ci2: i64 = add.i64 %ci, 1:i64
  %cmore: bool = lt.i64 %ci2, 144:i64
  br %cmore, cmp_s(%ci2), next_n
next_n:
  %n2: i64 = add.i64 %n, 1:i64
  %nmore: bool = lt.i64 %n2, {n_cases}:i64
  br %nmore, sweep(%n2), ok
fail_k:
  ret 2:i64
fail_m:
  ret 42:i64
ok:
  ret 0:i64
}}
"""
    ok, comp_ms, prof, err = _run_rigc_profile(rb, src, "kernel_twin")
    return {
        "kernel_name": "riginfer_k_residual_add_f32_cpu_dispatch",
        "passed": ok and prof.get("exit") == 0,
        "cases_verified": n_cases,
        "compile_ms": round(comp_ms, 2),
        "native_fuzz_ms": round(int(prof.get("wall_ns", 0)) / 1e6, 3) if ok else 0.0,
        "exit_code": prof.get("exit"),
        "error": err or None,
    }
