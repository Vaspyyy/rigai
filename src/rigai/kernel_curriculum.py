"""Specialized GPU & Inference-Kernel Curriculum Generator (`v7-Kernel`: SFT + RLVR Bank).

Addresses the exact capability bottleneck exposed by `RigInfer` Stage-2 (`1/9` autonomous local
pass) and Level-4 self-optimization: Nano 2/3 had zero training exposure to five critical Rig ISA
domains that constitute `RigInfer` itself:
  1. `vk_subgroup_lds`: Vulkan 1.2 subgroups (`sg_lane`, `sg_id`, `sg_size`, `sg_add`, `sg_min`,
     `sg_max`, `sg_bcast`, `sg_shuffle`) and workgroup LDS (`shared [BYTES]`, `lds_load`/`lds_store`, `barrier`).
  2. `fp16_storage_kv`: Native IEEE binary16 storage (`load16.f32`, `store16.f32`, `load16.f32x4`,
     `store16.f32x4`) on CPU and GPU, including strided multi-dimensional cache slots.
  3. `quant_bitpack_gemv`: 4-bit nibble-packed (`u32`) and 8-bit block-quantized dot/GEMV across
     CPU scalar unrolled, CPU AVX2 `i32x8`/`f32x8`, and GA104 32-bit `i32x4` multi-row subgroup kernels.
  4. `flash_attn_softmax`: Numerically stable softmax, single-pass online `(m, l, acc)` streaming
     attention, multi-warp Split-KV LDS merge, rotary pair transforms, LDS argmax, and tree-path walks.
  5. `hw_kernel_opt_pairs`: Optimization-rewrite pairs where `current_function_source` is a real
     working slow baseline and the target is a verified SIMD/subgroup/Split-KV optimization.

Strict anti-leakage guarantee:
- Every generated function name is validated against `FORBIDDEN_EVAL_NAMES_V4`, `riginfer_*`, and
  all `riginfer_engine` / `riginfer_engine_gpu` kernel names.
- Every generated problem includes an independent multi-case Rig oracle driver (native CPU or
  `std/kcpu.rig` `cpu_dispatch` + `spirv-val --target-env vulkan1.2` for all `kernel fn`s) where
  the reference body MUST compile & pass and the stub MUST fail!
"""

from __future__ import annotations

import math
import random
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin, run_sandboxed_binary
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4, assert_no_eval_leakage
from rigai.oracles_v3 import _fmt_f32
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.rig_wire import rig_to_wire, wire_to_rig
from rigai.riginfer_stage2 import (
    _store_u16_list,
    _u32_to_rig_i32_lit,
    validate_rig_spirv,
)
from rigai.rwt_format import f16_bits_to_f32, f32_to_f16_bits
from rigai.workers import build_worker_messages

FORBIDDEN_ENGINE_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "k_embed_q4",
        "k_rmsnorm",
        "k_rwt_q4_gemv",
        "k_rope_kv",
        "k_gqa_attn",
        "k_swiglu",
        "k_argmax",
    }
)


def guard_curriculum_fn_name(fn_name: str) -> None:
    """Strictly block any overlap with v2, dev_v3, holdout_v3, holdout_v4, Stage-1/2, or engine kernels."""
    low = fn_name.strip().lower()
    if low in FORBIDDEN_EVAL_NAMES_V4:
        raise ValueError(f"Eval leakage blocked (v4): {fn_name}")
    if low in FORBIDDEN_ENGINE_KERNEL_NAMES:
        raise ValueError(f"Engine kernel leakage blocked: {fn_name}")
    if low.startswith("riginfer_"):
        raise ValueError(f"RigInfer eval leakage blocked: {fn_name}")
    assert_no_eval_leakage(fn_name)


@dataclass(frozen=True)
class KernelProblemSpec:
    prob_id: str
    family: str  # vk_subgroup_lds | fp16_storage_kv | quant_bitpack_gemv | flash_attn_softmax | hw_kernel_opt_pairs
    archetype: str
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
    stub_body: str  # For hw_kernel_opt_pairs, this is a WORKING slow baseline!
    reference_body: str
    oracle_driver: str  # Self-contained Rig driver importing `{prob_id}.rig` and emitting raw f32/i64 bytes
    oracle_mode: str  # "f32_vec" | "i64_vec"
    expected_values: tuple[float | int, ...]
    tol: float = 1e-3
    is_optimization_pair: bool = False

    def header_text(self) -> str:
        kw = "kernel fn" if self.is_kernel else "fn"
        pstr = ", ".join(f"{n}: {t}" for n, t in self.params)
        lines = [f"{kw} {self.fn_name}({pstr}) -> {self.ret}"]
        if self.workgroup is not None:
            gx, gy, gz = self.workgroup
            lines.append(f"  workgroup [{gx}, {gy}, {gz}]")
        if self.shared_bytes is not None and self.shared_bytes > 0:
            lines.append(f"  shared [{self.shared_bytes}]")
        if self.effects:
            lines.append(f"  effects [{', '.join(self.effects)}]")
        return "\n".join(lines)

    def render_module(self, body: str) -> str:
        lines: list[str] = []
        for imp in self.imports:
            lines.append(f'import "{imp}"')
        if lines:
            lines.append("")
        lines.append(f"{self.header_text()} {{")
        lines.append(body.strip("\n"))
        lines.append("}")
        return "\n".join(lines) + "\n"

    def to_rlvr_record(self) -> dict[str, Any]:
        """Serialize into `rig_rlvr_bank_v6`-compatible executable RLVR record (no reference_body)."""
        cases = [
            ({"expected_f32": float(v), "tol": self.tol} if self.oracle_mode == "f32_vec" else {"expected": int(v)})
            for v in self.expected_values
        ]
        return {
            "prob_id": self.prob_id,
            "family": self.family,
            "archetype": self.archetype,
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
            "stub_body": self.stub_body,
            "is_optimization_pair": self.is_optimization_pair,
            "oracle_kind": "custom_driver",
            "oracle_payload": {
                "driver": self.oracle_driver,
                "mode": "f32" if self.oracle_mode == "f32_vec" else "i64",
                "cases": cases,
            },
        }


def _emit_f32_writer_fn() -> str:
    return """fn _emit_f32(%v: f32) -> void {
entry:
  %p: ptr = alloca 8:i64
  %bits: i64 = bitcast.i64 %v
  store.i64 %p, %bits
  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64
  ret
}"""


def _emit_i64_writer_fn() -> str:
    return """fn _emit_i64(%v: i64) -> void {
entry:
  %p: ptr = alloca 8:i64
  store.i64 %p, %v
  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64
  ret
}"""


def _emit_f32_buf_dump(buf_var: str, n: int) -> str:
    return "\n".join(
        [
            f"  br _dump(0:i64)",
            "_dump(%_di: i64):",
            f"  %_dm: bool = lt.i64 %_di, {n}:i64",
            "  br %_dm, _dump_b(%_di), _dump_done",
            "_dump_b(%_dj: i64):",
            "  %_do: i64 = shl.i64 %_dj, 2:i64",
            f"  %_dp: ptr = ptradd.ptr {buf_var}, %_do",
            "  %_dv: f32 = load.f32 %_dp",
            "  call _emit_f32(%_dv)",
            "  %_dj2: i64 = add.i64 %_dj, 1:i64",
            "  br _dump(%_dj2)",
            "_dump_done:",
            "  ret 0:i64",
        ]
    )


def _emit_i32_buf_dump(buf_var: str, n: int) -> str:
    return "\n".join(
        [
            "  br _dump(0:i64)",
            "_dump(%_di: i64):",
            f"  %_dm: bool = lt.i64 %_di, {n}:i64",
            "  br %_dm, _dump_b(%_di), _dump_done",
            "_dump_b(%_dj: i64):",
            "  %_do: i64 = shl.i64 %_dj, 2:i64",
            f"  %_dp: ptr = ptradd.ptr {buf_var}, %_do",
            "  %_dv32: i32 = load.i32 %_dp",
            "  %_dv: i64 = sext.i64 %_dv32",
            "  call _emit_i64(%_dv)",
            "  %_dj2: i64 = add.i64 %_dj, 1:i64",
            "  br _dump(%_dj2)",
            "_dump_done:",
            "  ret 0:i64",
        ]
    )


# ---------------------------------------------------------------------------
# Family 1: Vulkan 1.2 Subgroup Operations & Workgroup LDS Synchronization
# ---------------------------------------------------------------------------

def _gen_vk_subgroup_row_reduce_f32(rng: random.Random, idx: int) -> KernelProblemSpec:
    op_kind = ("add", "min", "max")[idx % 3]
    wg = (64, 128)[idx % 2]
    rows_wg = wg // 32
    rows = rows_wg * 2
    cols = rng.choice([64, 96, 128])
    fn_name = f"kc_sg_row_{op_kind}_f32_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    init_lit = {"add": "0.0:f32", "min": "1000000000.0:f32", "max": "-1000000000.0:f32"}[op_kind]
    acc_op = {"add": "add.f32", "min": "min.f32", "max": "max.f32"}[op_kind]
    sg_op = {"add": "sg_add.f32", "min": "sg_min.f32", "max": "sg_max.f32"}[op_kind]
    verb = {"add": "sum", "min": "minimum", "max": "maximum"}[op_kind]

    body = f"""entry:
  %wg: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %row0: i64 = mul.i64 %wg, {rows_wg}:i64
  %row: i64 = add.i64 %row0, %sg
  %oob: bool = ge.i64 %row, %rows
  br %oob, done, active
active:
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %rbase: i64 = mul.i64 %row, %cols
  br loop_chk(%lane, {init_lit})
loop_chk(%c: i64, %acc: f32):
  %more: bool = lt.i64 %c, %cols
  br %more, loop_body(%c, %acc), red(%acc)
loop_body(%cb: i64, %ab: f32):
  %ei: i64 = add.i64 %rbase, %cb
  %off: i64 = shl.i64 %ei, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %xp
  %na: f32 = {acc_op} %ab, %v
  %c2: i64 = add.i64 %cb, 32:i64
  br loop_chk(%c2, %na)
red(%part: f32):
  %res: f32 = {sg_op} %part
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, store_r(%res), done
store_r(%val: f32):
  %oo: i64 = shl.i64 %row, 2:i64
  %op: ptr = ptradd.ptr %out, %oo
  store.f32 %op, %val
  br done
done:
  ret"""

    mat = [[round(rng.uniform(-4.0, 4.0), 3) for _ in range(cols)] for _ in range(rows)]
    flat = [v for row in mat for v in row]
    if op_kind == "add":
        exp = [sum(row) for row in mat]
    elif op_kind == "min":
        exp = [min(row) for row in mat]
    else:
        exp = [max(row) for row in mat]

    gx = (rows + rows_wg - 1) // rows_wg
    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data X_DATA: f32 [ {", ".join(_fmt_f32(v) for v in flat)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca {rows * 4}:i64
  %x: ptr = data X_DATA
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %x
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.i64 %p2, {rows}:i64
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %p3, {cols}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, {gx}:i64, 1:i64, 1:i64
{_emit_f32_buf_dump("%out", rows)}
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="vk_subgroup_lds",
        archetype=f"sg_row_{op_kind}_f32",
        fn_name=fn_name,
        params=(("%out", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(wg, 1, 1),
        shared_bytes=None,
        imports=(),
        contract=(
            f"Vulkan 1.2 32-lane subgroup kernel computing the row-wise {verb} of a row-major `f32` matrix `%x` "
            f"of shape `[%rows, %cols]` into `%out[%row]`. Each subgroup (`sg_id`) owns one row "
            f"`%row = group_id(0) * {rows_wg} + zext.i64(sg_id)`; guard `%row >= %rows`. "
            f"Each lane (`sg_lane`) strides across `%cols` by 32 accumulating `{acc_op}`, then reduces across all "
            f"32 lanes via `{sg_op}` and lane 0 stores `%out[%row]`."
        ),
        acceptance_desc=f"Validated with spirv-val (vulkan1.2) and cpu_dispatch on [{rows}x{cols}] f32 matrix.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=tuple(exp),
        tol=1e-3,
    )


def _gen_vk_lds_wg_rmsnorm_like(rng: random.Random, idx: int) -> KernelProblemSpec:
    mode = ("rms_scale", "l2_unit", "mean_center")[idx % 3]
    vec4 = (idx % 2) == 1
    n = rng.choice([128, 256, 384])
    eps = 1e-5
    eps_bits = struct.unpack("<I", struct.pack("<f", eps))[0]
    fn_name = f"kc_lds_{mode}_{'v4' if vec4 else 's1'}_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if mode == "mean_center":
        if not vec4:
            body = """entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %s: f32):
  %more: bool = lt.i64 %i, %n
  br %more, sum_body(%i, %s), sum_done(%s)
sum_body(%ib: i64, %sb: f32):
  %off: i64 = shl.i64 %ib, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %xp
  %s2: f32 = add.f32 %sb, %v
  %i2: i64 = add.i64 %ib, 128:i64
  br sum_chk(%i2, %s2)
sum_done(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st_sg(%sgs), sync_lds
st_sg(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync_lds
sync_lds:
  barrier
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %p2: f32 = lds_load.f32 8:i32
  %p3: f32 = lds_load.f32 12:i32
  %a01: f32 = add.f32 %p0, %p1
  %a23: f32 = add.f32 %p2, %p3
  %tot: f32 = add.f32 %a01, %a23
  %nf: f32 = sitofp.f32 %n
  %mean: f32 = div.f32 %tot, %nf
  br wr_chk(%lid)
wr_chk(%j: i64):
  %wm: bool = lt.i64 %j, %n
  br %wm, wr_body(%j), done
wr_body(%jb: i64):
  %jo: i64 = shl.i64 %jb, 2:i64
  %xjp: ptr = ptradd.ptr %x, %jo
  %ojp: ptr = ptradd.ptr %out, %jo
  %xj: f32 = load.f32 %xjp
  %y: f32 = sub.f32 %xj, %mean
  store.f32 %ojp, %y
  %j2: i64 = add.i64 %jb, 128:i64
  br wr_chk(%j2)
done:
  ret"""
        else:
            body = """entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  %n4: i64 = shr.i64 %n, 2:i64
  %ones: f32x4 = splat.f32x4 1.0:f32
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %s: f32):
  %more: bool = lt.i64 %i, %n4
  br %more, sum_body(%i, %s), sum_done(%s)
sum_body(%ib: i64, %sb: f32):
  %off: i64 = shl.i64 %ib, 4:i64
  %xp: ptr = ptradd.ptr %x, %off
  %xv: f32x4 = load.f32x4 %xp
  %d: f32 = dot4.f32 %xv, %ones
  %s2: f32 = add.f32 %sb, %d
  %i2: i64 = add.i64 %ib, 128:i64
  br sum_chk(%i2, %s2)
sum_done(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st_sg(%sgs), sync_lds
st_sg(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync_lds
sync_lds:
  barrier
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %p2: f32 = lds_load.f32 8:i32
  %p3: f32 = lds_load.f32 12:i32
  %a01: f32 = add.f32 %p0, %p1
  %a23: f32 = add.f32 %p2, %p3
  %tot: f32 = add.f32 %a01, %a23
  %nf: f32 = sitofp.f32 %n
  %mean: f32 = div.f32 %tot, %nf
  %mv: f32x4 = splat.f32x4 %mean
  br wr_chk(%lid)
wr_chk(%j: i64):
  %wm: bool = lt.i64 %j, %n4
  br %wm, wr_body(%j), done
wr_body(%jb: i64):
  %jo: i64 = shl.i64 %jb, 4:i64
  %xjp: ptr = ptradd.ptr %x, %jo
  %ojp: ptr = ptradd.ptr %out, %jo
  %xv2: f32x4 = load.f32x4 %xjp
  %yv: f32x4 = sub.f32x4 %xv2, %mv
  store.f32x4 %ojp, %yv
  %j2: i64 = add.i64 %jb, 128:i64
  br wr_chk(%j2)
done:
  ret"""
        contract = (
            f"Single-workgroup (`workgroup [128, 1, 1]`, `shared [16]`) Vulkan kernel centering `%x[0..%n-1]` "
            f"by subtracting its arithmetic mean into `%out` (`%n` is a positive multiple of 4). "
            f"{'Use 4-wide `load.f32x4`, `dot4.f32` against splat(1.0), and `sub.f32x4`/`store.f32x4`. ' if vec4 else ''}"
            f"Reduce per-warp sums with `sg_add.f32`, store 4 warp partials to LDS (`lds_store.f32`), call `barrier`, "
            f"sum all 4 partials via `lds_load.f32`, and write `%out[i] = %x[i] - mean`."
        )
    else:
        div_by_n = mode == "rms_scale"
        inv_block = (
            "  %nf: f32 = sitofp.f32 %n\n  %denom: f32 = div.f32 %tot, %nf\n  %eps: f32 = bitcast.f32 %eps_bits\n  %de: f32 = add.f32 %denom, %eps\n  %inv: f32 = rsqrt.f32 %de"
            if div_by_n
            else "  %eps: f32 = bitcast.f32 %eps_bits\n  %de: f32 = add.f32 %tot, %eps\n  %inv: f32 = rsqrt.f32 %de"
        )
        if not vec4:
            body = f"""entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %ss: f32):
  %more: bool = lt.i64 %i, %n
  br %more, sum_body(%i, %ss), sum_done(%ss)
sum_body(%ib: i64, %ssb: f32):
  %off: i64 = shl.i64 %ib, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %xp
  %ss2: f32 = fma.f32 %v, %v, %ssb
  %i2: i64 = add.i64 %ib, 128:i64
  br sum_chk(%i2, %ss2)
sum_done(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st_sg(%sgs), sync_lds
st_sg(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync_lds
sync_lds:
  barrier
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %p2: f32 = lds_load.f32 8:i32
  %p3: f32 = lds_load.f32 12:i32
  %a01: f32 = add.f32 %p0, %p1
  %a23: f32 = add.f32 %p2, %p3
  %tot: f32 = add.f32 %a01, %a23
{inv_block}
  br wr_chk(%lid)
wr_chk(%j: i64):
  %wm: bool = lt.i64 %j, %n
  br %wm, wr_body(%j), done
wr_body(%jb: i64):
  %jo: i64 = shl.i64 %jb, 2:i64
  %xjp: ptr = ptradd.ptr %x, %jo
  %ojp: ptr = ptradd.ptr %out, %jo
  %xj: f32 = load.f32 %xjp
  %y: f32 = mul.f32 %xj, %inv
  store.f32 %ojp, %y
  %j2: i64 = add.i64 %jb, 128:i64
  br wr_chk(%j2)
done:
  ret"""
        else:
            body = f"""entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  %n4: i64 = shr.i64 %n, 2:i64
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %ss: f32):
  %more: bool = lt.i64 %i, %n4
  br %more, sum_body(%i, %ss), sum_done(%ss)
sum_body(%ib: i64, %ssb: f32):
  %off: i64 = shl.i64 %ib, 4:i64
  %xp: ptr = ptradd.ptr %x, %off
  %xv: f32x4 = load.f32x4 %xp
  %d: f32 = dot4.f32 %xv, %xv
  %ss2: f32 = add.f32 %ssb, %d
  %i2: i64 = add.i64 %ib, 128:i64
  br sum_chk(%i2, %ss2)
sum_done(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st_sg(%sgs), sync_lds
st_sg(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync_lds
sync_lds:
  barrier
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %p2: f32 = lds_load.f32 8:i32
  %p3: f32 = lds_load.f32 12:i32
  %a01: f32 = add.f32 %p0, %p1
  %a23: f32 = add.f32 %p2, %p3
  %tot: f32 = add.f32 %a01, %a23
{inv_block}
  %inv4: f32x4 = splat.f32x4 %inv
  br wr_chk(%lid)
wr_chk(%j: i64):
  %wm: bool = lt.i64 %j, %n4
  br %wm, wr_body(%j), done
wr_body(%jb: i64):
  %jo: i64 = shl.i64 %jb, 4:i64
  %xjp: ptr = ptradd.ptr %x, %jo
  %ojp: ptr = ptradd.ptr %out, %jo
  %xv2: f32x4 = load.f32x4 %xjp
  %yv: f32x4 = mul.f32x4 %xv2, %inv4
  store.f32x4 %ojp, %yv
  %j2: i64 = add.i64 %jb, 128:i64
  br wr_chk(%j2)
done:
  ret"""
        norm_desc = "RMS-normalize (`x[i] * rsqrt(mean(x^2) + eps)`)" if div_by_n else "L2-normalize (`x[i] * rsqrt(sum(x^2) + eps)`)"
        contract = (
            f"Single-workgroup (`workgroup [128, 1, 1]`, `shared [16]`) Vulkan kernel to {norm_desc} "
            f"`%x[0..%n-1]` into `%out` (`%n` multiple of 4, `%eps_bits` is raw IEEE f32 bits). "
            f"{'Vectorize both passes with `load.f32x4`, `dot4.f32`, `mul.f32x4`, `store.f32x4`. ' if vec4 else ''}"
            f"Reduce per-warp sums with `sg_add.f32`, store 4 warp sums to LDS (`lds_store.f32`), call `barrier`, "
            f"combine all 4 LDS slots, compute `rsqrt.f32`, and write normalized `%out`."
        )

    xs = [round(rng.uniform(-2.5, 2.5), 3) for _ in range(n)]
    if mode == "mean_center":
        m = sum(xs) / n
        exp = [v - m for v in xs]
    elif mode == "rms_scale":
        inv = 1.0 / math.sqrt(sum(v * v for v in xs) / n + eps)
        exp = [v * inv for v in xs]
    else:
        inv = 1.0 / math.sqrt(sum(v * v for v in xs) + eps)
        exp = [v * inv for v in xs]

    sample_n = 16
    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data X_DATA: f32 [ {", ".join(_fmt_f32(v) for v in xs)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca {n * 4}:i64
  %x: ptr = data X_DATA
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %x
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.i64 %p2, {n}:i64
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %p3, {eps_bits}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, 1:i64, 1:i64, 1:i64
{_emit_f32_buf_dump("%out", sample_n)}
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="vk_subgroup_lds",
        archetype=f"lds_{mode}_{'v4' if vec4 else 's1'}",
        fn_name=fn_name,
        params=(("%out", "ptr"), ("%x", "ptr"), ("%n", "i64"), ("%eps_bits", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(128, 1, 1),
        shared_bytes=16,
        imports=(),
        contract=contract,
        acceptance_desc=f"Validated with spirv-val (vulkan1.2) and cpu_dispatch on n={n} f32 vector.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=tuple(exp[:sample_n]),
        tol=1e-3,
    )


def _gen_vk_sg_bcast_shuffle_i32(rng: random.Random, idx: int) -> KernelProblemSpec:
    mode = ("bcast_scale", "shuffle_diff")[idx % 2]
    n = 64
    fn_name = f"kc_sg_{mode}_i32_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if mode == "bcast_scale":
        body = """entry:
  %gid: i64 = global_id 0:i64
  %oob: bool = ge.i64 %gid, %n
  br %oob, done, work
work:
  %off: i64 = shl.i64 %gid, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %v: i32 = load.i32 %xp
  %s: i32 = sg_add.i32 %v
  %b0: i32 = sg_bcast.i32 %v
  %res: i32 = add.i32 %s, %b0
  %op: ptr = ptradd.ptr %out, %off
  store.i32 %op, %res
  br done
done:
  ret"""
        contract = (
            "Vulkan subgroup kernel (`workgroup [64, 1, 1]`, `%n` multiple of 32): for each active lane `gid`, "
            "load `%v = load.i32(%x + gid*4)`, compute the 32-lane subgroup sum `%s = sg_add.i32 %v` and "
            "broadcast lane 0's value `%b0 = sg_bcast.i32 %v`, then store `%s + %b0` to `%out + gid*4`."
        )
    else:
        body = """entry:
  %gid: i64 = global_id 0:i64
  %oob: bool = ge.i64 %gid, %n
  br %oob, done, work
work:
  %ln: i32 = sg_lane
  %off: i64 = shl.i64 %gid, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %v: i32 = load.i32 %xp
  %partner: i32 = xor.i32 %ln, 1:i32
  %pv: i32 = sg_shuffle.i32 %v, %partner
  %diff: i32 = sub.i32 %v, %pv
  %op: ptr = ptradd.ptr %out, %off
  store.i32 %op, %diff
  br done
done:
  ret"""
        contract = (
            "Vulkan subgroup kernel (`workgroup [64, 1, 1]`, `%n` multiple of 32): for each active lane `gid`, "
            "load `%v = load.i32(%x + gid*4)`, read neighbor lane `sg_lane ^ 1` via `sg_shuffle.i32`, and store "
            "`%v - neighbor` to `%out + gid*4`."
        )

    vals = [rng.randint(-50, 50) for _ in range(n)]
    if mode == "bcast_scale":
        exp = []
        for sg_i in range(0, n, 32):
            seg = vals[sg_i : sg_i + 32]
            tot = sum(seg) + seg[0]
            exp.extend([tot] * 32)
    else:
        exp = [vals[i] - vals[i ^ 1] for i in range(n)]

    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_i64_writer_fn()}
data X_I32: i32 [ {", ".join(f"{v}:i32" for v in vals)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca {n * 4}:i64
  %x: ptr = data X_I32
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %x
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.i64 %p2, {n}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, 1:i64, 1:i64, 1:i64
{_emit_i32_buf_dump("%out", 16)}
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="vk_subgroup_lds",
        archetype=f"sg_{mode}_i32",
        fn_name=fn_name,
        params=(("%out", "ptr"), ("%x", "ptr"), ("%n", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(64, 1, 1),
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc="Validated with spirv-val (vulkan1.2) and cpu_dispatch on 64 i32 values.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="i64_vec",
        expected_values=tuple(exp[:16]),
    )


# ---------------------------------------------------------------------------
# Family 2: FP16 Storage, Vector FP16 & Strided Cache Operations
# ---------------------------------------------------------------------------

def _gen_fp16_cpu_mixed_dot(rng: random.Random, idx: int) -> KernelProblemSpec:
    vec4 = (idx % 2) == 1
    n = rng.choice([16, 32, 48])
    fn_name = f"kc_f16_dot_{'v4' if vec4 else 's1'}_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if not vec4:
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, ret_z, loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %foff: i64 = shl.i64 %i, 2:i64
  %hoff: i64 = shl.i64 %i, 1:i64
  %ap: ptr = ptradd.ptr %a_f32, %foff
  %bp: ptr = ptradd.ptr %b_f16, %hoff
  %av: f32 = load.f32 %ap
  %bv: f32 = load16.f32 %bp
  %acc2: f32 = fma.f32 %av, %bv, %acc
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %acc2), done(%acc2)
ret_z:
  ret 0.0:f32
done(%res: f32):
  ret %res"""
        contract = (
            "Compute the mixed-precision dot product of FP32 array `%a_f32` (4B stride) and IEEE FP16 array "
            "`%b_f16` (2B stride, read via `load16.f32`) of length `%n`, accumulating with `fma.f32`. Return `0.0:f32` if `%n <= 0`."
        )
    else:
        body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, ret_z, vec_chk(0:i64, 0.0:f32)
vec_chk(%i: i64, %acc: f32):
  %i4: i64 = add.i64 %i, 4:i64
  %ok4: bool = le.i64 %i4, %n
  br %ok4, vec_body(%i, %acc), tail_chk(%i, %acc)
vec_body(%iv: i64, %av: f32):
  %foff: i64 = shl.i64 %iv, 2:i64
  %hoff: i64 = shl.i64 %iv, 1:i64
  %ap: ptr = ptradd.ptr %a_f32, %foff
  %bp: ptr = ptradd.ptr %b_f16, %hoff
  %va: f32x4 = loadu.f32x4 %ap
  %vb: f32x4 = load16.f32x4 %bp
  %d4: f32 = dot4.f32 %va, %vb
  %acc2: f32 = add.f32 %av, %d4
  %iv2: i64 = add.i64 %iv, 4:i64
  br vec_chk(%iv2, %acc2)
tail_chk(%ti: i64, %ta: f32):
  %tm: bool = lt.i64 %ti, %n
  br %tm, tail_body(%ti, %ta), done(%ta)
tail_body(%tj: i64, %tb: f32):
  %tfo: i64 = shl.i64 %tj, 2:i64
  %tho: i64 = shl.i64 %tj, 1:i64
  %tap: ptr = ptradd.ptr %a_f32, %tfo
  %tbp: ptr = ptradd.ptr %b_f16, %tho
  %tav: f32 = load.f32 %tap
  %tbv: f32 = load16.f32 %tbp
  %tacc: f32 = fma.f32 %tav, %tbv, %tb
  %tj2: i64 = add.i64 %tj, 1:i64
  br tail_chk(%tj2, %tacc)
ret_z:
  ret 0.0:f32
done(%res: f32):
  ret %res"""
        contract = (
            "Compute the mixed-precision dot product of FP32 array `%a_f32` and IEEE FP16 array `%b_f16` of length `%n` "
            "using 4-wide `loadu.f32x4` + `load16.f32x4` + `dot4.f32` in the main loop and `load16.f32` + `fma.f32` for "
            "any scalar tail. Return `0.0:f32` if `%n <= 0`."
        )

    a_vals = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
    b_raw = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
    b_bits = [f32_to_f16_bits(v) for v in b_raw]
    b_q = [f16_bits_to_f32(b) for b in b_bits]
    exp_full = sum(a * b for a, b in zip(a_vals, b_q))
    exp_part = sum(a * b for a, b in zip(a_vals[: n - 1], b_q[: n - 1]))

    drv = f"""import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data A_VEC: f32 [ {", ".join(_fmt_f32(v) for v in a_vals)} ]
fn main() -> i64 {{
entry:
  %a: ptr = data A_VEC
  %b: ptr = alloca {n * 2}:i64
{chr(10).join(_store_u16_list("%b", b_bits, "hb_"))}
  %r0: f32 = call {fn_name}(%a, %b, {n}:i64)
  %r1: f32 = call {fn_name}(%a, %b, {n - 1}:i64)
  %r2: f32 = call {fn_name}(%a, %b, 0:i64)
  %r3: f32 = call {fn_name}(%a, %b, -4:i64)
  call _emit_f32(%r0)
  call _emit_f32(%r1)
  call _emit_f32(%r2)
  call _emit_f32(%r3)
  ret 0:i64
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="fp16_storage_kv",
        archetype=f"f16_dot_{'v4' if vec4 else 's1'}",
        fn_name=fn_name,
        params=(("%a_f32", "ptr"), ("%b_f16", "ptr"), ("%n", "i64")),
        ret="f32",
        effects=("pure",),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=contract,
        acceptance_desc=f"Verified on n={n}, {n-1}, 0, -4 against IEEE binary16 exact reference (tol=1e-3).",
        stub_body="entry:\n  ret 0.0:f32",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=(exp_full, exp_part, 0.0, 0.0),
        tol=1e-3,
    )


def _gen_fp16_strided_cache_store_and_gpu_axpy(rng: random.Random, idx: int) -> KernelProblemSpec:
    is_gpu = (idx % 2) == 1
    if not is_gpu:
        n_heads, hdim, pos = 2, 16, 1
        fn_name = f"kc_f16_slot_write_cpu_{idx}"
        guard_curriculum_fn_name(fn_name)
        prob_id = fn_name
        body = """entry:
  %bad_d: bool = le.i64 %dim, 0:i64
  %bad_p: bool = lt.i64 %slot, 0:i64
  %bad_h: bool = lt.i64 %head, 0:i64
  %bad_h2: bool = ge.i64 %head, %n_heads
  %b0: bool = or.bool %bad_d, %bad_p
  %b1: bool = or.bool %bad_h, %bad_h2
  %skip: bool = or.bool %b0, %b1
  br %skip, done, start
start:
  %row_e: i64 = mul.i64 %n_heads, %dim
  %slot_e: i64 = mul.i64 %slot, %row_e
  %head_e: i64 = mul.i64 %head, %dim
  %base_e: i64 = add.i64 %slot_e, %head_e
  %base_b: i64 = shl.i64 %base_e, 1:i64
  %dst: ptr = ptradd.ptr %cache_f16, %base_b
  br loop(0:i64)
loop(%i: i64):
  %so: i64 = shl.i64 %i, 2:i64
  %do: i64 = shl.i64 %i, 1:i64
  %sp: ptr = ptradd.ptr %src_f32, %so
  %dp: ptr = ptradd.ptr %dst, %do
  %v: f32 = load.f32 %sp
  store16.f32 %dp, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %dim
  br %more, loop(%i2), done
done:
  ret"""
        vals = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(hdim)]
        qvals = [f16_bits_to_f32(f32_to_f16_bits(v)) for v in vals]
        tot_e = 3 * n_heads * hdim
        drv = f"""import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data SRC: f32 [ {", ".join(_fmt_f32(v) for v in vals)} ]
fn main() -> i64 {{
entry:
  %cache: ptr = alloca {tot_e * 2}:i64
  br z(0:i64)
z(%zi: i64):
  %zm: bool = lt.i64 %zi, {tot_e}:i64
  br %zm, zb(%zi), go
zb(%zj: i64):
  %zo: i64 = shl.i64 %zj, 1:i64
  %zp: ptr = ptradd.ptr %cache, %zo
  store16.f32 %zp, -7.5:f32
  %zj2: i64 = add.i64 %zj, 1:i64
  br z(%zj2)
go:
  %src: ptr = data SRC
  call {fn_name}(%cache, %src, {pos}:i64, 1:i64, {n_heads}:i64, {hdim}:i64)
  call {fn_name}(%cache, %src, -1:i64, 0:i64, {n_heads}:i64, {hdim}:i64)
  %base: i64 = mul.i64 {pos * n_heads * hdim + hdim}:i64, 2:i64
  %p0: ptr = ptradd.ptr %cache, %base
  br rd(0:i64)
rd(%ri: i64):
  %rm: bool = lt.i64 %ri, {hdim}:i64
  br %rm, rdb(%ri), chk_sent
rdb(%rj: i64):
  %ro: i64 = shl.i64 %rj, 1:i64
  %rp: ptr = ptradd.ptr %p0, %ro
  %rv: f32 = load16.f32 %rp
  call _emit_f32(%rv)
  %rj2: i64 = add.i64 %rj, 1:i64
  br rd(%rj2)
chk_sent:
  %s0: f32 = load16.f32 %cache
  call _emit_f32(%s0)
  ret 0:i64
}}
"""
        return KernelProblemSpec(
            prob_id=prob_id,
            family="fp16_storage_kv",
            archetype="f16_strided_slot_write_cpu",
            fn_name=fn_name,
            params=(
                ("%cache_f16", "ptr"),
                ("%src_f32", "ptr"),
                ("%slot", "i64"),
                ("%head", "i64"),
                ("%n_heads", "i64"),
                ("%dim", "i64"),
            ),
            ret="void",
            effects=(),
            is_kernel=False,
            workgroup=None,
            shared_bytes=None,
            imports=("std/math.rig",),
            contract=(
                "Write `%dim` FP32 values from `%src_f32` into 3D FP16 cache `%cache_f16` at `[%slot][%head][0..%dim-1]` "
                "(element base `(%slot * %n_heads + %head) * %dim`, byte stride 2 via `store16.f32`). "
                "No-op if `%dim <= 0`, `%slot < 0`, `%head < 0`, or `%head >= %n_heads`."
            ),
            acceptance_desc="Verified strided FP16 slot write + untouched neighbor sentinel + OOB guard.",
            stub_body="entry:\n  ret",
            reference_body=body,
            oracle_driver=drv,
            oracle_mode="f32_vec",
            expected_values=tuple(qvals + [-7.5]),
            tol=1e-3,
        )

    # GPU vector FP16 AXPY: dst_f16[i] = f16(a_f16[i] * alpha + b_f32[i])
    n = 64
    alpha = round(rng.uniform(0.25, 2.0), 3)
    alpha_bits = struct.unpack("<I", struct.pack("<f", alpha))[0]
    fn_name = f"kc_gpu_f16_axpy_v4_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name
    body = """entry:
  %gi: i64 = global_id 0:i64
  %n4: i64 = shr.i64 %n, 2:i64
  %oob: bool = ge.i64 %gi, %n4
  br %oob, done, work
work:
  %hoff: i64 = shl.i64 %gi, 3:i64
  %foff: i64 = shl.i64 %gi, 4:i64
  %ap: ptr = ptradd.ptr %a_f16, %hoff
  %bp: ptr = ptradd.ptr %b_f32, %foff
  %dp: ptr = ptradd.ptr %dst_f16, %hoff
  %av: f32x4 = load16.f32x4 %ap
  %bv: f32x4 = load.f32x4 %bp
  %al: f32 = bitcast.f32 %alpha_bits
  %alv: f32x4 = splat.f32x4 %al
  %prod: f32x4 = mul.f32x4 %av, %alv
  %sum: f32x4 = add.f32x4 %prod, %bv
  store16.f32x4 %dp, %sum
  br done
done:
  ret"""
    a_raw = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
    a_bits = [f32_to_f16_bits(v) for v in a_raw]
    a_q = [f16_bits_to_f32(b) for b in a_bits]
    b_vals = [round(rng.uniform(-1.5, 1.5), 3) for _ in range(n)]
    exp = [f16_bits_to_f32(f32_to_f16_bits(a * alpha + b)) for a, b in zip(a_q, b_vals)]

    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data B_VEC: f32 [ {", ".join(_fmt_f32(v) for v in b_vals)} ]
fn main() -> i64 {{
entry:
  %dst: ptr = alloca {n * 2}:i64
  %a16: ptr = alloca {n * 2}:i64
{chr(10).join(_store_u16_list("%a16", a_bits, "ha_"))}
  %b: ptr = data B_VEC
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %dst
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %a16
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %p2, %b
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %p3, {n}:i64
  %p4: ptr = ptradd.ptr %pc, 32:i64
  store.i64 %p4, {alpha_bits}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, 1:i64, 1:i64, 1:i64
  br rd(0:i64)
rd(%ri: i64):
  %rm: bool = lt.i64 %ri, 16:i64
  br %rm, rdb(%ri), fin
rdb(%rj: i64):
  %ro: i64 = shl.i64 %rj, 1:i64
  %rp: ptr = ptradd.ptr %dst, %ro
  %rv: f32 = load16.f32 %rp
  call _emit_f32(%rv)
  %rj2: i64 = add.i64 %rj, 1:i64
  br rd(%rj2)
fin:
  ret 0:i64
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="fp16_storage_kv",
        archetype="gpu_f16_axpy_v4",
        fn_name=fn_name,
        params=(("%dst_f16", "ptr"), ("%a_f16", "ptr"), ("%b_f32", "ptr"), ("%n", "i64"), ("%alpha_bits", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(64, 1, 1),
        shared_bytes=None,
        imports=(),
        contract=(
            "Vulkan 1.2 16-bit-storage vector kernel (`workgroup [64, 1, 1]`, `%n` multiple of 4): "
            "each thread `gi = global_id(0)` processes 4 elements (`gi < n/4`): load 4 FP16s via `load16.f32x4` "
            "(offset `gi*8`), load 4 FP32s via `load.f32x4` (offset `gi*16`), compute `a * bitcast.f32(%alpha_bits) + b` "
            "using `mul.f32x4` + `add.f32x4`, and write 4 FP16s via `store16.f32x4` to `%dst_f16 + gi*8`."
        ),
        acceptance_desc="Validated with spirv-val (vulkan1.2) and cpu_dispatch on 64 FP16 elements.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=tuple(exp[:16]),
        tol=5e-3,
    )


# ---------------------------------------------------------------------------
# Family 3: Bit-Packed Q4/Q8 Quantized Unpacking & AVX2 / GA104 Subgroup GEMV
# ---------------------------------------------------------------------------

def _pack_u4_words(vals_q: list[int], zp: int) -> list[int]:
    words: list[int] = []
    for i in range(0, len(vals_q), 8):
        w = 0
        for j in range(8):
            nib = max(0, min(15, vals_q[i + j] + zp))
            w |= (nib & 0xF) << (4 * j)
        words.append(w)
    return words


def _gen_quant_u4_avx2_dot_cpu(rng: random.Random, idx: int) -> KernelProblemSpec:
    zp = (8, 7)[idx % 2]
    tile_sz = (64, 32)[idx % 2]
    tile_shift = 3 if tile_sz == 64 else 2  # words per tile = 8 or 4
    k = 128
    fn_name = f"kc_u4_avx2_dot_t{tile_sz}_z{zp}_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    body = f"""entry:
  %empty: bool = le.i64 %k, 0:i64
  br %empty, ret_z, start
start:
  %n_words: i64 = shr.i64 %k, 3:i64
  %sh_p: ptr = alloca 32:i64
  %s0: ptr = ptradd.ptr %sh_p, 0:i64
  store32.i64 %s0, 0:i64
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
  %shifts: i32x8 = loadu.i32x8 %sh_p
  %m15: i32x8 = splat.i32x8 15:i64
  %czp: i32x8 = splat.i32x8 {zp}:i64
  %z8: f32x8 = splat.f32x8 0.0:f32
  br loop(0:i64, %z8)
loop(%wi: i64, %acc: f32x8):
  %woff: i64 = shl.i64 %wi, 2:i64
  %wp: ptr = ptradd.ptr %w_u4, %woff
  %word: i64 = load32.i64 %wp
  %wv: i32x8 = splat.i32x8 %word
  %shv: i32x8 = shr.i32x8 %wv, %shifts
  %nib: i32x8 = and.i32x8 %shv, %m15
  %qv: i32x8 = sub.i32x8 %nib, %czp
  %qf: f32x8 = sitofp.f32x8 %qv
  %tile: i64 = shr.i64 %wi, {tile_shift}:i64
  %soff: i64 = shl.i64 %tile, 1:i64
  %sp: ptr = ptradd.ptr %scales_f16, %soff
  %sc: f32 = load16.f32 %sp
  %scv: f32x8 = splat.f32x8 %sc
  %wf: f32x8 = mul.f32x8 %qf, %scv
  %xoff: i64 = shl.i64 %wi, 5:i64
  %xp: ptr = ptradd.ptr %x, %xoff
  %xv: f32x8 = loadu.f32x8 %xp
  %acc2: f32x8 = fma.f32x8 %wf, %xv, %acc
  %wi2: i64 = add.i64 %wi, 1:i64
  %more: bool = lt.i64 %wi2, %n_words
  br %more, loop(%wi2, %acc2), done(%acc2)
ret_z:
  ret 0.0:f32
done(%fa: f32x8):
  %rb: ptr = alloca 32:i64
  storeu.f32x8 %rb, %fa
  %r0: f32 = load.f32 %rb
  %rp1: ptr = ptradd.ptr %rb, 4:i64
  %r1: f32 = load.f32 %rp1
  %rp2: ptr = ptradd.ptr %rb, 8:i64
  %r2: f32 = load.f32 %rp2
  %rp3: ptr = ptradd.ptr %rb, 12:i64
  %r3: f32 = load.f32 %rp3
  %rp4: ptr = ptradd.ptr %rb, 16:i64
  %r4: f32 = load.f32 %rp4
  %rp5: ptr = ptradd.ptr %rb, 20:i64
  %r5: f32 = load.f32 %rp5
  %rp6: ptr = ptradd.ptr %rb, 24:i64
  %r6: f32 = load.f32 %rp6
  %rp7: ptr = ptradd.ptr %rb, 28:i64
  %r7: f32 = load.f32 %rp7
  %a01: f32 = add.f32 %r0, %r1
  %a23: f32 = add.f32 %r2, %r3
  %a45: f32 = add.f32 %r4, %r5
  %a67: f32 = add.f32 %r6, %r7
  %a03: f32 = add.f32 %a01, %a23
  %a47: f32 = add.f32 %a45, %a67
  %tot: f32 = add.f32 %a03, %a47
  ret %tot"""

    q_vals = [rng.randint(-zp, 15 - zp) for _ in range(k)]
    words = _pack_u4_words(q_vals, zp)
    n_tiles = k // tile_sz
    sc_raw = [round(rng.uniform(0.05, 0.5), 3) for _ in range(n_tiles)]
    sc_bits = [f32_to_f16_bits(s) for s in sc_raw]
    sc_q = [f16_bits_to_f32(b) for b in sc_bits]
    x_vals = [round(rng.uniform(-1.5, 1.5), 3) for _ in range(k)]
    exp = sum((q_vals[i] * sc_q[i // tile_sz]) * x_vals[i] for i in range(k))

    drv = f"""import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data W_U4: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in words)} ]
data X_F32: f32 [ {", ".join(_fmt_f32(v) for v in x_vals)} ]
fn main() -> i64 {{
entry:
  %w: ptr = data W_U4
  %x: ptr = data X_F32
  %sc: ptr = alloca {n_tiles * 2}:i64
{chr(10).join(_store_u16_list("%sc", sc_bits, "sc_"))}
  %r0: f32 = call {fn_name}(%w, %sc, %x, {k}:i64)
  %r1: f32 = call {fn_name}(%w, %sc, %x, 0:i64)
  call _emit_f32(%r0)
  call _emit_f32(%r1)
  ret 0:i64
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="quant_bitpack_gemv",
        archetype=f"u4_avx2_dot_t{tile_sz}_z{zp}",
        fn_name=fn_name,
        params=(("%w_u4", "ptr"), ("%scales_f16", "ptr"), ("%x", "ptr"), ("%k", "i64")),
        ret="f32",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=(
            f"AVX2 `i32x8`/`f32x8` dot product of `%k` 4-bit weights (`%k % {tile_sz} == 0`, 8 unsigned nibbles per `u32` "
            f"in `%w_u4`, zero-point `{zp}`, one IEEE FP16 scale per `{tile_sz}` weights in `%scales_f16` via `load16.f32`) "
            f"with FP32 vector `%x`. Use `splat.i32x8`, variable-shift `shr.i32x8`, `and.i32x8`, `sub.i32x8`, `sitofp.f32x8`, "
            f"`fma.f32x8`, and horizontal reduction via 32B `alloca` + `storeu.f32x8`. Return `0.0:f32` if `%k <= 0`."
        ),
        acceptance_desc=f"Verified AVX2 bit-packed Q4 dot (tile={tile_sz}, zp={zp}) on k={k}, 0.",
        stub_body="entry:\n  ret 0.0:f32",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=(exp, 0.0),
        tol=1e-3,
    )


def _gen_quant_gpu_i32x4_sg_gemv(rng: random.Random, idx: int) -> KernelProblemSpec:
    rpw = (1, 2)[idx % 2]
    zp = (8, 7)[idx % 2]
    rows = 4 * rpw
    cols = rng.choice([256, 320])
    fn_name = f"kc_gpu_u4_gemv_{rpw}row_z{zp}_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if rpw == 1:
        body = f"""entry:
  %wg: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %row0: i64 = shl.i64 %wg, 2:i64
  %row: i64 = add.i64 %row0, %sg
  %oob: bool = ge.i64 %row, %rows
  br %oob, done, active
active:
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %n_words: i64 = shr.i64 %cols, 3:i64
  %rw_b: i64 = shr.i64 %cols, 1:i64
  %rs_b: i64 = shr.i64 %cols, 5:i64
  %rwo: i64 = mul.i64 %row, %rw_b
  %rso: i64 = mul.i64 %row, %rs_b
  %rw: ptr = ptradd.ptr %w_u4, %rwo
  %rs: ptr = ptradd.ptr %scales_f16, %rso
  %sh_lo: i32x4 = vec4.i32x4 0:i32, 4:i32, 8:i32, 12:i32
  %sh_hi: i32x4 = vec4.i32x4 16:i32, 20:i32, 24:i32, 28:i32
  %m15: i32x4 = splat.i32x4 15:i32
  %nzp: f32x4 = splat.f32x4 -{float(zp)}:f32
  br chk(%lane, 0.0:f32)
chk(%wi: i64, %acc: f32):
  %more: bool = lt.i64 %wi, %n_words
  br %more, step(%wi, %acc), red(%acc)
step(%wb: i64, %ab: f32):
  %woff: i64 = shl.i64 %wb, 2:i64
  %wp: ptr = ptradd.ptr %rw, %woff
  %w32: i32 = load.i32 %wp
  %tile: i64 = shr.i64 %wb, 3:i64
  %soff: i64 = shl.i64 %tile, 1:i64
  %sp: ptr = ptradd.ptr %rs, %soff
  %sc: f32 = load16.f32 %sp
  %xoff: i64 = shl.i64 %wb, 5:i64
  %px0: ptr = ptradd.ptr %x, %xoff
  %xv0: f32x4 = load.f32x4 %px0
  %px1: ptr = ptradd.ptr %px0, 16:i64
  %xv1: f32x4 = load.f32x4 %px1
  %sx0: f32 = dot4.f32 %xv0, %nzp
  %sx1: f32 = dot4.f32 %xv1, %nzp
  %sx: f32 = add.f32 %sx0, %sx1
  %wv: i32x4 = splat.i32x4 %w32
  %lo: i32x4 = shr.i32x4 %wv, %sh_lo
  %hi: i32x4 = shr.i32x4 %wv, %sh_hi
  %n0: i32x4 = and.i32x4 %lo, %m15
  %n1: i32x4 = and.i32x4 %hi, %m15
  %f0: f32x4 = sitofp.f32x4 %n0
  %f1: f32x4 = sitofp.f32x4 %n1
  %d0: f32 = dot4.f32 %f0, %xv0
  %d1: f32 = dot4.f32 %f1, %xv1
  %d8: f32 = add.f32 %d0, %d1
  %d8c: f32 = add.f32 %d8, %sx
  %na: f32 = fma.f32 %d8c, %sc, %ab
  %wb2: i64 = add.i64 %wb, 32:i64
  br chk(%wb2, %na)
red(%part: f32):
  %sum: f32 = sg_add.f32 %part
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, store_r(%sum), done
store_r(%val: f32):
  %oo: i64 = shl.i64 %row, 2:i64
  %op: ptr = ptradd.ptr %out, %oo
  store.f32 %op, %val
  br done
done:
  ret"""
    else:
        body = f"""entry:
  %wg: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %widx0: i64 = shl.i64 %wg, 2:i64
  %widx: i64 = add.i64 %widx0, %sg
  %row0: i64 = shl.i64 %widx, 1:i64
  %oob: bool = ge.i64 %row0, %rows
  br %oob, done, active
active:
  %row1_raw: i64 = add.i64 %row0, 1:i64
  %has_r1: bool = lt.i64 %row1_raw, %rows
  %row1: i64 = select.i64 %has_r1, %row1_raw, %row0
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %n_words: i64 = shr.i64 %cols, 3:i64
  %rw_b: i64 = shr.i64 %cols, 1:i64
  %rs_b: i64 = shr.i64 %cols, 5:i64
  %rwo0: i64 = mul.i64 %row0, %rw_b
  %rwo1: i64 = mul.i64 %row1, %rw_b
  %rw0: ptr = ptradd.ptr %w_u4, %rwo0
  %rw1: ptr = ptradd.ptr %w_u4, %rwo1
  %rso0: i64 = mul.i64 %row0, %rs_b
  %rso1: i64 = mul.i64 %row1, %rs_b
  %rs0: ptr = ptradd.ptr %scales_f16, %rso0
  %rs1: ptr = ptradd.ptr %scales_f16, %rso1
  %sh_lo: i32x4 = vec4.i32x4 0:i32, 4:i32, 8:i32, 12:i32
  %sh_hi: i32x4 = vec4.i32x4 16:i32, 20:i32, 24:i32, 28:i32
  %m15: i32x4 = splat.i32x4 15:i32
  %nzp: f32x4 = splat.f32x4 -{float(zp)}:f32
  br chk(%lane, 0.0:f32, 0.0:f32)
chk(%wi: i64, %a0: f32, %a1: f32):
  %more: bool = lt.i64 %wi, %n_words
  br %more, step(%wi, %a0, %a1), red(%a0, %a1)
step(%wb: i64, %ab0: f32, %ab1: f32):
  %woff: i64 = shl.i64 %wb, 2:i64
  %tile: i64 = shr.i64 %wb, 3:i64
  %soff: i64 = shl.i64 %tile, 1:i64
  %xoff: i64 = shl.i64 %wb, 5:i64
  %px0: ptr = ptradd.ptr %x, %xoff
  %xv0: f32x4 = load.f32x4 %px0
  %px1: ptr = ptradd.ptr %px0, 16:i64
  %xv1: f32x4 = load.f32x4 %px1
  %sx0: f32 = dot4.f32 %xv0, %nzp
  %sx1: f32 = dot4.f32 %xv1, %nzp
  %sx: f32 = add.f32 %sx0, %sx1
  %wp0: ptr = ptradd.ptr %rw0, %woff
  %w0: i32 = load.i32 %wp0
  %sp0: ptr = ptradd.ptr %rs0, %soff
  %sc0: f32 = load16.f32 %sp0
  %wp1: ptr = ptradd.ptr %rw1, %woff
  %w1: i32 = load.i32 %wp1
  %sp1: ptr = ptradd.ptr %rs1, %soff
  %sc1: f32 = load16.f32 %sp1
  %wv0: i32x4 = splat.i32x4 %w0
  %lo0: i32x4 = shr.i32x4 %wv0, %sh_lo
  %hi0: i32x4 = shr.i32x4 %wv0, %sh_hi
  %n0_0: i32x4 = and.i32x4 %lo0, %m15
  %n1_0: i32x4 = and.i32x4 %hi0, %m15
  %f0_0: f32x4 = sitofp.f32x4 %n0_0
  %f1_0: f32x4 = sitofp.f32x4 %n1_0
  %d0_0: f32 = dot4.f32 %f0_0, %xv0
  %d1_0: f32 = dot4.f32 %f1_0, %xv1
  %d8_0: f32 = add.f32 %d0_0, %d1_0
  %d8c_0: f32 = add.f32 %d8_0, %sx
  %na0: f32 = fma.f32 %d8c_0, %sc0, %ab0
  %wv1: i32x4 = splat.i32x4 %w1
  %lo1: i32x4 = shr.i32x4 %wv1, %sh_lo
  %hi1: i32x4 = shr.i32x4 %wv1, %sh_hi
  %n0_1: i32x4 = and.i32x4 %lo1, %m15
  %n1_1: i32x4 = and.i32x4 %hi1, %m15
  %f0_1: f32x4 = sitofp.f32x4 %n0_1
  %f1_1: f32x4 = sitofp.f32x4 %n1_1
  %d0_1: f32 = dot4.f32 %f0_1, %xv0
  %d1_1: f32 = dot4.f32 %f1_1, %xv1
  %d8_1: f32 = add.f32 %d0_1, %d1_1
  %d8c_1: f32 = add.f32 %d8_1, %sx
  %na1: f32 = fma.f32 %d8c_1, %sc1, %ab1
  %wb2: i64 = add.i64 %wb, 32:i64
  br chk(%wb2, %na0, %na1)
red(%p0: f32, %p1: f32):
  %s0: f32 = sg_add.f32 %p0
  %s1: f32 = sg_add.f32 %p1
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, store0(%s0, %s1), done
store0(%v0: f32, %v1: f32):
  %oo0: i64 = shl.i64 %row0, 2:i64
  %op0: ptr = ptradd.ptr %out, %oo0
  store.f32 %op0, %v0
  br %has_r1, store1(%op0, %v1), done
store1(%op0b: ptr, %v1b: f32):
  %op1: ptr = ptradd.ptr %op0b, 4:i64
  store.f32 %op1, %v1b
  br done
done:
  ret"""

    all_words: list[int] = []
    all_sc_bits: list[int] = []
    x_vals = [round(rng.uniform(-1.5, 1.5), 3) for _ in range(cols)]
    exp: list[float] = []
    n_tiles = cols // 64
    for _ in range(rows):
        q_row = [rng.randint(-zp, 15 - zp) for _ in range(cols)]
        all_words.extend(_pack_u4_words(q_row, zp))
        sc_raw = [round(rng.uniform(0.05, 0.4), 3) for _ in range(n_tiles)]
        sc_b = [f32_to_f16_bits(s) for s in sc_raw]
        all_sc_bits.extend(sc_b)
        sc_q = [f16_bits_to_f32(b) for b in sc_b]
        exp.append(sum((q_row[c] * sc_q[c // 64]) * x_vals[c] for c in range(cols)))

    rows_wg = 4 * rpw
    gx = (rows + rows_wg - 1) // rows_wg
    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data W_U4: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in all_words)} ]
data X_F32: f32 [ {", ".join(_fmt_f32(v) for v in x_vals)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca {rows * 4}:i64
  %w: ptr = data W_U4
  %x: ptr = data X_F32
  %sc: ptr = alloca {len(all_sc_bits) * 2}:i64
{chr(10).join(_store_u16_list("%sc", all_sc_bits, "sc_"))}
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %w
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %p2, %sc
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.ptr %p3, %x
  %p4: ptr = ptradd.ptr %pc, 32:i64
  store.i64 %p4, {rows}:i64
  %p5: ptr = ptradd.ptr %pc, 40:i64
  store.i64 %p5, {cols}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, {gx}:i64, 1:i64, 1:i64
{_emit_f32_buf_dump("%out", rows)}
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="quant_bitpack_gemv",
        archetype=f"gpu_u4_gemv_{rpw}row_z{zp}",
        fn_name=fn_name,
        params=(("%out", "ptr"), ("%w_u4", "ptr"), ("%scales_f16", "ptr"), ("%x", "ptr"), ("%rows", "i64"), ("%cols", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(128, 1, 1),
        shared_bytes=None,
        imports=(),
        contract=(
            f"GA104 Vulkan 1.2 subgroup GEMV (`workgroup [128, 1, 1]`, {rpw} row(s) per 32-lane warp) multiplying "
            f"4-bit packed matrix `%w_u4` (`[%rows, %cols]`, `%cols % 64 == 0`, 8 nibbles/`u32`, zero-point `{zp}`, "
            f"1 FP16 scale per 64 weights in `%scales_f16`) by FP32 `%x`. Use native 32-bit `load.i32`, `i32x4` shifts/masks, "
            f"`sitofp.f32x4`, `load.f32x4`, `dot4.f32`, `-zp * sum(x)` identity, and `sg_add.f32`."
        ),
        acceptance_desc=f"Validated with spirv-val (vulkan1.2) and cpu_dispatch on [{rows}x{cols}] Q4 matrix.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=tuple(exp),
        tol=2e-3,
    )


# ---------------------------------------------------------------------------
# Family 4: Online Softmax, Flash-Decoding Split-KV, RoPE, LDS Argmax & Tree Walk
# ---------------------------------------------------------------------------

def _gen_flash_gpu_online_attn(rng: random.Random, idx: int) -> KernelProblemSpec:
    split_kv = (idx % 2) == 1
    n_heads, hd, seq_len = 2, 16, rng.choice([6, 10, 14])
    fn_name = f"kc_gpu_flash_attn_{'split4w' if split_kv else '1warp'}_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if not split_kv:
        wg = (32, 1, 1)
        sh_b = None
        body = """entry:
  %h: i64 = group_id 0:i64
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %d0: i64 = shl.i64 %lane, 2:i64
  %in_d: bool = lt.i64 %d0, %hd
  %stride_b: i64 = mul.i64 %n_heads, %hd
  %kv_step_b: i64 = shl.i64 %stride_b, 1:i64
  %h_hd: i64 = mul.i64 %h, %hd
  %qe: i64 = add.i64 %h_hd, %d0
  %qbo: i64 = shl.i64 %qe, 2:i64
  %kbo: i64 = shl.i64 %qe, 1:i64
  %qp: ptr = ptradd.ptr %q, %qbo
  %kc0: ptr = ptradd.ptr %k_f16, %kbo
  %vc0: ptr = ptradd.ptr %v_f16, %kbo
  %hdf: f32 = sitofp.f32 %hd
  %inv_shd: f32 = rsqrt.f32 %hdf
  %z4: f32x4 = splat.f32x4 0.0:f32
  br %in_d, lq, zq
lq:
  %ql: f32x4 = load.f32x4 %qp
  br hq(%ql)
zq:
  br hq(%z4)
hq(%qv: f32x4):
  br t_chk(0:i64, -1000000000.0:f32, 0.0:f32, %z4)
t_chk(%t: i64, %m: f32, %l: f32, %acc: f32x4):
  %more: bool = lt.i64 %t, %seq_len
  br %more, t_body(%t, %m, %l, %acc), t_done(%l, %acc)
t_body(%tb: i64, %mb: f32, %lb: f32, %accb: f32x4):
  %toff: i64 = mul.i64 %tb, %kv_step_b
  br %in_d, lk(%toff), sk
lk(%tok: i64):
  %kp: ptr = ptradd.ptr %kc0, %tok
  %kv: f32x4 = load16.f32x4 %kp
  %dpk: f32 = dot4.f32 %qv, %kv
  br hd_dot(%dpk)
sk:
  br hd_dot(0.0:f32)
hd_dot(%dp: f32):
  %raw: f32 = sg_add.f32 %dp
  %sc: f32 = mul.f32 %raw, %inv_shd
  %mn: f32 = max.f32 %mb, %sc
  %dm: f32 = sub.f32 %mb, %mn
  %al: f32 = exp.f32 %dm
  %ds: f32 = sub.f32 %sc, %mn
  %p: f32 = exp.f32 %ds
  %ln: f32 = fma.f32 %lb, %al, %p
  br %in_d, lv(%toff, %al, %p, %accb), sv(%accb)
lv(%tov: i64, %alv: f32, %pv: f32, %accv: f32x4):
  %vp: ptr = ptradd.ptr %vc0, %tov
  %vv: f32x4 = load16.f32x4 %vp
  %al4: f32x4 = splat.f32x4 %alv
  %p4: f32x4 = splat.f32x4 %pv
  %a_sc: f32x4 = mul.f32x4 %accv, %al4
  %v_sc: f32x4 = mul.f32x4 %vv, %p4
  %au: f32x4 = add.f32x4 %a_sc, %v_sc
  br ha(%au)
sv(%accs: f32x4):
  br ha(%accs)
ha(%acc2: f32x4):
  %t2: i64 = add.i64 %tb, 1:i64
  br t_chk(%t2, %mn, %ln, %acc2)
t_done(%lf: f32, %af: f32x4):
  br %in_d, st(%lf, %af), done
st(%lff: f32, %aff: f32x4):
  %il: f32 = div.f32 1.0:f32, %lff
  %il4: f32x4 = splat.f32x4 %il
  %ov: f32x4 = mul.f32x4 %aff, %il4
  %op: ptr = ptradd.ptr %out, %qbo
  store.f32x4 %op, %ov
  br done
done:
  ret"""
        contract = (
            "1-warp-per-head (`workgroup [32, 1, 1]`) Vulkan online Flash-Decoding attention over FP16 K/V caches "
            "`[t][h][d]` (`%hd <= 128`, multiple of 4). Lane `sg_lane` owns `d0 = lane*4`; keep `sg_add.f32` convergent "
            "across all 32 lanes, load FP16 K/V via `load16.f32x4`, maintain online `(m, l, acc)` softmax state, and store `acc / l`."
        )
    else:
        wg = (128, 1, 1)
        sh_b = 2080  # 16B m + 16B l + 4*512B acc = 2080B
        body = """entry:
  %h: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %d0: i64 = shl.i64 %lane, 2:i64
  %in_d: bool = lt.i64 %d0, %hd
  %stride_b: i64 = mul.i64 %n_heads, %hd
  %kv_step_b: i64 = shl.i64 %stride_b, 1:i64
  %h_hd: i64 = mul.i64 %h, %hd
  %qe: i64 = add.i64 %h_hd, %d0
  %qbo: i64 = shl.i64 %qe, 2:i64
  %kbo: i64 = shl.i64 %qe, 1:i64
  %qp: ptr = ptradd.ptr %q, %qbo
  %kc0: ptr = ptradd.ptr %k_f16, %kbo
  %vc0: ptr = ptradd.ptr %v_f16, %kbo
  %hdf: f32 = sitofp.f32 %hd
  %inv_shd: f32 = rsqrt.f32 %hdf
  %z4: f32x4 = splat.f32x4 0.0:f32
  br %in_d, lq, zq
lq:
  %ql: f32x4 = load.f32x4 %qp
  br hq(%ql)
zq:
  br hq(%z4)
hq(%qv: f32x4):
  br t_chk(%sg, -1000000000.0:f32, 0.0:f32, %z4)
t_chk(%t: i64, %m: f32, %l: f32, %acc: f32x4):
  %more: bool = lt.i64 %t, %seq_len
  br %more, t_body(%t, %m, %l, %acc), t_done(%m, %l, %acc)
t_body(%tb: i64, %mb: f32, %lb: f32, %accb: f32x4):
  %toff: i64 = mul.i64 %tb, %kv_step_b
  br %in_d, lk(%toff), sk
lk(%tok: i64):
  %kp: ptr = ptradd.ptr %kc0, %tok
  %kv: f32x4 = load16.f32x4 %kp
  %dpk: f32 = dot4.f32 %qv, %kv
  br hd_dot(%dpk)
sk:
  br hd_dot(0.0:f32)
hd_dot(%dp: f32):
  %raw: f32 = sg_add.f32 %dp
  %sc: f32 = mul.f32 %raw, %inv_shd
  %mn: f32 = max.f32 %mb, %sc
  %dm: f32 = sub.f32 %mb, %mn
  %al: f32 = exp.f32 %dm
  %ds: f32 = sub.f32 %sc, %mn
  %p: f32 = exp.f32 %ds
  %ln: f32 = fma.f32 %lb, %al, %p
  br %in_d, lv(%toff, %al, %p, %accb), sv(%accb)
lv(%tov: i64, %alv: f32, %pv: f32, %accv: f32x4):
  %vp: ptr = ptradd.ptr %vc0, %tov
  %vv: f32x4 = load16.f32x4 %vp
  %al4: f32x4 = splat.f32x4 %alv
  %p4: f32x4 = splat.f32x4 %pv
  %a_sc: f32x4 = mul.f32x4 %accv, %al4
  %v_sc: f32x4 = mul.f32x4 %vv, %p4
  %au: f32x4 = add.f32x4 %a_sc, %v_sc
  br ha(%au)
sv(%accs: f32x4):
  br ha(%accs)
ha(%acc2: f32x4):
  %t2: i64 = add.i64 %tb, 4:i64
  br t_chk(%t2, %mn, %ln, %acc2)
t_done(%mf: f32, %lf: f32, %af: f32x4):
  %is_l0: bool = eq.i32 %ln32, 0:i32
  br %is_l0, st_ml(%mf, %lf), st_ac(%af)
st_ml(%mfs: f32, %lfs: f32):
  %mo: i32 = shl.i32 %sg32, 2:i32
  %lo: i32 = add.i32 %mo, 16:i32
  lds_store.f32 %mo, %mfs
  lds_store.f32 %lo, %lfs
  br st_ac(%af)
st_ac(%afs: f32x4):
  br %in_d, st_a(%afs), sync_w
st_a(%afs2: f32x4):
  %sb: i32 = shl.i32 %sg32, 9:i32
  %lb2: i32 = shl.i32 %ln32, 4:i32
  %ao0: i32 = add.i32 %sb, %lb2
  %ao: i32 = add.i32 %ao0, 32:i32
  lds_store.f32x4 %ao, %afs2
  br sync_w
sync_w:
  barrier
  %is_w0: bool = eq.i32 %sg32, 0:i32
  br %is_w0, merge0, done
merge0:
  %m0: f32 = lds_load.f32 0:i32
  %m1: f32 = lds_load.f32 4:i32
  %m2: f32 = lds_load.f32 8:i32
  %m3: f32 = lds_load.f32 12:i32
  %m01: f32 = max.f32 %m0, %m1
  %m23: f32 = max.f32 %m2, %m3
  %mg: f32 = max.f32 %m01, %m23
  %lnb: i32 = shl.i32 %ln32, 4:i32
  %lnb32: i32 = add.i32 %lnb, 32:i32
  br m_chk(0:i32, 0.0:f32, %z4)
m_chk(%w: i32, %lt: f32, %at: f32x4):
  %wm: bool = lt.i32 %w, 4:i32
  br %wm, m_body(%w, %lt, %at), m_done(%lt, %at)
m_body(%wb: i32, %ltb: f32, %atb: f32x4):
  %wmo: i32 = shl.i32 %wb, 2:i32
  %wlo: i32 = add.i32 %wmo, 16:i32
  %lw: f32 = lds_load.f32 %wlo
  %pos_l: bool = gt.f32 %lw, 0.0:f32
  br %pos_l, m_add(%wb, %wmo, %lw, %ltb, %atb), m_next(%wb, %ltb, %atb)
m_add(%wa: i32, %wmoa: i32, %lwa: f32, %lta: f32, %ata: f32x4):
  %mw: f32 = lds_load.f32 %wmoa
  %dmw: f32 = sub.f32 %mw, %mg
  %sw: f32 = exp.f32 %dmw
  %ltn: f32 = fma.f32 %lwa, %sw, %lta
  br %in_d, m_addv(%wa, %sw, %ltn, %ata), m_next(%wa, %ltn, %ata)
m_addv(%wav: i32, %swv: f32, %ltnv: f32, %atav: f32x4):
  %wbo: i32 = shl.i32 %wav, 9:i32
  %wao: i32 = add.i32 %wbo, %lnb32
  %aw: f32x4 = lds_load.f32x4 %wao
  %sw4: f32x4 = splat.f32x4 %swv
  %aws: f32x4 = mul.f32x4 %aw, %sw4
  %atn: f32x4 = add.f32x4 %atav, %aws
  br m_next(%wav, %ltnv, %atn)
m_next(%wn: i32, %ltn2: f32, %atn2: f32x4):
  %w2: i32 = add.i32 %wn, 1:i32
  br m_chk(%w2, %ltn2, %atn2)
m_done(%lff: f32, %aff: f32x4):
  br %in_d, st(%lff, %aff), done
st(%lf2: f32, %af2: f32x4):
  %il: f32 = div.f32 1.0:f32, %lf2
  %il4: f32x4 = splat.f32x4 %il
  %ov: f32x4 = mul.f32x4 %af2, %il4
  %op: ptr = ptradd.ptr %out, %qbo
  store.f32x4 %op, %ov
  br done
done:
  ret"""
        contract = (
            "4-warp Split-KV Flash-Decoding Vulkan kernel (`workgroup [128, 1, 1]`, `shared [2080]`) over FP16 K/V caches "
            "`[t][h][d]` (`%hd <= 128`, multiple of 4). Each warp `sg` scans `t = sg, sg+4, ...` computing local online "
            "`(m, l, acc)` via `load16.f32x4` + `sg_add.f32`, writes partials to LDS (`m` at 0..15, `l` at 16..31, `acc` at 32+sg*512), "
            "calls `barrier`, and warp 0 merges the 4 partials via `exp.f32(m_w - m_glob)` before storing `acc_tot / l_tot`."
        )

    q_vals = [round(rng.uniform(-1.2, 1.2), 3) for _ in range(n_heads * hd)]
    k_raw = [round(rng.uniform(-1.2, 1.2), 3) for _ in range(seq_len * n_heads * hd)]
    v_raw = [round(rng.uniform(-1.2, 1.2), 3) for _ in range(seq_len * n_heads * hd)]
    k_bits = [f32_to_f16_bits(x) for x in k_raw]
    v_bits = [f32_to_f16_bits(x) for x in v_raw]
    k_q = [f16_bits_to_f32(b) for b in k_bits]
    v_q = [f16_bits_to_f32(b) for b in v_bits]
    inv_shd = 1.0 / math.sqrt(hd)
    exp: list[float] = []
    for h in range(n_heads):
        qh = q_vals[h * hd : (h + 1) * hd]
        scores = []
        for t in range(seq_len):
            base = (t * n_heads + h) * hd
            scores.append(sum(qh[d] * k_q[base + d] for d in range(hd)) * inv_shd)
        mx = max(scores)
        ws = [math.exp(s - mx) for s in scores]
        wtot = sum(ws)
        for d in range(hd):
            acc = sum((ws[t] / wtot) * v_q[(t * n_heads + h) * hd + d] for t in range(seq_len))
            exp.append(acc)

    drv = f"""import "std/kcpu.rig"
import "std/math.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data Q_DATA: f32 [ {", ".join(_fmt_f32(v) for v in q_vals)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca {n_heads * hd * 4}:i64
  %q: ptr = data Q_DATA
  %k16: ptr = alloca {len(k_bits) * 2}:i64
{chr(10).join(_store_u16_list("%k16", k_bits, "hk_"))}
  %v16: ptr = alloca {len(v_bits) * 2}:i64
{chr(10).join(_store_u16_list("%v16", v_bits, "hv_"))}
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %q
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %p2, %k16
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.ptr %p3, %v16
  %p4: ptr = ptradd.ptr %pc, 32:i64
  store.i64 %p4, {seq_len}:i64
  %p5: ptr = ptradd.ptr %pc, 40:i64
  store.i64 %p5, {n_heads}:i64
  %p6: ptr = ptradd.ptr %pc, 48:i64
  store.i64 %p6, {hd}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, {n_heads}:i64, 1:i64, 1:i64
{_emit_f32_buf_dump("%out", 16)}
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="flash_attn_softmax",
        archetype=f"gpu_flash_attn_{'split4w' if split_kv else '1warp'}",
        fn_name=fn_name,
        params=(
            ("%out", "ptr"),
            ("%q", "ptr"),
            ("%k_f16", "ptr"),
            ("%v_f16", "ptr"),
            ("%seq_len", "i64"),
            ("%n_heads", "i64"),
            ("%hd", "i64"),
        ),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=wg,
        shared_bytes=sh_b,
        imports=(),
        contract=contract,
        acceptance_desc=f"Validated with spirv-val (vulkan1.2) and cpu_dispatch on {n_heads} heads x seq_len={seq_len} x hd={hd}.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=tuple(exp[:16]),
        tol=2e-3,
    )


def _gen_flash_gpu_lds_argmax(rng: random.Random, idx: int) -> KernelProblemSpec:
    n = rng.choice([128, 200, 300])
    fn_name = f"kc_gpu_lds_argmax_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name
    body = """entry:
  %lid: i64 = local_id 0:i64
  br scan_chk(%lid, -1000000000000000000000000000000.0:f32, 0:i32)
scan_chk(%i: i64, %bv: f32, %bi: i32):
  %more: bool = lt.i64 %i, %n
  br %more, scan_b(%i, %bv, %bi), scan_done(%bv, %bi)
scan_b(%ib: i64, %bvb: f32, %bib: i32):
  %off: i64 = shl.i64 %ib, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %v: f32 = load.f32 %xp
  %gt: bool = gt.f32 %v, %bvb
  %i32v: i32 = trunc.i32 %ib
  %nbv: f32 = select.f32 %gt, %v, %bvb
  %nbi: i32 = select.i32 %gt, %i32v, %bib
  %i2: i64 = add.i64 %ib, 128:i64
  br scan_chk(%i2, %nbv, %nbi)
scan_done(%fbv: f32, %fbi: i32):
  %lid32: i32 = trunc.i32 %lid
  %vo: i32 = shl.i32 %lid32, 2:i32
  %io: i32 = add.i32 %vo, 512:i32
  lds_store.f32 %vo, %fbv
  lds_store.i32 %io, %fbi
  barrier
  %is0: bool = eq.i64 %lid, 0:i64
  br %is0, red_chk(0:i64, -1000000000000000000000000000000.0:f32, 0:i32), done
red_chk(%k: i64, %wv: f32, %wi: i32):
  %rm: bool = lt.i64 %k, 128:i64
  br %rm, red_b(%k, %wv, %wi), red_done(%wi)
red_b(%kb: i64, %wvb: f32, %wib: i32):
  %k32: i32 = trunc.i32 %kb
  %kvo: i32 = shl.i32 %k32, 2:i32
  %kio: i32 = add.i32 %kvo, 512:i32
  %cv: f32 = lds_load.f32 %kvo
  %ci: i32 = lds_load.i32 %kio
  %gtv: bool = gt.f32 %cv, %wvb
  %eqv: bool = eq.f32 %cv, %wvb
  %lti: bool = lt.i32 %ci, %wib
  %tiew: bool = and.bool %eqv, %lti
  %take: bool = or.bool %gtv, %tiew
  %nwv: f32 = select.f32 %take, %cv, %wvb
  %nwi: i32 = select.i32 %take, %ci, %wib
  %k2: i64 = add.i64 %kb, 1:i64
  br red_chk(%k2, %nwv, %nwi)
red_done(%win32: i32):
  %win64: i64 = zext.i64 %win32
  store.i64 %out_idx, %win64
  br done
done:
  ret"""

    xs = [round(rng.uniform(-10.0, 10.0), 2) for _ in range(n)]
    peak_i = rng.randint(5, n - 5)
    xs[peak_i] = 42.5
    if peak_i + 3 < n:
        xs[peak_i + 3] = 42.5  # Deliberate tie to verify lowest-index tie-breaking!
    exp_idx = peak_i

    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_i64_writer_fn()}
data X_DATA: f32 [ {", ".join(_fmt_f32(v) for v in xs)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca 8:i64
  %x: ptr = data X_DATA
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %x
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.i64 %p2, {n}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, 1:i64, 1:i64, 1:i64
  %ans: i64 = load.i64 %out
  call _emit_i64(%ans)
  ret 0:i64
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="flash_attn_softmax",
        archetype="gpu_lds_argmax",
        fn_name=fn_name,
        params=(("%out_idx", "ptr"), ("%x", "ptr"), ("%n", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(128, 1, 1),
        shared_bytes=1024,
        imports=(),
        contract=(
            "Single-workgroup (`workgroup [128, 1, 1]`, `shared [1024]`) Vulkan deterministic argmax kernel. "
            "Each thread scans `%x[lid, lid+128, ...]` keeping `(best_val, best_idx: i32)`, writes to LDS "
            "(values at `0..511`, indices at `512..1023`), calls `barrier`, and thread 0 reduces all 128 slots "
            "breaking exact value ties in favor of the smallest index before storing `zext.i64(win)` to `%out_idx`."
        ),
        acceptance_desc=f"Validated with spirv-val (vulkan1.2) and cpu_dispatch with tie-breaking at idx={peak_i}.",
        stub_body="entry:\n  ret",
        reference_body=body,
        oracle_driver=drv,
        oracle_mode="i64_vec",
        expected_values=(exp_idx,),
    )


# ---------------------------------------------------------------------------
# Family 5: Hardware-Aware Optimization Rewrite Pairs (Slow Baseline -> Fast Optimized!)
# ---------------------------------------------------------------------------

def _gen_opt_cpu_vec_avx2_pair(rng: random.Random, idx: int) -> KernelProblemSpec:
    kind = ("vec_add", "vec_fma", "vec_dot")[idx % 3]
    n = rng.choice([29, 37, 45])  # Non-multiple of 8 to force exact scalar tail!
    fn_name = f"kc_opt_{kind}_avx2_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if kind == "vec_add":
        slow_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = shl.i64 %i, 2:i64
  %pd: ptr = ptradd.ptr %dst, %off
  %ps: ptr = ptradd.ptr %src, %off
  %a: f32 = load.f32 %pd
  %b: f32 = load.f32 %ps
  %s: f32 = add.f32 %a, %b
  store.f32 %pd, %s
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret"""
        fast_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, v_chk(0:i64)
v_chk(%i: i64):
  %i8: i64 = add.i64 %i, 8:i64
  %ok8: bool = le.i64 %i8, %n
  br %ok8, v_body(%i), t_chk(%i)
v_body(%iv: i64):
  %off: i64 = shl.i64 %iv, 2:i64
  %pd: ptr = ptradd.ptr %dst, %off
  %ps: ptr = ptradd.ptr %src, %off
  %va: f32x8 = loadu.f32x8 %pd
  %vb: f32x8 = loadu.f32x8 %ps
  %vs: f32x8 = add.f32x8 %va, %vb
  storeu.f32x8 %pd, %vs
  %iv2: i64 = add.i64 %iv, 8:i64
  br v_chk(%iv2)
t_chk(%ti: i64):
  %tm: bool = lt.i64 %ti, %n
  br %tm, t_body(%ti), done
t_body(%tj: i64):
  %toff: i64 = shl.i64 %tj, 2:i64
  %tpd: ptr = ptradd.ptr %dst, %toff
  %tps: ptr = ptradd.ptr %src, %toff
  %ta: f32 = load.f32 %tpd
  %tb: f32 = load.f32 %tps
  %ts: f32 = add.f32 %ta, %tb
  store.f32 %tpd, %ts
  %tj2: i64 = add.i64 %tj, 1:i64
  br t_chk(%tj2)
done:
  ret"""
        a_v = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(n)]
        b_v = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(n)]
        exp = [a + b for a, b in zip(a_v, b_v)]
        drv = f"""import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data A_INIT: f32 [ {", ".join(_fmt_f32(v) for v in a_v)} ]
data B_SRC: f32 [ {", ".join(_fmt_f32(v) for v in b_v)} ]
fn main() -> i64 {{
entry:
  %dst: ptr = alloca {n * 4}:i64
  %a0: ptr = data A_INIT
  %src: ptr = data B_SRC
  br cp(0:i64)
cp(%ci: i64):
  %cm: bool = lt.i64 %ci, {n}:i64
  br %cm, cpb(%ci), run
cpb(%cj: i64):
  %co: i64 = shl.i64 %cj, 2:i64
  %sp: ptr = ptradd.ptr %a0, %co
  %dp: ptr = ptradd.ptr %dst, %co
  %vv: f32 = load.f32 %sp
  store.f32 %dp, %vv
  %cj2: i64 = add.i64 %cj, 1:i64
  br cp(%cj2)
run:
  call {fn_name}(%dst, %src, {n}:i64)
{_emit_f32_buf_dump("%dst", n)}
}}
"""
        return KernelProblemSpec(
            prob_id=prob_id,
            family="hw_kernel_opt_pairs",
            archetype="opt_vec_add_avx2",
            fn_name=fn_name,
            params=(("%dst", "ptr"), ("%src", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=False,
            workgroup=None,
            shared_bytes=None,
            imports=("std/math.rig",),
            contract=(
                "Optimize the current scalar `f32` in-place vector add (`%dst[i] += %src[i]`) using 8-wide AVX2 "
                "`f32x8` (`loadu.f32x8`, `add.f32x8`, `storeu.f32x8`) for the main loop plus a scalar tail for `%n % 8`."
            ),
            acceptance_desc=f"Exact FP32 parity against scalar baseline on non-multiple-of-8 length n={n}.",
            stub_body=slow_body,
            reference_body=fast_body,
            oracle_driver=drv,
            oracle_mode="f32_vec",
            expected_values=tuple(exp),
            tol=1e-5,
            is_optimization_pair=True,
        )

    if kind == "vec_fma":
        alpha = round(rng.uniform(0.25, 2.5), 3)
        slow_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, loop(0:i64)
loop(%i: i64):
  %off: i64 = shl.i64 %i, 2:i64
  %px: ptr = ptradd.ptr %x, %off
  %py: ptr = ptradd.ptr %y, %off
  %xv: f32 = load.f32 %px
  %yv: f32 = load.f32 %py
  %ny: f32 = fma.f32 %alpha, %xv, %yv
  store.f32 %py, %ny
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2), done
done:
  ret"""
        fast_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, done, start
start:
  %av: f32x8 = splat.f32x8 %alpha
  br v_chk(0:i64)
v_chk(%i: i64):
  %i8: i64 = add.i64 %i, 8:i64
  %ok8: bool = le.i64 %i8, %n
  br %ok8, v_body(%i), t_chk(%i)
v_body(%iv: i64):
  %off: i64 = shl.i64 %iv, 2:i64
  %px: ptr = ptradd.ptr %x, %off
  %py: ptr = ptradd.ptr %y, %off
  %vx: f32x8 = loadu.f32x8 %px
  %vy: f32x8 = loadu.f32x8 %py
  %vn: f32x8 = fma.f32x8 %av, %vx, %vy
  storeu.f32x8 %py, %vn
  %iv2: i64 = add.i64 %iv, 8:i64
  br v_chk(%iv2)
t_chk(%ti: i64):
  %tm: bool = lt.i64 %ti, %n
  br %tm, t_body(%ti), done
t_body(%tj: i64):
  %toff: i64 = shl.i64 %tj, 2:i64
  %tpx: ptr = ptradd.ptr %x, %toff
  %tpy: ptr = ptradd.ptr %y, %toff
  %tx: f32 = load.f32 %tpx
  %ty: f32 = load.f32 %tpy
  %tn: f32 = fma.f32 %alpha, %tx, %ty
  store.f32 %tpy, %tn
  %tj2: i64 = add.i64 %tj, 1:i64
  br t_chk(%tj2)
done:
  ret"""
        x_v = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
        y_v = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
        exp = [alpha * x + y for x, y in zip(x_v, y_v)]
        drv = f"""import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data X_SRC: f32 [ {", ".join(_fmt_f32(v) for v in x_v)} ]
data Y_INIT: f32 [ {", ".join(_fmt_f32(v) for v in y_v)} ]
fn main() -> i64 {{
entry:
  %y: ptr = alloca {n * 4}:i64
  %x: ptr = data X_SRC
  %y0: ptr = data Y_INIT
  br cp(0:i64)
cp(%ci: i64):
  %cm: bool = lt.i64 %ci, {n}:i64
  br %cm, cpb(%ci), run
cpb(%cj: i64):
  %co: i64 = shl.i64 %cj, 2:i64
  %sp: ptr = ptradd.ptr %y0, %co
  %dp: ptr = ptradd.ptr %y, %co
  %vv: f32 = load.f32 %sp
  store.f32 %dp, %vv
  %cj2: i64 = add.i64 %cj, 1:i64
  br cp(%cj2)
run:
  call {fn_name}(%y, %x, {_fmt_f32(alpha)}:f32, {n}:i64)
{_emit_f32_buf_dump("%y", n)}
}}
"""
        return KernelProblemSpec(
            prob_id=prob_id,
            family="hw_kernel_opt_pairs",
            archetype="opt_vec_fma_avx2",
            fn_name=fn_name,
            params=(("%y", "ptr"), ("%x", "ptr"), ("%alpha", "f32"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=False,
            workgroup=None,
            shared_bytes=None,
            imports=("std/math.rig",),
            contract=(
                "Optimize the current scalar `%y[i] = fma(%alpha, %x[i], %y[i])` loop with 8-wide AVX2 `f32x8` "
                "(`splat.f32x8`, `loadu.f32x8`, `fma.f32x8`, `storeu.f32x8`) plus a scalar tail for `%n % 8`."
            ),
            acceptance_desc=f"Exact FP32 parity against scalar FMA baseline on length n={n}.",
            stub_body=slow_body,
            reference_body=fast_body,
            oracle_driver=drv,
            oracle_mode="f32_vec",
            expected_values=tuple(exp),
            tol=1e-4,
            is_optimization_pair=True,
        )

    # vec_dot AVX2
    slow_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, ret_z, loop(0:i64, 0.0:f32)
loop(%i: i64, %acc: f32):
  %off: i64 = shl.i64 %i, 2:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %va: f32 = load.f32 %pa
  %vb: f32 = load.f32 %pb
  %acc2: f32 = fma.f32 %va, %vb, %acc
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %acc2), done(%acc2)
ret_z:
  ret 0.0:f32
done(%res: f32):
  ret %res"""
    fast_body = """entry:
  %empty: bool = le.i64 %n, 0:i64
  br %empty, ret_z, start
start:
  %z8: f32x8 = splat.f32x8 0.0:f32
  br v_chk(0:i64, %z8)
v_chk(%i: i64, %acc: f32x8):
  %i8: i64 = add.i64 %i, 8:i64
  %ok8: bool = le.i64 %i8, %n
  br %ok8, v_body(%i, %acc), v_red(%i, %acc)
v_body(%iv: i64, %av: f32x8):
  %off: i64 = shl.i64 %iv, 2:i64
  %pa: ptr = ptradd.ptr %a, %off
  %pb: ptr = ptradd.ptr %b, %off
  %va: f32x8 = loadu.f32x8 %pa
  %vb: f32x8 = loadu.f32x8 %pb
  %na: f32x8 = fma.f32x8 %va, %vb, %av
  %iv2: i64 = add.i64 %iv, 8:i64
  br v_chk(%iv2, %na)
v_red(%ri: i64, %ra: f32x8):
  %rb: ptr = alloca 32:i64
  storeu.f32x8 %rb, %ra
  %r0: f32 = load.f32 %rb
  %rp1: ptr = ptradd.ptr %rb, 4:i64
  %r1: f32 = load.f32 %rp1
  %rp2: ptr = ptradd.ptr %rb, 8:i64
  %r2: f32 = load.f32 %rp2
  %rp3: ptr = ptradd.ptr %rb, 12:i64
  %r3: f32 = load.f32 %rp3
  %rp4: ptr = ptradd.ptr %rb, 16:i64
  %r4: f32 = load.f32 %rp4
  %rp5: ptr = ptradd.ptr %rb, 20:i64
  %r5: f32 = load.f32 %rp5
  %rp6: ptr = ptradd.ptr %rb, 24:i64
  %r6: f32 = load.f32 %rp6
  %rp7: ptr = ptradd.ptr %rb, 28:i64
  %r7: f32 = load.f32 %rp7
  %a01: f32 = add.f32 %r0, %r1
  %a23: f32 = add.f32 %r2, %r3
  %a45: f32 = add.f32 %r4, %r5
  %a67: f32 = add.f32 %r6, %r7
  %a03: f32 = add.f32 %a01, %a23
  %a47: f32 = add.f32 %a45, %a67
  %hsum: f32 = add.f32 %a03, %a47
  br t_chk(%ri, %hsum)
t_chk(%ti: i64, %ta: f32):
  %tm: bool = lt.i64 %ti, %n
  br %tm, t_body(%ti, %ta), done(%ta)
t_body(%tj: i64, %tb: f32):
  %toff: i64 = shl.i64 %tj, 2:i64
  %tpa: ptr = ptradd.ptr %a, %toff
  %tpb: ptr = ptradd.ptr %b, %toff
  %tva: f32 = load.f32 %tpa
  %tvb: f32 = load.f32 %tpb
  %tna: f32 = fma.f32 %tva, %tvb, %tb
  %tj2: i64 = add.i64 %tj, 1:i64
  br t_chk(%tj2, %tna)
ret_z:
  ret 0.0:f32
done(%res: f32):
  ret %res"""
    a_v = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
    b_v = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
    exp_full = sum(a * b for a, b in zip(a_v, b_v))
    drv = f"""import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data A_V: f32 [ {", ".join(_fmt_f32(v) for v in a_v)} ]
data B_V: f32 [ {", ".join(_fmt_f32(v) for v in b_v)} ]
fn main() -> i64 {{
entry:
  %a: ptr = data A_V
  %b: ptr = data B_V
  %r0: f32 = call {fn_name}(%a, %b, {n}:i64)
  %r1: f32 = call {fn_name}(%a, %b, 0:i64)
  call _emit_f32(%r0)
  call _emit_f32(%r1)
  ret 0:i64
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="hw_kernel_opt_pairs",
        archetype="opt_vec_dot_avx2",
        fn_name=fn_name,
        params=(("%a", "ptr"), ("%b", "ptr"), ("%n", "i64")),
        ret="f32",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=(
            "Optimize the current scalar FP32 dot product using 8-wide AVX2 `f32x8` (`loadu.f32x8`, `fma.f32x8`, "
            "horizontal reduction via 32B `alloca` + `storeu.f32x8`) for the main loop plus a scalar tail for `%n % 8`. Return `0.0:f32` if `%n <= 0`."
        ),
        acceptance_desc=f"Exact FP32 parity against scalar dot baseline on length n={n} and 0.",
        stub_body=slow_body,
        reference_body=fast_body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=(exp_full, 0.0),
        tol=1e-3,
        is_optimization_pair=True,
    )


def _gen_opt_gpu_vec4_kernel_pair(rng: random.Random, idx: int) -> KernelProblemSpec:
    """Slow 1-elem/thread scalar GPU kernel -> fast 4-wide f32x4 vectorized GPU kernel!"""
    kind = ("relu2_gate", "lds_rms")[idx % 2]
    n = 128
    fn_name = f"kc_opt_gpu_{kind}_v4_{idx}"
    guard_curriculum_fn_name(fn_name)
    prob_id = fn_name

    if kind == "relu2_gate":
        slow_body = """entry:
  %i: i64 = global_id 0:i64
  %oob: bool = ge.i64 %i, %n
  br %oob, done, work
work:
  %off: i64 = shl.i64 %i, 2:i64
  %gp: ptr = ptradd.ptr %gate, %off
  %up_p: ptr = ptradd.ptr %up, %off
  %g: f32 = load.f32 %gp
  %u: f32 = load.f32 %up_p
  %pos: f32 = max.f32 %g, 0.0:f32
  %sq: f32 = mul.f32 %pos, %pos
  %res: f32 = mul.f32 %sq, %u
  store.f32 %gp, %res
  br done
done:
  ret"""
        fast_body = """entry:
  %gi: i64 = global_id 0:i64
  %n4: i64 = shr.i64 %n, 2:i64
  %oob: bool = ge.i64 %gi, %n4
  br %oob, done, work
work:
  %off: i64 = shl.i64 %gi, 4:i64
  %gp: ptr = ptradd.ptr %gate, %off
  %up_p: ptr = ptradd.ptr %up, %off
  %gv: f32x4 = load.f32x4 %gp
  %uv: f32x4 = load.f32x4 %up_p
  %z4: f32x4 = splat.f32x4 0.0:f32
  %pos: f32x4 = max.f32x4 %gv, %z4
  %sq: f32x4 = mul.f32x4 %pos, %pos
  %res: f32x4 = mul.f32x4 %sq, %uv
  store.f32x4 %gp, %res
  br done
done:
  ret"""
        g_v = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
        u_v = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
        exp = [(max(g, 0.0) ** 2) * u for g, u in zip(g_v, u_v)]
        drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data G_INIT: f32 [ {", ".join(_fmt_f32(v) for v in g_v)} ]
data U_SRC: f32 [ {", ".join(_fmt_f32(v) for v in u_v)} ]
fn main() -> i64 {{
entry:
  %gate: ptr = alloca {n * 4}:i64
  %g0: ptr = data G_INIT
  %up: ptr = data U_SRC
  br cp(0:i64)
cp(%ci: i64):
  %cm: bool = lt.i64 %ci, {n}:i64
  br %cm, cpb(%ci), run
cpb(%cj: i64):
  %co: i64 = shl.i64 %cj, 2:i64
  %sp: ptr = ptradd.ptr %g0, %co
  %dp: ptr = ptradd.ptr %gate, %co
  %vv: f32 = load.f32 %sp
  store.f32 %dp, %vv
  %cj2: i64 = add.i64 %cj, 1:i64
  br cp(%cj2)
run:
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %gate
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %up
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.i64 %p2, {n}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, 1:i64, 1:i64, 1:i64
{_emit_f32_buf_dump("%gate", 16)}
}}
"""
        return KernelProblemSpec(
            prob_id=prob_id,
            family="hw_kernel_opt_pairs",
            archetype="opt_gpu_relu2_gate_v4",
            fn_name=fn_name,
            params=(("%gate", "ptr"), ("%up", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=True,
            workgroup=(128, 1, 1),
            shared_bytes=None,
            imports=(),
            contract=(
                "Optimize the current scalar 1-element/thread Vulkan ReLU^2 gated FFN kernel (`%gate[i] = max(%gate[i], 0)^2 * %up[i]`, "
                "`%n` multiple of 4) into a 4-wide `f32x4` vectorized kernel (`load.f32x4`, `max.f32x4`, `mul.f32x4`, `store.f32x4`) "
                "where each thread `gi < n/4` processes 4 contiguous floats at byte offset `gi * 16`."
            ),
            acceptance_desc="Validated with spirv-val (vulkan1.2) and cpu_dispatch exact parity on 128 floats.",
            stub_body=slow_body,
            reference_body=fast_body,
            oracle_driver=drv,
            oracle_mode="f32_vec",
            expected_values=tuple(exp[:16]),
            tol=1e-4,
            is_optimization_pair=True,
        )

    # Slow scalar GPU LDS weighted RMSNorm -> Fast 4-wide f32x4 GPU LDS weighted RMSNorm!
    eps = 1e-5
    eps_bits = struct.unpack("<I", struct.pack("<f", eps))[0]
    slow_body = """entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %ss: f32):
  %more: bool = lt.i64 %i, %n
  br %more, sum_body(%i, %ss), sum_done(%ss)
sum_body(%ib: i64, %ssb: f32):
  %off: i64 = shl.i64 %ib, 2:i64
  %xp: ptr = ptradd.ptr %x, %off
  %xv: f32 = load.f32 %xp
  %ss2: f32 = fma.f32 %xv, %xv, %ssb
  %i2: i64 = add.i64 %ib, 128:i64
  br sum_chk(%i2, %ss2)
sum_done(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st_sg(%sgs), sync_lds
st_sg(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync_lds
sync_lds:
  barrier
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %p2: f32 = lds_load.f32 8:i32
  %p3: f32 = lds_load.f32 12:i32
  %a01: f32 = add.f32 %p0, %p1
  %a23: f32 = add.f32 %p2, %p3
  %tot: f32 = add.f32 %a01, %a23
  %nf: f32 = sitofp.f32 %n
  %mean: f32 = div.f32 %tot, %nf
  %eps: f32 = bitcast.f32 %eps_bits
  %me: f32 = add.f32 %mean, %eps
  %inv: f32 = rsqrt.f32 %me
  br wr_chk(%lid)
wr_chk(%j: i64):
  %wm: bool = lt.i64 %j, %n
  br %wm, wr_body(%j), done
wr_body(%jb: i64):
  %jo: i64 = shl.i64 %jb, 2:i64
  %xjp: ptr = ptradd.ptr %x, %jo
  %wjp: ptr = ptradd.ptr %w, %jo
  %ojp: ptr = ptradd.ptr %out, %jo
  %xj: f32 = load.f32 %xjp
  %wj: f32 = load.f32 %wjp
  %xn: f32 = mul.f32 %xj, %inv
  %yn: f32 = mul.f32 %xn, %wj
  store.f32 %ojp, %yn
  %j2: i64 = add.i64 %jb, 128:i64
  br wr_chk(%j2)
done:
  ret"""
    fast_body = """entry:
  %lid: i64 = local_id 0:i64
  %sg32: i32 = sg_id
  %ln32: i32 = sg_lane
  %n4: i64 = shr.i64 %n, 2:i64
  br sum_chk(%lid, 0.0:f32)
sum_chk(%i: i64, %ss: f32):
  %more: bool = lt.i64 %i, %n4
  br %more, sum_body(%i, %ss), sum_done(%ss)
sum_body(%ib: i64, %ssb: f32):
  %off: i64 = shl.i64 %ib, 4:i64
  %xp: ptr = ptradd.ptr %x, %off
  %xv: f32x4 = load.f32x4 %xp
  %d4: f32 = dot4.f32 %xv, %xv
  %ss2: f32 = add.f32 %ssb, %d4
  %i2: i64 = add.i64 %ib, 128:i64
  br sum_chk(%i2, %ss2)
sum_done(%part: f32):
  %sgs: f32 = sg_add.f32 %part
  %is0: bool = eq.i32 %ln32, 0:i32
  br %is0, st_sg(%sgs), sync_lds
st_sg(%sv: f32):
  %so: i32 = shl.i32 %sg32, 2:i32
  lds_store.f32 %so, %sv
  br sync_lds
sync_lds:
  barrier
  %p0: f32 = lds_load.f32 0:i32
  %p1: f32 = lds_load.f32 4:i32
  %p2: f32 = lds_load.f32 8:i32
  %p3: f32 = lds_load.f32 12:i32
  %a01: f32 = add.f32 %p0, %p1
  %a23: f32 = add.f32 %p2, %p3
  %tot: f32 = add.f32 %a01, %a23
  %nf: f32 = sitofp.f32 %n
  %mean: f32 = div.f32 %tot, %nf
  %eps: f32 = bitcast.f32 %eps_bits
  %me: f32 = add.f32 %mean, %eps
  %inv: f32 = rsqrt.f32 %me
  %inv4: f32x4 = splat.f32x4 %inv
  br wr_chk(%lid)
wr_chk(%j: i64):
  %wm: bool = lt.i64 %j, %n4
  br %wm, wr_body(%j), done
wr_body(%jb: i64):
  %jo: i64 = shl.i64 %jb, 4:i64
  %xjp: ptr = ptradd.ptr %x, %jo
  %wjp: ptr = ptradd.ptr %w, %jo
  %ojp: ptr = ptradd.ptr %out, %jo
  %xv2: f32x4 = load.f32x4 %xjp
  %wv2: f32x4 = load.f32x4 %wjp
  %xn4: f32x4 = mul.f32x4 %xv2, %inv4
  %yn4: f32x4 = mul.f32x4 %xn4, %wv2
  store.f32x4 %ojp, %yn4
  %j2: i64 = add.i64 %jb, 128:i64
  br wr_chk(%j2)
done:
  ret"""
    xs = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
    ws = [round(rng.uniform(0.5, 1.5), 3) for _ in range(n)]
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) / n + eps)
    exp = [x * inv * w for x, w in zip(xs, ws)]
    drv = f"""import "std/kcpu.rig"
import "{prob_id}.rig"
{_emit_f32_writer_fn()}
data X_D: f32 [ {", ".join(_fmt_f32(v) for v in xs)} ]
data W_D: f32 [ {", ".join(_fmt_f32(v) for v in ws)} ]
fn main() -> i64 {{
entry:
  %out: ptr = alloca {n * 4}:i64
  %x: ptr = data X_D
  %w: ptr = data W_D
  %pc: ptr = alloca 128:i64
  store.ptr %pc, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %x
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %p2, %w
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.i64 %p3, {n}:i64
  %p4: ptr = ptradd.ptr %pc, 32:i64
  store.i64 %p4, {eps_bits}:i64
  %rc: i64 = cpu_dispatch {fn_name}, %pc, 1:i64, 1:i64, 1:i64
{_emit_f32_buf_dump("%out", 16)}
}}
"""
    return KernelProblemSpec(
        prob_id=prob_id,
        family="hw_kernel_opt_pairs",
        archetype="opt_gpu_lds_rms_v4",
        fn_name=fn_name,
        params=(("%out", "ptr"), ("%x", "ptr"), ("%w", "ptr"), ("%n", "i64"), ("%eps_bits", "i64")),
        ret="void",
        effects=(),
        is_kernel=True,
        workgroup=(128, 1, 1),
        shared_bytes=16,
        imports=(),
        contract=(
            "Optimize the current scalar Vulkan weighted RMSNorm kernel (`workgroup [128, 1, 1]`, `shared [16]`, "
            "`%n` multiple of 4) into a 4-wide `f32x4` vectorized kernel: Pass 1 uses `load.f32x4` + `dot4.f32` "
            "over `n/4` vec4s (stride 128), reduces via `sg_add.f32` + LDS `barrier`, and Pass 2 uses `load.f32x4`, "
            "`mul.f32x4`, and `store.f32x4`."
        ),
        acceptance_desc="Validated with spirv-val (vulkan1.2) and cpu_dispatch exact parity on 128 floats.",
        stub_body=slow_body,
        reference_body=fast_body,
        oracle_driver=drv,
        oracle_mode="f32_vec",
        expected_values=tuple(exp[:16]),
        tol=1e-3,
        is_optimization_pair=True,
    )


# ---------------------------------------------------------------------------
# Family 6 (Stage-2 Taxonomy Targeted): CPU Softmax, Compact Q4 Loop Unpack,
# & Multi-Field `%meta: ptr` Struct + FP16 Weighted Attention Reduction
# ---------------------------------------------------------------------------

def _gen_cpu_softmax_q4_unpack_and_meta(rng: random.Random, idx: int) -> KernelProblemSpec:
    """Directly addresses the remaining empirical Stage-2 CPU failure modes (without eval overlap):
      - `idx % 3 == 0`: 3-pass in-place temperature-scaled softmax `exp((x[i]-m)*inv_t)` (stops `f32_max_in` hallucination)
      - `idx % 3 == 1`: compact 2-loop Q4 nibble unpack with `load16.f32` scale (stops 512-token unroll truncation & `f16` hallucination)
      - `idx % 3 == 2`: `%meta: ptr` 3-field `i64` unpack via `ptradd.ptr` + 1-op `load.i64` + `load16.f32` strided weighted dot
    """
    mode = idx % 3
    if mode == 0:
        inv_t = rng.choice([0.5, 0.75, 1.25, 1.5])
        n = rng.choice([6, 8, 10])
        xs = [round(rng.uniform(-2.5, 2.5), 3) for _ in range(n)]
        scaled = [x * inv_t for x in xs]
        mx = max(scaled)
        exps = [math.exp(v - mx) for v in scaled]
        s = sum(exps)
        exp_out = [v / s for v in exps]

        prob_id = f"kc_cpu_temp_softmax_{idx}"
        fn_name = f"kc_temp_softmax_inplace_{idx}"
        body = """entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done, init_max
init_max:
  %x0: f32 = load.f32 %x
  %m0: f32 = mul.f32 %x0, %inv_t
  br max_loop(1:i64, %m0)
max_loop(%i: i64, %cur_m: f32):
  %mdone: bool = ge.i64 %i, %n
  br %mdone, exp_loop(0:i64, %cur_m, 0.0:f32), max_step
max_step:
  %ib: i64 = shl.i64 %i, 2:i64
  %xp: ptr = ptradd.ptr %x, %ib
  %xv: f32 = load.f32 %xp
  %sv: f32 = mul.f32 %xv, %inv_t
  %gt: bool = gt.f32 %sv, %cur_m
  %nm: f32 = select.f32 %gt, %sv, %cur_m
  %i2: i64 = add.i64 %i, 1:i64
  br max_loop(%i2, %nm)
exp_loop(%j: i64, %mx: f32, %sum: f32):
  %edone: bool = ge.i64 %j, %n
  br %edone, norm_init(%sum), exp_step
exp_step:
  %jb: i64 = shl.i64 %j, 2:i64
  %yp: ptr = ptradd.ptr %x, %jb
  %yv: f32 = load.f32 %yp
  %ys: f32 = mul.f32 %yv, %inv_t
  %df: f32 = sub.f32 %ys, %mx
  %ev: f32 = exp.f32 %df
  store.f32 %yp, %ev
  %ns: f32 = add.f32 %sum, %ev
  %j2: i64 = add.i64 %j, 1:i64
  br exp_loop(%j2, %mx, %ns)
norm_init(%tot: f32):
  %inv_s: f32 = div.f32 1.0:f32, %tot
  br norm_loop(0:i64, %inv_s)
norm_loop(%k: i64, %inv: f32):
  %ndone: bool = ge.i64 %k, %n
  br %ndone, done, norm_step
norm_step:
  %kb: i64 = shl.i64 %k, 2:i64
  %zp: ptr = ptradd.ptr %x, %kb
  %zv: f32 = load.f32 %zp
  %nv: f32 = mul.f32 %zv, %inv
  store.f32 %zp, %nv
  %k2: i64 = add.i64 %k, 1:i64
  br norm_loop(%k2, %inv)
done:
  ret"""
        stub = "entry:\n  ret"
        lines = [
            f'import "{prob_id}.rig"',
            _emit_f32_writer_fn(),
            "fn main() -> i64 {",
            "entry:",
            f"  %x: ptr = alloca {n * 4}:i64",
        ]
        for j, v in enumerate(xs):
            lines.append(f"  %px_{j}: ptr = ptradd.ptr %x, {j * 4}:i64")
            lines.append(f"  store.f32 %px_{j}, {_fmt_f32(v)}:f32")
        lines.append(f"  call {fn_name}(%x, {n}:i64, {_fmt_f32(inv_t)}:f32)")
        lines.append(_emit_f32_buf_dump("%x", n))
        lines.append("}")
        return KernelProblemSpec(
            prob_id=prob_id,
            family="flash_attn_softmax",
            archetype="cpu_temp_softmax_inplace",
            fn_name=fn_name,
            params=(("%x", "ptr"), ("%n", "i64"), ("%inv_t", "f32")),
            ret="void",
            effects=(),
            is_kernel=False,
            workgroup=None,
            shared_bytes=None,
            imports=("std/math.rig",),
            contract=(
                "Write a self-contained 3-pass in-place temperature-scaled softmax over `%n` `f32` elements at `%x` "
                "(do NOT call external helpers): Pass 1 finds `m = max_i(x[i] * %inv_t)`; Pass 2 replaces `x[i]` with "
                "`exp.f32(x[i] * %inv_t - m)` and accumulates `tot`; Pass 3 scales each `x[i]` by `1.0:f32 / tot`. "
                "If `%n <= 0`, return immediately."
            ),
            acceptance_desc=f"Exact 3-pass temperature softmax parity on {n} floats (tol=1e-4).",
            stub_body=stub,
            reference_body=body,
            oracle_driver="\n".join(lines) + "\n",
            oracle_mode="f32_vec",
            expected_values=tuple(exp_out),
            tol=1e-4,
        )

    if mode == 1:
        tile = rng.choice([32, 64])
        zp = 8 if tile == 64 else 7
        n_blocks = 2
        n_elems = tile * n_blocks
        words_per_blk = tile // 8
        scales_f16 = [f32_to_f16_bits(rng.uniform(0.08, 0.32)) for _ in range(n_blocks)]
        scales_f32 = [f16_bits_to_f32(h) for h in scales_f16]
        qs = [rng.randint(0, 15) for _ in range(n_elems)]
        packed = _pack_u4_words(qs, 0)
        exp_out = [
            float(qs[b * tile + j] - zp) * scales_f32[b]
            for b in range(n_blocks)
            for j in range(tile)
        ]

        prob_id = f"kc_cpu_u4_unpack_{idx}"
        fn_name = f"kc_u4_tile{tile}_unpack_{idx}"
        sh_tile = 6 if tile == 64 else 5
        body = f"""entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done, blk_loop(0:i64)
blk_loop(%b: i64):
  %base_e: i64 = shl.i64 %b, {sh_tile}:i64
  %bdone: bool = ge.i64 %base_e, %n
  br %bdone, done, blk_body
blk_body:
  %sb: i64 = shl.i64 %b, 1:i64
  %sp: ptr = ptradd.ptr %scales_f16, %sb
  %sc: f32 = load16.f32 %sp
  br word_loop(0:i64, %sc, %base_e)
word_loop(%w: i64, %wsc: f32, %wbase: i64):
  %wdone: bool = ge.i64 %w, {words_per_blk}:i64
  br %wdone, blk_next(%b), word_body
word_body:
  %w_off_e: i64 = shl.i64 %w, 3:i64
  %e0: i64 = add.i64 %wbase, %w_off_e
  %pbyte: i64 = shr.i64 %e0, 1:i64
  %pp: ptr = ptradd.ptr %packed, %pbyte
  %word32: i32 = load.i32 %pp
  %word64: i64 = zext.i64 %word32
  br nib_loop(0:i64, %word64, %wsc, %e0)
nib_loop(%k: i64, %curw: i64, %nsc: f32, %ne0: i64):
  %ndone: bool = ge.i64 %k, 8:i64
  br %ndone, word_next(%w, %nsc, %wbase), nib_body
nib_body:
  %nib: i64 = and.i64 %curw, 15:i64
  %q: i64 = sub.i64 %nib, {zp}:i64
  %qf: f32 = sitofp.f32 %q
  %val: f32 = mul.f32 %qf, %nsc
  %ei: i64 = add.i64 %ne0, %k
  %ob: i64 = shl.i64 %ei, 2:i64
  %op: ptr = ptradd.ptr %dst, %ob
  store.f32 %op, %val
  %nw: i64 = shr.i64 %curw, 4:i64
  %k2: i64 = add.i64 %k, 1:i64
  br nib_loop(%k2, %nw, %nsc, %ne0)
word_next(%wi: i64, %wsc2: f32, %wb2: i64):
  %w2: i64 = add.i64 %wi, 1:i64
  br word_loop(%w2, %wsc2, %wb2)
blk_next(%bi: i64):
  %b2: i64 = add.i64 %bi, 1:i64
  br blk_loop(%b2)
done:
  ret"""
        stub = "entry:\n  ret"
        lines = [
            f'import "{prob_id}.rig"',
            _emit_f32_writer_fn(),
            "fn main() -> i64 {",
            "entry:",
            f"  %dst: ptr = alloca {n_elems * 4}:i64",
            f"  %packed: ptr = alloca {len(packed) * 4}:i64",
            f"  %scales: ptr = alloca {n_blocks * 2}:i64",
        ]
        for wi, wv in enumerate(packed):
            lines.append(f"  %pp_{wi}: ptr = ptradd.ptr %packed, {wi * 4}:i64")
            lines.append(f"  store.i32 %pp_{wi}, {_u32_to_rig_i32_lit(wv)}")
        lines.extend(_store_u16_list("%scales", scales_f16, "s"))
        lines.append(f"  call {fn_name}(%dst, %packed, %scales, {n_elems}:i64)")
        lines.append(_emit_f32_buf_dump("%dst", 16))
        lines.append("}")
        return KernelProblemSpec(
            prob_id=prob_id,
            family="quant_bitpack_gemv",
            archetype=f"cpu_u4_loop_unpack_t{tile}",
            fn_name=fn_name,
            params=(("%dst", "ptr"), ("%packed", "ptr"), ("%scales_f16", "ptr"), ("%n", "i64")),
            ret="void",
            effects=(),
            is_kernel=False,
            workgroup=None,
            shared_bytes=None,
            imports=("std/math.rig",),
            contract=(
                f"Unpack `%n` (multiple of {tile}) unsigned 4-bit nibbles from `%packed` (8 nibbles per `u32`, "
                f"little-endian) into `f32` outputs at `%dst` using a compact nested loop (block -> word -> 8 nibbles; "
                f"do NOT unroll all {tile} elements inline!). Each {tile}-element block `b` loads its scale as `f32` "
                f"via `load16.f32` (never scalar `f16`) at `%scales_f16 + b*2` and writes `dst[i] = (nib - {zp}) * scale`."
            ),
            acceptance_desc=f"Exact nibble unpack parity over {n_elems} elements (tile={tile}, zp={zp}).",
            stub_body=stub,
            reference_body=body,
            oracle_driver="\n".join(lines) + "\n",
            oracle_mode="f32_vec",
            expected_values=tuple(exp_out[:16]),
            tol=1e-4,
        )

    # mode == 2: Multi-field `%meta: ptr` i64 unpack (`ptradd.ptr` + 1-op `load.i64`) + strided FP16 weighted sum
    n_slots = rng.choice([4, 6])
    n_cols = 2
    dim = rng.choice([4, 8])
    col = rng.randint(0, n_cols - 1)
    q_vec = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(dim)]
    tbl_f16 = [f32_to_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(n_slots * n_cols * dim)]
    tbl_f32 = [f16_bits_to_f32(h) for h in tbl_f16]
    # Compute scores[t] = sum_d q[d] * tbl[t, col, d], then weighted sum over t of scores[t] * tbl[t, col, d]
    scores = [
        sum(q_vec[d] * tbl_f32[(t * n_cols + col) * dim + d] for d in range(dim))
        for t in range(n_slots)
    ]
    exp_out = [
        sum(scores[t] * tbl_f32[(t * n_cols + col) * dim + d] for t in range(n_slots))
        for d in range(dim)
    ]

    prob_id = f"kc_cpu_meta_f16_proj_{idx}"
    fn_name = f"kc_meta_f16_weighted_proj_{idx}"
    body = """entry:
  %n_slots: i64 = load.i64 %meta
  %p_col: ptr = ptradd.ptr %meta, 8:i64
  %col: i64 = load.i64 %p_col
  %p_ncols: ptr = ptradd.ptr %meta, 16:i64
  %n_cols: i64 = load.i64 %p_ncols
  %p_dim: ptr = ptradd.ptr %meta, 24:i64
  %dim: i64 = load.i64 %p_dim
  %bad0: bool = le.i64 %n_slots, 0:i64
  %bad1: bool = le.i64 %dim, 0:i64
  %bad: bool = or.bool %bad0, %bad1
  br %bad, done, zero_loop(0:i64)
zero_loop(%zd: i64):
  %zdone: bool = ge.i64 %zd, %dim
  br %zdone, slot_loop(0:i64), zero_step
zero_step:
  %zb: i64 = shl.i64 %zd, 2:i64
  %zp: ptr = ptradd.ptr %out, %zb
  store.f32 %zp, 0.0:f32
  %zd2: i64 = add.i64 %zd, 1:i64
  br zero_loop(%zd2)
slot_loop(%t: i64):
  %tdone: bool = ge.i64 %t, %n_slots
  br %tdone, done, slot_init
slot_init:
  %tc: i64 = mul.i64 %t, %n_cols
  %tcc: i64 = add.i64 %tc, %col
  %row_e: i64 = mul.i64 %tcc, %dim
  %row_b: i64 = shl.i64 %row_e, 1:i64
  %row_p: ptr = ptradd.ptr %table_f16, %row_b
  br dot_loop(0:i64, 0.0:f32, %row_p)
dot_loop(%d: i64, %acc: f32, %rp: ptr):
  %ddone: bool = ge.i64 %d, %dim
  br %ddone, acc_loop(0:i64, %acc, %rp), dot_step
dot_step:
  %qb: i64 = shl.i64 %d, 2:i64
  %qp: ptr = ptradd.ptr %q, %qb
  %qv: f32 = load.f32 %qp
  %hb: i64 = shl.i64 %d, 1:i64
  %hp: ptr = ptradd.ptr %rp, %hb
  %hv: f32 = load16.f32 %hp
  %pr: f32 = mul.f32 %qv, %hv
  %na: f32 = add.f32 %acc, %pr
  %d2: i64 = add.i64 %d, 1:i64
  br dot_loop(%d2, %na, %rp)
acc_loop(%k: i64, %sc: f32, %rp2: ptr):
  %kdone: bool = ge.i64 %k, %dim
  br %kdone, slot_next(%t), acc_step
acc_step:
  %ob: i64 = shl.i64 %k, 2:i64
  %op: ptr = ptradd.ptr %out, %ob
  %ov: f32 = load.f32 %op
  %hb2: i64 = shl.i64 %k, 1:i64
  %hp2: ptr = ptradd.ptr %rp2, %hb2
  %hv2: f32 = load16.f32 %hp2
  %nv: f32 = fma.f32 %sc, %hv2, %ov
  store.f32 %op, %nv
  %k2: i64 = add.i64 %k, 1:i64
  br acc_loop(%k2, %sc, %rp2)
slot_next(%ti: i64):
  %t2: i64 = add.i64 %ti, 1:i64
  br slot_loop(%t2)
done:
  ret"""
    stub = "entry:\n  ret"
    lines = [
        f'import "{prob_id}.rig"',
        _emit_f32_writer_fn(),
        "fn main() -> i64 {",
        "entry:",
        f"  %out: ptr = alloca {dim * 4}:i64",
        f"  %q: ptr = alloca {dim * 4}:i64",
        f"  %tbl: ptr = alloca {len(tbl_f16) * 2}:i64",
        "  %meta: ptr = alloca 32:i64",
        f"  store.i64 %meta, {n_slots}:i64",
        "  %m1: ptr = ptradd.ptr %meta, 8:i64",
        f"  store.i64 %m1, {col}:i64",
        "  %m2: ptr = ptradd.ptr %meta, 16:i64",
        f"  store.i64 %m2, {n_cols}:i64",
        "  %m3: ptr = ptradd.ptr %meta, 24:i64",
        f"  store.i64 %m3, {dim}:i64",
    ]
    for d, v in enumerate(q_vec):
        lines.append(f"  %pq_{d}: ptr = ptradd.ptr %q, {d * 4}:i64")
        lines.append(f"  store.f32 %pq_{d}, {_fmt_f32(v)}:f32")
    lines.extend(_store_u16_list("%tbl", tbl_f16, "t"))
    lines.append(f"  call {fn_name}(%out, %q, %tbl, %meta)")
    lines.append(_emit_f32_buf_dump("%out", dim))
    lines.append("}")
    return KernelProblemSpec(
        prob_id=prob_id,
        family="fp16_storage_kv",
        archetype="cpu_meta_f16_weighted_proj",
        fn_name=fn_name,
        params=(("%out", "ptr"), ("%q", "ptr"), ("%table_f16", "ptr"), ("%meta", "ptr")),
        ret="void",
        effects=(),
        is_kernel=False,
        workgroup=None,
        shared_bytes=None,
        imports=(),
        contract=(
            "Unpack 4 `i64` fields from `%meta: ptr` using `ptradd.ptr` + 1-operand `load.i64` (NEVER 2-operand load): "
            "`meta[0]=n_slots`, `meta[1]=col`, `meta[2]=n_cols`, `meta[3]=dim`. Zero `%out[0..dim-1]`, then for each "
            "slot `t in 0..n_slots-1`, read FP16 row `row = table_f16 + ((t*n_cols + col)*dim)*2` via `load16.f32`, "
            "compute `score = dot(q, row)`, and accumulate `out[d] += score * row[d]`."
        ),
        acceptance_desc=f"Exact `%meta` struct unpack + strided FP16 weighted projection parity (dim={dim}).",
        stub_body=stub,
        reference_body=body,
        oracle_driver="\n".join(lines) + "\n",
        oracle_mode="f32_vec",
        expected_values=tuple(exp_out),
        tol=2e-3,
    )


# ---------------------------------------------------------------------------
# Curriculum Builder, Verifier, & Dual-Format (`v3_compact` + `v4_wire`) Exporter
# ---------------------------------------------------------------------------

def generate_kernel_curriculum_specs(
    *,
    seed: int = 20261202,
    per_archetype: int = 6,
) -> list[KernelProblemSpec]:
    """Generate a diverse, eval-isolated batch of specialized GPU & inference-kernel problems."""
    rng = random.Random(seed)
    specs: list[KernelProblemSpec] = []
    generators = [
        _gen_vk_subgroup_row_reduce_f32,
        _gen_vk_lds_wg_rmsnorm_like,
        _gen_vk_sg_bcast_shuffle_i32,
        _gen_fp16_cpu_mixed_dot,
        _gen_fp16_strided_cache_store_and_gpu_axpy,
        _gen_quant_u4_avx2_dot_cpu,
        _gen_quant_gpu_i32x4_sg_gemv,
        _gen_flash_gpu_online_attn,
        _gen_flash_gpu_lds_argmax,
        _gen_opt_cpu_vec_avx2_pair,
        _gen_opt_gpu_vec4_kernel_pair,
        _gen_cpu_softmax_q4_unpack_and_meta,
    ]
    for gen in generators:
        for i in range(per_archetype):
            spec = gen(rng, i)
            guard_curriculum_fn_name(spec.fn_name)
            specs.append(spec)
    return specs


def verify_kernel_problem_spec(
    spec: KernelProblemSpec,
    *,
    rigc_bin: Path | None = None,
    verify_stub_fails: bool = True,
) -> dict[str, Any]:
    """Verify a `KernelProblemSpec` with `rigc`, `spirv-val` (if kernel), native/cpu_dispatch oracle, and `rig_wire` round-trip."""
    rb = rigc_bin or default_rigc_bin()
    guard_curriculum_fn_name(spec.fn_name)
    mod_src = spec.render_module(spec.reference_body)
    spv_ok: bool | None = None
    if spec.is_kernel:
        spv = validate_rig_spirv(mod_src, rigc_bin=rb, stem=spec.prob_id)
        if not (spv.compile_ok and spv.spirv_val_ok):
            return {"ok": False, "prob_id": spec.prob_id, "error": f"spirv_failed: {spv.error}"}
        spv_ok = True

    # Verify v4_wire lossless round-trip!
    wire_str = rig_to_wire(spec.reference_body, spec.header_text())
    roundtrip_rig = wire_to_rig(wire_str, spec.header_text())

    def _run_body(body_text: str) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory(prefix=f"kc_{spec.prob_id}_") as td:
            tdir = Path(td)
            (tdir / f"{spec.prob_id}.rig").write_text(spec.render_module(body_text), encoding="utf-8")
            drv_p = tdir / "_driver.rig"
            drv_p.write_text(spec.oracle_driver, encoding="utf-8")
            bp = tdir / "bin"
            comp = compile_rig(rb, drv_p, bp, stack_guard=True, timeout_s=10.0)
            if not comp.ok:
                return False, f"compile_failed: {comp.stderr_raw[:240]}"
            rr = run_sandboxed_binary(bp, tdir, timeout_s=5.0)
            if not rr.ok:
                return False, f"run_failed rc={rr.returncode} err={rr.stderr[:120]}"
            exp_bytes = len(spec.expected_values) * 8
            if len(rr.stdout) != exp_bytes:
                return False, f"byte_len_mismatch {len(rr.stdout)}!={exp_bytes}"
            raw_vals = struct.unpack(f"<{len(spec.expected_values)}q", rr.stdout)
            for idx_v, (got_q, exp_v) in enumerate(zip(raw_vals, spec.expected_values)):
                if spec.oracle_mode == "f32_vec":
                    gf = struct.unpack("<f", struct.pack("<I", got_q & 0xFFFFFFFF))[0]
                    ef = float(exp_v)
                    if not math.isfinite(gf) or abs(gf - ef) > spec.tol:
                        return False, f"f32_mismatch[{idx_v}] got={gf} exp={ef}"
                else:
                    if int(got_q) != int(exp_v):
                        return False, f"i64_mismatch[{idx_v}] got={got_q} exp={exp_v}"
            return True, "ok"

    ok_ref, msg_ref = _run_body(spec.reference_body)
    if not ok_ref:
        return {"ok": False, "prob_id": spec.prob_id, "error": f"ref_failed: {msg_ref}"}

    ok_rt, msg_rt = _run_body(roundtrip_rig)
    if not ok_rt:
        return {"ok": False, "prob_id": spec.prob_id, "error": f"wire_roundtrip_failed: {msg_rt}"}

    # For standard tasks, stub MUST fail; for optimization pairs, slow baseline MUST pass (validating equivalence)!
    if verify_stub_fails:
        ok_stub, msg_stub = _run_body(spec.stub_body)
        if spec.is_optimization_pair:
            if not ok_stub:
                return {"ok": False, "prob_id": spec.prob_id, "error": f"opt_slow_baseline_failed: {msg_stub}"}
        else:
            if ok_stub:
                return {"ok": False, "prob_id": spec.prob_id, "error": "stub_unexpectedly_passed_oracle"}

    return {
        "ok": True,
        "prob_id": spec.prob_id,
        "family": spec.family,
        "archetype": spec.archetype,
        "spirv_val_ok": spv_ok,
        "wire": wire_str,
        "roundtrip_ok": True,
    }


def _make_compile_repair_pair(
    spec: KernelProblemSpec,
    *,
    prompt_version: str,
    rigc_bin: Path,
) -> dict[str, Any] | None:
    """Synthesize a real Wave-2 `rigc` diagnostic compile-repair training example matching empirical Stage-2 bugs."""
    body = spec.reference_body
    # Inject a realistic domain-specific bug matching exact empirical Stage-2 / GPU kernel errors
    buggy: str | None = None
    if ": f32x4 = load16.f32x4" in body:
        # Exact hallucination: trying nonexistent f16x4 scalar/vector type instead of f32x4 = load16.f32x4!
        buggy = body.replace(": f32x4 = load16.f32x4", ": f16x4 = load16.f16x4", 1)
    elif ": f32 = load16.f32" in body:
        # Exact Stage-2 hallucination: `{"err":"unknown_type","got":"f16","hint":"no scalar f16 type; use f32 with load16.f32/store16.f32"}`!
        buggy = body.replace(": f32 = load16.f32", ": f16 = load.f16", 1)
    elif "ptradd.ptr %meta, 8:i64" in body:
        # Exact Stage-2 hallucination: 2-operand `load.i64 %meta, 8:i64` instead of `ptradd.ptr` + 1-operand `load.i64`!
        buggy = body.replace(
            "  %p_col: ptr = ptradd.ptr %meta, 8:i64\n  %col: i64 = load.i64 %p_col",
            "  %col: i64 = load.i64 %meta, 8:i64",
            1,
        )
    elif "= sg_id\n" in body and "zext.i64" in body:
        # Exact Stage-2 Tier-1 hallucination: passing an operand to nullary `sg_id`!
        buggy = body.replace("= sg_id\n", "= sg_id 0:i32\n", 1)
    elif "%ln32: i32 = sg_lane" in body:
        # Classic subgroup bug: typing i32 `sg_lane` as i64 without `zext.i64`!
        buggy = body.replace("%ln32: i32 = sg_lane", "%ln32: i64 = sg_lane", 1)
    elif "lds_store.f32 %so," in body:
        buggy = body.replace("lds_store.f32 %so,", "lds_store.f32 %lid,", 1)
    elif "splat.f32x8 0.0:f32" in body:
        buggy = body.replace("splat.f32x8 0.0:f32", "splat.f32x8 0:i64", 1)
    elif "exp.f32 %df" in body:
        # Exact Stage-2 Tier-2 hallucination: calling nonexistent helper `f32_max_in`!
        buggy = body.replace("%m0: f32 = mul.f32 %x0, %inv_t", "%m0: f32 = call f32_max_in(%x, %n)", 1)
    if not buggy or buggy == body:
        return None

    with tempfile.TemporaryDirectory(prefix="kc_rep_") as td:
        p = Path(td) / f"{spec.prob_id}.rig"
        mod_txt = spec.render_module(buggy)
        # Attach a minimal `fn main` for non-kernel modules so `rigc` never fails spuriously with `no_main`!
        if not spec.is_kernel:
            mod_txt = mod_txt + "\nfn main() -> i64 {\nentry:\n  ret 0:i64\n}\n"
        p.write_text(mod_txt, encoding="utf-8")
        comp = compile_rig(rigc_bin, p, Path(td) / "b", stack_guard=True, timeout_s=5.0)
        if comp.ok:
            return None  # Only emit true compiler-caught repair trajectories!
        diag = comp.stderr_raw.strip()[:500]
        if '"no_main"' in diag or "no main" in diag.lower():
            return None

    wo = WorkOrder(
        order_id=f"{spec.prob_id}_repair",
        source=SourceIdentity("dev", "7af3215", f"{spec.prob_id}.rig", spec.fn_name, "0" * 64),
        scope=ScopeSpec(
            spec.fn_name,
            tuple(t for _, t in spec.params),
            spec.ret,
            spec.effects,
            is_kernel=spec.is_kernel,
        ),
        contract=spec.contract,
        acceptance=AcceptanceSpec(spec.prob_id, spec.acceptance_desc),
        budget=BudgetSpec(2, 30.0),
    )
    fb = RepairFeedback(kind="compile", summary=diag, failed_body=buggy)
    ctx = WorkerContext(
        work_order=wo,
        target_header=spec.header_text(),
        current_function_source=spec.render_module(spec.stub_body).strip(),
        helper_signatures=(),
        neighbor_sources=(),
        attempt=2,
        feedback=fb,
    )
    msgs = build_worker_messages(ctx, prompt_version=prompt_version)  # type: ignore[arg-type]
    if prompt_version == "v4_wire":
        ans = f"```rigwire\n{rig_to_wire(spec.reference_body, spec.header_text())}\n```"
    else:
        ans = f"```rig\n{spec.reference_body.strip()}\n```"
    msgs.append({"role": "assistant", "content": ans})
    return {
        "family": spec.family,
        "subkind": "kernel_compile_repair",
        "archetype": spec.archetype,
        "fn_name": spec.fn_name,
        "prompt_version": prompt_version,
        "messages": msgs,
    }


def build_sft_records_for_spec(
    spec: KernelProblemSpec,
    *,
    prompt_version: str,
    rigc_bin: Path | None = None,
    include_compile_repair: bool = True,
) -> list[dict[str, Any]]:
    """Build verified primary SFT + optional real-diagnostic compile-repair records in `v3_compact` or `v4_wire`."""
    wo = WorkOrder(
        order_id=spec.prob_id,
        source=SourceIdentity("dev", "7af3215", f"{spec.prob_id}.rig", spec.fn_name, "0" * 64),
        scope=ScopeSpec(
            spec.fn_name,
            tuple(t for _, t in spec.params),
            spec.ret,
            spec.effects,
            is_kernel=spec.is_kernel,
        ),
        contract=spec.contract,
        acceptance=AcceptanceSpec(spec.prob_id, spec.acceptance_desc),
        budget=BudgetSpec(1, 30.0),
    )
    ctx = WorkerContext(
        work_order=wo,
        target_header=spec.header_text(),
        current_function_source=spec.render_module(spec.stub_body).strip(),
        helper_signatures=(),
        neighbor_sources=(),
        attempt=1,
    )
    msgs = build_worker_messages(ctx, prompt_version=prompt_version)  # type: ignore[arg-type]
    if prompt_version == "v4_wire":
        ans = f"```rigwire\n{rig_to_wire(spec.reference_body, spec.header_text())}\n```"
    else:
        ans = f"```rig\n{spec.reference_body.strip()}\n```"
    msgs.append({"role": "assistant", "content": ans})

    out: list[dict[str, Any]] = [
        {
            "family": spec.family,
            "subkind": "hw_opt_rewrite" if spec.is_optimization_pair else "kernel_fresh",
            "archetype": spec.archetype,
            "fn_name": spec.fn_name,
            "prompt_version": prompt_version,
            "messages": msgs,
        }
    ]
    if include_compile_repair:
        rep = _make_compile_repair_pair(spec, prompt_version=prompt_version, rigc_bin=rigc_bin or default_rigc_bin())
        if rep is not None:
            out.append(rep)
    return out
