"""§8.8 RigInfer-JIT: Static-Shape Model Compiler + 22-Token Branching Tree-N-Gram Speculation.

Two concrete §8.8 engines, 100% verifiable on CPU right now (and ready to execute the
RTX 3070 >=250 GB/s `[3584x3584]` `rigvk` gate as soon as GPU is quiet):

1. **`RigInferJIT` (Model-as-a-Rig-Program Static-Shape Kernel Compiler):**
   - Encodes exact `Rai Nano` architecture presets (`0.5B` hidden=896, `1.5B` hidden=1536,
     `7B` hidden=3584, `14B` hidden=5120) and emits shape-baked `.rig` SPIR-V `Q4_S64`
     GEMV shaders with `$ROWS`, `$COLS`, `$N_WORDS`, `$N_TILES` folded as compile-time
     constants (eliminating dynamic row/k push constants and tail branches when `K%256==0`).
   - Validates every emitted shader via `rigc --spirv` (`<5 ms`) + `spirv-val --target-env vulkan1.2`
     + optional `cpu_dispatch` numerical parity check against `rwt_q4_gemv_mat_ref`.
   - Emits a complete, compile-verified `std/gpu.rig` RTX 3070 `rigvk` benchmark executable
     for the `>=250 GB/s` `[3584x3584]` falsification gate.

2. **`TreeNGramDrafter` & `simulate_tree_vs_linear_speculation` (§8.8 Falsification Test b):**
   - Compares `llama.cpp`-style linear `m=16` chain drafting against a **22-token branching
     draft tree** (sized to GA104's single-read W4A16 compute ridge) combining static
     training-only n-gram transitions + rolling prompt/session suffix matches, verified with
     exact `riginfer_tree_verify_accept` tree-walk semantics.
"""

from __future__ import annotations

import heapq
import struct
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from rigai.compiler import compile_rig, default_rigc_bin, run_sandboxed_binary
from rigai.oracles import _WRITE_BUF_BLOCKS
from rigai.oracles_v3 import _fmt_f32
from rigai.riginfer_stage2 import (
    SpirvValidationReport,
    _make_seeded_matrix,
    _make_seeded_vec,
    _store_u16_list,
    _u32_to_rig_i32_lit,
    validate_rig_spirv,
)
from rigai.rwt_format import (
    RWT_TILE_SIZE,
    estimate_rwt_gemv_bytes,
    pack_q4_s64,
    rwt_q4_gemv_mat_ref,
)


# ---------------------------------------------------------------------------
# 1. Exact Rai Nano Model Shape Presets (All K Divisible by 64!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelShapeSpec:
    name: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int

    def validate_rwt_alignment(self) -> None:
        for field_name, val in (
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("head_dim", self.head_dim),
        ):
            if val % RWT_TILE_SIZE != 0:
                raise ValueError(
                    f"{self.name}.{field_name}={val} is not a multiple of RWT_TILE_SIZE={RWT_TILE_SIZE}"
                )

    def layer_gemv_shapes(self) -> list[tuple[str, int, int]]:
        kv_dim = self.num_kv_heads * self.head_dim
        q_dim = self.num_q_heads * self.head_dim
        return [
            ("q_proj", q_dim, self.hidden_size),
            ("k_proj", kv_dim, self.hidden_size),
            ("v_proj", kv_dim, self.hidden_size),
            ("o_proj", self.hidden_size, q_dim),
            ("gate_proj", self.intermediate_size, self.hidden_size),
            ("up_proj", self.intermediate_size, self.hidden_size),
            ("down_proj", self.hidden_size, self.intermediate_size),
        ]

    def total_rwt_weight_bytes(self) -> int:
        per_layer = sum(
            int(estimate_rwt_gemv_bytes(r, c)["w_q4_bytes"])
            + int(estimate_rwt_gemv_bytes(r, c)["scales_f16_bytes"])
            for _, r, c in self.layer_gemv_shapes()
        )
        lm_head = int(estimate_rwt_gemv_bytes(self.vocab_size, self.hidden_size)["w_q4_bytes"]) + int(
            estimate_rwt_gemv_bytes(self.vocab_size, self.hidden_size)["scales_f16_bytes"]
        )
        return per_layer * self.num_layers + lm_head


RAI_MODEL_SHAPES: dict[str, ModelShapeSpec] = {
    "rai3-0.5b": ModelShapeSpec(
        name="rai3-0.5b",
        hidden_size=896,
        intermediate_size=4864,
        num_layers=24,
        num_q_heads=14,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=32768,
    ),
    "rai3-1.5b": ModelShapeSpec(
        name="rai3-1.5b",
        hidden_size=1536,
        intermediate_size=8960,
        num_layers=28,
        num_q_heads=12,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=32768,
    ),
    "rai3-7b": ModelShapeSpec(
        name="rai3-7b",
        hidden_size=3584,
        intermediate_size=18944,
        num_layers=28,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=32768,
    ),
    "rai3-14b": ModelShapeSpec(
        name="rai3-14b",
        hidden_size=5120,
        intermediate_size=13824,
        num_layers=48,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=32768,
    ),
}


# ---------------------------------------------------------------------------
# 2. Static-Shape `RigInfer-JIT` Emitter & Verifier
# ---------------------------------------------------------------------------

def _emit_word_dot_ssa(
    word_var: str,
    wi_var: str,
    row_w_var: str,
    row_s_var: str,
    x_var: str,
    acc_in: str,
    suffix: str,
) -> tuple[list[str], str]:
    """Emit SSA lines unpacking one packed u32 (8 Q4 nibbles) * f32x4x2 * f16 scale."""
    s = suffix
    lines = [
        f"  %woff{s}: i64 = shl.i64 {wi_var}, 2:i64",
        f"  %wp{s}: ptr = ptradd.ptr {row_w_var}, %woff{s}",
        f"  %{word_var}: i64 = load32.i64 %wp{s}",
        f"  %tile{s}: i64 = shr.i64 {wi_var}, 3:i64",
        f"  %soff{s}: i64 = shl.i64 %tile{s}, 1:i64",
        f"  %sp{s}: ptr = ptradd.ptr {row_s_var}, %soff{s}",
        f"  %sc{s}: f32 = load16.f32 %sp{s}",
        f"  %n0{s}: i64 = and.i64 %{word_var}, 15:i64",
        f"  %q0{s}: i64 = sub.i64 %n0{s}, 8:i64",
        f"  %f0{s}: f32 = sitofp.f32 %q0{s}",
        f"  %w1{s}: i64 = shr.i64 %{word_var}, 4:i64",
        f"  %n1{s}: i64 = and.i64 %w1{s}, 15:i64",
        f"  %q1{s}: i64 = sub.i64 %n1{s}, 8:i64",
        f"  %f1{s}: f32 = sitofp.f32 %q1{s}",
        f"  %w2{s}: i64 = shr.i64 %{word_var}, 8:i64",
        f"  %n2{s}: i64 = and.i64 %w2{s}, 15:i64",
        f"  %q2{s}: i64 = sub.i64 %n2{s}, 8:i64",
        f"  %f2{s}: f32 = sitofp.f32 %q2{s}",
        f"  %w3{s}: i64 = shr.i64 %{word_var}, 12:i64",
        f"  %n3{s}: i64 = and.i64 %w3{s}, 15:i64",
        f"  %q3{s}: i64 = sub.i64 %n3{s}, 8:i64",
        f"  %f3{s}: f32 = sitofp.f32 %q3{s}",
        f"  %wv0{s}: f32x4 = vec4.f32x4 %f0{s}, %f1{s}, %f2{s}, %f3{s}",
        f"  %xoff0{s}: i64 = shl.i64 {wi_var}, 5:i64",
        f"  %px0{s}: ptr = ptradd.ptr {x_var}, %xoff0{s}",
        f"  %xv0{s}: f32x4 = loadu.f32x4 %px0{s}",
        f"  %d0{s}: f32 = dot4.f32 %wv0{s}, %xv0{s}",
        f"  %w4{s}: i64 = shr.i64 %{word_var}, 16:i64",
        f"  %n4{s}: i64 = and.i64 %w4{s}, 15:i64",
        f"  %q4{s}: i64 = sub.i64 %n4{s}, 8:i64",
        f"  %f4{s}: f32 = sitofp.f32 %q4{s}",
        f"  %w5{s}: i64 = shr.i64 %{word_var}, 20:i64",
        f"  %n5{s}: i64 = and.i64 %w5{s}, 15:i64",
        f"  %q5{s}: i64 = sub.i64 %n5{s}, 8:i64",
        f"  %f5{s}: f32 = sitofp.f32 %q5{s}",
        f"  %w6{s}: i64 = shr.i64 %{word_var}, 24:i64",
        f"  %n6{s}: i64 = and.i64 %w6{s}, 15:i64",
        f"  %q6{s}: i64 = sub.i64 %n6{s}, 8:i64",
        f"  %f6{s}: f32 = sitofp.f32 %q6{s}",
        f"  %w7{s}: i64 = shr.i64 %{word_var}, 28:i64",
        f"  %n7{s}: i64 = and.i64 %w7{s}, 15:i64",
        f"  %q7{s}: i64 = sub.i64 %n7{s}, 8:i64",
        f"  %f7{s}: f32 = sitofp.f32 %q7{s}",
        f"  %wv1{s}: f32x4 = vec4.f32x4 %f4{s}, %f5{s}, %f6{s}, %f7{s}",
        f"  %xoff1{s}: i64 = add.i64 %xoff0{s}, 16:i64",
        f"  %px1{s}: ptr = ptradd.ptr {x_var}, %xoff1{s}",
        f"  %xv1{s}: f32x4 = loadu.f32x4 %px1{s}",
        f"  %d1{s}: f32 = dot4.f32 %wv1{s}, %xv1{s}",
        f"  %d8{s}: f32 = add.f32 %d0{s}, %d1{s}",
        f"  %acc_out{s}: f32 = fma.f32 %d8{s}, %sc{s}, {acc_in}",
    ]
    return lines, f"%acc_out{s}"


class RigInferJIT:
    """Static-shape `.rig` kernel compiler for GA104 32-lane Vulkan subgroups & Zen 3."""

    @staticmethod
    def emit_static_rwt_gemv_kernel(
        kernel_name: str,
        rows: int,
        cols: int,
        *,
        workgroup_size: int = 128,
        unroll_words: int = 2,
    ) -> str:
        """Emit a shape-baked `.rig` `kernel fn` for `Q4_S64` `(rows x cols) * (cols,)` GEMV.

        - Bakes `$ROWS`, `$COLS`, `$N_WORDS`, `$ROW_W_BYTES`, `$ROW_S_BYTES` as compile-time `const`s
          so push constants shrink to just 4 pointers (32 bytes) and loops avoid dynamic bounds.
        - When `unroll_words == 2` and `(cols // 8) >= 64` and `((cols // 8) % 64) == 0`,
          emits a 2x-unrolled 64-word/iter dual-accumulator body (256 B coalesced/iter across 32 lanes)
          for higher GA104 memory-level parallelism; otherwise emits clean 32-word stride loop.
        """
        if rows <= 0 or cols <= 0 or (cols % RWT_TILE_SIZE) != 0:
            raise ValueError(f"Invalid GEMV shape ({rows}, {cols}); requires rows>0, cols%64==0")
        if workgroup_size <= 0 or (workgroup_size % 32) != 0 or workgroup_size > 1024:
            raise ValueError(f"workgroup_size={workgroup_size} must be a multiple of 32 in 32..1024")

        rows_per_wg = workgroup_size // 32
        n_words = cols // 8
        n_tiles = cols // RWT_TILE_SIZE
        row_w_bytes = n_words * 4
        row_s_bytes = n_tiles * 2
        pfx = kernel_name.upper()

        use_unroll2 = unroll_words >= 2 and n_words >= 64 and (n_words % 64) == 0

        consts = [
            f"const {pfx}_ROWS: i64 = {rows}:i64",
            f"const {pfx}_COLS: i64 = {cols}:i64",
            f"const {pfx}_NWORDS: i64 = {n_words}:i64",
            f"const {pfx}_RW_BYTES: i64 = {row_w_bytes}:i64",
            f"const {pfx}_RS_BYTES: i64 = {row_s_bytes}:i64",
            f"const {pfx}_ROWS_WG: i64 = {rows_per_wg}:i64",
        ]

        if use_unroll2:
            # Exact multiple of 64 u32 words (512 weights) -> dual independent accumulators, zero tail!
            lines_a, acc_a = _emit_word_dot_ssa("wa", "%wi", "%row_w", "%row_s", "%x", "%acc0", "_a")
            lines_b, acc_b = _emit_word_dot_ssa("wb", "%wi_b", "%row_w", "%row_s", "%x", "%acc1", "_b")
            loop_section = "\n".join(
                [
                    "  br loop(%lane, 0.0:f32, 0.0:f32)",
                    "loop(%wi: i64, %acc0: f32, %acc1: f32):",
                    *lines_a,
                    "  %wi_b: i64 = add.i64 %wi, 32:i64",
                    *lines_b,
                    "  %wi2: i64 = add.i64 %wi, 64:i64",
                    f"  %more: bool = lt.i64 %wi2, ${pfx}_NWORDS",
                    f"  br %more, loop(%wi2, {acc_a}, {acc_b}), merge({acc_a}, {acc_b})",
                    "merge(%ma: f32, %mb: f32):",
                    "  %mtot: f32 = add.f32 %ma, %mb",
                    "  br reduce(%mtot)",
                ]
            )
        else:
            lines_a, acc_a = _emit_word_dot_ssa("wa", "%wi", "%row_w", "%row_s", "%x", "%acc", "_a")
            entry_branch = (
                "  br loop(%lane, 0.0:f32)"
                if n_words >= 32
                else f"  %has_w: bool = lt.i64 %lane, ${pfx}_NWORDS\n  br %has_w, loop(%lane, 0.0:f32), reduce(0.0:f32)"
            )
            loop_section = "\n".join(
                [
                    entry_branch,
                    "loop(%wi: i64, %acc: f32):",
                    *lines_a,
                    "  %wi2: i64 = add.i64 %wi, 32:i64",
                    f"  %more: bool = lt.i64 %wi2, ${pfx}_NWORDS",
                    f"  br %more, loop(%wi2, {acc_a}), reduce({acc_a})",
                ]
            )

        row_guard = (
            "  br active"
            if (rows % rows_per_wg) == 0
            else f"  %oob: bool = ge.i64 %row, ${pfx}_ROWS\n  br %oob, done, active"
        )

        return f"""{chr(10).join(consts)}

kernel fn {kernel_name}(%out: ptr, %w_q4: ptr, %scales_f16: ptr, %x: ptr) -> void
  workgroup [{workgroup_size}, 1, 1]
{{
entry:
  %wg: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %row0: i64 = mul.i64 %wg, ${pfx}_ROWS_WG
  %row: i64 = add.i64 %row0, %sg
{row_guard}
active:
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %rw_off: i64 = mul.i64 %row, ${pfx}_RW_BYTES
  %row_w: ptr = ptradd.ptr %w_q4, %rw_off
  %rs_off: i64 = mul.i64 %row, ${pfx}_RS_BYTES
  %row_s: ptr = ptradd.ptr %scales_f16, %rs_off
{loop_section}
reduce(%part: f32):
  %sum: f32 = sg_add.f32 %part
  %is0: bool = eq.i64 %lane, 0:i64
  br %is0, write_res(%sum), done
write_res(%val: f32):
  %ooff: i64 = shl.i64 %row, 2:i64
  %op: ptr = ptradd.ptr %out, %ooff
  store.f32 %op, %val
  br done
done:
  ret
}}
"""

    @classmethod
    def verify_static_kernel_cpu_and_spirv(
        cls,
        kernel_name: str,
        rows: int,
        cols: int,
        *,
        workgroup_size: int = 128,
        unroll_words: int = 2,
        verify_cpu_dispatch: bool = True,
        rigc_bin: Path | None = None,
    ) -> dict[str, Any]:
        """Emit, compile to SPIR-V (`<5 ms`), validate with `spirv-val`, and optionally check `cpu_dispatch`."""
        rb = rigc_bin or default_rigc_bin()
        src = cls.emit_static_rwt_gemv_kernel(
            kernel_name, rows, cols, workgroup_size=workgroup_size, unroll_words=unroll_words
        )
        spv: SpirvValidationReport = validate_rig_spirv(src, rigc_bin=rb, stem=kernel_name)
        res: dict[str, Any] = {
            "kernel_name": kernel_name,
            "rows": rows,
            "cols": cols,
            "workgroup_size": workgroup_size,
            "unroll_words": unroll_words,
            "footprint": estimate_rwt_gemv_bytes(rows, cols),
            "spirv": spv.to_dict(),
            "cpu_dispatch_checked": False,
            "cpu_dispatch_passed": None,
            "max_abs_err": None,
        }
        if not verify_cpu_dispatch or not (spv.compile_ok and spv.spirv_val_ok):
            return res

        # Numerical verification via cpu_dispatch (keep modest rows for snappy CPU test)
        mat = pack_q4_s64(kernel_name, _make_seeded_matrix(rows, cols, seed=9001 + rows + cols))
        x = _make_seeded_vec(cols, seed=9101 + cols)
        ref = rwt_q4_gemv_mat_ref(mat, x)
        rows_per_wg = workgroup_size // 32
        gx = (rows + rows_per_wg - 1) // rows_per_wg
        out_bytes = rows * 4

        driver = f"""import "std/kcpu.rig"
{src}
data W_MAT: i32 [ {", ".join(_u32_to_rig_i32_lit(u) for u in mat.w_q4_words)} ]
data X_VEC: f32 [ {", ".join(_fmt_f32(v) for v in x)} ]

fn main() -> i64 {{
entry:
  %out: ptr = alloca {out_bytes}:i64
  %s16: ptr = alloca {len(mat.scales_f16_bits) * 2}:i64
{chr(10).join(_store_u16_list("%s16", list(mat.scales_f16_bits), "sc_"))}
  %w: ptr = data W_MAT
  %x: ptr = data X_VEC
  %pc: ptr = alloca 128:i64
  %p0: ptr = ptradd.ptr %pc, 0:i64
  store.ptr %p0, %out
  %p1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %p1, %w
  %p2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %p2, %s16
  %p3: ptr = ptradd.ptr %pc, 24:i64
  store.ptr %p3, %x
  %rc: i64 = cpu_dispatch {kernel_name}, %pc, {gx}:i64, 1:i64, 1:i64
  br write_out(0:i64)
{_WRITE_BUF_BLOCKS.format(out_bytes=out_bytes).replace("%buf", "%out")}
}}
"""
        with tempfile.TemporaryDirectory(prefix=f"jit_{kernel_name}_") as tmp:
            td = Path(tmp)
            sp = td / f"{kernel_name}_drv.rig"
            sp.write_text(driver, encoding="utf-8")
            bp = td / f"{kernel_name}_bin"
            comp = compile_rig(rb, sp, bp, stack_guard=True, timeout_s=10.0)
            if not comp.ok:
                res["cpu_dispatch_checked"] = True
                res["cpu_dispatch_passed"] = False
                res["error"] = comp.stderr_raw[:400]
                return res
            run = run_sandboxed_binary(bp, td, timeout_s=10.0)
            res["cpu_dispatch_checked"] = True
            if not run.ok or len(run.stdout) != out_bytes:
                res["cpu_dispatch_passed"] = False
                res["error"] = f"rc={run.returncode} out={len(run.stdout)}/{out_bytes}"
                return res
            got = struct.unpack(f"<{rows}f", run.stdout)
            max_err = max(abs(a - b) for a, b in zip(got, ref))
            res["max_abs_err"] = round(max_err, 7)
            res["cpu_dispatch_passed"] = max_err < 1e-3
            return res

    @classmethod
    def emit_gpu_gemv_benchmark_program(
        cls,
        rows: int,
        cols: int,
        *,
        rigvk_helper_path: str,
        workgroup_size: int = 128,
        unroll_words: int = 2,
        warmup_iters: int = 16,
        bench_iters: int = 64,
    ) -> str:
        """Emit a complete `std/gpu.rig` RTX 3070 `rigvk` `.rwt` Q4_S64 GEMV benchmark program.

        Compiles with `rigc` on CPU right now (zero GPU execution needed to verify compilation);
        when executed on an idle RTX 3070 (`pulse load == quiet`), measures exact VRAM-resident
        dispatch latency (`gpu_last_submit_ns`) and prints `<best_ns> <median_ns>` for the
        §8.8 `>=250 GB/s` `[3584x3584]` falsification gate!
        """
        kname = f"k_rwt_gemv_{rows}x{cols}"
        ksrc = cls.emit_static_rwt_gemv_kernel(
            kname, rows, cols, workgroup_size=workgroup_size, unroll_words=unroll_words
        )
        fp = estimate_rwt_gemv_bytes(rows, cols)
        rows_per_wg = workgroup_size // 32
        gx = (rows + rows_per_wg - 1) // rows_per_wg

        # 64B-aligned offsets inside VRAM buffer
        def _a64(n: int) -> int:
            return (n + 63) & ~63

        w_bytes = _a64(int(fp["w_q4_bytes"]))
        s_bytes = _a64(int(fp["scales_f16_bytes"]))
        x_bytes = _a64(int(fp["x_bytes"]))
        o_bytes = _a64(int(fp["out_bytes"]))

        off_w = 0
        off_s = off_w + w_bytes
        off_x = off_s + s_bytes
        off_o = off_x + x_bytes
        total_vram = _a64(off_o + o_bytes + 4096)
        host_heap = _a64(max(65536, x_bytes + o_bytes + 4096))

        return f"""import "std/gpu.rig"
import "std/fmt.rig"

{ksrc}

fn main() -> i64 {{
entry:
  %helper: ptr = str "{rigvk_helper_path}\\0"
  %g: ptr = call gpu_open_ex(%helper, {host_heap}:i64, {total_vram}:i64, 0:i64)
  %null_g: bool = eq.ptr %g, 0:ptr
  br %null_g, fail(10:i64), check_caps
check_caps:
  %sgp: ptr = ptradd.ptr %g, $GPU_SUBGROUP
  %sg_sz: i64 = load.i64 %sgp
  %s16p: ptr = ptradd.ptr %g, $GPU_STORAGE16
  %s16: i64 = load.i64 %s16p
  %bad_sg: bool = ne.i64 %sg_sz, 32:i64
  %bad_s16: bool = eq.i64 %s16, 0:i64
  %bad_cap: bool = or.bool %bad_sg, %bad_s16
  br %bad_cap, fail_close(11:i64), load_mod
load_mod:
  %mod: ptr = spirv_module
  %lrc: i64 = call gpu_load(%g, %mod)
  %lbad: bool = ne.i64 %lrc, 0:i64
  br %lbad, fail_close(12:i64), prep
prep:
  %prc: i64 = call gpu_prepare_all(%g)
  %pbad: bool = ne.i64 %prc, 0:i64
  br %pbad, fail_close(13:i64), setup_vram
setup_vram:
  %vram: ptr = call gpu_vram(%g)
  %vw: ptr = ptradd.ptr %vram, {off_w}:i64
  %vs: ptr = ptradd.ptr %vram, {off_s}:i64
  %vx: ptr = ptradd.ptr %vram, {off_x}:i64
  %vo: ptr = ptradd.ptr %vram, {off_o}:i64
  call gpu_begin(%g)
  %vw_i: i64 = ptrtoint.i64 %vw
  %vs_i: i64 = ptrtoint.i64 %vs
  %vx_i: i64 = ptrtoint.i64 %vx
  %f1: ptr = call gpu_step(%g, $GPU_STEP_FILL, %vw_i, 0x98769876:i64, {w_bytes}:i64)
  %f2: ptr = call gpu_step(%g, $GPU_STEP_FILL, %vs_i, 0x38003800:i64, {s_bytes}:i64)
  %f3: ptr = call gpu_step(%g, $GPU_STEP_FILL, %vx_i, 0x3f000000:i64, {x_bytes}:i64)
  %src0: i64 = call gpu_request(%g, $GPU_CMD_SUBMIT)
  %sbad0: bool = ne.i64 %src0, 0:i64
  br %sbad0, fail_close(14:i64), set_pc
set_pc:
  %pc: ptr = call gpu_pc(%g)
  %pc0: ptr = ptradd.ptr %pc, 0:i64
  store.ptr %pc0, %vo
  %pc1: ptr = ptradd.ptr %pc, 8:i64
  store.ptr %pc1, %vw
  %pc2: ptr = ptradd.ptr %pc, 16:i64
  store.ptr %pc2, %vs
  %pc3: ptr = ptradd.ptr %pc, 24:i64
  store.ptr %pc3, %vx
  %kname: ptr = str "{kname}\\0"
  br warmup(0:i64)
warmup(%wi: i64):
  %wrc: i64 = call gpu_dispatch(%g, %kname, {gx}:i64, 1:i64, 1:i64)
  %wbad: bool = ne.i64 %wrc, 0:i64
  br %wbad, fail_close(15:i64), warmup_next(%wi)
warmup_next(%wi2: i64):
  %wi3: i64 = add.i64 %wi2, 1:i64
  %wmore: bool = lt.i64 %wi3, {warmup_iters}:i64
  br %wmore, warmup(%wi3), bench_init
bench_init:
  %nsp: ptr = ptradd.ptr %g, $GPU_NS
  br bench(0:i64, 9223372036854775807:i64, 0:i64)
bench(%bi: i64, %best_ns: i64, %sum_ns: i64):
  %brc: i64 = call gpu_dispatch(%g, %kname, {gx}:i64, 1:i64, 1:i64)
  %bbad: bool = ne.i64 %brc, 0:i64
  br %bbad, fail_close(16:i64), bench_acc(%bi, %best_ns, %sum_ns)
bench_acc(%bi2: i64, %best2: i64, %sum2: i64):
  %ns: i64 = load.i64 %nsp
  %is_lt: bool = lt.i64 %ns, %best2
  %best3: i64 = select.i64 %is_lt, %ns, %best2
  %sum3: i64 = add.i64 %sum2, %ns
  %bi3: i64 = add.i64 %bi2, 1:i64
  %bmore: bool = lt.i64 %bi3, {bench_iters}:i64
  br %bmore, bench(%bi3, %best3, %sum3), done(%best3, %sum3)
done(%final_best: i64, %final_sum: i64):
  %mean_ns: i64 = div.i64 %final_sum, {bench_iters}:i64
  %outbuf: ptr = alloca 64:i64
  %n1: i64 = call fmt_i64(%outbuf, %final_best)
  %sp_p: ptr = ptradd.ptr %outbuf, %n1
  store8.i64 %sp_p, 32:i64
  %n1s: i64 = add.i64 %n1, 1:i64
  %p2: ptr = ptradd.ptr %outbuf, %n1s
  %n2: i64 = call fmt_i64(%p2, %mean_ns)
  %ntot: i64 = add.i64 %n1s, %n2
  %nlp: ptr = ptradd.ptr %outbuf, %ntot
  store8.i64 %nlp, 10:i64
  %nwr: i64 = add.i64 %ntot, 1:i64
  %wres: i64 = syscall 1:i64, 1:i64, %outbuf, %nwr
  call gpu_close(%g)
  ret 0:i64
fail_close(%code: i64):
  call gpu_close(%g)
  ret %code
fail(%code2: i64):
  ret %code2
}}
"""


# ---------------------------------------------------------------------------
# 3. §8.8 Falsification Test (b): 22-Token Branching Tree-N-Gram Simulator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DraftTree:
    """Draft tree matching `riginfer_tree_verify_accept` layout (node 0 = root)."""

    parents: tuple[int, ...]
    draft_tokens: tuple[int, ...]
    depths: tuple[int, ...]

    @property
    def n_nodes(self) -> int:
        return len(self.parents)


class TreeNGramDrafter:
    """Combines a training-only static n-gram transition table with rolling session suffix matches.

    Can emit either:
    - `draft_linear(prefix, max_len=16)`: standard `llama.cpp` linear chain (`m=16`).
    - `draft_tree(prefix, max_nodes=22, max_branch=4, max_depth=12)`: §8.8 22-node branching tree
      filling GA104's single-read compute ridge with multiple legal next op/operand continuations.
    """

    def __init__(self, *, max_order: int = 5) -> None:
        self.max_order = max_order
        # context tuple -> Counter[next_token]
        self._static: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    def fit(self, token_sequences: Sequence[Sequence[int]]) -> None:
        """Fit strictly on training-only token sequences."""
        for seq in token_sequences:
            n = len(seq)
            for i in range(n):
                tok = int(seq[i])
                max_k = min(self.max_order, i)
                for k in range(1, max_k + 1):
                    ctx = tuple(int(t) for t in seq[i - k : i])
                    self._static[ctx][tok] += 1

    def _query_candidates(
        self,
        context: tuple[int, ...],
        rolling_history: Sequence[int],
        *,
        top_k: int = 4,
    ) -> list[tuple[int, float]]:
        """Return up to `top_k` `(token, score)` predictions combining rolling suffix + static n-gram."""
        scores: dict[int, float] = {}
        # 1. Rolling suffix match in current prompt/session (like `ngram-simple` + `RigSession`)
        hist_len = len(rolling_history)
        if hist_len >= 2 and context:
            max_m = min(self.max_order, len(context), hist_len - 1)
            for m in range(max_m, 1, -1):
                needle = context[-m:]
                # Scan recent occurrences (most recent weighted highest)
                hits: Counter[int] = Counter()
                for pos in range(hist_len - m):
                    if tuple(rolling_history[pos : pos + m]) == needle:
                        nxt = int(rolling_history[pos + m])
                        hits[nxt] += 1
                if hits:
                    tot = sum(hits.values())
                    for tok, cnt in hits.items():
                        # Rolling match bonus scales with matched suffix length m
                        sc = (2.0 + 0.5 * m) * (cnt / tot)
                        if sc > scores.get(tok, 0.0):
                            scores[tok] = sc
                    break

        # 2. Static training-only n-gram table (longest matching order down to 1)
        max_k = min(self.max_order, len(context))
        for k in range(max_k, 0, -1):
            ctx = context[-k:]
            ctr = self._static.get(ctx)
            if ctr:
                tot = sum(ctr.values())
                for tok, cnt in ctr.most_common(top_k):
                    prob = cnt / tot
                    # Slight length discount vs exact longer context
                    sc = (1.0 + 0.25 * k) * prob
                    if sc > scores.get(tok, 0.0):
                        scores[tok] = sc
                if len(scores) >= top_k:
                    break

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]

    def draft_linear(
        self,
        prefix: Sequence[int],
        rolling_history: Sequence[int],
        *,
        max_len: int = 16,
    ) -> DraftTree:
        """Draft a single linear chain of up to `max_len` tokens (`m=16` baseline)."""
        parents = [-1]
        tokens = [0]
        depths = [0]
        cur_ctx = list(int(t) for t in prefix[-self.max_order :])
        for step in range(max_len):
            cands = self._query_candidates(tuple(cur_ctx), rolling_history, top_k=1)
            if not cands:
                break
            tok = cands[0][0]
            parents.append(step)
            tokens.append(tok)
            depths.append(step + 1)
            cur_ctx.append(tok)
            if len(cur_ctx) > self.max_order:
                cur_ctx = cur_ctx[-self.max_order :]
        return DraftTree(tuple(parents), tuple(tokens), tuple(depths))

    def draft_tree(
        self,
        prefix: Sequence[int],
        rolling_history: Sequence[int],
        *,
        max_nodes: int = 22,
        max_branch: int = 3,
        max_depth: int = 12,
    ) -> DraftTree:
        """Best-first priority-queue branching draft tree (`max_nodes=22` GA104 compute ridge)."""
        parents = [-1]
        tokens = [0]
        depths = [0]
        root_ctx = tuple(int(t) for t in prefix[-self.max_order :])

        # Max-heap (negated cumulative score, depth, counter, parent_id, token, child_ctx)
        heap: list[tuple[float, int, int, int, int, tuple[int, ...]]] = []
        seq_id = 0

        def _push_children(parent_idx: int, parent_score: float, parent_depth: int, ctx: tuple[int, ...]) -> None:
            nonlocal seq_id
            if parent_depth >= max_depth:
                return
            cands = self._query_candidates(ctx, rolling_history, top_k=max_branch)
            for tok, sc in cands:
                # Normalize score to (0, 1] decay so deeper low-prob paths don't starve high-prob siblings
                child_sc = parent_score * min(0.95, sc / 4.5)
                next_ctx = (ctx + (tok,))[-self.max_order :]
                seq_id += 1
                heapq.heappush(heap, (-child_sc, parent_depth + 1, seq_id, parent_idx, tok, next_ctx))

        _push_children(0, 1.0, 0, root_ctx)

        while heap and len(parents) < max_nodes:
            neg_sc, dep, _, pid, tok, cctx = heapq.heappop(heap)
            # Deduplicate identical sibling token under same parent
            dup = any(parents[i] == pid and tokens[i] == tok for i in range(1, len(parents)))
            if dup:
                continue
            node_idx = len(parents)
            parents.append(pid)
            tokens.append(tok)
            depths.append(dep)
            _push_children(node_idx, -neg_sc, dep, cctx)

        return DraftTree(tuple(parents), tuple(tokens), tuple(depths))


def verify_tree_against_ground_truth(tree: DraftTree, ground_truth_suffix: Sequence[int]) -> int:
    """Exact greedy tree-verification matching `riginfer_tree_verify_accept`.

    Returns total tokens emitted in ONE target forward pass (`1` bonus token + accepted draft depth).
    """
    if not ground_truth_suffix:
        return 0
    cur = 0
    pos = 0
    n_gt = len(ground_truth_suffix)
    while pos < n_gt:
        want = int(ground_truth_suffix[pos])
        pos += 1  # target forward pass at `cur` always produces `want`
        if pos >= n_gt:
            break
        # Check if `tree` has a child of `cur` matching `want`
        nxt = -1
        for j in range(cur + 1, tree.n_nodes):
            if tree.parents[j] == cur and tree.draft_tokens[j] == want:
                nxt = j
                break
        if nxt < 0:
            break
        cur = nxt
    return pos


def simulate_tree_vs_linear_speculation(
    train_sequences: Sequence[Sequence[int]],
    eval_sequences: Sequence[Sequence[int]],
    *,
    prompt_prefix_len: int = 8,
    linear_m: int = 16,
    tree_nodes: int = 22,
    tree_branch: int = 3,
    max_order: int = 5,
    use_rolling_session: bool = False,
    session_window: int = 2048,
) -> dict[str, Any]:
    """Compare linear `m=16` chain vs 22-node branching Tree-N-Gram across held-out token sequences.

    When `use_rolling_session=True`, maintains a rolling `RigSession` token window across
    previously verified functions in the same module (matching §8.8's rolling suffix automaton).
    """
    drafter = TreeNGramDrafter(max_order=max_order)
    drafter.fit(train_sequences)

    total_tokens = 0
    lin_steps = 0
    tree_steps = 0
    lin_drafted = 0
    tree_drafted = 0
    session_hist: list[int] = []

    for seq in eval_sequences:
        if len(seq) <= prompt_prefix_len:
            continue
        start = prompt_prefix_len
        n = len(seq)
        total_tokens += n - start
        base_hist = session_hist[-session_window:] if use_rolling_session else []

        # Linear simulation
        pos = start
        while pos < n:
            prefix = seq[:pos]
            hist = base_hist + list(prefix) if base_hist else prefix
            dt = drafter.draft_linear(prefix, hist, max_len=linear_m)
            lin_drafted += max(0, dt.n_nodes - 1)
            adv = max(1, verify_tree_against_ground_truth(dt, seq[pos:]))
            pos += adv
            lin_steps += 1

        # Branching Tree simulation
        pos = start
        while pos < n:
            prefix = seq[:pos]
            hist = base_hist + list(prefix) if base_hist else prefix
            dt = drafter.draft_tree(prefix, hist, max_nodes=tree_nodes, max_branch=tree_branch)
            tree_drafted += max(0, dt.n_nodes - 1)
            adv = max(1, verify_tree_against_ground_truth(dt, seq[pos:]))
            pos += adv
            tree_steps += 1

        if use_rolling_session:
            session_hist.extend(int(t) for t in seq)

    lin_tok_per_step = total_tokens / max(1, lin_steps)
    tree_tok_per_step = total_tokens / max(1, tree_steps)
    speedup = lin_steps / max(1, tree_steps)
    return {
        "eval_sequences": len(eval_sequences),
        "total_decoded_tokens": total_tokens,
        "use_rolling_session": use_rolling_session,
        "linear_m": linear_m,
        "tree_nodes": tree_nodes,
        "tree_branch": tree_branch,
        "linear_verify_steps": lin_steps,
        "tree_verify_steps": tree_steps,
        "linear_tokens_per_step": round(lin_tok_per_step, 4),
        "tree_tokens_per_step": round(tree_tok_per_step, 4),
        "tree_over_linear_step_speedup": round(speedup, 4),
        "tree_gain_pct": round((speedup - 1.0) * 100.0, 2),
        "mean_linear_draft_nodes": round(lin_drafted / max(1, lin_steps), 2),
        "mean_tree_draft_nodes": round(tree_drafted / max(1, tree_steps), 2),
    }
