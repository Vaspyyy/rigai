"""SEALED eval_holdout_v4 (176 stratified tasks): evaluated ONCE at the very end of Phase 4 (Rai Nano 3).

Strata (176 total = 136 implement [incl. 16 novel `num_quant` + 12 SPIR-V GPU kernels] + 24 repair + 16 clarify):
  - int_bit:         24
  - cfg_loop:        24
  - mem_ptr:         24
  - float_simd:      20
  - multi_std:       16
  - num_quant:       16  (NEW Phase 4 stratum: numerical/quantized micro-kernels, disjoint from RigInfer!)
  - repair_compile:  12
  - repair_semantic: 12
  - gpu_kernel:      12
  - clarify:         16

STRICT INTEGRITY POLICY:
- NEVER tune prompts, training data, Corpus v6, RLVR pools, n-gram caches, imatrix text,
  WSP probes, or hyperparameters against this suite.
- Verified ONLY via pytest with reference bodies + §8.1 RigMutant oracle integrity audit during
  construction, and evaluated ONCE at the very end of Phase 4 across Phase 2/3.5 champions +
  final Rai Nano 3 Pareto champions (ZERO post-hoc tuning afterward!).
"""

from __future__ import annotations

from rigai.tasks import BenchmarkTask
from rigai.tasks_v3_common import V3TaskDef, materialize_v3_suite
from rigai.tasks_v4_holdout_a import holdout_v4_cfg_loop_defs, holdout_v4_int_bit_defs
from rigai.tasks_v4_holdout_b import holdout_v4_float_simd_defs, holdout_v4_mem_ptr_defs
from rigai.tasks_v4_holdout_c import (
    holdout_v4_clarify_defs,
    holdout_v4_gpu_kernel_defs,
    holdout_v4_multi_std_defs,
    holdout_v4_num_quant_defs,
    holdout_v4_repair_defs,
)


def all_holdout_v4_defs() -> list[V3TaskDef]:
    return (
        holdout_v4_int_bit_defs()
        + holdout_v4_cfg_loop_defs()
        + holdout_v4_mem_ptr_defs()
        + holdout_v4_float_simd_defs()
        + holdout_v4_multi_std_defs()
        + holdout_v4_num_quant_defs()
        + holdout_v4_repair_defs()
        + holdout_v4_gpu_kernel_defs()
        + holdout_v4_clarify_defs()
    )


def build_holdout_v4_suite(
    compiler_rev: str,
    *,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> list[BenchmarkTask]:
    """Return all 176 SEALED stratified `eval_holdout_v4` tasks."""
    return materialize_v3_suite(
        all_holdout_v4_defs(),
        subdir="v4_holdout",
        suite_rev="eval-holdout-v4-sealed",
        compiler_rev=compiler_rev,
        max_attempts=max_attempts,
        wall_clock_s=wall_clock_s,
        check_prefix="v4",
    )
