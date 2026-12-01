"""eval_dev_v3 (160 stratified tasks): hillclimbing, ablations, and Pareto checkpoint selection.

Strata (160 total = 120 implement [incl. 12 SPIR-V GPU kernels] + 24 repair + 16 clarify):
  - int_bit:         24
  - cfg_loop:        24
  - mem_ptr:         24
  - float_simd:      20
  - multi_std:       16
  - repair_compile:  12
  - repair_semantic: 12
  - gpu_kernel:      12
  - clarify:         16

Strictly disjoint from SEALED eval_holdout_v3 and all training corpora / RLVR / WSP probes.
"""

from __future__ import annotations

from rigai.tasks import BenchmarkTask
from rigai.tasks_v3_common import V3TaskDef, materialize_v3_suite
from rigai.tasks_v3_dev_a import (
    dev_cfg_loop_defs,
    dev_float_simd_defs,
    dev_int_bit_defs,
    dev_mem_ptr_defs,
)
from rigai.tasks_v3_dev_b import (
    dev_clarify_defs,
    dev_gpu_kernel_defs,
    dev_multi_std_defs,
    dev_repair_defs,
)


def all_dev_v3_defs() -> list[V3TaskDef]:
    return (
        dev_int_bit_defs()
        + dev_cfg_loop_defs()
        + dev_mem_ptr_defs()
        + dev_float_simd_defs()
        + dev_multi_std_defs()
        + dev_repair_defs()
        + dev_gpu_kernel_defs()
        + dev_clarify_defs()
    )


def build_dev_v3_suite(
    compiler_rev: str,
    *,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> list[BenchmarkTask]:
    """Return all 160 stratified `eval_dev_v3` tasks (materializing fixtures & registering oracles)."""
    return materialize_v3_suite(
        all_dev_v3_defs(),
        subdir="v3_dev",
        suite_rev="eval-dev-v3",
        compiler_rev=compiler_rev,
        max_attempts=max_attempts,
        wall_clock_s=wall_clock_s,
    )
