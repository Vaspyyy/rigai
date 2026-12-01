"""SEALED eval_holdout_v3 (160 stratified tasks): evaluated ONCE at the very end of Phase 2.

STRICT INTEGRITY POLICY:
- NEVER tune prompts, training data, hyperparameters, WSP probes, n-gram caches, imatrix text,
  or RLVR pools against this suite.
- Evaluated ONLY via pytest with reference bodies (to verify oracle soundness) and ONCE at the
  end of Phase 2 on baseline anchors + final Rai Nano 2 Pareto champions.
"""

from __future__ import annotations

from rigai.tasks import BenchmarkTask
from rigai.tasks_v3_common import V3TaskDef, materialize_v3_suite
from rigai.tasks_v3_holdout_a import (
    holdout_cfg_loop_defs,
    holdout_float_simd_defs,
    holdout_int_bit_defs,
    holdout_mem_ptr_defs,
)
from rigai.tasks_v3_holdout_b import (
    _fix_holdout_repair_defs,
    holdout_clarify_defs,
    holdout_gpu_kernel_defs,
    holdout_multi_std_defs,
)


def all_holdout_v3_defs() -> list[V3TaskDef]:
    return (
        holdout_int_bit_defs()
        + holdout_cfg_loop_defs()
        + holdout_mem_ptr_defs()
        + holdout_float_simd_defs()
        + holdout_multi_std_defs()
        + _fix_holdout_repair_defs()
        + holdout_gpu_kernel_defs()
        + holdout_clarify_defs()
    )


def build_holdout_v3_suite(
    compiler_rev: str,
    *,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
) -> list[BenchmarkTask]:
    """Return all 160 SEALED stratified `eval_holdout_v3` tasks."""
    return materialize_v3_suite(
        all_holdout_v3_defs(),
        subdir="v3_holdout",
        suite_rev="eval-holdout-v3-sealed",
        compiler_rev=compiler_rev,
        max_attempts=max_attempts,
        wall_clock_s=wall_clock_s,
    )
