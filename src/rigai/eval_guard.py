"""Central anti-leakage guard across all Phase 1 (v2), Phase 2 (dev_v3 + SEALED holdout_v3),
and Phase 4 (SEALED holdout_v4) benchmarks.

Every training corpus builder, teacher RFT/RLEF distiller, n-gram cache builder, llama-imatrix
calibration builder, RLVR task pool, Rig-Pointer probe, and WSP synthetic probe generator MUST
import and assert `FORBIDDEN_EVAL_NAMES_V4` (and `assert_no_eval_leakage`).
"""

from __future__ import annotations

from rigai.tasks_v3_dev import all_dev_v3_defs

try:
    from rigai.tasks_v3_holdout import all_holdout_v3_defs
except ImportError:  # Zero-holdout remote worker (datasets pre-verified locally)
    def all_holdout_v3_defs() -> list:  # type: ignore[misc]
        return []

try:
    from rigai.tasks_v4_holdout import all_holdout_v4_defs
except ImportError:  # Zero-holdout remote worker (datasets pre-verified locally)
    def all_holdout_v4_defs() -> list:  # type: ignore[misc]
        return []

FORBIDDEN_EVAL_NAMES_V2: frozenset[str] = frozenset(
    {
        # dev_v2
        "chunk_index",
        "chunk_in_bounds",
        "voxel_face_mask",
        "mask_bit",
        "clamp_i64",
        "sum_range",
        "pack_rgb24",
        "dot_i64",
        "count_pos3",
        "popcount_i64",
        "gcd_i64",
        "array_max_i64",
        "reverse_i64_inplace",
        "prefix_sum_i64",
        "f32_lerp",
        "umin_i64",
        "sum_i64_bad_stride",
        "str_count_byte",
        "mem_prefix_match",
        # holdout_v2 (retired regression-only)
        "morton_2d_encode",
        "binary_search_i64",
        "is_power_of_two",
        "rle_count_runs",
        "sat_add_i32",
        "manhattan_3d",
        "vec3_dot_f32",
        "copy_i64_slice",
        "div_pow2_signed",
        "double_add_one",
        "count_down_sum",
        "saxpy_f32",
        "relu_f32",
    }
)

_V3_STRIP_PREFIXES = (
    "d3_", "h3_", "d3_k_", "h3_k_", "d3_rc_", "h3_rc_", "d3_rs_", "h3_rs_", "d3_clar_", "h3_clar_",
)
_V4_STRIP_PREFIXES = (
    "h4_", "h4_k_", "h4_rc_", "h4_rs_", "h4_nq_", "h4_clar_", "h4_std_", "h4_multi_", "h4_nbr_",
)


def _collect_v3_names() -> frozenset[str]:
    names: set[str] = set(FORBIDDEN_EVAL_NAMES_V2)
    for td in all_dev_v3_defs() + all_holdout_v3_defs():
        names.add(td.task_id)
        names.add(td.fn_name)
        for pfx in _V3_STRIP_PREFIXES:
            if td.fn_name.startswith(pfx):
                names.add(td.fn_name[len(pfx):])
        for n in td.neighbor_names:
            names.add(n)
    return frozenset(names)


def _collect_v4_names() -> frozenset[str]:
    names: set[str] = set(FORBIDDEN_EVAL_NAMES_V3)
    for td in all_holdout_v4_defs():
        names.add(td.task_id)
        names.add(td.fn_name)
        for pfx in _V4_STRIP_PREFIXES:
            if td.fn_name.startswith(pfx):
                names.add(td.fn_name[len(pfx):])
        for n in td.neighbor_names:
            names.add(n)
            for pfx in _V4_STRIP_PREFIXES:
                if n.startswith(pfx):
                    names.add(n[len(pfx):])
    return frozenset(names)


FORBIDDEN_EVAL_NAMES_V3: frozenset[str] = _collect_v3_names()
FORBIDDEN_EVAL_NAMES_V4: frozenset[str] = _collect_v4_names()


def assert_no_eval_leakage(fn_name: str, *, allow_substring: bool = False) -> None:
    """Raise ValueError if `fn_name` collides with any v2, dev_v3, SEALED holdout_v3, or SEALED holdout_v4 task."""
    low = fn_name.strip().lower()
    if low in FORBIDDEN_EVAL_NAMES_V4:
        raise ValueError(f"Eval leakage blocked: '{fn_name}' is in FORBIDDEN_EVAL_NAMES_V4")
    if not allow_substring:
        for pfx in ("d3_", "h3_", "h4_", "dev_", "holdout_"):
            if low.startswith(pfx):
                raise ValueError(f"Eval prefix blocked in training: '{fn_name}'")
