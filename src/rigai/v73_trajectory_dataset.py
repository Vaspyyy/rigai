"""v7.3 Authentic Multi-Turn Trajectory Dataset Builder (Strict Eval Isolation).

Converts authentic Nano engineering lineages harvested on isolated train families
(plus optional verified train-only repair/optimization pairs) into:
1. Multi-turn Localized-Patch & Profile-Guided SFT JSONL (`messages` with Turn 1
   imperfect implementation + concise/progressive verifier feedback -> Turn 2
   surgical `rigpatch` or full repair, strictly verified to improve parity/speedup).
2. Multi-turn RLVR Trajectory Credit records (pre-annotated with discounted
   trajectory credit from `compute_trajectory_credit`).

STRICT ISOLATION: Refuses any `split == "val"`, `eval_contaminated_do_not_train == True`,
or `riginfer_*` function name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rigai.ir_profiler import format_concise_profile, profile_rig_body
from rigai.ssa_patch import (
    LOCALIZED_PATCH_INSTRUCTIONS,
    apply_localized_patch,
    extract_minimal_patch_hunks,
    format_numbered_rig_body,
)
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT as SYSTEM_PROMPT_V3_COMPACT


@dataclass(frozen=True)
class TrajectoryBuildStats:
    trajectories_read: int
    sft_records_written: int
    localized_patch_records: int
    profile_guided_records: int
    full_repair_records: int
    blocked_eval_records: int
    skipped_low_credit: int


def _assert_not_eval(rec: dict[str, Any]) -> None:
    if rec.get("eval_contaminated_do_not_train"):
        raise ValueError(f"EVAL LEAKAGE BLOCKED: contaminated record {rec.get('task_id')}")
    if str(rec.get("split", "")).lower() == "val":
        raise ValueError(f"EVAL LEAKAGE BLOCKED: val split record {rec.get('task_id')}")
    if str(rec.get("fn_name", "")).startswith("riginfer_"):
        raise ValueError(f"EVAL LEAKAGE BLOCKED: riginfer function {rec.get('fn_name')}")


def _build_turn_prompt(
    task_meta: dict[str, Any],
    parent_body: str,
    diagnostics_text: str,
    *,
    localized: bool,
) -> str:
    hdr = task_meta.get("header") or f"fn {task_meta['fn_name']}(...)"
    contract = task_meta.get("contract") or f"Repair or optimize `{task_meta['fn_name']}`."
    parts = [
        f"Task: Iteratively repair or optimize ONLY the body of `{task_meta['fn_name']}`.",
        f"Target function header (immutable):\n{hdr}",
        f"Contract:\n{contract}",
    ]
    if diagnostics_text.strip():
        parts.append(diagnostics_text.strip())
    if localized:
        parts.append(
            "Current implementation (numbered for surgical patching):\n```rig\n"
            + format_numbered_rig_body(parent_body)
            + "\n```"
        )
        parts.append(LOCALIZED_PATCH_INSTRUCTIONS)
    else:
        parts.append("Current implementation:\n```rig\n" + parent_body.strip("\n") + "\n```")
        parts.append("Return ONLY the corrected replacement body in a ```rig block.")
    return "\n\n".join(parts)


def build_v73_sft_from_authentic_trajectories(
    trajectories_jsonl: Path,
    rlvr_bank_jsonl: Path,
    out_sft_jsonl: Path,
    *,
    min_step_credit: float = 0.15,
    max_patch_lines_ratio: float = 0.65,
) -> TrajectoryBuildStats:
    """Build multi-turn localized-patch & profile-guided SFT records from authentic Nano trajectories."""
    # Load task metadata strictly from train split
    task_lookup: dict[str, dict[str, Any]] = {}
    for ln in rlvr_bank_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("split") == "val" or str(r.get("fn_name", "")).startswith("riginfer_"):
            continue
        kw = "kernel fn" if r.get("is_kernel") else "fn"
        params = ", ".join(f"{p[0]}: {p[1]}" for p in r["params"])
        effs = " ".join(r.get("effects") or ())
        hdr = f"{kw} {r['fn_name']}({params}) -> {r['ret']}" + (f" {effs}" if effs else "")
        task_lookup[r["prob_id"]] = {
            "fn_name": r["fn_name"],
            "header": hdr,
            "contract": r.get("contract", ""),
            "params": tuple((p[0], p[1]) for p in r["params"]),
            "baseline_body": r.get("baseline_body") or r.get("stub_body") or "",
            "is_kernel": bool(r.get("is_kernel")),
            "family": r.get("family", "unknown"),
        }

    out_records: list[dict[str, Any]] = []
    n_read = 0
    n_loc = 0
    n_prof = 0
    n_full = 0
    n_blocked = 0
    n_skipped = 0

    for ln in trajectories_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        n_read += 1
        rec = json.loads(ln)
        _assert_not_eval(rec)
        tid = rec["task_id"]
        meta = task_lookup.get(tid)
        if meta is None:
            n_blocked += 1
            continue

        steps = rec.get("steps") or []
        prev_body = meta["baseline_body"]
        for st in steps:
            node = st["node"]
            cred = st["credit"]
            total_c = float(cred.get("total_credit", 0.0))
            child_body = node["body"]
            # Require positive trajectory credit, non-alpha-equivalence, and zero case regression!
            ret = node.get("retention") or {}
            if (
                total_c < min_step_credit
                or node.get("alpha_equivalent_to_parent")
                or node.get("alpha_equivalent_to_root")
                or bool(ret.get("regressed_case_ids"))
            ):
                n_skipped += 1
                prev_body = child_body
                continue

            # Determine whether surgical localized patch is compact & lossless
            p_lines = max(1, len(prev_body.strip("\n").splitlines()))
            hunks = extract_minimal_patch_hunks(prev_body, child_body)
            use_localized = False
            if hunks and prev_body.strip().startswith("entry:"):
                chk = apply_localized_patch(prev_body, f"```rigpatch\n{hunks}\n```", fn_params=meta["params"])
                if chk.ok and chk.patched_body == child_body.strip("\n") and (chk.lines_changed / p_lines) <= max_patch_lines_ratio:
                    use_localized = True

            diag_txt = node.get("diagnostics_text") or ""
            if not diag_txt and prev_body.strip().startswith("entry:"):
                prof = profile_rig_body(prev_body, meta["params"])
                diag_txt = format_concise_profile(
                    prof, speedup_x=1.0, min_speedup_x=1.05, is_gpu=meta["is_kernel"]
                )

            user_prompt = _build_turn_prompt(meta, prev_body, diag_txt, localized=use_localized)
            asst_reply = f"```rigpatch\n{hunks}\n```" if use_localized else f"```rig\n{child_body.strip()}\n```"

            is_prof_opt = bool(node.get("perf", {}).get("noise_verified"))
            if use_localized:
                n_loc += 1
            else:
                n_full += 1
            if is_prof_opt:
                n_prof += 1

            out_records.append(
                {
                    "curriculum": "v7.3-authentic-iterative",
                    "task_id": tid,
                    "family": meta["family"],
                    "fn_name": meta["fn_name"],
                    "split": "train",
                    "edit_style": "localized_patch" if use_localized else "full_repair",
                    "is_profile_guided_opt": is_prof_opt,
                    "trajectory_credit": round(total_c, 4),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_V3_COMPACT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": asst_reply},
                    ],
                }
            )
            prev_body = child_body

    out_sft_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_sft_jsonl.open("w", encoding="utf-8") as fh:
        for r in out_records:
            fh.write(json.dumps(r) + "\n")

    return TrajectoryBuildStats(
        trajectories_read=n_read,
        sft_records_written=len(out_records),
        localized_patch_records=n_loc,
        profile_guided_records=n_prof,
        full_repair_records=n_full,
        blocked_eval_records=n_blocked,
        skipped_low_credit=n_skipped,
    )
