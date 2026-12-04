"""v7.3 Authentic Multi-Turn Trajectory Dataset Builder (Strict Eval Isolation).

Converts authentic Nano engineering lineages harvested on isolated train families
(plus optional verified train-only repair/optimization pairs) into:
1. Multi-turn Localized-Patch & Profile-Guided SFT JSONL (`messages` with Turn 1
   imperfect implementation + concise/progressive verifier feedback -> Turn 2
   surgical `rigpatch` or full repair, strictly verified to improve parity/speedup).
2. Multi-turn RLVR Trajectory Credit records (pre-annotated with discounted
   trajectory credit from `compute_trajectory_credit`).

3. Synthetic semantic repair pairs (`build_synthetic_semantic_repair_pairs`): realistic
   single/double-line bugs injected into verified TRAIN v7.1/v7.2 bodies, real Wave-2 `rigc`
   oracle diagnostics, verified minimal `rigpatch` and full-repair replies.
4. Profile-guided optimization SFT (`build_profile_guided_opt_sft_records`) from TRAIN v7.2
   optimization pairs with real `ir_profiler` counters, plus optional Stage-1 scalar replay.

STRICT ISOLATION: Refuses any `split == "val"`, `eval_contaminated_do_not_train == True`,
or `riginfer_*` function name; the new builders additionally require `split == "train"`,
`guard_curriculum_fn_name` and `eval_structure_similarity < 0.80` on every emitted body.
"""

from __future__ import annotations

import dataclasses
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from rigai.ir_profiler import detect_loops, format_concise_profile, parse_ir_blocks, profile_rig_body
from rigai.iterative_engineer import (
    BudgetCap,
    CandidateLineage,
    CandidateNode,
    OracleSummary,
    PerfSummary,
    build_progressive_feedback,
    choose_feedback_level,
)
from rigai.kernel_curriculum import guard_curriculum_fn_name
from rigai.kernel_curriculum_v71 import EVAL_SIMILARITY_LIMIT, eval_structure_similarity, resolve_rigc_bin
from rigai.rsi_ladder import _alpha_normalize_rig_body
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
    if str(rec.get("fn_name", "")).lower().startswith("riginfer_"):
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


# ===========================================================================
# v7.3 gap-closing builders (strictly train-split, eval-leak guarded)
#
# Targets the three gaps measured by the 4-arm ablation on v7.2-CRLVR:
#   (a) verbatim copy anchoring: repair turns copied the failing parent unchanged;
#   (b) zero-shot ```rigpatch``` apply rate of only 23-25%;
#   (c) Stage-1 regression (no simple scalar norm/gate/dot/q8 replay in v7.2).
# Prompts are rendered EXACTLY like `scripts/train_v73_multiturn_rlvr.py` renders turn 2+
# (`build_base_user_prompt(..., include_body=False)` + `build_progressive_feedback(...)`), so
# SFT, RLVR and inference all see the same state format.
# ===========================================================================

EvalFn = Callable[[dict[str, Any], str], tuple[OracleSummary, PerfSummary]]

# Train-split v7.1 families closest in *skill* (not in structure) to the Stage-1 scalar tasks that
# regressed (rmsnorm / relu2-gate / dot / q8): RMS & layer norms, online weighted sums, argmax /
# prefix scans, nibble dot products, q8/q4 GEMV rows and affine activation gates. Every replay row
# is still checked against the eval references with `eval_structure_similarity < 0.80`.
DEFAULT_STAGE1_REPLAY_FAMILIES: tuple[str, ...] = (
    "norm_rms_gain",
    "norm_layer_var",
    "norm_online_wsum",
    "scan_argsel",
    "scan_prefix",
    "quant_nib_dot",
    "mat_qpack_gemv",
    "meta_desc_affine",
)

BUG_KINDS: tuple[str, ...] = (
    "stride_swap",  # 4 <-> 8 byte stride / index scale
    "cmp_off_by_one",  # < vs <= (and > vs >=)
    "sar_shr_swap",  # arithmetic vs logical shift
    "drop_scale_mul",  # missing scale multiplication
    "wrong_init",  # wrong loop-carried initial value
    "drop_tail_guard",  # missing empty/tail guard
    "div_in_loop",  # multiply by reciprocal turned into a divide inside a loop
)


# ---------------------------------------------------------------------------
# Prompt rendering (byte-identical to scripts/ablate_v73_iterative.py; parity-tested)
# ---------------------------------------------------------------------------


def render_task_header(rec: dict[str, Any]) -> str:
    kw = "kernel fn" if rec.get("is_kernel") else "fn"
    params = ", ".join(f"{p[0]}: {p[1]}" for p in rec["params"])
    effs = rec.get("effects") or []
    eff_s = (" " + " ".join(effs)) if effs else ""
    hdr = f"{kw} {rec['fn_name']}({params}) -> {rec['ret']}{eff_s}"
    if rec.get("is_kernel"):
        wg = rec.get("workgroup")
        if wg:
            hdr += f"\n  workgroup [{wg[0]}, {wg[1]}, {wg[2]}]"
        sb = rec.get("shared_bytes")
        if sb:
            hdr += f"\n  shared [{sb}]"
    return hdr


def build_task_user_prompt(rec: dict[str, Any], current_body: str, *, include_body: bool = True) -> str:
    hdr = render_task_header(rec)
    imports = rec.get("imports") or []
    imp_prefix = "".join(f'import "{imp}"\n' for imp in imports)
    if imp_prefix:
        imp_prefix += "\n"
    param_types = [p[1] for p in rec["params"]]
    base = (
        f"Task: Replace ONLY the body of `{rec['fn_name']}`.\n"
        f"Required signature: params={param_types}, ret={rec['ret']}, effects={list(rec.get('effects') or ())}\n\n"
        f"Contract:\n{rec['contract']}\n\n"
        f"Target function header (immutable):\n{hdr}\n\n"
    )
    if include_body:
        cur_def = f"{imp_prefix}{hdr} {{\n{current_body.strip()}\n}}"
        base += f"Current function definition:\n{cur_def}\n\n"
    elif imp_prefix:
        base += f"Module imports:\n{imp_prefix}\n"
    base += f"Acceptance check ({rec['prob_id']}):\n{rec.get('acceptance_desc', '')}"
    return base


# ---------------------------------------------------------------------------
# Leak guard
# ---------------------------------------------------------------------------


def _similarity_header(rec: dict[str, Any]) -> str:
    """Single-line header for `rig_to_wire` (kernel workgroup/shared inline, like v7.2 specs)."""
    return " ".join(ln.strip() for ln in render_task_header(rec).splitlines())


def assert_train_task_leak_free(rec: dict[str, Any]) -> None:
    """HARD block (raises ValueError) anything that is not an explicit train-split, eval-safe task."""
    _assert_not_eval(rec)
    if str(rec.get("split", "")).lower() != "train":
        raise ValueError(f"EVAL LEAKAGE BLOCKED: task {rec.get('prob_id')} is not explicitly split=='train'")
    fn = str(rec.get("fn_name", ""))
    try:
        guard_curriculum_fn_name(fn)
    except ValueError as exc:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {exc}") from exc


def max_eval_similarity(rec: dict[str, Any], bodies: Iterable[str]) -> tuple[float, str]:
    """Highest opcode-sequence similarity of any of `bodies` to the eval references.

    Returns `(1.0, "<unparseable>")` when a body cannot be lowered, so callers that require
    `< EVAL_SIMILARITY_LIMIT` fail closed.
    """
    hdr = _similarity_header(rec)
    best, best_name = 0.0, ""
    for b in bodies:
        try:
            sim, name = eval_structure_similarity(b, hdr)
        except Exception:  # noqa: BLE001 - fail closed on anything the wire codec rejects
            return 1.0, "<unparseable>"
        if sim > best:
            best, best_name = sim, name
    return best, best_name


# ---------------------------------------------------------------------------
# Task sources (deterministic, in-repo generators; train split only)
# ---------------------------------------------------------------------------


def load_v7x_train_reference_tasks(
    *,
    include_v71: bool = True,
    include_v72_opt: bool = True,
    families: Sequence[str] | None = None,
    per_family: int | None = None,
    include_kernels: bool = False,
) -> list[dict[str, Any]]:
    """RLVR-bank-format records (+ `reference_body`) for the verified TRAIN split of v7.1 / v7.2.

    Regenerated from `generate_v71_specs` / `generate_v72_opt_pairs` (the same deterministic
    generators that produced the banks), so no data file from another checkout is needed.
    Val-split families are dropped here and re-checked by every builder.
    """
    from rigai.kernel_curriculum_v71 import generate_v71_specs
    from rigai.opt_pair_curriculum_v72 import generate_v72_opt_pairs

    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    def _take(rec: dict[str, Any]) -> None:
        if rec.get("split") != "train":
            return
        if families is not None and rec["family"] not in families:
            return
        if not include_kernels and rec.get("is_kernel"):
            return
        n = counts.get(rec["family"], 0)
        if per_family is not None and n >= per_family:
            return
        counts[rec["family"]] = n + 1
        out.append(rec)

    if include_v71:
        for spec in generate_v71_specs():
            if spec.split != "train":
                continue
            rec = spec.to_rlvr_record()
            rec["reference_body"] = spec.reference_body
            _take(rec)
    if include_v72_opt:
        for spec in generate_v72_opt_pairs():
            if spec.split != "train":
                continue
            _take(spec.to_rlvr_record())
    return out


def make_rigc_evaluator(
    rigc_bin: Path | None = None,
    *,
    spirv_val_bin: str | None = None,
    measure_perf: bool = False,
) -> EvalFn:
    """Real Wave-2 `rigc --stack-guard` compile + native per-case oracle (+ trace on failure).

    Wraps `scripts/ablate_v73_iterative.evaluate_task_candidate`, the exact verifier the v7.3
    trainer and ablation use, so the diagnostics in SFT prompts are the ones RL will show.
    """
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from ablate_v73_iterative import evaluate_task_candidate  # type: ignore[import-not-found]

    rb = resolve_rigc_bin(rigc_bin)
    if not Path(rb).is_file():
        raise FileNotFoundError(f"rigc not found: {rb}")
    budget = BudgetCap()

    def _ev(rec: dict[str, Any], body: str) -> tuple[OracleSummary, PerfSummary]:
        return evaluate_task_candidate(
            rec,
            body,
            rigc_bin=Path(rb),
            spirv_val_bin=spirv_val_bin,
            budget=budget,
            measure_perf_if_parity=measure_perf,
            bench_repeats=3,
        )

    return _ev


# ---------------------------------------------------------------------------
# Realistic single/double-line semantic bug injection (pure, deterministic per rng)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InjectedBug:
    kinds: tuple[str, ...]
    body: str
    changed_lines: tuple[int, ...]  # 1-based body lines
    notes: tuple[str, ...]


_CMP_SWAP = {"lt": "le", "le": "lt", "gt": "ge", "ge": "gt", "ult": "ule", "ule": "ult", "ugt": "uge", "uge": "ugt"}
_GUARD_NAME_RE = re.compile(r"(empty|tail|rem|small|zero|short|skip|guard|edge|none|nonpos)", re.I)
_INSTR_RE = re.compile(r"^(\s+)(%[\w.]+): (\S+) = (\S+) (.*)$")


def _loop_block_names(body: str) -> set[str]:
    try:
        blocks = parse_ir_blocks(body)
        names: set[str] = set()
        for lp in detect_loops(blocks):
            names.update(lp.blocks)
        return names
    except Exception:  # noqa: BLE001 - profiler is best-effort for mutation placement
        return set()


def _line_blocks(lines: Sequence[str]) -> list[str]:
    cur = "entry"
    out: list[str] = []
    for ln in lines:
        if ln and not ln[0].isspace() and ln.rstrip().endswith(":"):
            cur = ln.split("(", 1)[0].rstrip(":").strip()
        out.append(cur)
    return out


def _single_site_mutations(body: str) -> list[tuple[str, int, str, str]]:
    """All `(kind, line_idx0, new_line, note)` single-line mutations of `body`."""
    lines = body.strip("\n").splitlines()
    blocks = _line_blocks(lines)
    loop_blocks = _loop_block_names(body)
    br_cond_uses: set[str] = set()
    for ln in lines:
        m = re.match(r"^\s+br (%[\w.]+),", ln)
        if m:
            br_cond_uses.add(m.group(1))
    muts: list[tuple[str, int, str, str]] = []
    seen_init_br = False
    for i, ln in enumerate(lines):
        s = ln
        # stride_swap: byte strides / index scales 4 <-> 8, shift scales 2 <-> 3
        for pat, a, b in (
            (r"(ptradd\.ptr [^,]+, )(4|8)(:i64)", "4", "8"),
            (r"(mul\.i64 [^,]+, )(4|8)(:i64)", "4", "8"),
            (r"(shl\.i64 [^,]+, )(2|3)(:i64)", "2", "3"),
        ):
            m = re.search(pat, s)
            if m:
                new = m.group(2) == a and b or a
                muts.append(("stride_swap", i, s[: m.start(2)] + new + s[m.end(2) :], f"{m.group(2)}->{new}"))
        # cmp_off_by_one (integer compares only: float < vs <= almost never changes the oracle)
        m = re.search(r"= (lt|le|gt|ge|ult|ule|ugt|uge)\.(i64|i32) ", s)
        if m:
            op = _CMP_SWAP[m.group(1)]
            muts.append(("cmp_off_by_one", i, s[: m.start(1)] + op + s[m.end(1) :], f"{m.group(1)}->{op}"))
        # sar_shr_swap
        m = re.search(r"= (sar|shr)\.(i64|i32) ", s)
        if m:
            op = "shr" if m.group(1) == "sar" else "sar"
            muts.append(("sar_shr_swap", i, s[: m.start(1)] + op + s[m.end(1) :], f"{m.group(1)}->{op}"))
        im = _INSTR_RE.match(s)
        if im:
            ind, lhs, ty, opc, rest = im.groups()
            args = [a.strip() for a in rest.split(",")]
            # drop_scale_mul: x = a * s  ->  x = a + 0 ; fma(a, b, c) -> a + c
            if opc == "mul.f32" and ty == "f32" and len(args) == 2:
                muts.append(("drop_scale_mul", i, f"{ind}{lhs}: f32 = add.f32 {args[0]}, 0.0:f32", "drop *scale"))
            if opc == "fma.f32" and ty == "f32" and len(args) == 3:
                muts.append(("drop_scale_mul", i, f"{ind}{lhs}: f32 = add.f32 {args[0]}, {args[2]}", "fma->add"))
            # div_in_loop: multiply-by-reciprocal inside a loop becomes a divide
            if opc == "mul.f32" and ty == "f32" and len(args) == 2 and blocks[i] in loop_blocks:
                muts.append(("div_in_loop", i, f"{ind}{lhs}: f32 = div.f32 {args[0]}, {args[1]}", "mul->div in loop"))
            # drop_tail_guard: an empty/tail guard compare that feeds a branch becomes always-false
            if (
                ty == "bool"
                and lhs in br_cond_uses
                and re.match(r"(lt|le|eq|gt|ge|ult|ule|ugt|uge)\.(i64|i32)$", opc)
                and len(args) == 2
                and (_GUARD_NAME_RE.search(lhs) or args[1] in ("0:i64", "0:i32"))
            ):
                ity = opc.split(".", 1)[1]
                muts.append(("drop_tail_guard", i, f"{ind}{lhs}: bool = ne.{ity} {args[0]}, {args[0]}", "guard never taken"))
        # wrong_init: first typed-zero argument of the first branch that passes block args
        if not seen_init_br and re.match(r"^\s+br \w+\(", s):
            for pat, rep in ((r"\b0\.0:f32\b", "1.0:f32"), (r"(?<![\w.])0:i64\b", "1:i64")):
                m = re.search(pat, s)
                if m:
                    muts.append(("wrong_init", i, s[: m.start()] + rep + s[m.end() :], f"init {m.group(0)}->{rep}"))
                    seen_init_br = True
                    break
    return muts


def inject_semantic_bugs(
    body: str,
    *,
    rng: random.Random,
    kinds: Sequence[str] = BUG_KINDS,
    max_single: int = 12,
    max_double: int = 4,
) -> list[InjectedBug]:
    """Candidate buggy variants of a VERIFIED body: shuffled single-line bugs, then double-line ones.

    Every candidate differs from `body` on exactly the reported lines. Whether it is actually a
    bug (compiles, fails the oracle / aborts) is decided later by the real verifier.
    """
    lines = body.strip("\n").splitlines()
    singles = [m for m in _single_site_mutations(body) if m[0] in kinds]
    rng.shuffle(singles)
    # Prefer kind diversity: round-robin over kinds in shuffled order.
    by_kind: dict[str, list[tuple[str, int, str, str]]] = {}
    for m in singles:
        by_kind.setdefault(m[0], []).append(m)
    order: list[tuple[str, int, str, str]] = []
    while any(by_kind.values()):
        for k in list(by_kind):
            if by_kind[k]:
                order.append(by_kind[k].pop(0))
    out: list[InjectedBug] = []
    seen: set[str] = {body.strip("\n")}
    for kind, i, new, note in order[:max_single]:
        nl = list(lines)
        nl[i] = new
        nb = "\n".join(nl)
        if nb in seen:
            continue
        seen.add(nb)
        out.append(InjectedBug((kind,), nb, (i + 1,), (note,)))
    pairs: list[tuple[tuple[str, int, str, str], tuple[str, int, str, str]]] = []
    for a_i in range(len(order)):
        for b_i in range(a_i + 1, len(order)):
            a, b = order[a_i], order[b_i]
            if a[1] != b[1] and a[0] != b[0]:
                pairs.append((a, b))
    rng.shuffle(pairs)
    for a, b in pairs[:max_double]:
        nl = list(lines)
        nl[a[1]] = a[2]
        nl[b[1]] = b[2]
        nb = "\n".join(nl)
        if nb in seen:
            continue
        seen.add(nb)
        first, second = sorted((a, b), key=lambda m: m[1])
        out.append(InjectedBug((first[0], second[0]), nb, (first[1] + 1, second[1] + 1), (first[3], second[3])))
    return out


# ---------------------------------------------------------------------------
# Builder 1: synthetic semantic repair pairs with REAL rigc diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepairPairBuildStats:
    tasks_seen: int
    tasks_used: int
    skipped_ref_failed: int
    blocked_eval_similarity: int
    candidates_evaluated: int
    candidates_not_a_bug: int  # passed the oracle anyway, or alpha-equivalent
    candidates_compile_fail: int
    verified_bugs: int
    double_line_bugs: int
    records_written: int
    rigpatch_records: int
    full_repair_records: int
    patch_rejected: int
    duplicate_level_skipped: int
    by_feedback_level: dict[str, int]
    by_bug_kind: dict[str, int]
    by_oracle_reason: dict[str, int]


def _node_at_level(node: CandidateNode, level: str) -> CandidateNode:
    """Depth-1 node whose `choose_feedback_level` yields `level` (L1 = progress, L2 = no progress)."""
    if level == "L1_concise":
        v = dataclasses.replace(node, measurable_progress=True, stagnant_streak=0)
    elif level == "L2_slice_trace":
        v = dataclasses.replace(node, measurable_progress=False, stagnant_streak=1)
    else:
        raise ValueError(f"unsupported feedback level for synthetic repair: {level}")
    got = choose_feedback_level(v)
    if got != level:
        raise AssertionError(f"feedback level drift: wanted {level}, got {got}")
    return v


def _verified_patch_reply(
    parent: str, child: str, fn_params: Sequence[tuple[str, str]], max_ratio: float
) -> str | None:
    hunks = extract_minimal_patch_hunks(parent, child)
    if not hunks:
        return None
    reply = f"```rigpatch\n{hunks}\n```"
    chk = apply_localized_patch(parent, reply, fn_params=fn_params)
    n_lines = max(1, len(parent.strip("\n").splitlines()))
    if (
        not chk.ok
        or chk.edit_mode != "localized_patch"
        or chk.patched_body != child.strip("\n")
        or chk.alpha_equivalent
        or chk.lines_changed / n_lines > max_ratio
    ):
        return None
    return reply


def build_synthetic_semantic_repair_pairs(
    tasks: Sequence[dict[str, Any]],
    out_jsonl: Path,
    *,
    evaluate_fn: EvalFn,
    seed: int = 20261204,
    bugs_per_task: int = 2,
    max_attempts_per_task: int = 10,
    double_bug_fraction: float = 0.3,
    feedback_levels: Sequence[str] = ("L1_concise", "L2_slice_trace"),
    styles: Sequence[str] = ("rigpatch", "full"),
    max_patch_lines_ratio: float = 0.5,
    similarity_limit: float = EVAL_SIMILARITY_LIMIT,
    min_speedup_x: float = BudgetCap().min_speedup_x,
    max_workers: int = 4,
) -> RepairPairBuildStats:
    """Inject realistic semantic bugs into verified TRAIN bodies; emit verified repair SFT turns.

    For each train task: the reference must pass the real oracle; candidate bugs from
    `inject_semantic_bugs` are run through `evaluate_fn` (Wave-2 `rigc` + native oracle) and kept
    only if they COMPILE but FAIL (numeric mismatch, SIGABRT guard-byte trap, timeout...). Each
    kept bug yields, per feedback level (`L1_concise` / `L2_slice_trace`) and per style, a turn
    in the trainer's exact turn-2 format whose assistant reply is either a verified minimal
    ```rigpatch``` (applies cleanly and reproduces the reference) or the full reference body.
    Every reply strictly changes the code (never a verbatim copy of the failing parent).
    """
    for st in styles:
        if st not in ("rigpatch", "full"):
            raise ValueError(f"unknown style {st!r}")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    n_used = n_ref_fail = n_sim = n_eval = n_notbug = n_cfail = n_bugs = n_double = 0
    n_patch = n_full = n_patch_rej = n_dup_level = 0
    by_level: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    by_reason: dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for rec in tasks:
            assert_train_task_leak_free(rec)
            ref = (rec.get("reference_body") or "").strip("\n")
            if not ref.startswith("entry:"):
                n_ref_fail += 1
                continue
            sim, _ = max_eval_similarity(rec, [ref])
            if sim >= similarity_limit:
                n_sim += 1
                continue
            fn_params = tuple((p[0], p[1]) for p in rec["params"])
            stub = (rec.get("stub_body") or rec.get("baseline_body") or "entry:\n  ret").strip("\n")
            f_ref = pool.submit(evaluate_fn, rec, ref)
            f_stub = pool.submit(evaluate_fn, rec, stub)
            ref_o, _ = f_ref.result()
            if not ref_o.oracle_ok:
                n_ref_fail += 1
                continue
            stub_o, _ = f_stub.result()

            cands = inject_semantic_bugs(ref, rng=random.Random(rng.getrandbits(64)))
            singles = [c for c in cands if len(c.kinds) == 1]
            doubles = [c for c in cands if len(c.kinds) == 2]
            n_double_want = int(round(bugs_per_task * double_bug_fraction))
            ordered = doubles[:n_double_want] + singles + doubles[n_double_want:]
            ordered = ordered[:max_attempts_per_task]
            ref_alpha = _alpha_normalize_rig_body(ref, fn_params)
            kept: list[tuple[InjectedBug, OracleSummary]] = []
            # Evaluate in small waves (one per worker) and stop as soon as enough real bugs exist.
            wave = max(1, max_workers, bugs_per_task)
            for w0 in range(0, len(ordered), wave):
                if len(kept) >= bugs_per_task:
                    break
                chunk = ordered[w0 : w0 + wave]
                futs = [pool.submit(evaluate_fn, rec, c.body) for c in chunk]
                for cand, fut in zip(chunk, futs):
                    o, _ = fut.result()
                    n_eval += 1
                    if not o.compile_ok:
                        n_cfail += 1
                        continue
                    if o.oracle_ok or _alpha_normalize_rig_body(cand.body, fn_params) == ref_alpha:
                        n_notbug += 1
                        continue
                    if max_eval_similarity(rec, [cand.body])[0] >= similarity_limit:
                        n_sim += 1
                        continue
                    if len(kept) < bugs_per_task:
                        kept.append((cand, o))
            if not kept:
                continue
            n_used += 1

            for cand, bug_o in kept:
                n_bugs += 1
                if len(cand.kinds) == 2:
                    n_double += 1
                for k in cand.kinds:
                    by_kind[k] = by_kind.get(k, 0) + 1
                by_reason[bug_o.reason] = by_reason.get(bug_o.reason, 0) + 1
                lin = CandidateLineage(
                    task_id=rec["prob_id"],
                    fn_name=rec["fn_name"],
                    fn_params=fn_params,
                    baseline_body=stub,
                    baseline_oracle=stub_o,
                    split="train",
                    family=str(rec.get("family", "unknown")),
                )
                node = lin.add_candidate("c0", cand.body, bug_o, edit_mode="full_rewrite")
                for style in styles:
                    if style == "rigpatch":
                        reply = _verified_patch_reply(cand.body, ref, fn_params, max_patch_lines_ratio)
                        if reply is None:
                            n_patch_rej += 1
                            continue
                    else:
                        reply = f"```rig\n{ref}\n```"
                    emitted_diag_bodies: set[str] = set()
                    for level in feedback_levels:
                        nv = _node_at_level(node, level)
                        lvl, diag = build_progressive_feedback(
                            nv,
                            parent=lin.root,
                            min_speedup_x=min_speedup_x,
                            is_gpu=bool(rec.get("is_kernel")),
                            localized_patch=(style == "rigpatch"),
                            profile_guided=True,
                        )
                        # Drop a level whose feedback adds nothing over an already emitted one
                        # (e.g. L2 when no trace / slice exists): it would only duplicate a row.
                        diag_body = diag.split("\n\n", 1)[1] if "\n\n" in diag else diag
                        if diag_body in emitted_diag_bodies:
                            n_dup_level += 1
                            continue
                        emitted_diag_bodies.add(diag_body)
                        user = build_task_user_prompt(rec, cand.body, include_body=False) + "\n\n" + diag
                        if style == "rigpatch":
                            n_patch += 1
                        else:
                            n_full += 1
                        by_level[lvl] = by_level.get(lvl, 0) + 1
                        records.append(
                            {
                                "curriculum": "v7.3-synthetic-semantic-repair",
                                "task_id": rec["prob_id"],
                                "family": rec.get("family", "unknown"),
                                "fn_name": rec["fn_name"],
                                "split": "train",
                                "source_curriculum": rec.get("curriculum", ""),
                                "edit_style": "localized_patch" if style == "rigpatch" else "full_repair",
                                "feedback_level": lvl,
                                "bug_kinds": list(cand.kinds),
                                "bug_lines": list(cand.changed_lines),
                                "oracle_reason": bug_o.reason,
                                "repair_changes_code": True,
                                "repair_oracle_ok": True,
                                "eval_similarity_max": round(
                                    max(sim, max_eval_similarity(rec, [cand.body])[0]), 4
                                ),
                                "messages": [
                                    {"role": "system", "content": SYSTEM_PROMPT_V3_COMPACT},
                                    {"role": "user", "content": user},
                                    {"role": "assistant", "content": reply},
                                ],
                            }
                        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return RepairPairBuildStats(
        tasks_seen=len(tasks),
        tasks_used=n_used,
        skipped_ref_failed=n_ref_fail,
        blocked_eval_similarity=n_sim,
        candidates_evaluated=n_eval,
        candidates_not_a_bug=n_notbug,
        candidates_compile_fail=n_cfail,
        verified_bugs=n_bugs,
        double_line_bugs=n_double,
        records_written=len(records),
        rigpatch_records=n_patch,
        full_repair_records=n_full,
        patch_rejected=n_patch_rej,
        duplicate_level_skipped=n_dup_level,
        by_feedback_level=by_level,
        by_bug_kind=by_kind,
        by_oracle_reason=by_reason,
    )


# ---------------------------------------------------------------------------
# Builder 2: profile-guided optimization SFT (+ Stage-1 scalar replay)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptSFTBuildStats:
    opt_tasks_seen: int
    opt_tasks_used: int
    opt_families: tuple[str, ...]
    skipped_parity_failed: int
    blocked_eval_similarity: int
    rigpatch_records: int
    rig_records: int
    patch_rejected: int
    replay_records: int
    replay_families: dict[str, int]
    records_written: int


def build_profile_guided_opt_sft_records(
    opt_tasks: Sequence[dict[str, Any]],
    out_jsonl: Path,
    *,
    styles: Sequence[str] = ("rigpatch", "rig"),
    max_per_family: int | None = None,
    evaluate_fn: EvalFn | None = None,
    replay_tasks: Sequence[dict[str, Any]] = (),
    replay_families: Sequence[str] = DEFAULT_STAGE1_REPLAY_FAMILIES,
    replay_per_family: int = 0,
    max_patch_lines_ratio: float = 0.9,
    similarity_limit: float = EVAL_SIMILARITY_LIMIT,
    check_baseline_similarity: bool = True,
    min_speedup_x: float = BudgetCap().min_speedup_x,
    seed: int = 20261204,
) -> OptSFTBuildStats:
    """Turn TRAIN v7.2 optimization pairs into profile-guided optimization turns (+ replay rows).

    The prompt is the trainer's exact optimization-turn state for the parity-passing baseline:
    `build_progressive_feedback` on the baseline node, which embeds the real
    `ir_profiler.format_concise_profile` counters (inner-loop op/load/store/SIMD counts,
    hoistable loop-invariant lines, expensive ops in loops, missing vectorization). Styles:
    `"rig"` (full fast body) and `"rigpatch"` (verified minimal patch baseline -> fast).

    `replay_per_family > 0` mixes single-turn fresh-implementation rows from train-split simple
    scalar families (`replay_families`, default norm / gate / scan / dot / q8) so Stage-1 skills
    keep being rehearsed. With `evaluate_fn`, baseline and reference parity (and every replay
    reference) are re-verified with real rigc; otherwise the generators' own verification is used.

    `check_baseline_similarity=True` (default, fail closed) also requires the slow BASELINE shown
    in the prompt to stay below `similarity_limit`: the scalar baselines of `opt_avx2_dot_vec8`
    (0.93 vs `riginfer_vec_dot_f32`) and `opt_avx2_axpby_vec8` (0.91 vs
    `riginfer_relu2_gate_f32`) are near-copies of Stage-1 eval references, so those two families
    are excluded unless the caller explicitly opts out (the v7.2 generator only checked the fast
    reference body).
    """
    for st in styles:
        if st not in ("rigpatch", "rig"):
            raise ValueError(f"unknown style {st!r}")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    fam_counts: dict[str, int] = {}
    used_fams: set[str] = set()
    n_used = n_parity = n_sim = n_patch = n_rig = n_rej = 0

    for rec in opt_tasks:
        assert_train_task_leak_free(rec)
        if not rec.get("is_optimization_pair"):
            raise ValueError(f"{rec.get('prob_id')}: not an optimization pair")
        fam = str(rec.get("family", "unknown"))
        if max_per_family is not None and fam_counts.get(fam, 0) >= max_per_family:
            continue
        base = (rec.get("baseline_body") or "").strip("\n")
        fast = (rec.get("reference_body") or "").strip("\n")
        if not base.startswith("entry:") or not fast.startswith("entry:"):
            n_parity += 1
            continue
        sim, _ = max_eval_similarity(rec, [base, fast] if check_baseline_similarity else [fast])
        if sim >= similarity_limit:
            n_sim += 1
            continue
        fn_params = tuple((p[0], p[1]) for p in rec["params"])
        if evaluate_fn is not None:
            base_o, _ = evaluate_fn(rec, base)
            fast_o, _ = evaluate_fn(rec, fast)
            if not (base_o.oracle_ok and fast_o.oracle_ok):
                n_parity += 1
                continue
        else:
            n_cases = len((rec.get("oracle_payload") or {}).get("cases") or ())
            base_o = OracleSummary(compile_ok=True, oracle_ok=True, cases_passed=n_cases, cases_total=n_cases)
        lin = CandidateLineage(
            task_id=rec["prob_id"],
            fn_name=rec["fn_name"],
            fn_params=fn_params,
            baseline_body=base,
            baseline_oracle=base_o,
            baseline_perf=PerfSummary(measured=True, speedup_x=1.0, reason="baseline"),
            split="train",
            family=fam,
        )
        root = lin.root
        if root.ir_profile is None:
            n_parity += 1
            continue
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        used_fams.add(fam)
        n_used += 1
        for style in styles:
            if style == "rigpatch":
                reply = _verified_patch_reply(base, fast, fn_params, max_patch_lines_ratio)
                if reply is None:
                    n_rej += 1
                    continue
            else:
                reply = f"```rig\n{fast}\n```"
            lvl, diag = build_progressive_feedback(
                root,
                parent=None,
                min_speedup_x=min_speedup_x,
                is_gpu=bool(rec.get("is_kernel")),
                localized_patch=(style == "rigpatch"),
                profile_guided=True,
            )
            user = build_task_user_prompt(rec, base, include_body=False) + "\n\n" + diag
            if style == "rigpatch":
                n_patch += 1
            else:
                n_rig += 1
            prof = root.ir_profile
            records.append(
                {
                    "curriculum": "v7.3-profile-guided-opt",
                    "task_id": rec["prob_id"],
                    "family": fam,
                    "fn_name": rec["fn_name"],
                    "split": "train",
                    "edit_style": "localized_patch" if style == "rigpatch" else "full_rewrite",
                    "feedback_level": lvl,
                    "is_profile_guided_opt": True,
                    "profile_counters": {
                        "loop_count": prof.loop_count,
                        "inner_loop_instrs": prof.inner_loop_instrs,
                        "loop_loads": prof.loop_loads,
                        "loop_stores": prof.loop_stores,
                        "loop_simd_ops": prof.loop_simd_ops,
                        "loop_expensive_ops": prof.loop_expensive_ops,
                        "loop_invariant_lines": list(prof.loop_invariant_lines),
                    },
                    "eval_similarity_max": round(sim, 4),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_V3_COMPACT},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": reply},
                    ],
                }
            )

    # Stage-1 scalar replay: single-turn fresh implementations from train-split simple families.
    replay_counts: dict[str, int] = {}
    if replay_per_family > 0:
        pool_by_fam: dict[str, list[dict[str, Any]]] = {}
        for rec in replay_tasks:
            if rec.get("family") not in replay_families or rec.get("is_kernel") or rec.get("is_optimization_pair"):
                continue
            assert_train_task_leak_free(rec)
            pool_by_fam.setdefault(rec["family"], []).append(rec)
        for fam in replay_families:
            cands = list(pool_by_fam.get(fam, ()))
            rng.shuffle(cands)
            for rec in cands:
                if replay_counts.get(fam, 0) >= replay_per_family:
                    break
                ref = (rec.get("reference_body") or "").strip("\n")
                if not ref.startswith("entry:"):
                    continue
                sim, _ = max_eval_similarity(rec, [ref])
                if sim >= similarity_limit:
                    n_sim += 1
                    continue
                if evaluate_fn is not None and not evaluate_fn(rec, ref)[0].oracle_ok:
                    continue
                stub = (rec.get("stub_body") or "entry:\n  ret").strip("\n")
                replay_counts[fam] = replay_counts.get(fam, 0) + 1
                records.append(
                    {
                        "curriculum": "v7.3-stage1-replay",
                        "task_id": rec["prob_id"],
                        "family": fam,
                        "fn_name": rec["fn_name"],
                        "split": "train",
                        "edit_style": "fresh",
                        "eval_similarity_max": round(sim, 4),
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT_V3_COMPACT},
                            {"role": "user", "content": build_task_user_prompt(rec, stub)},
                            {"role": "assistant", "content": f"```rig\n{ref}\n```"},
                        ],
                    }
                )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return OptSFTBuildStats(
        opt_tasks_seen=len(opt_tasks),
        opt_tasks_used=n_used,
        opt_families=tuple(sorted(used_fams)),
        skipped_parity_failed=n_parity,
        blocked_eval_similarity=n_sim,
        rigpatch_records=n_patch,
        rig_records=n_rig,
        patch_rejected=n_rej,
        replay_records=sum(replay_counts.values()),
        replay_families=replay_counts,
        records_written=len(records),
    )


# ---------------------------------------------------------------------------
# Builder 3: authentic Nano failure -> verified reference repair pairs (train only)
# ---------------------------------------------------------------------------

# Families whose slow baselines are near-copies of Stage-1 eval references (see
# `build_profile_guided_opt_sft_records`): never used as authentic-failure repair targets.
AUTHENTIC_FAILURE_BLOCKED_FAMILIES: frozenset[str] = frozenset({"opt_avx2_dot_vec8", "opt_avx2_axpby_vec8"})


def _all_val_families() -> frozenset[str]:
    """Every validation family of the v7.1 kernel bank and the v7.2 optimization-pair bank."""
    from rigai.kernel_curriculum_v71 import VAL_FAMILIES
    from rigai.opt_pair_curriculum_v72 import generate_v72_opt_pairs

    return frozenset(VAL_FAMILIES) | frozenset(s.family for s in generate_v72_opt_pairs() if s.split == "val")


def assert_authentic_failure_leak_free(row: dict[str, Any], val_families: frozenset[str]) -> None:
    """HARD block a failure row (or its task) that is not a plain train-split, eval-safe record."""
    assert_train_task_leak_free(row)
    fam = str(row.get("family", ""))
    fn = str(row.get("fn_name", ""))
    if fam in val_families:
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {row.get('prob_id')} belongs to val family {fam}")
    if fam in AUTHENTIC_FAILURE_BLOCKED_FAMILIES or any(fn.startswith(b) for b in AUTHENTIC_FAILURE_BLOCKED_FAMILIES):
        raise ValueError(f"EVAL LEAKAGE BLOCKED: {row.get('prob_id')} ({fam}) is a near-copy of a Stage-1 eval reference")


@dataclass(frozen=True)
class AuthenticFailurePairStats:
    failures_read: int
    failures_used: int
    missing_task: int
    duplicate_failure: int
    skipped_ref_failed: int
    skipped_not_failing: int  # the stored body now compiles AND passes (stale row)
    skipped_compile_fail: int
    skipped_alpha_equivalent: int
    blocked_eval_similarity: int
    records_written: int
    rigpatch_records: int
    full_repair_records: int
    patch_rejected: int
    duplicate_level_skipped: int
    by_oracle_reason: dict[str, int]
    by_feedback_level: dict[str, int]


def build_authentic_failure_to_ref_sft(
    failures_jsonl: Path,
    tasks: Sequence[dict[str, Any]],
    out_jsonl: Path,
    *,
    evaluate_fn: EvalFn,
    feedback_levels: Sequence[str] = ("L1_concise", "L2_slice_trace"),
    styles: Sequence[str] = ("rigpatch", "full"),
    max_patch_lines_ratio: float = 0.65,
    similarity_limit: float = EVAL_SIMILARITY_LIMIT,
    min_speedup_x: float = BudgetCap().min_speedup_x,
    max_workers: int = 2,
    val_families: frozenset[str] | None = None,
) -> AuthenticFailurePairStats:
    """Pair every REAL Nano compiling-but-failing train body with its verified `reference_body`.

    Each failure row (`prob_id`, `failed_body`, `split`, `family`, `fn_name`, `source`) is matched to
    its train reference task. The failing body is re-run through `evaluate_fn` (real `rigc
    --stack-guard` + native oracle + `capture_buffer_oracle_trace`), so the prompt carries the
    authentic, current diagnostic (incl. Wave-3 `stack_smash` / `segfault` JSON). The reply is the
    full verified reference (`full_repair`) and, when the minimal patch touches at most
    `max_patch_lines_ratio` of the lines, a lossless verified ```rigpatch```.

    HARD refuses (raises `ValueError`) any row or task with `split != "train"`, a val family,
    a `riginfer_*` / sealed eval name, or the `opt_avx2_{dot,axpby}_vec8` families. Alpha-equivalent
    no-op pairs (failure == reference up to renaming) are rejected.
    """
    for st in styles:
        if st not in ("rigpatch", "full"):
            raise ValueError(f"unknown style {st!r}")
    vfams = val_families if val_families is not None else _all_val_families()
    rows = [json.loads(ln) for ln in Path(failures_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Refuse the whole build before any evaluation if a single row or task is not train-safe.
    for row in rows:
        assert_authentic_failure_leak_free(row, vfams)
    by_id: dict[str, dict[str, Any]] = {}
    for rec in tasks:
        assert_authentic_failure_leak_free(rec, vfams)
        by_id[str(rec["prob_id"])] = rec

    records: list[dict[str, Any]] = []
    n_used = n_missing = n_dup = n_ref_fail = n_not_fail = n_cfail = n_alpha = n_sim = 0
    n_patch = n_full = n_patch_rej = n_dup_level = 0
    by_reason: dict[str, int] = {}
    by_level: dict[str, int] = {}
    ref_ok_cache: dict[str, OracleSummary] = {}
    stub_cache: dict[str, OracleSummary] = {}
    seen_alpha: set[tuple[str, str]] = set()

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for row in rows:
            rec = by_id.get(str(row.get("prob_id")))
            if rec is None:
                n_missing += 1
                continue
            if rec.get("fn_name") != row.get("fn_name") or rec.get("family") != row.get("family"):
                raise ValueError(f"failure row {row.get('prob_id')} does not match its task's fn_name/family")
            fn_params = tuple((p[0], p[1]) for p in rec["params"])
            ref = (rec.get("reference_body") or "").strip("\n")
            failed = str(row.get("failed_body") or "").strip("\n")
            if not ref.startswith("entry:"):
                n_ref_fail += 1
                continue
            f_alpha = _alpha_normalize_rig_body(failed, fn_params)
            if f_alpha == _alpha_normalize_rig_body(ref, fn_params):
                n_alpha += 1
                continue
            key = (str(rec["prob_id"]), f_alpha)
            if key in seen_alpha:
                n_dup += 1
                continue
            seen_alpha.add(key)
            sim, _ = max_eval_similarity(rec, [ref, failed])
            if sim >= similarity_limit:
                n_sim += 1
                continue

            pid = str(rec["prob_id"])
            stub = (rec.get("stub_body") or rec.get("baseline_body") or "entry:\n  ret").strip("\n")
            f_fail = pool.submit(evaluate_fn, rec, failed)
            if pid not in ref_ok_cache:
                f_ref, f_stub = pool.submit(evaluate_fn, rec, ref), pool.submit(evaluate_fn, rec, stub)
                ref_ok_cache[pid], stub_cache[pid] = f_ref.result()[0], f_stub.result()[0]
            bug_o, _ = f_fail.result()
            if not ref_ok_cache[pid].oracle_ok:
                n_ref_fail += 1
                continue
            if not bug_o.compile_ok:
                n_cfail += 1
                continue
            if bug_o.oracle_ok:
                n_not_fail += 1
                continue
            n_used += 1
            by_reason[bug_o.reason] = by_reason.get(bug_o.reason, 0) + 1
            lin = CandidateLineage(
                task_id=pid,
                fn_name=rec["fn_name"],
                fn_params=fn_params,
                baseline_body=stub,
                baseline_oracle=stub_cache[pid],
                split="train",
                family=str(rec.get("family", "unknown")),
            )
            node = lin.add_candidate("c0", failed, bug_o, edit_mode="full_rewrite")
            for style in styles:
                if style == "rigpatch":
                    reply = _verified_patch_reply(failed, ref, fn_params, max_patch_lines_ratio)
                    if reply is None:
                        n_patch_rej += 1
                        continue
                else:
                    reply = f"```rig\n{ref}\n```"
                emitted: set[str] = set()
                for level in feedback_levels:
                    nv = _node_at_level(node, level)
                    lvl, diag = build_progressive_feedback(
                        nv,
                        parent=lin.root,
                        min_speedup_x=min_speedup_x,
                        is_gpu=bool(rec.get("is_kernel")),
                        localized_patch=(style == "rigpatch"),
                        profile_guided=True,
                    )
                    diag_body = diag.split("\n\n", 1)[1] if "\n\n" in diag else diag
                    if diag_body in emitted:
                        n_dup_level += 1
                        continue
                    emitted.add(diag_body)
                    if style == "rigpatch":
                        n_patch += 1
                    else:
                        n_full += 1
                    by_level[lvl] = by_level.get(lvl, 0) + 1
                    records.append(
                        {
                            "curriculum": "v7.3-authentic-failure-repair",
                            "task_id": pid,
                            "family": rec.get("family", "unknown"),
                            "fn_name": rec["fn_name"],
                            "split": "train",
                            "failure_source": row.get("source", ""),
                            "source_curriculum": rec.get("curriculum", ""),
                            "edit_style": "localized_patch" if style == "rigpatch" else "full_repair",
                            "feedback_level": lvl,
                            "oracle_reason": bug_o.reason,
                            "repair_changes_code": True,
                            "repair_oracle_ok": True,
                            "eval_similarity_max": round(sim, 4),
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT_V3_COMPACT},
                                {
                                    "role": "user",
                                    "content": build_task_user_prompt(rec, failed, include_body=False) + "\n\n" + diag,
                                },
                                {"role": "assistant", "content": reply},
                            ],
                        }
                    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return AuthenticFailurePairStats(
        failures_read=len(rows),
        failures_used=n_used,
        missing_task=n_missing,
        duplicate_failure=n_dup,
        skipped_ref_failed=n_ref_fail,
        skipped_not_failing=n_not_fail,
        skipped_compile_fail=n_cfail,
        skipped_alpha_equivalent=n_alpha,
        blocked_eval_similarity=n_sim,
        records_written=len(records),
        rigpatch_records=n_patch,
        full_repair_records=n_full,
        patch_rejected=n_patch_rej,
        duplicate_level_skipped=n_dup_level,
        by_oracle_reason=by_reason,
        by_feedback_level=by_level,
    )
