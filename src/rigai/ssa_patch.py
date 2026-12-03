"""Localized Rig SSA Patch Protocol & Safe Patch Applier (Toolforge/SSA integration).

Enables surgical edits on existing Rig function bodies instead of full regeneration:
- Supports multi-hunk `rigpatch` blocks (`@@ REPLACE ... @@ WITH ... @@ END`,
  `@@ INSERT_AFTER ... @@ WITH ... @@ END`, `@@ DELETE ... @@ END`, and
  line-anchored `@@ L<start>[-L<end>] ... @@ END`).
- Enforces unambiguous context matching (with indentation-tolerant fallback that
  preserves parent indentation) and rejects empty or no-op cosmetic alpha-renames.
- Deterministically extracts minimal `rigpatch` hunks from any verified
  `(parent_body, repaired_body)` pair for authentic v7.3 localized-repair training.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Sequence

from rigai.rsi_ladder import _alpha_normalize_rig_body

_RIGPATCH_FENCE_RE = re.compile(r"```(?:rigpatch|patch)\s*\n(.*?)\n```", re.DOTALL)
_RIG_FENCE_RE = re.compile(r"```(?:rig)?\s*\n(.*?)\n```", re.DOTALL)
_LINE_RANGE_HDR_RE = re.compile(r"^@@\s*L(\d+)(?:\s*-\s*L?(\d+))?\s*$")


@dataclass(frozen=True)
class PatchHunk:
    kind: str  # "replace" | "insert_after" | "delete" | "line_range"
    target: tuple[str, ...] = ()
    replacement: tuple[str, ...] = ()
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True)
class PatchApplyResult:
    ok: bool
    edit_mode: str  # "localized_patch" | "full_rewrite" | "invalid"
    patched_body: str | None
    hunks_applied: int
    lines_changed: int
    lines_preserved: int
    unified_diff: str
    alpha_equivalent: bool
    error: str | None = None
    raw_patch: str = ""


def format_numbered_rig_body(body: str) -> str:
    """Render a Rig function body with 1-based `L#` line prefixes for surgical patching."""
    lines = body.strip("\n").splitlines()
    width = max(2, len(str(len(lines))))
    return "\n".join(f"L{i:>{width}d}: {ln}" for i, ln in enumerate(lines, 1))


def _strip_line_prefix(line: str) -> str:
    """Strip accidental `L12: ` prefixes if a model copies numbered lines into a hunk."""
    return re.sub(r"^\s*L\d+:\s?", "", line)


def parse_rigpatch_hunks(text: str) -> tuple[list[PatchHunk], str | None]:
    """Parse `@@ REPLACE` / `@@ INSERT_AFTER` / `@@ DELETE` / `@@ L#[-L#]` hunks."""
    lines = text.strip("\n").splitlines()
    hunks: list[PatchHunk] = []
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s == "@@ REPLACE":
            i += 1
            tgt: list[str] = []
            while i < n and lines[i].strip() not in ("@@ WITH", "@@ END"):
                tgt.append(_strip_line_prefix(lines[i]))
                i += 1
            if i >= n or lines[i].strip() != "@@ WITH":
                return [], "Malformed @@ REPLACE hunk: missing @@ WITH"
            i += 1
            rep: list[str] = []
            while i < n and lines[i].strip() != "@@ END":
                rep.append(_strip_line_prefix(lines[i]))
                i += 1
            if i >= n or lines[i].strip() != "@@ END":
                return [], "Malformed @@ REPLACE hunk: missing @@ END"
            i += 1
            if not tgt:
                return [], "Empty @@ REPLACE target block"
            hunks.append(PatchHunk("replace", target=tuple(tgt), replacement=tuple(rep)))
            continue

        if s == "@@ INSERT_AFTER":
            i += 1
            tgt = []
            while i < n and lines[i].strip() not in ("@@ WITH", "@@ END"):
                tgt.append(_strip_line_prefix(lines[i]))
                i += 1
            if i >= n or lines[i].strip() != "@@ WITH":
                return [], "Malformed @@ INSERT_AFTER hunk: missing @@ WITH"
            i += 1
            rep = []
            while i < n and lines[i].strip() != "@@ END":
                rep.append(_strip_line_prefix(lines[i]))
                i += 1
            if i >= n or lines[i].strip() != "@@ END":
                return [], "Malformed @@ INSERT_AFTER hunk: missing @@ END"
            i += 1
            if not tgt:
                return [], "Empty @@ INSERT_AFTER anchor block"
            hunks.append(PatchHunk("insert_after", target=tuple(tgt), replacement=tuple(rep)))
            continue

        if s == "@@ DELETE":
            i += 1
            tgt = []
            while i < n and lines[i].strip() != "@@ END":
                tgt.append(_strip_line_prefix(lines[i]))
                i += 1
            if i >= n or lines[i].strip() != "@@ END":
                return [], "Malformed @@ DELETE hunk: missing @@ END"
            i += 1
            if not tgt:
                return [], "Empty @@ DELETE target block"
            hunks.append(PatchHunk("delete", target=tuple(tgt), replacement=()))
            continue

        lm = _LINE_RANGE_HDR_RE.match(s)
        if lm:
            s_ln = int(lm.group(1))
            e_ln = int(lm.group(2)) if lm.group(2) else s_ln
            if s_ln < 1 or e_ln < s_ln:
                return [], f"Invalid line range L{s_ln}-L{e_ln}"
            i += 1
            rep = []
            while i < n and lines[i].strip() != "@@ END":
                rep.append(_strip_line_prefix(lines[i]))
                i += 1
            if i >= n or lines[i].strip() != "@@ END":
                return [], f"Malformed @@ L{s_ln}-L{e_ln} hunk: missing @@ END"
            i += 1
            hunks.append(PatchHunk("line_range", replacement=tuple(rep), start_line=s_ln, end_line=e_ln))
            continue

        return [], f"Unexpected directive or text outside hunk: {s[:80]}"

    if not hunks:
        return [], "No patch hunks found"
    return hunks, None


def _find_subseq_matches(haystack: list[str], needle: Sequence[str], *, strip_ws: bool = False) -> list[int]:
    m = len(needle)
    if m == 0 or m > len(haystack):
        return []
    if strip_ws:
        h_cmp = [x.strip() for x in haystack]
        n_cmp = [x.strip() for x in needle]
    else:
        h_cmp = haystack
        n_cmp = list(needle)
    hits: list[int] = []
    for idx in range(0, len(haystack) - m + 1):
        if h_cmp[idx : idx + m] == n_cmp:
            hits.append(idx)
    return hits


def _reindent_like(template_lines: Sequence[str], new_lines: Sequence[str]) -> list[str]:
    if not template_lines:
        return list(new_lines)
    # Infer baseline indentation from first non-label template line
    indent = ""
    for ln in template_lines:
        s = ln.lstrip(" ")
        if s and not s.endswith(":"):
            indent = ln[: len(ln) - len(s)]
            break
    if not indent:
        return list(new_lines)
    out: list[str] = []
    for ln in new_lines:
        s = ln.strip()
        if not s:
            out.append("")
        elif s.endswith(":") or ln.startswith(indent):
            out.append(ln)
        else:
            out.append(indent + s)
    return out


def _compute_diff_stats(before: str, after: str) -> tuple[int, int, str]:
    b_lines = before.strip("\n").splitlines()
    a_lines = after.strip("\n").splitlines()
    diff_lines = list(
        difflib.unified_diff(
            b_lines,
            a_lines,
            fromfile="parent.rig",
            tofile="candidate.rig",
            lineterm="",
            n=2,
        )
    )
    sm = difflib.SequenceMatcher(a=b_lines, b=a_lines)
    preserved = sum(block.size for block in sm.get_matching_blocks())
    changed = max(len(b_lines), len(a_lines)) - preserved
    return changed, preserved, "\n".join(diff_lines)


def apply_localized_patch(
    parent_body: str,
    raw_output: str,
    *,
    fn_params: Sequence[tuple[str, str]] = (),
    allow_full_rewrite_fallback: bool = True,
) -> PatchApplyResult:
    """Apply a localized `rigpatch` edit to `parent_body` (or cleanly detect full-body fallback)."""
    text = (raw_output or "").strip()
    if not text:
        return PatchApplyResult(False, "invalid", None, 0, 0, 0, "", False, "Empty model output")

    patch_src: str | None = None
    pm = _RIGPATCH_FENCE_RE.search(text)
    if pm:
        patch_src = pm.group(1)
    elif "@@ REPLACE" in text or "@@ INSERT_AFTER" in text or "@@ DELETE" in text or re.search(
        r"^@@\s*L\d+", text, re.M
    ):
        # Allow unfenced patch if model omitted ```rigpatch wrapper
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        patch_src = "\n".join(lines)

    if patch_src is not None:
        hunks, perr = parse_rigpatch_hunks(patch_src)
        if perr is not None:
            return PatchApplyResult(
                False, "invalid", None, 0, 0, 0, "", False, perr, raw_patch=patch_src
            )

        cur_lines = parent_body.strip("\n").splitlines()
        # Apply line_range hunks from bottom to top if multiple line_range hunks exist
        if all(h.kind == "line_range" for h in hunks):
            ordered = sorted(hunks, key=lambda h: -(h.start_line or 0))
            # Check non-overlap
            spans = sorted((h.start_line or 0, h.end_line or 0) for h in hunks)
            for idx in range(len(spans) - 1):
                if spans[idx][1] >= spans[idx + 1][0]:
                    return PatchApplyResult(
                        False,
                        "invalid",
                        None,
                        0,
                        0,
                        0,
                        "",
                        False,
                        f"Overlapping line-range hunks L{spans[idx][0]}-L{spans[idx][1]} and L{spans[idx + 1][0]}-L{spans[idx + 1][1]}",
                        raw_patch=patch_src,
                    )
        else:
            ordered = hunks

        applied = 0
        for h in ordered:
            if h.kind == "line_range":
                assert h.start_line is not None and h.end_line is not None
                if h.end_line > len(cur_lines):
                    return PatchApplyResult(
                        False,
                        "invalid",
                        None,
                        applied,
                        0,
                        0,
                        "",
                        False,
                        f"Line range L{h.start_line}-L{h.end_line} exceeds parent body length ({len(cur_lines)} lines)",
                        raw_patch=patch_src,
                    )
                old_slice = cur_lines[h.start_line - 1 : h.end_line]
                rep_lines = _reindent_like(old_slice, h.replacement)
                cur_lines = cur_lines[: h.start_line - 1] + rep_lines + cur_lines[h.end_line :]
                applied += 1
                continue

            hits = _find_subseq_matches(cur_lines, h.target, strip_ws=False)
            used_fuzzy_ws = False
            if not hits:
                hits = _find_subseq_matches(cur_lines, h.target, strip_ws=True)
                used_fuzzy_ws = True
            if not hits:
                return PatchApplyResult(
                    False,
                    "invalid",
                    None,
                    applied,
                    0,
                    0,
                    "",
                    False,
                    f"Patch hunk target not found in parent body: {h.target[0].strip()[:80]}",
                    raw_patch=patch_src,
                )
            if len(hits) > 1:
                return PatchApplyResult(
                    False,
                    "invalid",
                    None,
                    applied,
                    0,
                    0,
                    "",
                    False,
                    f"Ambiguous patch hunk target matched {len(hits)} locations; include 1 surrounding line for uniqueness",
                    raw_patch=patch_src,
                )
            pos = hits[0]
            m = len(h.target)
            old_slice = cur_lines[pos : pos + m]
            if h.kind == "replace":
                rep_lines = _reindent_like(old_slice, h.replacement) if used_fuzzy_ws else list(h.replacement)
                cur_lines = cur_lines[:pos] + rep_lines + cur_lines[pos + m :]
            elif h.kind == "insert_after":
                rep_lines = _reindent_like(old_slice, h.replacement) if used_fuzzy_ws else list(h.replacement)
                cur_lines = cur_lines[: pos + m] + rep_lines + cur_lines[pos + m :]
            elif h.kind == "delete":
                cur_lines = cur_lines[:pos] + cur_lines[pos + m :]
            applied += 1

        patched = "\n".join(cur_lines).strip("\n")
        changed, preserved, udiff = _compute_diff_stats(parent_body, patched)
        alpha_eq = _alpha_normalize_rig_body(patched, fn_params) == _alpha_normalize_rig_body(
            parent_body, fn_params
        )
        return PatchApplyResult(
            ok=True,
            edit_mode="localized_patch",
            patched_body=patched,
            hunks_applied=applied,
            lines_changed=changed,
            lines_preserved=preserved,
            unified_diff=udiff,
            alpha_equivalent=alpha_eq,
            raw_patch=patch_src,
        )

    if not allow_full_rewrite_fallback:
        return PatchApplyResult(
            False, "invalid", None, 0, 0, 0, "", False, "Expected a ```rigpatch localized edit block"
        )

    # Full-body fallback (```rig ... ``` or raw entry: body)
    rm = _RIG_FENCE_RE.search(text)
    full_body = rm.group(1).strip("\n") if rm else text
    if not full_body.lstrip().startswith("entry:"):
        return PatchApplyResult(
            False, "invalid", None, 0, 0, 0, "", False, "Output is neither a valid rigpatch nor an `entry:` Rig body"
        )
    changed, preserved, udiff = _compute_diff_stats(parent_body, full_body)
    alpha_eq = _alpha_normalize_rig_body(full_body, fn_params) == _alpha_normalize_rig_body(
        parent_body, fn_params
    )
    return PatchApplyResult(
        ok=True,
        edit_mode="full_rewrite",
        patched_body=full_body,
        hunks_applied=0,
        lines_changed=changed,
        lines_preserved=preserved,
        unified_diff=udiff,
        alpha_equivalent=alpha_eq,
    )


def extract_minimal_patch_hunks(before_body: str, after_body: str) -> str:
    """Deterministically generate a minimal, uniquely-anchored `rigpatch` converting before -> after."""
    b_lines = before_body.strip("\n").splitlines()
    a_lines = after_body.strip("\n").splitlines()
    sm = difflib.SequenceMatcher(a=b_lines, b=a_lines)
    blocks: list[str] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        # Expand context minimally until target slice occurs uniquely in b_lines
        lo, hi = i1, i2
        rep_lo, rep_hi = j1, j2
        if tag == "insert":
            # Anchor on preceding line (or following line if insert at line 0)
            if lo > 0:
                lo -= 1
                rep_lo -= 1
            elif hi < len(b_lines):
                hi += 1
                rep_hi += 1
        while lo > 0 or hi < len(b_lines):
            tgt = b_lines[lo:hi]
            if tgt and len(_find_subseq_matches(b_lines, tgt)) == 1:
                break
            if lo > 0:
                lo -= 1
                rep_lo -= 1
            if hi < len(b_lines):
                hi += 1
                rep_hi += 1
        tgt = b_lines[lo:hi]
        rep = a_lines[rep_lo:rep_hi]
        blocks.append(
            "@@ REPLACE\n" + "\n".join(tgt) + "\n@@ WITH\n" + "\n".join(rep) + "\n@@ END"
        )

    return "\n".join(blocks)


LOCALIZED_PATCH_INSTRUCTIONS = (
    "Prefer a surgical localized patch over rewriting the whole function.\n"
    "Return ONLY a ```rigpatch block using one or more hunks:\n"
    "```rigpatch\n"
    "@@ REPLACE\n"
    "<exact lines from current implementation>\n"
    "@@ WITH\n"
    "<replacement lines>\n"
    "@@ END\n"
    "```\n"
    "Preserve all working lines outside the bug or bottleneck."
)
