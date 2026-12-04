"""Deterministic compiler backward-slice & prefix-preserving repair feedback compaction.

Runs in <0.1 ms on CPU (Ryzen 7 5800X):
- Computes a 1-2 hop SSA def-use backward slice around a failing Rig line
  (including the enclosing basic-block header & block parameters).
- Compacts raw `rigc` JSON diagnostics or failing oracle counterexamples into a
  concise structured tail block while keeping the latest failed Rig body intact
  so the model can perform surgical 1-line fixes AND `ngram-simple` retains high
  copy-token speculation hits on unchanged SSA lines.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rigai.protocol import RepairFeedback
from rigai.rig_source import RigSourceError, parse_functions

_VAL_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")
_DEF_RE = re.compile(r"^\s*(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*[^=]+=(.*)$")
_BLOCK_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?\s*:$")


def file_line_to_body_line(
    patched_source: str,
    fn_name: str,
    file_line_1based: int | None,
) -> int | None:
    """Map a 1-based file line number from `rigc` JSON to a 1-based line inside the target body."""
    if file_line_1based is None or file_line_1based < 1:
        return None
    # Prefer exact brace-balanced parsing so `require { ... }` / `ensure { ... }` clauses
    # before the function body `{ ... }` never shift body line coordinates.
    try:
        fns = parse_functions(patched_source)
        fn = fns.get(fn_name)
        if fn is not None:
            brace_line_0based = patched_source[: fn.body_open].count("\n")
            body_start_1based = brace_line_0based + 2
            rel = file_line_1based - body_start_1based + 1
            return rel if rel >= 1 else None
    except RigSourceError:
        pass
    lines = patched_source.splitlines()
    fn_pat = re.compile(rf"^\s*(?:kernel\s+)?fn\s+{re.escape(fn_name)}\s*\(")
    header_idx: int | None = None
    for idx, ln in enumerate(lines):
        if fn_pat.match(ln):
            header_idx = idx
            break
    if header_idx is None:
        return None
    brace_idx: int | None = None
    for idx in range(header_idx, len(lines)):
        if "{" in lines[idx]:
            brace_idx = idx
            break
    if brace_idx is None:
        return None
    body_start_1based = brace_idx + 2
    rel = file_line_1based - body_start_1based + 1
    return rel if rel >= 1 else None


def extract_ssa_backward_slice(
    body: str,
    failing_line_1based: int | None,
    *,
    hops: int = 2,
    max_lines: int = 10,
) -> str | None:
    """Extract enclosing block header + up to `hops` upstream SSA def-use lines feeding `failing_line_1based`."""
    if not body or failing_line_1based is None:
        return None
    lines = body.strip("\n").splitlines()
    if not lines:
        return None
    if failing_line_1based < 1 or failing_line_1based > len(lines):
        return None

    target_idx = failing_line_1based - 1

    # Pass 1: record enclosing block header per line & def line for every %val
    def_line: dict[str, int] = {}
    block_of_line: dict[int, int] = {}
    cur_block_idx: int | None = None
    rhs_uses: dict[int, list[str]] = {}

    for idx, raw in enumerate(lines):
        bm = _BLOCK_RE.match(raw)
        if bm:
            cur_block_idx = idx
            block_of_line[idx] = idx
            params_str = bm.group(2) or ""
            for v in _VAL_RE.findall(params_str):
                if v not in def_line:
                    def_line[v] = idx
            rhs_uses[idx] = []
            continue
        if cur_block_idx is not None:
            block_of_line[idx] = cur_block_idx
        dm = _DEF_RE.match(raw)
        if dm:
            lhs = dm.group(1)
            rhs = dm.group(2)
            # Keep first definition for backward slice (or overwrite if redefined later before target)
            if lhs not in def_line or idx < target_idx:
                def_line[lhs] = idx
            rhs_uses[idx] = _VAL_RE.findall(rhs)
        else:
            rhs_uses[idx] = _VAL_RE.findall(raw)

    selected: set[int] = {target_idx}
    if target_idx in block_of_line:
        selected.add(block_of_line[target_idx])

    # If failing line itself is a redefined %val, also include the prior definition!
    dm_tgt = _DEF_RE.match(lines[target_idx])
    if dm_tgt:
        lhs_tgt = dm_tgt.group(1)
        for prev_i in range(target_idx):
            dm_p = _DEF_RE.match(lines[prev_i])
            if dm_p and dm_p.group(1) == lhs_tgt:
                selected.add(prev_i)
                break
            bm_p = _BLOCK_RE.match(lines[prev_i])
            if bm_p and lhs_tgt in _VAL_RE.findall(bm_p.group(2) or ""):
                selected.add(prev_i)
                break

    # BFS backward over def-use edges for `hops` hops
    frontier: set[int] = {target_idx}
    for _ in range(max(0, hops)):
        next_frontier: set[int] = set()
        for li in frontier:
            for v in rhs_uses.get(li, ()):
                d_idx = def_line.get(v)
                if d_idx is not None and d_idx <= li and d_idx not in selected:
                    selected.add(d_idx)
                    next_frontier.add(d_idx)
                    if d_idx in block_of_line:
                        selected.add(block_of_line[d_idx])
        frontier = next_frontier
        if not frontier or len(selected) >= max_lines:
            break

    ordered = sorted(selected)
    if len(ordered) > max_lines:
        # Always preserve target line + its enclosing block + closest upstream lines
        must_keep = {target_idx}
        if target_idx in block_of_line:
            must_keep.add(block_of_line[target_idx])
        others = [i for i in ordered if i not in must_keep]
        ordered = sorted(must_keep | set(others[-(max_lines - len(must_keep)) :]))

    out_lines: list[str] = []
    for idx in ordered:
        marker = "  <-- ERROR" if idx == target_idx else ""
        out_lines.append(f"L{idx + 1}: {lines[idx]}{marker}")
    return "\n".join(out_lines)


def _compact_val(val: Any, max_len: int = 120) -> str:
    s = json.dumps(val, separators=(",", ":")) if not isinstance(val, str) else val
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def format_compact_repair_tail(
    fb: RepairFeedback,
    *,
    wire_mode: bool = False,
    target_header: str = "",
    formal_mode: bool = False,
) -> str:
    """Format a compact, high-signal repair tail strictly appended AFTER Attempt-1's prompt prefix."""
    fence_tag = "rigwire" if wire_mode else "rig"

    def _render_failed_body() -> str | None:
        if not fb.failed_body:
            return None
        if wire_mode:
            import textwrap
            wire_body = fb.failed_body.strip("\n")
            if target_header and ("entry:" in wire_body or " = " in wire_body):
                try:
                    from rigai.rig_wire import rig_to_wire
                    wire_body = rig_to_wire(textwrap.dedent(wire_body), target_header)
                except Exception:
                    pass
            return wire_body
        return fb.failed_body.strip("\n")

    if formal_mode:
        lines: list[str] = []
        if fb.kind == "compile_error" and fb.diagnostic:
            d = fb.diagnostic
            parts = [f"@fail compile_error err={d.get('err', 'compile_error')}"]
            if d.get("line") is not None:
                parts.append(f"line={d['line']}")
                if d.get("col") is not None:
                    parts.append(f"col={d['col']}")
            if d.get("expected") is not None:
                parts.append(f"exp={_compact_val(d['expected'], 96)}")
            if d.get("got") is not None:
                parts.append(f"got={_compact_val(d['got'], 96)}")
            if d.get("got_type"):
                parts.append(f"got_type={d['got_type']}")
            if d.get("msg") or d.get("detail"):
                parts.append(f"msg={_compact_val(d.get('msg') or d.get('detail'), 140)}")
            lines.append(" ".join(parts))
            if d.get("hint"):
                lines.append(f"@hint {_compact_val(d['hint'], 220)}")
        else:
            lines.append(f"@fail {fb.kind} {_compact_val(fb.summary, 180)}")

        if fb.error_slice:
            lines.append("@slice\n" + fb.error_slice)
        elif fb.source_excerpt and not fb.failed_body:
            lines.append("@excerpt\n" + fb.source_excerpt)

        if fb.failing_input is not None:
            lines.append(
                f"@ce in={_compact_val(fb.failing_input)} "
                f"exp={_compact_val(fb.expected)} got={_compact_val(fb.actual)}"
            )

        if fb.runtime_trace:
            lines.append("@trace\n" + fb.runtime_trace)

        rendered_body = _render_failed_body()
        if rendered_body is not None:
            lines.append(f"@prev\n```{fence_tag}\n{rendered_body}\n```")

        lines.append(f"@fix ```{fence_tag}")
        return "\n" + "\n".join(lines)

    lines = []
    if fb.kind == "compile_error" and fb.diagnostic:
        d = fb.diagnostic
        err = d.get("err", "compile_error")
        line = d.get("line")
        col = d.get("col")
        msg = d.get("msg") or d.get("detail") or ""
        exp = d.get("expected")
        got = d.get("got")
        got_type = d.get("got_type")
        hint = d.get("hint")
        loc = f"line={line}" + (f" col={col}" if col is not None else "") if line is not None else ""
        hdr = f"Previous attempt failed (compile_error): err={err}"
        if loc:
            hdr += f" {loc}"
        if exp is not None:
            hdr += f" | expected={_compact_val(exp, 96)}"
        if got is not None:
            got_s = _compact_val(got, 96)
            if got_type:
                got_s += f" (got_type={got_type})"
            hdr += f" | got={got_s}"
        elif got_type:
            hdr += f" | got_type={got_type}"
        if msg:
            hdr += f" | {msg}"
        lines.append(hdr)
        if hint:
            lines.append(f"Hint: {_compact_val(hint, 220)}")
    else:
        lines.append(f"Previous attempt failed ({fb.kind}): {fb.summary}")

    if fb.error_slice:
        lines.append("SSA error slice:\n" + fb.error_slice)
    elif fb.source_excerpt and not fb.failed_body:
        lines.append("Source excerpt:\n" + fb.source_excerpt)

    if fb.failing_input is not None:
        lines.append(
            f"Failing case: input={_compact_val(fb.failing_input)} | "
            f"expected={_compact_val(fb.expected)} | actual={_compact_val(fb.actual)}"
        )

    if fb.runtime_trace:
        lines.append(fb.runtime_trace)

    rendered_body = _render_failed_body()
    if rendered_body is not None:
        lines.append(f"Previous attempt body:\n```{fence_tag}\n{rendered_body}\n```")

    lines.append(f"Fix the error above and return ONLY the corrected replacement body in a ```{fence_tag} block.")
    return "\n" + "\n".join(lines)
