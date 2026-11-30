"""Strict Rig source parsing, hashing, and scoped function-body patching.

Follows rigc's canonical layout (CLAUDE.md):
- Top-level items (`import`, `const`, `soa`, `data`, `fn`, `kernel fn`) start at column 0.
- Function clauses (`effects`, `require { ... }`, `ensure (...) { ... }`) appear
  before the final `{ ... }` function body.
- There is no comment syntax in Rig.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass

TOP_LEVEL_PREFIXES = ("fn ", "kernel fn ", "soa ", "import ", "const ", "data ")

_FN_SIG_RE = re.compile(
    r"^(?P<kernel>kernel\s+)?fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"\((?P<params>[^)]*)\)\s*->\s*(?P<ret>[A-Za-z0-9_]+)",
    re.MULTILINE,
)
_EFFECTS_RE = re.compile(r"\beffects\s*\[(?P<effects>[^\]]*)\]")
_PARAM_RE = re.compile(r"%[A-Za-z0-9_]+:\s*([A-Za-z0-9_]+)")
_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?(?:\s+@[a-z]+\([^)]*\)|\s+align\(\d+\))*:\s*$")


class RigSourceError(ValueError):
    """Raised when a Rig source file or candidate body violates layout/scope rules."""


@dataclass(frozen=True)
class RigFunctionItem:
    name: str
    is_kernel: bool
    params: tuple[str, ...]
    ret: str
    effects: tuple[str, ...]
    start: int  # byte/char offset of `fn` or `kernel fn`
    end: int  # exclusive offset right after closing `}` of body
    body_open: int  # offset of `{` opening the body
    body_close: int  # offset of `}` closing the body
    source: str

    @property
    def header(self) -> str:
        """Exact text from `fn` through the opening `{` of the body."""
        return self.source[self.start : self.body_open + 1]

    @property
    def body(self) -> str:
        """Exact text inside `{ ... }` of the body."""
        return self.source[self.body_open + 1 : self.body_close]

    @property
    def full_text(self) -> str:
        return self.source[self.start : self.end]

    @property
    def signature_summary(self) -> str:
        prefix = "kernel fn" if self.is_kernel else "fn"
        params = ", ".join(self.params)
        eff = f" effects [{', '.join(self.effects)}]" if self.effects else ""
        return f"{prefix} {self.name}({params}) -> {self.ret}{eff}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_depth0_brace_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Find top-level `{ ... }` spans inside [start, end), ignoring string literals."""
    spans: list[tuple[int, int]] = []
    depth = 0
    open_idx = -1
    in_str = False
    i = start
    while i < end:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < end:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                if depth == 0:
                    open_idx = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    raise RigSourceError(f"Unmatched '}}' at offset {i}")
                if depth == 0:
                    spans.append((open_idx, i))
                    open_idx = -1
        i += 1
    if in_str:
        raise RigSourceError("Unterminated string literal")
    if depth != 0:
        raise RigSourceError("Unclosed '{' in function definition")
    return spans


def parse_functions(source: str) -> dict[str, RigFunctionItem]:
    """Parse all top-level `fn` and `kernel fn` items from canonical Rig source."""
    lines = source.splitlines(keepends=True)
    line_offsets: list[int] = []
    pos = 0
    for ln in lines:
        line_offsets.append(pos)
        pos += len(ln)

    item_starts: list[int] = []
    for idx, ln in enumerate(lines):
        if any(ln.startswith(pref) for pref in TOP_LEVEL_PREFIXES):
            item_starts.append(idx)

    functions: dict[str, RigFunctionItem] = {}
    for k, line_idx in enumerate(item_starts):
        ln = lines[line_idx]
        if not (ln.startswith("fn ") or ln.startswith("kernel fn ")):
            continue
        start_off = line_offsets[line_idx]
        next_line_idx = item_starts[k + 1] if k + 1 < len(item_starts) else len(lines)
        region_end = line_offsets[next_line_idx] if next_line_idx < len(lines) else len(source)

        spans = _find_depth0_brace_spans(source, start_off, region_end)
        if not spans:
            raise RigSourceError(f"Function starting at line {line_idx + 1} has no body")
        body_open, body_close = spans[-1]

        header_region = source[start_off:body_open]
        sig_m = _FN_SIG_RE.match(header_region)
        if not sig_m:
            raise RigSourceError(f"Malformed function header at line {line_idx + 1}")

        name = sig_m.group("name")
        is_kernel = bool(sig_m.group("kernel"))
        params = tuple(_PARAM_RE.findall(sig_m.group("params")))
        ret = sig_m.group("ret")

        eff_m = _EFFECTS_RE.search(header_region)
        effects: tuple[str, ...] = ()
        if eff_m:
            effects = tuple(e.strip() for e in eff_m.group("effects").split(",") if e.strip())

        functions[name] = RigFunctionItem(
            name=name,
            is_kernel=is_kernel,
            params=params,
            ret=ret,
            effects=effects,
            start=start_off,
            end=body_close + 1,
            body_open=body_open,
            body_close=body_close,
            source=source,
        )
    return functions


def validate_candidate_body(body: str) -> str:
    """Validate and normalize a candidate function body (contents inside `{ ... }`).

    Rejects attempts to inject braces, top-level declarations, comments, or
    non-canonical lines outside block labels and indented instructions.
    """
    raw = body.strip("\r\n")
    if not raw.strip():
        raise RigSourceError("Candidate body is empty")

    # Check for braces outside string literals (Rig bodies contain no `{` or `}`).
    in_str = False
    i = 0
    while i < len(raw):
        ch = raw[i]
        if in_str:
            if ch == "\\" and i + 1 < len(raw):
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in ("{", "}"):
                raise RigSourceError(
                    f"Candidate body contains forbidden brace '{ch}' (must contain body instructions only, not function header/braces)"
                )
        i += 1
    if in_str:
        raise RigSourceError("Candidate body has unterminated string literal")

    normalized_lines: list[str] = []
    has_label = False
    has_inst = False
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.rstrip()
        if not stripped:
            continue
        if any(stripped.startswith(pref) for pref in TOP_LEVEL_PREFIXES):
            raise RigSourceError(
                f"Scope violation: candidate body line {line_no} contains top-level declaration '{stripped[:32]}'"
            )
        if stripped.lstrip().startswith((";", "#", "//")):
            raise RigSourceError(
                f"Invalid Rig syntax at body line {line_no}: Rig has no comment syntax"
            )
        if not line[0].isspace():
            if not _LABEL_RE.match(stripped):
                raise RigSourceError(
                    f"Invalid column-0 line {line_no} in body: '{stripped}' (expected block label ending with ':')"
                )
            has_label = True
            normalized_lines.append(stripped)
        else:
            has_inst = True
            normalized_lines.append(stripped)

    if not has_label:
        raise RigSourceError("Candidate body must start with a block label (e.g. 'entry:')")
    if not has_inst:
        raise RigSourceError("Candidate body must contain at least one instruction/terminator")

    return "\n" + "\n".join(normalized_lines) + "\n"


def replace_function_body(source: str, function_name: str, candidate_body: str) -> tuple[str, str]:
    """Replace ONLY the `{ ... }` body of `function_name`, preserving everything else verbatim.

    Returns `(patched_source, normalized_body)`.
    """
    fns = parse_functions(source)
    if function_name not in fns:
        raise RigSourceError(f"Target function '{function_name}' not found in source")
    target = fns[function_name]
    normalized_body = validate_candidate_body(candidate_body)
    patched = source[: target.body_open + 1] + normalized_body + source[target.body_close :]

    # Re-parse patched source and assert no other functions were added, removed, or had headers altered.
    patched_fns = parse_functions(patched)
    if set(patched_fns.keys()) != set(fns.keys()):
        raise RigSourceError("Scope violation: set of functions changed after patching")
    for name, orig_fn in fns.items():
        new_fn = patched_fns[name]
        if name == function_name:
            if new_fn.header != orig_fn.header:
                raise RigSourceError("Scope violation: target function header changed")
        else:
            if new_fn.full_text != orig_fn.full_text:
                raise RigSourceError(f"Scope violation: non-target function '{name}' changed")

    return patched, normalized_body


def make_unified_diff(original: str, patched: str, filename: str) -> str:
    lines = difflib.unified_diff(
        original.splitlines(keepends=True),
        patched.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(lines)


def extract_source_excerpt(source: str, line: int, radius: int = 3) -> str:
    lines = source.splitlines()
    if not lines or line <= 0:
        return ""
    lo = max(1, line - radius)
    hi = min(len(lines), line + radius)
    out: list[str] = []
    for ln_no in range(lo, hi + 1):
        marker = ">" if ln_no == line else " "
        out.append(f"{marker} {ln_no:4d} | {lines[ln_no - 1]}")
    return "\n".join(out)
