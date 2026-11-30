"""Tests for Rig source parsing and strict scoped function-body replacement."""

from __future__ import annotations

import pytest

from rigai.rig_source import (
    RigSourceError,
    extract_source_excerpt,
    make_unified_diff,
    parse_functions,
    replace_function_body,
    sha256_text,
)

SAMPLE_WITH_CLAUSES = """import "std/fmt.rig"

fn sum_to(%n: i64) -> i64
  effects [pure]
  require {
    %nn: bool = ge.i64 %n, 0:i64
    check %nn
  }
  ensure (%r) {
    %ok: bool = ge.i64 %r, 0:i64
    check %ok
  }
{
entry:
  ret 0:i64
}

fn neighbor(%a: i64) -> i64
  effects [pure]
{
entry:
  ret %a
}
"""


def test_parse_functions_handles_require_and_ensure_clauses() -> None:
    fns = parse_functions(SAMPLE_WITH_CLAUSES)
    assert set(fns.keys()) == {"sum_to", "neighbor"}
    f = fns["sum_to"]
    assert f.params == ("i64",)
    assert f.ret == "i64"
    assert f.effects == ("pure",)
    assert "require {" in f.header
    assert "ensure (%r) {" in f.header
    assert f.header.endswith("{")
    assert "entry:\n  ret 0:i64" in f.body


def test_replace_function_body_preserves_header_clauses_and_neighbors() -> None:
    new_body = "entry:\n  %one: i64 = add.i64 %n, 1:i64\n  ret %one"
    patched, norm = replace_function_body(SAMPLE_WITH_CLAUSES, "sum_to", new_body)
    assert norm == "\nentry:\n  %one: i64 = add.i64 %n, 1:i64\n  ret %one\n"

    orig_fns = parse_functions(SAMPLE_WITH_CLAUSES)
    new_fns = parse_functions(patched)
    assert new_fns["sum_to"].header == orig_fns["sum_to"].header
    assert new_fns["neighbor"].full_text == orig_fns["neighbor"].full_text
    assert sha256_text(patched) != sha256_text(SAMPLE_WITH_CLAUSES)

    diff = make_unified_diff(SAMPLE_WITH_CLAUSES, patched, "sum.rig")
    assert "-  ret 0:i64" in diff
    assert "+  %one: i64 = add.i64 %n, 1:i64" in diff


@pytest.mark.parametrize(
    "bad_body",
    [
        "",
        "   \n  ",
        "entry:\n  ret 0:i64\n}\nfn evil() -> i64 {\nentry:\n  ret 1:i64",
        "fn sum_to(%n: i64) -> i64 {\nentry:\n  ret %n\n}",
        "entry:\n  ; Rig has no comments\n  ret %n",
        "entry:\n  # also not a comment\n  ret %n",
        "  ret %n",  # missing block label
        "entry:",  # missing instruction
        "not_a_label\n  ret %n",
    ],
)
def test_replace_function_body_rejects_scope_and_syntax_violations(bad_body: str) -> None:
    with pytest.raises(RigSourceError):
        replace_function_body(SAMPLE_WITH_CLAUSES, "sum_to", bad_body)


def test_extract_source_excerpt_marks_target_line() -> None:
    excerpt = extract_source_excerpt("a\nb\nc\nd\ne\n", line=3, radius=1)
    assert "     2 | b" in excerpt
    assert ">    3 | c" in excerpt
    assert "     4 | d" in excerpt
