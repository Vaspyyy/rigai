"""Tests against the real local `rigc` binary and native execution sandbox."""

from __future__ import annotations

from pathlib import Path

from rigai.compiler import (
    compile_rig,
    default_rigc_bin,
    ensure_entry_wrapper,
    get_rigc_git_revision,
    inspect_map,
    run_sandboxed_binary,
    verify_map_scope,
)
from rigai.protocol import ScopeSpec

FIXTURE_CHUNK = Path(__file__).resolve().parents[1] / "fixtures" / "voxel" / "chunk.rig"


def test_rigc_compile_and_map_on_chunk_fixture(tmp_path: Path) -> None:
    rigc = default_rigc_bin()
    assert rigc.is_file(), f"Expected rigc binary at {rigc}"
    rev = get_rigc_git_revision(rigc)
    assert len(rev) == 40

    target = tmp_path / "chunk.rig"
    target.write_text(FIXTURE_CHUNK.read_text(encoding="utf-8"), encoding="utf-8")
    entry = ensure_entry_wrapper(tmp_path, target)
    out = tmp_path / "chunk_bin"

    comp = compile_rig(rigc, entry, out, stack_guard=True)
    assert comp.ok, comp.stderr_raw
    assert comp.timings is not None and "us" in comp.timings

    m = inspect_map(rigc, entry)
    scope = ScopeSpec(
        function_name="chunk_index",
        expected_params=("i64", "i64", "i64"),
        expected_ret="i64",
        expected_effects=("pure",),
    )
    assert verify_map_scope(m, scope) is None

    wrong_scope = ScopeSpec(
        function_name="chunk_index",
        expected_params=("i32", "i32", "i32"),
        expected_ret="i64",
        expected_effects=("pure",),
    )
    assert verify_map_scope(m, wrong_scope) is not None


def test_rigc_error_diagnostic_and_excerpt(tmp_path: Path) -> None:
    rigc = default_rigc_bin()
    bad = tmp_path / "bad.rig"
    bad.write_text(
        "fn main() -> i64 {\nentry:\n  %a: i64 = add.i64 %missing, 1:i64\n  ret %a\n}\n",
        encoding="utf-8",
    )
    comp = compile_rig(rigc, bad, tmp_path / "bad_bin")
    assert not comp.ok
    assert comp.diagnostic is not None
    assert comp.diagnostic["err"] == "undef_value"
    assert comp.diagnostic["line"] == 3
    assert comp.source_excerpt is not None
    assert ">    3 |" in comp.source_excerpt


def test_sandbox_terminates_infinite_loop(tmp_path: Path) -> None:
    rigc = default_rigc_bin()
    inf = tmp_path / "inf.rig"
    inf.write_text(
        "fn main() -> i64 {\nentry:\n  br spin\nspin:\n  br spin\n}\n",
        encoding="utf-8",
    )
    out = tmp_path / "inf_bin"
    comp = compile_rig(rigc, inf, out)
    assert comp.ok

    res = run_sandboxed_binary(out, tmp_path, timeout_s=0.3)
    assert not res.ok
    assert res.timed_out
