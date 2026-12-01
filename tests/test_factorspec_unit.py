"""Unit test wrapper for Milestone D / Upgrade 3 C++20 RigSsaState & FactorSpec engine."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_factorspec_rig_ssa_state_self_test() -> None:
    bin_path = ROOT / "bin" / "rigai_factorspec_server"
    assert bin_path.is_file(), f"Expected compiled FactorSpec binary at {bin_path}"
    res = subprocess.run([str(bin_path), "--self-test"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"FactorSpec self-test failed:\n{res.stdout}\n{res.stderr}"
    assert "ALL 10 CHECKS PASSED" in res.stdout
