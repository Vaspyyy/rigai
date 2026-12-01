"""`rigc` compiler wrapper, `--map` verifier, and resource-bounded native sandbox."""

from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rigai.protocol import ScopeSpec
from rigai.rig_source import extract_source_excerpt, parse_functions

_PRLIMIT_BIN = shutil.which("prlimit")


class VerifierInfraError(RuntimeError):
    """Raised when compiler/harness infrastructure fails (distinct from candidate failure)."""


@dataclass(frozen=True)
class CompileResult:
    ok: bool
    elapsed_ms: float
    diagnostic: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    stderr_raw: str = ""
    source_excerpt: str | None = None


@dataclass(frozen=True)
class SandboxRunResult:
    ok: bool
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    elapsed_ms: float


def default_rigc_bin() -> Path:
    env = os.environ.get("RIGC_BIN")
    if env:
        return Path(env)
    return Path.home() / "Projekte" / "rigc" / "build" / "rigc"


def get_rigc_git_revision(rigc_bin: Path) -> str:
    """Resolve the git commit SHA of the rigc checkout containing `rigc_bin`."""
    repo_dir = rigc_bin.resolve().parent.parent
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except OSError as exc:
        raise VerifierInfraError(f"Failed to query git revision for {repo_dir}: {exc}") from exc
    if proc.returncode != 0:
        raise VerifierInfraError(
            f"Unable to read rigc git revision in {repo_dir}: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def revision_matches(pinned: str, actual: str) -> bool:
    if not pinned:
        return True
    p = pinned.strip().lower()
    a = actual.strip().lower()
    return a == p or a.startswith(p)


def ensure_entry_wrapper(sandbox_dir: Path, target_path: Path) -> Path:
    """Return an entrypoint `.rig` file with `fn main() -> i64` importing `target_path` if needed."""
    src = target_path.read_text(encoding="utf-8")
    fns = parse_functions(src)
    if "main" in fns:
        return target_path
    rel = target_path.name
    entry_path = sandbox_dir / "_harness_entry.rig"
    entry_path.write_text(
        f'import "{rel}"\n\nfn main() -> i64 {{\nentry:\n  ret 0:i64\n}}\n',
        encoding="utf-8",
    )
    return entry_path


def _parse_last_json_line(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def compile_rig(
    rigc_bin: Path,
    entry_path: Path,
    output_path: Path,
    *,
    stack_guard: bool = True,
    timeout_s: float = 10.0,
) -> CompileResult:
    if not rigc_bin.is_file():
        raise VerifierInfraError(f"rigc binary not found at {rigc_bin}")

    cmd = [str(rigc_bin)]
    if stack_guard:
        cmd.append("--stack-guard")
    cmd.extend(["--time", str(entry_path), "-o", str(output_path)])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VerifierInfraError(f"rigc timed out after {timeout_s}s") from exc
    except OSError as exc:
        raise VerifierInfraError(f"Failed to execute rigc: {exc}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    parsed = _parse_last_json_line(proc.stderr)
    if proc.returncode == 0:
        return CompileResult(
            ok=True,
            elapsed_ms=elapsed_ms,
            timings=parsed,
            stderr_raw=proc.stderr,
        )

    excerpt: str | None = None
    if parsed and isinstance(parsed.get("file"), str) and isinstance(parsed.get("line"), int):
        err_file = Path(parsed["file"])
        if err_file.is_file():
            excerpt = extract_source_excerpt(
                err_file.read_text(encoding="utf-8"), parsed["line"]
            )
    return CompileResult(
        ok=False,
        elapsed_ms=elapsed_ms,
        diagnostic=parsed,
        stderr_raw=proc.stderr,
        source_excerpt=excerpt,
    )


def inspect_map(rigc_bin: Path, entry_path: Path, *, timeout_s: float = 10.0) -> dict[str, Any]:
    if not rigc_bin.is_file():
        raise VerifierInfraError(f"rigc binary not found at {rigc_bin}")
    try:
        proc = subprocess.run(
            [str(rigc_bin), "--map", str(entry_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VerifierInfraError(f"rigc --map failed: {exc}") from exc
    if proc.returncode != 0:
        raise VerifierInfraError(f"rigc --map returned {proc.returncode}: {proc.stderr.strip()}")
    parsed = _parse_last_json_line(proc.stdout)
    if parsed is None or "fns" not in parsed:
        raise VerifierInfraError(f"Unexpected rigc --map output: {proc.stdout!r}")
    return parsed


def verify_map_scope(
    map_data: dict[str, Any],
    scope: ScopeSpec,
    baseline_fn_names: set[str] | None = None,
) -> str | None:
    """Verify compiled `--map` matches the required function interface and effects.

    Returns an error description string on mismatch, or None if valid.
    """
    fns_by_name = {f["name"]: f for f in map_data.get("fns", [])}
    if scope.is_kernel:
        # SPIR-V kernel fns are not listed in x86-64 `--map` fns; syntactic header
        # preservation is enforced by replace_function_body, and SPIR-V + cpu_dispatch
        # verify the kernel signature and semantics.
        if baseline_fn_names is not None and set(fns_by_name.keys()) != baseline_fn_names:
            return (
                f"Compiled function set changed: expected {sorted(baseline_fn_names)}, "
                f"got {sorted(fns_by_name.keys())}"
            )
        return None
    if scope.function_name not in fns_by_name:
        return f"Compiled --map missing target function '{scope.function_name}'"
    fn = fns_by_name[scope.function_name]
    actual_params = tuple(fn.get("params", []))
    actual_ret = fn.get("ret")
    actual_effects = tuple(fn.get("effects", []))
    if actual_params != scope.expected_params:
        return (
            f"Parameter mismatch for '{scope.function_name}': "
            f"expected {list(scope.expected_params)}, got {list(actual_params)}"
        )
    if actual_ret != scope.expected_ret:
        return (
            f"Return type mismatch for '{scope.function_name}': "
            f"expected {scope.expected_ret}, got {actual_ret}"
        )
    for eff in scope.expected_effects:
        if eff not in actual_effects:
            return (
                f"Missing required effect '{eff}' on '{scope.function_name}' "
                f"(declared: {list(actual_effects)})"
            )
    if baseline_fn_names is not None:
        actual_names = set(fns_by_name.keys())
        if actual_names != baseline_fn_names:
            return (
                f"Compiled function set changed: expected {sorted(baseline_fn_names)}, "
                f"got {sorted(actual_names)}"
            )
    return None


def _make_rlimit_preexec(
    cpu_seconds: int,
    mem_limit_bytes: int,
    fsize_limit_bytes: int,
    nofile_limit: int,
):
    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (mem_limit_bytes, mem_limit_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_limit_bytes, fsize_limit_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (nofile_limit, nofile_limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return _apply


def run_sandboxed_binary(
    binary_path: Path,
    sandbox_cwd: Path,
    *,
    timeout_s: float = 2.0,
    mem_limit_mb: int = 256,
    fsize_limit_mb: int = 4,
    nofile_limit: int = 16,
) -> SandboxRunResult:
    """Run a compiled native binary with strict resource and environment isolation.

    Uses Linux `prlimit` when available so subprocess launch uses fast, thread-safe
    `posix_spawn` (no `fork` + `preexec_fn` deadlock hazard under multithreaded pools).
    """
    cpu_s = max(1, int(timeout_s) + 1)
    mem_bytes = mem_limit_mb * 1024 * 1024
    fsize_bytes = fsize_limit_mb * 1024 * 1024
    if _PRLIMIT_BIN is not None:
        cmd = [
            _PRLIMIT_BIN,
            f"--cpu={cpu_s}",
            f"--as={mem_bytes}",
            f"--fsize={fsize_bytes}",
            f"--nofile={nofile_limit}",
            "--core=0",
            "--",
            str(binary_path),
        ]
        preexec = None
    else:
        cmd = [str(binary_path)]
        preexec = _make_rlimit_preexec(
            cpu_seconds=cpu_s,
            mem_limit_bytes=mem_bytes,
            fsize_limit_bytes=fsize_bytes,
            nofile_limit=nofile_limit,
        )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(sandbox_cwd),
            env={},
            capture_output=True,
            timeout=timeout_s,
            preexec_fn=preexec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxRunResult(
            ok=False,
            returncode=None,
            stdout=exc.stdout or b"",
            stderr=exc.stderr or b"",
            timed_out=True,
            elapsed_ms=elapsed_ms,
        )
    except OSError as exc:
        raise VerifierInfraError(f"Failed to launch sandboxed binary {binary_path}: {exc}") from exc

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SandboxRunResult(
        ok=proc.returncode == 0,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        timed_out=False,
        elapsed_ms=elapsed_ms,
    )
