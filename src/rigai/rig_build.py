"""RigBuild (content-addressed incremental DAG) + RigVault + Rig-native Toolforge bridge.

"Ninja for AI engineering":
- `ToolforgeBridge`: shells out cleanly to bare `glint`, `seek`, `crux`, `recap` (installed
  natively with `.rig` support via Toolforge) for deterministic repo/symbol/diagnostic queries.
- `extract_static_call_graph` + `topological_layers`: extracts exact call edges from Rig
  source + declared dependencies and computes deterministic topological build layers.
- `RigBuildCache`: content-addressed build manifest (`.rigbuild/manifest.json`) reusing
  `WorkOrder` receipt fields (`compiler_revision`, `fn_header`, `scope`, `contract`,
  `check_name`, plus sorted upstream dependency body digests). Only invalidated nodes
  (and their transitive dependents) trigger new neural inference.
- `RigVault`: canonicalized registry of oracle-verified Rig functions (`.rigvault/vault.jsonl`).
  Strictly refuses eval-benchmark names (`eval_guard`) and ALWAYS re-verifies any candidate
  against the target's independent `run_oracle` before accepting a 0-token cache hit.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rigai.compiler import (
    VerifierInfraError,
    compile_rig,
    ensure_entry_wrapper,
    inspect_map,
    verify_map_scope,
)
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3
from rigai.oracles import run_oracle
from rigai.protocol import ScopeSpec, WorkOrder
from rigai.rig_source import RigSourceError, parse_functions, replace_function_body, sha256_text

_CALL_RE = re.compile(r"\bcall\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_CPU_DISPATCH_RE = re.compile(r"\bcpu_dispatch\s+([A-Za-z_][A-Za-z0-9_]*)\b")


# ---------------------------------------------------------------------------
# 1. Rig-Native Toolforge Bridge (`glint`, `seek`, `crux`, `recap`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolforgeProbe:
    glint_available: bool
    seek_available: bool
    crux_available: bool
    recap_available: bool
    splice_available: bool
    prism_available: bool


class ToolforgeBridge:
    """Thin deterministic bridge to Rig-native Toolforge CLIs on PATH."""

    def __init__(self, *, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s

    @staticmethod
    def probe() -> ToolforgeProbe:
        return ToolforgeProbe(
            glint_available=shutil.which("glint") is not None,
            seek_available=shutil.which("seek") is not None,
            crux_available=shutil.which("crux") is not None,
            recap_available=shutil.which("recap") is not None,
            splice_available=shutil.which("splice") is not None,
            prism_available=shutil.which("prism") is not None,
        )

    def glint_symbols(self, rig_path: Path) -> str:
        """Compact Rig symbol table via `glint -A <file.rig>` (with Python fallback)."""
        if shutil.which("glint"):
            proc = subprocess.run(
                ["glint", "-A", str(rig_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        fns = parse_functions(rig_path.read_text(encoding="utf-8"))
        return "\n".join(fn.signature_summary for fn in fns.values())

    def seek_definition(self, symbol: str, rig_path: Path) -> str:
        """Locate one Rig symbol definition via `seek -d <symbol> <file.rig>`."""
        if shutil.which("seek"):
            proc = subprocess.run(
                ["seek", "-d", symbol, str(rig_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        fns = parse_functions(rig_path.read_text(encoding="utf-8"))
        fn = fns.get(symbol)
        return fn.full_text if fn else ""

    def crux_compile_check(self, rigc_bin: Path, entry_path: Path, out_bin: Path) -> tuple[bool, str]:
        """Run `crux <rigc> --stack-guard <entry> -o <out>` to verify module build."""
        cmd = [str(rigc_bin), "--stack-guard", str(entry_path), "-o", str(out_bin)]
        if shutil.which("crux"):
            cmd = ["crux"] + cmd
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out

    def recap_diff(self, repo_dir: Path) -> str:
        """Summarize changed symbols in `repo_dir` via `recap`."""
        if not shutil.which("recap"):
            return ""
        proc = subprocess.run(
            ["recap"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""


# ---------------------------------------------------------------------------
# 2. Static Call Graph & Topological Dependency DAG
# ---------------------------------------------------------------------------

def extract_static_call_graph(
    source: str,
    *,
    declared_deps: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, set[str]]:
    """Extract module-internal dependency graph `fn -> set of callee fns`."""
    fns = parse_functions(source)
    known = set(fns.keys())
    deps: dict[str, set[str]] = {name: set() for name in fns}
    for name, item in fns.items():
        for callee in _CALL_RE.findall(item.body):
            if callee in known and callee != name:
                deps[name].add(callee)
        for kcallee in _CPU_DISPATCH_RE.findall(item.body):
            if kcallee in known and kcallee != name:
                deps[name].add(kcallee)
        if declared_deps and name in declared_deps:
            for d in declared_deps[name]:
                if d in known and d != name:
                    deps[name].add(d)
    return deps


def topological_layers(
    nodes: list[str],
    deps: dict[str, set[str]],
) -> list[list[str]]:
    """Return deterministic topological layers (Layer 0 = leaf nodes with no module deps)."""
    node_set = set(nodes)
    order_idx = {n: i for i, n in enumerate(nodes)}
    in_deg: dict[str, int] = {n: 0 for n in nodes}
    rev: dict[str, list[str]] = {n: [] for n in nodes}

    for n in nodes:
        for d in deps.get(n, ()):
            if d in node_set and d != n:
                in_deg[n] += 1
                rev[d].append(n)

    ready = deque(sorted([n for n in nodes if in_deg[n] == 0], key=lambda x: order_idx[x]))
    layers: list[list[str]] = []
    visited = 0

    while ready:
        cur_layer = list(ready)
        ready.clear()
        layers.append(cur_layer)
        next_ready: list[str] = []
        for u in cur_layer:
            visited += 1
            for v in rev[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    next_ready.append(v)
        for v in sorted(next_ready, key=lambda x: order_idx[x]):
            ready.append(v)

    if visited != len(nodes):
        remaining = [n for n in nodes if in_deg[n] > 0]
        raise ValueError(f"Cycle detected in RigBuild dependency DAG involving: {remaining}")
    return layers


# ---------------------------------------------------------------------------
# 3. RigBuild Content-Addressed Incremental Cache
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RigBuildRecord:
    node_id: str
    content_key: str
    compiler_revision: str
    check_name: str
    body_digest: str
    verified_body: str
    dep_digests: dict[str, str]
    source_tag: str  # "neural" | "rig_solver" | "vault" | "frontier"
    elapsed_ms: float
    timestamp_utc: str


def compute_node_content_key(
    *,
    compiler_revision: str,
    fn_header: str,
    scope: ScopeSpec,
    contract: str,
    check_name: str,
    dep_digests: dict[str, str],
) -> str:
    """Content-address a Rig build node using WorkOrder receipt fields + upstream dep digests."""
    payload = {
        "compiler_revision": compiler_revision,
        "fn_header": fn_header,
        "scope": asdict(scope),
        "contract": contract,
        "check_name": check_name,
        "dep_digests": {k: dep_digests[k] for k in sorted(dep_digests)},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class RigBuildCache:
    """Content-addressed persistent incremental build manifest (`.rigbuild/manifest.json`)."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path
        self._entries: dict[str, dict[str, Any]] = {}
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("nodes"), dict):
                    self._entries = dict(data["nodes"])
            except (json.JSONDecodeError, OSError):
                self._entries = {}

    def lookup(self, node_id: str, content_key: str) -> RigBuildRecord | None:
        row = self._entries.get(node_id)
        if not row or row.get("content_key") != content_key:
            return None
        return RigBuildRecord(
            node_id=str(row["node_id"]),
            content_key=str(row["content_key"]),
            compiler_revision=str(row["compiler_revision"]),
            check_name=str(row["check_name"]),
            body_digest=str(row["body_digest"]),
            verified_body=str(row["verified_body"]),
            dep_digests=dict(row.get("dep_digests") or {}),
            source_tag=str(row.get("source_tag", "cache")),
            elapsed_ms=float(row.get("elapsed_ms", 0.0)),
            timestamp_utc=str(row.get("timestamp_utc", "")),
        )

    def put(self, rec: RigBuildRecord) -> None:
        self._entries[rec.node_id] = asdict(rec)
        self.save()

    def save(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "nodes": self._entries}
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.manifest_path)

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# 4. RigVault (Oracle-Reverified Canonical Function Registry)
# ---------------------------------------------------------------------------

def _sig_key(scope: ScopeSpec) -> str:
    return json.dumps(
        {
            "params": list(scope.expected_params),
            "ret": scope.expected_ret,
            "effects": sorted(scope.expected_effects),
            "is_kernel": scope.is_kernel,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _is_forbidden_eval_fn(fn_name: str) -> bool:
    low = fn_name.strip().lower()
    if low in FORBIDDEN_EVAL_NAMES_V3:
        return True
    return any(low.startswith(pfx) for pfx in ("d3_", "h3_", "dev_", "holdout_"))


@dataclass(frozen=True)
class RigVaultHit:
    source_fn_name: str
    verified_body: str
    patched_source: str
    elapsed_ms: float


class RigVault:
    """Permanent registry of verified Rig functions, strictly gated by oracle re-verification.

    Guardrails:
    1. Strictly disabled for any eval/holdout function name (`FORBIDDEN_EVAL_NAMES_V3`).
    2. NEVER trusts a cached entry blindly: every signature-compatible candidate MUST pass
       `replace_function_body` + `rigc --stack-guard` + `--map` scope + the target's full
       independent `run_oracle` before returning a 0-token hit.
    """

    def __init__(self, vault_path: Path, *, enabled: bool = True) -> None:
        self.vault_path = vault_path
        self.enabled = enabled
        self._entries: list[dict[str, Any]] = []
        if vault_path.is_file():
            for ln in vault_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        self._entries.append(json.loads(ln))
                    except json.JSONDecodeError:
                        continue

    def store(
        self,
        *,
        fn_name: str,
        scope: ScopeSpec,
        contract: str,
        verified_body: str,
        compiler_revision: str,
    ) -> bool:
        if not self.enabled or _is_forbidden_eval_fn(fn_name):
            return False
        skey = _sig_key(scope)
        b_dig = sha256_text(verified_body.strip("\n"))
        for e in self._entries:
            if e.get("sig_key") == skey and e.get("body_digest") == b_dig and e.get("fn_name") == fn_name:
                return False
        row = {
            "fn_name": fn_name,
            "sig_key": skey,
            "contract_digest": sha256_text(contract),
            "body_digest": b_dig,
            "verified_body": verified_body.strip("\n"),
            "compiler_revision": compiler_revision,
        }
        self._entries.append(row)
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        with self.vault_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        return True

    def query_and_verify(
        self,
        *,
        rigc_bin: Path,
        order: WorkOrder,
        original_source: str,
        target_filename: str,
        baseline_fn_names: set[str],
        max_candidates: int = 8,
    ) -> RigVaultHit | None:
        if not self.enabled or _is_forbidden_eval_fn(order.scope.function_name):
            return None
        t0 = time.perf_counter()
        skey = _sig_key(order.scope)
        c_dig = sha256_text(order.contract)
        matching = [e for e in self._entries if e.get("sig_key") == skey]
        if not matching:
            return None
        # Prioritize exact contract digest or exact function name match first
        matching.sort(
            key=lambda e: (
                0 if e.get("contract_digest") == c_dig else 1,
                0 if e.get("fn_name") == order.scope.function_name else 1,
            )
        )
        for cand in matching[:max_candidates]:
            body = str(cand.get("verified_body", ""))
            try:
                patched_src, norm_body = replace_function_body(
                    original_source, order.scope.function_name, body
                )
            except RigSourceError:
                continue
            try:
                with tempfile.TemporaryDirectory(prefix="rigvault_v_") as tmp:
                    td = Path(tmp)
                    p_copy = td / target_filename
                    p_copy.write_text(patched_src, encoding="utf-8")
                    ent = ensure_entry_wrapper(td, p_copy)
                    out_bin = td / "v_bin"
                    comp = compile_rig(rigc_bin, ent, out_bin, stack_guard=True, timeout_s=2.0)
                    if not comp.ok:
                        continue
                    pmap = inspect_map(rigc_bin, ent, timeout_s=2.0)
                    if verify_map_scope(pmap, order.scope, baseline_fn_names) is not None:
                        continue
                    ores = run_oracle(
                        order.acceptance.check_name,
                        rigc_bin,
                        p_copy,
                        target_filename,
                        timeout_s=order.acceptance.timeout_s,
                    )
                    if ores.passed:
                        return RigVaultHit(
                            source_fn_name=str(cand.get("fn_name", "")),
                            verified_body=norm_body,
                            patched_source=patched_src,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        )
            except VerifierInfraError:
                continue
        return None
