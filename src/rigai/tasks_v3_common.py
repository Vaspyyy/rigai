"""Shared declarative builders and deterministic fixture materializer for v3 evaluation suites."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rigai.oracles import OracleFunc
from rigai.oracles_v3 import register_oracle_v3
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
)
from rigai.rig_source import sha256_text
from rigai.tasks import BenchmarkTask, TaskCategory, fixtures_root


@dataclass(frozen=True)
class V3TaskDef:
    task_id: str
    stratum: str
    category: TaskCategory
    fn_name: str
    params: tuple[tuple[str, str], ...]  # (("%x", "i64"), ...)
    ret: str
    effects: tuple[str, ...]
    contract: str
    acceptance_desc: str
    stub_body: str
    reference_body: str | None = None
    reference_clarification: str | None = None
    imports: tuple[str, ...] = ()
    neighbors_source: str = ""
    neighbor_names: tuple[str, ...] = ()
    helper_signatures: tuple[str, ...] = ()
    require_clause: str = ""
    is_kernel: bool = False
    workgroup: tuple[int, int, int] | None = None
    oracle_factory: Callable[[str, str], OracleFunc] | None = None  # (check_name, fn_name) -> OracleFunc


def default_stub_for(ret: str) -> str:
    if ret == "void":
        return "entry:\n  ret"
    if ret == "bool":
        return "entry:\n  ret 0:bool"
    if ret == "f32":
        return "entry:\n  ret 0.0:f32"
    if ret == "f64":
        return "entry:\n  ret 0.0:f64"
    if ret == "i32":
        return "entry:\n  ret 0:i32"
    if ret == "f32x4":
        return "entry:\n  %z: f32x4 = splat.f32x4 0.0:f32\n  ret %z"
    if ret == "ptr":
        return "entry:\n  ret 0:ptr"
    return "entry:\n  ret 0:i64"


def render_v3_fixture(td: V3TaskDef) -> str:
    parts: list[str] = []
    for imp in td.imports:
        parts.append(f'import "{imp}"')
    if td.imports:
        parts.append("")
    if td.neighbors_source:
        parts.append(td.neighbors_source.strip())
        parts.append("")
    prefix = "kernel fn" if td.is_kernel else "fn"
    p_str = ", ".join(f"{n}: {t}" for n, t in td.params)
    lines = [f"{prefix} {td.fn_name}({p_str}) -> {td.ret}"]
    if td.workgroup is not None:
        wx, wy, wz = td.workgroup
        lines.append(f"  workgroup [{wx}, {wy}, {wz}]")
    if td.effects:
        lines.append(f"  effects [{', '.join(td.effects)}]")
    if td.require_clause:
        lines.append(td.require_clause.rstrip())
    lines.append("{")
    lines.append(td.stub_body.strip("\n"))
    lines.append("}")
    parts.append("\n".join(lines))
    return "\n".join(parts) + "\n"


def materialize_v3_suite(
    defs: list[V3TaskDef],
    *,
    subdir: str,
    suite_rev: str,
    compiler_rev: str,
    max_attempts: int = 2,
    wall_clock_s: float = 30.0,
    check_prefix: str = "v3",
) -> list[BenchmarkTask]:
    """Ensure deterministic `.rig` fixtures exist on disk, register oracles, and build BenchmarkTasks."""
    base_dir = fixtures_root() / subdir
    base_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[BenchmarkTask] = []

    for td in defs:
        fixture_path = base_dir / f"{td.task_id}.rig"
        src = render_v3_fixture(td)
        if not fixture_path.is_file() or fixture_path.read_text(encoding="utf-8") != src:
            fixture_path.write_text(src, encoding="utf-8")

        check_name = f"{check_prefix}-{td.task_id.replace('_', '-')}"
        if td.oracle_factory is not None:
            register_oracle_v3(check_name, td.oracle_factory(check_name, td.fn_name))
        else:
            # Clarify tasks still require a registered check_name in harness preflight
            def _clarify_dummy(rigc_bin: Path, patched: Path, fname: str, timeout_s: float, _cn: str = check_name) -> Any:
                from rigai.oracles import OracleResult
                return OracleResult(_cn, False, 0.0, 0, 1, "Clarify task should not emit code", "oracle_mismatch")
            register_oracle_v3(check_name, _clarify_dummy)

        expected_status = (
            Status.NEEDS_CLARIFICATION if td.category == "clarify" else Status.PASSED
        )
        eff_attempts = 1 if td.category == "clarify" else max_attempts
        order = WorkOrder(
            order_id=td.task_id,
            source=SourceIdentity(
                repo_revision=suite_rev,
                compiler_revision=compiler_rev,
                target_file=str(fixture_path),
                function_name=td.fn_name,
                source_digest=sha256_text(src),
            ),
            scope=ScopeSpec(
                function_name=td.fn_name,
                expected_params=tuple(t for _, t in td.params),
                expected_ret=td.ret,
                expected_effects=td.effects,
                is_kernel=td.is_kernel,
            ),
            contract=td.contract,
            acceptance=AcceptanceSpec(
                check_name=check_name,
                description=td.acceptance_desc,
            ),
            budget=BudgetSpec(max_attempts=eff_attempts, wall_clock_s=wall_clock_s),
            neighbor_functions=td.neighbor_names,
            helper_signatures=td.helper_signatures,
        )
        tasks.append(
            BenchmarkTask(
                task_id=td.task_id,
                category=td.category,
                expected_status=expected_status,
                order=order,
                reference_body=td.reference_body,
                reference_clarification=td.reference_clarification,
                stratum=td.stratum,
            )
        )
    return tasks
