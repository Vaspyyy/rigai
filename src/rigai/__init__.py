"""RigAI — specialized local Rig worker harness and evaluation suite."""

from rigai.protocol import (
    AcceptanceSpec,
    AttemptRecord,
    BudgetSpec,
    ScopeSpec,
    SourceIdentity,
    Status,
    WorkOrder,
    WorkResult,
    WorkerCandidate,
    WorkerContext,
)
from rigai.harness import HarnessConfig, run_work_order

__all__ = [
    "AcceptanceSpec",
    "AttemptRecord",
    "BudgetSpec",
    "HarnessConfig",
    "ScopeSpec",
    "SourceIdentity",
    "Status",
    "WorkOrder",
    "WorkResult",
    "WorkerCandidate",
    "WorkerContext",
    "run_work_order",
]
