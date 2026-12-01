"""Wire protocol dataclasses for Orchestrator <-> RigAI worker jobs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Literal


class Status(str, Enum):
    """Explicit terminal outcomes so callers can retry the right operation."""

    PASSED = "passed"
    NEEDS_CLARIFICATION = "needs_clarification"
    STALE_DIGEST = "stale_digest"
    COMPILER_MISMATCH = "compiler_mismatch"
    CANDIDATE_FAILED = "candidate_failed"
    VERIFIER_FAILED = "verifier_failed"
    BUDGET_EXCEEDED = "budget_exceeded"


@dataclass(frozen=True)
class SourceIdentity:
    repo_revision: str
    compiler_revision: str
    target_file: str
    function_name: str
    source_digest: str


@dataclass(frozen=True)
class ScopeSpec:
    function_name: str
    expected_params: tuple[str, ...]
    expected_ret: str
    expected_effects: tuple[str, ...] = ()
    replace_body_only: bool = True
    is_kernel: bool = False


@dataclass(frozen=True)
class AcceptanceSpec:
    check_name: str
    description: str = ""
    timeout_s: float = 2.0


@dataclass(frozen=True)
class BudgetSpec:
    max_attempts: int = 2  # 1 initial candidate + 1 repair
    wall_clock_s: float = 30.0


@dataclass(frozen=True)
class WorkOrder:
    order_id: str
    source: SourceIdentity
    scope: ScopeSpec
    contract: str
    acceptance: AcceptanceSpec
    budget: BudgetSpec = field(default_factory=BudgetSpec)
    neighbor_functions: tuple[str, ...] = ()
    helper_signatures: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepairFeedback:
    kind: Literal["scope_error", "compile_error", "runtime_error", "oracle_mismatch"]
    summary: str
    diagnostic: dict[str, Any] | None = None
    source_excerpt: str | None = None
    failing_input: dict[str, Any] | None = None
    expected: Any = None
    actual: Any = None
    failed_body: str | None = None
    error_slice: str | None = None
    runtime_trace: str | None = None


@dataclass(frozen=True)
class WorkerContext:
    work_order: WorkOrder
    target_header: str
    current_function_source: str
    neighbor_sources: tuple[str, ...]
    helper_signatures: tuple[str, ...]
    attempt: int
    feedback: RepairFeedback | None = None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    decode_ms: float = 0.0
    ttft_ms: float | None = None
    prompt_tok_s: float | None = None
    decode_tok_s: float | None = None


@dataclass(frozen=True)
class WorkerCandidate:
    kind: Literal["patch", "clarify"]
    body: str | None = None
    question: str | None = None
    reason: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw_text: str = ""
    token_logprobs: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class AttemptRecord:
    attempt: int
    candidate_kind: str
    outcome: str
    elapsed_ms: float
    worker_ms: float = 0.0
    compile_ms: float = 0.0
    oracle_ms: float = 0.0
    tokens: TokenUsage = field(default_factory=TokenUsage)
    feedback: RepairFeedback | None = None
    rig_solver_ms: float = 0.0
    rig_solver_rescued: bool = False
    rig_solver_phase: str | None = None
    rig_solver_ops: tuple[str, ...] = ()
    rig_solver_stage1_tested: int = 0
    rig_solver_stage1_survivors: int = 0


@dataclass(frozen=True)
class WorkResult:
    order_id: str
    status: Status
    source_revision: str
    compiler_revision: str
    source_digest: str
    checks_run: tuple[str, ...]
    attempts: tuple[AttemptRecord, ...]
    elapsed_ms: float
    patched_body: str | None = None
    patched_source: str | None = None
    unified_diff: str | None = None
    clarification: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data
