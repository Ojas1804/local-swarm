"""Validation policies and bounded-retry helpers (Milestone 9).

Deterministic checks preferred over LLM judges: structured-output
schema validation at agent boundaries (M7), actual ``pytest`` runs for
coding/testing tasks via the ``test_runner`` tool, and simple
non-empty-output sanity checks. Failures carry concise corrective
feedback that the scheduler passes back to the responsible agent on
retry. Retries are bounded by ``TaskBudget.max_retries`` and never
applied to deterministic configuration errors.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from swarm.agents.base import AgentResult, Task
from swarm.agents.result import parse_structured_output
from swarm.tools.base import ToolContext
from swarm.tools.registry import ToolRegistry

# Error substrings that retrying cannot fix (deterministic failures).
NON_RETRYABLE_MARKERS = (
    "no agent provides required capabilities",
    "no registered agent",
    "lacks required permission",
    "is not registered",
    "not in the allowlist",
    "escapes the workspace",
    "cancelled by user",
)

CODING_CAPABILITIES = frozenset(
    {"coding", "code_generation", "debugging", "testing", "validation"}
)


class ValidationCheck(BaseModel):
    """Outcome of one deterministic check."""

    name: str
    passed: bool
    detail: str = ""


class ValidationResult(BaseModel):
    """Aggregate validation outcome for a task result."""

    task_id: str
    passed: bool
    checks: list[ValidationCheck] = Field(default_factory=list)
    feedback: str = ""


def requires_structured_output(task: Task) -> bool:
    return bool(
        isinstance(task.context, dict)
        and task.context.get("expects_structured_output")
    )


def is_coding_task(task: Task) -> bool:
    return bool(task.required_capabilities & CODING_CAPABILITIES) or bool(
        isinstance(task.context, dict) and task.context.get("run_tests")
    )


def is_retryable_error(error: Optional[str]) -> bool:
    """False for deterministic errors that a retry cannot fix."""
    if not error:
        return True
    lowered = error.lower()
    return not any(marker in lowered for marker in NON_RETRYABLE_MARKERS)


def max_retries_for(task: Task) -> int:
    """Bounded retries from the task budget (0 when unbudgeted)."""
    budget = task.context.get("budget") if isinstance(task.context, dict) else None
    return max(0, int(getattr(budget, "max_retries", 0) or 0))


class TaskValidator:
    """Deterministic validation of agent results, keyed by task type."""

    def __init__(
        self,
        *,
        tool_registry: Optional[ToolRegistry] = None,
        run_tests_for_coding: bool = False,
        workspace: Optional[str] = None,
    ) -> None:
        self.tool_registry = tool_registry
        self.run_tests_for_coding = run_tests_for_coding
        self.workspace = workspace

    async def validate(
        self, task: Task, result: Optional[AgentResult]
    ) -> ValidationResult:
        checks: list[ValidationCheck] = []
        problems: list[str] = []

        if result is None:
            checks.append(ValidationCheck(name="result_present", passed=False, detail="no result produced"))
            return ValidationResult(task_id=task.id, passed=False, checks=checks, feedback="Produce a result for the task.")

        # 1. Non-empty output sanity check.
        nonempty = bool(result.output and result.output.strip())
        checks.append(ValidationCheck(name="non_empty_output", passed=nonempty, detail="output is empty" if not nonempty else ""))
        if not nonempty:
            problems.append("output was empty")

        # 2. Structured-output schema (required by policy for planned tasks).
        if requires_structured_output(task):
            try:
                parsed = result.structured_output or parse_structured_output(result.output)
                checks.append(ValidationCheck(name="structured_output", passed=True, detail=f"summary={parsed.summary!r}"[:120]))
            except Exception as exc:  # noqa: BLE001
                checks.append(ValidationCheck(name="structured_output", passed=False, detail=str(exc)))
                problems.append(f"structured output invalid: {exc}")

        # 3. Actual tests for coding tasks (opt-in deterministic check).
        if self.run_tests_for_coding and is_coding_task(task) and self.tool_registry is not None:
            tests_ok, detail = await self._run_tests(task)
            checks.append(ValidationCheck(name="project_tests", passed=tests_ok, detail=detail))
            if not tests_ok:
                problems.append(f"project tests failed: {detail[:300]}")

        passed = all(c.passed for c in checks)
        feedback = "" if passed else "Fix the following validation problems: " + "; ".join(problems)
        return ValidationResult(task_id=task.id, passed=passed, checks=checks, feedback=feedback)

    async def _run_tests(self, task: Task) -> tuple[bool, str]:
        tool_context = ToolContext(
            agent_id=task.agent_id or "validator",
            task_id=task.id,
            permissions={"run_tests"},
            workspace=self.workspace,
        )
        target = task.context.get("test_target") if isinstance(task.context, dict) else None
        result = await self.tool_registry.call(
            "test_runner", {"target": target} if target else {}, tool_context
        )
        detail = (result.error or result.output or "")[:800]
        return bool(result.ok and result.metadata.get("passed")), detail