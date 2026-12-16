"""Tool interface: common contract, typed inputs/results, permission model.

The model may *request* a tool call, but the runtime validates and
executes it. Never allow model-generated text to become unrestricted
shell execution: shell commands are argv lists (no shell), restricted
to an allowlist of executables, and run with a timeout.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from swarm.observability.metrics import MetricsRegistry, get_metrics

logger = logging.getLogger(__name__)


class ToolCategory(str, Enum):
    """Impact category of a tool (drives approval requirements)."""

    READ_ONLY = "read_only"
    WRITE = "write"
    EXECUTE = "execute"
    DESTRUCTIVE = "destructive"


class ToolResultStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    DENIED = "denied"


class ToolContext(BaseModel):
    """Who is calling a tool and under what constraints."""

    agent_id: str = Field(..., description="Calling agent id.")
    task_id: Optional[str] = Field(default=None, description="Task being executed.")
    permissions: set[str] = Field(
        default_factory=set,
        description="Permissions granted to the calling agent.",
    )
    workspace: Optional[str] = Field(
        default=None,
        description="Workspace root; file/shell tools are confined to it.",
    )
    approved: bool = Field(
        default=False,
        description="Whether the user approved this (destructive) call.",
    )


class ToolResult(BaseModel):
    """Structured result of a tool invocation."""

    tool_name: str
    status: ToolResultStatus
    output: str = ""
    error: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: Optional[datetime] = None

    @property
    def ok(self) -> bool:
        return self.status == ToolResultStatus.SUCCESS


class ToolCallLogEntry(BaseModel):
    """One recorded tool call (for logging/auditing)."""

    tool_name: str
    agent_id: str
    task_id: Optional[str] = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    status: ToolResultStatus
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Tool(BaseModel):
    """Common interface for all swarm tools.

    Subclasses declare a permission (an agent must hold it to call the
    tool), whether destructive calls require approval, and a timeout.
    """

    name: str = Field(..., description="Unique tool name.")
    description: str = Field(default="", description="What the tool does.")
    permission: str = Field(
        ...,
        description="Permission an agent must hold to use this tool.",
    )
    category: ToolCategory = Field(
        default=ToolCategory.READ_ONLY, description="Impact category."
    )
    requires_approval: bool = Field(
        default=False,
        description="True if calls require explicit user approval.",
    )
    timeout_seconds: float = Field(
        default=30.0, ge=0.1, description="Execution timeout in seconds."
    )
    # Milestone 11: optional metrics sink. Not a data field — Pydantic
    # ignores underscore-prefixed private attributes; resolve lazily.
    _metrics: Optional[MetricsRegistry] = None

    @property
    def metrics(self) -> MetricsRegistry:
        """Metrics registry for this tool (process-wide by default)."""
        if self._metrics is None:
            self._metrics = get_metrics()
        return self._metrics

    async def execute(self, inputs: dict[str, Any], context: ToolContext) -> ToolResult:
        """Enforce permissions/approval/timeout, validate inputs, run tool.

        Subclasses implement :meth:`_run`; this wrapper enforces the
        permission model so no tool can bypass it.
        """
        started = datetime.now(UTC)
        timer_started = time.perf_counter()

        def result(status, output="", error=None, metadata=None):
            # Milestone 11: per-tool latency + outcome counters. Recorded
            # for every exit path (denied, error, timeout, success).
            duration = time.perf_counter() - timer_started
            labels = {"tool": self.name, "status": str(status.value)}
            try:
                self.metrics.observe("tool_latency_seconds", duration,
                                     {"tool": self.name})
                self.metrics.inc("tool_calls_total", labels)
            except Exception:  # noqa: BLE001 - observability never breaks tools
                pass
            logger.info("tool call finished", extra={
                "tool": self.name,
                "agent_id": context.agent_id,
                "status": status.value,
                "duration_seconds": round(duration, 6),
            })
            return ToolResult(
                tool_name=self.name,
                status=status,
                output=output,
                error=error,
                metadata=metadata or {},
                started_at=started,
                completed_at=datetime.now(UTC),
            )

        # Permission check: agent must hold the required permission.
        if self.permission not in context.permissions:
            return result(
                ToolResultStatus.DENIED,
                error=(
                    f"Agent '{context.agent_id}' lacks required "
                    f"permission '{self.permission}' for tool '{self.name}'"
                ),
            )

        # Approval check for destructive/high-impact operations.
        if self.requires_approval and not context.approved:
            return result(
                ToolResultStatus.DENIED,
                error=(
                    f"Tool '{self.name}' requires explicit approval "
                    f"for destructive operations"
                ),
                metadata={"requires_approval": True},
            )

        # Input schema validation (strict: unknown fields rejected).
        try:
            validated = self.validate_inputs(inputs)
        except Exception as exc:  # noqa: BLE001
            return result(
                ToolResultStatus.ERROR,
                error=f"Invalid inputs for tool '{self.name}': {exc}",
            )

        try:
            output, metadata = await asyncio.wait_for(
                self._run(validated, context),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            return result(
                ToolResultStatus.TIMEOUT,
                error=f"Tool '{self.name}' timed out after {self.timeout_seconds}s",
            )
        except Exception as exc:  # noqa: BLE001
            return result(ToolResultStatus.ERROR, error=str(exc))

        return result(ToolResultStatus.SUCCESS, output=output, metadata=metadata)

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize tool inputs. Override to enforce a schema."""
        if inputs is None:
            return {}
        if not isinstance(inputs, dict):
            raise ValueError("tool inputs must be a mapping")
        return dict(inputs)

    async def _run(
        self, inputs: dict[str, Any], context: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        """Perform the tool operation. Subclasses must implement."""
        raise NotImplementedError(
            f"Tool '{self.name}' does not implement _run()"
        )
