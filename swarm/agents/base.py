"""Agent foundation: common interface, Task, and AgentResult models.

Agents are logical workers that share the same inference provider but
have separate instructions, permissions, and task contexts. Agents must
not directly invoke other agents; they return results to the runtime,
which decides what executes next.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from swarm.agents.result import (
    Evidence,
    Finding,
    ResultParseError,
    StructuredOutput,
    normalize_claim,
    parse_structured_output,
    try_parse_structured_output,
)

__all__ = [
    "Agent",
    "AgentResult",
    "Evidence",
    "Finding",
    "ResultParseError",
    "StructuredOutput",
    "Task",
    "TaskStatus",
    "normalize_claim",
    "parse_structured_output",
    "try_parse_structured_output",
]


class TaskStatus(str, Enum):
    """Lifecycle status of a task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


class Task(BaseModel):
    """A unit of work assigned to an agent.

    Attributes:
        id: Unique task identifier.
        description: Human-readable description of the work.
        required_capabilities: Capabilities an agent must have to execute
            this task (matched by the registry, not hard-coded agent names).
        context: Task-specific input data passed to the agent.
        dependencies: IDs of tasks that must complete before this one.
        status: Current lifecycle status.
        created_at: Timestamp when the task was created.
        started_at: Timestamp when execution began.
        completed_at: Timestamp when execution finished.
        agent_id: ID of the agent assigned to execute this task.
        result: The structured result, if completed.
        error: Error message, if failed.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str = Field(..., description="What the task requires.")
    required_capabilities: set[str] = Field(
        default_factory=set,
        description="Capabilities needed to execute this task.",
    )
    context: dict[str, Any] = Field(
        default_factory=dict, description="Task-specific input data."
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="Task IDs that must complete before this one.",
    )
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)
    agent_id: Optional[str] = Field(default=None)
    result: Optional["AgentResult"] = Field(default=None)
    error: Optional[str] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)


class AgentResult(BaseModel):
    """The structured result of an agent executing a task.

    Attributes:
        task_id: ID of the task this result belongs to.
        agent_id: ID of the agent that produced the result.
        status: Whether execution succeeded or failed.
        output: The agent's output (text or structured data).
        structured_output: Validated structured form of the output, if
            the output could be parsed as one (see swarm.agents.result).
        metadata: Additional result metadata (token usage, timing, etc.).
        error: Error message, if execution failed.
        timestamp: When the result was produced.
    """

    task_id: str = Field(..., description="ID of the source task.")
    agent_id: str = Field(..., description="ID of the producing agent.")
    status: TaskStatus = Field(..., description="Execution outcome.")
    output: str = Field(default="", description="Agent output text.")
    structured_output: Optional[StructuredOutput] = Field(
        default=None,
        description="Validated structured form of the output, if parseable.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Extra result metadata."
    )
    error: Optional[str] = Field(default=None)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Agent(BaseModel):
    """Common interface for all swarm agents.

    Agents are logical workers sharing model weights but with separate
    system prompts, permissions, and task contexts.

    Attributes:
        id: Unique agent identifier.
        name: Human-readable agent name.
        capabilities: Set of capability strings this agent can perform.
        system_prompt: The agent's system instruction.
        permissions: Set of permitted operations/tools for this agent.
    """

    id: str = Field(..., description="Unique agent identifier.")
    name: str = Field(..., description="Human-readable agent name.")
    capabilities: set[str] = Field(
        default_factory=set, description="Capabilities this agent provides."
    )
    system_prompt: str = Field(
        default="", description="System instruction for this agent."
    )
    permissions: set[str] = Field(
        default_factory=set, description="Permitted operations/tools."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    async def execute(self, task: Task, context: dict[str, Any]) -> AgentResult:
        """Execute a task with the given context.

        Subclasses must implement this. The agent should use its system
        prompt, the task context, and the shared inference provider to
        produce a result. Agents must not invoke other agents directly.

        Args:
            task: The task to execute.
            context: Task-specific execution context.

        Returns:
            An AgentResult describing the outcome.
        """
        raise NotImplementedError(
            f"Agent {self.id} does not implement execute()"
        )