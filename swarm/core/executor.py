"""Task executor: dispatches tasks to agents by capability."""

from __future__ import annotations

from typing import Any, Optional

from swarm.agents.base import (
    Agent,
    AgentResult,
    Task,
    TaskStatus,
    parse_structured_output,
    try_parse_structured_output,
)
from swarm.agents.context import AgentContext
from swarm.agents.result import ResultParseError
from swarm.agents.registry import AgentRegistry


class TaskExecutionError(Exception):
    """Raised when a task cannot be dispatched or the agent's result is not completed."""


class TaskExecutor:
    """Selects an agent for a task based on required capabilities and executes it."""

    def __init__(self, registry: AgentRegistry) -> None:
        self.registry = registry

    def select_agent(self, required_capabilities: set[str]) -> Optional[Agent]:
        """Select the best agent for the required capabilities.

        Preference order:
        1. An agent whose capabilities are a superset of required_capabilities.
        2. The agent with the largest overlap of capabilities.
        """
        for agent in self.registry.list_agents():
            if required_capabilities.issubset(agent.capabilities):
                return agent

        best: Optional[Agent] = None
        best_score = 0
        for agent in self.registry.list_agents():
            score = len(required_capabilities & agent.capabilities)
            if score > best_score:
                best = agent
                best_score = score

        if best is not None and best_score > 0:
            return best
        return None

    async def execute(self, task: Task, context: dict[str, Any]) -> AgentResult:
        """Execute a task using the best-matching agent.

        Args:
            task: The task to execute.
            context: Additional runtime context (passed to agent.execute).

        Returns:
            The AgentResult from the agent.

        Raises:
            TaskExecutionError: If no agent matches or the agent did not complete successfully.
        """
        from swarm.agents.base import AgentResult

        agent = self.select_agent(task.required_capabilities)
        if agent is None:
            raise TaskExecutionError(
                f"No agent provides required capabilities: {sorted(task.required_capabilities)}"
            )

        agent_context = AgentContext(
            task_id=task.id,
            agent_id=agent.id,
            system_prompt=agent.system_prompt,
            task_description=task.description,
            task_data=task.context,
            metadata=context or {},
        )

        result = await agent.execute(task, context)

        if result is None or result.status != TaskStatus.COMPLETED:
            if result is not None and result.error:
                raise TaskExecutionError(f"Agent {agent.id} failed: {result.error}")
            raise TaskExecutionError(f"Agent {agent.id} did not complete task {task.id}")

        # Boundary validation: attach/validate structured output.
        # - Tasks with context["expects_structured_output"]=True MUST
        #   produce parseable structured output; malformed output fails.
        # - Otherwise parse is best-effort: attach if parseable.
        expects_structured = bool(
            isinstance(task.context, dict)
            and task.context.get("expects_structured_output")
        )
        if result.structured_output is None:
            if expects_structured:
                try:
                    result.structured_output = parse_structured_output(result.output)
                except ResultParseError as exc:
                    raise TaskExecutionError(
                        f"Agent {agent.id} returned malformed structured output "
                        f"for task {task.id}: {exc}"
                    ) from exc
            else:
                result.structured_output = try_parse_structured_output(result.output)

        return result