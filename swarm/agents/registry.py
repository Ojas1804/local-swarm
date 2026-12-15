"""Agent Registry: registration, lookup, and capability-based selection.

The registry holds all registered agents and can select an agent by
capability. Agent failures are tracked and returned as structured results.
"""

from __future__ import annotations

from typing import Optional

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus


class AgentRegistry:
    """Registry for agent registration and capability-based lookup.

    Attributes:
        _agents: Mapping of agent ID to Agent instance.
        _capability_index: Mapping of capability string to set of agent IDs.
    """

    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}
        self._capability_index: dict[str, set[str]] = {}

    def register(self, agent: Agent) -> None:
        """Register an agent in the registry.

        Args:
            agent: The Agent instance to register.
        """
        self._agents[agent.id] = agent
        for capability in agent.capabilities:
            self._capability_index.setdefault(capability, set()).add(agent.id)

    def get(self, agent_id: str) -> Optional[Agent]:
        """Retrieve an agent by its ID.

        Args:
            agent_id: The unique agent identifier.

        Returns:
            The Agent instance, or None if not found.
        """
        return self._agents.get(agent_id)

    def list_agents(self) -> list[Agent]:
        """Return all registered agents."""
        return list(self._agents.values())

    def select_by_capability(self, capability: str) -> Optional[Agent]:
        """Select an agent that provides the given capability.

        If multiple agents provide the capability, the first registered
        one is returned (selection policy can be refined later).

        Args:
            capability: The capability string to match.

        Returns:
            An Agent instance, or None if no agent provides the capability.
        """
        agent_ids = self._capability_index.get(capability)
        if not agent_ids:
            return None
        for agent_id in agent_ids:
            agent = self._agents.get(agent_id)
            if agent is not None:
                return agent
        return None

    def has_capability(self, capability: str) -> bool:
        """Check whether any registered agent provides the capability."""
        return capability in self._capability_index and bool(
            self._capability_index[capability]
        )

    def capabilities(self) -> set[str]:
        """Return the set of all capabilities provided by registered agents."""
        return set(self._capability_index.keys())

    def create_result(
        self,
        agent: Agent,
        task: Task,
        status: TaskStatus,
        output: str = "",
        metadata: dict | None = None,
        error: str | None = None,
    ) -> AgentResult:
        """Create a structured AgentResult for a task execution.

        Args:
            agent: The agent that produced the result.
            task: The task that was executed.
            status: Execution outcome.
            output: The agent's output text.
            metadata: Extra result metadata.
            error: Error message, if execution failed.

        Returns:
            An AgentResult instance.
        """
        return AgentResult(
            task_id=task.id,
            agent_id=agent.id,
            status=status,
            output=output,
            metadata=metadata or {},
            error=error,
        )