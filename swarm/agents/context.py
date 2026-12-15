"""Agent context: task-specific execution context passed to agents.

Each agent receives a separate context instance so that prompts and
contexts remain independent across agents sharing the same model.
"""

from __future__ import annotations

from typing import Any


class AgentContext:
    """Execution context for a single agent task.

    Holds the task-specific data, the agent's system prompt, and any
    runtime-provided information the agent needs to execute.
    """

    def __init__(
        self,
        task_id: str,
        agent_id: str,
        system_prompt: str,
        task_description: str,
        task_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.task_id = task_id
        self.agent_id = agent_id
        self.system_prompt = system_prompt
        self.task_description = task_description
        self.task_data = task_data or {}
        self.metadata = metadata or {}

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value from task_data."""
        return self.task_data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the context to a plain dictionary."""
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "system_prompt": self.system_prompt,
            "task_description": self.task_description,
            "task_data": self.task_data,
            "metadata": self.metadata,
        }