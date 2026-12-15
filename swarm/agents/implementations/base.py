"""Base implementation for agents that use the shared inference provider."""

from __future__ import annotations

from typing import Any

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus
from swarm.agents.context import AgentContext
from swarm.inference.client import ModelProvider


class InferenceAgent(Agent):
    """Base agent that executes tasks using the shared ModelProvider.

    Subclasses define their id, name, capabilities, system prompt, and
    permissions. The execute() method builds an AgentContext from the
    task and delegates text generation to the shared inference provider.
    """

    model_provider: ModelProvider | None = None

    def __init__(
        self,
        id: str,
        name: str,
        capabilities: set[str],
        system_prompt: str,
        permissions: set[str],
        model_provider: ModelProvider,
    ) -> None:
        super().__init__(
            id=id,
            name=name,
            capabilities=capabilities,
            system_prompt=system_prompt,
            permissions=permissions,
        )
        self.model_provider = model_provider

    async def execute(self, task: Task, context: dict[str, Any]) -> AgentResult:
        """Execute a task using the shared inference provider.

        Builds an AgentContext, constructs the message list (system +
        user), streams or generates a response, and returns a structured
        AgentResult.
        """
        agent_context = AgentContext(
            task_id=task.id,
            agent_id=self.id,
            system_prompt=self.system_prompt,
            task_description=task.description,
            task_data=task.context,
            metadata=context,
        )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"Task: {task.description}\n\nContext: {task.context}",
            },
        ]

        try:
            output = await self.model_provider.generate(
                messages,
                temperature=0.7,
                max_tokens=2048,
            )
            return AgentResult(
                task_id=task.id,
                agent_id=self.id,
                status=TaskStatus.COMPLETED,
                output=output,
                metadata={
                    "agent_context": agent_context.to_dict(),
                    "token_usage": self.model_provider.last_usage,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return AgentResult(
                task_id=task.id,
                agent_id=self.id,
                status=TaskStatus.FAILED,
                output="",
                error=str(exc),
                metadata={"agent_context": agent_context.to_dict()},
            )