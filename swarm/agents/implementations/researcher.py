"""Researcher agent: gathers and organizes information using available tools."""

from __future__ import annotations

from typing import Any

from swarm.agents.implementations.base import InferenceAgent
from swarm.inference.client import ModelProvider


class Researcher(InferenceAgent):
    """Researcher agent.

    Primary capability: gather and organize information using available tools.
    """

    def __init__(
        self, model_provider: ModelProvider, *, tool_registry=None
    ) -> None:
        super().__init__(
            id="researcher",
            name="Researcher",
            capabilities={"research", "information_gathering", "summarization"},
            system_prompt=(
                "You are a Researcher agent. Your job is to gather and "
                "organize information using available tools. You are thorough, "
                "curious, and focused on finding accurate, relevant data. "
                "Always cite your sources and distinguish between verified "
                "facts and unverified claims."
            ),
            permissions={"read_files", "web_search"},
            model_provider=model_provider,
            tool_registry=tool_registry,
        )