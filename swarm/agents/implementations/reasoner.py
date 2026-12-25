"""Reasoner agent: analyzes, compares, and draws conclusions."""

from __future__ import annotations

from typing import Any

from swarm.agents.implementations.base import InferenceAgent
from swarm.inference.client import ModelProvider


class Reasoner(InferenceAgent):
    """Reasoner agent.

    Primary capability: analyze, compare, and draw conclusions.
    """

    def __init__(
        self, model_provider: ModelProvider, *, tool_registry=None
    ) -> None:
        super().__init__(
            id="reasoner",
            name="Reasoner",
            capabilities={"analysis", "reasoning", "comparison", "conclusion"},
            system_prompt=(
                "You are a Reasoner agent. Your job is to analyze, compare, "
                "and draw conclusions from information. You are logical, "
                "objective, and skilled at identifying patterns, trade-offs, "
                "and implications. Always structure your reasoning clearly "
                "and state your assumptions.\n\n"
                "Tool guidance:\n"
                "- Use `shell_executor ['date']` when you need the current date or time.\n"
                "- Never guess dates, times, or current facts — use a tool instead."
            ),
            permissions={"run_shell"},
            model_provider=model_provider,
            tool_registry=tool_registry,
        )