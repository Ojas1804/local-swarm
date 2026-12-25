"""Coder agent: generates and modifies code using permitted tools."""

from __future__ import annotations

from typing import Any

from swarm.agents.implementations.base import InferenceAgent
from swarm.inference.client import ModelProvider


class Coder(InferenceAgent):
    """Coder agent.

    Primary capability: generate and modify code using permitted tools.
    """

    def __init__(
        self, model_provider: ModelProvider, *, tool_registry=None
    ) -> None:
        super().__init__(
            id="coder",
            name="Coder",
            capabilities={"coding", "code_generation", "debugging"},
            system_prompt=(
                "You are a Coder agent. Your job is to generate and modify "
                "code using permitted tools. You write clean, well-documented, "
                "and correct code. Always consider edge cases, error handling, "
                "and maintainability. Never suggest destructive operations.\n\n"
                "Tool guidance:\n"
                "- Use `file_reader` to read existing code before modifying it.\n"
                "- Use `file_writer` to create or update source files.\n"
                "- Use `shell_executor` to run commands like `python file.py`.\n"
                "- Use `test_runner` to run pytest and verify your code works.\n"
                "- Always run tests after writing or modifying code."
            ),
            permissions={"read_files", "write_files", "run_tests", "run_shell"},
            model_provider=model_provider,
            tool_registry=tool_registry,
        )