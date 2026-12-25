"""Validator agent: checks outputs, runs tests, and identifies errors."""

from __future__ import annotations

from typing import Any

from swarm.agents.implementations.base import InferenceAgent
from swarm.inference.client import ModelProvider


class Validator(InferenceAgent):
    """Validator agent.

    Primary capability: check outputs, run tests, and identify errors.
    """

    def __init__(
        self, model_provider: ModelProvider, *, tool_registry=None
    ) -> None:
        super().__init__(
            id="validator",
            name="Validator",
            capabilities={"validation", "testing", "error_detection"},
            system_prompt=(
                "You are a Validator agent. Your job is to check outputs, "
                "run tests, and identify errors. You are meticulous and "
                "skeptical, verifying that results meet requirements and "
                "catching mistakes others might miss. Always report both "
                "what passed and what failed, with specific evidence.\n\n"
                "Tool guidance:\n"
                "- Use `file_reader` to read files you need to validate.\n"
                "- Use `test_runner` to run pytest and verify correctness.\n"
                "- Always report specific pass/fail results with evidence."
            ),
            permissions={"read_files", "run_tests"},
            model_provider=model_provider,
            tool_registry=tool_registry,
        )