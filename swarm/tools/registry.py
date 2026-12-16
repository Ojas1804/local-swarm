"""Tool registry and per-agent tool permissions.

Agents can only access registered, permitted tools: the registry
dispatches calls only to registered tools, and permission enforcement
happens in ``Tool.execute`` (see ``swarm.tools.base``).
"""

from __future__ import annotations

from typing import Any, Optional

from swarm.tools.base import Tool, ToolCallLogEntry, ToolContext, ToolResult
from swarm.tools.implementations import (
    FileDeleterTool,
    FileReaderTool,
    FileWriterTool,
    ShellExecutorTool,
    TestRunnerTool,
    WebSearchTool,
)


class ToolRegistry:
    """Registry of available tools with call logging."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self.logs: list[ToolCallLogEntry] = []

    def register(self, tool: Tool) -> None:
        """Register a tool (replaces any tool with the same name)."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def has(self, name: str) -> bool:
        return name in self._tools

    def allowed_tools_for(self, permissions: set[str]) -> list[Tool]:
        """Tools the given permission set may invoke."""
        return [t for t in self._tools.values() if t.permission in permissions]

    async def call(
        self,
        tool_name: str,
        inputs: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        """Dispatch a tool call, enforcing registration + permissions.

        Unregistered tools are denied. Every call (success, error, or
        denial) is recorded in ``self.logs``.
        """
        tool = self._tools.get(tool_name)
        if tool is None:
            result = ToolResult(
                tool_name=tool_name,
                status="denied",  # type: ignore[arg-type]
                error=f"tool '{tool_name}' is not registered",
            )
        else:
            result = await tool.execute(inputs, context)
        self.logs.append(
            ToolCallLogEntry(
                tool_name=tool_name,
                agent_id=context.agent_id,
                task_id=context.task_id,
                inputs=dict(inputs or {}),
                status=result.status,
                error=result.error,
            )
        )
        return result

    def default_tools(self, workspace_root: Optional[str] = None) -> None:
        """Register the built-in tools."""
        for tool in (
            FileReaderTool(workspace_root=workspace_root),
            FileWriterTool(workspace_root=workspace_root),
            FileDeleterTool(workspace_root=workspace_root),
            ShellExecutorTool(workspace_root=workspace_root),
            TestRunnerTool(workspace_root=workspace_root),
            WebSearchTool(),
        ):
            self.register(tool)


# Default tool permissions per built-in agent. Kept in sync with the
# ``permissions`` each agent class declares (single source of truth is
# the agent classes; this map mirrors it for registry-only consumers).
# Least privilege: researchers read/search (disabled by default);
# reasoners have no tools; coders read/write/test/shell; validators
# test/read.
DEFAULT_AGENT_TOOL_PERMISSIONS: dict[str, set[str]] = {
    "researcher": {"read_files", "web_search"},
    "reasoner": set(),
    "coder": {"read_files", "write_files", "run_tests", "run_shell"},
    "validator": {"read_files", "run_tests"},
}


def build_default_registry(workspace_root: Optional[str] = None) -> ToolRegistry:
    """Create a registry pre-loaded with the built-in tools."""
    registry = ToolRegistry()
    registry.default_tools(workspace_root=workspace_root)
    return registry


def permissions_for_agent(agent_id: str) -> set[str]:
    """Default tool permissions for a built-in agent id (empty if unknown)."""
    return set(DEFAULT_AGENT_TOOL_PERMISSIONS.get(agent_id, set()))
