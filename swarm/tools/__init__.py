"""Tool system: interface, registry, permissions, built-in implementations."""

from swarm.tools.base import (
    Tool,
    ToolCallLogEntry,
    ToolCategory,
    ToolContext,
    ToolResult,
    ToolResultStatus,
)
from swarm.tools.implementations import (
    FileDeleterTool,
    FileReaderTool,
    FileWriterTool,
    ShellExecutorTool,
    TestRunnerTool,
    WebSearchTool,
)
from swarm.tools.registry import (
    DEFAULT_AGENT_TOOL_PERMISSIONS,
    ToolRegistry,
    build_default_registry,
    permissions_for_agent,
)

__all__ = [
    "DEFAULT_AGENT_TOOL_PERMISSIONS",
    "FileDeleterTool",
    "FileReaderTool",
    "FileWriterTool",
    "ShellExecutorTool",
    "TestRunnerTool",
    "Tool",
    "ToolCallLogEntry",
    "ToolCategory",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "ToolResultStatus",
    "WebSearchTool",
    "build_default_registry",
    "permissions_for_agent",
]
