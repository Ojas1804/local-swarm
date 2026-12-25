"""Unit tests for the Tool system (Milestone 8)."""

import pytest

from swarm.tools.base import ToolContext, ToolResultStatus
from swarm.tools.implementations import (
    ShellExecutorTool,
    TestRunnerTool,
    WebSearchTool,
)
from swarm.tools.registry import (
    build_default_registry,
    permissions_for_agent,
)
from swarm.agents.base import Task
from swarm.agents.implementations.coder import Coder
from swarm.agents.implementations.base import parse_tool_calls
from swarm.inference.client import ModelProvider
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "hello.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "sub").mkdir(exist_ok=True)
    return tmp_path


def ctx(agent="coder", permissions=None, workspace=None, approved=False):
    return ToolContext(
        agent_id=agent,
        task_id="task-1",
        permissions=permissions or set(),
        workspace=str(workspace) if workspace else None,
        approved=approved,
    )


# ----------------------------------------------------------------------
# Registry + permission model
# ----------------------------------------------------------------------

def test_default_registry_has_builtin_tools():
    reg = build_default_registry()
    names = {t.name for t in reg.list_tools()}
    assert names == {
        "file_reader",
        "file_writer",
        "file_deleter",
        "shell_executor",
        "test_runner",
        "web_search",
    }


def test_default_permissions_match_agents():
    assert permissions_for_agent("coder") == {
        "read_files", "write_files", "run_tests", "run_shell"
    }
    assert permissions_for_agent("researcher") == {"read_files", "web_search"}
    assert permissions_for_agent("reasoner") == set()
    assert permissions_for_agent("validator") == {"read_files", "run_tests"}
    assert permissions_for_agent("unknown") == set()


@pytest.mark.asyncio
async def test_unregistered_tool_is_denied(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call("rm_rf", {}, ctx(permissions={"run_shell"}))
    assert result.status == ToolResultStatus.DENIED
    assert "not registered" in (result.error or "")


@pytest.mark.asyncio
async def test_permission_denied_and_logged(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call(
        "file_reader", {"path": "hello.txt"}, ctx(permissions=set())
    )
    assert result.status == ToolResultStatus.DENIED
    assert "lacks required permission" in (result.error or "")
    assert len(reg.logs) == 1
    assert reg.logs[0].status == ToolResultStatus.DENIED


@pytest.mark.asyncio
async def test_allowed_tools_for_permissions(workspace):
    reg = build_default_registry(str(workspace))
    allowed = {t.name for t in reg.allowed_tools_for({"read_files"})}


# ----------------------------------------------------------------------
# File reader / writer: confinement + approval
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_file_reader_success(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call(
        "file_reader", {"path": "hello.txt"},
        ctx(permissions={"read_files"}, workspace=workspace),
    )
    assert result.ok
    assert "hello world" in result.output


@pytest.mark.asyncio
async def test_file_reader_escape_rejected(workspace, tmp_path):
    reg = build_default_registry(str(workspace))
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    result = await reg.call(
        "file_reader",
        {"path": "../outside.txt"},
        ctx(permissions={"read_files"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.ERROR
    assert "escapes the workspace" in (result.error or "")


@pytest.mark.asyncio
async def test_file_reader_missing_input_rejected(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call(
        "file_reader", {}, ctx(permissions={"read_files"}, workspace=workspace)
    )
    assert result.status == ToolResultStatus.ERROR
    assert "Invalid inputs" in (result.error or "")


@pytest.mark.asyncio
async def test_file_reader_unknown_input_rejected(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call(
        "file_reader",
        {"path": "hello.txt", "evil": 1},
        ctx(permissions={"read_files"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.ERROR


@pytest.mark.asyncio
async def test_file_writer_creates_new_file(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call(
        "file_writer",
        {"path": "new.txt", "content": "fresh"},
        ctx(permissions={"write_files"}, workspace=workspace),
    )
    assert result.ok
    assert (workspace / "new.txt").read_text(encoding="utf-8") == "fresh"


@pytest.mark.asyncio
async def test_file_writer_overwrite_requires_approval(workspace):
    reg = build_default_registry(str(workspace))
    result = await reg.call(
        "file_writer",
        {"path": "hello.txt", "content": "changed"},
        ctx(permissions={"write_files"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.ERROR
    assert "requires approval" in (result.error or "")
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hello world"

    approved = await reg.call(
        "file_writer",
        {"path": "hello.txt", "content": "changed"},
        ctx(permissions={"write_files"}, workspace=workspace, approved=True),
    )
    assert approved.ok
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "changed"


@pytest.mark.asyncio
async def test_file_deleter_requires_approval(workspace):
    reg = build_default_registry(str(workspace))
    denied = await reg.call(
        "file_deleter",
        {"path": "hello.txt"},
        ctx(permissions={"write_files"}, workspace=workspace),
    )
    assert denied.status == ToolResultStatus.DENIED
    assert (workspace / "hello.txt").exists()

    ok = await reg.call(
        "file_deleter",
        {"path": "hello.txt"},
        ctx(permissions={"write_files"}, workspace=workspace, approved=True),
    )
    assert ok.ok
    assert not (workspace / "hello.txt").exists()


# ----------------------------------------------------------------------
# Shell executor: argv-only, allowlist, timeout
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_shell_executor_runs_allowlisted_command(workspace):
    tool = ShellExecutorTool(workspace_root=str(workspace))
    result = await tool.execute(
        {"command": ["echo", "hi"]},
        ctx(permissions={"run_shell"}, workspace=workspace),
    )
    assert result.ok
    assert "hi" in result.output


@pytest.mark.asyncio
async def test_shell_executor_rejects_shell_string(workspace):
    tool = ShellExecutorTool(workspace_root=str(workspace))
    result = await tool.execute(
        {"command": "echo hi; rm -rf /"},
        ctx(permissions={"run_shell"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.ERROR
    assert "argv list" in (result.error or "")


@pytest.mark.asyncio
async def test_shell_executor_rejects_non_allowlisted(workspace):
    tool = ShellExecutorTool(workspace_root=str(workspace))
    result = await tool.execute(
        {"command": ["curl", "http://evil.example"]},
        ctx(permissions={"run_shell"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.ERROR
    assert "not in the allowlist" in (result.error or "")


@pytest.mark.asyncio
async def test_shell_executor_rejects_shell_metachars(workspace):
    tool = ShellExecutorTool(workspace_root=str(workspace))
    result = await tool.execute(
        {"command": ["echo", "a; rm -rf /"]},
        ctx(permissions={"run_shell"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.ERROR
    assert "forbidden shell syntax" in (result.error or "")


@pytest.mark.asyncio
async def test_shell_executor_timeout(workspace):
    tool = ShellExecutorTool(workspace_root=str(workspace), timeout_seconds=0.2)
    # ``sleep`` is allowlisted in the test only; no metacharacters used.
    tool.allowed_executables = tool.allowed_executables | {"sleep"}
    result = await tool.execute(
        {"command": ["sleep", "5"]},
        ctx(permissions={"run_shell"}, workspace=workspace),
    )
    assert result.status == ToolResultStatus.TIMEOUT


# ----------------------------------------------------------------------
# Test runner + web search
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_test_runner_requires_permission(workspace):
    tool = TestRunnerTool(workspace_root=str(workspace))
    result = await tool.execute({}, ctx(permissions=set(), workspace=workspace))
    assert result.status == ToolResultStatus.DENIED


@pytest.mark.asyncio
async def test_web_search_enabled_by_default(workspace):
    tool = WebSearchTool()
    assert tool.enabled is True
    result = await tool.execute(
        {"query": "anything"}, ctx(permissions={"web_search"}, workspace=workspace)
    )
    # Enabled but no provider configured -> NotImplementedError
    assert result.status == ToolResultStatus.ERROR
    assert "not configured" in (result.error or "")


# ----------------------------------------------------------------------
# Agent tool-call loop
# ----------------------------------------------------------------------

def test_parse_tool_calls_fenced():
    text = (
        'Sure:\n```json\n{"tool_calls": [{"tool": "file_reader", '
        '"inputs": {"path": "a.txt"}}]}\n```'
    )
    calls = parse_tool_calls(text)
    assert calls == [{"tool": "file_reader", "inputs": {"path": "a.txt"}}]


def test_parse_tool_calls_plain_text():
    assert parse_tool_calls("just an answer, no tools") == []


def test_parse_tool_calls_malformed_skipped():
    text = '{"tool_calls": [{"bad": 1}, {"tool": "x", "inputs": "nope"}]}'
    calls = parse_tool_calls(text)
    assert calls == [{"tool": "x", "inputs": {}}]


def _mock_provider(outputs):
    provider = MagicMock(spec=ModelProvider)
    provider.generate = AsyncMock(side_effect=list(outputs))
    provider.last_usage = {
        "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3
    }
    return provider


@pytest.mark.asyncio
async def test_agent_executes_tool_then_answers(workspace):
    reg = build_default_registry(str(workspace))
    provider = _mock_provider([
        '{"tool_calls": [{"tool": "file_reader", "inputs": {"path": "hello.txt"}}]}',
        "The file says hello world.",
    ])
    agent = Coder(model_provider=provider, tool_registry=reg)
    result = await agent.execute(
        Task(description="read hello.txt", required_capabilities={"coding"}),
        {"workspace": str(workspace)},
    )
    assert result.status.value == "completed"
    assert "hello world" in result.output
    assert result.metadata["tool_calls"] == ["file_reader"]
    assert len(reg.logs) == 1
    assert reg.logs[0].status == ToolResultStatus.SUCCESS


@pytest.mark.asyncio
async def test_agent_tool_loop_is_bounded(workspace):
    reg = build_default_registry(str(workspace))
    always = (
        '{"tool_calls": [{"tool": "file_reader", '
        '"inputs": {"path": "hello.txt"}}]}'
    )
    provider = _mock_provider([always] * 10)
    agent = Coder(model_provider=provider, tool_registry=reg)
    agent.max_tool_rounds = 2
    result = await agent.execute(
        Task(description="loop forever", required_capabilities={"coding"}),
        {"workspace": str(workspace)},
    )
    assert result.status.value == "completed"
    # 1 initial + 2 tool rounds = 3 generate calls; 2 logged tool calls.
    assert provider.generate.await_count == 3
    assert len(reg.logs) == 2


@pytest.mark.asyncio
async def test_agent_without_registry_skips_tools(workspace):
    provider = _mock_provider(["plain answer"])
    agent = Coder(model_provider=provider)
    result = await agent.execute(
        Task(description="answer", required_capabilities={"coding"}), {}
    )
    assert result.output == "plain answer"
    assert "tool_calls" not in result.metadata