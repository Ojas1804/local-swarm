"""Unit tests for the agent foundation."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus
from swarm.agents.context import AgentContext
from swarm.agents.implementations.base import InferenceAgent
from swarm.agents.implementations.coder import Coder
from swarm.agents.implementations.reasoner import Reasoner
from swarm.agents.implementations.researcher import Researcher
from swarm.agents.implementations.validator import Validator
from swarm.agents.registry import AgentRegistry
from swarm.inference.client import ModelProvider


def test_task_creation():
    """A Task can be created with required fields."""
    task = Task(description="Analyze the data", required_capabilities={"analysis"})
    assert task.id
    assert task.description == "Analyze the data"
    assert task.required_capabilities == {"analysis"}
    assert task.status == TaskStatus.PENDING
    assert task.agent_id is None
    assert task.result is None


def test_task_with_context():
    """A Task can carry context data."""
    task = Task(
        description="Summarize findings",
        context={"source": "web", "query": "climate change"},
    )
    assert task.context == {"source": "web", "query": "climate change"}


def test_agent_result_creation():
    """An AgentResult captures task, agent, status, and output."""
    result = AgentResult(
        task_id="task-1",
        agent_id="agent-1",
        status=TaskStatus.COMPLETED,
        output="The answer is 42.",
    )
    assert result.task_id == "task-1"
    assert result.agent_id == "agent-1"
    assert result.status == TaskStatus.COMPLETED
    assert result.output == "The answer is 42."
    assert result.error is None


def test_agent_result_failure():
    """An AgentResult can represent a failed execution."""
    result = AgentResult(
        task_id="task-2",
        agent_id="agent-2",
        status=TaskStatus.FAILED,
        output="",
        error="Model timeout",
    )
    assert result.status == TaskStatus.FAILED
    assert result.error == "Model timeout"


# ------------------------------------------------------------------
# Agent interface
# ------------------------------------------------------------------


def test_agent_base_properties():
    """An Agent has id, name, capabilities, system_prompt, permissions."""
    agent = Agent(
        id="test-agent",
        name="Test Agent",
        capabilities={"test"},
        system_prompt="You are a test agent.",
        permissions={"read"},
    )
    assert agent.id == "test-agent"
    assert agent.name == "Test Agent"
    assert agent.capabilities == {"test"}
    assert agent.system_prompt == "You are a test agent."
    assert agent.permissions == {"read"}


def test_agent_execute_not_implemented():
    """The base Agent.execute() raises NotImplementedError."""
    agent = Agent(
        id="base-agent",
        name="Base",
        capabilities=set(),
    )
    task = Task(description="Do something")
    import asyncio

    with pytest.raises(NotImplementedError):
        asyncio.run(agent.execute(task, {}))


# ------------------------------------------------------------------
# Agent implementations
# ------------------------------------------------------------------


def test_researcher_agent():
    """Researcher has expected id, capabilities, permissions."""
    provider = MagicMock(spec=ModelProvider)
    agent = Researcher(model_provider=provider)
    assert agent.id == "researcher"
    assert agent.name == "Researcher"
    assert "research" in agent.capabilities
    assert "information_gathering" in agent.capabilities
    assert "read_files" in agent.permissions
    assert "web_search" in agent.permissions
    assert agent.system_prompt


def test_reasoner_agent():
    """Reasoner has expected id, capabilities, permissions."""
    provider = MagicMock(spec=ModelProvider)
    agent = Reasoner(model_provider=provider)
    assert agent.id == "reasoner"
    assert "analysis" in agent.capabilities
    assert "reasoning" in agent.capabilities
    assert agent.permissions == {"run_shell"}


def test_coder_agent():
    """Coder has expected id, capabilities, permissions."""
    provider = MagicMock(spec=ModelProvider)
    agent = Coder(model_provider=provider)
    assert agent.id == "coder"
    assert "coding" in agent.capabilities
    assert "code_generation" in agent.capabilities
    assert "write_files" in agent.permissions
    assert "run_tests" in agent.permissions


def test_validator_agent():
    """Validator has expected id, capabilities, permissions."""
    provider = MagicMock(spec=ModelProvider)
    agent = Validator(model_provider=provider)
    assert agent.id == "validator"
    assert "validation" in agent.capabilities
    assert "testing" in agent.capabilities
    assert "run_tests" in agent.permissions
    assert "read_files" in agent.permissions


# ------------------------------------------------------------------
# Agent context
# ------------------------------------------------------------------


def test_agent_context():
    """AgentContext holds task and agent info."""
    ctx = AgentContext(
        task_id="task-1",
        agent_id="agent-1",
        system_prompt="You are helpful.",
        task_description="Summarize this",
        task_data={"key": "value"},
    )
    assert ctx.task_id == "task-1"
    assert ctx.agent_id == "agent-1"
    assert ctx.get("key") == "value"
    assert ctx.get("missing", "default") == "default"
    d = ctx.to_dict()
    assert d["task_id"] == "task-1"


# ------------------------------------------------------------------
# Agent registry
# ------------------------------------------------------------------


def test_registry_register_and_get():
    """Agents can be registered and retrieved by ID."""
    registry = AgentRegistry()
    provider = MagicMock(spec=ModelProvider)
    agent = Researcher(model_provider=provider)
    registry.register(agent)
    assert registry.get("researcher") is agent


def test_registry_select_by_capability():
    """The registry can select an agent by capability."""
    registry = AgentRegistry()
    provider = MagicMock(spec=ModelProvider)
    researcher = Researcher(model_provider=provider)
    reasoner = Reasoner(model_provider=provider)
    registry.register(researcher)
    registry.register(reasoner)

    selected = registry.select_by_capability("research")
    assert selected is not None
    assert selected.id == "researcher"

    selected = registry.select_by_capability("reasoning")
    assert selected is not None
    assert selected.id == "reasoner"

    assert registry.select_by_capability("nonexistent") is None


def test_registry_has_capability():
    """has_capability reports whether any agent provides a capability."""
    registry = AgentRegistry()
    provider = MagicMock(spec=ModelProvider)
    registry.register(Researcher(model_provider=provider))
    assert registry.has_capability("research") is True
    assert registry.has_capability("coding") is False


def test_registry_capabilities():
    """capabilities() returns all capabilities across registered agents."""
    registry = AgentRegistry()
    provider = MagicMock(spec=ModelProvider)
    registry.register(Researcher(model_provider=provider))
    registry.register(Coder(model_provider=provider))
    caps = registry.capabilities()
    assert "research" in caps
    assert "coding" in caps


# ------------------------------------------------------------------
# Agent execution with mocked provider
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_execute_success():
    """An agent executes a task successfully with a mocked provider."""
    provider = MagicMock(spec=ModelProvider)
    provider.generate = AsyncMock(return_value="The capital is Paris.")
    provider.last_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    agent = Researcher(model_provider=provider)
    task = Task(
        description="What is the capital of France?",
        required_capabilities={"research"},
    )

    result = await agent.execute(task, {})

    assert result.status == TaskStatus.COMPLETED
    assert result.output == "The capital is Paris."
    assert result.agent_id == "researcher"
    assert result.task_id == task.id
    provider.generate.assert_called_once()


@pytest.mark.asyncio
async def test_agent_execute_failure():
    """An agent returns a FAILED result when the provider errors."""
    provider = MagicMock(spec=ModelProvider)
    provider.generate = AsyncMock(side_effect=RuntimeError("Model overload"))

    agent = Researcher(model_provider=provider)
    task = Task(description="Do research")

    result = await agent.execute(task, {})

    assert result.status == TaskStatus.FAILED
    assert result.output == ""
    assert "Model overload" in result.error
    assert result.agent_id == "researcher"


# ------------------------------------------------------------------
# Multiple agents share the same provider
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agents_share_provider():
    """Two agents can use the same ModelProvider instance."""
    provider = MagicMock(spec=ModelProvider)
    provider.generate = AsyncMock(return_value="Done")
    provider.last_usage = None

    researcher = Researcher(model_provider=provider)
    reasoner = Reasoner(model_provider=provider)

    task1 = Task(description="Research task", required_capabilities={"research"})
    task2 = Task(description="Reasoning task", required_capabilities={"reasoning"})

    result1 = await researcher.execute(task1, {})
    result2 = await reasoner.execute(task2, {})

    assert result1.status == TaskStatus.COMPLETED
    assert result2.status == TaskStatus.COMPLETED
    assert result1.agent_id == "researcher"
    assert result2.agent_id == "reasoner"
    assert provider.generate.call_count == 2


@pytest.mark.asyncio
async def test_agent_contexts_remain_independent():
    """Each agent's context is independent even with shared provider."""
    provider = MagicMock(spec=ModelProvider)
    provider.generate = AsyncMock(return_value="Response")
    provider.last_usage = None

    agent_a = Researcher(model_provider=provider)
    agent_b = Coder(model_provider=provider)

    task_a = Task(description="Task A", context={"topic": "climate"})
    task_b = Task(description="Task B", context={"language": "python"})

    await agent_a.execute(task_a, {})
    await agent_b.execute(task_b, {})

    call_args = provider.generate.call_args_list
    assert len(call_args) == 2
    first_system = call_args[0][0][0][0]["content"]
    second_system = call_args[1][0][0][0]["content"]
    assert "Researcher" in first_system or "research" in first_system.lower()
    assert "Coder" in second_system or "code" in second_system.lower()