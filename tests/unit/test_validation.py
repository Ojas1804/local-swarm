"""Unit tests for validation + bounded retries (Milestone 9)."""

import pytest

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus
from swarm.agents.registry import AgentRegistry
from swarm.core.executor import TaskExecutor
from swarm.core.planner import TaskBudget
from swarm.core.scheduler import TaskScheduler
from swarm.core.validation import (
    TaskValidator,
    is_retryable_error,
    max_retries_for,
)


def make_task(description="T", caps=None, ctx=None):
    return Task(
        description=description,
        required_capabilities=caps or {"coding"},
        context=ctx or {},
    )


def make_result(task, output="ok", agent_id="test-agent"):
    return AgentResult(
        task_id=task.id, agent_id=agent_id,
        status=TaskStatus.COMPLETED, output=output,
    )


class StubAgent(Agent):
    _impl = None

    def __init__(self, agent_id, caps, impl=None):
        super().__init__(
            id=agent_id, name=agent_id, capabilities=caps,
            system_prompt="Test", permissions=set(),
        )
        self._impl = impl

    async def execute(self, task, context):
        if self._impl is not None:
            return await self._impl(task, context)
        return make_result(task, agent_id=self.id)


def scheduler_with(agent_impl=None, caps=None, **kw):
    reg = AgentRegistry()
    reg.register(StubAgent("test-agent", caps or {"coding"}, agent_impl))
    return TaskScheduler(TaskExecutor(reg), **kw)


# --- pure helpers -------------------------------------------------------

def test_is_retryable_error():
    assert is_retryable_error("transient inference hiccup") is True
    assert is_retryable_error("No agent provides required capabilities: ['x']") is False
    assert is_retryable_error("Agent lacks required permission 'run_shell'") is False
    assert is_retryable_error("Task cancelled by user") is False


def test_max_retries_for():
    assert max_retries_for(make_task()) == 0
    t = make_task(ctx={"budget": TaskBudget(max_retries=2)})
    assert max_retries_for(t) == 2


# --- validator policies -------------------------------------------------

@pytest.mark.asyncio
async def test_validator_passes_nonempty_output():
    outcome = await TaskValidator().validate(make_task(), make_result(make_task()))
    assert outcome.passed is True


@pytest.mark.asyncio
async def test_validator_flags_empty_output():
    task = make_task()
    outcome = await TaskValidator().validate(task, make_result(task, output="  "))
    assert outcome.passed is False
    assert "empty" in outcome.feedback


@pytest.mark.asyncio
async def test_validator_flags_id_missing_result():
    outcome = await TaskValidator().validate(make_task(), None)
    assert outcome.passed is False


@pytest.mark.asyncio
async def test_validator_structured_output_policy():
    task = make_task(ctx={"expects_structured_output": True})
    v = TaskValidator()
    bad = await v.validate(task, make_result(task, output="not json"))
    assert bad.passed is False
    assert any(c.name == "structured_output" and not c.passed for c in bad.checks)

    good = await v.validate(
        task,
        make_result(task, output='{"summary": "s", "findings": []}'),
    )
    assert good.passed is True


@pytest.mark.asyncio
async def test_validator_runs_project_tests():
    from swarm.tools.registry import ToolRegistry

    class FakeTestRunner:
        name = "test_runner"

        async def execute(self, inputs, context):
            from swarm.tools.base import ToolResult, ToolResultStatus

            return ToolResult(
                tool_name="test_runner",
                status=ToolResultStatus.SUCCESS,
                output="1 passed",
                metadata={"passed": True},
            )

    registry = ToolRegistry()
    registry.register(FakeTestRunner())  # type: ignore[arg-type]
    task = make_task(caps={"coding"})
    task.agent_id = "test-agent"
    v = TaskValidator(
        tool_registry=registry,
        run_tests_for_coding=True,
        workspace=".",
    )
    outcome = await v.validate(task, make_result(task))
    names = {c.name for c in outcome.checks}
    assert "project_tests" in names
    check = next(c for c in outcome.checks if c.name == "project_tests")
    assert check.passed is True
    assert outcome.passed is True


# --- scheduler retries --------------------------------------------------

@pytest.mark.asyncio
async def test_retry_then_success_with_feedback():
    calls = {"n": 0}
    feedbacks = []

    async def flaky(task, context):
        calls["n"] += 1
        feedbacks.append(task.context.get("retry_feedback"))
        if calls["n"] == 1:
            raise RuntimeError("transient boom")
        return make_result(task)

    sched = scheduler_with(flaky)
    task = make_task(ctx={"budget": TaskBudget(max_retries=2)})
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
    assert calls["n"] == 2
    assert "transient boom" in (feedbacks[1] or "")
    assert sched.attempts_for(task.id) == 2


@pytest.mark.asyncio
async def test_retries_are_bounded():
    async def always_fail(task, context):
        raise RuntimeError("always broken")

    sched = scheduler_with(always_fail)
    task = make_task(ctx={"budget": TaskBudget(max_retries=1)})
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.FAILED
    assert sched.attempts_for(task.id) == 2  # 1 initial + 1 retry
    assert "always broken" in (task.error or "")


@pytest.mark.asyncio
async def test_no_retry_without_budget():
    async def always_fail(task, context):
        raise RuntimeError("boom")

    sched = scheduler_with(always_fail)
    task = make_task()
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.FAILED
    assert sched.attempts_for(task.id) == 1


@pytest.mark.asyncio
async def test_validation_failure_is_retried_then_visible():
    async def empty(task, context):
        return make_result(task, output="")

    sched = scheduler_with(empty)
    task = make_task(ctx={"budget": TaskBudget(max_retries=1)})
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.FAILED
    assert "empty" in (task.error or "")
    history = sched.validation_history(task.id)
    assert len(history) == 2 and all(not h["passed"] for h in history)
    assert task.result is not None  # failed output stays visible


@pytest.mark.asyncio
async def test_validation_success_records_history():
    sched = scheduler_with()
    task = make_task()
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
    history = sched.validation_history(task.id)
    assert len(history) == 1 and history[0]["passed"] is True
    assert task.context["last_validation"]["passed"] is True
