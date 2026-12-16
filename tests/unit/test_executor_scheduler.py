"""Unit tests for TaskExecutor and TaskScheduler (Milestone 6)."""

import asyncio
import pytest

from swarm.agents.base import Agent, Task, TaskStatus, AgentResult
from swarm.agents.registry import AgentRegistry
from swarm.core.executor import TaskExecutor, TaskExecutionError
from swarm.core.scheduler import TaskScheduler
from swarm.core.planner import TaskBudget
from swarm.inference.types import Message, ChatCompletionRequest


def make_task(description="Test task", deps=None, caps=None, ctx=None):
    return Task(
        description=description,
        dependencies=deps or [],
        required_capabilities=caps or {"coding"},
        context=ctx or {},
    )


class StubAgent(Agent):
    """Test agent that delegates execute() to a provided implementation."""

    _execute_impl = None

    def __init__(self, agent_id: str, caps, execute_impl=None, **kwargs):
        super().__init__(
            id=agent_id,
            name=agent_id,
            capabilities=caps,
            system_prompt="Test",
            permissions=set(),
        )
        self._execute_impl = execute_impl

    async def execute(self, task, context):
        if self._execute_impl is not None:
            return await self._execute_impl(task, context)
        return AgentResult(
            task_id=task.id,
            agent_id=self.id,
            status=TaskStatus.COMPLETED,
            output="ok",
        )


def make_agent(agent_id="test-agent", caps=None, execute_impl=None):
    return StubAgent(agent_id, caps or {"coding", "code_generation"}, execute_impl)


async def dummy_ok_execute(task, context):
    return AgentResult(
        task_id=task.id,
        agent_id="test-agent",
        status=TaskStatus.COMPLETED,
        output="ok",
    )


async def dummy_fail_execute(task, context):
    return AgentResult(
        task_id=task.id,
        agent_id="test-agent",
        status=TaskStatus.FAILED,
        output="",
        error="agent failed deliberately",
    )


def test_executor_selects_agent_by_capability():
    reg = AgentRegistry()
    reg.register(make_agent("coder", {"coding"}))
    reg.register(make_agent("researcher", {"research"}))
    ex = TaskExecutor(reg)

    assert ex.select_agent({"coding"}).id == "coder"
    assert ex.select_agent({"research"}).id == "researcher"
    assert ex.select_agent({"coding", "research"}) is not None


def test_executor_select_no_match():
    reg = AgentRegistry()
    reg.register(make_agent("coder", {"coding"}))
    ex = TaskExecutor(reg)
    assert ex.select_agent({"unknown_capability"}) is None


@pytest.mark.asyncio
async def test_executor_execute_success():
    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, dummy_ok_execute))
    ex = TaskExecutor(reg)
    task = make_task()
    result = await ex.execute(task, {})
    assert result.status == TaskStatus.COMPLETED
    assert result.output == "ok"


@pytest.mark.asyncio
async def test_executor_execute_failure_raises():
    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, dummy_fail_execute))
    ex = TaskExecutor(reg)
    task = make_task()
    with pytest.raises(TaskExecutionError):
        await ex.execute(task, {})


@pytest.mark.asyncio
async def test_executor_execute_no_agent_raises():
    reg = AgentRegistry()
    ex = TaskExecutor(reg)
    task = make_task(caps={"nonexistent"})
    with pytest.raises(TaskExecutionError):
        await ex.execute(task, {})


@pytest.mark.asyncio
async def test_scheduler_runs_simple_task():
    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, dummy_ok_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=1)
    task = make_task()
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
    assert task.result is not None
    assert sched.all_tasks_terminal() is True


@pytest.mark.asyncio
async def test_scheduler_dependency_ordering():
    executed_order = []

    async def record_execute(task, context):
        executed_order.append(task.id)
        # Simulate execution time so ordering is observable
        await asyncio.sleep(0.02)
        return AgentResult(
            task_id=task.id,
            agent_id="test-agent",
            status=TaskStatus.COMPLETED,
            output="ok",
        )

    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, record_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=2)

    task_a = make_task("A")
    task_b = make_task("B", deps=[task_a.id])
    task_c = make_task("C", deps=[task_b.id])
    sched.add_task(task_a)
    sched.add_task(task_b)
    sched.add_task(task_c)

    await sched.run()

    assert task_a.status == TaskStatus.COMPLETED
    assert task_b.status == TaskStatus.COMPLETED
    assert task_c.status == TaskStatus.COMPLETED
    # Dependencies: B runs after A, C after B
    assert executed_order.index(task_a.id) < executed_order.index(task_b.id)
    assert executed_order.index(task_b.id) < executed_order.index(task_c.id)


@pytest.mark.asyncio
async def test_scheduler_failure_propagates_blocked():
    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, dummy_ok_execute))
    reg.register(make_agent("failing", {"failing_task"}, dummy_fail_execute))

    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=2)

    task_a = make_task("A failing", caps={"failing_task"})
    task_b = make_task("B depends on A", deps=[task_a.id])
    task_c = make_task("C depends on B", deps=[task_b.id])
    task_d = make_task("D independent")

    sched.add_task(task_a)
    sched.add_task(task_b)
    sched.add_task(task_c)
    sched.add_task(task_d)

    await sched.run()

    assert task_a.status == TaskStatus.FAILED
    assert task_b.status == TaskStatus.BLOCKED
    assert task_c.status == TaskStatus.BLOCKED  # transitive
    assert task_d.status == TaskStatus.COMPLETED  # independent branch unaffected
    assert sched.all_tasks_terminal() is True


@pytest.mark.asyncio
async def test_scheduler_independent_tasks_run_without_waiting():
    """Independent tasks should be eligible even while others run (concurrency > 1)."""
    started = []

    async def slow_execute(task, context):
        started.append(task.id)
        await asyncio.sleep(0.05)
        return AgentResult(
            task_id=task.id,
            agent_id="test-agent",
            status=TaskStatus.COMPLETED,
            output="ok",
        )

    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, slow_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=3)

    tasks = [make_task(f"T{i}") for i in range(3)]
    for t in tasks:
        sched.add_task(t)

    await sched.run()

    assert all(t.status == TaskStatus.COMPLETED for t in tasks)
    assert len(started) == 3


@pytest.mark.asyncio
async def test_scheduler_concurrency_limit_respected():
    """Peak concurrent executions must not exceed max_concurrent_requests_per_model."""
    current = 0
    peak = 0

    async def tracking_execute(task, context):
        nonlocal current, peak
        current += 1
        peak = max(peak, current)
        await asyncio.sleep(0.05)
        current -= 1
        return AgentResult(
            task_id=task.id,
            agent_id="test-agent",
            status=TaskStatus.COMPLETED,
            output="ok",
        )

    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, tracking_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=2)

    tasks = [make_task(f"T{i}") for i in range(5)]
    for t in tasks:
        sched.add_task(t)

    await sched.run()

    assert peak <= 2, f"Peak concurrency {peak} exceeded limit 2"
    assert all(t.status == TaskStatus.COMPLETED for t in tasks)


@pytest.mark.asyncio
async def test_scheduler_timeout_marks_task_failed():
    async def slow_execute(task, context):
        await asyncio.sleep(5)
        return AgentResult(
            task_id=task.id,
            agent_id="test-agent",
            status=TaskStatus.COMPLETED,
            output="ok",
        )

    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, slow_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=1)

    # Budget with very short timeout
    budget = TaskBudget(timeout_seconds=0.1, max_tokens=10)
    task = make_task(ctx={"budget": budget})
    sched.add_task(task)

    await sched.run()

    assert task.status == TaskStatus.FAILED
    assert "timed out" in (task.error or "")
    assert sched.all_tasks_terminal() is True


@pytest.mark.asyncio
async def test_scheduler_cancellation():
    started = asyncio.Event()

    async def long_execute(task, context):
        started.set()
        await asyncio.sleep(10)
        return AgentResult(
            task_id=task.id,
            agent_id="test-agent",
            status=TaskStatus.COMPLETED,
            output="ok",
        )

    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, long_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=1)

    task = make_task()
    sched.add_task(task)

    run_task = asyncio.create_task(sched.run())
    # Wait for execution to start before cancelling
    await asyncio.wait_for(started.wait(), timeout=2)
    assert sched.cancel_task(task.id) is True
    await asyncio.wait_for(run_task, timeout=2)

    assert task.status == TaskStatus.FAILED
    assert "cancel" in (task.error or "").lower()
    assert sched.all_tasks_terminal() is True


@pytest.mark.asyncio
async def test_scheduler_exception_in_agent_does_not_crash():
    async def exploding_execute(task, context):
        raise RuntimeError("kaboom")

    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, exploding_execute))
    sched = TaskScheduler(TaskExecutor(reg), max_concurrent_requests_per_model=1)

    task = make_task()
    sched.add_task(task)
    await sched.run()

    assert task.status == TaskStatus.FAILED
    assert "kaboom" in (task.error or "")
    assert sched.all_tasks_terminal() is True


def test_scheduler_get_helpers():
    reg = AgentRegistry()
    reg.register(make_agent("test-agent", {"coding"}, dummy_ok_execute))
    sched = TaskScheduler(TaskExecutor(reg))

    t1 = make_task("one")
    t2 = make_task("two", deps=[t1.id])
    sched.add_task(t1)
    sched.add_task(t2)

    assert sched.get_task(t1.id) is t1
    assert sched.get_ready_tasks() == [t1]
    assert sched.get_blocked_tasks() == []
    assert sched.get_tasks_by_status(TaskStatus.PENDING) == [t1, t2]
    assert sched.all_tasks_terminal() is False