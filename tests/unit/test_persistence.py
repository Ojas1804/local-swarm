"""Unit tests for SQLite persistence/memory (Milestone 10)."""

import pytest

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus
from swarm.agents.registry import AgentRegistry
from swarm.core.executor import TaskExecutor
from swarm.core.planner import TaskBudget
from swarm.core.scheduler import TaskScheduler
from swarm.memory.store import SwarmStore


@pytest.fixture()
def store(tmp_path):
    s = SwarmStore(tmp_path / "swarm.db").connect()
    yield s
    s.close()


def make_task(description="T", caps=None, ctx=None):
    return Task(
        description=description,
        required_capabilities=caps or {"coding"},
        context=ctx or {},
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
        return AgentResult(
            task_id=task.id, agent_id=self.id,
            status=TaskStatus.COMPLETED, output="done",
        )


# --- store CRUD ---------------------------------------------------------

def test_request_lifecycle(store):
    store.start_request("req-1", "hello world", category="general")
    req = store.get_request("req-1")
    assert req["status"] == "running"
    assert req["category"] == "general"

    store.finish_request("req-1", "completed", duration_seconds=1.25,
                         metadata={"tokens": 42})
    req = store.get_request("req-1")
    assert req["status"] == "completed"
    assert req["completed_at"] is not None
    assert req["duration_seconds"] == 1.25
    assert store.list_requests()[0]["id"] == "req-1"


def test_output_preview_is_bounded(store):
    task = make_task()
    task.status = TaskStatus.COMPLETED
    task.result = AgentResult(
        task_id=task.id, agent_id="a", status=TaskStatus.COMPLETED,
        output="x" * 5000,
    )
    store.upsert_task(task, attempts=1)
    rows = store.list_tasks()
    assert len(rows[0]["output_preview"]) <= 500


def test_tool_calls_recorded(store):
    store.record_tool_call(
        tool_name="file_reader", status="success", agent_id="coder",
        task_id="t1", request_id="r1", inputs={"path": "a.txt"},
    )
    rows = store.list_tool_calls()
    assert rows[0]["tool_name"] == "file_reader"
    assert rows[0]["status"] == "success"
    assert store.list_tool_calls(task_id="t1")[0]["agent_id"] == "coder"


def test_preferences_roundtrip(store):
    store.set_preference("theme", {"dark": True})
    assert store.get_preference("theme") == {"dark": True}
    assert store.get_preference("missing", "fallback") == "fallback"


def test_mark_interrupted_recovers_stale_work(store):
    store.start_request("req-live", "in flight")
    store.finish_request("req-live", "running")  # still running
    task = make_task()
    task.status = TaskStatus.RUNNING
    store.upsert_task(task)
    done = make_task("done")
    done.status = TaskStatus.COMPLETED
    store.upsert_task(done)

    n = store.mark_interrupted()
    assert n >= 1
    assert store.get_request("req-live")["status"] == "interrupted"
    statuses = {t["id"]: t["status"] for t in store.list_tasks()}
    assert statuses[task.id] == "interrupted"
    assert statuses[done.id] == "completed"


def test_store_survives_reopen(tmp_path):
    path = tmp_path / "swarm.db"
    s = SwarmStore(path).connect()
    s.start_request("r1", "persist me")
    s.close()
    s2 = SwarmStore(path).connect()
    assert s2.get_request("r1")["prompt"] == "persist me"
    s2.close()


def test_persistence_config_defaults():
    from swarm.config.loader import SwarmConfig

    cfg = SwarmConfig.model_validate({"model": {"id": "m/test"}})
    assert cfg.persistence.enabled is True
    assert cfg.persistence.path == "data/swarm.db"


# --- scheduler write-through --------------------------------------------

@pytest.mark.asyncio
async def test_scheduler_persists_task_lifecycle(store):
    reg = AgentRegistry()
    reg.register(StubAgent("test-agent", {"coding"}))
    sched = TaskScheduler(
        TaskExecutor(reg), store=store, request_id="req-42"
    )
    task = make_task()
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
    rows = store.list_tasks(request_id="req-42")
    assert len(rows) == 1
    assert rows[0]["status"] == "completed"
    assert rows[0]["agent_id"] == "test-agent"
    assert rows[0]["attempts"] == 1


@pytest.mark.asyncio
async def test_scheduler_without_store_still_runs():
    reg = AgentRegistry()
    reg.register(StubAgent("test-agent", {"coding"}))
    sched = TaskScheduler(TaskExecutor(reg), store=None)
    task = make_task()
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
