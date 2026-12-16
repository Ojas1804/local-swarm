"""Unit tests for metrics, structured logging, and instrumentation (M11)."""

import json
import logging

import pytest

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus
from swarm.agents.registry import AgentRegistry
from swarm.config.loader import SwarmConfig
from swarm.core.executor import TaskExecutor
from swarm.core.planner import Planner, TaskBudget
from swarm.core.router import Router
from swarm.core.scheduler import TaskScheduler
from swarm.memory.store import SwarmStore
from swarm.observability import (
    MetricsRegistry,
    configure_logging,
    load_metrics_file,
    model_disk_bytes,
    peak_rss_bytes,
)
from swarm.observability.logging import JsonFormatter
from swarm.tools.base import Tool, ToolContext, ToolResult, ToolResultStatus


@pytest.fixture()
def metrics():
    return MetricsRegistry()


# --- registry primitives --------------------------------------------------

def test_counter_and_gauge(metrics):
    metrics.inc("requests_total")
    metrics.inc("requests_total", {"model": "m1"}, 2)
    assert metrics.get_counter("requests_total") == 1
    assert metrics.get_counter("requests_total", {"model": "m1"}) == 2
    metrics.set_gauge("queue_depth", 3.0)
    assert metrics.get_gauge("queue_depth") == 3.0


def test_histogram_stats(metrics):
    for v in (0.1, 0.2, 0.3, 0.4):
        metrics.observe("latency", v)
    stats = metrics.histogram_stats("latency")
    assert stats["count"] == 4.0
    assert stats["sum"] == pytest.approx(1.0)
    assert stats["min"] == 0.1
    assert stats["max"] == 0.4
    assert stats["mean"] == pytest.approx(0.25)
    assert metrics.histogram_stats("missing")["count"] == 0.0


def test_summary_accumulates(metrics):
    metrics.add_summary("tokens", 100, 2)
    metrics.add_summary("tokens", 50)
    s = metrics.get_summary("tokens")
    assert s["sum"] == 150.0
    assert s["count"] == 3.0
    assert s["mean"] == 50.0


def test_timer_records_sample(metrics):
    with metrics.timer("timed_op"):
        pass
    assert metrics.histogram_stats("timed_op")["count"] == 1.0


def test_flush_and_reload_no_double_count(tmp_path, metrics):
    path = tmp_path / "metrics.json"
    metrics.inc("requests_total", value=3)
    metrics.observe("latency_seconds", 0.25)
    metrics.flush(path)

    m2 = MetricsRegistry()
    m2.load_snapshot(load_metrics_file(path))
    assert m2.get_counter("requests_total") == 3
    assert m2.histogram_stats("latency_seconds")["count"] == 1.0
    # Re-flush from m2 with no new data must not double-count.
    m2.flush(path)
    m3 = MetricsRegistry()
    m3.load_snapshot(load_metrics_file(path))
    assert m3.get_counter("requests_total") == 3


def test_peak_rss_and_model_disk(tmp_path):
    assert peak_rss_bytes() > 0
    cache = tmp_path / "hub" / "models--test--model"
    cache.mkdir(parents=True)
    (cache / "model.bin").write_bytes(b"x" * 123)
    assert model_disk_bytes("test/model", tmp_path / "hub") == 123


# --- structured logging ---------------------------------------------------

def test_json_formatter_includes_extra_fields():
    record = logging.LogRecord(
        name="swarm.test", level=logging.INFO, pathname=__file__,
        lineno=1, msg="hello", args=(), exc_info=None,
        func="test",
    )
    record.category = "coding"
    record.duration_seconds = 0.5
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "hello"
    assert payload["logger"] == "swarm.test"
    assert payload["category"] == "coding"
    assert payload["duration_seconds"] == 0.5


def test_configure_logging_writes_json_file(tmp_path):
    log_path = tmp_path / "swarm.log"
    configure_logging(level="INFO", json_logs=True, log_file=log_path)
    logging.getLogger("swarm.test").info("event", extra={"kind": "unit"})
    for handler in logging.getLogger("swarm").handlers:
        handler.flush()
    lines = [
        ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    payload = json.loads(lines[-1])
    assert payload["message"] == "event"
    assert payload["kind"] == "unit"


# --- component instrumentation --------------------------------------------

class _EchoTool(Tool):
    async def _run(self, inputs, context):
        return inputs.get("text", ""), {}


@pytest.mark.asyncio
async def test_tool_records_latency_and_outcome(metrics):
    tool = _EchoTool(name="echo", permission="read_files")
    tool._metrics = metrics
    ctx = ToolContext(agent_id="coder", permissions={"read_files"})
    result = await tool.execute({"text": "hi"}, ctx)
    assert result.status == ToolResultStatus.SUCCESS
    assert metrics.get_counter(
        "tool_calls_total", {"tool": "echo", "status": "success"}) == 1
    assert metrics.histogram_stats(
        "tool_latency_seconds", {"tool": "echo"})["count"] == 1.0


@pytest.mark.asyncio
async def test_tool_denial_also_recorded(metrics):
    tool = _EchoTool(name="echo", permission="run_shell")
    tool._metrics = metrics
    ctx = ToolContext(agent_id="researcher", permissions={"read_files"})
    result = await tool.execute({}, ctx)
    assert result.status == ToolResultStatus.DENIED
    assert metrics.get_counter(
        "tool_calls_total", {"tool": "echo", "status": "denied"}) == 1


def test_router_records_classification(metrics):
    reg = AgentRegistry()
    router = Router(registry=reg, metrics=metrics)
    decision = router.route("write a python function to parse csv files")
    assert decision is not None
    # Recorded with a category label (see Router.route).
    stats = metrics.histogram_stats(
        "classification_latency_seconds",
        {"category": decision.classification.category},
    )
    assert stats["count"] >= 1.0
    assert metrics.get_counter(
        "classifications_total",
        {"category": decision.classification.category},
    ) >= 1


def test_planner_records_planning(metrics):
    planner = Planner(metrics=metrics)
    plan = planner.plan(
        "research the topic, write code implementing it, then test it"
    )
    assert plan.total_tasks >= 1
    # Recorded with a category label (see Planner.plan).
    cat = plan.classification.category
    assert metrics.histogram_stats(
        "planning_latency_seconds", {"category": cat})["count"] == 1.0
    assert metrics.get_summary(
        "plan_tasks_total", {"category": cat})["sum"] == plan.total_tasks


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


def make_task(description="T", caps=None, ctx=None):
    return Task(
        description=description,
        required_capabilities=caps or {"coding"},
        context=ctx or {},
    )


@pytest.mark.asyncio
async def test_scheduler_records_queue_wait_and_duration(metrics):
    reg = AgentRegistry()
    reg.register(StubAgent("test-agent", {"coding"}))
    sched = TaskScheduler(TaskExecutor(reg), metrics=metrics)
    task = make_task()
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
    assert metrics.histogram_stats("task_queue_wait_seconds")["count"] == 1.0
    assert metrics.histogram_stats("scheduler_run_duration_seconds")["count"] == 1.0
    assert metrics.get_counter(
        "task_completions_total", {"agent_id": "test-agent"}) == 1


@pytest.mark.asyncio
async def test_scheduler_records_retries(metrics):
    async def flaky(task, context):
        if context.get("retry_feedback"):
            return AgentResult(
                task_id=task.id, agent_id="test-agent",
                status=TaskStatus.COMPLETED, output="ok now",
            )
        raise RuntimeError("transient backend error")

    reg = AgentRegistry()
    reg.register(StubAgent("test-agent", {"coding"}, flaky))
    sched = TaskScheduler(TaskExecutor(reg), metrics=metrics)
    task = make_task(ctx={"budget": TaskBudget(max_retries=2)})
    sched.add_task(task)
    await sched.run()
    assert task.status == TaskStatus.COMPLETED
    assert metrics.get_counter("task_retries_total") == 1


# --- config ---------------------------------------------------------------

def test_observability_config_defaults():
    cfg = SwarmConfig.model_validate({"model": {"id": "m/test"}})
    assert cfg.observability.enabled is True
    assert cfg.observability.metrics_path == "data/metrics.json"
    assert cfg.observability.log_level == "INFO"


# --- CLI wiring -----------------------------------------------------------

def test_open_store_still_works(tmp_path):
    from swarm.main import _open_store, _init_observability, _flush_metrics

    cfg = SwarmConfig.model_validate({
        "model": {"id": "m/test"},
        "persistence": {"enabled": True, "path": str(tmp_path / "s.db")},
        "observability": {
            "enabled": True,
            "metrics_path": str(tmp_path / "m.json"),
            "log_level": "INFO",
            "json_logs": True,
            "log_file": "",
        },
    })
    store = _open_store(cfg)
    assert isinstance(store, SwarmStore)
    store.close()

    registry = _init_observability(cfg)
    registry.inc("probe_total")
    _flush_metrics(registry, cfg)
    loaded = load_metrics_file(tmp_path / "m.json")
    assert loaded["counter"]["probe_total"] == 1


def test_disabled_observability_flushes_nothing(tmp_path):
    from swarm.main import _init_observability, _flush_metrics

    target = tmp_path / "m.json"
    cfg = SwarmConfig.model_validate({
        "model": {"id": "m/test"},
        "observability": {"enabled": False, "metrics_path": str(target)},
    })
    registry = _init_observability(cfg)
    registry.inc("probe_total")
    _flush_metrics(registry, cfg)
    assert not target.exists()

