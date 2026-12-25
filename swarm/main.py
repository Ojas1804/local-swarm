"""Command-line interface for the local multi-agent swarm router.

Provides `swarm start`, `swarm status`, and `swarm ask` commands.

Integrates the deterministic Router and Planner from swarm.core for
routing straightforward requests and decomposing multi-step ones, and
the TaskScheduler for executing plans through logical agents sharing
one ModelProvider.
"""

from __future__ import annotations

import asyncio
import signal
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from swarm.agents.base import TaskStatus
from swarm.agents.implementations.base import (
    _format_tool_result,
    parse_tool_calls,
)
from swarm.agents.implementations.coder import Coder
from swarm.agents.implementations.reasoner import Reasoner
from swarm.agents.implementations.researcher import Researcher
from swarm.agents.implementations.validator import Validator
from swarm.agents.registry import AgentRegistry
from swarm.app import SwarmApp
from swarm.config.loader import ConfigError, load_config, SwarmConfig
from swarm.core import Planner, Router
from swarm.core.aggregator import ResultAggregator
from swarm.core.executor import TaskExecutor
from swarm.core.scheduler import TaskScheduler
from swarm.inference.client import ModelProvider
from swarm.inference.manager import ModelDownloadRefused
from swarm.inference.types import Message
from swarm.memory.store import SwarmStore
from swarm.observability.metrics import (
    MetricsRegistry,
    get_metrics,
    load_metrics_file,
    peak_rss_bytes,
    set_metrics,
)
from swarm.tools.base import ToolContext
from swarm.tools.registry import build_default_registry

app = typer.Typer(
    name="swarm",
    help="Local multi-agent swarm router - a lightweight orchestration runtime for Apple Silicon.",
    no_args_is_help=True,
)

console = Console()


def _init_observability(swarm_config: SwarmConfig):
    """Set up metrics from config; returns the registry.

    Logging is intentionally NOT wired to stderr here so that JSON log
    lines never pollute ``swarm ask`` (or any CLI) stdout/stderr.
    Observability still works: metrics are recorded in-memory and flushed
    to the configured metrics file on shutdown.  If you want structured
    log files, set ``observability.log_file`` in swarm.yaml.
    """
    obs = swarm_config.observability
    if not obs.enabled:
        registry = MetricsRegistry()
        set_metrics(registry)
        return registry
    registry = MetricsRegistry()
    set_metrics(registry)
    registry.load_snapshot(load_metrics_file(obs.metrics_path))
    return registry


def _flush_metrics(registry, swarm_config: SwarmConfig) -> None:
    """Persist registry totals to the configured metrics file."""
    if registry is None or not swarm_config.observability.enabled:
        return
    registry.flush(swarm_config.observability.metrics_path)


def _open_store(swarm_config: SwarmConfig):
    """Open the persistence store when enabled; mark stale work interrupted."""
    from swarm.memory.store import SwarmStore as _Store

    if not swarm_config.persistence.enabled:
        return None
    store = _Store(swarm_config.persistence.path).connect()
    store.mark_interrupted()
    return store


def _flush_tool_calls(store, tool_registry, request_id: str, since: int = 0) -> int:
    """Persist new tool-call audit entries; returns the new log length."""
    if store is None or tool_registry is None:
        return since
    for entry in tool_registry.logs[since:]:
        store.record_tool_call(
            tool_name=entry.tool_name,
            status=entry.status.value,
            agent_id=entry.agent_id,
            task_id=entry.task_id,
            request_id=request_id,
            error=entry.error,
            inputs=entry.inputs,
        )
    return len(tool_registry.logs)


def _load_app(config_path: Path) -> SwarmApp:
    """Load and validate configuration, returning a SwarmApp instance."""
    try:
        swarm_config = load_config(config_path)
        registry = _init_observability(swarm_config)
        return SwarmApp(
            config_path, confirm_download=typer.confirm, metrics=registry
        )
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def start(
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Start the swarm application and launch the MLX-LM inference server."""
    config_path = Path(config)
    asyncio.run(_start_async(config_path))


async def _start_async(config_path: Path) -> None:
    """Async implementation of the `swarm start` command."""
    start_metrics = get_metrics()
    app_instance = _load_app(config_path)

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _request_shutdown() -> None:
        console.print("\n[yellow]Shutdown requested...[/yellow]")
        stop_event.set()

    # Register signal handlers for graceful shutdown.
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown)
        except (NotImplementedError, OSError):
            # Signal handlers may not be available (e.g. on Windows).
            pass

    try:
        await app_instance.start()
    except ModelDownloadRefused as exc:
        console.print(f"[red]Download refused:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Startup failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    status = app_instance.status()
    console.print("[green]Swarm started.[/green]")
    console.print(f"  Runtime mode: {status['runtime_mode']}")
    console.print(f"  Inference provider: {status['inference_provider']}")
    console.print(f"  Model: {status['model_id']}")
    console.print(f"  Inference running: {status['inference_running']}")
    console.print(f"  Inference ready: {status['inference_ready']}")
    if status["inference_pid"]:
        console.print(f"  Inference PID: {status['inference_pid']}")

    # Wait until shutdown is requested.
    await stop_event.wait()

    # Graceful shutdown.
    console.print("[yellow]Stopping swarm...[/yellow]")
    await app_instance.stop()
    _flush_metrics(start_metrics, app_instance.config)
    console.print("[green]Swarm stopped.[/green]")


@app.command()
def status(
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Show the current status of the swarm application."""
    config_path = Path(config)
    try:
        app_instance = SwarmApp(config_path)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    info = app_instance.status()
    console.print("Swarm status:")
    console.print(f"  Started: {info['started']}")
    console.print(f"  Runtime mode: {info['runtime_mode']}")
    console.print(f"  Inference provider: {info['inference_provider']}")
    console.print(f"  Inference endpoint: {info['inference_host']}:{info['inference_port']}")
    console.print(f"  Inference running: {info['inference_running']}")
    console.print(f"  Inference ready: {info['inference_ready']}")
    console.print(f"  Inference owner: {info['inference_owner']}")
    if info["inference_pid"]:
        console.print(f"  Inference PID: {info['inference_pid']}")
    console.print(f"  Model: {info['model_id']}")
    console.print(f"  Max tokens: {info['max_tokens']}")


@app.command(name="ask")
def ask(
    prompt: str = typer.Argument(..., help="The request to send to the swarm."),
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Send a request to the swarm and stream the model's response."""
    config_path = Path(config)
    asyncio.run(_ask_async(prompt, config_path))


async def _ask_async(prompt: str, config_path: Path) -> None:
    """Async implementation of the `swarm ask` command."""
    try:
        swarm_config = load_config(config_path)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    metrics = _init_observability(swarm_config)
    provider = ModelProvider(
        host=swarm_config.inference.host,
        port=swarm_config.inference.port,
        model_id=swarm_config.model.id,
        timeout_seconds=float(swarm_config.scheduler.request_timeout_seconds),
        metrics=metrics,
    )

    import time as _time
    import uuid as _uuid

    request_id = str(_uuid.uuid4())
    started = _time.monotonic()
    store = _open_store(swarm_config)

    try:
        healthy = await provider.health()
        if not healthy:
            console.print(
                "[red]Inference server is not healthy. "
                "Run `swarm start` first.[/red]"
            )
            raise typer.Exit(code=1)

        # One shared provider; four logical agents with independent prompts.
        # Agents get the default tool registry confined to the CWD; the
        # executor additionally passes it via execution context (M8).
        tool_registry = build_default_registry(workspace_root=str(Path.cwd()))
        registry = AgentRegistry()
        for agent_cls in (Researcher, Reasoner, Coder, Validator):
            registry.register(agent_cls(provider, tool_registry=tool_registry))
        router = Router(registry=registry, metrics=metrics)

        decision = router.route(prompt)
        if store is not None:
            store.start_request(
                request_id, prompt,
                category=decision.classification.category,
            )

        if decision.needs_planning and decision.plan:
            plan = decision.plan
            console.print(
                f"[blue]Multi-step request detected ({plan.classification.category}).[/blue]"
            )
            console.print(
                f"[dim]Decomposed into {plan.total_tasks} tasks across "
                f"{len(plan.independent_branches)} independent branches:[/dim]"
            )
            console.print(plan.summary())
            console.print()
            await _run_planned_execution(
                decision.plan.graph, swarm_config, registry,
                store=store, request_id=request_id, tool_registry=tool_registry,
                metrics=metrics,
            )
            _finish_request_safely(
                store, request_id, "completed", started,
                {"category": decision.classification.category},
            )
            return

        if decision.is_routed and decision.task:
            console.print(
                f"[blue]Routed to agent '{decision.agent.id}' "
                f"(category: {decision.classification.category}, "
                f"confidence: {decision.classification.confidence}).[/blue]"
            )
            await _run_single_task(
                decision.task, swarm_config, registry,
                store=store, request_id=request_id, tool_registry=tool_registry,
                metrics=metrics,
            )
            _finish_request_safely(
                store, request_id, "completed", started,
                {"category": decision.classification.category},
            )
            return

        if not decision.is_routed:
            console.print(
                f"[yellow]'{decision.classification.category}' "
                f"(confidence {decision.classification.confidence}): "
                f"{decision.reasoning}[/yellow]"
            )

        # Fallback (low confidence / unrouted): respond using the model
        # with tool access so it can use file read, shell, web search, etc.
        console.print(f"[dim]Model:[/dim] {swarm_config.model.id}")
        console.print(f"[dim]Prompt:[/dim] {prompt}")
        console.print("[green]Response:[/green] ", end="")

        # Build a system prompt that tells the model about available tools.
        registry_for_tools = tool_registry
        catalog_lines = []
        for tool in registry_for_tools.list_tools():
            catalog_lines.append(
                f"- {tool.name} (permission: {tool.permission}): {tool.description}"
            )
        tool_catalog = "\n".join(catalog_lines)

        system_prompt = (
            "You are a helpful assistant with access to tools. "
            "You can read files, run shell commands, search the web, and run tests. "
            "Always use tools when the user asks about current information, "
            "files, system state, or anything you don't already know. "
            "Never guess dates, times, or current events — use a tool instead. "
            "\n\n"
            "Available tools:\n"
            f"{tool_catalog}\n"
            "\n"
            "To request a tool call, reply with a JSON block exactly like this:\n"
            '{"tool_calls": [{"tool": "<tool_name>", "inputs": {}}]}\n'
            "Only request one tool call per message unless you need multiple "
            "independent results. After each tool result, continue or answer."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        tool_calls_made: list[str] = []
        try:
            output = await provider.generate(
                messages,
                temperature=0.7,
                max_tokens=2048,
            )

            # Bounded tool-call loop: the model can request tools, the
            # runtime executes them, and the model gets the results back.
            max_rounds = 3
            for _round in range(max_rounds):
                calls = parse_tool_calls(output)
                if not calls:
                    break
                tool_calls_made.extend(c["tool"] for c in calls)
                # Build tool context for permission enforcement.
                tool_context = ToolContext(
                    agent_id="fallback",
                    task_id=request_id,
                    permissions={"read_files", "write_files", "run_shell",
                                 "run_tests", "web_search"},
                    workspace=str(Path.cwd()),
                    approved=False,
                )
                feedback_parts: list[str] = []
                for call in calls:
                    result = await registry_for_tools.call(
                        call["tool"], call["inputs"], tool_context
                    )
                    feedback_parts.append(_format_tool_result(result))
                feedback = "\n".join(feedback_parts)
                messages.append({"role": "assistant", "content": output})
                messages.append({"role": "tool", "content": feedback})
                output = await provider.generate(
                    messages,
                    temperature=0.7,
                    max_tokens=2048,
                )

            console.print(output, end="")

        except Exception as exc:
            console.print(f"\n[red]Inference error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        console.print()  # newline after streaming
        # Milestone 11: end-to-end request duration + memory gauge.
        metrics.observe("request_duration_seconds",
                        _time.monotonic() - started,
                        {"category": decision.classification.category})
        metrics.set_gauge("peak_memory_bytes_gauge",
                          float(peak_rss_bytes()))
        if provider.last_usage:
            usage = provider.last_usage
            console.print(
                f"[dim]Tokens:[/dim] "
                f"prompt={usage['prompt_tokens']}, "
                f"completion={usage['completion_tokens']}, "
                f"total={usage['total_tokens']}"
            )
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001
        console.print(f"\n[red]Inference error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        await provider.aclose()
        _flush_metrics(metrics, swarm_config)
        if store is not None:
            store.close()


def _finish_request_safely(store, request_id, status, started, metadata=None):
    """Best-effort request finalization (never breaks the CLI flow)."""
    if store is None:
        return
    import time as _time

    try:
        store.finish_request(
            request_id,
            status,
            duration_seconds=_time.monotonic() - started,
            metadata=metadata or {},
        )
    except Exception:  # noqa: BLE001
        pass


def _make_scheduler(
    graph,
    swarm_config: SwarmConfig,
    registry: AgentRegistry,
    *,
    store=None,
    request_id=None,
    metrics=None,
) -> TaskScheduler:
    """Build a scheduler for the given graph with config-derived limits."""
    # Tools are already attached to the agents; the executor mirrors
    # the registry/workspace into the execution context explicitly.
    tool_registry = None
    for agent in registry.list_agents():
        tool_registry = getattr(agent, "tool_registry", None)
        if tool_registry is not None:
            break
    executor = TaskExecutor(
        registry,
        tool_registry=tool_registry,
        workspace=str(Path.cwd()),
    )
    scheduler = TaskScheduler(
        executor,
        max_concurrent_requests_per_model=(
            swarm_config.scheduler.max_concurrent_requests_per_model
        ),
        default_timeout_seconds=float(swarm_config.scheduler.request_timeout_seconds),
        graph=graph,
        store=store,
        request_id=request_id,
        metrics=metrics,
    )
    return scheduler


async def _run_single_task(
    task, swarm_config: SwarmConfig, registry: AgentRegistry,
    *, store=None, request_id=None, tool_registry=None, metrics=None,
) -> None:
    """Execute one routed task (scheduler owns bounded retries, M9)."""
    from swarm.core.task_graph import TaskGraph

    graph = TaskGraph()
    graph.add_task(task)
    scheduler = _make_scheduler(
        graph, swarm_config, registry,
        store=store, request_id=request_id, metrics=metrics,
    )
    await scheduler.run()
    _flush_tool_calls(store, tool_registry, request_id or "")

    console.print("[green]Response:[/green]")
    if task.status == TaskStatus.COMPLETED and task.result:
        console.print(task.result.output)
        # Surface validated structured summary when available (Milestone 7).
        structured = getattr(task.result, "structured_output", None)
        if structured is not None and structured.summary:
            console.print(f"\n[dim]Verified summary:[/dim] {structured.summary}")
    else:
        console.print(f"[red]Task failed:[/red] {task.error or 'unknown error'}")
        raise typer.Exit(code=1)


async def _run_planned_execution(
    graph, swarm_config: SwarmConfig, registry: AgentRegistry,
    *, store=None, request_id=None, tool_registry=None, metrics=None,
) -> None:
    """Execute every task in a plan graph, retrying transient failures once
    per each task's TaskBudget, then aggregate results (Milestone 7).

    Aggregation is deterministic: verified structured results are
    collected, findings deduplicated with evidence/provenance preserved,
    contradictions flagged, and failures/blocked tasks reported while
    still returning whatever completed.
    """
    # Bounded retries + validation happen inside the scheduler (M9).
    scheduler = _make_scheduler(
        graph, swarm_config, registry,
        store=store, request_id=request_id, metrics=metrics,
    )
    await scheduler.run()
    _flush_tool_calls(store, tool_registry, request_id or "")

    # Aggregate: results indexed by task id with provenance (Milestone 7).
    tasks = list(scheduler.tasks.values())
    results = {t.id: t.result for t in tasks}
    aggregated = ResultAggregator().aggregate(tasks, results)

    console.print("[green]Response:[/green]")
    console.print(aggregated.render())

    if not aggregated.findings and not aggregated.verified_summaries:
        raise typer.Exit(code=1)


@app.command()
def history(
    limit: int = typer.Option(20, "--limit", "-n", help="Max requests to show."),
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Show persisted request/task execution history (Milestone 10)."""
    config_path = Path(config)
    try:
        swarm_config = load_config(config_path)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    store = _open_store(swarm_config)
    if store is None:
        console.print("[yellow]Persistence is disabled in configuration.[/yellow]")
        return

    try:
        requests = store.list_requests(limit=limit)
        if not requests:
            console.print("No persisted requests yet.")
            return
        console.print("Request history:")
        for req in requests:
            console.print(
                f"  {req['created_at']} [{req['status']}] "
                f"{req['category'] or '?'}: {req['prompt_preview'][:80]}"
                f" (id={req['id'][:8]}…)"
            )
            for task in store.list_tasks(request_id=req["id"], limit=50):
                console.print(
                    f"    - [{task['status']}] {task['description'][:70]}"
                    f" (agent={task['agent_id'] or '-'}, attempts={task['attempts']})"
                )
    finally:
        store.close()


def _fmt_hist(registry: MetricsRegistry, name: str, labels=None) -> str:
    """Format one histogram's stats for the metrics report."""
    s = registry.histogram_stats(name, labels)
    return (
        f"count={int(s['count'])} mean={s['mean']:.3f}s "
        f"p50={s['p50']:.3f}s p95={s['p95']:.3f}s max={s['max']:.3f}s"
    )


@app.command()
def metrics(
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Show collected observability metrics (Milestone 11)."""
    config_path = Path(config)
    try:
        swarm_config = load_config(config_path)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not swarm_config.observability.enabled:
        console.print("[yellow]Observability is disabled in configuration.[/yellow]")
        return

    registry = MetricsRegistry()
    registry.load_snapshot(
        load_metrics_file(swarm_config.observability.metrics_path)
    )
    snap = registry.snapshot()

    console.print("Swarm metrics (Milestone 11):")
    counters = snap.get("counter", {})
    if not counters:
        console.print("  No samples recorded yet — run `swarm ask` first.")
        return

    for key in sorted(counters):
        console.print(f"  {key}: {counters[key]}")

    for name in (
        "app_startup_seconds",
        "model_load_seconds",
        "classification_latency_seconds",
        "planning_latency_seconds",
        "task_queue_wait_seconds",
        "task_execution_seconds",
        "scheduler_run_duration_seconds",
        "request_duration_seconds",
        "inference_latency_seconds",
        "time_to_first_token_seconds",
        "tokens_per_second",
    ):
        labels = {"model": swarm_config.model.id} if name in (
            "model_load_seconds", "inference_latency_seconds",
            "time_to_first_token_seconds", "tokens_per_second",
        ) else None
        series = (
            _series_key_for(name, labels)
            if labels
            else None
        )
        if series is not None and series in snap.get("histogram", {}):
            console.print(f"  {name}: {_fmt_hist(registry, name, labels)}")
        elif labels is None and snap.get("histogram", {}).get(name):
            console.print(f"  {name}: {_fmt_hist(registry, name)}")

    for name in ("prompt_tokens_total", "completion_tokens_total",
                 "total_tokens", "plan_tasks_total"):
        summary = registry.get_summary(name)
        if summary["count"]:
            console.print(
                f"  {name}: sum={int(summary['sum'])} "
                f"count={int(summary['count'])} mean={summary['mean']:.1f}"
            )

    gauges = snap.get("gauge", {})
    for key in sorted(gauges):
        console.print(f"  {key}: {gauges[key]:.0f}")


def _series_key_for(name: str, labels: dict) -> str:
    from swarm.observability.metrics import _series_key

    return _series_key(name, labels)


def main() -> None:
    """Entry point for the swarm CLI."""
    app()


if __name__ == "__main__":
    main()