"""Command-line interface for the local multi-agent swarm router.

Provides `swarm start`, `swarm status`, and `swarm ask` commands.

Integrates the deterministic Router and Planner from swarm.core for
routing straightforward requests and decomposing multi-step ones.
"""

from __future__ import annotations

import asyncio
import signal
from pathlib import Path

import typer
from rich.console import Console

from swarm.app import SwarmApp
from swarm.config.loader import ConfigError, load_config
from swarm.core import Planner, Router
from swarm.inference.client import ModelProvider
from swarm.inference.manager import ModelDownloadRefused
from swarm.inference.types import Message

app = typer.Typer(
    name="swarm",
    help="Local multi-agent swarm router - a lightweight orchestration runtime for Apple Silicon.",
    no_args_is_help=True,
)

console = Console()


def _load_app(config_path: Path) -> SwarmApp:
    """Load and validate configuration, returning a SwarmApp instance."""
    try:
        return SwarmApp(config_path, confirm_download=typer.confirm)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
async def start(
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Start the swarm application and launch the MLX-LM inference server."""
    config_path = Path(config)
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
async def ask(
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
    try:
        swarm_config = load_config(config_path)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    # Route through the deterministic classifier/planner
    from swarm.agents.registry import AgentRegistry

    registry = AgentRegistry()
    router = Router(registry=registry)

    decision = router.route(prompt)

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
    elif decision.is_routed and decision.agent:
        console.print(
            f"[blue]Routed to agent '{decision.agent.id}' "
            f"(category: {decision.classification.category}, "
            f"confidence: {decision.classification.confidence}).[/blue]"
        )
    elif not decision.is_routed:
        console.print(
            f"[yellow]'{decision.classification.category}' "
            f"(confidence {decision.classification.confidence}): "
            f"{decision.reasoning}[/yellow]"
        )

    provider = ModelProvider(
        host=swarm_config.inference.host,
        port=swarm_config.inference.port,
        model_id=swarm_config.model.id,
        timeout_seconds=float(swarm_config.scheduler.request_timeout_seconds),
    )

    try:
        healthy = await provider.health()
        if not healthy:
            console.print(
                "[red]Inference server is not healthy. "
                "Run `swarm start` first.[/red]"
            )
            raise typer.Exit(code=1)

        console.print(f"[dim]Model:[/dim] {swarm_config.model.id}")
        console.print(f"[dim]Prompt:[/dim] {prompt}")
        console.print("[green]Response:[/green] ", end="")

        messages = [Message(role="user", content=prompt)]
        full_response = ""
        async for delta in provider.stream(messages):
            console.print(delta, end="")
            full_response += delta

        console.print()  # newline after streaming
        if provider.last_usage:
            usage = provider.last_usage
            console.print(
                f"[dim]Tokens:[/dim] "
                f"prompt={usage['prompt_tokens']}, "
                f"completion={usage['completion_tokens']}, "
                f"total={usage['total_tokens']}"
            )
    except Exception as exc:  # noqa: BLE001
        console.print(f"\n[red]Inference error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        await provider.aclose()


def main() -> None:
    """Entry point for the swarm CLI."""
    app()


if __name__ == "__main__":
    main()