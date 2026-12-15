"""Command-line interface for the local multi-agent swarm router.

Provides `swarm start`, `swarm status`, and `swarm ask` commands.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from swarm.app import SwarmApp
from swarm.config.loader import ConfigError, load_config

app = typer.Typer(
    name="swarm",
    help="Local multi-agent swarm router - a lightweight orchestration runtime for Apple Silicon.",
    no_args_is_help=True,
)

console = Console()


@app.command()
def start(
    config: str = typer.Option(
        "configs/swarm.yaml",
        "--config",
        "-c",
        help="Path to the swarm YAML configuration file.",
    ),
) -> None:
    """Start the swarm application and validate the environment."""
    config_path = Path(config)
    try:
        app_instance = SwarmApp(config_path)
        app_instance.start()
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    status = app_instance.status()
    console.print("[green]Swarm started.[/green]")
    console.print(f"  Runtime mode: {status['runtime_mode']}")
    console.print(f"  Inference provider: {status['inference_provider']}")
    console.print(f"  Model: {status['model_id']}")
    console.print("  Inference server startup is handled in a later milestone.")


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
    """Send a request to the swarm (placeholder until inference works)."""
    config_path = Path(config)
    try:
        load_config(config_path)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print("[yellow]swarm ask is a placeholder until inference is implemented.[/yellow]")
    console.print(f"  Prompt: {prompt}")


def main() -> None:
    """Entry point for the swarm CLI."""
    app()


if __name__ == "__main__":
    main()