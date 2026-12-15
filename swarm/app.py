"""Core application / request manager for the swarm runtime.

Holds application state, configuration, and coordinates the lifecycle
of the runtime components.
"""

from __future__ import annotations

from pathlib import Path

from swarm.config.loader import SwarmConfig, load_config


class SwarmApp:
    """The swarm application.

    Coordinates configuration, inference lifecycle, routing, and execution.
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        if config_path is None:
            self.config: SwarmConfig = load_config(
                Path(__file__).resolve().parents[1] / "configs" / "swarm.yaml"
            )
        else:
            self.config = load_config(config_path)
        self._started: bool = False

    @property
    def started(self) -> bool:
        """Whether the application has been started."""
        return self._started

    def start(self) -> None:
        """Start the swarm application.

        Currently validates configuration and marks the app as started.
        Inference lifecycle management is handled in a later milestone.
        """
        if self._started:
            return
        # Configuration is already loaded and validated in __init__.
        self._started = True

    def stop(self) -> None:
        """Stop the swarm application."""
        self._started = False

    def status(self) -> dict[str, object]:
        """Return a status summary of the application."""
        return {
            "started": self._started,
            "runtime_mode": self.config.runtime.mode,
            "inference_provider": self.config.inference.provider,
            "inference_host": self.config.inference.host,
            "inference_port": self.config.inference.port,
            "model_id": self.config.model.id,
            "max_tokens": self.config.model.max_tokens,
        }