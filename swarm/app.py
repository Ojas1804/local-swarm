"""Core application / request manager for the swarm runtime.

Holds application state, configuration, and coordinates the lifecycle
of the runtime components including the MLX-LM inference server.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

from swarm.config.loader import SwarmConfig, load_config
from swarm.inference.manager import InferenceManager, ModelDownloadRefused
from swarm.observability.metrics import (
    MetricsRegistry,
    get_metrics,
    peak_rss_bytes,
)

logger = logging.getLogger(__name__)


class SwarmApp:
    """The swarm application.

    Coordinates configuration, inference lifecycle, routing, and execution.
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        confirm_download: Callable[[str], bool] | None = None,
        metrics: Optional[MetricsRegistry] = None,
    ) -> None:
        if config_path is None:
            self.config: SwarmConfig = load_config(
                Path(__file__).resolve().parents[1] / "configs" / "swarm.yaml"
            )
        else:
            self.config = load_config(config_path)
        self._started: bool = False
        # Milestone 11: observability (defaults to process-wide registry).
        self.metrics: MetricsRegistry = (
            metrics if metrics is not None else get_metrics()
        )
        self.inference = InferenceManager(
            self.config,
            confirm_download=confirm_download,
            on_log=self._log,
            metrics=self.metrics,
        )
        self._logs: list[str] = []

    @property
    def started(self) -> bool:
        """Whether the application has been started."""
        return self._started

    @property
    def inference_running(self) -> bool:
        """Whether the inference server process is running."""
        return self.inference.is_running

    @property
    def inference_ready(self) -> bool:
        """Whether the inference server is healthy and ready for requests."""
        return self.inference.is_ready

    @property
    def inference_pid(self) -> int | None:
        """The inference subprocess PID, if running."""
        return self.inference.pid

    @property
    def inference_owner(self) -> bool:
        """Whether this application owns the inference server process."""
        return self.inference.owner

    @property
    def logs(self) -> list[str]:
        """Captured inference server log lines."""
        return list(self._logs)

    def _log(self, message: str) -> None:
        """Capture an inference log line."""
        self._logs.append(message)

    async def start(self) -> None:
        """Start the swarm application.

        Validates configuration and starts the MLX-LM inference server
        (in managed mode). Waits for readiness before marking started.
        """
        if self._started:
            return
        # Configuration is already loaded and validated in __init__.
        # Milestone 11: application startup time + peak-memory gauge.
        started_at = time.perf_counter()
        await self.inference.start()
        self._started = True
        startup_seconds = time.perf_counter() - started_at
        self.metrics.observe("app_startup_seconds", startup_seconds)
        self.metrics.inc("app_starts_total")
        self.metrics.set_gauge(
            "peak_memory_bytes_gauge", float(peak_rss_bytes()))
        logger.info("application started", extra={
            "startup_seconds": round(startup_seconds, 3),
            "peak_rss_bytes": peak_rss_bytes(),
            "runtime_mode": self.config.runtime.mode,
            "model": self.config.model.id,
        })

    async def stop(self) -> None:
        """Stop the swarm application and its inference server."""
        await self.inference.stop()
        self._started = False

    async def health(self) -> bool:
        """Check whether the inference server is healthy."""
        return await self.inference.health()

    def status(self) -> dict[str, object]:
        """Return a status summary of the application."""
        return {
            "started": self._started,
            "inference_running": self.inference_running,
            "inference_ready": self.inference_ready,
            "inference_pid": self.inference_pid,
            "inference_owner": self.inference_owner,
            "runtime_mode": self.config.runtime.mode,
            "inference_provider": self.config.inference.provider,
            "inference_host": self.config.inference.host,
            "inference_port": self.config.inference.port,
            "model_id": self.config.model.id,
            "max_tokens": self.config.model.max_tokens,
        }