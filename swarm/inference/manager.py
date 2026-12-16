"""Inference lifecycle manager for the swarm runtime.

Responsible for starting, monitoring, and stopping the MLX-LM inference
server subprocess. Tracks process ownership so external servers are
never terminated.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Callable, Optional

import httpx

from swarm.config.loader import SwarmConfig
from swarm.inference.health import MLXLMHealth
from swarm.inference.process import MLXLMProcess, SubprocessError
from swarm.observability.metrics import (
    MetricsRegistry,
    get_metrics,
    model_disk_bytes,
)

logger = logging.getLogger(__name__)


class InferenceManagerError(Exception):
    """Raised when inference lifecycle management fails."""


class ModelDownloadRefused(InferenceManagerError):
    """Raised when the user declines a model download."""


class InferenceManager:
    """Manages the MLX-LM server lifecycle.

    Implements the suggested interface from the plan:

        async def start(self) -> None: ...
        async def stop(self) -> None: ...
        async def health(self) -> bool: ...
        @property
        def is_running(self) -> bool: ...
    """

    def __init__(
        self,
        config: SwarmConfig,
        *,
        confirm_download: Callable[[str], bool] | None = None,
        on_log: Callable[[str], None] | None = None,
        metrics: Optional[MetricsRegistry] = None,
    ) -> None:
        self.config = config
        self.inference = config.inference
        self.model = config.model
        self.runtime = config.runtime
        # Milestone 11: observability (defaults to process-wide registry).
        self.metrics = metrics if metrics is not None else get_metrics()

        self._process: MLXLMProcess | None = None
        self._health: MLXLMHealth | None = None
        self._client: httpx.AsyncClient | None = None
        self._ready: bool = False
        self._confirm_download = confirm_download
        self._on_log = on_log

    @property
    def is_running(self) -> bool:
        """Whether the inference server process is running."""
        if self._process is None:
            return False
        return self._process.is_running

    @property
    def is_ready(self) -> bool:
        """Whether the inference server is healthy and ready for requests."""
        return self._ready

    @property
    def pid(self) -> int | None:
        """The managed subprocess PID, if running."""
        return self._process.pid if self._process else None

    @property
    def owner(self) -> bool:
        """Whether this application owns the server process."""
        return self._process.owner if self._process else False

    async def start(self) -> None:
        """Start the MLX-LM inference server (managed mode only).

        Performs the full startup sequence:
        1. Validate Python and MLX-LM installation
        2. Check model cache; request download approval if missing
        3. Check endpoint and port
        4. Spawn mlx_lm.server subprocess
        5. Poll readiness until ready or timeout
        6. Verify the expected model is available

        Raises:
            InferenceManagerError: If startup fails at any step.
        """
        if self.runtime.mode != "managed":
            self._log(
                f"Runtime mode is '{self.runtime.mode}'; skipping managed server start."
            )
            self._ready = await self._probe_external()
            return

        self._log("Validating Python and MLX-LM installation...")
        self._validate_environment()

        self._log("Checking model cache...")
        await self._ensure_model_available()

        self._log(f"Checking endpoint {self.inference.host}:{self.inference.port}...")
        await self._check_endpoint()

        self._log("Spawning mlx_lm.server subprocess...")
        # Milestone 11: model load time = spawn → ready-to-serve.
        load_started = time.perf_counter()
        try:
            await self._spawn_server()

            self._log(
                f"Polling readiness (timeout {self.inference.startup_timeout_seconds}s)..."
            )
            ready = await self._wait_for_readiness()
            if not ready:
                logs = self._process.get_logs() if self._process else ([], [])
                stderr = "\n".join(logs[1]) if logs[1] else "<no stderr>"
                raise InferenceManagerError(
                    f"MLX-LM server did not become ready within "
                    f"{self.inference.startup_timeout_seconds}s. "
                    f"Last stderr: {stderr[-500:]}"
                )

            self._log("Verifying expected model is available...")
            await self._verify_model()
        except Exception:
            self.metrics.inc("model_load_failures_total",
                             {"model": self.model.id})
            raise
        load_seconds = time.perf_counter() - load_started
        self.metrics.observe("model_load_seconds", load_seconds,
                             {"model": self.model.id})
        self.metrics.set_gauge(
            "model_disk_bytes_gauge",
            float(model_disk_bytes(self.model.id)),
            {"model": self.model.id},
        )
        logger.info("model loaded", extra={
            "model": self.model.id,
            "load_seconds": round(load_seconds, 3),
        })

        self._ready = True
        self._log("Inference server is ready.")

    async def stop(self, grace_seconds: float | None = None) -> None:
        """Stop the inference server.

        Only terminates processes this application owns. In external mode,
        the server is left running.

        Args:
            grace_seconds: Seconds to wait for graceful termination.
                Defaults to config.runtime.shutdown_grace_seconds.
        """
        if self.runtime.mode != "managed":
            self._log(
                f"Runtime mode is '{self.runtime.mode}'; not terminating external server."
            )
            self._ready = False
            return

        if grace_seconds is None:
            grace_seconds = float(self.runtime.shutdown_grace_seconds)

        if self._process is not None:
            self._log(f"Stopping inference server (grace {grace_seconds}s)...")
            await self._process.stop(grace_seconds=grace_seconds)
            self._process = None

        self._ready = False
        self._log("Inference server stopped.")

    async def health(self) -> bool:
        """Check whether the inference server is healthy.

        Returns True if the server responds and lists the expected model.
        """
        if self._health is None or self._client is None:
            return False
        try:
            return await self._health.check_once(self._client)
        except Exception:
            return False

    def _validate_environment(self) -> None:
        """Validate the Python executable and MLX-LM installation."""
        python_path = self.inference.python_path
        if not python_path:
            raise InferenceManagerError("inference.python_path is not configured")

        python_exe = Path(python_path)
        if not python_exe.is_absolute():
            python_exe = Path.cwd() / python_exe

        if not python_exe.exists():
            raise InferenceManagerError(
                f"Python executable not found: {python_exe}"
            )

        try:
            import mlx_lm  # noqa: F401  (import check only)
        except ImportError as exc:
            raise InferenceManagerError(
                f"mlx-lm is not installed in {python_exe}: {exc}"
            ) from exc

    async def _ensure_model_available(self) -> None:
        """Check if the model is cached; request download approval if missing."""
        model_id = self.model.id

        if self._model_cached(model_id):
            self._log(f"Model '{model_id}' is already cached.")
            return

        self._log(
            f"Model '{model_id}' is not cached locally. "
            f"A download will be required before the server can start."
        )

        if self._confirm_download is None:
            raise ModelDownloadRefused(
                f"Model '{model_id}' is not cached and no download "
                f"confirmation callback is configured."
            )

        approved = self._confirm_download(model_id)
        if not approved:
            raise ModelDownloadRefused(
                f"User declined download of model '{model_id}'."
            )

        self._log(f"Download of '{model_id}' approved by user.")

    def _model_cached(self, model_id: str) -> bool:
        """Check whether the model is cached in the HuggingFace hub cache."""
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        if not cache_dir.exists():
            return False

        safe_name = "models--" + model_id.replace("/", "--")
        if (cache_dir / safe_name).exists():
            return True

        for entry in cache_dir.iterdir():
            if entry.is_dir() and entry.name == safe_name:
                if any(entry.rglob("*.safetensors")) or any(
                    entry.rglob("*.bin")
                ):
                    return True
        return False

    async def _check_endpoint(self) -> None:
        """Check that the configured host and port are sane."""
        host = self.inference.host
        port = self.inference.port
        if not host or not port:
            raise InferenceManagerError(
                "inference.host and inference.port must be configured"
            )
        if not (1 <= port <= 65535):
            raise InferenceManagerError(f"Invalid inference port: {port}")

    async def _spawn_server(self) -> None:
        """Spawn the mlx_lm.server subprocess."""
        self._process = MLXLMProcess(
            python_path=self.inference.python_path,
            host=self.inference.host,
            port=self.inference.port,
            model_id=self.model.id,
            owner=True,
            on_stdout=self._log,
            on_stderr=self._log,
        )
        await self._process.start()

    async def _wait_for_readiness(self) -> bool:
        """Poll the health endpoint until the server is ready or times out."""
        self._health = MLXLMHealth(
            host=self.inference.host,
            port=self.inference.port,
            model_id=self.model.id,
            timeout_seconds=5.0,
            poll_interval_seconds=2.0,
        )
        self._client = httpx.AsyncClient()

        try:
            return await self._health.wait_until_healthy(
                startup_timeout_seconds=float(
                    self.inference.startup_timeout_seconds
                ),
                client=self._client,
            )
        finally:
            await self._client.aclose()
            self._client = None

    async def _verify_model(self) -> None:
        """Verify the expected model identifier is available on the server."""
        if self._health is None or self._client is None:
            return
        healthy = await self._health.check_once(self._client)
        if not healthy:
            raise InferenceManagerError(
                f"Model '{self.model.id}' is not available on the "
                f"inference server at {self.inference.host}:{self.inference.port}"
            )

    async def _probe_external(self) -> bool:
        """Probe an externally-managed server for readiness.

        In external mode we connect but never start or stop the server.
        """
        self._health = MLXLMHealth(
            host=self.inference.host,
            port=self.inference.port,
            model_id=self.model.id,
            timeout_seconds=5.0,
            poll_interval_seconds=2.0,
        )
        self._client = httpx.AsyncClient()
        try:
            return await self._health.check_once(self._client)
        finally:
            await self._client.aclose()
            self._client = None

    def _log(self, message: str) -> None:
        """Emit a log message via the callback if configured."""
        if self._on_log:
            self._on_log(message)