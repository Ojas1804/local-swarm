"""Health and readiness polling for the MLX-LM server.

Polls the MLX-LM OpenAI-compatible HTTP endpoint until the server is
ready and the expected model is available.
"""

from __future__ import annotations

import asyncio
import time

import httpx


class HealthError(Exception):
    """Raised when the inference server is not healthy."""


class MLXLMHealth:
    """Polls the MLX-LM server health/models endpoint.

    Uses ``GET /v1/models`` which both confirms the server is up and
    verifies the expected model identifier is loaded.
    """

    def __init__(
        self,
        host: str,
        port: int,
        model_id: str,
        *,
        timeout_seconds: float = 5.0,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self.host = host
        self.port = port
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.base_url = f"http://{host}:{port}"

    @property
    def models_url(self) -> str:
        """The OpenAI-compatible models endpoint URL."""
        return f"{self.base_url}/v1/models"

    async def check_once(self, client: httpx.AsyncClient) -> bool:
        """Perform a single health check.

        Returns True if the server responds and lists the expected model.
        """
        try:
            resp = await client.get(self.models_url, timeout=self.timeout_seconds)
        except (httpx.RequestError, httpx.HTTPStatusError):
            return False

        if resp.status_code != 200:
            return False

        try:
            data = resp.json()
        except ValueError:
            return False

        models = data.get("data", [])
        for model in models:
            if isinstance(model, dict) and model.get("id") == self.model_id:
                return True
        return False

    async def wait_until_healthy(
        self,
        startup_timeout_seconds: float,
        client: httpx.AsyncClient | None = None,
    ) -> bool:
        """Poll until the server is healthy or the timeout expires.

        Args:
            startup_timeout_seconds: Maximum time to wait in seconds.
            client: Optional shared httpx.AsyncClient. If None, a new one
                is created for this call.

        Returns:
            True if the server became healthy; False on timeout.
        """
        owns_client = client is None
        if client is None:
            client = httpx.AsyncClient()

        try:
            deadline = time.monotonic() + startup_timeout_seconds
            while time.monotonic() < deadline:
                if await self.check_once(client):
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(self.poll_interval_seconds, remaining))
            return False
        finally:
            if owns_client:
                await client.aclose()

    async def health(self, client: httpx.AsyncClient | None = None) -> bool:
        """Perform a single health check (alias-friendly interface)."""
        return await self.check_once(client or httpx.AsyncClient())