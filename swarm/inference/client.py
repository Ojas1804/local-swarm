"""Asynchronous inference client for the MLX-LM OpenAI-compatible API.

Provides a small `ModelProvider` interface behind which provider-specific
details are kept. Supports non-streaming chat completions, streaming
responses, configurable generation parameters, timeouts, cancellation,
and token usage recording.
"""

from __future__ import annotations

from typing import AsyncIterator, Optional

import httpx
import json

from swarm.inference.types import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    InferenceError,
    Message,
    StreamingChunk,
)


class ModelProvider:
    """Async client for the MLX-LM chat completion API.

    Implements the suggested interface from the plan:

        async def generate(self, messages, **options) -> str: ...
        async def stream(self, messages, **options) -> AsyncIterator[str]: ...
        async def health(self) -> bool: ...
    """

    def __init__(
        self,
        host: str,
        port: int,
        model_id: str,
        *,
        timeout_seconds: float = 120.0,
        base_url: Optional[str] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url or f"http://{host}:{port}"
        self._client: Optional[httpx.AsyncClient] = None
        self._last_usage: Optional[dict[str, int]] = None

    async def _ensure_client(self) -> httpx.AsyncClient:
        """Lazily create the shared httpx client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_seconds),
            )
        return self._client

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "ModelProvider":
        await self._ensure_client()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    @property
    def last_usage(self) -> Optional[dict[str, int]]:
        """Token usage from the last successful generation, if available."""
        return dict(self._last_usage) if self._last_usage else None

    async def generate(
        self,
        messages: list[Message],
        **options: object,
    ) -> str:
        """Send a non-streaming chat completion request.

        Args:
            messages: The conversation messages.
            **options: Generation overrides (temperature, max_tokens, etc.).

        Returns:
            The assistant's response text.

        Raises:
            InferenceError: On HTTP errors or malformed responses.
        """
        client = await self._ensure_client()
        request = ChatCompletionRequest(
            model=self.model_id,
            messages=messages,
            stream=False,
            **options,  # type: ignore[arg-type]
        )

        try:
            resp = await client.post(
                "/v1/chat/completions",
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )
        except httpx.TimeoutException as exc:
            raise InferenceError(f"Request timed out after {self.timeout_seconds}s") from exc
        except httpx.RequestError as exc:
            raise InferenceError(f"Request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise InferenceError(
                f"HTTP {resp.status_code}: {resp.text}",
                status_code=resp.status_code,
                body=resp.text,
            )

        try:
            parsed = ChatCompletionResponse.model_validate(resp.json())
        except Exception as exc:
            raise InferenceError(f"Malformed response: {exc}") from exc

        if not parsed.choices:
            raise InferenceError("Response contained no choices")

        # Verify the expected model was used.
        if parsed.model != self.model_id:
            raise InferenceError(
                f"Expected model '{self.model_id}', got '{parsed.model}'"
            )

        # Record token usage when available.
        if parsed.usage:
            self._last_usage = {
                "prompt_tokens": parsed.usage.prompt_tokens,
                "completion_tokens": parsed.usage.completion_tokens,
                "total_tokens": parsed.usage.total_tokens,
            }

        return parsed.choices[0].message.content

    async def stream(
        self,
        messages: list[Message],
        **options: object,
    ) -> AsyncIterator[str]:
        """Stream a chat completion response incrementally.

        Yields text deltas as they arrive from the server.

        Args:
            messages: The conversation messages.
            **options: Generation overrides.

        Yields:
            Incremental text deltas.

        Raises:
            InferenceError: On HTTP errors or malformed responses.
        """
        client = await self._ensure_client()
        request = ChatCompletionRequest(
            model=self.model_id,
            messages=messages,
            stream=True,
            **options,  # type: ignore[arg-type]
        )

        try:
            resp = await client.post(
                "/v1/chat/completions",
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )
        except httpx.TimeoutException as exc:
            raise InferenceError(f"Request timed out after {self.timeout_seconds}s") from exc
        except httpx.RequestError as exc:
            raise InferenceError(f"Request failed: {exc}") from exc

        if resp.status_code >= 400:
            body = await resp.aread()
            raise InferenceError(
                f"HTTP {resp.status_code}: "
                f"{body.decode('utf-8', errors='replace')}",
                status_code=resp.status_code,
                body=body.decode("utf-8", errors="replace"),
            )

        try:
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = StreamingChunk.model_validate(json.loads(data))
                except Exception:
                    # Skip malformed chunks but continue streaming.
                    continue
                for choice in chunk.choices:
                    delta = choice.get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
        except httpx.RequestError as exc:
            raise InferenceError(f"Streaming failed: {exc}") from exc

    async def health(self) -> bool:
        """Check whether the inference server is healthy.

        Returns True if the server responds to GET /v1/models.
        """
        client = await self._ensure_client()
        try:
            resp = await client.get("/v1/models")
            return resp.status_code == 200
        except Exception:
            return False