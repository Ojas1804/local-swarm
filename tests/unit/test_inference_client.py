"""Unit tests for the MLX-LM inference client (ModelProvider)."""

from __future__ import annotations

from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from swarm.inference.client import ModelProvider
from swarm.inference.types import (
    ChatCompletionResponse,
    InferenceError,
    Message,
    StreamingChunk,
    Usage,
)


def _make_response_json(choices: list[dict], usage: dict | None = None) -> dict:
    return {
        "id": "cmpl-123",
        "object": "chat.completion",
        "created": 1000,
        "model": "mlx-community/test-model",
        "choices": choices,
        "usage": usage,
    }


@pytest.fixture
def provider() -> ModelProvider:
    return ModelProvider(
        host="127.0.0.1",
        port=8080,
        model_id="mlx-community/test-model",
        timeout_seconds=5.0,
    )

# ------------------------------------------------------------------
# Initialization
# ------------------------------------------------------------------


def test_provider_init(provider):
    """Provider stores host, port, model_id, and timeout."""
    assert provider.host == "127.0.0.1"
    assert provider.port == 8080
    assert provider.model_id == "mlx-community/test-model"
    assert provider.timeout_seconds == 5.0
    assert provider.base_url == "http://127.0.0.1:8080"
    assert provider.last_usage is None


def test_provider_init_custom_base_url():
    """Custom base_url overrides the constructed one."""
    p = ModelProvider(
        host="127.0.0.1",
        port=8080,
        model_id="test",
        base_url="http://custom:9000",
    )
    assert p.base_url == "http://custom:9000"

# ------------------------------------------------------------------
# generate
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_success(provider):
    """A successful generate returns the assistant's text and records usage."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = _make_response_json(
        choices=[{"index": 0, "message": {"role": "assistant", "content": "Hello!"}}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        result = await provider.generate([Message(role="user", content="Hi")])

    assert result == "Hello!"
    usage = provider.last_usage
    assert usage is not None
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == 15


@pytest.mark.asyncio
async def test_generate_model_mismatch(provider):
    """generate raises InferenceError if the response model doesn't match."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = _make_response_json(
        choices=[{"index": 0, "message": {"role": "assistant", "content": "Hi"}}],
    )
    mock_resp.json.return_value["model"] = "other-model"
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        with pytest.raises(InferenceError, match="Expected model"):
            await provider.generate([Message(role="user", content="Hi")])


@pytest.mark.asyncio
async def test_generate_no_choices(provider):
    """generate raises InferenceError if there are no choices."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "id": "cmpl-123",
        "object": "chat.completion",
        "created": 1000,
        "model": "mlx-community/test-model",
        "choices": [],
    }
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        with pytest.raises(InferenceError, match="no choices"):
            await provider.generate([Message(role="user", content="Hi")])


@pytest.mark.asyncio
async def test_generate_http_error(provider):
    """generate raises InferenceError on HTTP error status."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 500
    mock_resp.text = "Internal Server Error"
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        with pytest.raises(InferenceError, match="HTTP 500"):
            await provider.generate([Message(role="user", content="Hi")])


@pytest.mark.asyncio
async def test_generate_timeout(provider):
    """generate raises InferenceError on timeout."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(side_effect=httpx.TimeoutException("timed out"))

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        with pytest.raises(InferenceError, match="timed out"):
            await provider.generate([Message(role="user", content="Hi")])


@pytest.mark.asyncio
async def test_generate_malformed_response(provider):
    """generate raises InferenceError on malformed JSON response."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"not": "a valid response"}
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        with pytest.raises(InferenceError, match="Malformed response"):
            await provider.generate([Message(role="user", content="Hi")])

# ------------------------------------------------------------------
# stream
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_success(provider):
    """stream yields text deltas from SSE chunks."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 200

    lines = [
        'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"delta": {"content": "Hello"}}]}',
        'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"delta": {"content": " world"}}]}',
        "data: [DONE]",
    ]

    async def aiter_lines():
        for line in lines:
            yield line

    mock_resp.aiter_lines = aiter_lines
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        chunks = [c async for c in provider.stream([Message(role="user", content="Hi")])]

    assert chunks == ["Hello", " world"]


@pytest.mark.asyncio
async def test_stream_http_error(provider):
    """stream raises InferenceError on HTTP error status."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 500
    mock_resp.aread = AsyncMock(return_value=b"Internal Server Error")
    mock_client.post = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        with pytest.raises(InferenceError, match="HTTP 500"):
            async for _ in provider.stream([Message(role="user", content="Hi")]):
                pass

# ------------------------------------------------------------------
# health
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_health_success(provider):
    """health returns True when the server responds 200."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = AsyncMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_client.get = AsyncMock(return_value=mock_resp)

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        assert await provider.health() is True


@pytest.mark.asyncio
async def test_health_failure(provider):
    """health returns False on connection error."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("refused"))

    with patch.object(provider, "_ensure_client", AsyncMock(return_value=mock_client)):
        assert await provider.health() is False


# ------------------------------------------------------------------
# Context manager
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_context_manager(provider):
    """Async context manager creates and closes the client."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    async def _ensure_client_side_effect() -> httpx.AsyncClient:
        provider._client = mock_client
        return mock_client

    with patch.object(
        provider, "_ensure_client", AsyncMock(side_effect=_ensure_client_side_effect)
    ):
        async with provider as p:
            assert p is provider
            assert provider._client is mock_client
        mock_client.aclose.assert_called_once()