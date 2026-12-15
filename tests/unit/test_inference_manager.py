"""Unit tests for the MLX-LM inference lifecycle manager."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from swarm.config.loader import SwarmConfig
from swarm.inference.manager import (
    InferenceManager,
    InferenceManagerError,
    ModelDownloadRefused,
)


def _make_config(**overrides) -> SwarmConfig:
    data = {
        "runtime": {"mode": "managed", "shutdown_grace_seconds": 10},
        "inference": {
            "provider": "mlx-lm",
            "python_path": "/usr/bin/python3",
            "host": "127.0.0.1",
            "port": 8080,
            "startup_timeout_seconds": 5,
        },
        "model": {"id": "mlx-community/test-model", "max_tokens": 2048},
        "scheduler": {
            "max_concurrent_requests_per_model": 1,
            "request_timeout_seconds": 120,
        },
    }
    data.update(overrides)
    return SwarmConfig.model_validate(data)


@pytest.fixture
def config() -> SwarmConfig:
    return _make_config()


@pytest.fixture
def manager(config) -> InferenceManager:
    return InferenceManager(config, confirm_download=lambda model_id: True)

# ------------------------------------------------------------------
# Environment validation
# ------------------------------------------------------------------


def test_validate_environment_missing_python(manager):
    """A missing Python executable raises InferenceManagerError."""
    manager.inference.python_path = "/nonexistent/python"
    with pytest.raises(InferenceManagerError, match="not found"):
        manager._validate_environment()


def test_validate_environment_missing_mlx_lm(manager):
    """A missing mlx-lm installation raises InferenceManagerError."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "mlx_lm":
            raise ImportError("No module named 'mlx_lm'")
        return original_import(name, *args, **kwargs)

    builtins.__import__ = mock_import
    try:
        with pytest.raises(InferenceManagerError, match="mlx-lm is not installed"):
            manager._validate_environment()
    finally:
        builtins.__import__ = original_import

# ------------------------------------------------------------------
# Model cache
# ------------------------------------------------------------------


@patch("pathlib.Path.home")
def test_model_cached_true(mock_home, tmp_path, manager):
    """A cached model is detected."""
    cache_dir = tmp_path / ".cache" / "huggingface" / "hub"
    model_dir = cache_dir / "models--mlx-community--test-model"
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors").write_text("dummy")
    mock_home.return_value = tmp_path

    assert manager._model_cached("mlx-community/test-model") is True


@patch("pathlib.Path.home")
def test_model_cached_false(mock_home, tmp_path, manager):
    """An uncached model returns False."""
    cache_dir = tmp_path / ".cache" / "huggingface" / "hub"
    cache_dir.mkdir(parents=True)
    mock_home.return_value = tmp_path

    assert manager._model_cached("mlx-community/test-model") is False

# ------------------------------------------------------------------
# Download approval
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensure_model_available_cached(manager):
    """If the model is cached, no download is requested."""
    with patch.object(manager, "_model_cached", return_value=True):
        await manager._ensure_model_available()  # should not raise


@pytest.mark.asyncio
async def test_ensure_model_available_download_refused(config):
    """If the user declines download, ModelDownloadRefused is raised."""
    mgr = InferenceManager(config, confirm_download=lambda model_id: False)
    with patch.object(mgr, "_model_cached", return_value=False):
        with pytest.raises(ModelDownloadRefused, match="declined"):
            await mgr._ensure_model_available()


@pytest.mark.asyncio
async def test_ensure_model_available_no_callback(config):
    """If no callback and model missing, ModelDownloadRefused is raised."""
    mgr = InferenceManager(config, confirm_download=None)
    with patch.object(mgr, "_model_cached", return_value=False):
        with pytest.raises(ModelDownloadRefused, match="confirmation callback"):
            await mgr._ensure_model_available()

# ------------------------------------------------------------------
# Endpoint validation
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_endpoint_invalid_port(config):
    """An invalid port raises InferenceManagerError."""
    config.inference.port = 99999
    mgr = InferenceManager(config)
    with pytest.raises(InferenceManagerError, match="Invalid inference port"):
        await mgr._check_endpoint()

# ------------------------------------------------------------------
# Start / stop lifecycle (mocked process + health)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_success(manager):
    """A successful start sets ready=True and marks the process as running."""
    mock_process = MagicMock()
    mock_process.is_running = True
    mock_process.pid = 12345
    mock_process.start = AsyncMock()
    mock_process.stop = AsyncMock()
    mock_process.get_logs = MagicMock(return_value=([], []))

    mock_health = MagicMock()
    mock_health.wait_until_healthy = AsyncMock(return_value=True)
    mock_health.check_once = AsyncMock(return_value=True)

    with patch.object(
        manager, "_validate_environment"
    ), patch.object(
        manager, "_ensure_model_available", AsyncMock()
    ), patch.object(
        manager, "_check_endpoint", AsyncMock()
    ), patch.object(
        manager, "_spawn_server", new=AsyncMock()
    ), patch.object(
        manager, "_wait_for_readiness", AsyncMock(return_value=True)
    ):
        # Manually set up the process and health objects
        manager._process = mock_process
        manager._health = mock_health
        manager._client = MagicMock()

        await manager.start()

    assert manager.is_ready is True
    assert manager.is_running is True


@pytest.mark.asyncio
async def test_start_readiness_timeout(manager):
    """A readiness timeout raises InferenceManagerError."""
    mock_process = MagicMock()
    mock_process.is_running = True
    mock_process.get_logs = MagicMock(return_value=([], ["model load failed"]))

    with patch.object(
        manager, "_validate_environment"
    ), patch.object(
        manager, "_ensure_model_available", AsyncMock()
    ), patch.object(
        manager, "_check_endpoint", AsyncMock()
    ), patch.object(
        manager, "_spawn_server", new=AsyncMock()
    ), patch.object(
        manager, "_wait_for_readiness", AsyncMock(return_value=False)
    ):
        manager._process = mock_process
        with pytest.raises(InferenceManagerError, match="did not become ready"):
            await manager.start()

    assert manager.is_ready is False


@pytest.mark.asyncio
async def test_stop_managed_mode(manager):
    """Stop in managed mode terminates the owned process."""
    mock_process = MagicMock()
    mock_process.stop = AsyncMock()
    manager._process = mock_process
    manager._ready = True

    await manager.stop()

    mock_process.stop.assert_called_once()
    assert manager._process is None
    assert manager._ready is False


@pytest.mark.asyncio
async def test_stop_external_mode_does_not_terminate():
    """Stop in external mode does not terminate the process."""
    config = _make_config(**{"runtime": {"mode": "external"}})
    mgr = InferenceManager(config, confirm_download=lambda m: True)
    mock_process = MagicMock()
    mock_process.stop = AsyncMock()
    mgr._process = mock_process
    mgr._ready = True

    await mgr.stop()

    mock_process.stop.assert_not_called()
    assert mgr._ready is False


@pytest.mark.asyncio
async def test_health_delegates():
    """health() delegates to the health checker."""
    config = _make_config()
    mgr = InferenceManager(config)
    mock_health = MagicMock()
    mock_health.check_once = AsyncMock(return_value=True)
    mgr._health = mock_health
    mgr._client = MagicMock()

    result = await mgr.health()
    assert result is True
    mock_health.check_once.assert_called_once_with(mgr._client)


@pytest.mark.asyncio
async def test_health_no_client_returns_false(manager):
    """health() returns False when no client is configured."""
    assert await manager.health() is False