"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest

from swarm.config.loader import ConfigError, SwarmConfig, load_config

VALID_CONFIG = """
runtime:
  mode: managed
  shutdown_grace_seconds: 10

inference:
  provider: mlx-lm
  python_path: .venv/bin/python
  host: 127.0.0.1
  port: 8080
  startup_timeout_seconds: 180

model:
  id: mlx-community/Qwen3-4B-4bit
  max_tokens: 2048

scheduler:
  max_concurrent_requests_per_model: 1
  request_timeout_seconds: 120
"""


def _write_config(content: str) -> Path:
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)


def test_load_valid_config():
    """A valid YAML config should load and validate successfully."""
    path = _write_config(VALID_CONFIG)
    try:
        config = load_config(path)
        assert isinstance(config, SwarmConfig)
        assert config.runtime.mode == "managed"
        assert config.inference.provider == "mlx-lm"
        assert config.inference.host == "127.0.0.1"
        assert config.inference.port == 8080
        assert config.model.id == "mlx-community/Qwen3-4B-4bit"
        assert config.model.max_tokens == 2048
        assert config.scheduler.max_concurrent_requests_per_model == 1
    finally:
        path.unlink(missing_ok=True)


def test_load_missing_config():
    """A missing config file should raise ConfigError."""
    with pytest.raises(ConfigError, match="not found"):
        load_config(Path("/nonexistent/path.yaml"))


def test_load_invalid_yaml():
    """Invalid YAML should raise ConfigError."""
    path = _write_config("runtime: mode: [bad yaml")
    try:
        with pytest.raises(ConfigError, match="Invalid YAML"):
            load_config(path)
    finally:
        path.unlink(missing_ok=True)


def test_defaults_applied():
    """Missing optional fields should use defaults."""
    minimal = """
model:
  id: mlx-community/test-model
"""
    path = _write_config(minimal)
    try:
        config = load_config(path)
        assert config.runtime.mode == "managed"
        assert config.runtime.shutdown_grace_seconds == 10
        assert config.inference.provider == "mlx-lm"
        assert config.inference.port == 8080
        assert config.scheduler.max_concurrent_requests_per_model == 1
    finally:
        path.unlink(missing_ok=True)


def test_invalid_runtime_mode():
    """An invalid runtime mode should raise ConfigError."""
    bad = VALID_CONFIG.replace("mode: managed", "mode: external-fast")
    path = _write_config(bad)
    try:
        with pytest.raises(ConfigError, match="must be 'managed' or 'external'"):
            load_config(path)
    finally:
        path.unlink(missing_ok=True)


def test_missing_required_model_id():
    """A config without the required model.id should raise ConfigError."""
    bad = VALID_CONFIG.replace("  id: mlx-community/Qwen3-4B-4bit", "")
    path = _write_config(bad)
    try:
        with pytest.raises(ConfigError):
            load_config(path)
    finally:
        path.unlink(missing_ok=True)