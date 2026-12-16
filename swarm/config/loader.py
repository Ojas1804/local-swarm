"""Configuration loading and validation for the swarm runtime.

Loads YAML configuration and validates it with Pydantic models.
Provides clear errors for missing or invalid configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator


class RuntimeConfig(BaseModel):
    mode: str = Field(default="managed", description="Inference server mode: managed or external")
    shutdown_grace_seconds: int = Field(default=10, ge=1, description="Grace period seconds for shutdown")

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, v: str) -> str:
        if v not in ("managed", "external"):
            raise ValueError("runtime.mode must be 'managed' or 'external'")
        return v


class InferenceConfig(BaseModel):
    provider: str = Field(default="mlx-lm", description="Inference provider")
    python_path: str = Field(default=".venv/bin/python", description="Path to Python executable for MLX-LM")
    host: str = Field(default="127.0.0.1", description="Inference server host")
    port: int = Field(default=8080, ge=1, le=65535, description="Inference server port")
    startup_timeout_seconds: int = Field(default=180, ge=1, description="Startup timeout in seconds")


class ModelConfig(BaseModel):
    id: str = Field(..., description="Model identifier (e.g. mlx-community/Qwen3-4B-4bit)")
    max_tokens: int = Field(default=2048, ge=1, description="Maximum tokens per generation")


class SchedulerConfig(BaseModel):
    max_concurrent_requests_per_model: int = Field(default=1, ge=1, description="Max concurrent requests per model")
    request_timeout_seconds: int = Field(default=120, ge=1, description="Request timeout in seconds")


class PersistenceConfig(BaseModel):
    enabled: bool = Field(default=True, description="Persist execution history to SQLite")
    path: str = Field(default="data/swarm.db", description="SQLite database path")
    store_output_previews: bool = Field(
        default=True, description="Store bounded output previews (never full blobs)"
    )


class ObservabilityConfig(BaseModel):
    """Milestone 11: metrics registry persistence + structured logging."""

    enabled: bool = Field(default=True, description="Record metrics and structured logs")
    metrics_path: str = Field(
        default="data/metrics.json",
        description="JSON file the metrics registry flushes to / loads from",
    )
    log_level: str = Field(default="INFO", description="Minimum log level")
    json_logs: bool = Field(
        default=True, description="Emit structured JSON log lines"
    )
    log_file: str = Field(
        default="", description="Optional JSON-lines log file (empty = stderr only)"
    )

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(
                "observability.log_level must be one of "
                "DEBUG, INFO, WARNING, ERROR, CRITICAL"
            )
        return v.upper()


class SwarmConfig(BaseModel):
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    model: ModelConfig
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


def load_config(path: str | Path) -> SwarmConfig:
    """Load and validate a swarm YAML configuration file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A validated SwarmConfig instance.

    Raises:
        ConfigError: If the file is missing, unreadable, or invalid.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigError(f"Configuration path is not a file: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file {config_path}: {exc}") from exc

    try:
        return SwarmConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {config_path}:\n{exc}") from exc


def load_default_config() -> SwarmConfig:
    """Load the default configuration from configs/swarm.yaml."""
    return load_config(Path(__file__).resolve().parents[3] / "configs" / "swarm.yaml")