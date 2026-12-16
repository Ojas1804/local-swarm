"""Observability package (Milestone 11): metrics + structured logging."""

from swarm.observability.logging import JsonFormatter, configure_logging
from swarm.observability.metrics import (
    MetricsRegistry,
    directory_size_bytes,
    get_metrics,
    load_metrics_file,
    model_disk_bytes,
    peak_rss_bytes,
    reset_metrics,
    set_metrics,
)

__all__ = [
    "JsonFormatter",
    "MetricsRegistry",
    "configure_logging",
    "directory_size_bytes",
    "get_metrics",
    "load_metrics_file",
    "model_disk_bytes",
    "peak_rss_bytes",
    "reset_metrics",
    "set_metrics",
]
