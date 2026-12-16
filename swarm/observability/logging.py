"""Structured JSON logging on top of the stdlib ``logging`` module.

Emits one JSON object per line: timestamp, level, logger name, message,
plus any structured fields passed via ``extra`` (plus exception info).
Configuration is opt-in via :func:`configure_logging`; components just
use ``logging.getLogger(__name__)``. Optionally also writes JSON lines to
a file (for `swarm metrics`-style inspection later). Logging failures
never propagate to callers.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

_RESERVED = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName",
}


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Structured fields attached via extra={...}.
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        try:
            return json.dumps(payload, default=str)
        except (TypeError, ValueError):
            return json.dumps(
                {"timestamp": payload["timestamp"], "level": payload["level"],
                 "logger": payload["logger"], "message": payload["message"]}
            )


_configured = False


def configure_logging(
    *,
    level: str = "INFO",
    json_logs: bool = True,
    log_file: Optional[str | Path] = None,
) -> None:
    """Configure the ``swarm`` logger tree (idempotent-ish).

    Args:
        level: Minimum level name (DEBUG/INFO/WARNING/ERROR/CRITICAL).
        json_logs: When True (default), emit JSON lines to stderr;
            otherwise fall back to a plain ``LEVEL name: message`` format.
        log_file: Optional path; JSON lines are also appended there.
    """
    global _configured
    root = logging.getLogger("swarm")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    # Drop swarm-managed handlers from a previous configure call.
    for handler in list(root.handlers):
        if getattr(handler, "_swarm_managed", False):
            root.removeHandler(handler)
            handler.close()

    formatter: logging.Formatter = (
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(levelname)s %(name)s: %(message)s")
    )

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    stream_handler._swarm_managed = True  # type: ignore[attr-defined]
    root.addHandler(stream_handler)

    if log_file:
        try:
            file_handler = logging.FileHandler(Path(log_file), encoding="utf-8")
            file_handler.setFormatter(JsonFormatter())
            file_handler._swarm_managed = True  # type: ignore[attr-defined]
            root.addHandler(file_handler)
        except OSError:
            pass  # logging must never break the app

    _configured = True
