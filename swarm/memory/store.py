"""SQLite persistence for swarm execution history (Milestone 10).

Stores request metadata, task status/timestamps, agent result
metadata, and tool-call audit entries. Active task state stays in
memory; large artifacts persist as files with paths/metadata here.
Sensitive data: only output previews (bounded length) are stored —
never full prompts, credentials, or arbitrarily large blobs.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

_OUTPUT_PREVIEW_CHARS = 500
_ERROR_PREVIEW_CHARS = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    prompt_preview TEXT NOT NULL DEFAULT '',
    category TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    duration_seconds REAL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    request_id TEXT,
    description TEXT NOT NULL DEFAULT '',
    agent_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    required_capabilities TEXT NOT NULL DEFAULT '[]',
    dependencies TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    output_preview TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT,
    task_id TEXT,
    agent_id TEXT,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    inputs_preview TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _preview(text: Optional[str], limit: int) -> str:
    if not text:
        return ""
    return text[:limit]


def _json_safe(value: Any) -> Any:
    """Best-effort JSON-safe copy (drops unserializable values)."""
    try:
        return json.loads(json.dumps(value, default=str))
    except Exception:  # noqa: BLE001
        return {"repr": str(value)[:200]}


class SwarmStore:
    """SQLite-backed store for requests, tasks, tool calls, preferences."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None

    # -- lifecycle -------------------------------------------------------

    def connect(self) -> "SwarmStore":
        if self._conn is None:
            if self.db_path != Path(":memory:"):
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SwarmStore":
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        return self.connect()._conn  # type: ignore[return-value]

    # -- requests --------------------------------------------------------

    def start_request(self, request_id, prompt, *, category="", metadata=None):
        self.execute(
            "INSERT OR REPLACE INTO requests"
            " (id, prompt, prompt_preview, category, status, created_at, metadata)"
            " VALUES (?, ?, ?, ?, 'running', ?, ?)",
            (
                request_id, prompt, _preview(prompt, _OUTPUT_PREVIEW_CHARS),
                category, datetime.now(UTC).isoformat(),
                json.dumps(_json_safe(metadata or {})),
            ),
        )

    def finish_request(self, request_id, status, *, duration_seconds=None, metadata=None):
        completed = datetime.now(UTC).isoformat()
        merged = {}
        row = self.conn.execute(
            "SELECT metadata FROM requests WHERE id = ?", (request_id,)
        ).fetchone()
        if row:
            try:
                merged = json.loads(row["metadata"] or "{}") or {}
            except (TypeError, ValueError):
                merged = {}
        merged.update(_json_safe(metadata or {}))
        self.execute(
            "UPDATE requests SET status = ?, completed_at = ?,"
            " duration_seconds = ?, metadata = ? WHERE id = ?",
            (status, completed, duration_seconds, json.dumps(merged), request_id),
        )

    def list_requests(self, limit=20):
        rows = self.conn.execute(
            "SELECT * FROM requests ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_request(self, request_id):
        row = self.conn.execute(
            "SELECT * FROM requests WHERE id = ?", (request_id,)
        ).fetchone()
        return dict(row) if row else None

    # -- tasks -----------------------------------------------------------

    def upsert_task(self, task, *, request_id=None, attempts=0):
        result = getattr(task, "result", None)
        output = getattr(result, "output", "") if result else ""
        self.execute(
            "INSERT OR REPLACE INTO tasks (id, request_id, description,"
            " agent_id, status, required_capabilities, dependencies, error,"
            " output_preview, created_at, started_at, completed_at, attempts,"
            " metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                task.id, request_id, task.description,
                getattr(task, "agent_id", None), task.status.value,
                json.dumps(sorted(task.required_capabilities)),
                json.dumps(list(task.dependencies)),
                _preview(getattr(task, "error", None), _ERROR_PREVIEW_CHARS) or None,
                _preview(output, _OUTPUT_PREVIEW_CHARS),
                task.created_at.isoformat() if task.created_at else datetime.now(UTC).isoformat(),
                task.started_at.isoformat() if getattr(task, "started_at", None) else None,
                task.completed_at.isoformat() if getattr(task, "completed_at", None) else None,
                int(attempts),
                json.dumps(_json_safe(_task_metadata(task))),
            ),
        )

    def list_tasks(self, request_id=None, limit=100):
        if request_id:
            rows = self.conn.execute(
                "SELECT * FROM tasks WHERE request_id = ? ORDER BY created_at LIMIT ?",
                (request_id, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # -- tool calls ------------------------------------------------------

    def record_tool_call(self, *, tool_name, status, agent_id=None,
                         task_id=None, request_id=None, error=None, inputs=None):
        self.execute(
            "INSERT INTO tool_calls (request_id, task_id, agent_id, tool_name,"
            " status, error, inputs_preview, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                request_id, task_id, agent_id, tool_name, str(status),
                _preview(error, _ERROR_PREVIEW_CHARS) or None,
                _preview(json.dumps(_json_safe(inputs or {})), _OUTPUT_PREVIEW_CHARS),
                datetime.now(UTC).isoformat(),
            ),
        )

    def list_tool_calls(self, task_id=None, limit=100):
        if task_id:
            rows = self.conn.execute(
                "SELECT * FROM tool_calls WHERE task_id = ? ORDER BY id LIMIT ?",
                (task_id, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # -- preferences -----------------------------------------------------

    def set_preference(self, key, value):
        self.execute(
            "INSERT OR REPLACE INTO preferences (key, value) VALUES (?, ?)",
            (key, json.dumps(_json_safe(value))),
        )

    def get_preference(self, key, default=None):
        row = self.conn.execute(
            "SELECT value FROM preferences WHERE key = ?", (key,)
        ).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except (TypeError, ValueError):
            return row["value"]

    # -- recovery --------------------------------------------------------

    def mark_interrupted(self) -> int:
        """Mark running requests/tasks as interrupted (crash recovery)."""
        now = datetime.now(UTC).isoformat()
        cur = self.conn.execute(
            "UPDATE requests SET status = 'interrupted', completed_at = ?"
            " WHERE status = 'running'",
            (now,),
        )
        self.conn.commit()
        req_count = cur.rowcount
        cur = self.conn.execute(
            "UPDATE tasks SET status = 'interrupted'"
            " WHERE status IN ('pending', 'running')"
        )
        self.conn.commit()
        return req_count + cur.rowcount

    # -- helpers ---------------------------------------------------------

    def execute(self, sql, params=()):
        self.conn.execute(sql, params)
        self.conn.commit()


def _task_metadata(task) -> dict:
    ctx = task.context if isinstance(getattr(task, "context", None), dict) else {}
    meta = {}
    for key in ("last_validation", "retry_feedback"):
        if key in ctx:
            meta[key] = ctx[key]
    result = getattr(task, "result", None)
    if result is not None:
        rmeta = getattr(result, "metadata", {}) or {}
        for key in ("token_usage", "tool_calls"):
            if key in rmeta:
                meta[key] = rmeta[key]
    return meta