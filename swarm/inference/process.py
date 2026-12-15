"""Low-level subprocess management for the MLX-LM server.

Spawns `mlx_lm.server` via ``asyncio.create_subprocess_exec`` (never a
shell string), captures stdout/stderr non-blocking, and provides graceful
termination with force-kill fallback.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Callable


class SubprocessError(Exception):
    """Raised when subprocess management fails."""


@dataclass
class SubprocessHandle:
    """Handle to a managed subprocess."""

    process: asyncio.Process | None = None
    pid: int | None = None
    returncode: int | None = None
    stdout_lines: list[str] = field(default_factory=list)
    stderr_lines: list[str] = field(default_factory=list)
    owner: bool = False

    @property
    def is_running(self) -> bool:
        """Whether the subprocess is still running."""
        if self.process is None:
            return False
        return self.process.returncode is None


class MLXLMProcess:
    """Manages an `mlx_lm.server` subprocess lifecycle."""

    def __init__(
        self,
        python_path: str,
        host: str,
        port: int,
        model_id: str,
        *,
        owner: bool = True,
        on_stdout: Callable[[str], None] | None = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> None:
        self.python_path = python_path
        self.host = host
        self.port = port
        self.model_id = model_id
        self.owner = owner
        self._on_stdout = on_stdout
        self._on_stderr = on_stderr
        self.handle = SubprocessHandle(owner=owner)
        self._reader_tasks: list[asyncio.Task] = []

    @property
    def is_running(self) -> bool:
        """Whether the managed subprocess is still running."""
        return self.handle.is_running

    @property
    def pid(self) -> int | None:
        """The subprocess PID, if available."""
        return self.handle.pid

    def _log_stdout(self, line: str) -> None:
        self.handle.stdout_lines.append(line)
        if self._on_stdout:
            self._on_stdout(line)

    def _log_stderr(self, line: str) -> None:
        self.handle.stderr_lines.append(line)
        if self._on_stderr:
            self._on_stderr(line)

    async def _pipe_reader(
        self, stream: asyncio.StreamReader | None, callback: Callable[[str], None]
    ) -> None:
        """Read lines from a stream and pass them to a callback."""
        if stream is None:
            return
        while True:
            line = await stream.readline()
            if not line:
                break
            try:
                text = line.decode("utf-8", errors="replace").rstrip("\n")
            except Exception:
                text = str(line)
            callback(text)

    async def start(self) -> None:
        """Spawn `mlx_lm.server` as a subprocess.

        Raises:
            SubprocessError: If the executable cannot be spawned.
        """
        if self.handle.process is not None and self.handle.is_running:
            return

        if not os.path.exists(self.python_path):
            raise SubprocessError(
                f"Python executable not found: {self.python_path}"
            )

        cmd = [
            self.python_path,
            "-m",
            "mlx_lm.server",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--model",
            self.model_id,
        ]

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except (OSError, FileNotFoundError) as exc:
            raise SubprocessError(
                f"Failed to spawn mlx_lm.server: {exc}"
            ) from exc

        self.handle.process = process
        self.handle.pid = process.pid

        self._reader_tasks = [
            asyncio.create_task(self._pipe_reader(process.stdout, self._log_stdout)),
            asyncio.create_task(
                self._pipe_reader(process.stderr, self._log_stderr)
            ),
        ]

        asyncio.create_task(self._monitor_exit(process))

    async def _monitor_exit(self, process: asyncio.Process) -> None:
        """Wait for the process to exit and record the return code."""
        try:
            await process.wait()
        finally:
            self.handle.returncode = process.returncode
            self.handle.process = None

    async def stop(self, grace_seconds: float = 10.0) -> None:
        """Stop the managed subprocess.

        Sends SIGTERM, waits up to ``grace_seconds``, then sends SIGKILL
        if the process has not exited. Only terminates processes this
        application owns.

        Args:
            grace_seconds: Seconds to wait for graceful termination.
        """
        if not self.owner:
            return

        process = self.handle.process
        if process is None or not self.handle.is_running:
            await self._drain_readers()
            return

        try:
            process.terminate()  # SIGTERM
        except ProcessLookupError:
            pass
        except OSError:
            pass

        try:
            await asyncio.wait_for(process.wait(), timeout=grace_seconds)
        except asyncio.TimeoutError:
            try:
                process.kill()  # SIGKILL
            except (ProcessLookupError, OSError):
                pass
            try:
                await process.wait()
            except (ProcessLookupError, OSError):
                pass

        self.handle.returncode = process.returncode
        self.handle.process = None
        await self._drain_readers()

    async def _drain_readers(self) -> None:
        """Wait for stdout/stderr reader tasks to finish."""
        for task in self._reader_tasks:
            if not task.done():
                task.cancel()
        if self._reader_tasks:
            await asyncio.gather(*self._reader_tasks, return_exceptions=True)
        self._reader_tasks = []

    async def kill(self) -> None:
        """Immediately force-kill the subprocess (no graceful wait)."""
        if not self.owner:
            return
        process = self.handle.process
        if process is not None and self.handle.is_running:
            try:
                process.kill()
            except (ProcessLookupError, OSError):
                pass
        self.handle.process = None
        await self._drain_readers()

    def get_logs(self) -> tuple[list[str], list[str]]:
        """Return captured (stdout, stderr) lines."""
        return list(self.handle.stdout_lines), list(self.handle.stderr_lines)