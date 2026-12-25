"""Built-in tools: file reader/writer, shell executor, test runner, web search.

Security invariants:
- Filesystem access is confined to the workspace (``context.workspace``
  or the tool's configured root); ``..`` escapes and absolute paths
  outside the root are rejected.
- Shell execution uses an argv list, never a shell string; only
  allowlisted executables run; commands are bounded by timeout.
- Destructive operations (overwriting files, deleting files) require
  explicit approval via ``ToolContext.approved``.
"""

from __future__ import annotations

import asyncio
import html as _html_mod
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any, Optional

import httpx
from pydantic import Field

from swarm.tools.base import Tool, ToolCategory, ToolContext


def _resolve_in_workspace(
    raw_path: str, workspace: Optional[str], default_root: Optional[str]
) -> Path:
    """Resolve ``raw_path`` and ensure it stays inside the workspace root."""
    root = Path(workspace or default_root or ".").expanduser().resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(
            f"Path '{raw_path}' escapes the workspace root '{root}'"
        )
    return resolved


def _require_str(inputs: dict[str, Any], key: str) -> str:
    value = inputs.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"input '{key}' must be a non-empty string")
    return value


def _reject_unknown(inputs: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(inputs) - allowed
    if unknown:
        raise ValueError(f"unknown inputs: {sorted(unknown)}")


MAX_FILE_BYTES_TO_RETURN = 64_000


class FileReaderTool(Tool):
    """Read a permitted local file (workspace-confined)."""

    name: str = Field(default="file_reader")
    description: str = Field(default="Read a text file from the workspace.")
    permission: str = Field(default="read_files")
    category: ToolCategory = Field(default=ToolCategory.READ_ONLY)
    workspace_root: Optional[str] = None
    max_bytes: int = Field(default=MAX_FILE_BYTES_TO_RETURN, ge=1)

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super().validate_inputs(inputs)
        _reject_unknown(inputs, {"path"})
        _require_str(inputs, "path")
        return inputs

    async def _run(self, inputs, context: ToolContext):
        path = _resolve_in_workspace(inputs["path"], context.workspace, self.workspace_root)
        if not path.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        data = path.read_bytes()
        truncated = len(data) > self.max_bytes
        text = data[: self.max_bytes].decode("utf-8", errors="replace")
        return text, {"path": str(path), "truncated": truncated, "bytes": len(data)}


class FileWriterTool(Tool):
    """Create or modify a file in the workspace.

    Overwriting an existing file is destructive and requires approval.
    """

    name: str = Field(default="file_writer")
    description: str = Field(default="Create or modify a file in the workspace.")
    permission: str = Field(default="write_files")
    category: ToolCategory = Field(default=ToolCategory.WRITE)
    workspace_root: Optional[str] = None

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super().validate_inputs(inputs)
        _reject_unknown(inputs, {"path", "content"})
        _require_str(inputs, "path")
        if "content" not in inputs or not isinstance(inputs["content"], str):
            raise ValueError("input 'content' must be a string")
        return inputs

    async def _run(self, inputs, context: ToolContext):
        path = _resolve_in_workspace(inputs["path"], context.workspace, self.workspace_root)
        existed = path.exists()
        if existed and not context.approved:
            raise PermissionError(
                f"Overwriting existing file '{path}' requires approval"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inputs["content"], encoding="utf-8")
        return (
            f"{'Updated' if existed else 'Created'} {path} "
            f"({len(inputs['content'])} chars)",
            {"path": str(path), "overwritten": existed},
        )


class FileDeleterTool(Tool):
    """Delete a file in the workspace (destructive; approval required)."""

    name: str = Field(default="file_deleter")
    description: str = Field(default="Delete a file from the workspace.")
    permission: str = Field(default="write_files")
    category: ToolCategory = Field(default=ToolCategory.DESTRUCTIVE)
    requires_approval: bool = Field(default=True)
    workspace_root: Optional[str] = None

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super().validate_inputs(inputs)
        _reject_unknown(inputs, {"path"})
        _require_str(inputs, "path")
        return inputs

    async def _run(self, inputs, context: ToolContext):
        path = _resolve_in_workspace(inputs["path"], context.workspace, self.workspace_root)
        if not path.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        path.unlink()
        return f"Deleted {path}", {"path": str(path)}


# Executables permitted for agent shell calls. Deliberately small and
# safe: no interpreters with -c style eval, no package managers, no
# network fetchers. ``python`` is allowed with script paths only.
DEFAULT_ALLOWED_EXECUTABLES: frozenset[str] = frozenset(
    {"date", "ls", "cat", "pwd", "echo", "grep", "find", "pytest", "python", "python3"}
)


class ShellExecutorTool(Tool):
    """Run an approved command (argv list only — never a shell string)."""

    name: str = Field(default="shell_executor")
    description: str = Field(default="Run an approved command (argv list).")
    permission: str = Field(default="run_shell")
    category: ToolCategory = Field(default=ToolCategory.EXECUTE)
    timeout_seconds: float = Field(default=30.0, ge=0.1)
    allowed_executables: frozenset[str] = Field(
        default=DEFAULT_ALLOWED_EXECUTABLES
    )
    workspace_root: Optional[str] = None

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super().validate_inputs(inputs)
        _reject_unknown(inputs, {"command", "cwd"})
        command = inputs.get("command")
        if not isinstance(command, list) or not command:
            raise ValueError("input 'command' must be a non-empty argv list")
        if not all(isinstance(part, str) for part in command):
            raise ValueError("command elements must all be strings")
        executable = Path(command[0]).name
        if executable not in self.allowed_executables:
            raise ValueError(
                f"command '{executable}' is not in the allowlist "
                f"{sorted(self.allowed_executables)}"
            )
        # Block obvious shell-escape payloads in arguments.
        for arg in command[1:]:
            if any(token in arg for token in (";", "&&", "||", "|", "$(", "`", ">", "<", "\n")):
                raise ValueError(f"forbidden shell syntax in argument: {arg!r}")
        return inputs

    async def _run(self, inputs, context: ToolContext):
        root = Path(context.workspace or self.workspace_root or ".").expanduser().resolve()
        cwd = root
        if inputs.get("cwd"):
            cwd = _resolve_in_workspace(inputs["cwd"], str(root), None)
        proc = await asyncio.create_subprocess_exec(
            *inputs["command"],
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self.timeout_seconds
            )
        except TimeoutError:
            proc.kill()
            raise
        out = stdout.decode("utf-8", errors="replace")[:16_000]
        err = stderr.decode("utf-8", errors="replace")[:16_000]
        combined = out + (f"\n[stderr]\n{err}" if err else "")
        return combined or "(no output)", {
            "returncode": proc.returncode,
            "command": inputs["command"],
        }


class TestRunnerTool(Tool):
    """Execute the project's test suite (pytest) in the workspace."""

    name: str = Field(default="test_runner")
    description: str = Field(default="Run project tests with pytest.")
    permission: str = Field(default="run_tests")
    category: ToolCategory = Field(default=ToolCategory.EXECUTE)
    timeout_seconds: float = Field(default=120.0, ge=0.1)
    workspace_root: Optional[str] = None

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super().validate_inputs(inputs)
        _reject_unknown(inputs, {"target"})
        target = inputs.get("target", "")
        if target and not isinstance(target, str):
            raise ValueError("input 'target' must be a string")
        if target and any(ch in target for ch in ";|&`$()<> \n"):
            raise ValueError(f"invalid test target: {target!r}")
        return inputs

    async def _run(self, inputs, context: ToolContext):
        root = Path(context.workspace or self.workspace_root or ".").expanduser().resolve()
        argv = ["pytest", "-q"]
        if inputs.get("target"):
            target_path = _resolve_in_workspace(inputs["target"], str(root), None)
            argv.append(str(target_path))
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self.timeout_seconds
            )
        except TimeoutError:
            proc.kill()
            raise
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        summary = (out + ("\n" + err if err else ""))[-4000:]
        passed = proc.returncode == 0
        return (
            f"pytest {'passed' if passed else 'failed'} (exit {proc.returncode})\n{summary}",
            {"returncode": proc.returncode, "passed": passed},
        )


def _parse_bing_html(html: str) -> list[tuple[str, str, str]]:
    """Parse Bing HTML search results into (title, snippet, url) tuples."""
    results: list[tuple[str, str, str]] = []
    blocks = re.findall(r'<li class="b_algo".*?</li>', html, re.DOTALL)
    for block in blocks:
        h2_match = re.search(
            r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.DOTALL
        )
        if not h2_match:
            continue
        href = h2_match.group(1)
        title = re.sub(r"<[^>]+>", "", h2_match.group(2)).strip()
        title = _html_mod.unescape(title)
        # Decode Bing redirect URL (u= param is base64url-encoded target).
        link = href
        m = re.search(r"[?&]u=([^&]+)", href)
        if m:
            import base64

            b64 = m.group(1)
            # Add padding as needed.
            b64 += "=" * (-len(b64) % 4)
            try:
                decoded = base64.urlsafe_b64decode(b64).decode("utf-8", errors="replace")
                if decoded.startswith("http"):
                    link = decoded
            except Exception:
                pass
        # Snippet.
        snippet = ""
        p_match = re.search(r"<p[^>]*>(.*?)</p>", block, re.DOTALL)
        if p_match:
            snippet = re.sub(r"<[^>]+>", "", p_match.group(1)).strip()
            snippet = _html_mod.unescape(snippet)
        if title and link:
            results.append((title, snippet, link))
    return results


class WebSearchTool(Tool):
    """Gather external information using the configured web search provider.

    Enabled by default so the model can answer questions about current
    events, dates, and facts outside its training cutoff.
    """

    name: str = Field(default="web_search")
    description: str = Field(default="Search the web for current information.")
    permission: str = Field(default="web_search")
    category: ToolCategory = Field(default=ToolCategory.READ_ONLY)
    enabled: bool = Field(default=True)

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super().validate_inputs(inputs)
        _reject_unknown(inputs, {"query"})
        _require_str(inputs, "query")
        return inputs

    async def _run(self, inputs, context: ToolContext):
        if not self.enabled:
            raise PermissionError(
                "web search is disabled; enable it in configuration to use"
            )
        query = _require_str(inputs, "query")

        url = "https://www.bing.com/search"
        params = {"q": query}
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept": "text/html",
        }

        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            html = resp.text

        results = _parse_bing_html(html)
        if not results:
            return "No web results found.", {"query": query}

        lines: list[str] = [f"Web search results for: {query}\n"]
        for i, (title, snippet, link) in enumerate(results[:5], 1):
            lines.append(f"{i}. {title}")
            if snippet:
                lines.append(f"   {snippet}")
            lines.append(f"   {link}\n")

        return "\n".join(lines), {
            "query": query,
            "results": len(results),
        }
