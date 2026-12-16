"""Base implementation for agents that use the shared inference provider.

Agents may request tool calls (Milestone 8): they emit a JSON block
``{"tool_calls": [{"tool": ..., "inputs": {...}}, ...]}`` in their
response, the runtime validates and executes those calls through the
``ToolRegistry`` (see ``swarm.tools``), and feeds each result back as a
``role="tool"`` message. The loop is bounded by
``max_tool_rounds`` so a model cannot loop forever requesting tools.
The runtime is the only thing that executes tools — model text never
becomes unrestricted shell execution.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from swarm.agents.base import Agent, AgentResult, Task, TaskStatus
from swarm.agents.context import AgentContext
from swarm.inference.client import ModelProvider
from swarm.tools.base import ToolContext, ToolResult
from swarm.tools.registry import ToolRegistry


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool-call requests from model output.

    Looks for a JSON object (fenced or raw) containing a non-empty
    ``tool_calls`` list of ``{"tool": <name>, "inputs": {...}}``
    entries. Returns a list of ``{"tool": str, "inputs": dict}``
    normalized entries (malformed entries are skipped), or an empty
    list when the output contains no tool requests.
    """
    if not text or not text.strip():
        return []
    candidate: Optional[str] = None
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        candidate = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start : end + 1]
    if candidate is None:
        return []
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    calls = data.get("tool_calls")
    if not isinstance(calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for entry in calls:
        if not isinstance(entry, dict):
            continue
        name = entry.get("tool")
        inputs = entry.get("inputs", {})
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(inputs, dict):
            inputs = {}
        normalized.append({"tool": name, "inputs": inputs})
    return normalized


def _format_tool_result(result: ToolResult) -> str:
    """Render a tool result as feedback text for the model."""
    payload: dict[str, Any] = {
        "tool": result.tool_name,
        "status": result.status.value,
    }
    if result.ok:
        payload["output"] = result.output
    else:
        payload["error"] = result.error or "tool call failed"
    return json.dumps(payload)


class InferenceAgent(Agent):
    """Base agent that executes tasks using the shared ModelProvider.

    Subclasses define their id, name, capabilities, system prompt, and
    permissions. The execute() method builds an AgentContext from the
    task and delegates text generation to the shared inference provider.

    Tool support (Milestone 8): when a ``ToolRegistry`` is attached
    (via ``tool_registry=`` or per-execution context
    ``context["tool_registry"]``), the agent advertises only the tools
    its permissions allow, and any tool requests in the model output
    are executed by the runtime through the registry — permission
    checks, input validation, approval gates, timeouts and call
    logging all happen inside ``Tool.execute``/``ToolRegistry.call``.
    """

    model_provider: ModelProvider | None = None
    # Declared as fields so Pydantic allows assignment (same pattern
    # as ``model_provider`` above); runtime collaborators, not data.
    tool_registry: Optional[ToolRegistry] = None
    max_tool_rounds: int = 3

    def __init__(
        self,
        id: str,
        name: str,
        capabilities: set[str],
        system_prompt: str,
        permissions: set[str],
        model_provider: ModelProvider,
        *,
        tool_registry: Optional[ToolRegistry] = None,
        max_tool_rounds: int = 3,
    ) -> None:
        super().__init__(
            id=id,
            name=name,
            capabilities=capabilities,
            system_prompt=system_prompt,
            permissions=permissions,
        )
        self.model_provider = model_provider
        self.tool_registry = tool_registry
        self.max_tool_rounds = max(0, int(max_tool_rounds))

    # ------------------------------------------------------------------
    # Tool helpers
    # ------------------------------------------------------------------

    def _resolve_registry(self, context: dict[str, Any]) -> Optional[ToolRegistry]:
        """Per-execution registry wins over the agent-attached one."""
        reg = (context or {}).get("tool_registry")
        if isinstance(reg, ToolRegistry):
            return reg
        return self.tool_registry

    def _tool_catalog(self, registry: ToolRegistry) -> str:
        """Render the permission-scoped tool catalog for the prompt."""
        tools = registry.allowed_tools_for(self.permissions)
        if not tools:
            return ""
        lines = [
            "You may request tools by replying with a JSON block:",
            '{"tool_calls": [{"tool": "<name>", "inputs": {...}}]}',
            "Available tools:",
        ]
        for tool in tools:
            lines.append(
                f"- {tool.name} (permission: {tool.permission}): "
                f"{tool.description}"
            )
        lines.append(
            "Request tools only when needed; otherwise answer directly."
        )
        return "\n".join(lines)

    async def _execute_tool_requests(
        self,
        calls: list[dict[str, Any]],
        registry: ToolRegistry,
        task: Task,
        context: dict[str, Any],
    ) -> str:
        """Execute requested tool calls and return feedback text."""
        tool_context = ToolContext(
            agent_id=self.id,
            task_id=task.id,
            permissions=set(self.permissions),
            workspace=context.get("workspace") if isinstance(context, dict) else None,
            approved=bool(context.get("tools_approved"))
            if isinstance(context, dict)
            else False,
        )
        rendered: list[str] = []
        for call in calls:
            result = await registry.call(call["tool"], call["inputs"], tool_context)
            rendered.append(_format_tool_result(result))
        return "\n".join(rendered)

    async def execute(self, task: Task, context: dict[str, Any]) -> AgentResult:
        """Execute a task using the shared inference provider.

        Builds an AgentContext, constructs the message list (system +
        user), streams or generates a response, and returns a structured
        AgentResult.
        """
        agent_context = AgentContext(
            task_id=task.id,
            agent_id=self.id,
            system_prompt=self.system_prompt,
            task_description=task.description,
            task_data=task.context,
            metadata=context,
        )

        system_prompt = self.system_prompt
        registry = self._resolve_registry(context)
        if registry is not None:
            catalog = self._tool_catalog(registry)
            if catalog:
                system_prompt = f"{system_prompt}\n\n{catalog}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Task: {task.description}\n\nContext: {task.context}",
            },
        ]

        tool_calls_made: list[str] = []
        try:
            output = await self.model_provider.generate(
                messages,
                temperature=0.7,
                max_tokens=2048,
            )

            # Bounded tool-call loop (Milestone 8): the runtime — never
            # the model — validates and executes requested tools.
            rounds = 0
            while registry is not None and rounds < self.max_tool_rounds:
                calls = parse_tool_calls(output)
                if not calls:
                    break
                rounds += 1
                tool_calls_made.extend(c["tool"] for c in calls)
                feedback = await self._execute_tool_requests(
                    calls, registry, task, context
                )
                messages.append({"role": "assistant", "content": output})
                messages.append({"role": "tool", "content": feedback})
                output = await self.model_provider.generate(
                    messages,
                    temperature=0.7,
                    max_tokens=2048,
                )

            metadata: dict[str, Any] = {
                "agent_context": agent_context.to_dict(),
                "token_usage": self.model_provider.last_usage,
            }
            if tool_calls_made:
                metadata["tool_calls"] = tool_calls_made
            return AgentResult(
                task_id=task.id,
                agent_id=self.id,
                status=TaskStatus.COMPLETED,
                output=output,
                metadata=metadata,
            )
        except Exception as exc:  # noqa: BLE001
            return AgentResult(
                task_id=task.id,
                agent_id=self.id,
                status=TaskStatus.FAILED,
                output="",
                error=str(exc),
                metadata={"agent_context": agent_context.to_dict()},
            )