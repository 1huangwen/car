from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from .models import ActorContext, AgentSpec, PolicyDecision, ToolSpec
from .policy import PolicyEngine, SafetyAgent
from .registry import ToolRegistry


ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class CapabilityGateway:
    def __init__(self, tools: ToolRegistry, policy: PolicyEngine | None = None, safety: SafetyAgent | None = None) -> None:
        self.tools, self.policy, self.safety = tools, policy or PolicyEngine(), safety or SafetyAgent()
        self._handlers: dict[str, ToolHandler] = {}
        self._failures: dict[str, int] = {}
        self._inflight: set[str] = set()
        self._cancelled: set[str] = set()

    def preflight_model(self, payload: dict[str, Any]) -> PolicyDecision:
        """Run local synchronous safety checks before model invocation."""
        return self.safety.preflight(payload)

    def cancel(self, request_id: str) -> None:
        self._cancelled.add(request_id)

    def disconnect(self, request_id: str) -> None:
        """Transport/service layer hook: disconnect is treated as cancellation."""
        self.cancel(request_id)

    def bind(self, name: str, handler: ToolHandler) -> None:
        self.tools.get(name)
        self._handlers[name] = handler

    async def invoke(self, actor: ActorContext, agent: AgentSpec, name: str, payload: dict[str, Any], request_id: str | None = None) -> dict[str, Any]:
        if request_id and request_id in self._inflight:
            raise RuntimeError("capability request already in flight")
        if request_id:
            self._inflight.add(request_id)
        tool = self.tools.get(name)
        try:
            decision = self.safety.adjudicate(self.policy.evaluate(actor, agent, tool), tool, payload)
            if decision.action != "approve":
                raise PermissionError(f"{decision.action}: {decision.reason}")
            handler = self._handlers.get(name)
            if handler is None:
                raise RuntimeError(f"no handler bound for tool: {name}")
            attempts = min(tool.max_retries, 1) + 1
            for attempt in range(attempts):
                if request_id and request_id in self._cancelled:
                    raise RuntimeError("capability request cancelled")
                try:
                    result = await asyncio.wait_for(handler(payload), timeout=tool.timeout_ms / 1000)
                    self._failures[name] = 0
                    return result
                except (TimeoutError, asyncio.TimeoutError, OSError) as exc:
                    self._failures[name] = self._failures.get(name, 0) + 1
                    if attempt + 1 == attempts:
                        raise RuntimeError(f"tool failed after retries: {name}") from exc
                    await asyncio.sleep(0)
            raise RuntimeError("unreachable")
        finally:
            if request_id:
                self._inflight.discard(request_id)
