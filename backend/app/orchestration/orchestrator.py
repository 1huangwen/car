from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from .gateway import CapabilityGateway
from .models import TaskEvent, TaskFailure, TaskRequest, TaskResult, TaskStep
from .registry import AgentRegistry


class Orchestrator:
    def __init__(self, agents: AgentRegistry, gateway: CapabilityGateway) -> None:
        self.agents, self.gateway = agents, gateway
        self._results: dict[str, TaskResult] = {}
        self._cancelled: set[str] = set()

    def cancel(self, task_id: str) -> bool:
        """Request safe cancellation; execution stops before the next step."""
        self._cancelled.add(str(task_id))
        return True

    async def run(
        self,
        request: TaskRequest,
        event_sink: Callable[[TaskEvent], Awaitable[None]] | None = None,
    ) -> TaskResult:
        if request.idempotency_key and request.idempotency_key in self._results:
            return self._results[request.idempotency_key]
        events = [self._event(request, "task.started")]
        if event_sink is not None:
            await event_sink(events[0])
        try:
            result = await asyncio.wait_for(
                self._execute(request, events, event_sink), timeout=request.deadline_ms / 1000
            )
        except TimeoutError:
            failure = TaskFailure(code="TASK_DEADLINE_EXCEEDED", message="task deadline exceeded", retryable=True)
            events.append(self._event(request, "task.timed_out", failure.model_dump()))
            result = TaskResult(
                task_id=request.task_id,
                status="failed",
                errors=[failure.message],
                failures=[failure],
                events=tuple(events),
            )
        if request.idempotency_key:
            self._results[request.idempotency_key] = result
        return result

    async def _execute(
        self,
        request: TaskRequest,
        events: list[TaskEvent],
        event_sink: Callable[[TaskEvent], Awaitable[None]] | None = None,
    ) -> TaskResult:
        outputs: dict[str, object] = {}
        completed: set[str] = set()
        current_step: str | None = None
        try:
            pending = list(request.steps) or [
                TaskStep(step_id=f"{plan.plan_id}:{index}", capability=capability)
                for plan in request.service_plan
                for index, capability in enumerate(plan.steps)
            ]
            while pending:
                ready = [s for s in pending if set(s.depends_on).issubset(completed)]
                if not ready:
                    raise ValueError("task graph contains a cycle or missing dependency")
                for step in ready:
                    if str(request.task_id) in self._cancelled:
                        failure = TaskFailure(code="TASK_CANCELLED", message="task cancelled", step_id=step.step_id)
                        events.append(self._event(request, "task.cancelled", failure.model_dump()))
                        return TaskResult(task_id=request.task_id, status="cancelled", outputs=outputs, errors=[failure.message], failures=[failure], events=tuple(events))
                    current_step = step.step_id
                    agent, tool = self.agents.resolve(step.capability)
                    started_event = self._event(request, "task.step.started", {"step_id": step.step_id, "agent_id": agent.agent_id, "tool": tool})
                    events.append(started_event)
                    if event_sink is not None:
                        await event_sink(started_event)
                    started = time.perf_counter()
                    outputs[step.step_id] = await self.gateway.invoke(request.actor, agent, tool, step.input)
                    latency_ms = round((time.perf_counter() - started) * 1000, 3)
                    completed.add(step.step_id)
                    pending.remove(step)
                    tool_spec = self.gateway.tools.get(tool)
                    output = outputs[step.step_id]
                    completed_event = self._event(request, "task.step.completed", {
                        "step_id": step.step_id,
                        "agent_id": agent.agent_id,
                        "agent": agent.agent_id,
                        "tool": tool,
                        "side_effect": tool_spec.side_effect,
                        "status": "completed",
                        "latency_ms": latency_ms,
                        "state_changed": bool(output.get("state_changed")) if isinstance(output, dict) else False,
                        "before": output.get("before") if isinstance(output, dict) else None,
                        "after": output.get("after") if isinstance(output, dict) else None,
                        "parameters": (output.get("action") or {}).get("parameters", {}) if isinstance(output, dict) else {},
                        "input_summary": output.get("input_summary", {}) if isinstance(output, dict) else {},
                        "result": output.get("result", {}) if isinstance(output, dict) else {},
                    })
                    events.append(completed_event)
                    if event_sink is not None:
                        await event_sink(completed_event)
            events.append(self._event(request, "task.completed", {"completed_steps": list(completed)}))
            return TaskResult(task_id=request.task_id, status="completed", outputs=outputs, events=tuple(events))
        except PermissionError as exc:
            failure = TaskFailure(code="TASK_DENIED", message=str(exc), step_id=current_step)
            events.append(self._event(request, "task.denied", failure.model_dump()))
            return TaskResult(task_id=request.task_id, status="denied", outputs=outputs, errors=[str(exc)], failures=[failure], events=tuple(events))
        except Exception as exc:
            failure = TaskFailure(code="TASK_EXECUTION_FAILED", message=str(exc), step_id=current_step)
            events.append(self._event(request, "task.failed", failure.model_dump()))
            return TaskResult(task_id=request.task_id, status="failed", outputs=outputs, errors=[str(exc)], failures=[failure], events=tuple(events))

    @staticmethod
    def _event(request: TaskRequest, event_type: str, payload: dict | None = None) -> TaskEvent:
        return TaskEvent(event_type=event_type, task_id=request.task_id, trace_id=request.trace_id, payload=payload or {}, service_plan=request.service_plan)
