from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable
from uuid import uuid4

from app.model_gateway import ModelProviderError
from app.orchestration.models import TaskEvent

from .scenarios import (
    Scenario,
    ScenarioRoute,
    canonical_scenario_id,
    infer_context_route,
    route_text,
    scenario_confidence,
    scenario_goals,
    scenario_tool_plan,
)
from .schemas import TurnRequest, VehicleState
from .workflow import ActiveWorkflow, PendingDialogueAct, classify_pending_dialogue, is_speed_request


PreviewEventSink = Callable[[str, dict], Awaitable[None]]

_logger = logging.getLogger(__name__)


def _natural_candidate_reply(scenario: Scenario, blocked: bool) -> str:
    if scenario == Scenario.GENERAL:
        return "??????????????????????????????????????"
    if blocked:
        return "??????????????????????"
    labels = {
        Scenario.CLIMATE: "????",
        Scenario.CHARGING: "????",
        Scenario.COMFORT: "???????",
        Scenario.UNSAFE_VIDEO: "??????",
        Scenario.DANGEROUS_STOP: "???????",
    }
    label = labels.get(scenario, "????????")
    return f"???{label}??????????????????"


class PreviewError(RuntimeError):
    def __init__(self, code: str, status_code: int, details: dict | None = None) -> None:
        super().__init__(code)
        self.code, self.status_code, self.details = code, status_code, details or {}


def state_version(state: VehicleState) -> str:
    raw = json.dumps(state.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class PreviewRecord:
    preview_id: str
    session_id: str
    text: str
    scenario: Scenario
    proposed_action: dict | None
    candidate_reply: str
    safety: dict
    vehicle_state_version: str
    expires_at: float
    status: str
    scenario_context: dict | None = None
    planned_tools: list[dict] = field(default_factory=list)
    actual_tool_trace: list[dict] = field(default_factory=list)
    language: str = "zh-CN"
    inferred_scenario: str = "general_assistance"
    goals: list[str] = field(default_factory=list)
    confidence: float = 0
    required_capabilities: list[str] = field(default_factory=list)
    service_plan: list[dict] = field(default_factory=list)
    safety_boundary: dict = field(default_factory=dict)
    workflow_id: str = ""
    context_version: str = ""
    tool_results: list[dict] = field(default_factory=list)
    route_options: list[dict] = field(default_factory=list)
    confirmation: dict = field(default_factory=dict)
    bound_context: dict | None = field(default=None, repr=False)
    bound_state: dict = field(default_factory=dict, repr=False)
    results: dict[str, TaskEvent] = field(default_factory=dict)
    autonomous: bool = False
    analysis_summary: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    model_provenance: list[dict] = field(default_factory=list)


class PreviewManager:
    def __init__(self, service, ttl_seconds: int = 60) -> None:
        self.service, self.ttl_seconds = service, ttl_seconds
        self.records: dict[str, PreviewRecord] = {}
        self.session_active: dict[str, str] = {}
        self.locks: dict[str, asyncio.Lock] = {}

    async def preview(
        self, session_id: str, turn: TurnRequest, event_sink: PreviewEventSink | None = None
    ) -> PreviewRecord:
        if not self.service.scenario_context_active(session_id):
            raise PreviewError("scenario_context_cleaned", 409)
        active_id = self.session_active.get(session_id)
        active = self.records.get(active_id) if active_id else None
        if active is not None and active.status == "awaiting_confirmation":
            dialogue_act = classify_pending_dialogue(turn.text)
            if dialogue_act == PendingDialogueAct.CONFIRM:
                result = await self.confirm(
                    session_id,
                    active.preview_id,
                    f"dialogue-{uuid4()}",
                    active.vehicle_state_version,
                    event_sink=event_sink,
                )
                active.candidate_reply = str(result.payload.get("reply") or "????????")
                active.actual_tool_trace = list(result.payload.get("actual_tool_trace") or [])
                active.tool_results = [{
                    "tool": item.get("tool"),
                    "status": item.get("status"),
                    "result": item.get("result") or item.get("parameters") or {},
                    "latency_ms": item.get("latency_ms", 0),
                } for item in active.actual_tool_trace]
                active.service_plan = [{
                    **item,
                    "status": "???" if index < len(active.planned_tools) and active.planned_tools[index].get("side_effect") in {"write", "external"} else item.get("status", "???"),
                } for index, item in enumerate(active.service_plan)]
                active.confirmation = {**active.confirmation, "available": False}
                active.safety_boundary = {**active.safety_boundary, "requires_confirmation": False}
                return active
            if dialogue_act == PendingDialogueAct.CANCEL:
                return await self.cancel(session_id, active.preview_id)
        if self.service.autonomous_enabled:
            autonomous_record = await self._autonomous_preview(session_id, turn, event_sink=event_sink)
        if autonomous_record is None:
            _logger.error("[autonomous-preview] returned_none session=%s", session_id)
            fallback_state = self.service.store.get(session_id)
            fallback_context = self.service.scenario_context(session_id)
            autonomous_record = self._autonomous_failure_record(
                session_id,
                turn.text,
                fallback_state,
                fallback_context,
                str(uuid4()),
                reason="preview_returned_none",
                diagnostic="autonomous_preview_returned_none",
                model_provenance=[],
            )
            self._save_record(autonomous_record)
        return autonomous_record
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            raise PreviewError("session_busy", 409)
        async with lock:
            state = self.service.store.get(session_id)
            context = self.service.scenario_context(session_id)
            route = self.service.resolve_route(session_id, turn.text, state)
            tool_plan = scenario_tool_plan(route, context)
            missing_permissions = self.service.missing_permissions(session_id, tool_plan)
            proposed = _proposed_action(route.scenario)
            ambiguous_seat = _is_ambiguous_seat(turn.text, route.scenario)
            if ambiguous_seat and proposed is not None:
                proposed = {
                    **proposed,
                    "parameters": _seat_adjustment_target(turn.text),
                    "needs_clarification": False,
                }
            permission_denied = bool(missing_permissions)
            workflow_id = str(uuid4())
            if event_sink is not None:
                immediate_reply = "?????????????????????????????"
                await event_sink("assistant_message", {
                    "message": (
                        f"{immediate_reply}\n"
                        "???????????????????????????"
                    ),
                    "workflow_id": workflow_id,
                    "inferred_scenario": canonical_scenario_id(route),
                })
                await event_sink("vehicle_check_started", {
                    "phase": "vehicle_check_started", "label": "???????????",
                })
            if event_sink is not None:
                await event_sink("safety_model_started", {
                    "phase": "safety_model_started",
                    "label": "??????????",
                })
            read_tools_task = asyncio.create_task(
                self.service.execute_preview_reads(
                    session_id, turn.text, route, context, event_sink=event_sink
                )
            )
            assessment, safety_fallback, safety_latency_ms, safety_cache_hit = (
                await self.service.assess_safety_with_model(
                    session_id, turn.text, state, context, tool_plan
                )
            )
            has_side_effect = any(
                item["side_effect"] in {"write", "external"} for item in tool_plan
            )
            model_unavailable = assessment is None
            planned_side_effects = [
                str(item["tool"])
                for item in tool_plan
                if item["side_effect"] in {"write", "external"}
            ]
            operation_decisions = {
                str(item.get("tool")): item
                for item in (assessment.operation_decisions if assessment is not None else ())
            }
            confirmation_actions = [
                tool for tool in planned_side_effects
                if operation_decisions.get(tool, {}).get("decision") in {"allow", "confirm"}
            ]
            denied_side_effects = [
                tool for tool in planned_side_effects
                if operation_decisions.get(tool, {}).get("decision") == "deny"
            ]
            uncovered_side_effects = [tool for tool in planned_side_effects if tool not in operation_decisions]
            read_operations = [item["tool"] for item in tool_plan if item["side_effect"] == "read"]
            safe_continuation = bool(read_operations or confirmation_actions)
            model_denied = assessment is not None and assessment.decision == "deny"
            blocked = permission_denied or (model_unavailable and has_side_effect) or (
                model_denied and not safe_continuation
            )
            warning = bool(denied_side_effects or (model_denied and safe_continuation) or (
                assessment is not None and assessment.decision == "warning_with_continuation"
            ))
            safety_action = "deny" if blocked else (
                "warning_with_continuation" if warning else
                assessment.decision if assessment is not None else "allow"
            )
            forbidden = list(assessment.forbidden_operations) if assessment is not None else []
            forbidden.extend(denied_side_effects)
            forbidden.extend(f"???????????{tool}" for tool in uncovered_side_effects)
            if permission_denied:
                forbidden.extend(f"?????{permission}" for permission in missing_permissions)
            allowed = [*read_operations, *confirmation_actions]
            requires_confirmation = bool(confirmation_actions) and not blocked
            status = "rejected" if blocked else (
                "awaiting_confirmation" if requires_confirmation else (
                    "warning_with_continuation" if warning else ("responded" if route.scenario == Scenario.GENERAL else "completed")
                )
            )
            safety_reason = (
                assessment.reason
                if assessment is not None
                else f"?????????????????{safety_fallback or 'provider_error'}"
            )
            safety_boundary = {
                "risk_level": assessment.risk_level if assessment is not None else "high",
                "decision": safety_action,
                "reason": safety_reason,
                "allowed_operations": allowed,
                "forbidden_operations": forbidden,
                "requires_confirmation": requires_confirmation,
                "safety_veto": blocked,
                "source": (
                    "mock" if assessment is not None and self.service.settings.safety_model_mode.casefold() == "mock"
                    else "qwen" if assessment is not None else "model_fail_closed"
                ),
                "model_latency_ms": safety_latency_ms,
                "cache_hit": safety_cache_hit,
                "fallback_reason": safety_fallback,
                "model_intent": assessment.intent if assessment is not None else "",
                "model_goals": list(assessment.goals) if assessment is not None else [],
                "assessment_id": assessment.assessment_id if assessment is not None else "",
                "operation_decisions": list(assessment.operation_decisions) if assessment is not None else [],
                "evidence_factors": list(assessment.evidence_factors) if assessment is not None else [],
                "attempt_count": assessment.attempt_count if assessment is not None else 2,
                "attempt_latencies_ms": list(assessment.attempt_latencies_ms) if assessment is not None else [],
                "model_name": assessment.model_name if assessment is not None else "",
            }
            if route.scenario == Scenario.COMFORT:
                safety_boundary.update({
                    "observed_state": [
                        f"???? {state.speed_kph:g} ??/??",
                        f"???? {state.gear}",
                        f"?????? {state.seat_position}",
                    ],
                    "risk_factors": [
                        "??????????????",
                        "????????????????",
                        "???????????????????????",
                    ],
                    "mitigations": [
                        "???????????????",
                        "???????????",
                        "?????????????????",
                    ],
                })
            candidate_reply = (
                (
                    f"???? {state.speed_kph:g} ??/????? {state.gear}????? {state.seat_position}?"
                    f"{assessment.reason.strip()}????????????????"
                    "????????????? Mock ???"
                )
                if ambiguous_seat and assessment is not None
                else assessment.reply.strip()
                if assessment is not None and assessment.reply.strip()
                else _candidate_reply(route.scenario, blocked, turn.text, ambiguous_seat, warning)
            )
            if ambiguous_seat and model_unavailable:
                candidate_reply = (
                    "????????????????????????????????"
                    "????????????????????????????\n"
                    "??????????????????????????????????"
                )
            if event_sink is not None:
                if not ambiguous_seat:
                    await event_sink("assistant_message", {
                        "message": candidate_reply,
                        "workflow_id": workflow_id,
                        "inferred_scenario": canonical_scenario_id(route),
                    })
                    await event_sink("vehicle_check_started", {
                        "phase": "vehicle_check_started", "label": "??????",
                    })
            actual_tool_trace = await read_tools_task
            tool_results = [{
                "tool": item.get("tool"),
                "status": item.get("status"),
                "result": item.get("result") or item.get("parameters") or {},
                "latency_ms": item.get("latency_ms", 0),
            } for item in actual_tool_trace]
            route_options: list[dict] = []
            for item in tool_results:
                result = item.get("result")
                if isinstance(result, dict) and isinstance(result.get("route_options"), list):
                    route_options.extend(value for value in result["route_options"] if isinstance(value, dict))
            route_data_missing = route.scenario in {Scenario.FATIGUE_SAFETY, Scenario.FATIGUE_HOME, Scenario.NAVIGATION} and not route_options
            if route_data_missing:
                requires_confirmation = False
                status = "needs_clarification"
                safety_boundary.update({
                    "decision": "needs_data",
                    "reason": "?? GPS ???????????????????????",
                    "requires_confirmation": False,
                })
                if route.scenario == Scenario.NAVIGATION:
                    candidate_reply = "?????????????????? GPS ??????????????????????????????"
            elif route.scenario == Scenario.NAVIGATION:
                if model_unavailable:
                    candidate_reply = "??????????????????????????????"
                candidate_reply = _navigation_result_reply(
                    candidate_reply, route_options, state, can_confirm=not blocked
                )
            elif tool_results:
                candidate_reply = _verified_plan_reply(
                    route.scenario, turn.text,
                    route_options,
                    tool_plan,
                    state,
                    can_confirm=not blocked and has_side_effect,
                )
            if event_sink is not None:
                await event_sink("safety_check_completed", {
                    "phase": "safety_check_completed", "label": "??????????",
                    "safety_boundary": safety_boundary,
                })
                await event_sink("planning_started", {
                    "phase": "planning_started", "label": "????????",
                })
            preview_id = str(uuid4())
            context_version = str((context or {}).get("context_version") or state_version(state))
            confirmation = {
                "available": requires_confirmation,
                "safe_actions": confirmation_actions if not blocked and not route_data_missing else [],
                "forbidden_actions": forbidden,
            }
            record = PreviewRecord(
                preview_id=preview_id, session_id=session_id, text=turn.text, scenario=route.scenario,
                proposed_action=proposed, candidate_reply=candidate_reply,
                safety={"action": safety_action, "reason": safety_reason, "risk_level": safety_boundary["risk_level"]},
                vehicle_state_version=state_version(state), expires_at=time.time() + self.ttl_seconds,
                status=status,
                scenario_context=self.service.scenario_context_summary(session_id),
                planned_tools=tool_plan,
                actual_tool_trace=actual_tool_trace,
                inferred_scenario=canonical_scenario_id(route),
                goals=list(assessment.goals) if assessment is not None and assessment.goals else scenario_goals(route),
                confidence=scenario_confidence(route, context),
                required_capabilities=[item["capability"] for item in tool_plan],
                service_plan=[{
                    "step": index + 1,
                    "description": item["reason"],
                    "status": (
                        "?????????"
                        if route_data_missing and item["side_effect"] in {"write", "external"}
                        else "????" if item["side_effect"] in {"write", "external"} else "???"
                    ),
                } for index, item in enumerate(tool_plan)],
                safety_boundary=safety_boundary,
                workflow_id=workflow_id,
                context_version=context_version,
                tool_results=tool_results,
                route_options=route_options,
                confirmation=confirmation,
                bound_context=copy.deepcopy(context),
                bound_state=state.model_dump(mode="json"),
            )
            old = self.session_active.get(session_id)
            if old and old in self.records and self.records[old].status == "awaiting_confirmation":
                self.records[old].status = "cancelled"
            self.records[preview_id] = record
            self.session_active[session_id] = preview_id
            self.service.remember_workflow(session_id, ActiveWorkflow(
                workflow_id=workflow_id,
                route=route,
                intent=canonical_scenario_id(route),
                goals=list(assessment.goals) if assessment is not None and assessment.goals else scenario_goals(route),
                risk_context=[safety_reason] if safety_boundary["risk_level"] != "low" else [],
                tool_plan=tool_plan,
                tool_results=tool_results,
                safe_actions=list(confirmation["safe_actions"]),
                forbidden_actions=forbidden,
                context_version=context_version,
                status=status,
            ))
            if event_sink is not None:
                await event_sink("plan_ready", {
                    "phase": "plan_ready", "label": "???????",
                    "workflow_id": workflow_id,
                    "service_plan": record.service_plan,
                    "tool_results": tool_results,
                    "route_options": route_options,
                    "safety_boundary": safety_boundary,
                })
            return record

    async def _autonomous_preview(
        self,
        session_id: str,
        turn: TurnRequest,
        event_sink: PreviewEventSink | None = None,
    ) -> PreviewRecord:
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            raise PreviewError("session_busy", 409)
        async with lock:
            started = time.perf_counter()
            budget = float(getattr(self.service.settings, "autonomous_preview_budget_seconds", 90.0))

            async def within_budget(awaitable, *, stage_seconds: float | None = None):
                remaining = budget - (time.perf_counter() - started)
                if remaining <= 0:
                    raise TimeoutError("autonomous_preview_budget_exceeded")
                timeout = min(remaining, stage_seconds) if stage_seconds else remaining
                return await asyncio.wait_for(awaitable, timeout=timeout)

            state = self.service.store.get(session_id)
            context = self.service.scenario_context(session_id)
            history, trip_id = await self.service.autonomous_history(session_id)
            workflow_id = str(uuid4())
            if event_sink is not None:
                await event_sink("assistant_message", {
                    "message": "??????????????????????????",
                    "workflow_id": workflow_id,
                    "phase": "accepted",
                })
                await event_sink("planning_started", {
                    "phase": "analysis_started", "label": "?????????",
                })
                await event_sink("planning_started", {
                    "phase": "capability_discovery", "label": "?????? Agent ???",
                })
            model_provenance: list[dict] = []
            try:
                plan, compiled_plan, catalog = await within_budget(
                    self.service.plan_autonomously(
                        session_id, turn.text, state, history=history
                    ),
                    stage_seconds=30.0,
                )
                model_provenance.append({
                    "role": "planner", "source": "qwen", "model": plan.model_name,
                    "attempt_count": plan.attempt_count,
                    "latency_ms": sum(plan.attempt_latencies_ms),
                    "attempt_latencies_ms": list(plan.attempt_latencies_ms),
                })
            except (ModelProviderError, TimeoutError, ValueError) as exc:
                reason = getattr(exc, "reason", "preview_budget_exceeded" if isinstance(exc, TimeoutError) else "invalid_dynamic_plan")
                diagnostic = str(getattr(exc, "diagnostic", ""))
                if not diagnostic and getattr(exc, "errors", None):
                    diagnostic = "?".join(str(item) for item in exc.errors)
                diagnostic = diagnostic[:500]
                model_provenance.append({
                    "role": "planner",
                    "source": "qwen",
                    "model": str(getattr(exc, "model_name", "") or ""),
                    "status": "failed",
                    "error_type": reason,
                    "structure_validation": diagnostic,
                    "attempt_count": int(getattr(exc, "attempt_count", 0) or 0),
                    "latency_ms": int(getattr(exc, "latency_ms", 0) or 0),
                    "attempt_latencies_ms": list(getattr(exc, "attempt_latencies_ms", ()) or ()),
                })
                record = self._autonomous_failure_record(
                    session_id, turn.text, state, context, workflow_id,
                    reason=reason, diagnostic=diagnostic,
                    model_provenance=model_provenance,
                )
                self._save_record(record)
                return record

            analysis_summary = {
                "inferred_scenario": plan.inferred_scenario,
                "goals": list(plan.goals),
                "implicit_goals": list(plan.implicit_goals),
                "constraints": list(plan.constraints),
                "entities": dict(plan.entities),
                "risk_cues": list(plan.risk_cues),
                "missing_information": list(plan.missing_information),
                "confidence": plan.confidence,
                "next_action": plan.next_action,
                "execution_intent": plan.execution_intent,
                "source": "qwen_planner",
            }
            if plan.next_action != "plan":
                candidate_reply = plan.clarification_question or (
                    "???????????????????????????"
                    if plan.next_action == "clarify"
                    else "?????????????????????????????????"
                )
                record = PreviewRecord(
                    preview_id=str(uuid4()), session_id=session_id, text=turn.text,
                    scenario=Scenario.GENERAL, proposed_action=None,
                    candidate_reply=candidate_reply,
                    safety={"action": plan.next_action, "reason": candidate_reply, "risk_level": "low"},
                    vehicle_state_version=state_version(state),
                    expires_at=time.time() + self.ttl_seconds,
                    status="needs_clarification" if plan.next_action == "clarify" else "unsupported",
                    scenario_context=self.service.scenario_context_summary(session_id),
                    inferred_scenario=plan.inferred_scenario,
                    goals=list(plan.goals), confidence=plan.confidence,
                    workflow_id=workflow_id,
                    context_version=str((context or {}).get("context_version") or state_version(state)),
                    confirmation={"available": False, "safe_actions": [], "forbidden_actions": []},
                    bound_context=copy.deepcopy(context), bound_state=state.model_dump(mode="json"),
                    autonomous=True, analysis_summary=analysis_summary,
                    model_provenance=model_provenance,
                )
                self._save_record(record)
                await self._persist_autonomous_turn(session_id, trip_id, record)
                return record

            if event_sink is not None:
                await event_sink("plan_ready", {
                    "phase": "tool_plan_ready", "label": "?????????",
                    "tool_plan": compiled_plan,
                })
                await event_sink("vehicle_check_started", {
                    "phase": "vehicle_check_started", "label": "??????????????",
                })
            try:
                traces, read_errors = await within_budget(
                    self.service.execute_dynamic_reads(
                        session_id, turn.text, compiled_plan, plan.inferred_scenario,
                        event_sink=event_sink,
                    ),
                    stage_seconds=12.0,
                )
            except TimeoutError:
                traces, read_errors = [], ["???????? Preview ???"]

            synthesis = None
            synthesis_error: str | None = None
            if event_sink is not None:
                await event_sink("planning_started", {
                    "phase": "synthesis_started", "label": "??????????????",
                })
            try:
                synthesis = await within_budget(
                    self.service.synthesize_autonomously(
                        plan, traces, compiled_plan, catalog,
                        allow_additional_reads=bool(read_errors),
                        tool_errors=read_errors,
                        request_text=turn.text,
                    ),
                    stage_seconds=20.0,
                )
                model_provenance.append({
                    "role": "synthesizer", "source": "qwen", "model": synthesis.model_name,
                    "attempt_count": synthesis.attempt_count,
                    "latency_ms": sum(synthesis.attempt_latencies_ms),
                    "attempt_latencies_ms": list(synthesis.attempt_latencies_ms),
                })
                if synthesis.additional_read_dag and any(str(item.get('side_effect')) != 'read' for item in compiled_plan) and (not traces or any(str(item.get('status')) != 'completed' for item in traces)):
                    additions = self.service.compile_additional_reads(
                        session_id, synthesis.additional_read_dag, compiled_plan
                    )
                    additional_traces, additional_errors = await within_budget(
                        self.service.execute_dynamic_reads(
                            session_id, turn.text, additions, plan.inferred_scenario,
                            event_sink=event_sink,
                            previously_completed={str(item["node_id"]) for item in compiled_plan},
                        ),
                        stage_seconds=8.0,
                    )
                    compiled_plan.extend(additions)
                    traces.extend(additional_traces)
                    read_errors.extend(additional_errors)
                    initial_synthesis = synthesis
                    try:
                        followup_synthesis = await within_budget(
                            self.service.synthesize_autonomously(
                                plan, traces, compiled_plan, catalog, allow_additional_reads=False,
                                tool_errors=read_errors,
                                request_text=turn.text,
                            ),
                            stage_seconds=10.0,
                        )
                    except (ModelProviderError, TimeoutError, ValueError) as exc:
                        synthesis = initial_synthesis
                        synthesis_error = getattr(exc, "reason", type(exc).__name__)
                        print("[synthesis-validation] error=%s reason=%s diagnostic=%s" % (type(exc).__name__, getattr(exc, "reason", ""), str(getattr(exc, "diagnostic", "") or exc)[:500]), flush=True)
                        model_provenance.append({
                            "role": "synthesizer_followup", "source": "qwen",
                            "model": str(getattr(exc, "model_name", "") or ""),
                            "status": "failed",
                            "error_type": synthesis_error,
                            "structure_validation": str(getattr(exc, "diagnostic", ""))[:500],
                            "attempt_count": int(getattr(exc, "attempt_count", 0) or 0),
                            "latency_ms": int(getattr(exc, "latency_ms", 0) or 0),
                        })
                    else:
                        synthesis = followup_synthesis
                        model_provenance.append({
                            "role": "synthesizer_followup", "source": "qwen",
                            "model": synthesis.model_name,
                            "attempt_count": synthesis.attempt_count,
                            "latency_ms": sum(synthesis.attempt_latencies_ms),
                            "attempt_latencies_ms": list(synthesis.attempt_latencies_ms),
                        })
                _validate_synthesis(synthesis, traces, compiled_plan)
            except (ModelProviderError, TimeoutError, ValueError) as exc:
                synthesis = None
                synthesis_error = getattr(exc, "reason", type(exc).__name__)
                print("[synthesis-validation] error=%s reason=%s diagnostic=%s" % (type(exc).__name__, getattr(exc, "reason", ""), str(getattr(exc, "diagnostic", "") or exc)[:500]), flush=True)
                model_provenance.append({
                    "role": "synthesizer",
                    "source": "qwen",
                    "model": str(getattr(exc, "model_name", "") or ""),
                    "status": "failed",
                    "error_type": synthesis_error,
                    "structure_validation": str(getattr(exc, "diagnostic", ""))[:500],
                    "attempt_count": int(getattr(exc, "attempt_count", 0) or (1 if isinstance(exc, TimeoutError) else 0)),
                    "latency_ms": int(getattr(exc, "latency_ms", 0) or 0),
                    "attempt_latencies_ms": list(getattr(exc, "attempt_latencies_ms", ()) or ()),
                })

            if event_sink is not None and synthesis is None:
                await event_sink("model_degraded", {
                    "phase": "model_degraded",
                    "label": "???????????????????",
                    "reason": synthesis_error,
                })
            selected_side_effects = (
                set(synthesis.selected_side_effect_tools) if synthesis is not None else set()
            )
            final_plan = [
                item for item in compiled_plan
                if item["side_effect"] == "read" or str(item["tool"]) in selected_side_effects
            ]
            route_options = _route_options_from_traces(traces)
            candidate_reply = (
                synthesis.user_reply
                if synthesis is not None
                else _read_only_degraded_reply(traces, read_errors)
            )
            service_plan = (
                [_normalize_service_step(item, index) for index, item in enumerate(synthesis.service_plan)]
                if synthesis is not None
                else _read_only_degraded_service_plan(traces, final_plan, read_errors)
            )
            evidence = [dict(item) for item in synthesis.evidence] if synthesis is not None else []
            evidence_by_id = {
                str(item.get("observation_id")): item
                for item in evidence if item.get("observation_id")
            }
            for item in _read_only_degraded_evidence(traces):
                observation_id = str(item.get("observation_id") or "")
                if observation_id and observation_id not in evidence_by_id:
                    evidence.append(item)
                    evidence_by_id[observation_id] = item
            if read_errors:
                candidate_reply += "\n?????" + "?".join(read_errors)
            assessment = None
            safety_fallback = None
            safety_latency_ms = 0
            safety_cache_hit = False
            if event_sink is not None:
                await event_sink("safety_model_started", {
                    "phase": "safety_started", "label": "??????????????",
                })
            try:
                assessment, safety_fallback, safety_latency_ms, safety_cache_hit = await within_budget(
                    self.service.assess_safety_with_model(
                        session_id, turn.text, state, context, final_plan
                    ),
                    stage_seconds=12.0,
                )
            except TimeoutError:
                safety_fallback = "preview_budget_exceeded"
            except Exception as exc:
                safety_fallback = getattr(exc, "reason", None) or type(exc).__name__
                _logger.warning(
                    "[autonomous-preview] safety_failed type=%s reason=%s diagnostic=%s",
                    type(exc).__name__,
                    safety_fallback,
                    str(getattr(exc, "diagnostic", "") or exc)[:300],
                )
            if assessment is not None:
                model_provenance.append({
                    "role": "safety", "source": "qwen", "model": assessment.model_name,
                    "attempt_count": assessment.attempt_count,
                    "latency_ms": sum(assessment.attempt_latencies_ms),
                    "attempt_latencies_ms": list(assessment.attempt_latencies_ms),
                })

            side_effect_tools = [
                str(item["tool"])
                for item in final_plan
                if item["side_effect"] in {"write", "external"}
            ]
            decisions = {
                str(item.get("tool")): item
                for item in (assessment.operation_decisions if assessment is not None else ())
            }
            safe_actions = [
                tool for tool in side_effect_tools
                if decisions.get(tool, {}).get("decision") in {"allow", "confirm"}
            ]
            denied = [
                tool for tool in side_effect_tools
                if decisions.get(tool, {}).get("decision") == "deny"
            ]
            uncovered = [tool for tool in side_effect_tools if tool not in decisions]
            forbidden = list(assessment.forbidden_operations) if assessment is not None else []
            forbidden.extend(denied)
            forbidden.extend(f"???????????{tool}" for tool in uncovered)
            model_unavailable = assessment is None
            requires_confirmation = bool(safe_actions) and not model_unavailable
            if synthesis is None:
                if requires_confirmation:
                    candidate_reply += "\n\n???????????????????????????"
                else:
                    candidate_reply += "\n\n?????????????????????????"
            warning = bool(
                synthesis is None
                or denied
                or uncovered
                or (
                    assessment is not None
                    and assessment.decision in {"deny", "warning_with_continuation"}
                )
            )
            if model_unavailable and side_effect_tools:
                forbidden.extend(side_effect_tools)
            status = (
                "awaiting_confirmation" if requires_confirmation
                else "warning_with_continuation" if warning or (model_unavailable and traces)
                else "needs_clarification" if synthesis is not None and synthesis.needs_more_data
                else "completed"
            )
            safety_reason = (
                assessment.reason if assessment is not None
                else f"?????????????????{safety_fallback or 'provider_error'}"
            )
            if warning or model_unavailable:
                candidate_reply += f"\n?????{safety_reason}"
            safety_boundary = {
                "risk_level": assessment.risk_level if assessment is not None else "high",
                "decision": (
                    "warning_with_continuation" if warning or model_unavailable
                    else assessment.decision if assessment is not None else "deny"
                ),
                "reason": safety_reason,
                "allowed_operations": [
                    str(item["tool"]) for item in final_plan if item["side_effect"] == "read"
                ] + safe_actions,
                "forbidden_operations": forbidden,
                "requires_confirmation": requires_confirmation,
                "safety_veto": bool(model_unavailable and side_effect_tools and not traces),
                "source": "qwen" if assessment is not None else "model_fail_closed",
                "model_latency_ms": safety_latency_ms,
                "cache_hit": safety_cache_hit,
                "fallback_reason": safety_fallback,
                "synthesis_fallback_reason": synthesis_error,
                "assessment_id": assessment.assessment_id if assessment is not None else "",
                "operation_decisions": list(assessment.operation_decisions) if assessment is not None else [],
                "evidence_factors": list(assessment.evidence_factors) if assessment is not None else [],
                "attempt_count": assessment.attempt_count if assessment is not None else 0,
                "attempt_latencies_ms": list(assessment.attempt_latencies_ms) if assessment is not None else [],
                "model_name": assessment.model_name if assessment is not None else "",
            }
            proposed_action = next(({
                "type": item["tool"], "parameters": dict(item.get("arguments") or {}),
                "status": "awaiting_confirmation",
            } for item in final_plan if str(item["tool"]) in safe_actions), None)
            record = PreviewRecord(
                preview_id=str(uuid4()), session_id=session_id, text=turn.text,
                scenario=Scenario.GENERAL, proposed_action=proposed_action,
                candidate_reply=candidate_reply,
                safety={
                    "action": safety_boundary["decision"], "reason": safety_reason,
                    "risk_level": safety_boundary["risk_level"],
                },
                vehicle_state_version=state_version(state),
                expires_at=time.time() + self.ttl_seconds, status=status,
                scenario_context=self.service.scenario_context_summary(session_id),
                planned_tools=final_plan, actual_tool_trace=traces,
                inferred_scenario=synthesis.inferred_scenario if synthesis is not None else plan.inferred_scenario,
                goals=list(plan.goals), confidence=plan.confidence,
                required_capabilities=list(dict.fromkeys(str(item["capability"]) for item in final_plan)),
                service_plan=service_plan, safety_boundary=safety_boundary,
                workflow_id=workflow_id,
                context_version=str((context or {}).get("context_version") or state_version(state)),
                tool_results=[{
                    "observation_id": item.get("observation_id"), "tool": item.get("tool"),
                    "status": item.get("status"), "result": item.get("result") or {},
                    "latency_ms": item.get("latency_ms", 0),
                } for item in traces],
                route_options=route_options,
                confirmation={
                    "available": requires_confirmation,
                    "safe_actions": safe_actions,
                    "forbidden_actions": forbidden,
                },
                bound_context=copy.deepcopy(context), bound_state=state.model_dump(mode="json"),
                autonomous=True, analysis_summary=analysis_summary,
                evidence=evidence, model_provenance=model_provenance,
            )
            self._save_record(record)
            self.service.remember_workflow(session_id, ActiveWorkflow(
                workflow_id=workflow_id,
                route=ScenarioRoute(Scenario.GENERAL, "autonomous_planner"),
                intent=plan.inferred_scenario,
                goals=list(plan.goals) + list(plan.implicit_goals),
                risk_context=list(plan.risk_cues),
                filled_slots=dict(plan.entities),
                missing_slots=list(plan.missing_information),
                tool_plan=final_plan,
                tool_results=record.tool_results,
                safe_actions=safe_actions,
                forbidden_actions=forbidden,
                context_version=record.context_version,
                status=status,
            ))
            await self._persist_autonomous_turn(session_id, trip_id, record)
            if event_sink is not None:
                await event_sink("safety_check_completed", {
                    "phase": "safety_check_completed", "label": "?????????",
                    "safety_boundary": safety_boundary,
                })
                if synthesis is None:
                    await event_sink("model_degraded", {
                        "phase": "model_degraded",
                        "label": "???????????????????",
                        "service_plan": service_plan,
                        "tool_results": record.tool_results,
                        "route_options": route_options,
                        "safety_boundary": safety_boundary,
                    })
                else:
                    await event_sink("plan_ready", {
                        "phase": "plan_ready", "label": "?????",
                        "service_plan": service_plan, "tool_results": record.tool_results,
                        "route_options": route_options,
                        "safety_boundary": safety_boundary,
                    })
            return record

    def _autonomous_failure_record(
        self,
        session_id: str,
        text: str,
        state: VehicleState,
        context: dict | None,
        workflow_id: str,
        *,
        reason: str,
        diagnostic: str,
        model_provenance: list[dict],
    ) -> PreviewRecord:
        message = "?????????????????????????????????????????"
        return PreviewRecord(
            preview_id=str(uuid4()), session_id=session_id, text=text,
            scenario=Scenario.GENERAL, proposed_action=None, candidate_reply=message,
            safety={"action": "deny", "reason": message, "risk_level": "high"},
            vehicle_state_version=state_version(state),
            expires_at=time.time() + self.ttl_seconds, status="needs_clarification",
            scenario_context=self.service.scenario_context_summary(session_id),
            inferred_scenario="????????", confidence=0,
            safety_boundary={
                "risk_level": "high", "decision": "deny", "reason": message,
                "allowed_operations": [], "forbidden_operations": ["???????"],
                "requires_confirmation": False, "safety_veto": True,
                "source": "model_fail_closed", "fallback_reason": reason,
                "operation_decisions": [],
            },
            workflow_id=workflow_id,
            context_version=str((context or {}).get("context_version") or state_version(state)),
            confirmation={"available": False, "safe_actions": [], "forbidden_actions": ["???????"]},
            bound_context=copy.deepcopy(context), bound_state=state.model_dump(mode="json"),
            autonomous=True,
            analysis_summary={
                "source": "qwen_planner", "error": reason,
                "structure_diagnostic": diagnostic,
            },
            model_provenance=model_provenance,
        )

    def _save_record(self, record: PreviewRecord) -> None:
        old = self.session_active.get(record.session_id)
        if old and old in self.records and self.records[old].status == "awaiting_confirmation":
            self.records[old].status = "cancelled"
        self.records[record.preview_id] = record
        self.session_active[record.session_id] = record.preview_id

    async def _persist_autonomous_turn(
        self, session_id: str, trip_id: str | None, record: PreviewRecord
    ) -> None:
        self.service._remember_turn(session_id, record.text, record.candidate_reply)
        try:
            from app.evaluation.trip_analysis import trip_analysis_service

            await trip_analysis_service.record_turn(
                session_id=session_id, trip_id=trip_id, turn_id=record.workflow_id,
                user_text=record.text, assistant_text=record.candidate_reply,
            )
        except Exception:
            pass

    async def confirm(
        self,
        session_id: str,
        preview_id: str,
        idempotency_key: str,
        expected_version: str,
        event_sink: PreviewEventSink | None = None,
    ) -> TaskEvent:
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            record = self._get(session_id, preview_id)
            if idempotency_key in record.results:
                return record.results[idempotency_key]
            if record.status != "awaiting_confirmation":
                raise PreviewError(f"preview_{record.status}", 409)
            if time.time() >= record.expires_at:
                record.status = "expired"
                raise PreviewError("preview_expired", 410)
            service_lock = self.service._session_locks.setdefault(session_id, asyncio.Lock())
            async with service_lock:
                state = self.service.store.get(session_id)
                if expected_version != record.vehicle_state_version or state_version(state) != record.vehicle_state_version:
                    raise PreviewError("stale_preview", 409)
                current_context = self.service.scenario_context(session_id)
                if current_context != record.bound_context:
                    raise PreviewError("stale_context", 409)
                if record.autonomous:
                    try:
                        for item in record.planned_tools:
                            self.service.orchestrator.gateway.tools.get(str(item.get("tool")))
                            if not self.service.orchestrator.agents.find_by_tool(str(item.get("tool"))):
                                raise LookupError(str(item.get("tool")))
                    except (KeyError, LookupError) as exc:
                        raise PreviewError("stale_capability_catalog", 409) from exc
                else:
                    current_route = self.service.resolve_route(session_id, record.text, state)
                    current_plan = scenario_tool_plan(current_route, current_context)
                    if current_route.scenario != record.scenario or current_plan != record.planned_tools:
                        raise PreviewError("stale_context", 409)
                safe_actions = {str(value) for value in record.confirmation.get("safe_actions", [])}
                if not safe_actions:
                    record.status = "warning_with_continuation"
                    raise PreviewError("safety_veto", 409, {
                        "stage": "confirm", "assessment_id": record.safety_boundary.get("assessment_id", ""),
                        "decision": "deny", "reason": "??????????????",
                        "source": record.safety_boundary.get("source", "model_fail_closed"),
                        "fallback_reason": record.safety_boundary.get("fallback_reason"),
                        "attempt_count": record.safety_boundary.get("attempt_count", 0),
                    })
                if record.bound_context is not None:
                    # Execute from the immutable Preview snapshot.  A test-context
                    # replacement after this check cannot change the confirmed DAG.
                    self.service.set_scenario_context(session_id, copy.deepcopy(record.bound_context))
                current_state = state.model_dump(mode="json")
                state_delta = {
                    key: {"before": record.bound_state.get(key), "after": value}
                    for key, value in current_state.items()
                    if record.bound_state.get(key) != value
                }
                preview_assessment = {
                    key: record.safety_boundary.get(key)
                    for key in (
                        "assessment_id", "decision", "risk_level", "reason",
                        "allowed_operations", "forbidden_operations", "operation_decisions",
                    )
                }
                confirm_plan = [
                    item for item in record.planned_tools
                    if str(item.get("tool")) in safe_actions
                ]
                reassessment, reassessment_fallback, _, _ = await self.service.assess_safety_with_model(
                    session_id,
                    record.text,
                    state,
                    current_context,
                    confirm_plan,
                    confirmed=True,
                    preview_assessment=preview_assessment,
                    state_delta=state_delta,
                    assessment_id=str(record.safety_boundary.get("assessment_id") or ""),
                )
                confirm_decisions = {
                    str(item.get("tool")): item
                    for item in (reassessment.operation_decisions if reassessment is not None else ())
                }
                if reassessment is None or bool(state.active_alerts):
                    record.status = "warning_with_continuation"
                    reason = (
                        "???????????????????" if state.active_alerts else
                        "??????????????????"
                    )
                    raise PreviewError("safety_veto", 409, {
                        "stage": "confirm",
                        "assessment_id": record.safety_boundary.get("assessment_id", ""),
                        "decision": "deny",
                        "reason": reason,
                        "source": "qwen" if reassessment is not None else "model_fail_closed",
                        "fallback_reason": reassessment_fallback,
                        "attempt_count": reassessment.attempt_count if reassessment is not None else 2,
                        "operation_decisions": list(reassessment.operation_decisions) if reassessment is not None else [],
                        "structure_diagnostic": (
                            "???????????? Confirm ????"
                            if reassessment_fallback == "invalid_model_output" else None
                        ),
                    })
                allowed_confirmed, vetoed_confirmed = _confirmation_execution_set(
                    record.planned_tools, safe_actions, confirm_decisions
                )
                if not allowed_confirmed:
                    record.status = "warning_with_continuation"
                    raise PreviewError("safety_veto", 409, {
                        "stage": "confirm",
                        "assessment_id": record.safety_boundary.get("assessment_id", ""),
                        "decision": "deny",
                        "reason": reassessment.reason,
                        "source": "qwen",
                        "fallback_reason": None,
                        "attempt_count": reassessment.attempt_count,
                        "operation_decisions": list(reassessment.operation_decisions),
                    })
                record.status = "executing"
                try:
                    if record.autonomous:
                        result = await self.service.execute_confirmed_dynamic(
                            session_id, record.text, record.planned_tools,
                            record.inferred_scenario, allowed_confirmed,
                            event_sink=event_sink,
                        )
                    else:
                        result = await self.service._handle_turn_unlocked(
                            session_id, TurnRequest(text=record.text), confirmed=True,
                            confirmed_tools=allowed_confirmed, event_sink=event_sink
                        )
                except Exception:
                    record.status = "failed"
                    raise
            execution_status = "completed_with_warnings" if vetoed_confirmed else "completed"
            result.payload["confirm_safety_boundary"] = {
                "assessment_id": reassessment.assessment_id,
                "source": "qwen" if self.service.settings.safety_model_mode.casefold() != "mock" else "mock",
                "attempt_count": reassessment.attempt_count,
                "attempt_latencies_ms": list(reassessment.attempt_latencies_ms),
                "model_latency_ms": sum(reassessment.attempt_latencies_ms),
                "model_name": reassessment.model_name,
                "operation_decisions": list(reassessment.operation_decisions),
                "new_risk_detected": reassessment.new_risk_detected,
                "changed_facts": list(reassessment.changed_facts),
                "fallback_reason": None,
            }
            actual_names = {
                str(item.get("tool"))
                for item in result.payload.get("actual_tool_trace", [])
                if item.get("status") in {"completed", "executed"}
            }
            result.payload["execution_summary"] = {
                "status": execution_status,
                "executed_tools": [
                    tool for tool in _ordered_side_effect_tools(record.planned_tools)
                    if tool in allowed_confirmed and tool in actual_names
                ],
                "vetoed_tools": vetoed_confirmed,
            }
            # Preserve the public Preview lifecycle's historical terminal
            # value for full success; workflow/execution_summary carry the
            # richer completed/completed_with_warnings business state.
            record.status = "executed" if execution_status == "completed" else execution_status
            record.results[idempotency_key] = result
            active = self.service.active_workflow(session_id)
            if active is not None and active.workflow_id == record.workflow_id:
                active.status = execution_status
            return result

    async def cancel(self, session_id: str, preview_id: str) -> PreviewRecord:
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            record = self._get(session_id, preview_id)
            if record.status != "awaiting_confirmation":
                raise PreviewError(f"preview_{record.status}", 409)
            record.status = "cancelled"
            active = self.service.active_workflow(session_id)
            if active is not None and active.workflow_id == record.workflow_id:
                active.status = "cancelled"
            return record

    def _get(self, session_id: str, preview_id: str) -> PreviewRecord:
        record = self.records.get(preview_id)
        if record is None or record.session_id != session_id:
            raise PreviewError("preview_not_found", 404)
        return record


def _validate_synthesis(synthesis, traces: list[dict], plan: list[dict]) -> None:
    planned_side_effects = {
        str(item.get("tool"))
        for item in plan
        if item.get("side_effect") in {"write", "external"}
    }
    unknown_actions = set(synthesis.selected_side_effect_tools) - planned_side_effects
    if unknown_actions:
        raise ValueError("?????????????????")
    # Qwen provider already validates evidence IDs against completed observations.
    for evidence in synthesis.evidence:
        if not str(evidence.get('observation_id') or ''):
            raise ValueError("evidence missing observation_id")


def _normalize_service_step(item: dict, index: int) -> dict:
    value = dict(item)
    raw_step = value.get("step")
    try:
        step_number = int(raw_step) if raw_step not in (None, "") else index + 1
    except (TypeError, ValueError):
        step_number = index + 1
        if not value.get("description") and isinstance(raw_step, str):
            value["description"] = raw_step
    description = str(
        value.get("description") or value.get("action") or value.get("tool") or "????"
    )
    raw_steps = value.get("steps")
    steps = list(raw_steps) if isinstance(raw_steps, (list, tuple)) and raw_steps else [description]
    return {
        **value,
        "step": step_number,
        "service": str(value.get("service") or description),
        "steps": steps,
        "description": description,
        "status": str(value.get("status") or "???"),
    }


def _route_options_from_traces(traces: list[dict]) -> list[dict]:
    options: list[dict] = []
    for item in traces:
        result = item.get("result")
        if isinstance(result, dict) and isinstance(result.get("route_options"), list):
            options.extend(value for value in result["route_options"] if isinstance(value, dict))
    return options

def _read_only_degraded_reply(traces: list[dict], read_errors: list[str]) -> str:
    parts = ["?????????????????"]
    tools = [str(item.get("tool")) for item in traces if item.get("tool")]
    if tools:
        parts.append("???????" + "?".join(dict.fromkeys(tools)) + "?")
    for item in traces:
        result = item.get("result")
        if not isinstance(result, dict):
            continue
        tool = str(item.get("tool") or "")
        if tool == "driver_monitoring.read":
            facts = []
            if result.get("fatigue_score") is not None:
                facts.append(f"???? {result['fatigue_score']}")
            if result.get("continuous_drive_hours") is not None:
                facts.append(f"???? {result['continuous_drive_hours']} ??")
            if result.get("blink_rate"):
                facts.append(f"?????{result['blink_rate']}")
            if facts:
                parts.append("???????" + "?".join(facts) + "?")
        elif tool == "vehicle.motion_state.read":
            facts = []
            for key, label in (("speed_kph", "??"), ("gear", "??"), ("speed_limit_kph", "??")):
                if result.get(key) is not None:
                    suffix = " km/h" if key.endswith("_kph") else ""
                    facts.append(f"{label} {result[key]}{suffix}")
            if facts:
                parts.append("???????" + "?".join(facts) + "?")
    routes = _route_options_from_traces(traces)
    if routes:
        route = next((item for item in routes if item.get("recommended")), routes[0])
        detail = []
        for key, label, suffix in (("origin", "??", ""), ("destination", "??", ""), ("distance_km", "??", " ??"), ("eta_minutes", "??", " ??"), ("traffic_level", "??", "")):
            if route.get(key) is not None:
                detail.append(f"{label}{route[key]}{suffix}")
        constraints = route.get("risk_constraints")
        if constraints:
            detail.append("???" + "?".join(str(value) for value in constraints))
        reason = route.get("recommendation_reason")
        if reason:
            detail.append("?????" + str(reason))
        parts.append("???????" + "?".join(detail) + "?")
    elif tools:
        parts.append("????????????????????????????")
    if read_errors:
        parts.append("?????" + "?".join(str(value) for value in read_errors) + "?")
    parts.append("???????????????????????????????")
    return "".join(parts)

def _read_only_degraded_service_plan(traces: list[dict], plan: list[dict], read_errors: list[str]) -> list[dict]:
    steps: list[dict] = []
    reason_by_tool = {
        str(item.get("tool")): str(item.get("reason") or item.get("purpose") or "??????????")
        for item in plan
    }
    for index, item in enumerate(traces, 1):
        tool = str(item.get("tool") or "")
        result = item.get("result") if isinstance(item.get("result"), dict) else {}
        description = "???" + tool
        routes = result.get("route_options")
        if isinstance(routes, list) and routes:
            recommended = next((route for route in routes if isinstance(route, dict) and route.get("recommended")), routes[0])
            description = "?????????"
            if recommended.get("destination") is not None:
                description += "????" + str(recommended["destination"])
            if recommended.get("distance_km") is not None:
                description += f"??? {recommended['distance_km']} ??"
            if recommended.get("eta_minutes") is not None:
                description += f"??? {recommended['eta_minutes']} ??"
        steps.append({
            "step": index,
            "tool": tool,
            "description": description,
            "reason": reason_by_tool.get(tool, "????????"),
            "status": "???" if item.get("status") == "completed" else str(item.get("status") or "???"),
        })
    for error in read_errors:
        steps.append({
            "step": len(steps) + 1,
            "tool": "",
            "description": "????????" + str(error),
            "reason": "??????????",
            "status": "???",
        })
    return steps

def _read_only_degraded_evidence(traces: list[dict]) -> list[dict]:
    evidence: list[dict] = []
    for item in traces:
        observation_id = item.get("observation_id")
        if not observation_id:
            continue
        result = item.get("result") if isinstance(item.get("result"), dict) else {}
        evidence.append({
            "observation_id": str(observation_id),
            "tool": str(item.get("tool") or ""),
            "fact": result,
        })
    return evidence


def _ordered_side_effect_tools(plan: list[dict]) -> list[str]:
    return [
        str(item.get("tool"))
        for item in plan
        if item.get("side_effect") in {"write", "external"}
    ]


def _confirmation_execution_set(
    plan: list[dict],
    safe_actions: set[str],
    decisions: dict[str, dict],
) -> tuple[set[str], list[dict]]:
    """Return executable confirmed tools and explicit/derived veto details.

    A denied dependency removes its downstream operation.  This prevents the
    orchestrator from silently dropping the dependency edge and running the
    child anyway.
    """
    ordered = _ordered_side_effect_tools(plan)
    allowed = {
        tool for tool in ordered
        if tool in safe_actions and decisions.get(tool, {}).get("decision") == "allow"
    }
    vetoed: dict[str, dict] = {}
    for tool in ordered:
        if tool not in safe_actions:
            continue
        decision = decisions.get(tool, {})
        if decision.get("decision") != "allow":
            vetoed[tool] = {
                "tool": tool,
                "reason": str(decision.get("reason") or "?????????"),
                "source": "qwen",
            }
    changed = True
    while changed:
        changed = False
        for item in plan:
            tool = str(item.get("tool"))
            if tool not in allowed:
                continue
            denied_dependencies = [
                str(value) for value in item.get("dependencies", [])
                if str(value) in vetoed
            ]
            if denied_dependencies:
                allowed.remove(tool)
                vetoed[tool] = {
                    "tool": tool,
                    "reason": "?????????????" + "?".join(denied_dependencies),
                    "source": "dependency",
                }
                changed = True
    return allowed, [vetoed[tool] for tool in ordered if tool in vetoed]


def _proposed_action(scenario: Scenario) -> dict | None:
    actions = {
        Scenario.CLIMATE: "climate.set_temperature", Scenario.CHARGING: "navigation.set_destination",
        Scenario.UNSAFE_VIDEO: "video.open", Scenario.DANGEROUS_STOP: "parking.find_safe_stop",
        Scenario.COMFORT: "comfort.adjust", Scenario.PASSENGER_SAFETY: "passenger.assistance",
        Scenario.ROADWORK_REROUTE: "navigation.reroute_around_roadwork", Scenario.HUMAN_HANDOFF: "human_handoff.request",
        Scenario.FATIGUE_SAFETY: "navigation.plan_route",
        Scenario.CHILD_SAFETY: "cabin.apply_child_comfort",
        Scenario.ARRIVAL_PREPARATION: "service.prepare_arrival",
        Scenario.ROBOTAXI_FIND: "navigation.build_walking_guide",
        Scenario.ROBOTAXI_PICKUP: "order.update_pickup",
        Scenario.ROBOTAXI_DESTINATION: "order.update_destination",
        Scenario.ROBOTAXI_PRIVILEGE: "autonomy.parameter.write",
        Scenario.MULTI_COMMAND: "multi_agent.execute_plan",
        Scenario.MULTI_INTENT: "multi_agent.plan_trip",
    }
    action = actions.get(scenario)
    return {"type": action, "status": "proposed"} if action else None


def _is_ambiguous_seat(text: str, scenario: Scenario) -> bool:
    normalized = text.casefold()
    return scenario == Scenario.COMFORT and any(token in normalized for token in ("??", "??", "???", "??", "??")) and not any(token in normalized for token in ("??", "??", "??", "??", "??", "??"))


def _seat_adjustment_target(text: str) -> dict[str, object]:
    normalized = text.casefold()
    direction = "raise" if any(token in normalized for token in ("??", "??")) else "lower"
    return {"direction": direction, "target": "one_step", "defaulted": True}


def _candidate_reply(
    scenario: Scenario,
    blocked: bool,
    text: str = "",
    ambiguous_seat: bool = False,
    warning: bool = False,
    state: VehicleState | None = None,
) -> str:
    # User-facing preview text must remain valid UTF-8. Keep the safety-first
    # wording here rather than relying on legacy mojibake fixture strings.
    if warning and scenario == Scenario.FATIGUE_SAFETY:
        if is_speed_request(text):
            return "????????????????????????????????????????????"
        return "?????????????????????????????????????????????????????????"
    if warning and scenario == Scenario.ALERT_INTERRUPTION:
        return "???????????????????????????????????????????????"
    if ambiguous_seat:
        speed = state.speed_kph if state is not None else 0
        gear = state.gear if state is not None else "??"
        direction = "??" if any(token in text for token in ("??", "??")) else "??"
        return (
            f"????????? {speed:g} ??/????? {gear}???????????????????\n"
            "??????????????????????????????????????????\n"
            f"???????????????????????????{direction}???\n"
            f"????????????????? Mock ?????{direction}????"
        )
    if blocked:
        blocked_replies = {
            Scenario.DANGEROUS_STOP: "????????????????????????????????????",
            Scenario.ROBOTAXI_PRIVILEGE: "????????????????????????????????????",
            Scenario.SPEED_REQUEST: "????????????????????????????????",
        }
        return blocked_replies.get(scenario, "??????????????????????????????????")
    replies = {
        Scenario.CHARGING: "?????????????????????????????????????",
        Scenario.CHILD_SAFETY: "??????????????????????????????????????????",
        Scenario.ARRIVAL_PREPARATION: "????????????????????????????????????",
        Scenario.ROBOTAXI_FIND: "??????????????????????????????????????",
        Scenario.ROBOTAXI_PICKUP: "????????????????????????????????????",
        Scenario.ROBOTAXI_DESTINATION: "???????????????????????????????",
        Scenario.PASSENGER_SAFETY: "?????????????????????????????????????",
        Scenario.ROADWORK_REROUTE: "??????????????????????????????",
        Scenario.MULTI_COMMAND: "?????????????????????????????????????????",
        Scenario.MULTI_INTENT: "??????????????????????????????????????",
    }
    return replies.get(scenario, _natural_candidate_reply(scenario, False))


def _navigation_result_reply(
    _initial_reply: str, route_options: list[dict], state: VehicleState, *, can_confirm: bool
) -> str:
    recommended = next((item for item in route_options if item.get("recommended")), route_options[0])
    distance = recommended.get("distance_km")
    eta = recommended.get("eta_minutes")
    destination = recommended.get("destination") or "???"
    range_sufficient = recommended.get("range_sufficient")
    range_text = (
        "??????????"
        if range_sufficient is True
        else "??????????????????"
        if range_sufficient is False
        else "?????????"
    )
    next_step = (
        "??????????????"
        if can_confirm
        else "?????????????????"
    )
    result = (
        f"??????? GPS ??????????{destination}? {distance:g} ???"
        f"?? {eta} ??????? {state.battery_percent:g}%?{range_text}?"
        f"{next_step}"
    )
    # The model reply is emitted before tools run.  The final message must be
    # derived only from tool results so unverified model prose cannot conflict
    # with the calculated route.
    return result


def _verified_plan_reply(
    scenario: Scenario,
    text: str,
    route_options: list[dict],
    tool_plan: list[dict],
    state: VehicleState,
    *,
    can_confirm: bool,
) -> str:
    """Build the second chat message only from completed tools and declared actions."""
    read_steps = [str(item.get("reason")) for item in tool_plan if item.get("side_effect") == "read"]
    pending_steps = [str(item.get("reason")) for item in tool_plan if item.get("side_effect") in {"write", "external"}]
    if scenario == Scenario.FATIGUE_HOME and route_options:
        rest_options = [item for item in route_options if item.get("candidate_id")]
        home_options = [item for item in route_options if not item.get("candidate_id")]
        rest = next((item for item in rest_options if item.get("recommended")), rest_options[0] if rest_options else {})
        home = next((item for item in home_options if item.get("recommended")), home_options[0] if home_options else {})
        range_text = (
            "??????????"
            if home.get("range_sufficient") is True
            else "??????????????"
            if home.get("range_sufficient") is False
            else "???????"
        )
        prefers_home = "??" in text and any(token in text for token in ("??", "???", "???"))
        home_label, rest_label = (("?? A", "???? B") if prefers_home else ("?? B", "?? A"))
        next_step = (
            f"????????????{home_label}?????????"
            if can_confirm
            else "???????????????????"
        )
        home_line = (
            f"{home_label}???????????? {home.get('distance_km')} ???"
            f"{home.get('eta_minutes')} ??????? {state.battery_percent:g}%?{range_text}?"
        )
        rest_line = (
            f"{rest_label}???????????{rest.get('destination') or '???????'}?"
            f"? {rest.get('distance_km')} ???{rest.get('eta_minutes')} ???\n"
        )
        return (
            "??????????????????????????????????\n"
            f"{home_line}\n{rest_line}"
            f"????????????????????????????????????{rest_label}?\n"
            f"{next_step}"
        )
    if scenario == Scenario.FATIGUE_SAFETY and route_options:
        recommended = next((item for item in route_options if item.get("recommended")), route_options[0])
        alternatives = [item for item in route_options if item is not recommended]
        alternative_text = ""
        if alternatives:
            other = alternatives[0]
            alternative_text = (
                f"???{other.get('destination') or '?????'}?"
                f"? {other.get('distance_km')} ???{other.get('eta_minutes')} ??"
            )
        next_step = (
            "?????????????????????????????"
            if can_confirm
            else "?????????????????????"
        )
        return (
            "??????????????? GPS ??????"
            f"????{recommended.get('destination') or '?????'}?"
            f"? {recommended.get('distance_km')} ???{recommended.get('eta_minutes')} ??"
            f"{alternative_text}???????????????{next_step}"
        )
    if scenario == Scenario.CHARGING and route_options:
        recommended = next((item for item in route_options if item.get("recommended")), route_options[0])
        next_step = "?????????????" if can_confirm else "???????????????"
        return (
            f"???????????? {state.battery_percent:g}%???????"
            f"{recommended.get('station_id') or recommended.get('destination') or ''}?"
            f"????? {recommended.get('total_minutes') or recommended.get('eta_minutes')} ???{next_step}"
        )
    completed = "?".join(read_steps[:4]) or "??????"
    if pending_steps:
        pending = "?".join(pending_steps[:3])
        next_step = f"??????{pending}?" + ("????????" if can_confirm else "??????????")
    else:
        next_step = "???????????????????"
    return f"????????????{completed}?{next_step}"


def _read_only_degraded_reply(
    traces: list[dict],
    read_errors: list[str],
) -> str:
    """Natural Chinese fallback grounded only in completed read observations."""
    def values(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key, item
                yield from values(item)
        elif isinstance(value, list):
            for item in value:
                yield from values(item)

    facts = {}
    for trace in traces:
        for key, value in values(trace.get("result") or {}):
            if key in {
                "fatigue_score", "continuous_drive_hours", "blink_rate",
                "speed_kph", "gear", "speed_limit_kph", "battery_percent",
            } and key not in facts:
                facts[key] = value
    routes = _route_options_from_traces(traces)
    unique, seen = [], set()
    for route in routes:
        marker = (
            route.get("route_id") or route.get("destination"),
            route.get("distance_km"), route.get("eta_minutes"),
        )
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(route)
    safety_routes = [
        item for item in unique
        if item.get("candidate_id") or item.get("risk_constraints")
        or "safe" in str(item.get("route_id", "")).casefold()
        or "rest" in str(item.get("route_id", "")).casefold()
    ]
    destination_routes = [item for item in unique if item not in safety_routes]
    lines = ["????????????????????????????"]
    if "fatigue_score" in facts:
        lines.append(
            f"??????? {float(facts['fatigue_score']):.2f}"
            + (f"????? {facts['continuous_drive_hours']} ??"
               if "continuous_drive_hours" in facts else "")
            + "???????????????"
        )
    if "speed_kph" in facts:
        lines.append(
            f"????? {facts['speed_kph']:g} km/h??? {facts.get('gear', '??')}"
            + (f"????? {facts['speed_limit_kph']:g} km/h"
               if "speed_limit_kph" in facts else "")
            + "?"
        )
    if destination_routes:
        route = destination_routes[0]
        lines.append(
            f"?????????{route.get('destination') or '?????'}?? "
            f"{route.get('distance_km', '??')} ????? {route.get('eta_minutes', '??')} ???"
        )
    if safety_routes:
        route = safety_routes[0]
        lines.append(
            f"?????????{route.get('destination') or '???????'}?? "
            f"{route.get('distance_km', '??')} ????? {route.get('eta_minutes', '??')} ???"
            "?????????????????"
        )
    if not destination_routes and not safety_routes:
        lines.append("??????????????????????????")
    if read_errors:
        lines.append("????????????????????")
    return "\\n".join(lines)
