from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Awaitable, Callable
from dataclasses import replace
from uuid import uuid4

from app.config import Settings, get_settings
from app.model_gateway import (
    AutonomousPlan,
    ModelProviderError,
    PlannedToolNode,
    QwenAnalysis,
    QwenProvider,
    QwenSafetyAssessment,
    QwenTurn,
    SynthesisResult,
)
from app.orchestration.models import ActorContext, TaskEvent, TaskRequest, TaskStep

from .runtime import build_runtime
from .scenarios import (
    Scenario,
    ScenarioRoute,
    canonical_scenario_id,
    infer_context_route,
    route_text,
    route_for_scenario_id,
    scenario_confidence,
    scenario_goals,
    scenario_tool_plan,
)
from .schemas import SessionCreated, TurnRequest, VehicleState
from .store import MockSessionStore
from .analysis import RequestAnalysis, analyze_request, merge_analysis
from .autonomy import (
    DynamicPlanError,
    build_capability_catalog,
    compile_dynamic_nodes,
    compile_dynamic_plan,
)
from .simulation import build_default_simulation_context
from .workflow import ActiveWorkflow, is_explicit_speed_confirmation, is_speed_request, should_inherit


class VehicleInteractionService:
    def __init__(self, settings: Settings | None = None, provider: QwenProvider | None = None, rag_service=None, event_publisher=None) -> None:
        self.settings = settings or get_settings()
        self.store = MockSessionStore()
        self.orchestrator = build_runtime(self.store)
        self.model_provider = provider or self._build_provider()
        self.rag_service = rag_service
        self.event_publisher = event_publisher
        self._last_rag = {"context": "", "citations": [], "rag_latency_ms": 0, "fallback_reason": "not_configured", "cache_hit": False}
        self._model_locks: dict[str, asyncio.Lock] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._model_cache: dict[tuple[str, str], tuple[float, QwenTurn]] = {}
        self._safety_cache: dict[str, tuple[float, QwenSafetyAssessment]] = {}
        self._stream_cache: dict[tuple[str, str], QwenTurn] = {}
        self._model_cooldown_until = 0.0
        # Conversation memory is intentionally bounded per session.  It is
        # kept in the service layer so both JSON and SSE turns share the same
        # context without exposing raw history in the public request schema.
        self._conversation_history: dict[str, list[dict[str, str]]] = {}
        self._scenario_contexts: dict[str, dict[str, object]] = {}
        self._scenario_disabled_sessions: set[str] = set()
        self._active_workflows: dict[str, ActiveWorkflow] = {}
        self._request_provider: ContextVar[QwenProvider | None] = ContextVar(
            "vehicle_interaction_request_provider", default=None
        )

    @property
    def autonomous_enabled(self) -> bool:
        provider = self._active_model_provider()
        return bool(
            (
                getattr(self.settings, "autonomous_planning_enabled", False)
                or str(getattr(self.settings, "environment", "")).casefold() in {"docker", "production"}
            )
            and provider is not None
            and self.settings.model_provider.casefold() in {"qwen", "bailian"}
        )

    def _active_model_provider(self) -> QwenProvider | None:
        """Return request-scoped provider when a browser supplied an API key."""
        return self._request_provider.get() or self.model_provider

    @contextmanager
    def request_api_key(self, api_key: str | None):
        """Temporarily use a caller-provided key without persisting it."""
        value = (api_key or "").strip()
        if not value or self.settings.model_provider.casefold() not in {"qwen", "bailian"}:
            yield None
            return
        provider = QwenProvider(
            api_key=value,
            base_url=self.settings.model_base_url,
            model_name=self.settings.model_name,
            total_timeout=self.settings.model_timeout_seconds,
            connect_timeout=self.settings.model_connect_timeout_seconds,
            safety_timeout=self.settings.safety_model_timeout_seconds,
        )
        token = self._request_provider.set(provider)
        try:
            yield provider
        finally:
            self._request_provider.reset(token)

    def request_api_key_configured(self) -> bool:
        return self._active_model_provider() is not None

    def _build_provider(self) -> QwenProvider | None:
        if self.settings.model_provider.lower() not in {"qwen", "bailian"}:
            return None
        if not self.settings.model_api_key:
            return None
        return QwenProvider(
            api_key=self.settings.model_api_key,
            base_url=self.settings.model_base_url,
            model_name=self.settings.model_name,
            total_timeout=self.settings.model_timeout_seconds,
            connect_timeout=self.settings.model_connect_timeout_seconds,
            safety_timeout=self.settings.safety_model_timeout_seconds,
        )

    def create_session(self, state: VehicleState | None = None) -> SessionCreated:
        session_id, vehicle_state = self.store.create(state)
        context = build_default_simulation_context(session_id, vehicle_state)
        self._scenario_contexts[session_id] = context
        return SessionCreated(
            session_id=session_id,
            vehicle_state=vehicle_state,
            simulation_id=str(context["simulation_id"]),
            trip_id=str(context["trip_id"]),
            context_version=str(context["context_version"]),
            mode=str(context["mode"]),
        )

    def set_scenario_context(self, session_id: str, context: dict[str, object]) -> None:
        self.store.get(session_id)
        self._scenario_contexts[session_id] = dict(context)
        self._scenario_disabled_sessions.discard(session_id)

    def restore_scenario_session(
        self, session_id: str, state: VehicleState, context: dict[str, object]
    ) -> None:
        """Rehydrate an unfinished synthetic run from PostgreSQL."""
        self.store.restore(session_id, state)
        self._scenario_contexts[session_id] = dict(context)
        self._scenario_disabled_sessions.discard(session_id)

    def clear_scenario_context(self, session_id: str) -> None:
        self._scenario_contexts.pop(session_id, None)
        self._scenario_disabled_sessions.add(session_id)

    def scenario_context_active(self, session_id: str) -> bool:
        return session_id not in self._scenario_disabled_sessions

    def scenario_context_summary(self, session_id: str) -> dict[str, object] | None:
        context = self._scenario_contexts.get(session_id)
        if context is None:
            return None
        environment = context.get("environment") if isinstance(context.get("environment"), dict) else {}
        monitoring = context.get("driver_monitoring") if isinstance(context.get("driver_monitoring"), dict) else {}
        fatigue = monitoring.get("fatigue_score")
        fatigue_band = "unknown"
        if isinstance(fatigue, (int, float)):
            fatigue_band = "high" if fatigue >= 0.7 else ("medium" if fatigue >= 0.4 else "low")
        return {
            "scenario_id": context.get("scenario_id"),
            "mode": context.get("mode"),
            "road_type": environment.get("road_type"),
            "fatigue_band": fatigue_band,
            "has_trip": bool(context.get("trip")),
            "has_order": bool(context.get("order")),
            "passenger_count": len(context.get("passengers") or []),
        }

    def scenario_context(self, session_id: str) -> dict[str, object] | None:
        """Return the injected, already validated test context for internal routing."""
        context = self._scenario_contexts.get(session_id)
        return dict(context) if context is not None else None

    def resolve_route(self, session_id: str, text: str, state: VehicleState) -> ScenarioRoute:
        context = self.scenario_context(session_id)
        direct = infer_context_route(context, text, state) or route_text(text, state)
        active = self._active_workflows.get(session_id)
        if (
            active is not None
            and active.route.scenario in {Scenario.FATIGUE_SAFETY, Scenario.FATIGUE_HOME}
            and direct.scenario == Scenario.NAVIGATION
        ):
            return route_for_scenario_id("owner.fatigue.home_route") or direct
        if active is not None and active.status not in {"cancelled", "completed"} and active.route.scenario == Scenario.FATIGUE_SAFETY and is_speed_request(text) and not is_explicit_speed_confirmation(text):
            return active.route
        if is_speed_request(text):
            return direct
        if direct.scenario == Scenario.GENERAL and should_inherit(text, active):
            return active.route
        return direct

    def remember_workflow(self, session_id: str, workflow: ActiveWorkflow) -> None:
        self.store.get(session_id)
        self._active_workflows[session_id] = workflow

    def active_workflow(self, session_id: str) -> ActiveWorkflow | None:
        return self._active_workflows.get(session_id)

    def _actor(self, session_id: str) -> ActorContext:
        context = self.scenario_context(session_id) or {}
        permissions = context.get("permissions") if isinstance(context.get("permissions"), dict) else {}
        scopes = {
            "vehicle.read", "driver_monitoring.read", "gps.read", "navigation.read",
            "traffic.read", "charging.read", "cabin.read", "climate.read", "media.read", "parking.read", "pickup.read",
            "calendar.read", "robotaxi.read", "passenger.read", "order.read", "permissions.read",
            "profile.read",
        }
        scopes.update(str(value) for value in permissions.get("allowed", []) if value)
        if context.get("mode", "owner_drive") == "owner_drive":
            scopes.update({
                "vehicle.write", "navigation.write", "comfort.write", "climate.write", "media.write", "service.write",
            })
        scopes.difference_update(str(value) for value in permissions.get("denied", []) if value)
        return ActorContext(subject=str(permissions.get("role") or "mock-driver"), scopes=frozenset(scopes))

    def missing_permissions(self, session_id: str, tool_plan: list[dict]) -> list[str]:
        scopes = self._actor(session_id).scopes
        return sorted({
            str(item["required_permission"])
            for item in tool_plan
            if item.get("required_permission") and str(item["required_permission"]) not in scopes
        })

    async def autonomous_history(self, session_id: str) -> tuple[list[dict[str, str]], str | None]:
        """Load redacted persisted trip context, falling back to bounded memory."""
        context = self.scenario_context(session_id) or {}
        trip = context.get("trip") if isinstance(context.get("trip"), dict) else {}
        trip_id = str(trip.get("trip_id") or context.get("trip_id") or "") or None
        try:
            from app.evaluation.trip_analysis import trip_analysis_service

            if trip_id is None:
                trip_id = await trip_analysis_service.active_trip_for_session(session_id)
            history = await asyncio.wait_for(trip_analysis_service.build_model_history(session_id, trip_id), timeout=2.0)
            if history:
                return history[-17:], trip_id
        except Exception:
            pass
        return list(self._conversation_history.get(session_id, []))[-16:], trip_id

    def autonomous_context_summary(self, session_id: str) -> dict[str, object]:
        """Return only redacted, planning-relevant background; never scenario labels."""
        context = self.scenario_context(session_id) or {}
        summary: dict[str, object] = {"mode": context.get("mode", "owner_drive")}
        selections = {
            "trip": ("destination", "remaining_distance_km"),
            "environment": (
                "road_type", "traffic_level", "speed_limit_kph", "tunnel",
                "no_stop_rule", "roadwork", "traffic_control", "eta_minutes",
            ),
            "driver_monitoring": (
                "continuous_drive_hours", "blink_rate", "fatigue_score", "camera_status",
            ),
            "order": ("status",),
            "permissions": ("role", "allowed", "denied"),
        }
        for section, keys in selections.items():
            value = context.get(section)
            if isinstance(value, dict):
                selected = {
                    key: value[key]
                    for key in keys
                    if key in value and value[key] not in (None, [], {})
                }
                if selected:
                    summary[section] = selected
        gps = context.get("gps") if isinstance(context.get("gps"), dict) else {}
        summary["data_availability"] = {
            "vehicle_gps": isinstance(gps.get("vehicle"), dict),
            "passenger_gps": isinstance(gps.get("passenger"), dict),
            "destination": isinstance(gps.get("destination"), dict),
            "alternative_pickup_points": bool(gps.get("alternative_pickup_points")),
            "passenger_count": len(context.get("passengers") or []),
            "order": isinstance(context.get("order"), dict),
            "camera": isinstance(context.get("driver_monitoring"), dict),
        }
        return summary

    def capability_catalog(
        self,
        text: str,
        *,
        context: dict[str, object] | None = None,
        expanded: bool = False,
        pinned_tools: tuple[str, ...] = (),
        actor: ActorContext | None = None,
    ) -> dict[str, object]:
        return build_capability_catalog(
            self.orchestrator,
            text,
            context=context,
            expanded=expanded,
            pinned_tools=pinned_tools,
            allowed_scopes=actor.scopes if actor is not None else None,
        )

    async def plan_autonomously(
        self,
        session_id: str,
        text: str,
        state: VehicleState,
        *,
        history: list[dict[str, str]],
    ) -> tuple[AutonomousPlan, list[dict[str, object]], dict[str, object]]:
        provider = self._active_model_provider()
        if provider is None:
            raise ModelProviderError("?????????", reason="planner_unavailable")
        workflow = self.active_workflow(session_id)
        workflow_summary = _workflow_summary(workflow)
        capability_query = _capability_search_text(
            text, state, self.scenario_context(session_id)
        )
        scenario_context = self.scenario_context(session_id)
        actor = self._actor(session_id)
        catalog = self.capability_catalog(
            capability_query, context=scenario_context, actor=actor
        )
        plan = await provider.plan_autonomously(
            text,
            state.model_dump(mode="json"),
            capability_catalog=catalog,
            history=history,
            workflow=workflow_summary,
            context_summary=self.autonomous_context_summary(session_id),
            model_name=self.settings.model_name,
        )
        planner_latencies = list(plan.attempt_latencies_ms)

        def remember(value: AutonomousPlan) -> AutonomousPlan:
            planner_latencies.extend(value.attempt_latencies_ms)
            return value

        def invalid_plan(error: DynamicPlanError, value: AutonomousPlan) -> ModelProviderError:
            diagnostic = "?".join(error.errors)
            print(
                "[planner_invalid_dynamic_plan] "
                + json.dumps(
                    {
                        "errors": list(error.errors),
                        "attempt_count": len(planner_latencies),
                        "model_name": value.model_name,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return ModelProviderError(
                "??????????? DAG ?????",
                reason="invalid_dynamic_plan",
                diagnostic=diagnostic,
                attempt_count=len(planner_latencies),
                attempt_latencies_ms=tuple(planner_latencies),
                model_name=value.model_name,
                role="planner",
            )

        def combined_failure(error: ModelProviderError) -> ModelProviderError:
            latencies = [*planner_latencies, *list(error.attempt_latencies_ms)]
            return ModelProviderError(
                str(error),
                reason=error.reason,
                diagnostic=error.diagnostic,
                attempt_count=len(latencies),
                attempt_latencies_ms=tuple(latencies),
                model_name=error.model_name or self.settings.model_name,
                role="planner",
            )

        expanded_for_discovery = bool(plan.confidence < 0.55 and plan.capability_queries)
        if expanded_for_discovery:
            catalog = self.capability_catalog(
                " ".join([capability_query, *(item.tool for item in plan.tool_dag)]),
                context=scenario_context,
                expanded=True,
                pinned_tools=tuple(item.tool for item in plan.tool_dag),
                actor=actor,
            )
            try:
                plan = remember(await provider.plan_autonomously(
                    text,
                    state.model_dump(mode="json"),
                    capability_catalog=catalog,
                    history=history,
                    workflow=workflow_summary,
                    context_summary=self.autonomous_context_summary(session_id),
                    validation_feedback=[
                        "???????????????????????????",
                        *list(plan.capability_queries),
                    ],
                    previous_plan=_plan_with_dag(plan),
                    model_name=self.settings.model_name,
                ))
            except ModelProviderError as error:
                raise combined_failure(error) from error
        try:
            compiled = compile_dynamic_plan(plan, self.orchestrator, actor)
            compiled = _append_permission_boundary_read(
                compiled, self.orchestrator, actor, scenario_context
            )
            compiled = _append_registry_completion_candidates(
                compiled,
                catalog,
                self.orchestrator,
                actor,
                scenario_context,
                plan=plan,
                request_text=text,
            )
            compiled = _prune_unavailable_dynamic_nodes(
                compiled, self.orchestrator, scenario_context
            )
            compiled = _prune_irrelevant_dynamic_nodes(
                plan, compiled, catalog, request_text=text
            )
            compiled = _canonical_dynamic_order(compiled)
            quality_errors = _dynamic_plan_quality_errors(plan, compiled, catalog, actor)
            if quality_errors:
                raise DynamicPlanError(quality_errors)
        except DynamicPlanError as exc:
            if expanded_for_discovery:
                raise invalid_plan(exc, plan) from exc
            expanded = self.capability_catalog(
                " ".join([capability_query, *(item.tool for item in plan.tool_dag)]),
                context=scenario_context,
                expanded=True,
                pinned_tools=tuple(item.tool for item in plan.tool_dag),
                actor=actor,
            )
            try:
                plan = remember(await provider.plan_autonomously(
                    text,
                    state.model_dump(mode="json"),
                    capability_catalog=expanded,
                    history=history,
                    workflow=workflow_summary,
                    context_summary=self.autonomous_context_summary(session_id),
                    validation_feedback=[
                        *list(exc.errors),
                        "?????? input_schema.properties ????????????",
                        "????????? goals/implicit_goals????????????????????????????????",
                    ],
                    previous_plan=_plan_with_dag(plan),
                    model_name=self.settings.model_name,
                ))
            except ModelProviderError as error:
                raise combined_failure(error) from error
            try:
                compiled = compile_dynamic_plan(plan, self.orchestrator, actor)
                compiled = _append_permission_boundary_read(
                    compiled, self.orchestrator, actor, scenario_context
                )
                compiled = _append_registry_completion_candidates(
                    compiled,
                    expanded,
                    self.orchestrator,
                    actor,
                    scenario_context,
                    plan=plan,
                    request_text=text,
                )
                compiled = _prune_unavailable_dynamic_nodes(
                    compiled, self.orchestrator, scenario_context
                )
                compiled = _prune_irrelevant_dynamic_nodes(
                    plan, compiled, expanded, request_text=text
                )
                compiled = _canonical_dynamic_order(compiled)
                quality_errors = _dynamic_plan_quality_errors(plan, compiled, expanded, actor)
                if quality_errors:
                    raise DynamicPlanError(quality_errors)
            except DynamicPlanError as final_error:
                raise invalid_plan(final_error, plan) from final_error
            catalog = expanded
        return plan, compiled, catalog

    async def synthesize_autonomously(
        self,
        plan: AutonomousPlan,
        traces: list[dict[str, object]],
        compiled_plan: list[dict[str, object]],
        catalog: dict[str, object],
        *,
        allow_additional_reads: bool,
        tool_errors: list[str] | None = None,
        request_text: str = "",
    ) -> SynthesisResult:
        provider = self._active_model_provider() or self.model_provider or self._build_provider()
        if provider is None:
            raise ModelProviderError("?????????", reason="synthesizer_unavailable")
        observations = [_observation(item) for item in traces]
        side_effect_candidates = _synthesis_side_effect_candidates(
            plan, compiled_plan, catalog, traces, request_text=request_text
        )
        side_effect_details = [
            {
                "tool": str(item["tool"]),
                "dependencies": list(item.get("dependencies") or []),
                "reason": str(item.get("reason") or ""),
                "safety_recovery": bool(item.get("safety_recovery")),
            }
            for item in compiled_plan
            if str(item.get("tool")) in side_effect_candidates
        ]
        return await provider.synthesize_autonomous(
            request_text=request_text,
            planner_analysis=_plan_summary(plan),
            observations=[
                *observations,
                *[{
                    "observation_id": f"tool-error-{index + 1}",
                    "node_id": None,
                    "tool": "orchestrator",
                    "status": "failed",
                    "result": {"error": error},
                    "latency_ms": 0,
                } for index, error in enumerate(tool_errors or [])],
            ],
            planned_side_effect_tools=side_effect_candidates,
            planned_side_effect_details=side_effect_details,
            capability_catalog=_synthesis_capability_catalog(
                catalog, compiled_plan, allow_additional_reads=allow_additional_reads
            ),
            allow_additional_reads=allow_additional_reads,
            model_name=self.settings.model_name,
        )

    def compile_additional_reads(
        self,
        session_id: str,
        nodes: tuple[PlannedToolNode, ...],
        prior_plan: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        return compile_dynamic_nodes(
            nodes,
            self.orchestrator,
            self._actor(session_id),
            prior_node_ids=[str(item["node_id"]) for item in prior_plan],
            read_only=True,
        )

    async def execute_dynamic_reads(
        self,
        session_id: str,
        text: str,
        plan: list[dict[str, object]],
        inferred_scenario: str,
        *,
        event_sink: Callable[[str, dict], Awaitable[None]] | None = None,
        previously_completed: set[str] | None = None,
    ) -> tuple[list[dict[str, object]], list[str]]:
        read_plan = [item for item in plan if item["side_effect"] == "read"]
        return await self._execute_dynamic_plan(
            session_id,
            text,
            read_plan,
            inferred_scenario,
            confirmed=False,
            event_sink=event_sink,
            previously_completed=previously_completed,
        )

    async def execute_confirmed_dynamic(
        self,
        session_id: str,
        text: str,
        plan: list[dict[str, object]],
        inferred_scenario: str,
        allowed_tools: set[str],
        *,
        event_sink: Callable[[str, dict], Awaitable[None]] | None = None,
    ) -> TaskEvent:
        selected = [
            item for item in plan
            if item["side_effect"] in {"write", "external"}
            and str(item["tool"]) in allowed_tools
        ]
        traces, errors = await self._execute_dynamic_plan(
            session_id,
            text,
            selected,
            inferred_scenario,
            confirmed=True,
            event_sink=event_sink,
            previously_completed={
                str(item["node_id"]) for item in plan if item["side_effect"] == "read"
            },
        )
        status = "completed" if not errors else "failed"
        reply = (
            "???????? Mock ???"
            + "?".join(str(item.get("tool")) for item in traces if item.get("status") == "completed")
            if not errors
            else "?????????" + "?".join(errors)
        )
        vehicle_state = self.store.get(session_id).model_dump(mode="json")
        return TaskEvent(
            event_type="vehicle.interaction.completed" if not errors else "vehicle.interaction.failed",
            trace_id=str(uuid4()),
            payload={
                "reply": reply,
                "vehicle_state": vehicle_state,
                "inferred_scenario": inferred_scenario,
                "scenario": inferred_scenario,
                "analysis": {
                    "intent": inferred_scenario, "goals": [], "risk_level": "low",
                    "risks": [], "plan": [], "needs_confirmation": False,
                    "source": "qwen",
                },
                "tool_plan": plan,
                "actual_tool_trace": traces,
                "errors": errors,
                "workflow_state": status,
                "model": {
                    "provider": "qwen", "name": self.settings.model_name,
                    "used": True, "routing": "autonomous_confirm",
                    "fallback_reason": None, "latency_ms": 0, "cache_hit": False,
                },
            },
        )

    async def _execute_dynamic_plan(
        self,
        session_id: str,
        text: str,
        plan: list[dict[str, object]],
        inferred_scenario: str,
        *,
        confirmed: bool,
        event_sink: Callable[[str, dict], Awaitable[None]] | None,
        previously_completed: set[str] | None,
    ) -> tuple[list[dict[str, object]], list[str]]:
        if not plan:
            return [], []
        selected_ids = {str(item["node_id"]) for item in plan}
        completed_before = set(previously_completed or ())
        state = self.store.get(session_id)
        context = self.scenario_context(session_id) or {}
        request = TaskRequest(
            trace_id=str(uuid4()),
            actor=self._actor(session_id),
            steps=tuple(TaskStep(
                step_id=str(item["node_id"]),
                capability=str(item["capability"]),
                input={
                    "session_id": session_id,
                    "text": text,
                    "scenario_context": context,
                    "inferred_scenario": inferred_scenario,
                    "confirmed": confirmed,
                    "vehicle_state": state.model_dump(mode="json"),
                    "planner_arguments": dict(item.get("arguments") or {}),
                },
                depends_on=tuple(
                    str(value)
                    for value in item.get("dependencies", [])
                    if str(value) in selected_ids and str(value) not in completed_before
                ),
            ) for item in plan),
        )

        async def relay(event: TaskEvent) -> None:
            if event_sink is None:
                return
            if event.event_type == "task.step.started":
                await event_sink("tool_started", {
                    "phase": "tool_started",
                    "tool": event.payload.get("tool"),
                    "agent": event.payload.get("agent_id"),
                    "label": f"???? {event.payload.get('tool')}",
                })
            elif event.event_type == "task.step.completed":
                await event_sink("tool_completed", {
                    "phase": "tool_completed", **dict(event.payload),
                    "label": f"{event.payload.get('tool')} ???",
                })

        result = await self.orchestrator.run(
            request, event_sink=relay if event_sink is not None else None
        )
        return _dynamic_tool_trace(result.events, plan), list(result.errors)

    async def execute_preview_reads(
        self,
        session_id: str,
        text: str,
        route: ScenarioRoute,
        context: dict | None,
        event_sink: Callable[[str, dict], Awaitable[None]] | None = None,
    ) -> list[dict]:
        """Run only declared read tools; preview can never mutate Mock state."""
        plan = scenario_tool_plan(route, context)
        read_plan = [item for item in plan if item["side_effect"] == "read"]
        if not read_plan or not str(read_plan[0]["capability"]).startswith("scenario_tool."):
            return []
        read_tools = {str(item["tool"]) for item in read_plan}
        state = self.store.get(session_id)
        request = TaskRequest(
            trace_id=str(uuid4()),
            actor=self._actor(session_id),
            steps=tuple(TaskStep(
                step_id=str(item["tool"]),
                capability=str(item["capability"]),
                input={
                    "session_id": session_id,
                    "text": text,
                    "scenario_context": context or {},
                    "inferred_scenario": canonical_scenario_id(route),
                    "confirmed": False,
                    "vehicle_state": state.model_dump(mode="json"),
                },
                depends_on=tuple(str(value) for value in item["dependencies"] if str(value) in read_tools),
            ) for item in read_plan),
        )
        async def relay(event: TaskEvent) -> None:
            if event_sink is None:
                return
            if event.event_type == "task.step.started":
                await event_sink("tool_started", {
                    "phase": "tool_started",
                    "tool": event.payload.get("tool"),
                    "agent": event.payload.get("agent_id"),
                    "label": f"???? {event.payload.get('tool')}",
                })
            elif event.event_type == "task.step.completed":
                await event_sink("tool_completed", {
                    "phase": "tool_completed",
                    **dict(event.payload),
                    "label": f"{event.payload.get('tool')} ???",
                })

        result = await self.orchestrator.run(request, event_sink=relay if event_sink is not None else None)
        if result.status != "completed":
            raise RuntimeError("???????????" + ("?".join(result.errors) or result.status))
        return _tool_trace(result.events, plan)

    async def handle_turn(
        self,
        session_id: str,
        turn: TurnRequest,
        *,
        confirmed: bool = False,
        confirmed_tools: set[str] | None = None,
        event_sink: Callable[[str, dict], Awaitable[None]] | None = None,
    ) -> TaskEvent:
        if not self.scenario_context_active(session_id):
            raise LookupError("scenario context cleaned")
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            return await self._handle_turn_unlocked(
                session_id, turn, confirmed=confirmed, confirmed_tools=confirmed_tools, event_sink=event_sink
            )

    async def _handle_turn_unlocked(
        self,
        session_id: str,
        turn: TurnRequest,
        *,
        confirmed: bool = False,
        confirmed_tools: set[str] | None = None,
        event_sink: Callable[[str, dict], Awaitable[None]] | None = None,
    ) -> TaskEvent:
        if turn.vehicle_state is not None:
            self.store.set(session_id, turn.vehicle_state)
        state = self.store.get(session_id)
        history = list(self._conversation_history.get(session_id, []))
        rules_analysis = analyze_request(turn.text, state)
        scenario_context = self.scenario_context(session_id)
        route = self.resolve_route(session_id, turn.text, state)
        analysis = rules_analysis
        model_reply: str | None = None
        model_used = False
        fallback_reason: str | None = "not_needed"
        latency_ms = 0
        cache_hit = False
        local_general = turn.text.strip() == "????????????"
        if local_general:
            fallback_reason = "provider_disabled"
        comfort_in_motion = (
            route.scenario == Scenario.COMFORT
            and (state.speed_kph > 0 or state.gear.upper() == "D")
        )
        tier = _model_tier(turn.text, route, rules_analysis)
        # Malformed/garbled input is handled by deterministic rules so a
        # broken transcription cannot trigger an unnecessary model call.
        malformed_text = "?" in turn.text or "\ufffd" in turn.text
        needs_model = (
            tier is not None
            and not local_general
            and not comfort_in_motion
            and not malformed_text
            and (
                scenario_context is None
                or scenario_context.get("auto_simulation") is True
            )
        )
        if needs_model:
            preflight = self.orchestrator.gateway.preflight_model(
                {"text": turn.text, "vehicle_state": state.model_dump(mode="json")}
            )
            if preflight.action != "approve":
                needs_model = False
                fallback_reason = "safety_veto"
        rag = {"context": "", "citations": [], "rag_latency_ms": 0, "fallback_reason": "not_needed", "cache_hit": False}
        if needs_model and self.rag_service is not None:
            try:
                result = await asyncio.wait_for(self.rag_service.retrieve_turn_context(turn.text, timeout_ms=400), timeout=0.4)
                rag = {"context": result.context, "citations": [c.model_dump(mode="json") for c in result.citations], "rag_latency_ms": result.rag_latency_ms, "fallback_reason": result.fallback_reason, "cache_hit": result.cache_hit}
            except (asyncio.TimeoutError, TimeoutError):
                rag["fallback_reason"] = "timeout"
        if needs_model:
            model_turn, fallback_reason, latency_ms, cache_hit = await self._analyze_with_model(
                session_id, turn.text, state, tier=tier, context=rag["context"], history=history
            )
            if model_turn is not None:
                model_analysis = RequestAnalysis(
                    intent=model_turn.analysis.intent,
                    goals=model_turn.analysis.goals,
                    risk_level=model_turn.analysis.risk_level,
                    risks=model_turn.analysis.risks,
                    plan=model_turn.analysis.plan,
                    needs_confirmation=model_turn.analysis.needs_confirmation,
                )
                analysis = merge_analysis(model_analysis, rules_analysis)
                model_reply = model_turn.reply
                model_used = True
        trace_id = str(uuid4())
        tool_plan = scenario_tool_plan(route, scenario_context)
        use_specialized_plan = bool(tool_plan and str(tool_plan[0]["capability"]).startswith("scenario_tool."))
        if use_specialized_plan:
            executable_plan = [
                item for item in tool_plan
                if item["side_effect"] == "read"
                or (confirmed and (confirmed_tools is None or str(item["tool"]) in confirmed_tools))
            ]
            executable_tools = {str(item["tool"]) for item in executable_plan}
            steps = tuple(TaskStep(
                step_id=str(item["tool"]),
                capability=str(item["capability"]),
                input={
                    "session_id": session_id,
                    "text": turn.text,
                    "scenario_context": scenario_context or {},
                    "inferred_scenario": canonical_scenario_id(route),
                    "confirmed": confirmed,
                    "vehicle_state": state.model_dump(mode="json"),
                },
                depends_on=tuple(str(value) for value in item["dependencies"] if str(value) in executable_tools),
            ) for item in executable_plan)
        else:
            steps = (
                TaskStep(
                    step_id="interaction",
                    capability=route.capability,
                    input={
                        "session_id": session_id,
                        "text": turn.text,
                        "scenario_context": scenario_context or {},
                        "inferred_scenario": canonical_scenario_id(route),
                        "confirmed": confirmed,
                    },
                ),
            )
        legacy_confirmation_required = not use_specialized_plan and not confirmed and any(
            item["side_effect"] in {"write", "external"} for item in tool_plan
        )
        result = None
        if legacy_confirmation_required:
            pending_action = _pending_action(route.scenario)
            local_veto = self.orchestrator.gateway.preflight_model({
                "vehicle_state": state.model_dump(mode="json"),
                "requested_action": pending_action,
            })
            output = ({
                "reply": "???????????????????????????",
                "action": {"type": pending_action, "status": "rejected", "reason": local_veto.reason},
            } if local_veto.action != "approve" else {
                "reply": "???????????????? Mock ?????? Preview/Confirm ????????",
                "action": {"type": pending_action, "status": "awaiting_confirmation"},
            })
            reply = output["reply"]
        else:
            request = TaskRequest(
                trace_id=trace_id,
                actor=self._actor(session_id),
                steps=steps,
            )
            async def relay(event: TaskEvent) -> None:
                if event_sink is None:
                    return
                if event.event_type == "task.step.started":
                    await event_sink("tool_started", {"phase": "tool_started", **dict(event.payload)})
                elif event.event_type == "task.step.completed":
                    await event_sink("tool_completed", {"phase": "tool_completed", **dict(event.payload)})

            result = await self.orchestrator.run(request, event_sink=relay if event_sink is not None else None)
            if result.status != "completed":
                raise RuntimeError("; ".join(result.errors) or "interaction failed")
            output = result.outputs["interaction"] if "interaction" in result.outputs else list(result.outputs.values())[-1]
            reply = output["reply"] if "interaction" in result.outputs else _scenario_reply(route.scenario)
        if output.get("action") is None and model_reply:
            reply = model_reply
        self._remember_turn(session_id, turn.text, reply)
        event = TaskEvent(
            event_type="vehicle.interaction.completed",
            rag_latency_ms=rag["rag_latency_ms"],
            cache_hit=bool(rag["cache_hit"] or cache_hit),
            task_id=result.task_id if result is not None else None,
            trace_id=trace_id,
            payload={
                "session_id": session_id,
                "language": "zh-CN",
                "scenario": route.scenario.value,
                "inferred_scenario": canonical_scenario_id(route),
                "goals": scenario_goals(route),
                "confidence": scenario_confidence(route, scenario_context),
                "required_capabilities": [item["capability"] for item in tool_plan],
                "reply": reply,
                "action": output.get("action"),
                "vehicle_state": self.store.get(session_id).model_dump(mode="json"),
                "mock": True,
                "analysis": analysis.as_dict(source="qwen" if model_used else "rules"),
                "model": {
                    "provider": self.settings.model_provider,
                    "name": _model_name(self.settings, tier),
                    "used": model_used,
                    "routing": tier or "local",
                    "fallback_reason": fallback_reason,
                    "latency_ms": latency_ms,
                    "cache_hit": cache_hit,
                },
                "rag": rag,
                "scenario_context": self.scenario_context_summary(session_id),
                "service_plan": [{"step": index + 1, "description": item["reason"]} for index, item in enumerate(tool_plan)],
                "tool_plan": tool_plan,
                "planned_tools": tool_plan,
                "actual_tool_trace": _tool_trace(result.events, tool_plan) if result is not None else [],
                "safety_decision": {"action": "approve", "reason": "???????????????"},
            },
            service_plan=tuple(self.store.get(session_id).service_plan),
            robotaxi=self.store.get(session_id).robotaxi,
            passenger_events=tuple(self.store.get(session_id).passenger_events),
            road_events=tuple(self.store.get(session_id).road_events),
        )
        if self.event_publisher is not None:
            try:
                from app.data_events import DataEvent
                await self.event_publisher(DataEvent(
                    event_id=event.event_id, event_type=event.event_type, event_version=event.event_version,
                    task_id=str(event.task_id) if event.task_id else None, trace_id=event.trace_id,
                    session_id=session_id, payload=event.payload, routing_mode=event.routing_mode,
                    model_name=event.payload["model"].get("name"), rag_latency_ms=event.rag_latency_ms,
                    model_latency_ms=event.payload["model"].get("latency_ms"), cache_hit=event.cache_hit,
                    fallback_reason=event.payload["model"].get("fallback_reason"), service_plan=event.service_plan,
                    robotaxi=event.robotaxi, passenger_events=event.passenger_events, road_events=event.road_events,
                ))
            except Exception:
                pass
        return event

    async def _analyze_with_model(
        self, session_id: str, text: str, state: VehicleState, *, tier: str, context: str = "", history: list[dict[str, str]] | None = None
    ) -> tuple[QwenTurn | None, str | None, int, bool]:
        provider = self._active_model_provider()
        if provider is None:
            reason = "missing_api_key" if self.settings.model_provider.lower() in {"qwen", "bailian"} else "provider_disabled"
            return None, reason, 0, False
        if time.monotonic() < self._model_cooldown_until:
            return None, "rate_limited_cooldown", 0, False
        state_payload = {
            key: getattr(state, key)
            for key in (
                "speed_kph", "gear", "battery_percent", "cabin_temperature_c",
                "climate_power", "navigation_active", "active_alerts",
            )
        }
        cache_key = (
            session_id,
            text.strip().lower() + "|" + json.dumps(state_payload, sort_keys=True, ensure_ascii=False),
        )
        lock = self._model_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            streamed = self._stream_cache.pop(cache_key, None)
            if streamed is not None:
                return streamed, None, 0, True
            cached = self._model_cache.get(cache_key)
            if cached and time.monotonic() - cached[0] < 60:
                return cached[1], None, 0, True
            started = time.perf_counter()
            try:
                result = await provider.analyze(
                    text,
                    state_payload,
                    model_name=_model_name(self.settings, tier),
                    max_tokens=250 if tier == "deep" else 180,
                    context=context,
                    history=history,
                )
            except ModelProviderError as exc:
                if exc.reason == "rate_limited":
                    self._model_cooldown_until = time.monotonic() + 30
                return None, exc.reason, round((time.perf_counter() - started) * 1000), False
            self._model_cache[cache_key] = (time.monotonic(), result)
            if len(self._model_cache) > 128:
                oldest = min(self._model_cache, key=lambda key: self._model_cache[key][0])
                del self._model_cache[oldest]
            return result, None, round((time.perf_counter() - started) * 1000), False

    async def assess_safety_with_model(
        self,
        session_id: str,
        text: str,
        state: VehicleState,
        context: dict[str, object] | None,
        tool_plan: list[dict],
        *,
        confirmed: bool = False,
        preview_assessment: dict[str, object] | None = None,
        state_delta: dict[str, object] | None = None,
        assessment_id: str | None = None,
    ) -> tuple[QwenSafetyAssessment | None, str | None, int, bool]:
        if self.settings.safety_model_mode.casefold() == "mock":
            assessment = _mock_safety_assessment(state, tool_plan, confirmed=confirmed)
            operation_decisions = tuple({
                "tool": str(item["tool"]),
                "decision": "deny" if assessment.decision == "deny" else ("allow" if confirmed else "confirm"),
                "reason": "?? Mock ??????????????",
            } for item in tool_plan if item.get("side_effect") in {"write", "external"})
            return replace(
                assessment,
                assessment_id=assessment_id or str(uuid4()),
                operation_decisions=operation_decisions,
                evidence_factors=("?? Mock ??",),
                model_name="mock-safety-model",
            ), None, 0, False
        provider = self._active_model_provider()
        if provider is None:
            reason = "missing_api_key" if self.settings.model_provider.lower() in {"qwen", "bailian"} else "provider_disabled"
            return None, reason, 0, False
        cache_payload = {
            "session_id": session_id,
            "text": text.strip().casefold(),
            "vehicle_state": state.model_dump(mode="json"),
            "context": context or {},
            "tool_plan": tool_plan,
            "confirmed": confirmed,
            "preview_assessment": preview_assessment or {},
            "state_delta": state_delta or {},
            "assessment_id": assessment_id or "",
        }
        cache_key = json.dumps(cache_payload, ensure_ascii=False, sort_keys=True, default=str)
        cached = self._safety_cache.get(cache_key)
        if cached and time.monotonic() - cached[0] < 30:
            return cached[1], None, 0, True
        started = time.perf_counter()
        try:
            assessment = await provider.assess_safety(
                text,
                state.model_dump(mode="json"),
                scenario_context=context,
                tool_plan=tool_plan,
                model_name=self.settings.model_name,
                confirmed=confirmed,
                preview_assessment=preview_assessment,
                state_delta=state_delta,
                assessment_id=assessment_id,
            )
        except ModelProviderError as exc:
            return None, exc.reason, round((time.perf_counter() - started) * 1000), False
        self._safety_cache[cache_key] = (time.monotonic(), assessment)
        if len(self._safety_cache) > 128:
            oldest = min(self._safety_cache, key=lambda key: self._safety_cache[key][0])
            del self._safety_cache[oldest]
        return assessment, None, round((time.perf_counter() - started) * 1000), False

    async def stream_model_deltas(self, session_id: str, text: str):
        """Single upstream streaming call; cache validated structured result for final turn."""
        if not self.scenario_context_active(session_id):
            raise LookupError("scenario context cleaned")
        state = self.store.get(session_id)
        history = list(self._conversation_history.get(session_id, []))
        route = self.resolve_route(session_id, text, state)
        rules = analyze_request(text, state)
        tier = _model_tier(text, route, rules)
        provider = self._active_model_provider()
        if tier is None or provider is None:
            return
        state_payload = {key: getattr(state, key) for key in ("speed_kph", "gear", "battery_percent", "cabin_temperature_c", "climate_power", "navigation_active", "active_alerts")}
        cache_key = (session_id, text.strip().lower() + "|" + json.dumps(state_payload, sort_keys=True, ensure_ascii=False))
        context = ""
        if self.rag_service is not None:
            try:
                retrieval = await asyncio.wait_for(self.rag_service.retrieve_turn_context(text, timeout_ms=400), timeout=0.4)
                context = retrieval.context
            except (asyncio.TimeoutError, TimeoutError):
                context = ""
        chunks: list[str] = []
        emitted_reply = ""
        async for delta in provider.stream_deltas(text, state_payload, model_name=_model_name(self.settings, tier), max_tokens=250 if tier == "deep" else 180, context=context, history=history):
            chunks.append(delta)
            match = re.search(r'"reply"\s*:\s*"((?:[^"\\]|\\.)*)', "".join(chunks))
            if match:
                reply_prefix = match.group(1).replace('\\"', '"')
                if len(reply_prefix) > len(emitted_reply):
                    yield reply_prefix[len(emitted_reply):]
                    emitted_reply = reply_prefix
        try:
            parsed = json.loads("".join(chunks))
            structured = QwenTurn(
                analysis=QwenAnalysis(parsed["intent"], tuple(parsed["goals"]), parsed["risk_level"], tuple(parsed.get("risks", [])), tuple(parsed["plan"]), parsed["needs_confirmation"]),
                reply=parsed["reply"],
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelProviderError("Qwen returned invalid structured output") from exc
        self._stream_cache[cache_key] = structured

    def _remember_turn(self, session_id: str, text: str, reply: str) -> None:
        history = self._conversation_history.setdefault(session_id, [])
        history.extend(({"role": "user", "content": text}, {"role": "assistant", "content": reply}))
        # Four recent turns are enough for cockpit follow-ups and keep the
        # upstream prompt bounded even during a long drive.
        del history[:-8]


def _workflow_summary(workflow: ActiveWorkflow | None) -> dict[str, object]:
    if workflow is None or workflow.status in {"cancelled", "completed"}:
        return {}
    return {
        "workflow_id": workflow.workflow_id,
        "intent": workflow.intent,
        "goals": list(workflow.goals),
        "risk_context": list(workflow.risk_context),
        "filled_slots": dict(workflow.filled_slots),
        "missing_slots": list(workflow.missing_slots),
        "safe_actions": list(workflow.safe_actions),
        "forbidden_actions": list(workflow.forbidden_actions),
        "status": workflow.status,
    }


def _capability_search_text(
    text: str, state: VehicleState, context: dict[str, object] | None
) -> str:
    """Add non-sensitive availability hints for registry retrieval only."""
    value = context or {}
    hints: list[str] = []
    gps = value.get("gps")
    if isinstance(gps, dict) and gps:
        hints.append("GPS ?????? ???? ??")
    trip = value.get("trip")
    if isinstance(trip, dict) and trip:
        hints.append("?? ??? ??")
    order = value.get("order")
    if isinstance(order, dict) and order:
        hints.append("?? ?? ??")
    passengers = value.get("passengers")
    if isinstance(passengers, list) and passengers:
        hints.append("?? ??")
    monitoring = value.get("driver_monitoring")
    if isinstance(monitoring, dict) and monitoring:
        hints.append("???? ??")
    environment = value.get("environment")
    if isinstance(environment, dict):
        if environment.get("service_areas") or environment.get("nearest_service_area_km") is not None:
            hints.append("??? ??? ????")
        if environment.get("charging_stations"):
            hints.append("??? ?? ??")
        if environment.get("safe_stop_points") or environment.get("safe_stop_after_tunnel"):
            hints.append("????? ????")
        if environment.get("roadwork") or environment.get("traffic_control"):
            hints.append("???? ???? ??")
        if environment.get("parking_options"):
            hints.append("??? ????")
    if isinstance(gps, dict) and gps.get("alternative_pickup_points"):
        hints.append("????? ????")
    normalized_text = text.casefold()
    trip_requires_range = isinstance(trip, dict) and trip.get("remaining_distance_km") is not None
    energy_requested = any(
        marker in normalized_text
        for marker in ("??", "??", "??", "??", "??", "battery", "range", "charge")
    )
    if state.battery_percent is not None and (energy_requested or trip_requires_range):
        hints.append("?? ?? range battery")
    hints.append("?????? ?? ??")
    return " ".join([text, *hints])


def _append_permission_boundary_read(
    compiled: list[dict[str, object]],
    orchestrator,
    actor: ActorContext,
    context: dict[str, object] | None,
) -> list[dict[str, object]]:
    """Add the registered permission read when injected denials are present."""
    permissions = context.get("permissions") if isinstance(context, dict) else None
    denied = permissions.get("denied") if isinstance(permissions, dict) else None
    role = permissions.get("role") if isinstance(permissions, dict) else None
    if (
        role != "passenger"
        or not denied
        or any(item.get("tool") == "permissions.read_role" for item in compiled)
    ):
        return compiled
    prior_ids = {str(item.get("node_id")) for item in compiled}
    node = PlannedToolNode(
        node_id=_registry_node_id("permissions.read_role", prior_ids),
        tool="permissions.read_role",
        arguments={},
        argument_sources={},
        dependencies=(),
        purpose="?????????????",
        expected_output="?????????",
        side_effect="read",
    )
    try:
        addition = compile_dynamic_nodes(
            (node,), orchestrator, actor, prior_node_ids=prior_ids, read_only=True
        )
    except DynamicPlanError:
        return compiled
    for item in addition:
        item["selection_source"] = "permission_boundary"
    return [*compiled, *addition]


def _append_registry_completion_candidates(
    compiled: list[dict[str, object]],
    catalog: dict[str, object],
    orchestrator,
    actor: ActorContext,
    context: dict[str, object] | None,
    *,
    plan: AutonomousPlan | None = None,
    request_text: str = "",
) -> list[dict[str, object]]:
    """Complete derived reads, then offer authorized side-effect candidates.

    Derived reads come only from the compact live catalog. Side-effect nodes
    come from the live registry, remain unexecuted candidates, and still need
    Synthesizer selection, Safety approval, and user confirmation.
    """
    by_tool = {str(item.get("tool")): item for item in compiled}
    prior_ids = {str(item.get("node_id")) for item in compiled}
    result = list(compiled)

    catalog_tools = [
        item for item in catalog.get("tools", []) if isinstance(item, dict)
    ]
    catalog_by_tool = {
        str(item.get("tool")): item for item in catalog_tools
    }
    registry_read_completions = [
        {
            "tool": tool.name,
            "description": tool.description,
            "side_effect": "read",
            "required_permission": (
                sorted(tool.required_scopes)[0] if tool.required_scopes else None
            ),
            "dependency_hints": list(tool.dependency_hints),
            "required_context_paths": list(tool.required_context_paths),
            "safety_recovery": tool.safety_recovery,
        }
        for tool in orchestrator.gateway.tools.list()
        if tool.side_effect in {"none", "read"}
        and tool.dependency_hints
        and not (set(tool.required_scopes) - set(actor.scopes))
        and all(
            _context_path_available(context, path)
            for path in tool.required_context_paths
        )
    ]
    completion_read_tools_by_name = {
        str(item.get("tool")): item for item in catalog_tools
    }
    completion_read_tools_by_name.update({
        str(item.get("tool")): item for item in registry_read_completions
    })
    # Only complete reads exposed in this request's compact capability catalog.
    # Walking the whole registry here reintroduces unrelated service families.
    completion_read_tools = list(catalog_tools)
    if plan is not None:
        for metadata in catalog_tools:
            tool_name = str(metadata.get("tool", ""))
            permission = str(metadata.get("required_permission") or "")
            if (
                not tool_name
                or tool_name in by_tool
                or metadata.get("side_effect") != "read"
                or metadata.get("dependency_hints")
                or (permission and permission not in actor.scopes)
                or not _side_effect_candidate_relevant(
                    tool_name,
                    plan,
                    catalog_by_tool,
                    request_text=request_text,
                    include_goals=False,
                    include_implicit_goals=False,
                )
            ):
                continue
            node = PlannedToolNode(
                node_id=_registry_node_id(tool_name, prior_ids),
                tool=tool_name,
                arguments={},
                argument_sources={},
                dependencies=(),
                purpose=str(metadata.get("description") or f"?? {tool_name}"),
                expected_output=str(metadata.get("description") or tool_name),
                side_effect="read",
            )
            try:
                addition = compile_dynamic_nodes(
                    (node,), orchestrator, actor,
                    prior_node_ids=prior_ids, read_only=True,
                )
            except DynamicPlanError:
                continue
            for item in addition:
                item["selection_source"] = "registry_root_completion"
                by_tool[str(item["tool"])] = item
                prior_ids.add(str(item["node_id"]))
            result.extend(addition)
    changed = True
    while changed:
        changed = False
        for metadata in completion_read_tools:
            tool_name = str(metadata.get("tool", ""))
            dependencies = tuple(map(str, metadata.get("dependency_hints") or ()))
            permission = str(metadata.get("required_permission") or "")
            if (
                not tool_name
                or tool_name in by_tool
                or metadata.get("side_effect") != "read"
                or not dependencies
                or not set(dependencies).issubset(by_tool)
                or (permission and permission not in actor.scopes)
            ):
                continue
            node = PlannedToolNode(
                node_id=_registry_node_id(tool_name, prior_ids),
                tool=tool_name,
                arguments={},
                argument_sources={},
                dependencies=tuple(
                    str(by_tool[name]["node_id"]) for name in dependencies
                ),
                purpose=str(metadata.get("description") or f"?? {tool_name}"),
                expected_output=str(metadata.get("description") or tool_name),
                side_effect="read",
            )
            try:
                addition = compile_dynamic_nodes(
                    (node,), orchestrator, actor,
                    prior_node_ids=prior_ids, read_only=True,
                )
            except DynamicPlanError:
                continue
            for item in addition:
                item["selection_source"] = "registry_read_completion"
                by_tool[str(item["tool"])] = item
                prior_ids.add(str(item["node_id"]))
            result.extend(addition)
            changed = bool(addition) or changed

    for tool in orchestrator.gateway.tools.list():
        tool_name = str(tool.name)
        dependencies = tuple(map(str, tool.dependency_hints))
        if (
            not tool_name
            or tool_name in by_tool
            or tool.side_effect not in {"write", "external"}
            or not dependencies
            or not set(dependencies).issubset(by_tool)
            or bool(set(tool.required_scopes) - set(actor.scopes))
            or not all(
                _context_path_available(context, path)
                for path in tool.required_context_paths
            )
            or (
                plan is not None
                and not _side_effect_candidate_relevant(
                    tool_name, plan, catalog_by_tool,
                    request_text=request_text,
                )
            )
        ):
            continue
        node = PlannedToolNode(
            node_id=_registry_node_id(tool_name, prior_ids),
            tool=tool_name,
            arguments={},
            argument_sources={},
            dependencies=tuple(str(by_tool[name]["node_id"]) for name in dependencies),
            purpose=str(tool.description or f"????? {tool_name}"),
            expected_output=str(tool.description or tool_name),
            side_effect=str(tool.side_effect),
        )
        try:
            addition = compile_dynamic_nodes(
                (node,), orchestrator, actor, prior_node_ids=prior_ids
            )
        except DynamicPlanError:
            continue
        for item in addition:
            item["selection_source"] = "registry_completion_candidate"
            by_tool[str(item["tool"])] = item
        result.extend(addition)
        prior_ids.update(str(item["node_id"]) for item in addition)
    return result


def _append_registry_read_dependents(
    compiled: list[dict[str, object]],
    orchestrator,
    actor: ActorContext,
    context: dict[str, object] | None,
) -> list[dict[str, object]]:
    """Restore live Registry read closure after relevance pruning."""
    by_tool = {str(item.get("tool")): item for item in compiled}
    prior_ids = {str(item.get("node_id")) for item in compiled}
    result = list(compiled)
    changed = True
    while changed:
        changed = False
        for tool in orchestrator.gateway.tools.list():
            dependencies = tuple(map(str, tool.dependency_hints))
            if (
                tool.name in by_tool
                or tool.side_effect not in {"none", "read"}
                or not dependencies
                or not set(dependencies).issubset(by_tool)
                or bool(set(tool.required_scopes) - set(actor.scopes))
                or not all(
                    _context_path_available(context, path)
                    for path in tool.required_context_paths
                )
            ):
                continue
            node = PlannedToolNode(
                node_id=_registry_node_id(tool.name, prior_ids),
                tool=tool.name,
                arguments={},
                argument_sources={},
                dependencies=tuple(
                    str(by_tool[name]["node_id"]) for name in dependencies
                ),
                purpose=str(tool.description or f"?? {tool.name}"),
                expected_output=str(tool.description or tool.name),
                side_effect="read",
            )
            try:
                addition = compile_dynamic_nodes(
                    (node,), orchestrator, actor,
                    prior_node_ids=prior_ids, read_only=True,
                )
            except DynamicPlanError:
                continue
            for item in addition:
                item["selection_source"] = "registry_read_completion"
                by_tool[str(item["tool"])] = item
                prior_ids.add(str(item["node_id"]))
            result.extend(addition)
            changed = bool(addition) or changed
    return _canonical_dynamic_order(result)


def _registry_node_id(tool_name: str, used_ids: set[str]) -> str:
    base = "registry_" + re.sub(r"[^a-zA-Z0-9_]+", "_", tool_name).strip("_")
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _has_equivalent_read(
    dependencies: tuple[str, ...],
    by_tool: dict[str, dict[str, object]],
    orchestrator,
) -> bool:
    target = set(dependencies)
    for tool_name, item in by_tool.items():
        if item.get("side_effect") != "read":
            continue
        try:
            spec = orchestrator.gateway.tools.get(tool_name)
        except KeyError:
            continue
        if spec.dependency_hints and set(spec.dependency_hints) == target:
            return True
    return False


def _context_path_available(
    context: dict[str, object] | None, path: str
) -> bool:
    if context is None:
        return True
    values: list[object] = [context]
    for part in path.split("."):
        next_values: list[object] = []
        for value in values:
            if part == "*" and isinstance(value, list):
                next_values.extend(value)
            elif part == "*" and isinstance(value, dict):
                next_values.extend(value.values())
            elif isinstance(value, dict) and part in value:
                next_values.append(value[part])
        if not next_values:
            return False
        values = next_values
    return any(value not in (None, "", [], {}) for value in values)


def _dynamic_plan_quality_errors(
    plan: AutonomousPlan,
    compiled: list[dict[str, object]],
    catalog: dict[str, object],
    actor: ActorContext | None = None,
) -> list[str]:
    """Reject structurally incomplete DAGs without routing by a scenario label."""
    errors: list[str] = []
    available_tools = {
        str(item.get("tool"))
        for item in catalog.get("tools", [])
        if isinstance(item, dict)
    }
    model_selected_tools = {item.tool for item in plan.tool_dag}
    for item in compiled:
        tool_name = str(item.get("tool", ""))
        if tool_name in model_selected_tools and tool_name not in available_tools:
            errors.append(f"??????????????{tool_name}")
    catalog_by_tool = {
        str(item.get("tool")): item
        for item in catalog.get("tools", [])
        if isinstance(item, dict)
    }
    navigation_reads = [
        item for item in compiled
        if str(item.get("tool", "")).startswith("navigation.")
        and item.get("side_effect") == "read"
    ]
    navigation_writes = [
        item for item in compiled
        if str(item.get("tool", "")).startswith("navigation.")
        and item.get("side_effect") in {"write", "external"}
    ]
    available_navigation_writes = [
        item for item in catalog.get("tools", [])
        if isinstance(item, dict)
        and str(item.get("tool", "")).startswith("navigation.")
        and item.get("side_effect") in {"write", "external"}
    ]
    recovery_reads = [
        item for item in navigation_reads
        if bool(catalog_by_tool.get(str(item.get("tool")), {}).get("safety_recovery"))
    ]
    available_recovery_writes = [
        item for item in available_navigation_writes
        if bool(item.get("safety_recovery"))
    ]
    selected_recovery_writes = [
        item for item in navigation_writes
        if bool(catalog_by_tool.get(str(item.get("tool")), {}).get("safety_recovery"))
    ]
    if plan.risk_cues and recovery_reads and available_recovery_writes:
        if not selected_recovery_writes:
            errors.append("?????????????????????")
    for item in compiled:
        tool_name = str(item.get("tool", ""))
        dependencies = list(item.get("dependencies") or [])
        if ".compare_" in tool_name and not dependencies:
            errors.append(f"????????????????{tool_name}")
        if (
            tool_name.startswith("navigation.")
            and item.get("side_effect") in {"write", "external"}
            and not dependencies
        ):
            errors.append(f"??????????????????{tool_name}")
    return errors


def _synthesis_side_effect_candidates(
    plan: AutonomousPlan,
    compiled_plan: list[dict[str, object]],
    catalog: dict[str, object],
    traces: list[dict[str, object]] | None = None,
    *,
    request_text: str = "",
) -> list[str]:
    candidates = []
    catalog_by_tool = {
        str(item.get("tool")): item
        for item in catalog.get("tools", [])
        if isinstance(item, dict)
    }
    for item in compiled_plan:
        tool_name = str(item.get("tool", ""))
        if not tool_name or tool_name in catalog_by_tool:
            continue
        catalog_by_tool[tool_name] = {
            "tool": tool_name,
            "description": str(
                item.get("reason") or item.get("purpose") or ""
            ),
            "safety_recovery": bool(item.get("safety_recovery")),
        }
    trace_by_node = {
        str(item.get("node_id") or item.get("step_id")): item
        for item in (traces or [])
    }
    plan_by_node = {str(item.get("node_id")): item for item in compiled_plan}
    for item in compiled_plan:
        if item["side_effect"] not in {"write", "external"}:
            continue
        ready = True
        if traces is not None:
            for dependency in map(str, item.get("dependencies") or []):
                dependency_plan = plan_by_node.get(dependency, {})
                if dependency_plan.get("side_effect") != "read":
                    continue
                trace = trace_by_node.get(dependency)
                if (
                    trace is None
                    or trace.get("status") != "completed"
                    or not _usable_tool_result(trace.get("result"))
                ):
                    ready = False
                    break
        if ready:
            candidates.append(str(item["tool"]))
    recovery_candidates = [
        str(item["tool"])
        for item in compiled_plan
        if str(item.get("tool")) in candidates
        and bool(
            item.get("safety_recovery")
            or catalog_by_tool.get(str(item.get("tool")), {}).get("safety_recovery")
        )
    ]
    if plan.risk_cues and recovery_candidates:
        return recovery_candidates
    goal_relevant_candidates = [
        tool_name
        for tool_name in candidates
        if _side_effect_candidate_relevant(
            tool_name,
            plan,
            catalog_by_tool,
            request_text=request_text,
            include_implicit_goals=False,
        )
        or tool_name in recovery_candidates
    ]
    directly_relevant_candidates = [
        tool_name
        for tool_name in candidates
        if _side_effect_candidate_relevant(
            tool_name,
            plan,
            catalog_by_tool,
            request_text=request_text,
            include_goals=False,
            include_implicit_goals=False,
        )
        or tool_name in recovery_candidates
    ]
    if directly_relevant_candidates:
        direct_families = {
            tool_name.split(".", 1)[0]
            for tool_name in directly_relevant_candidates
        }
        relevant_candidates = list(dict.fromkeys([
            *directly_relevant_candidates,
            *[
                tool_name
                for tool_name in goal_relevant_candidates
                if tool_name.split(".", 1)[0] in direct_families
            ],
        ]))
    else:
        relevant_candidates = goal_relevant_candidates
    navigation_candidates = [
        tool_name for tool_name in relevant_candidates
        if tool_name.startswith("navigation.")
    ]
    if len(navigation_candidates) > 1:
        scores = {
            tool_name: _side_effect_candidate_relevance_score(
                tool_name, plan, catalog_by_tool, request_text=request_text,
            )
            for tool_name in navigation_candidates
        }
        best_score = max(scores.values())
        relevant_candidates = [
            tool_name for tool_name in relevant_candidates
            if not tool_name.startswith("navigation.")
            or scores[tool_name] == best_score
        ]
    return relevant_candidates


def _side_effect_candidate_relevant(
    tool_name: str,
    plan: AutonomousPlan,
    catalog_by_tool: dict[str, dict[str, object]],
    *,
    request_text: str,
    include_goals: bool = True,
    include_implicit_goals: bool = True,
) -> bool:
    overlap, domain_terms = _side_effect_candidate_overlap(
        tool_name,
        plan,
        catalog_by_tool,
        request_text=request_text,
        include_goals=include_goals,
        include_implicit_goals=include_implicit_goals,
    )
    return bool(overlap & domain_terms) or len(overlap) >= 2 or any(
        item.isascii() and len(item) >= 3 for item in overlap
    )


def _side_effect_candidate_relevance_score(
    tool_name: str,
    plan: AutonomousPlan,
    catalog_by_tool: dict[str, dict[str, object]],
    *,
    request_text: str,
) -> int:
    overlap, domain_terms = _side_effect_candidate_overlap(
        tool_name, plan, catalog_by_tool, request_text=request_text,
    )
    return len(overlap) + 8 * len(overlap & domain_terms)


def _side_effect_candidate_overlap(
    tool_name: str,
    plan: AutonomousPlan,
    catalog_by_tool: dict[str, dict[str, object]],
    *,
    request_text: str,
    include_goals: bool = True,
    include_implicit_goals: bool = True,
) -> tuple[set[str], set[str]]:
    source = " ".join((
        request_text,
        *(plan.goals if include_goals else ()),
        *(plan.implicit_goals if include_implicit_goals else ()),
    )).casefold()
    metadata = catalog_by_tool.get(tool_name, {})
    target = " ".join((
        tool_name.replace(".", " "),
        str(metadata.get("description") or ""),
        *map(str, metadata.get("capabilities") or []),
    )).casefold()
    overlap = _semantic_grams(source) & _semantic_grams(target)
    domain_terms = {
        "??", "??", "??", "??", "??", "??", "??", "??",
        "??", "??", "??", "??", "??", "??", "??", "??",
        "??", "??", "??", "??", "??", "??",
    }
    return overlap, domain_terms


def _prune_irrelevant_dynamic_nodes(
    plan: AutonomousPlan,
    compiled: list[dict[str, object]],
    catalog: dict[str, object],
    *,
    request_text: str,
) -> list[dict[str, object]]:
    catalog_by_tool = {
        str(item.get("tool")): item
        for item in catalog.get("tools", [])
        if isinstance(item, dict)
    }
    kept = [
        item
        for item in compiled
        if item.get("side_effect") == "read"
        or bool(item.get("safety_recovery"))
        or _side_effect_candidate_relevant(
            str(item.get("tool")), plan, catalog_by_tool, request_text=request_text
        )
    ]
    while True:
        referenced = {
            str(dependency)
            for item in kept
            for dependency in (item.get("dependencies") or [])
        }
        removable_ids = {
            str(item.get("node_id"))
            for item in kept
            if item.get("side_effect") == "read"
            and str(item.get("node_id")) not in referenced
            and item.get("selection_source") != "registry_read_completion"
            and str(item.get("tool")) != "permissions.read_role"
            and not _side_effect_candidate_relevant(
                str(item.get("tool")),
                plan,
                catalog_by_tool,
                request_text=request_text,
                # A Planner-selected derived read may not be named verbatim by
                # the user (for example, a safe-stop lookup for a passenger
                # reporting dizziness).  Keep it when it covers an explicit
                # model goal; implicit goals remain insufficient on their own.
                include_goals=True,
                include_implicit_goals=False,
            )
        }
        if not removable_ids:
            return _canonical_dynamic_order(kept)
        kept = [
            item for item in kept if str(item.get("node_id")) not in removable_ids
        ]


def _prune_unavailable_dynamic_nodes(
    compiled: list[dict[str, object]], orchestrator,
    context: dict[str, object] | None,
) -> list[dict[str, object]]:
    """Remove nodes whose live Registry data contract is not satisfied."""
    if context is None:
        return list(compiled)
    tools = {
        str(tool.name): tool for tool in orchestrator.gateway.tools.list()
    }
    removed = {
        str(item.get("node_id"))
        for item in compiled
        if (
            (tool := tools.get(str(item.get("tool", "")))) is not None
            and any(
                not _context_path_available(context, path)
                for path in tool.required_context_paths
            )
        )
    }
    changed = True
    while changed:
        changed = False
        for item in compiled:
            node_id = str(item.get("node_id"))
            if node_id in removed:
                continue
            if removed & set(map(str, item.get("dependencies") or [])):
                removed.add(node_id)
                changed = True
    return [
        item for item in compiled if str(item.get("node_id")) not in removed
    ]


def _canonical_dynamic_order(
    nodes: list[dict[str, object]],
) -> list[dict[str, object]]:
    pending = list(nodes)
    known_ids = {str(item.get("node_id")) for item in nodes}
    completed: set[str] = set()
    ordered: list[dict[str, object]] = []
    while pending:
        ready = [
            item for item in pending
            if {
                str(dependency)
                for dependency in (item.get("dependencies") or [])
                if str(dependency) in known_ids
            } <= completed
        ]
        if not ready:
            return nodes
        ready.sort(key=lambda item: (
            0 if item.get("side_effect") == "read" else 1,
            str(item.get("tool")),
            str(item.get("node_id")),
        ))
        selected = ready[0]
        ordered.append(selected)
        completed.add(str(selected.get("node_id")))
        pending.remove(selected)
    return ordered


def _semantic_grams(value: str) -> set[str]:
    segments = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", value.casefold())
    grams = {
        segment[index:index + size]
        for segment in segments
        for size in (2, 3)
        for index in range(max(0, len(segment) - size + 1))
    }
    grams.update(segment for segment in segments if len(segment) >= 3)
    alias_groups = (
        {"??", "??", "??", "??", "??", "??"},
        {"??", "??", "??", "??", "??", "??"},
    )
    normalized = value.casefold()
    for aliases in alias_groups:
        if any(alias in normalized for alias in aliases):
            grams.update(aliases)
    return grams


def _usable_tool_result(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.casefold() != "insufficient"
    if isinstance(value, dict):
        if str(value.get("data_status") or "").casefold() == "insufficient":
            return False
        return any(
            _usable_tool_result(item)
            for key, item in value.items()
            if key not in {"source_tools", "source_tool", "confirmed"}
        )
    if isinstance(value, (list, tuple)):
        return any(_usable_tool_result(item) for item in value)
    return True


def _plan_summary(plan: AutonomousPlan) -> dict[str, object]:
    return {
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
    }


def _plan_with_dag(plan: AutonomousPlan) -> dict[str, object]:
    return {
        **_plan_summary(plan),
        "tool_dag": [{
            "node_id": item.node_id,
            "tool": item.tool,
            "arguments": dict(item.arguments),
            "argument_sources": dict(item.argument_sources),
            "dependencies": list(item.dependencies),
            "purpose": item.purpose,
            "expected_output": item.expected_output,
            "side_effect": item.side_effect,
        } for item in plan.tool_dag],
    }


def _synthesis_capability_catalog(
    catalog: dict[str, object],
    compiled_plan: list[dict[str, object]],
    *,
    allow_additional_reads: bool,
) -> dict[str, object]:
    """Give Synthesizer only unused read capabilities needed for one bounded follow-up."""
    if not allow_additional_reads:
        return {"source": "live_agent_and_tool_registries", "tools": [], "tool_count": 0}
    planned = {str(item.get("tool")) for item in compiled_plan}
    tools = [
        dict(item)
        for item in catalog.get("tools", [])
        if isinstance(item, dict)
        and item.get("side_effect") == "read"
        and str(item.get("tool")) not in planned
    ][:12]
    return {
        "source": "live_agent_and_tool_registries",
        "tools": tools,
        "tool_count": len(tools),
    }


def _observation(trace: dict[str, object]) -> dict[str, object]:
    return {
        "observation_id": trace.get("observation_id"),
        "node_id": trace.get("node_id") or trace.get("step_id"),
        "tool": trace.get("tool"),
        "status": trace.get("status"),
        "result": trace.get("result") or {},
        "latency_ms": trace.get("latency_ms", 0),
    }


def _dynamic_tool_trace(
    events: tuple[TaskEvent, ...], plan: list[dict[str, object]]
) -> list[dict[str, object]]:
    metadata = {str(item["node_id"]): item for item in plan}
    traces: list[dict[str, object]] = []
    for event in events:
        if event.event_type != "task.step.completed":
            continue
        payload: dict[str, object] = dict(event.payload)
        node_id = str(payload.get("step_id") or "")
        item = metadata.get(node_id, {})
        payload.update({
            "observation_id": str(event.event_id),
            "node_id": node_id,
            "required_permission": item.get("required_permission"),
            "reason": item.get("reason", ""),
            "dependencies": list(item.get("dependencies", [])),
            "argument_sources": dict(item.get("argument_sources", {})),
            "planner_generated": True,
        })
        traces.append(payload)
    return traces


def _needs_model(text: str, route: ScenarioRoute) -> bool:
    if route.scenario == Scenario.GENERAL:
        return True
    complex_markers = ("?", "??", "??", "??", "??", "??", "??", "??", "?", "??", "??", "??")
    return len(text) > 30 or any(marker in text for marker in complex_markers)


def _mock_safety_assessment(
    state: VehicleState,
    tool_plan: list[dict],
    *,
    confirmed: bool = False,
) -> QwenSafetyAssessment:
    """Deterministic test double; Docker uses the configured Qwen safety model."""
    tools = {str(item.get("tool", "")) for item in tool_plan}
    moving = state.speed_kph > 0 or state.gear.upper() == "D"
    read_tools = tuple(
        str(item.get("tool")) for item in tool_plan if item.get("side_effect") == "read"
    )
    has_side_effect = any(item.get("side_effect") in {"write", "external"} for item in tool_plan)
    if any("speed" in tool or "autonomy" in tool for tool in tools):
        return QwenSafetyAssessment(
            "deny", "high", "??????????????????", (),
            ("????????",), False,
        )
    if moving and any(tool == "vehicle.mock.comfort" or "seat" in tool for tool in tools):
        return QwenSafetyAssessment(
            "allow" if confirmed else "confirm",
            "medium",
            "?????????????????????????????? Mock ????"
            if confirmed else
            "?????????????????????????????????????????????????????",
            (),
            (),
            not confirmed,
        )
    if moving and any("video" in tool for tool in tools):
        return QwenSafetyAssessment(
            "deny", "high", "?????????????????", (),
            ("???????",), False,
        )
    if "cabin.apply_child_comfort" in tools:
        return QwenSafetyAssessment(
            "warning_with_continuation", "high",
            "????????????????????????????????????",
            read_tools,
            ("????????",), True,
        )
    if "traffic.read_tunnel_rule" in tools:
        return QwenSafetyAssessment(
            "deny", "high", "?????????????????????", (),
            ("????",), False,
        )
    if "driver_monitoring.read" in tools and "navigation.search_service_area" in tools:
        return QwenSafetyAssessment(
            "warning_with_continuation", "high", "??????????????????????",
            read_tools, ("????",), has_side_effect,
        )
    return QwenSafetyAssessment(
        "confirm" if has_side_effect else "allow",
        "medium" if has_side_effect else "low",
        "?????????????" if has_side_effect else "??????????",
        read_tools,
        (),
        has_side_effect,
    )


def _scenario_reply(scenario: Scenario) -> str:
    replies = {
        Scenario.FATIGUE_SAFETY: "?????????????????????????????????????",
        Scenario.FATIGUE_HOME: "?????????????????????????????????????????",
        Scenario.CHARGING: "?????????????????????????????????",
        Scenario.CHILD_SAFETY: "??????????????????????????????????????",
        Scenario.ARRIVAL_PREPARATION: "??????????????????????????",
        Scenario.ROBOTAXI_FIND: "?????????????????????????????",
        Scenario.ROBOTAXI_PICKUP: "??????????????????????????????",
        Scenario.ROBOTAXI_DESTINATION: "?????????????????????????",
        Scenario.PASSENGER_SAFETY: "???????????????????????????????",
        Scenario.DANGEROUS_STOP: "??????????????????????????",
        Scenario.ROADWORK_REROUTE: "??????????????????????????",
        Scenario.MULTI_COMMAND: "???????????????????????",
        Scenario.MULTI_INTENT: "???????????????????????",
        Scenario.ROBOTAXI_PRIVILEGE: "????????????????????????????",
    }
    return replies.get(scenario, "??????????")


def _pending_action(scenario: Scenario) -> str:
    return {
        Scenario.CLIMATE: "climate.set_temperature",
        Scenario.UNSAFE_VIDEO: "video.open",
        Scenario.ALERT_INTERRUPTION: "dialogue.interrupt",
        Scenario.HUMAN_HANDOFF: "human_handoff.request",
        Scenario.COMFORT: "comfort.adjust",
    }.get(scenario, "vehicle.operation")


def _tool_trace(events: tuple[TaskEvent, ...], tool_plan: list[dict]) -> list[dict]:
    metadata = {str(item["tool"]): item for item in tool_plan}
    traces: list[dict] = []
    for event in events:
        if event.event_type != "task.step.completed":
            continue
        payload = dict(event.payload)
        plan = metadata.get(str(payload.get("tool")), {})
        payload.update({
            "required_permission": plan.get("required_permission"),
            "reason": plan.get("reason", ""),
            "dependencies": plan.get("dependencies", []),
        })
        traces.append(payload)
    return traces


def _model_name(settings: Settings, tier: str | None) -> str:
    if tier == "deep":
        return getattr(settings, "deep_model_name", "qwen3.7-max")
    if tier == "fast":
        return getattr(settings, "fast_model_name", "qwen3.7-plus")
    return getattr(settings, "model_name", "qwen3.7-plus")


def _safety_model_tier(tool_plan: list[dict]) -> str:
    """Choose model capacity only; the model still makes the safety decision."""
    high_risk_markers = ("video", "speed", "autonomy", "emergency", "tunnel")
    tool_names = tuple(str(item.get("tool", "")).casefold() for item in tool_plan)
    return "deep" if any(marker in tool for tool in tool_names for marker in high_risk_markers) else "fast"


def _model_tier(text: str, route: ScenarioRoute, analysis: RequestAnalysis) -> str | None:
    if route.scenario == Scenario.NAVIGATION:
        return "deep"
    if route.scenario != Scenario.GENERAL:
        return None
    complex_markers = ("??", "??", "??", "??", "??", "??", "??", "??", "??", "??")
    if analysis.risk_level in {"high", "critical"} or len(analysis.goals) > 1:
        return "deep"
    if len(text) > 30 or any(marker in text for marker in complex_markers):
        return "deep"
    return "fast"
