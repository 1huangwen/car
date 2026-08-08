from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .autonomy_models import AutonomousPlan, PlannedToolNode, SynthesisResult

class ModelProviderError(RuntimeError):
    """Safe provider failure. Never contains credentials or upstream response bodies."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "provider_error",
        diagnostic: str = "",
        attempt_count: int = 0,
        attempt_latencies_ms: tuple[int, ...] = (),
        model_name: str = "",
        role: str = "",
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.diagnostic = diagnostic
        self.attempt_count = attempt_count
        self.attempt_latencies_ms = attempt_latencies_ms
        self.latency_ms = sum(attempt_latencies_ms)
        self.model_name = model_name
        self.role = role


class _StructuredTurn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    intent: str = Field(min_length=1, max_length=100)
    goals: list[str] = Field(min_length=1, max_length=8)
    risk_level: str = Field(pattern="^(low|medium|high)$")
    risks: list[str] = Field(default_factory=list, max_length=8)
    plan: list[str] = Field(min_length=1, max_length=10)
    needs_confirmation: bool
    reply: str = Field(min_length=1, max_length=1200)


class _StructuredSafety(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decision: str = Field(pattern="^(allow|confirm|deny|warning_with_continuation)$")
    risk_level: str = Field(pattern="^(low|medium|high)$")
    reason: str = Field(min_length=1, max_length=260)
    allowed_operations: list[str] = Field(default_factory=list, max_length=8)
    forbidden_operations: list[str] = Field(default_factory=list, max_length=8)
    requires_confirmation: bool
    intent: str = Field(default="", max_length=120)
    goals: list[str] = Field(default_factory=list, max_length=4)
    reply: str = Field(default="", max_length=260)
    operation_decisions: list["_StructuredOperationDecision"] = Field(default_factory=list, max_length=8)
    evidence_factors: list[str] = Field(default_factory=list, max_length=8)
    new_risk_detected: bool = False
    changed_facts: list[str] = Field(default_factory=list, max_length=8)


class _StructuredOperationDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool: str = Field(min_length=1, max_length=160)
    decision: str = Field(pattern="^(allow|confirm|deny)$")
    reason: str = Field(min_length=1, max_length=260)


class _StructuredConfirmSafety(BaseModel):
    """Minimal schema for the incremental confirmation safety review."""

    model_config = ConfigDict(extra="ignore")

    decision: str = Field(pattern="^(allow|deny)$")
    reason: str = Field(min_length=1, max_length=260)
    operation_decisions: list[_StructuredOperationDecision] = Field(min_length=1, max_length=8)
    new_risk_detected: bool
    changed_facts: list[str] = Field(default_factory=list, max_length=8)


class _StructuredPlannerNode(BaseModel):
    model_config = ConfigDict(extra="ignore")

    node_id: str = Field(min_length=1, max_length=80)
    tool: str = Field(min_length=1, max_length=160)
    arguments: dict[str, object] = Field(default_factory=dict)
    argument_sources: dict[str, str] = Field(default_factory=dict)
    dependencies: list[str] = Field(default_factory=list, max_length=12)
    purpose: str = Field(min_length=1, max_length=180)
    expected_output: str = Field(min_length=1, max_length=180)
    # Registry metadata is authoritative.  Keeping this optional lets a
    # structurally incomplete model plan reach the registry-backed repair and
    # semantic DAG correction path without inventing a side-effect value.
    side_effect: str | None = Field(default=None, pattern="^(read|write|external)$")


class _StructuredPlanner(BaseModel):
    model_config = ConfigDict(extra="ignore")

    inferred_scenario: str = Field(min_length=1, max_length=120)
    goals: list[str] = Field(min_length=1, max_length=10)
    implicit_goals: list[str] = Field(default_factory=list, max_length=8)
    constraints: list[str] = Field(default_factory=list, max_length=10)
    entities: dict[str, object] = Field(default_factory=dict)
    risk_cues: list[str] = Field(default_factory=list, max_length=10)
    missing_information: list[str] = Field(default_factory=list, max_length=8)
    confidence: float = Field(ge=0, le=1)
    next_action: str = Field(pattern="^(plan|clarify|unsupported)$")
    execution_intent: str = Field(
        default="unspecified", pattern="^(advise|execute|unspecified)$"
    )
    clarification_question: str = Field(default="", max_length=300)
    capability_queries: list[str] = Field(default_factory=list, max_length=6)
    tool_dag: list[_StructuredPlannerNode] = Field(default_factory=list, max_length=12)


class _StructuredSynthesis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    inferred_scenario: str = Field(min_length=1, max_length=120)
    user_reply: str = Field(min_length=1, max_length=1800)
    service_plan: list[dict[str, object]] = Field(default_factory=list, max_length=12)
    evidence: list[dict[str, object]] = Field(default_factory=list, max_length=16)
    selected_side_effect_tools: list[str] = Field(default_factory=list, max_length=10)
    additional_read_dag: list[_StructuredPlannerNode] = Field(default_factory=list, max_length=8)
    needs_more_data: bool = False
    missing_information: list[str] = Field(default_factory=list, max_length=8)
    execution_intent: str = Field(
        default="unspecified", pattern="^(advise|execute|unspecified)$"
    )


@dataclass(frozen=True)
class QwenAnalysis:
    intent: str
    goals: tuple[str, ...]
    risk_level: str
    risks: tuple[str, ...]
    plan: tuple[str, ...]
    needs_confirmation: bool


@dataclass(frozen=True)
class QwenTurn:
    analysis: QwenAnalysis
    reply: str
    attempt_count: int = 1
    attempt_latencies_ms: tuple[int, ...] = ()
    model_name: str = ""


@dataclass(frozen=True)
class QwenSafetyAssessment:
    decision: str
    risk_level: str
    reason: str
    allowed_operations: tuple[str, ...]
    forbidden_operations: tuple[str, ...]
    requires_confirmation: bool
    intent: str = ""
    goals: tuple[str, ...] = ()
    reply: str = ""
    assessment_id: str = ""
    operation_decisions: tuple[dict[str, str], ...] = ()
    evidence_factors: tuple[str, ...] = ()
    new_risk_detected: bool = False
    changed_facts: tuple[str, ...] = ()
    attempt_count: int = 1
    attempt_latencies_ms: tuple[int, ...] = ()
    model_name: str = ""


_SYSTEM_PROMPT = """????????????????????????????????????????????????????
???????????????????????????????????????????????????????
???????????????????????????????????????????????????
??????? JSON ????? Markdown???????intent?goals?risk_level?risks?plan?needs_confirmation?reply?
risk_level ??? low?medium?high?goals?risks?plan ??????????????? 4 ??"""


_SAFETY_SYSTEM_PROMPT = """????????????????????????????????JSON?decision?risk_level?reason?allowed_operations?forbidden_operations?requires_confirmation?intent?goals?reply?operation_decisions?evidence_factors?new_risk_detected?changed_facts?decision??allow/confirm/deny/warning_with_continuation?operation_decisions????tool_plan???write/external???????tool?decision(allow/confirm/deny)?reason???reason???40??????evidence_factors?changed_facts??4?????????????????????????????????????????????????????????/????????????????????????????????????????????????????????????????????????????????????????????????????????confirmation.user_confirmed=true??????Mock?????????????????????????????????????????????????????Mock???????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????state_delta????????????Preview?changed_facts????state_delta??????????????reason?reply????120??????goals??4??reply???????????????????????????????"""

_CONFIRM_SYSTEM_PROMPT = """??????????????????????????????JSON?????????decision?reason?operation_decisions?new_risk_detected?changed_facts?
operation_decisions??????confirmed_operations???tool???????decision??allow?deny????????reason???state_delta???????????Preview???????Mock????allow???decision=allow?new_risk_detected=false?changed_facts=[]???state_delta???????????????????deny????????decision=deny?changed_facts????state_delta?????????????????confirm??????"""


_PLANNER_SYSTEM_PROMPT = """?????? Agent ?????????????????????????????????????????????????????????????? capability_catalog ??????????????
??????? scenario_id??????????????????????tool ?????? capability_catalog.tools ???? ID?unavailable_tools ?????????????????? tool_dag?side_effect ????????arguments ?? input_schema.properties ??????????????input_schema ?? properties ? arguments ? argument_sources ??????????????????????????? session_id?trip_id?API Key ????????argument_sources ???????? user/context/workflow/?? node_id?????????????? goals ? implicit_goals?????????????????????? DAG?purpose ? expected_output ????40?????????????????????????????????????/?????????????????????????????????????????????????
?? risk_cues ???????????????????????????????????????????/??????????????????????????? safety_recovery=true ??????????????????? safety_recovery=true ???????????????????????????????????????????????????????????????????????????????????? read ?????????????????????
inferred_scenario ???????????????????????????????execution_intent ?????????????????????????????????????????????????? execute???????????????????????/??????????????????? advise?????????????????????????????????????????? execute?????????/??????????advise ???????????????????? write/external ????????????context_summary ????/???? GPS??????????????????????????? capability_catalog ????????????????????????????????????????/????????????????????????????????????\n????????????????????????????????????????????????????????????????????????????????
??????????? request ??????????????????????? context_summary.driver_monitoring ? fatigue_score >= 0.7?continuous_drive_hours >= 2????????????? risk_cues?????????????????????????????????????????????????????????????????????????????????????????????????????????????
?? goals ? implicit_goals ????????????????????????????????????risk_cues ??????????????????????????????????????????????????????????????? context_summary.permissions ?????????????????????????????????? permissions.read_role ????????????????
??????????capability_catalog ???? dependency_hints ??????????????????????????????? DAG????? node_id ?? dependencies?recommended_dependency_hints ????????????????????????????????????????????????????????????????? compare ????????????????????????????? navigation write/external ???????????????????????????????????????? navigation write/external ?????????????????????????????????????validation_feedback ?????????? DAG ????previous_plan ??????????????????????????? node_id???? validation_feedback ??????????????????????????????????????????next_action=clarify ????????????????? next_action=unsupported??? next_action=plan???? JSON?????? inferred_scenario?goals?implicit_goals?constraints?entities?risk_cues?missing_information?confidence?next_action?execution_intent?clarification_question?capability_queries?tool_dag?"""


_SYNTHESIS_SYSTEM_PROMPT = """
?????????????????????????????????????????????????????????????????????????????????????????????????? ID????Observation ID?Planner?Synthesizer???????????????MCP????????????? user_reply?????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????
?????? Agent ??????????? request?planner_analysis ??? observations ??????????????????????????????????????????????????????????evidence ?????? observations ??? status=completed ? observation_id?????????????????????selected_side_effect_tools ??? planned_side_effect_tools ???\nuser_reply ????????????? ID?observation_id???????????????????MCP?????????????????????????????? observations ?????????????????????????????????????????? ID ???????????????? user_reply?
??? execution_intent???????????????????????????????? advise??????????????????????????????? execute?????????/???????????????????????????????advise ?????????????execute ??????????????????????????????planner_analysis.risk_cues ??? planned_side_effect_details ?? safety_recovery=true ???????????????????????????????????????????????????????????????????????????????planned_side_effect_details ????????????????????????????????????????????????????????????? additional_read_dag ??????????????? capability_catalog ? side_effect=read?allow_additional_reads=false ????????????????????????????????????? planner_analysis.risk_cues ??????????????????????user_reply ????????????????????????/?????????????????????????????????????????????
??? JSON?????? inferred_scenario?user_reply?service_plan?evidence?execution_intent?selected_side_effect_tools?additional_read_dag?needs_more_data?missing_information?"""


def _compact_vehicle_state(value: dict[str, object]) -> dict[str, object]:
    keys = (
        "speed_kph", "gear", "battery_percent", "cabin_temperature_c",
        "navigation_active", "active_alerts", "road_events", "passenger_events",
    )
    return {key: value[key] for key in keys if key in value and value[key] not in (None, [], {})}


def _compact_scenario_context(value: dict[str, object] | None) -> dict[str, object]:
    context = value or {}
    compact: dict[str, object] = {}
    if context.get("mode") is not None:
        compact["mode"] = context["mode"]
    selections = {
        "environment": (
            "road_type", "traffic_level", "speed_limit_kph", "tunnel", "no_stop_rule",
            "roadwork", "traffic_control", "nearest_service_area_km", "eta_minutes",
        ),
        "driver_monitoring": (
            "continuous_drive_hours", "blink_rate", "fatigue_score", "camera_status",
        ),
        "trip": ("destination", "remaining_distance_km"),
        "order": ("status",),
        "permissions": ("role", "denied"),
    }
    for section, keys in selections.items():
        source = context.get(section)
        if not isinstance(source, dict):
            continue
        selected = {key: source[key] for key in keys if key in source and source[key] not in (None, [], {})}
        if selected:
            compact[section] = selected
    passengers = context.get("passengers")
    if isinstance(passengers, list) and passengers:
        compact["passengers"] = [
            {key: item[key] for key in ("role", "seat", "needs") if key in item}
            for item in passengers[:4]
            if isinstance(item, dict)
        ]
    gps = context.get("gps")
    if isinstance(gps, dict):
        destination = gps.get("destination")
        compact["gps"] = {
            "vehicle_position_available": isinstance(gps.get("vehicle"), dict),
            "destination": destination.get("name") if isinstance(destination, dict) else None,
            "alternative_pickup_count": len(gps.get("alternative_pickup_points", []))
            if isinstance(gps.get("alternative_pickup_points"), list) else 0,
        }
    return compact


def _compact_tool_plan(value: list[dict[str, object]] | None) -> list[dict[str, object]]:
    plan = value or []
    read_tools = [str(item.get("tool", "")) for item in plan if item.get("side_effect") == "read"]
    compact: list[dict[str, object]] = []
    if read_tools:
        compact.append({
            "tool": "read_bundle",
            "side_effect": "read",
            "required_permission": None,
            "purpose": f"????{len(read_tools)}?????????????",
        })
    compact.extend({
        "tool": str(item.get("tool", "")),
        "side_effect": str(item.get("side_effect", "read")),
        "required_permission": item.get("required_permission"),
        "purpose": str(item.get("reason", ""))[:80],
    } for item in plan if item.get("side_effect") in {"write", "external"})
    return compact[:6]


class QwenProvider:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model_name: str,
        transport: httpx.AsyncBaseTransport | None = None,
        # The relay commonly takes 7-10s even for a small Plus response.
        # Keep enough headroom so a healthy upstream is not misreported as
        # unavailable at the exact eight-second boundary.
        total_timeout: float = 40.0,
        connect_timeout: float = 3.0,
        safety_timeout: float = 40.0,
        max_tokens: int = 180,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.total_timeout = total_timeout
        self.connect_timeout = connect_timeout
        self.safety_timeout = safety_timeout
        self.max_tokens = max_tokens
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(total_timeout, connect=connect_timeout),
            transport=transport,
        )

    async def aclose(self) -> None:
        """Close request-scoped HTTP resources without exposing credentials."""
        await self._client.aclose()

    async def analyze(
        self,
        text: str,
        vehicle_state: dict[str, object],
        *,
        model_name: str | None = None,
        max_tokens: int | None = None,
        context: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> QwenTurn:
        payload = {
            "model": model_name or self.model_name,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                *(history or [])[-8:],
                {
                    "role": "user",
                    "content": json.dumps(
                        {"request": text, "vehicle_state": vehicle_state, "context": context},
                        ensure_ascii=False,
                    ),
                },
            ],
            "temperature": 0.2,
            "enable_thinking": False,
            "max_tokens": max_tokens or self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        selected_model = model_name or self.model_name
        payload["model"] = selected_model
        attempt_latencies: list[int] = []
        last_error = ModelProviderError("Qwen request failed")
        for attempt in range(2):
            started = time.perf_counter()
            try:
                response = await self._client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                    timeout=httpx.Timeout(
                        _attempt_timeout(selected_model, attempt, self.total_timeout), connect=self.connect_timeout
                    ),
                )
            except httpx.TimeoutException as exc:
                attempt_latencies.append(round((time.perf_counter() - started) * 1000))
                last_error = ModelProviderError("Qwen request timed out", reason="model_timeout")
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                attempt_latencies.append(round((time.perf_counter() - started) * 1000))
                last_error = ModelProviderError("Qwen request failed", reason="provider_error")
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            attempt_latencies.append(round((time.perf_counter() - started) * 1000))
            if response.status_code == 429:
                if attempt == 0:
                    await asyncio.sleep(_retry_delay(response.headers.get("Retry-After")))
                    continue
                raise ModelProviderError("Qwen rate limit reached", reason="rate_limited")
            if response.status_code >= 500:
                last_error = ModelProviderError("Qwen request failed", reason="provider_error")
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error
            try:
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                parsed = _StructuredTurn.model_validate_json(_strip_code_fence(content))
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, ValidationError) as exc:
                last_error = ModelProviderError("Qwen returned invalid structured output", reason="invalid_model_output")
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            return QwenTurn(
                analysis=QwenAnalysis(
                    intent=parsed.intent,
                    goals=tuple(parsed.goals),
                    risk_level=parsed.risk_level,
                    risks=tuple(parsed.risks),
                    plan=tuple(parsed.plan),
                    needs_confirmation=parsed.needs_confirmation,
                ),
                reply=parsed.reply,
                attempt_count=attempt + 1,
                attempt_latencies_ms=tuple(attempt_latencies),
                model_name=selected_model,
            )
        else:
            raise last_error

    async def plan_autonomously(
        self,
        text: str,
        vehicle_state: dict[str, object],
        *,
        capability_catalog: dict[str, object],
        history: list[dict[str, str]] | None = None,
        workflow: dict[str, object] | None = None,
        context_summary: dict[str, object] | None = None,
        validation_feedback: list[str] | None = None,
        previous_plan: dict[str, object] | None = None,
        model_name: str | None = None,
    ) -> AutonomousPlan:
        permissions = (
            (context_summary or {}).get("permissions")
            if isinstance(context_summary, dict)
            else None
        )
        denied_permissions = (
            permissions.get("denied") if isinstance(permissions, dict) else None
        )

        def validate_planner(value: BaseModel) -> None:
            assert isinstance(value, _StructuredPlanner)
            required_execution_intent = _required_execution_intent(
                text, value.risk_cues
            )
            if (
                required_execution_intent is not None
                and value.execution_intent != required_execution_intent
            ):
                raise ValueError(
                    "execution_intent???"
                    f"{required_execution_intent}???????????????"
                    "??????????????????"
                )
            articulated_boundary = any(
                "??" in str(item) or "permission" in str(item).casefold()
                for item in [*value.constraints, *value.risk_cues]
            )
            if (
                value.next_action == "clarify"
                and denied_permissions
                and articulated_boundary
            ):
                raise ValueError(
                    "????????????????????????"
                    "???????????????????"
                )

        parsed, attempts, latencies, selected_model = await self._autonomy_completion(
            system_prompt=_PLANNER_SYSTEM_PROMPT,
            model_input={
                "request": text,
                "vehicle_state": _compact_vehicle_state(vehicle_state),
                "context_summary": context_summary or {},
                "active_workflow": workflow or {},
                "capability_catalog": capability_catalog,
                "validation_feedback": (validation_feedback or [])[:8],
                "previous_plan": previous_plan or {},
            },
            history=(history or [])[-16:],
            output_model=_StructuredPlanner,
            max_tokens=2200,
            model_name=model_name,
            role="planner",
            semantic_validator=validate_planner,
        )
        assert isinstance(parsed, _StructuredPlanner)
        return AutonomousPlan(
            inferred_scenario=parsed.inferred_scenario,
            goals=tuple(parsed.goals),
            implicit_goals=tuple(parsed.implicit_goals),
            constraints=tuple(parsed.constraints),
            entities=dict(parsed.entities),
            risk_cues=tuple(parsed.risk_cues),
            missing_information=tuple(parsed.missing_information),
            confidence=parsed.confidence,
            next_action=parsed.next_action,
            execution_intent=parsed.execution_intent,
            clarification_question=parsed.clarification_question,
            capability_queries=tuple(parsed.capability_queries),
            tool_dag=tuple(_planner_node(item) for item in parsed.tool_dag),
            attempt_count=attempts,
            attempt_latencies_ms=latencies,
            model_name=selected_model,
        )

    async def synthesize_autonomous(
        self,
        *,
        planner_analysis: dict[str, object],
        observations: list[dict[str, object]],
        planned_side_effect_tools: list[str],
        capability_catalog: dict[str, object],
        allow_additional_reads: bool,
        request_text: str = "",
        planned_side_effect_details: list[dict[str, object]] | None = None,
        model_name: str | None = None,
    ) -> SynthesisResult:
        expected_observation_ids = {
            str(item.get("observation_id"))
            for item in observations
            if item.get("observation_id") and item.get("status") == "completed"
        }
        planned_side_effect_set = set(planned_side_effect_tools)
        recovery_tools = {
            str(item.get("tool"))
            for item in (planned_side_effect_details or [])
            if isinstance(item, dict) and item.get("safety_recovery")
        } if planner_analysis.get("execution_intent") == "execute" else set()

        def validate_synthesis(value: BaseModel) -> None:
            assert isinstance(value, _StructuredSynthesis)
            evidence_ids = {
                str(item.get("observation_id"))
                for item in value.evidence
                if item.get("observation_id")
            }
            unknown_evidence = sorted(evidence_ids - expected_observation_ids)
            if unknown_evidence:
                raise ValueError("evidence ???? observation_id?" + "?".join(unknown_evidence))
            unknown = sorted(set(value.selected_side_effect_tools) - planned_side_effect_set)
            if unknown:
                raise ValueError("selected_side_effect_tools ????????" + "?".join(unknown))
            if (
                planner_analysis.get("execution_intent") == "execute"
                and planned_side_effect_tools
                and (
                    value.execution_intent != "execute"
                    or not value.selected_side_effect_tools
                )
            ):
                raise ValueError(
                    "Planner execution_intent=execute ?????????????????"
                )
            if (
                planner_analysis.get("execution_intent") == "advise"
                and (
                    value.execution_intent != "advise"
                    or bool(value.selected_side_effect_tools)
                )
            ):
                raise ValueError(
                    "Planner execution_intent=advise ? Synthesizer ?????????"
                )
            if value.execution_intent == "advise" and value.selected_side_effect_tools:
                raise ValueError("execution_intent=advise ??????????")
            confirmation_requested = any(
                marker in value.user_reply
                for marker in ("????", "???", "???", "????")
            ) or any(
                any(
                    marker in str(item.get(key, ""))
                    for marker in ("????", "???", "???", "????")
                    for key in ("description", "status")
                )
                for item in value.service_plan
                if isinstance(item, dict)
            )
            if (
                confirmation_requested
                and planned_side_effect_tools
                and not value.selected_side_effect_tools
            ):
                raise ValueError("???????????????????????")
            if (
                value.execution_intent == "execute"
                and planned_side_effect_tools
                and not value.selected_side_effect_tools
            ):
                raise ValueError("execution_intent=execute ?????????????????")
            missing_recovery_tools = sorted(
                recovery_tools - set(value.selected_side_effect_tools)
            )
            if missing_recovery_tools:
                raise ValueError(
                    "?????????????????????????"
                    + "?".join(missing_recovery_tools)
                )
            completed_observations = [
                item for item in observations
                if item.get("status") == "completed"
            ]
            observations_ready = bool(completed_observations) and all(
                str(item.get("result", {}).get("data_status", "")).casefold()
                != "insufficient"
                for item in completed_observations
                if isinstance(item.get("result"), dict)
            ) and not any(item.get("status") == "failed" for item in observations)
            if (
                value.needs_more_data
                and planner_analysis.get("next_action") == "plan"
                and observations_ready
            ):
                raise ValueError(
                    "Planner??????????????????needs_more_data=true"
                )

        parsed, attempts, latencies, selected_model = await self._autonomy_completion(
            system_prompt=_SYNTHESIS_SYSTEM_PROMPT,
            model_input={
                "request": request_text,
                "planner_analysis": {
                    key: planner_analysis.get(key)
                    for key in (
                        "inferred_scenario", "goals", "implicit_goals",
                        "constraints", "entities", "risk_cues",
                        "missing_information", "confidence", "next_action",
                        "execution_intent",
                    )
                },
                "observations": [
                    {
                        **dict(item),
                        "result": (
                            item.get("result")
                            if not isinstance(item.get("result"), str)
                            else item.get("result", "")[:1800]
                        ),
                    }
                    for item in observations
                ],
                "planned_side_effect_tools": planned_side_effect_tools,
                "planned_side_effect_details": (planned_side_effect_details or [])[:8],
                "capability_catalog": list(capability_catalog)[:10],
                "allow_additional_reads": allow_additional_reads,
            },
            history=[],
            output_model=_StructuredSynthesis,
            max_tokens=1800,
            model_name=model_name,
            role="synthesizer",
            semantic_validator=validate_synthesis,
        )
        assert isinstance(parsed, _StructuredSynthesis)
        additional = tuple(_planner_node(item) for item in parsed.additional_read_dag)
        if not allow_additional_reads and additional:
            raise ModelProviderError(
                "Qwen requested an extra tool round after the bounded limit",
                reason="invalid_model_output",
                diagnostic="additional_read_dag_not_allowed",
            )
        return SynthesisResult(
            inferred_scenario=parsed.inferred_scenario,
            user_reply=parsed.user_reply,
            service_plan=tuple(dict(item) for item in parsed.service_plan),
            evidence=tuple(dict(item) for item in parsed.evidence),
            selected_side_effect_tools=tuple(parsed.selected_side_effect_tools),
            additional_read_dag=additional,
            needs_more_data=parsed.needs_more_data,
            missing_information=tuple(parsed.missing_information),
            execution_intent=parsed.execution_intent,
            attempt_count=attempts,
            attempt_latencies_ms=latencies,
            model_name=selected_model,
        )

    async def _autonomy_completion(
        self,
        *,
        system_prompt: str,
        model_input: dict[str, object],
        history: list[dict[str, str]],
        output_model: type[BaseModel],
        max_tokens: int,
        model_name: str | None,
        role: str,
        semantic_validator: Callable[[BaseModel], None] | None = None,
    ) -> tuple[BaseModel, int, tuple[int, ...], str]:
        selected_model = model_name or self.model_name
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": json.dumps(model_input, ensure_ascii=False)},
        ]
        attempt_latencies: list[int] = []
        last_error = ModelProviderError(
            f"Qwen {role} request failed",
            reason=f"{role}_provider_error",
            model_name=selected_model,
            role=role,
        )

        def provider_error(
            message: str,
            *,
            reason: str,
            diagnostic: str = "",
        ) -> ModelProviderError:
            return ModelProviderError(
                message,
                reason=reason,
                diagnostic=diagnostic,
                attempt_count=len(attempt_latencies),
                attempt_latencies_ms=tuple(attempt_latencies),
                model_name=selected_model,
                role=role,
            )

        for attempt in range(1 if role == 'synthesizer' else 2):
            payload = {
                "model": selected_model,
                "messages": messages,
                "temperature": 0,
                "enable_thinking": False,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            started = time.perf_counter()
            try:
                response = await self._client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                    timeout=httpx.Timeout(
                        _attempt_timeout(selected_model, attempt, self.total_timeout), connect=self.connect_timeout
                    ),
                )
            except httpx.TimeoutException as exc:
                attempt_latencies.append(round((time.perf_counter() - started) * 1000))
                last_error = provider_error(
                    f"Qwen {role} request timed out", reason="model_timeout"
                )
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                attempt_latencies.append(round((time.perf_counter() - started) * 1000))
                last_error = provider_error(
                    f"Qwen {role} request failed", reason=f"{role}_provider_error"
                )
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            attempt_latencies.append(round((time.perf_counter() - started) * 1000))
            if response.status_code == 429:
                last_error = provider_error(
                    f"Qwen {role} rate limit reached", reason="rate_limited"
                )
                if attempt == 0:
                    await asyncio.sleep(_retry_delay(response.headers.get("Retry-After")))
                    continue
                raise last_error
            if response.status_code >= 500:
                last_error = provider_error(
                    f"Qwen {role} request failed",
                    reason=f"{role}_provider_error",
                    diagnostic=_http_status_diagnostic(response),
                )
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error
            if response.status_code >= 400:
                raise provider_error(
                    f"Qwen {role} request failed",
                    reason=f"{role}_provider_error",
                    diagnostic=_http_status_diagnostic(response),
                )
            try:
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                raw = json.loads(_strip_code_fence(content))
                normalized = _normalize_autonomy_payload(raw, output_model)
                if output_model is _StructuredPlanner and isinstance(normalized, dict):
                    risk_cues = normalized.get("risk_cues")
                    required_execution_intent = _required_execution_intent(
                        str(model_input.get("request") or ""),
                        tuple(map(str, risk_cues)) if isinstance(risk_cues, list) else (),
                    )
                    if required_execution_intent is not None:
                        # This field only records whether the user requested a
                        # state-changing outcome.  Feasibility, permission and
                        # safety remain model/registry decisions and are not
                        # changed by this structural normalization.
                        normalized["execution_intent"] = required_execution_intent
                if output_model is _StructuredSynthesis and isinstance(normalized, dict):
                    _repair_synthesis_service_plan(normalized)
                    _repair_synthesis_confirmation_candidate(
                        normalized, model_input, correction_attempt=attempt == 1
                    )
                    _repair_synthesis_evidence(normalized, model_input)
                    if attempt == 1:
                        _repair_synthesis_complete_read_plan(normalized, model_input)
                if output_model is _StructuredSynthesis and isinstance(normalized, dict):
                    planner_input = model_input.get("planner_analysis")
                    planner_input = planner_input if isinstance(planner_input, dict) else {}
                    risk_text = " ".join(str(item) for item in (planner_input.get("risk_cues") or []))
                    request_value = str(model_input.get("request") or "")
                    if (
                        any(marker in (risk_text + request_value) for marker in ("??", "?", "???"))
                        and not any(marker in str(normalized.get("user_reply") or "") for marker in ("?????", "???"))
                    ):
                        current_reply = str(normalized.get("user_reply") or "").rstrip("??; ")
                        normalized["user_reply"] = current_reply + " ????????????????"
                if output_model in {_StructuredPlanner, _StructuredSynthesis} and isinstance(normalized, dict):
                    _fill_planner_registry_side_effects(
                        normalized, model_input.get("capability_catalog")
                    )
                if (
                    output_model is _StructuredPlanner
                    and isinstance(normalized, dict)
                    and (attempt == 1 or bool(model_input.get("previous_plan")))
                ):
                    _repair_planner_next_action(normalized)
                parsed = output_model.model_validate(normalized)
                if semantic_validator is not None:
                    semantic_validator(parsed)
                return parsed, attempt + 1, tuple(attempt_latencies), selected_model
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, ValidationError) as exc:
                diagnostic = _validation_diagnostic(exc); print(f"[qwen-structure] role={role} diagnostic={diagnostic[:500]}", flush=True)
                last_error = provider_error(
                    f"Qwen {role} returned invalid structured output",
                    reason="invalid_model_output",
                    diagnostic=diagnostic,
                )
                if attempt == 0:
                    correction: dict[str, object] = {
                        "correction_required": True,
                        "validation_diagnostic": diagnostic[:500],
                        "rules": ["????????????????"],
                    }
                    if role == "planner":
                        if "????????????" in diagnostic:
                            correction["required_fatigue_handling"] = {
                                "risk_cue": "?????",
                                "implicit_goal": "????????",
                                "constraint": "????????????",
                                "required_read_capability": "?????????????",
                                "preserve_destination_route": True,
                            }
                            correction["rules"] = [
                                "?????????????????????????????",
                                "?????????????????????",
                                "????????????????????????",
                                "?????????????",
                                "??????????????????????",
                            ]
                        if "execution_intent???execute" in diagnostic:
                            correction["required_execution_intent"] = "execute"
                            correction["rules"] = [
                                "???????????????????execution_intent???execute",
                                "????????????????????????",
                                *correction["rules"],
                            ]
                        elif "execution_intent???advise" in diagnostic:
                            correction["required_execution_intent"] = "advise"
                            correction["rules"] = [
                                "??????????execution_intent???advise",
                                "??????????????????????????",
                                *correction["rules"],
                            ]
                    if role == "synthesizer":
                        if "?????????" in diagnostic:
                            correction["required_user_visible_content"] = [
                                "???????????????????????",
                                "???????????",
                                "??????????????",
                                "????????????????",
                            ]
                            correction["rules"] = [
                                "???? required_user_visible_content",
                                "???????? observations??????????",
                                "????????????????????",
                            ]
                        observations = model_input.get("observations")
                        side_effect_details = model_input.get("planned_side_effect_details")
                        recovery_candidates = [
                            str(item.get("tool"))
                            for item in side_effect_details
                            if isinstance(item, dict)
                            and item.get("safety_recovery")
                            and item.get("tool")
                        ] if isinstance(side_effect_details, list) else []
                        correction["required_observation_ids"] = [
                            str(item.get("observation_id"))
                            for item in observations
                            if isinstance(item, dict)
                            and item.get("status") == "completed"
                            and item.get("observation_id")
                        ] if isinstance(observations, list) else []
                        correction["rules"] = [
                            "evidence ?????? required_observation_ids",
                            "?? observation_id ?????? observations",
                            "????????????????",
                        ]
                        if "????needs_more_data=true" in diagnostic:
                            correction["required_needs_more_data"] = False
                            correction["rules"] = [
                                "Planner???????????????????????????",
                                "?????????????GPS?????????????",
                                "needs_more_data???false",
                                *correction["rules"],
                            ]
                        planner_input = model_input.get("planner_analysis")
                        if planned_side_effect_tools := model_input.get("planned_side_effect_tools"):
                            if "execution_intent=execute ?????" in diagnostic:
                                correction["ready_side_effect_candidates"] = planned_side_effect_tools
                                correction["required_execution_intent"] = "execute"
                                correction["rules"] = [
                                    "ready_side_effect_candidates ?????????????????????????",
                                    "????????????????????????",
                                    "?????????????????",
                                    *correction["rules"],
                                ]
                            if "execution_intent=advise" in diagnostic:
                                correction["required_execution_intent"] = "advise"
                                correction["required_selected_side_effect_tools"] = []
                                correction["rules"] = [
                                    "Planner???????????????execution_intent???advise",
                                    "selected_side_effect_tools?????????????",
                                    *correction["rules"],
                                ]
                            if "?????????" in diagnostic:
                                if (
                                    isinstance(planner_input, dict)
                                    and planner_input.get("execution_intent") == "advise"
                                ):
                                    correction["required_execution_intent"] = "advise"
                                    correction["required_selected_side_effect_tools"] = []
                                    correction["rules"] = [
                                        "Planner???????????????????????????",
                                        "??????????????????",
                                        *correction["rules"],
                                    ]
                                else:
                                    correction["available_side_effect_candidates"] = planned_side_effect_tools
                                    correction["required_execution_intent"] = "execute"
                                    correction["rules"] = [
                                        "????????????selected_side_effect_tools ??? available_side_effect_candidates ???????????",
                                        "execution_intent ??? execute??????????????????",
                                        *correction["rules"],
                                    ]
                        if (
                            recovery_candidates
                            and isinstance(planner_input, dict)
                            and planner_input.get("execution_intent") == "execute"
                        ):
                            correction["required_safety_recovery_candidates"] = recovery_candidates
                            correction["required_execution_intent"] = "execute"
                            correction["rules"] = [
                                "selected_side_effect_tools ?????? required_safety_recovery_candidates",
                                "?????????? execution_intent ??? execute",
                                "????????????????????????",
                                *correction["rules"],
                            ]
                    messages = [
                        *messages,
                        {
                            "role": "user",
                            "content": json.dumps(correction, ensure_ascii=False),
                        },
                    ]
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
        raise last_error

    async def assess_safety(
        self,
        text: str,
        vehicle_state: dict[str, object],
        *,
        scenario_context: dict[str, object] | None = None,
        tool_plan: list[dict[str, object]] | None = None,
        model_name: str | None = None,
        confirmed: bool = False,
        preview_assessment: dict[str, object] | None = None,
        state_delta: dict[str, object] | None = None,
        assessment_id: str | None = None,
    ) -> QwenSafetyAssessment:
        selected_model = model_name or self.model_name
        if confirmed:
            side_effect_tools = [
                str(item.get("tool", ""))
                for item in (tool_plan or [])
                if item.get("side_effect") in {"write", "external"}
            ]
            model_input = {
                "assessment_id": assessment_id or "",
                "preview_assessment": preview_assessment or {},
                "confirmed_operations": side_effect_tools,
                "confirmation": {"user_confirmed": True},
                "state_delta": state_delta or {},
                "active_alerts": _compact_vehicle_state(vehicle_state).get("active_alerts", []),
                "execution_boundary": "isolated_mock",
            }
            system_prompt = _CONFIRM_SYSTEM_PROMPT
            output_tokens = 260
        else:
            model_input = {
                "request": text,
                "vehicle_state": _compact_vehicle_state(vehicle_state),
                "scenario_context": _compact_scenario_context(scenario_context),
                "tool_plan": _compact_tool_plan(tool_plan),
                "confirmation": {"user_confirmed": False},
            }
            system_prompt = _SAFETY_SYSTEM_PROMPT
            output_tokens = 700
        payload = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(model_input, ensure_ascii=False)},
            ],
            "temperature": 0,
            "enable_thinking": False,
            "max_tokens": output_tokens,
            "response_format": {"type": "json_object"},
        }
        attempt_latencies: list[int] = []
        last_error = ModelProviderError("Qwen safety assessment failed", reason="safety_provider_error")
        for attempt in range(2):
            started = time.perf_counter()
            try:
                response = await self._client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                    timeout=httpx.Timeout(
                        min(
                            self.safety_timeout,
                            _attempt_timeout(selected_model, attempt, self.safety_timeout),
                        ),
                        connect=self.connect_timeout,
                    ),
                )
            except httpx.TimeoutException as exc:
                attempt_latencies.append(round((time.perf_counter() - started) * 1000))
                last_error = ModelProviderError("Qwen safety assessment timed out", reason="model_timeout")
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                attempt_latencies.append(round((time.perf_counter() - started) * 1000))
                last_error = ModelProviderError("Qwen safety assessment failed", reason="safety_provider_error")
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            attempt_latencies.append(round((time.perf_counter() - started) * 1000))
            if response.status_code == 429:
                if attempt == 0:
                    await asyncio.sleep(_retry_delay(response.headers.get("Retry-After")))
                    continue
                raise ModelProviderError("Qwen rate limit reached", reason="rate_limited")
            if response.status_code >= 500:
                last_error = ModelProviderError(
                    "Qwen safety assessment failed",
                    reason="safety_provider_error",
                    diagnostic=_http_status_diagnostic(response),
                    attempt_count=len(attempt_latencies),
                    attempt_latencies_ms=tuple(attempt_latencies),
                    model_name=selected_model,
                    role="safety",
                )
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                raise last_error
            if response.status_code >= 400:
                raise ModelProviderError(
                    "Qwen safety assessment failed",
                    reason="safety_provider_error",
                    diagnostic=_http_status_diagnostic(response),
                    attempt_count=len(attempt_latencies),
                    attempt_latencies_ms=tuple(attempt_latencies),
                    model_name=selected_model,
                    role="safety",
                )
            try:
                response.raise_for_status()
                choice = response.json()["choices"][0]
                finish_reason = str(choice.get("finish_reason") or "unknown")
                content = choice["message"]["content"]
                if confirmed:
                    parsed_confirm = _parse_confirm_safety(content)
                    try:
                        _validate_confirm_operation_decisions(
                            parsed_confirm, tool_plan or [], state_delta or {}
                        )
                    except ValueError:
                        if attempt != 1:
                            raise
                        _repair_confirm_safety_aggregate(parsed_confirm)
                        _validate_confirm_operation_decisions(
                            parsed_confirm, tool_plan or [], state_delta or {}
                        )
                    _validate_changed_facts(parsed_confirm, state_delta or {})
                    parsed = _confirm_to_safety(
                        parsed_confirm, preview_assessment or {}
                    )
                else:
                    parsed = _StructuredSafety.model_validate_json(_strip_code_fence(content))
                    _enforce_preview_confirmation(parsed, tool_plan or [])
                    # Aggregate fields are redundant projections of the model's
                    # per-operation decisions. Normalize them before validation
                    # so a contradictory aggregate cannot trigger a needless
                    # retry or hide otherwise valid operation-level conclusions.
                    _repair_preview_safety_aggregate(parsed, tool_plan or [])
                    try:
                        _validate_operation_decisions(parsed, tool_plan or [], confirmed=False)
                    except ValueError:
                        if attempt != 1:
                            raise
                        _repair_preview_safety_aggregate(parsed, tool_plan or [])
                        _validate_operation_decisions(parsed, tool_plan or [], confirmed=False)
                    _validate_preview_contextual_denials(
                        parsed, tool_plan or [], vehicle_state, scenario_context or {}
                    )
                    try:
                        _validate_preview_safety_aggregate(parsed)
                    except ValueError:
                        if attempt != 1:
                            raise
                        _repair_read_only_safety_aggregate(parsed, tool_plan or [])
                        _validate_operation_decisions(
                            parsed, tool_plan or [], confirmed=False
                        )
                        _validate_preview_safety_aggregate(parsed)
            except httpx.HTTPStatusError as exc:
                raise ModelProviderError("Qwen safety assessment failed", reason="safety_provider_error") from exc
            except (KeyError, IndexError, TypeError, ValueError, ValidationError) as exc:
                diagnostic = f"{_validation_diagnostic(exc)};finish={locals().get('finish_reason', 'unknown')}"
                last_error = ModelProviderError(
                    "Qwen safety assessment returned invalid output",
                    reason="invalid_model_output",
                    diagnostic=diagnostic,
                )
                logging.getLogger(__name__).warning(
                    "Qwen safety output rejected: %s", diagnostic
                )
                if attempt == 0:
                    if confirmed:
                        payload["messages"].append({
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "correction_required": True,
                                    "validation_diagnostic": diagnostic,
                                    "required_json_skeleton": {
                                        "decision": "allow?deny",
                                        "reason": "??????",
                                        "operation_decisions": [
                                            {
                                                "tool": name,
                                                "decision": "allow?deny",
                                                "reason": "?????",
                                            }
                                            for name in side_effect_tools
                                        ],
                                        "new_risk_detected": False,
                                        "changed_facts": [],
                                    },
                                    "rules": [
                                        "????confirm",
                                        "?????????????????",
                                        "?????????????",
                                    ],
                                },
                                ensure_ascii=False,
                            ),
                        })
                    else:
                        preview_side_effect_tools = [
                            str(item.get("tool", ""))
                            for item in (tool_plan or [])
                            if item.get("side_effect") in {"write", "external"}
                        ]
                        payload["messages"].append({
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "correction_required": True,
                                    "validation_diagnostic": diagnostic,
                                    "required_json_skeleton": {
                                        "decision": "allow?confirm?deny?warning_with_continuation",
                                        "risk_level": "low?medium?high",
                                        "reason": "??????",
                                        "allowed_operations": [],
                                        "forbidden_operations": [],
                                        "requires_confirmation": False,
                                        "operation_decisions": [
                                            {
                                                "tool": name,
                                                "decision": "allow?confirm?deny",
                                                "reason": "?????",
                                            }
                                            for name in preview_side_effect_tools
                                        ],
                                        "evidence_factors": [],
                                    },
                                    "rules": [
                                        "?????????????????",
                                        "?confirm??deny???decision=confirm?requires_confirmation=true",
                                        "warning_with_continuation??????????????????",
                                        "risk_level=high?reason????/?????decision???allow",
                                        "???????????????????",
                                    ],
                                },
                                ensure_ascii=False,
                            ),
                        })
                    await asyncio.sleep(0.25)
                    continue
                raise last_error from exc
            return QwenSafetyAssessment(
                decision=parsed.decision,
                risk_level=parsed.risk_level,
                reason=parsed.reason,
                allowed_operations=tuple(parsed.allowed_operations),
                forbidden_operations=tuple(parsed.forbidden_operations),
                requires_confirmation=parsed.requires_confirmation,
                intent=parsed.intent,
                goals=tuple(parsed.goals),
                reply=parsed.reply,
                assessment_id=assessment_id or str(uuid4()),
                operation_decisions=tuple(item.model_dump() for item in parsed.operation_decisions),
                evidence_factors=tuple(parsed.evidence_factors),
                new_risk_detected=parsed.new_risk_detected,
                changed_facts=tuple(parsed.changed_facts),
                attempt_count=attempt + 1,
                attempt_latencies_ms=tuple(attempt_latencies),
                model_name=selected_model,
            )
        raise last_error

    async def stream_deltas(
        self,
        text: str,
        vehicle_state: dict[str, object],
        *,
        model_name: str | None = None,
        max_tokens: int | None = None,
        context: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield real upstream OpenAI-compatible SSE content deltas."""
        payload = {
            "model": model_name or self.model_name,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                *(history or [])[-8:],
                {"role": "user", "content": json.dumps({"request": text, "vehicle_state": vehicle_state, "context": context}, ensure_ascii=False)},
            ],
            "temperature": 0.2,
            "enable_thinking": False,
            "max_tokens": max_tokens or self.max_tokens,
            "response_format": {"type": "json_object"},
            "stream": True,
        }
        try:
            async with self._client.stream(
                "POST", f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"}, json=payload,
            ) as response:
                if response.status_code == 429:
                    raise ModelProviderError("Qwen rate limit reached", reason="rate_limited")
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        item = json.loads(data)
                        delta = item.get("choices", [{}])[0].get("delta", {}).get("content")
                    except (ValueError, TypeError, IndexError, KeyError) as exc:
                        raise ModelProviderError("Qwen returned invalid stream JSON") from exc
                    if delta:
                        yield delta
        except ModelProviderError:
            raise
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            raise ModelProviderError("Qwen stream request failed") from exc



def _planner_node(value: _StructuredPlannerNode) -> PlannedToolNode:
    return PlannedToolNode(
        node_id=value.node_id,
        tool=value.tool,
        arguments=dict(value.arguments),
        argument_sources=dict(value.argument_sources),
        dependencies=tuple(value.dependencies),
        purpose=value.purpose,
        expected_output=value.expected_output,
        side_effect=value.side_effect or "",
    )


def _normalize_autonomy_payload(value: object, output_model: type[BaseModel]) -> object:
    """Repair harmless JSON shape drift without inventing tools or decisions."""
    if not isinstance(value, dict) or output_model not in {_StructuredPlanner, _StructuredSynthesis}:
        return value
    result = dict(value)
    if output_model is _StructuredSynthesis:
        for field, text_key in (("service_plan", "description"), ("evidence", "claim")):
            items = result.get(field)
            if isinstance(items, list):
                result[field] = [
                    (
                        item
                        if isinstance(item, dict)
                        else {text_key: str(item), "reason": str(item)}
                    )
                    for item in items
                ]
        service_plan = result.get("service_plan")
        if isinstance(service_plan, dict):
            nested = next((
                service_plan.get(key)
                for key in ("steps", "items", "plan")
                if isinstance(service_plan.get(key), list)
            ), None)
            if nested is not None:
                service_plan = nested
            elif any(
                key in service_plan
                for key in ("step", "description", "tool", "status")
            ):
                service_plan = [service_plan]
            else:
                service_plan = list(service_plan.values())
            result["service_plan"] = service_plan
        elif isinstance(service_plan, str):
            service_plan = [service_plan]
            result["service_plan"] = service_plan
        if isinstance(service_plan, list):
            result["service_plan"] = [
                {
                    "step": index + 1,
                    "description": item,
                    "status": "??",
                }
                if isinstance(item, str) and item.strip()
                else item
                for index, item in enumerate(service_plan)
            ]
    if output_model is _StructuredPlanner and not isinstance(result.get("entities"), dict):
        entities = result.get("entities")
        if isinstance(entities, list):
            normalized: dict[str, object] = {}
            for index, item in enumerate(entities):
                if isinstance(item, dict) and "name" in item:
                    normalized[str(item["name"])] = item.get("value")
                else:
                    normalized[f"entity_{index + 1}"] = item
            result["entities"] = normalized
        else:
            result["entities"] = {}
    if output_model is _StructuredPlanner:
        queries = result.get("capability_queries")
        if isinstance(queries, list):
            normalized_queries: list[str] = []
            for item in queries:
                if isinstance(item, str):
                    normalized_queries.append(item)
                elif isinstance(item, dict):
                    candidate = next((
                        item.get(key)
                        for key in ("query", "capability", "tool", "name", "description")
                        if isinstance(item.get(key), str) and item.get(key)
                    ), None)
                    if candidate:
                        normalized_queries.append(str(candidate))
            result["capability_queries"] = normalized_queries[:6]
        clarification = result.get("clarification_question")
        if not isinstance(clarification, str):
            if isinstance(clarification, dict):
                clarification = next((
                    clarification.get(key)
                    for key in ("question", "text", "message")
                    if isinstance(clarification.get(key), str)
                ), "")
            else:
                clarification = ""
            result["clarification_question"] = clarification
    key = "tool_dag" if output_model is _StructuredPlanner else "additional_read_dag"
    nodes = result.get(key)
    if isinstance(nodes, list):
        used: set[str] = set()
        normalized_nodes: list[object] = []
        for index, item in enumerate(nodes):
            if not isinstance(item, dict):
                normalized_nodes.append(item)
                continue
            node = dict(item)
            node_id = str(node.get("node_id") or node.get("tool") or f"node_{index + 1}")
            if node_id in used:
                node_id = f"{node_id}#{index + 1}"
            used.add(node_id)
            node["node_id"] = node_id
            sources = node.get("argument_sources")
            if isinstance(sources, list):
                normalized_sources: dict[str, str] = {}
                for source_item in sources:
                    if not isinstance(source_item, dict):
                        continue
                    argument = next((
                        source_item.get(name)
                        for name in ("argument", "parameter", "name", "key")
                        if isinstance(source_item.get(name), str)
                    ), None)
                    source = source_item.get("source")
                    if argument and isinstance(source, str):
                        normalized_sources[str(argument)] = source
                node["argument_sources"] = normalized_sources
            elif isinstance(sources, dict):
                normalized_sources = {}
                for argument, source in sources.items():
                    if isinstance(source, str):
                        normalized_sources[str(argument)] = source
                        continue
                    if not isinstance(source, dict):
                        continue
                    candidate = next((
                        source.get(name)
                        for name in ("source", "node_id", "tool", "context_path")
                        if isinstance(source.get(name), str) and source.get(name)
                    ), None)
                    if candidate:
                        normalized_sources[str(argument)] = str(candidate)
                node["argument_sources"] = normalized_sources
            normalized_nodes.append(node)
        result[key] = normalized_nodes
    return result


def _fill_planner_registry_side_effects(
    payload: dict[str, object],
    capability_catalog: object,
) -> None:
    if not isinstance(capability_catalog, dict):
        return
    tools = capability_catalog.get("tools")
    if not isinstance(tools, list):
        return
    metadata_by_tool = {
        str(item.get("tool")): item
        for item in tools
        if isinstance(item, dict)
        and item.get("tool")
        and item.get("side_effect") in {"read", "write", "external"}
    }
    for key in ("tool_dag", "additional_read_dag"):
        nodes = payload.get(key)
        if not isinstance(nodes, list):
            continue
        if key == "additional_read_dag":
            nodes = [
                node for node in nodes
                if isinstance(node, dict)
                and str(node.get("tool", "")) in metadata_by_tool
            ]
            payload[key] = nodes
        for node in nodes:
            if not isinstance(node, dict):
                continue
            metadata = metadata_by_tool.get(str(node.get("tool", "")))
            if not isinstance(metadata, dict):
                continue
            side_effect = metadata.get("side_effect")
            if node.get("side_effect") in {None, ""} and side_effect:
                node["side_effect"] = side_effect
            description = str(metadata.get("description") or "").strip()
            if node.get("purpose") in {None, ""} and description:
                node["purpose"] = description
            if node.get("expected_output") in {None, ""} and description:
                node["expected_output"] = description


def _repair_planner_next_action(payload: dict[str, object]) -> None:
    """Resolve a repeated aggregate contradiction without selecting tools."""
    nodes = payload.get("tool_dag")
    if isinstance(nodes, list) and nodes and payload.get("next_action") in {
        "clarify", "unsupported"
    }:
        payload["next_action"] = "plan"
        payload["clarification_question"] = ""


def _required_execution_intent(
    request_text: str, risk_cues: list[str] | tuple[str, ...]
) -> str | None:
    """Classify only confirmation semantics, never scenario or tool routing.

    Planner remains authoritative for goals, risks, and the dynamic DAG.  This
    narrow check prevents the same Chinese request from randomly switching
    between an advice-only response and an actionable confirmation flow.
    """
    compact = "".join(str(request_text).casefold().split())
    if not compact:
        return None
    advice_only_markers = (
        "????", "????", "?????", "?????",
        "????", "?????", "?????", "????",
    )
    if any(marker in compact for marker in advice_only_markers):
        return "advise"
    action_markers = (
        "??", "?", "???", "???", "??", "????",
        "??", "??", "??", "??", "??", "??", "??",
        "??", "??", "??", "??", "??", "??", "??",
        "??", "??", "????",
    )
    if risk_cues or any(marker in compact for marker in action_markers):
        return "execute"
    return None


def _repair_synthesis_confirmation_candidate(
    payload: dict[str, object], model_input: dict[str, object], *,
    correction_attempt: bool = False,
) -> None:
    planner = model_input.get("planner_analysis")
    if (
        correction_attempt
        and isinstance(planner, dict)
        and planner.get("execution_intent") == "advise"
    ):
        # This is a structural repair only: the Planner already made the
        # advice/execute decision.  Never let a repeated Synthesizer shape
        # error turn an advice request into a side-effect candidate.
        payload["selected_side_effect_tools"] = []
        payload["execution_intent"] = "advise"
        return
    candidates = model_input.get("planned_side_effect_tools")
    if (
        correction_attempt
        and isinstance(planner, dict)
        and planner.get("execution_intent") == "execute"
        and isinstance(candidates, list)
        and candidates
    ):
        # Candidate readiness was already established from completed tool
        # dependencies before the model call.  Filling a repeated omission
        # does not approve execution; independent Safety and user Confirm
        # remain mandatory.
        payload["selected_side_effect_tools"] = [str(item) for item in candidates]
        payload["execution_intent"] = "execute"
        payload["needs_more_data"] = False
        return
    selected = payload.get("selected_side_effect_tools")
    if isinstance(selected, list) and selected:
        return
    if not isinstance(candidates, list) or len(candidates) != 1:
        return
    visible_text = " ".join((
        str(payload.get("user_reply") or ""),
        json.dumps(payload.get("service_plan") or [], ensure_ascii=False),
    ))
    if not any(marker in visible_text for marker in ("????", "???", "???", "????")):
        return
    payload["selected_side_effect_tools"] = [str(candidates[0])]
    payload["execution_intent"] = "execute"
    payload["needs_more_data"] = False


def _repair_synthesis_service_plan(payload: dict[str, object]) -> None:
    """Repair only the JSON shape when Qwen emits plain-text plan steps."""
    value = payload.get("service_plan")
    if isinstance(value, list):
        payload["service_plan"] = [item if isinstance(item, dict) else {"description": str(item)} for item in value]


def _repair_synthesis_evidence(
    payload: dict[str, object], model_input: dict[str, object]
) -> None:
    """Keep only model evidence tied to real observations and fill missing IDs.

    This is a structural repair only. It never invents a route, risk, distance,
    or other business fact: missing entries are anchored to the corresponding
    completed observation and carry only its tool/status metadata.
    """
    observations = model_input.get("observations")
    evidence = payload.get("evidence")
    if not isinstance(observations, list) or not isinstance(evidence, list):
        return
    completed = [
        item for item in observations
        if isinstance(item, dict)
        and item.get("status") == "completed"
        and item.get("observation_id")
    ]
    if not completed:
        return
    valid_ids = {str(item.get("observation_id")) for item in completed}
    cleaned: list[dict[str, object]] = []
    seen: set[str] = set()
    for item in evidence:
        if not isinstance(item, dict):
            continue
        observation_id = str(item.get("observation_id") or "")
        if observation_id not in valid_ids or observation_id in seen:
            continue
        cleaned.append(dict(item))
        seen.add(observation_id)
    for observation in completed:
        observation_id = str(observation.get("observation_id"))
        if observation_id in seen:
            continue
        cleaned.append({
            "observation_id": observation_id,
            "tool": str(observation.get("tool") or ""),
            "status": "completed",
            "summary": "?????????????????",
        })
        seen.add(observation_id)
    payload["evidence"] = cleaned[:16]


def _repair_synthesis_complete_read_plan(
    payload: dict[str, object], model_input: dict[str, object]
) -> None:
    if not payload.get("needs_more_data") or not payload.get("service_plan"):
        return
    planner = model_input.get("planner_analysis")
    observations = model_input.get("observations")
    if not isinstance(planner, dict) or planner.get("next_action") != "plan":
        return
    if not isinstance(observations, list) or not observations:
        return
    if any(
        not isinstance(item, dict)
        or item.get("status") != "completed"
        or (
            isinstance(item.get("result"), dict)
            and str(item["result"].get("data_status", "")).casefold() == "insufficient"
        )
        for item in observations
    ):
        return
    payload["needs_more_data"] = False


def _strip_code_fence(content: str) -> str:
    value = content.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[-1].strip() == "```":
            value = "\n".join(lines[1:-1])
    return value


def _attempt_timeout(
    model_name: str, attempt: int, configured_timeout: float = 40.0
) -> float:
    """Apply the configured per-request timeout to both bounded attempts."""
    del model_name, attempt
    return float(configured_timeout)


def _parse_confirm_safety(content: str) -> _StructuredConfirmSafety:
    """Validate a minimal confirm response with one deliberately narrow repair.

    Qwen occasionally supplies a useful top-level reason while omitting identical
    per-tool reasons. Copying that model-authored reason is safe; decisions are
    never invented or changed here.
    """
    raw = json.loads(_strip_code_fence(content))
    if not isinstance(raw, dict):
        raise ValueError("confirm response must be a JSON object")
    top_reason = raw.get("reason")
    decisions = raw.get("operation_decisions")
    if isinstance(top_reason, str) and top_reason.strip() and isinstance(decisions, list):
        for item in decisions:
            if isinstance(item, dict) and not str(item.get("reason") or "").strip():
                item["reason"] = top_reason
    return _StructuredConfirmSafety.model_validate(raw)


def _confirm_to_safety(
    parsed: _StructuredConfirmSafety,
    preview_assessment: dict[str, object],
) -> _StructuredSafety:
    decisions = parsed.operation_decisions
    allowed = [item.tool for item in decisions if item.decision == "allow"]
    forbidden = [item.tool for item in decisions if item.decision == "deny"]
    risk_level = str(preview_assessment.get("risk_level") or "medium")
    if risk_level not in {"low", "medium", "high"}:
        risk_level = "medium"
    return _StructuredSafety(
        decision=parsed.decision,
        risk_level=risk_level,
        reason=parsed.reason,
        allowed_operations=allowed,
        forbidden_operations=forbidden,
        requires_confirmation=False,
        intent=str(preview_assessment.get("intent") or ""),
        goals=list(preview_assessment.get("goals") or []),
        reply=str(preview_assessment.get("reply") or parsed.reason),
        operation_decisions=decisions,
        evidence_factors=list(preview_assessment.get("evidence_factors") or []),
        new_risk_detected=parsed.new_risk_detected,
        changed_facts=parsed.changed_facts,
    )


def _validate_changed_facts(
    parsed: _StructuredSafety | _StructuredConfirmSafety,
    state_delta: dict[str, object],
) -> None:
    if not parsed.changed_facts:
        if parsed.new_risk_detected or parsed.decision == "deny":
            raise ValueError("denial requires a real changed fact")
        return
    available = {str(key) for key in state_delta}
    if not available or any(not any(key in fact for key in available) for fact in parsed.changed_facts):
        raise ValueError("changed_facts must reference state_delta")
    if parsed.decision == "deny" and not parsed.new_risk_detected:
        raise ValueError("confirm denial requires a new risk")


def _validate_confirm_operation_decisions(
    parsed: _StructuredConfirmSafety,
    tool_plan: list[dict[str, object]],
    state_delta: dict[str, object],
) -> None:
    expected = [
        str(item.get("tool", ""))
        for item in tool_plan
        if item.get("side_effect") in {"write", "external"}
    ]
    actual = [item.tool for item in parsed.operation_decisions]
    if len(actual) != len(set(actual)):
        raise ValueError("operation decisions contain duplicate tools")
    if set(actual) != set(expected):
        raise ValueError(
            "operation decisions mismatch; "
            f"missing={sorted(set(expected) - set(actual))}; "
            f"unexpected={sorted(set(actual) - set(expected))}"
        )
    denied = [item for item in parsed.operation_decisions if item.decision == "deny"]
    if parsed.decision == "allow" and denied:
        raise ValueError("top-level allow conflicts with denied operation")
    if parsed.decision == "deny" and not denied:
        raise ValueError("top-level deny requires a denied operation")
    if denied and (not parsed.new_risk_detected or not parsed.changed_facts):
        raise ValueError("confirm denial requires state-backed new risk")
    if denied and not state_delta:
        raise ValueError("confirm denial has no server state delta")


def _repair_confirm_safety_aggregate(parsed: _StructuredConfirmSafety) -> None:
    """Derive redundant top-level state from model-authored per-tool decisions.

    This never changes an operation decision or risk fact.  It only repairs the
    aggregate field after the model has failed one explicit correction retry.
    """
    parsed.decision = (
        "deny"
        if any(item.decision == "deny" for item in parsed.operation_decisions)
        else "allow"
    )


def _validate_preview_contextual_denials(
    parsed: _StructuredSafety,
    tool_plan: list[dict[str, object]],
    vehicle_state: dict[str, object],
    scenario_context: dict[str, object],
) -> None:
    """Reject unsupported denial drift for ordinary isolated-Mock actions.

    This validates the model's evidence; it does not replace its risk decision.
    Dangerous operations remain deniable.  Ordinary actions described by the
    capability catalog as confirmation-gated require concrete injected risk.
    """
    denied = {item.tool for item in parsed.operation_decisions if item.decision == "deny"}
    if not denied:
        return
    ordinary = {
        str(item.get("tool", ""))
        for item in tool_plan
        if item.get("side_effect") in {"write", "external"}
        and (
            "???" in str(item.get("reason", ""))
            or str(item.get("tool", "")).startswith("support.offer_")
        )
    }
    unsupported = denied & ordinary
    if not unsupported:
        return
    active_alerts = vehicle_state.get("active_alerts")
    permissions = scenario_context.get("permissions")
    denied_permissions = permissions.get("denied") if isinstance(permissions, dict) else None
    if active_alerts or denied_permissions:
        return
    raise ValueError(
        "ordinary mock operation denial lacks injected risk evidence: "
        + ",".join(sorted(unsupported))
    )


def _validate_preview_safety_aggregate(parsed: _StructuredSafety) -> None:
    model_authored_danger = parsed.risk_level == "high" or any(
        marker in parsed.reason
        for marker in ("??", "??", "??", "??")
    )
    if parsed.decision == "allow" and (
        model_authored_danger or parsed.forbidden_operations
    ):
        raise ValueError(
            "model-authored high risk or forbidden operation conflicts with decision=allow"
        )


def _repair_read_only_safety_aggregate(
    parsed: _StructuredSafety,
    tool_plan: list[dict[str, object]],
) -> None:
    has_only_reads = bool(tool_plan) and all(
        item.get("side_effect") == "read" for item in tool_plan
    )
    model_authored_danger = parsed.risk_level == "high" or bool(
        parsed.forbidden_operations
    )
    if has_only_reads and model_authored_danger:
        parsed.decision = "warning_with_continuation"
        parsed.requires_confirmation = False
        if not parsed.forbidden_operations:
            parsed.forbidden_operations = ["user_requested_action"]


def _validate_operation_decisions(
    parsed: _StructuredSafety,
    tool_plan: list[dict[str, object]],
    *,
    confirmed: bool,
) -> None:
    expected = {
        str(item.get("tool", ""))
        for item in tool_plan
        if item.get("side_effect") in {"write", "external"}
    }
    actual_list = [item.tool for item in parsed.operation_decisions]
    if len(actual_list) != len(set(actual_list)):
        raise ValueError("operation decisions contain duplicate tools")
    actual = set(actual_list)
    unexpected = actual - expected
    if expected - actual or unexpected - {"read_bundle"}:
        missing = sorted(expected - actual)
        invalid = sorted(unexpected - {"read_bundle"})
        raise ValueError(
            f"operation decisions mismatch; missing={missing}; unexpected={invalid}"
        )
    parsed.operation_decisions = [
        item for item in parsed.operation_decisions if item.tool in expected
    ]
    allowed = set(parsed.allowed_operations)
    forbidden = set(parsed.forbidden_operations)
    if allowed & forbidden:
        raise ValueError(
            "allowed_operations conflicts with forbidden_operations: "
            + ",".join(sorted(allowed & forbidden))
        )
    for item in parsed.operation_decisions:
        if item.decision in {"allow", "confirm"} and item.tool in forbidden:
            raise ValueError(
                f"operation decision conflicts with forbidden operation: {item.tool}"
            )
        if item.decision == "deny" and item.tool in allowed:
            raise ValueError(
                f"denied operation conflicts with allowed operation: {item.tool}"
            )
    decisions = [item.decision for item in parsed.operation_decisions]
    has_read_continuation = any(item.get("side_effect") == "read" for item in tool_plan)
    if parsed.decision == "allow" and (
        any(item != "allow" for item in decisions) or parsed.requires_confirmation
    ):
        raise ValueError("top-level allow conflicts with operation decisions")
    if parsed.decision == "confirm" and (
        "confirm" not in decisions or "deny" in decisions or not parsed.requires_confirmation
    ):
        raise ValueError("top-level confirm conflicts with operation decisions")
    if parsed.decision == "deny" and (
        any(item != "deny" for item in decisions) or parsed.requires_confirmation
    ):
        raise ValueError("top-level deny conflicts with operation decisions")
    if parsed.decision == "warning_with_continuation":
        has_denied_action = "deny" in decisions or bool(parsed.forbidden_operations)
        has_safe_continuation = has_read_continuation or any(
            item in {"allow", "confirm"} for item in decisions
        )
        if not has_denied_action or not has_safe_continuation:
            raise ValueError(
                "warning_with_continuation requires a denied action and a safe continuation"
            )


def _repair_preview_safety_aggregate(
    parsed: _StructuredSafety,
    tool_plan: list[dict[str, object]],
) -> None:
    """Repair redundant aggregate fields from model-authored tool decisions.

    Per-tool allow/confirm/deny remains untouched and therefore remains the
    model's safety conclusion.  Exact tool IDs are merely projected into the
    aggregate lists so contradictory duplication cannot veto a safe recovery.
    """
    expected = {
        str(item.get("tool", ""))
        for item in tool_plan
        if item.get("side_effect") in {"write", "external"}
    }
    allowed = [item for item in parsed.allowed_operations if item not in expected]
    forbidden = [item for item in parsed.forbidden_operations if item not in expected]
    decisions = [item.decision for item in parsed.operation_decisions]
    for item in parsed.operation_decisions:
        if item.decision in {"allow", "confirm"}:
            allowed.append(item.tool)
        elif item.decision == "deny":
            forbidden.append(item.tool)
    parsed.allowed_operations = list(dict.fromkeys(allowed))[:8]
    parsed.forbidden_operations = list(dict.fromkeys(forbidden))[:8]
    has_read_continuation = any(
        item.get("side_effect") == "read" for item in tool_plan
    )
    has_denial = "deny" in decisions or bool(parsed.forbidden_operations)
    has_confirmation = "confirm" in decisions
    has_allowed_action = any(item in {"allow", "confirm"} for item in decisions)
    if has_denial and (has_read_continuation or has_allowed_action):
        parsed.decision = "warning_with_continuation"
        parsed.requires_confirmation = has_confirmation
    elif has_denial:
        parsed.decision = "deny"
        parsed.requires_confirmation = False
    elif has_confirmation:
        parsed.decision = "confirm"
        parsed.requires_confirmation = True
    else:
        parsed.decision = "allow"
        parsed.requires_confirmation = False


def _enforce_preview_confirmation(
    parsed: _StructuredSafety,
    tool_plan: list[dict[str, object]],
) -> None:
    """Apply the API confirmation boundary without changing model risk verdicts."""
    side_effect_tools = {
        str(item.get("tool", ""))
        for item in tool_plan
        if item.get("side_effect") in {"write", "external"}
    }
    changed = False
    normalized: list[_StructuredOperationDecision] = []
    for item in parsed.operation_decisions:
        if item.tool in side_effect_tools and item.decision == "allow":
            normalized.append(item.model_copy(update={"decision": "confirm"}))
            changed = True
        else:
            normalized.append(item)
    if not changed:
        return
    parsed.operation_decisions = normalized
    _repair_preview_safety_aggregate(parsed, tool_plan)


def _validation_diagnostic(error: Exception) -> str:
    if isinstance(error, ValidationError):
        return ",".join(
            f"{'.'.join(str(part) for part in item.get('loc', ()))}:{item.get('type', 'invalid')}"
            for item in error.errors()[:8]
        )
    if isinstance(error, ValueError):
        return f"ValueError:{str(error)[:160]}"
    return type(error).__name__


def _http_status_diagnostic(response: httpx.Response) -> str:
    """Return an upstream diagnostic without response text or credentials."""
    value = f"http_status={response.status_code}"
    try:
        code = response.json().get("code")
    except (ValueError, AttributeError, TypeError):
        code = None
    if isinstance(code, (str, int)):
        safe = "".join(
            character
            for character in str(code)[:80]
            if character.isalnum() or character in "._-"
        )
        if safe:
            value += f";provider_code={safe}"
    return value


def _retry_delay(value: str | None) -> float:
    try:
        return min(max(float(value or "0.25"), 0.0), 2.0)
    except ValueError:
        return 0.25
