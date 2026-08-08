from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


RiskLevel = Literal["low", "medium", "high", "critical"]
StreamEventType = Literal[
    "phase",
    "safety",
    "delta",
    "fallback",
    "final",
    "error",
    "assistant_message",
    "safety_model_started",
    "vehicle_check_started",
    "tool_started",
    "tool_completed",
    "safety_check_completed",
    "planning_started",
    "plan_ready",
    "execution_started",
    "execution_completed",
    "model_degraded",
]


class InteractionMetadata(BaseModel):
    """Optional latency/routing metadata shared by sync and streaming responses."""

    routing_mode: str = "mock"
    first_event_ms: int | None = Field(default=None, ge=0)
    first_token_ms: int | None = Field(default=None, ge=0)
    safety_latency_ms: int | None = Field(default=None, ge=0)
    rag_latency_ms: int | None = Field(default=None, ge=0)
    model_latency_ms: int | None = Field(default=None, ge=0)
    total_latency_ms: int | None = Field(default=None, ge=0)
    cache_hit: bool = False


class ServicePlan(BaseModel):
    """Public, provider-neutral plan metadata for a vehicle interaction."""

    plan_id: str
    service: str
    status: Literal["proposed", "active", "completed", "cancelled"] = "proposed"
    steps: tuple[str, ...] = ()
    eta_seconds: int | None = Field(default=None, ge=0)


class RobotaxiState(BaseModel):
    mode: Literal["manual", "assisted", "autonomous", "remote"] = "manual"
    service_status: Literal["idle", "dispatching", "en_route", "waiting", "completed", "error"] = "idle"
    ride_id: str | None = None
    destination: str | None = None


class PassengerEvent(BaseModel):
    event_type: str
    passenger_id: str | None = None
    seat: str | None = None
    severity: Literal["info", "warning", "critical"] = "info"
    details: dict[str, Any] = Field(default_factory=dict)


class RoadEvent(BaseModel):
    event_type: str
    severity: Literal["info", "warning", "critical"] = "info"
    distance_m: float | None = Field(default=None, ge=0)
    details: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: str = "1.0.0"
    description: str
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    dependency_hints: tuple[str, ...] = ()
    recommended_dependency_hints: tuple[str, ...] = ()
    required_context_paths: tuple[str, ...] = ()
    safety_recovery: bool = False
    risk_level: RiskLevel = "low"
    required_scopes: frozenset[str] = frozenset()
    data_domains: frozenset[str] = frozenset()
    side_effect: Literal["none", "read", "write", "external"] = "none"
    timeout_ms: int = Field(default=30_000, gt=0)
    max_retries: int = Field(default=0, ge=0, le=3)
    idempotent: bool = True


class AgentSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    capabilities: frozenset[str] = frozenset()
    allowed_tools: frozenset[str] = frozenset()
    capability_tools: dict[str, str] = Field(default_factory=dict)
    risk_ceiling: RiskLevel = "low"
    max_concurrency: int = Field(default=1, gt=0)
    enabled: bool = True
    fallback_agent_id: str | None = None


class ActorContext(BaseModel):
    subject: str
    tenant_id: str = "default"
    scopes: frozenset[str] = frozenset()
    data_domains: frozenset[str] = frozenset()


class PolicyDecision(BaseModel):
    decision_id: UUID = Field(default_factory=uuid4)
    action: Literal["approve", "deny", "approve_with_redaction", "escalate"]
    reason: str


class TaskStep(BaseModel):
    step_id: str
    capability: str
    input: dict[str, Any] = Field(default_factory=dict)
    depends_on: tuple[str, ...] = ()


class TaskRequest(BaseModel):
    task_id: UUID = Field(default_factory=uuid4)
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    actor: ActorContext
    steps: tuple[TaskStep, ...]
    service_plan: tuple[ServicePlan, ...] = ()
    deadline_ms: int = Field(default=120_000, gt=0)
    idempotency_key: str | None = None


class TaskResult(BaseModel):
    task_id: UUID
    status: Literal["completed", "failed", "denied", "cancelled"]
    outputs: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    failures: list[TaskFailure] = Field(default_factory=list)
    events: tuple[TaskEvent, ...] = ()


class TaskEvent(InteractionMetadata):
    event_id: UUID = Field(default_factory=uuid4)
    event_type: str
    event_version: int = 1
    task_id: UUID | None = None
    trace_id: str
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any] = Field(default_factory=dict)
    service_plan: tuple[ServicePlan, ...] = ()
    robotaxi: RobotaxiState | None = None
    passenger_events: tuple[PassengerEvent, ...] = ()
    road_events: tuple[RoadEvent, ...] = ()


class StreamEvent(InteractionMetadata):
    """Public SSE event envelope for low-latency interaction streaming."""

    event_id: UUID = Field(default_factory=uuid4)
    event_type: StreamEventType
    event_version: int = 1
    task_id: UUID | None = None
    trace_id: str
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any] = Field(default_factory=dict)


class TaskFailure(BaseModel):
    code: str
    message: str
    step_id: str | None = None
    retryable: bool = False


TaskResult.model_rebuild()
