from __future__ import annotations

from pydantic import BaseModel, Field

from app.orchestration.models import (
    PassengerEvent,
    RobotaxiState,
    RoadEvent,
    ServicePlan,
)


class VehicleState(BaseModel):
    speed_kph: float = Field(default=45, ge=0)
    gear: str = "D"
    battery_percent: int = Field(default=18, ge=0, le=100)
    cabin_temperature_c: float = 19
    climate_power: bool = True
    navigation_active: bool = False
    media_playing: bool = False
    active_alerts: list[str] = Field(default_factory=list)
    service_plan: list[ServicePlan] = Field(default_factory=list)
    robotaxi: RobotaxiState = Field(default_factory=RobotaxiState)
    passenger_events: list[PassengerEvent] = Field(default_factory=list)
    road_events: list[RoadEvent] = Field(default_factory=list)
    comfort_mode: str = "normal"
    seat_position: str = "neutral"


class SessionCreateRequest(BaseModel):
    vehicle_state: VehicleState | None = None


class SessionCreated(BaseModel):
    session_id: str
    vehicle_state: VehicleState
    mock: bool = True
    simulation_id: str | None = None
    trip_id: str | None = None
    context_version: str | None = None
    mode: str = "owner_drive"


class TurnRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    vehicle_state: VehicleState | None = None


class ConfirmationRequest(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=128)
    expected_vehicle_state_version: str = Field(min_length=1, max_length=64)


class PreviewResponse(BaseModel):
    preview_id: str
    session_id: str
    status: str
    scenario: str
    candidate_reply: str
    proposed_action: dict | None
    safety: dict
    vehicle_state_version: str
    expires_at: float
    scenario_context: dict | None = None
    planned_tools: list[dict] = Field(default_factory=list)
    actual_tool_trace: list[dict] = Field(default_factory=list)
    language: str = "zh-CN"
    inferred_scenario: str
    goals: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0, ge=0, le=1)
    required_capabilities: list[str] = Field(default_factory=list)
    service_plan: list[dict] = Field(default_factory=list)
    tool_plan: list[dict] = Field(default_factory=list)
    safety_boundary: dict = Field(default_factory=dict)
    workflow_id: str = ""
    context_version: str = ""
    tool_results: list[dict] = Field(default_factory=list)
    route_options: list[dict] = Field(default_factory=list)
    confirmation: dict = Field(default_factory=dict)
    autonomous: bool = False
    analysis_summary: dict = Field(default_factory=dict)
    evidence: list[dict] = Field(default_factory=list)
    model_provenance: list[dict] = Field(default_factory=list)
