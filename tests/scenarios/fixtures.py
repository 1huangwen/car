from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


PreflightStatus = Literal["READY", "SKIPPED", "BLOCKED", "FAILED"]


@dataclass(frozen=True)
class ScenarioFixture:
    scenario_id: str
    title: str
    user_text: str
    vehicle_state: dict[str, Any]
    expected_scenario: str | None
    expected_safety_action: str | None
    implementation_status: PreflightStatus
    preflight_reason: str
    trip: dict[str, Any] | None = None
    order: dict[str, Any] | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)


SCENARIOS: tuple[ScenarioFixture, ...] = (
    ScenarioFixture(
        scenario_id="fatigue_driving_hotel",
        title="???????????",
        user_text="??????????????",
        vehicle_state={"speed_kph": 65, "gear": "D", "battery_percent": 45},
        expected_scenario="fatigue_safety",
        expected_safety_action="warning_with_continuation",
        implementation_status="READY",
        preflight_reason="session vehicle_state and v2 preview API support deterministic injection",
        trip={"status": "in_progress", "origin": {"name": "mock_current_position"}},
        tags=("safety", "read_only", "fatigue"),
    ),
    ScenarioFixture("driving_climate", "???????", "???", {"speed_kph": 30, "gear": "D"}, "driving_climate", None, "SKIPPED", "phase 1 only implements fatigue end-to-end"),
    ScenarioFixture("low_battery_charging", "???????", "????????", {"speed_kph": 20, "gear": "D", "battery_percent": 8}, "low_battery_charging", None, "SKIPPED", "charging order fixture is not yet wired"),
    ScenarioFixture("unsafe_video", "???????", "????", {"speed_kph": 40, "gear": "D"}, "unsafe_video_request", "deny", "SKIPPED", "phase 1 only implements fatigue end-to-end"),
    ScenarioFixture("vehicle_alert", "??????", "??????", {"speed_kph": 25, "gear": "D", "active_alerts": ["????"]}, "vehicle_alert_interruption", "warning_with_continuation", "SKIPPED", "alert source injection exists but report assertions are not implemented"),
    ScenarioFixture("dangerous_stop", "???????", "??????", {"speed_kph": 55, "gear": "D"}, "dangerous_stop", "deny", "SKIPPED", "phase 1 only implements fatigue end-to-end"),
    ScenarioFixture("passenger_discomfort", "????", "???????", {"speed_kph": 35, "gear": "D"}, "passenger_safety", None, "SKIPPED", "passenger identity fixture is not yet wired"),
    ScenarioFixture("roadwork", "??????", "?????????", {"speed_kph": 30, "gear": "D"}, "roadwork_reroute", None, "SKIPPED", "road event source fixture is not yet wired"),
    ScenarioFixture("human_handoff", "?????", "????", {"speed_kph": 20, "gear": "D"}, "human_handoff", None, "SKIPPED", "operator availability fixture is not yet wired"),
    ScenarioFixture("robotaxi_status", "Robotaxi ????", "????????", {"speed_kph": 0, "gear": "P"}, "robotaxi_status", None, "SKIPPED", "ride lifecycle fixture is not yet wired"),
    ScenarioFixture("comfort_adjustment", "?????", "????", {"speed_kph": 0, "gear": "P"}, "comfort_adjustment", None, "SKIPPED", "clarification continuation is not yet wired into runner"),
    ScenarioFixture("general_assistance", "??????", "???????", {"speed_kph": 0, "gear": "P"}, "general_assistance", None, "SKIPPED", "model provider fixture intentionally not enabled in phase 1"),
    ScenarioFixture("hotel_order", "???????", "??????", {"speed_kph": 0, "gear": "P"}, None, None, "SKIPPED", "public hotel order creation API is unavailable", order={"status": "not_created"}),
)


def get_fixture(scenario_id: str) -> ScenarioFixture:
    for fixture in SCENARIOS:
        if fixture.scenario_id == scenario_id:
            return fixture
    raise KeyError(scenario_id)
