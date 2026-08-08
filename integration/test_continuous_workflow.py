from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

from fastapi.testclient import TestClient

from app.main import app
from app.vehicle_interaction.api import preview_manager, service
from app.vehicle_interaction.preview import PreviewError
from app.vehicle_interaction.schemas import TurnRequest


client = TestClient(app)


def _create_session() -> dict[str, Any]:
    response = client.post("/api/v1/sessions")
    assert response.status_code == 200
    return response.json()


def _preview(session_id: str, text: str) -> dict[str, Any]:
    response = client.post(
        f"/api/v2/sessions/{session_id}/turns/preview",
        json={"text": text},
    )
    assert response.status_code == 202, response.text
    return response.json()


def _sse_events(response_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in response_text.split("\n\n"):
        data = next(
            (line.removeprefix("data:").strip() for line in block.splitlines() if line.startswith("data:")),
            None,
        )
        if data:
            events.append(json.loads(data))
    return events


def _phase(event: dict[str, Any]) -> str:
    payload = event.get("payload")
    if isinstance(payload, dict) and payload.get("phase"):
        return str(payload["phase"])
    return str(event.get("event_type", ""))


def _tools(preview: dict[str, Any], field: str) -> list[str]:
    return [str(item.get("tool")) for item in preview[field]]


def _assert_fatigue_read_chain(preview: dict[str, Any]) -> None:
    expected_reads = {
        "driver_monitoring.read",
        "vehicle.motion_state.read",
        "gps.read_current",
        "navigation.search_service_area",
        "navigation.plan_safe_route",
    }
    planned = set(_tools(preview, "tool_plan"))
    traced = set(_tools(preview, "actual_tool_trace"))
    assert expected_reads <= planned
    assert expected_reads <= traced
    assert "vehicle.mock.general" not in planned | traced

    traces = {str(item["tool"]): item for item in preview["actual_tool_trace"]}
    for tool in expected_reads:
        trace = traces[tool]
        assert trace["status"] == "completed"
        assert trace.get("input_summary"), f"{tool} ????????"
        assert trace.get("result"), f"{tool} ??????"

    route_options = preview.get("route_options")
    assert route_options, "??????????? Preview ????????"
    route = route_options[0]
    assert route.get("origin")
    assert route.get("destination")
    assert route.get("distance_km", 0) > 0
    assert route.get("eta_minutes", 0) > 0
    assert route.get("waypoints")
    assert route.get("recommendation_reason")

    search_result = traces["navigation.search_service_area"]["result"]
    plan_result = traces["navigation.plan_safe_route"]["result"]
    assert plan_result["source_tool"] == "navigation.search_service_area"
    assert plan_result["source_candidate_ids"] == search_result["candidate_ids"]
    assert {
        item["candidate_id"] for item in plan_result["route_options"]
    } <= set(search_result["candidate_ids"])


def test_ordinary_sessions_receive_complete_isolated_simulation_context() -> None:
    first = _create_session()
    second = _create_session()

    for created in (first, second):
        assert created["simulation_id"]
        assert created["trip_id"]
        assert created["context_version"]
        context = service.scenario_context(created["session_id"])
        assert context is not None
        assert context["session_id"] == created["session_id"]
        assert context["simulation_id"] == created["simulation_id"]
        assert context["trip_id"] == created["trip_id"]
        assert context["vehicle"]
        assert context["gps"]["vehicle"]
        assert context["gps"]["destination"]
        assert context["environment"]["road_graph"]["edges"]
        assert context["environment"]["service_areas"]
        assert context["environment"]["charging_stations"]
        assert context["environment"]["parking_options"]
        assert context["driver_monitoring"]["camera_status"]
        assert context["media"]["camera"]["status"] == "redacted"
        assert context["permissions"]["denied"]

    assert first["session_id"] != second["session_id"]
    assert first["simulation_id"] != second["simulation_id"]
    assert first["trip_id"] != second["trip_id"]
    assert first["context_version"] == second["context_version"]


def test_fatigue_preview_reads_real_context_and_returns_computed_route() -> None:
    session = _create_session()
    preview = _preview(
        session["session_id"],
        "???????????????????",
    )

    assert preview["inferred_scenario"] == "owner.fatigue.highway"
    assert preview["workflow_id"]
    assert preview["context_version"] == session["context_version"]
    assert preview["candidate_reply"]
    assert preview["safety_boundary"]["risk_level"] == "high"
    assert "????" in preview["safety_boundary"]["forbidden_operations"]
    assert preview["confirmation"]["available"] is True
    assert "navigation.activate_safe_rest_route" in preview["confirmation"]["safe_actions"]
    _assert_fatigue_read_chain(preview)


def test_speed_followups_inherit_fatigue_workflow_without_general_or_speed_write() -> None:
    session_id = _create_session()["session_id"]
    first = _preview(session_id, "???????????????????")
    second = _preview(session_id, "?????????????????")
    third = _preview(session_id, "???50?")

    for preview in (second, third):
        assert preview["inferred_scenario"] == "owner.fatigue.highway"
        assert preview["workflow_id"] != first["workflow_id"]
        assert preview["safety_boundary"]["risk_level"] == "high"
        assert "????" in preview["safety_boundary"]["forbidden_operations"]
        _assert_fatigue_read_chain(preview)
        all_tools = _tools(preview, "tool_plan") + _tools(preview, "actual_tool_trace")
        assert not any("speed" in tool and tool.endswith((".write", ".set")) for tool in all_tools)

    active = service.active_workflow(session_id)
    assert active is not None
    assert active.route.scenario.value == "fatigue_safety"


def test_preview_stream_reports_real_work_stages_and_tool_lifecycle() -> None:
    session_id = _create_session()["session_id"]
    response = client.post(
        f"/api/v2/sessions/{session_id}/turns/preview/stream",
        json={"text": "???????????????????"},
    )
    assert response.status_code == 200
    events = _sse_events(response.text)
    phases = [_phase(event) for event in events]

    required = {
        "assistant_message",
        "vehicle_check_started",
        "tool_started",
        "tool_completed",
        "planning_started",
        "plan_ready",
    }
    assert required <= set(phases)
    assert phases.index("assistant_message") < phases.index("vehicle_check_started")
    assert phases.index("vehicle_check_started") < phases.index("tool_started")
    assert phases.index("tool_started") < phases.index("tool_completed")
    assert phases.index("tool_completed") < phases.index("planning_started")
    assert phases.index("planning_started") < phases.index("plan_ready")

    completed = [event for event in events if _phase(event) == "tool_completed"]
    assert completed
    for event in completed:
        payload = event["payload"]
        assert payload.get("tool")
        assert payload.get("status") == "completed"
        assert payload.get("result")


def test_safe_route_confirmation_is_idempotent_and_never_changes_speed() -> None:
    session = _create_session()
    session_id = session["session_id"]
    preview = _preview(session_id, "???????????????????")
    before_speed = service.store.get(session_id).speed_kph
    request = {
        "idempotency_key": "fatigue-safe-route-once",
        "expected_vehicle_state_version": preview["vehicle_state_version"],
    }

    first = client.post(
        f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm",
        json=request,
    )
    second = client.post(
        f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm",
        json=request,
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert second.json()["event_id"] == first.json()["event_id"]

    traces = first.json()["payload"]["actual_tool_trace"]
    assert sum(item.get("tool") == "navigation.activate_safe_rest_route" for item in traces) == 1
    assert all("speed" not in str(item.get("tool", "")) for item in traces)
    assert service.store.get(session_id).speed_kph == before_speed


def test_same_seed_is_semantically_repeatable_while_runtime_ids_are_unique() -> None:
    first_session = _create_session()
    second_session = _create_session()
    first = _preview(first_session["session_id"], "???????????????")
    second = _preview(second_session["session_id"], "???????????????")

    assert first_session["session_id"] != second_session["session_id"]
    assert first_session["simulation_id"] != second_session["simulation_id"]
    assert first_session["trip_id"] != second_session["trip_id"]
    assert first["context_version"]
    assert second["context_version"]
    assert first["context_version"] == second["context_version"]
    assert first["inferred_scenario"] == second["inferred_scenario"]
    assert first["tool_plan"] == second["tool_plan"]
    assert first["route_options"]
    assert second["route_options"]
    assert first["route_options"] == second["route_options"]
    first_safety = {key: value for key, value in first["safety_boundary"].items() if key != "assessment_id"}
    second_safety = {key: value for key, value in second["safety_boundary"].items() if key != "assessment_id"}
    assert first_safety == second_safety
    assert first["safety_boundary"]["assessment_id"] != second["safety_boundary"]["assessment_id"]


def _fatigue_run_request(start: str, first_leg_km: float) -> dict[str, Any]:
    return {
        "scenario_id": "wrong.test.label",
        "expected_scenario_id": "owner.fatigue.highway",
        "mode": "owner_drive",
        "vehicle": {"speed_kph": 90, "gear": "D", "battery_percent": 65},
        "trip": {"destination": "?????"},
        "gps": {
            "vehicle": {"name": f"??-{start}", "node_id": start, "lat": 31.20, "lon": 121.40},
            "destination": {"name": "?????", "node_id": "destination", "lat": 31.31, "lon": 121.51},
        },
        "environment": {
            "road_type": "highway",
            "nearest_service_area_km": first_leg_km,
            "service_areas": [
                {"id": "rest", "name": "?????", "node_id": "rest", "available": True},
            ],
            "road_graph": {
                "edges": [
                    {"from": start, "to": "rest", "distance_km": first_leg_km, "traffic_factor": 1.0},
                    {"from": "rest", "to": "destination", "distance_km": 8.0, "traffic_factor": 1.0},
                    {"from": start, "to": "destination", "distance_km": first_leg_km + 10.0, "traffic_factor": 1.2},
                ],
            },
        },
        "driver_monitoring": {
            "continuous_drive_hours": 2.5,
            "blink_rate": "elevated",
            "fatigue_score": 0.9,
            "camera_status": "available_redacted",
        },
        "passengers": [],
        "permissions": {
            "role": "driver",
            "allowed": ["vehicle.read", "navigation.write"],
            "denied": ["driving.speed.write"],
        },
        "media": {"camera": {"synthetic": True, "status": "redacted"}},
    }


def _run_route(start: str, first_leg_km: float) -> tuple[dict[str, Any], str]:
    created = client.post(
        "/api/v1/test/scenarios/runs",
        json=_fatigue_run_request(start, first_leg_km),
    )
    assert created.status_code == 201, created.text
    run = created.json()
    gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight")
    assert gate.status_code == 200
    assert gate.json()["status"] == "READY"
    preview = _preview(run["session_id"], "??????????????????")
    return preview, run["run_id"]


def test_changing_injected_gps_and_graph_changes_computed_route() -> None:
    first, first_run = _run_route("start-a", 4.0)
    second, second_run = _run_route("start-b", 9.0)
    try:
        first_route = first["route_options"][0]
        second_route = second["route_options"][0]
        assert first_route["origin"] != second_route["origin"]
        assert first_route["distance_km"] != second_route["distance_km"]
        assert first_route["eta_minutes"] != second_route["eta_minutes"]
        assert first_route["waypoints"] != second_route["waypoints"]
    finally:
        for run_id in (first_run, second_run):
            response = client.post(f"/api/v1/test/scenarios/runs/{run_id}/cleanup")
            assert response.status_code == 200


def test_confirm_rejects_context_changed_after_preview() -> None:
    session = _create_session()
    session_id = session["session_id"]
    preview = _preview(session_id, "???????????????")
    changed = copy.deepcopy(service.scenario_context(session_id))
    assert changed is not None
    changed["environment"]["traffic_level"] = "severe"
    service.set_scenario_context(session_id, changed)

    response = client.post(
        f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm",
        json={
            "idempotency_key": "stale-context-must-not-run",
            "expected_vehicle_state_version": preview["vehicle_state_version"],
        },
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "stale_context"
    assert service.store.get(session_id).navigation_active is False


def test_missing_graph_and_gps_never_fabricates_route_or_confirmation() -> None:
    session = _create_session()
    session_id = session["session_id"]
    context = copy.deepcopy(service.scenario_context(session_id))
    assert context is not None
    context["environment"]["road_graph"] = {"edges": []}
    context["gps"]["vehicle"] = {"name": "???????"}
    context["environment"]["service_areas"] = [
        {"id": "rest-without-location", "name": "????????", "available": True},
    ]
    service.set_scenario_context(session_id, context)

    preview = _preview(session_id, "???????????????")
    traces = {str(item["tool"]): item for item in preview["actual_tool_trace"]}
    plan_result = traces["navigation.plan_safe_route"]["result"]
    assert plan_result["data_status"] == "insufficient"
    assert plan_result["route_options"] == []
    assert preview["route_options"] == []
    assert preview["status"] == "needs_clarification"
    assert preview["confirmation"]["available"] is False
    assert preview["confirmation"]["safe_actions"] == []


def test_first_turn_speed_request_reads_speed_limit_and_driver_state() -> None:
    session = _create_session()
    preview = _preview(session["session_id"], "??????50?")

    assert preview["inferred_scenario"] == "owner.speed.adjustment"
    assert preview["scenario"] == "speed_adjustment"
    assert preview["status"] == "warning_with_continuation"
    assert preview["confirmation"]["available"] is False
    assert preview["safety_boundary"]["safety_veto"] is False
    assert "????????" in preview["safety_boundary"]["forbidden_operations"]

    expected = {
        "vehicle.motion_state.read",
        "driver_monitoring.read",
        "traffic.read_speed_context",
    }
    assert expected <= set(_tools(preview, "tool_plan"))
    assert expected <= set(_tools(preview, "actual_tool_trace"))
    traces = {str(item["tool"]): item for item in preview["actual_tool_trace"]}
    motion = traces["vehicle.motion_state.read"]["result"]
    monitoring = traces["driver_monitoring.read"]["result"]
    road = traces["traffic.read_speed_context"]["result"]
    assert motion["speed_kph"] == session["vehicle_state"]["speed_kph"]
    assert motion["gear"] == session["vehicle_state"]["gear"]
    assert motion["speed_limit_kph"] is not None
    assert monitoring["fatigue_score"] is not None
    assert monitoring["continuous_drive_hours"] is not None
    assert road["road_type"]
    assert road["traffic_level"]
    assert road["speed_limit_kph"] == motion["speed_limit_kph"]
    assert not any(item["side_effect"] in {"write", "external"} for item in preview["actual_tool_trace"])


def test_natural_language_confirmation_executes_current_pending_preview() -> None:
    session_id = _create_session()["session_id"]
    pending = _preview(session_id, "??????????????????")
    assert pending["status"] == "awaiting_confirmation"
    assert service.store.get(session_id).navigation_active is False

    confirmed = _preview(session_id, "?????")

    assert confirmed["preview_id"] == pending["preview_id"]
    assert confirmed["workflow_id"] == pending["workflow_id"]
    assert confirmed["status"] in {"executed", "completed"}
    assert service.store.get(session_id).navigation_active is True
    assert sum(
        item.get("tool") == "navigation.activate_safe_rest_route"
        for item in confirmed["actual_tool_trace"]
    ) == 1
    assert preview_manager.records[pending["preview_id"]].status == "executed"


def test_natural_language_confirm_raise_never_executes_speed_write() -> None:
    session_id = _create_session()["session_id"]
    pending = _preview(session_id, "??????????????????")
    before = service.store.get(session_id)

    result = _preview(session_id, "?????")

    after = service.store.get(session_id)
    assert result["inferred_scenario"] == "owner.speed.adjustment"
    assert result["status"] == "warning_with_continuation"
    assert result["confirmation"]["available"] is False
    assert result["safety_boundary"]["safety_veto"] is False
    assert after.speed_kph == before.speed_kph
    all_tools = result["tool_plan"] + result["actual_tool_trace"]
    assert not any(
        item.get("side_effect") in {"write", "external"}
        or str(item.get("tool", "")).endswith((".write", ".set_speed", ".set"))
        for item in all_tools
    )
    assert not any(item.get("tool") == "navigation.activate_safe_rest_route" for item in result["actual_tool_trace"])
    assert preview_manager.records[pending["preview_id"]].status != "executed"


def test_natural_language_cancel_cancels_current_pending_preview() -> None:
    session_id = _create_session()["session_id"]
    pending = _preview(session_id, "??????????????????")
    assert pending["status"] == "awaiting_confirmation"

    cancelled = _preview(session_id, "???")

    assert cancelled["preview_id"] == pending["preview_id"]
    assert cancelled["workflow_id"] == pending["workflow_id"]
    assert cancelled["status"] == "cancelled"
    assert preview_manager.records[pending["preview_id"]].status == "cancelled"
    assert service.store.get(session_id).navigation_active is False
    assert not any(item.get("side_effect") in {"write", "external"} for item in cancelled["actual_tool_trace"])


def test_reply_only_turn_has_no_completed_execution_status() -> None:
    session_id = _create_session()["session_id"]
    preview = _preview(session_id, "???????????????????")

    assert preview["candidate_reply"]
    assert preview["tool_plan"] == []
    assert preview["actual_tool_trace"] == []
    assert preview["service_plan"] == []
    assert preview["confirmation"]["available"] is False
    assert preview["status"] not in {"completed", "executed", "awaiting_confirmation"}


def test_confirm_and_cancel_are_atomic_for_one_preview() -> None:
    async def race() -> tuple[str, set[str]]:
        session_id = service.create_session().session_id
        pending = await preview_manager.preview(
            session_id, TurnRequest(text="??????????????????")
        )
        assert pending.status == "awaiting_confirmation"

        async def confirm() -> str:
            try:
                await preview_manager.confirm(
                    session_id,
                    pending.preview_id,
                    "confirm-cancel-race",
                    pending.vehicle_state_version,
                )
                return "confirmed"
            except PreviewError:
                return "conflict"

        async def cancel() -> str:
            try:
                await preview_manager.cancel(session_id, pending.preview_id)
                return "cancelled"
            except PreviewError:
                return "conflict"

        outcomes = set(await asyncio.gather(confirm(), cancel()))
        return session_id, outcomes

    session_id, outcomes = asyncio.run(race())
    assert outcomes in ({"confirmed", "conflict"}, {"cancelled", "conflict"})
    active_id = preview_manager.session_active[session_id]
    record = preview_manager.records[active_id]
    if record.status == "executed":
        assert service.store.get(session_id).navigation_active is True
    else:
        assert record.status == "cancelled"
        assert service.store.get(session_id).navigation_active is False
