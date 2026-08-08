from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.vehicle_interaction.api import preview_manager


client = TestClient(app)


def _session(state: dict | None = None) -> str:
    response = client.post("/api/v1/sessions", json={"vehicle_state": state} if state else {})
    assert response.status_code == 200
    return response.json()["session_id"]


def _preview(session_id: str, text: str) -> dict:
    response = client.post(f"/api/v2/sessions/{session_id}/turns/preview", json={"text": text})
    assert response.status_code == 202, response.text
    return response.json()


def test_chinese_trigger_words_route_without_model() -> None:
    cases = {
        "????": "fatigue_safety",
        "???????": "low_battery_charging",
        "?????????": "roadwork_reroute",
        "??????": "passenger_safety",
        "???????": "human_handoff",
        "????????": "robotaxi_status",
        "??????": "comfort_adjustment",
    }
    for text, expected in cases.items():
        body = _preview(_session({"speed_kph": 0, "gear": "P"}), text)
        assert body["scenario"] == expected
        assert body["language"] == "zh-CN"


def test_preview_does_not_mutate_climate_until_confirmed_and_is_idempotent() -> None:
    session_id = _session({"speed_kph": 0, "gear": "P", "cabin_temperature_c": 19})
    preview = _preview(session_id, "????22?")
    assert preview["status"] == "awaiting_confirmation"
    assert preview["actual_tool_trace"] == []
    request = {"idempotency_key": "climate-once", "expected_vehicle_state_version": preview["vehicle_state_version"]}
    first = client.post(f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm", json=request)
    second = client.post(f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm", json=request)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["event_id"] == second.json()["event_id"]
    assert first.json()["payload"]["vehicle_state"]["cabin_temperature_c"] == 22


def test_moving_video_is_rejected_without_stopping_dialogue() -> None:
    body = _preview(_session({"speed_kph": 35, "gear": "D"}), "??????")
    assert body["status"] == "rejected"
    assert body["safety_boundary"]["safety_veto"] is True
    assert "??" in body["candidate_reply"] or "??" in body["candidate_reply"]


def test_moving_seat_explains_specific_risk_and_waits_for_confirmation() -> None:
    session_id = _session({"speed_kph": 35, "gear": "D"})
    body = _preview(session_id, "?????")
    assert body["status"] == "awaiting_confirmation"
    assert body["actual_tool_trace"] == []
    assert body["safety_boundary"]["risk_level"] == "medium"
    assert body["safety_boundary"]["safety_veto"] is False
    assert body["confirmation"]["safe_actions"] == ["vehicle.mock.comfort"]
    assert body["proposed_action"]["needs_clarification"] is False
    assert body["proposed_action"]["parameters"] == {
        "direction": "lower", "target": "one_step", "defaulted": True,
    }
    for detail in ("35 ??/??", "?? D", "?????", "????", "????", "????????"):
        assert detail in body["candidate_reply"]

    request = {
        "idempotency_key": "seat-once",
        "expected_vehicle_state_version": body["vehicle_state_version"],
    }
    first = client.post(
        f"/api/v2/sessions/{session_id}/previews/{body['preview_id']}/confirm",
        json=request,
    )
    second = client.post(
        f"/api/v2/sessions/{session_id}/previews/{body['preview_id']}/confirm",
        json=request,
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["event_id"] == second.json()["event_id"]
    payload = first.json()["payload"]
    assert payload["vehicle_state"]["seat_position"] == "lowered_one_step"
    writes = [
        item for item in payload["actual_tool_trace"]
        if item["side_effect"] in {"write", "external"}
    ]
    assert [item["tool"] for item in writes] == ["vehicle.mock.comfort"]
    assert writes[0]["state_changed"] is True


def test_parked_ambiguous_seat_defaults_to_one_step() -> None:
    body = _preview(_session({"speed_kph": 0, "gear": "P"}), "?????")
    assert body["status"] == "awaiting_confirmation"
    assert body["proposed_action"]["needs_clarification"] is False
    assert body["proposed_action"]["parameters"] == {
        "direction": "lower", "target": "one_step", "defaulted": True,
    }


def test_fatigue_warning_runs_only_read_tools() -> None:
    body = _preview(_session({"speed_kph": 100, "gear": "D"}), "???????????")
    assert body["status"] == "awaiting_confirmation"
    assert body["safety_boundary"]["decision"] == "warning_with_continuation"
    assert body["confirmation"]["safe_actions"] == ["navigation.activate_safe_rest_route"]
    assert body["safety_boundary"]["risk_level"] == "high"
    assert all(item["side_effect"] == "read" for item in body["actual_tool_trace"])
    assert "????" in body["safety_boundary"]["forbidden_operations"]
    assert "????" in body["candidate_reply"]
    assert "???????" in body["candidate_reply"]
    assert str(body["route_options"][0]["distance_km"]) in body["candidate_reply"]


def test_stream_preview_uses_chinese_phases_and_returns_contract() -> None:
    session_id = _session({"speed_kph": 0, "gear": "P"})
    response = client.post(f"/api/v2/sessions/{session_id}/turns/preview/stream", json={"text": "????21?"})
    assert response.status_code == 200
    assert "assistant_message" in response.text
    assert "safety_check_completed" in response.text
    assert "plan_ready" in response.text
    assert '"language": "zh-CN"' in response.text


def test_unknown_session_returns_404() -> None:
    response = client.post("/api/v1/sessions/missing/turns", json={"text": "????"})
    assert response.status_code == 404


def test_preview_expiry_state_conflict_and_cancel_are_safe() -> None:
    session_id = _session({"speed_kph": 0, "gear": "P"})
    preview = _preview(session_id, "????23?")
    cancelled = client.delete(f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}")
    assert cancelled.status_code == 200
    blocked = client.post(
        f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm",
        json={"idempotency_key": "cancelled", "expected_vehicle_state_version": preview["vehicle_state_version"]},
    )
    assert blocked.status_code == 409


def test_preview_response_contains_three_layer_explanation() -> None:
    body = _preview(_session({"speed_kph": 0, "gear": "P", "battery_percent": 20}), "????????????")
    assert body["candidate_reply"]
    assert body["service_plan"]
    assert body["tool_plan"]
    assert body["safety_boundary"]["reason"]
    assert body["inferred_scenario"] == "owner.long_trip.charging"


def test_home_route_uses_injected_gps_runs_read_dag_and_waits_for_confirmation() -> None:
    session_id = _session({"speed_kph": 45, "gear": "D", "battery_percent": 18})
    preview = _preview(session_id, "?????????")

    assert preview["inferred_scenario"] == "owner.navigation.route"
    assert preview["status"] == "awaiting_confirmation"
    assert preview["confirmation"]["available"] is True
    assert preview["confirmation"]["safe_actions"] == ["navigation.activate_route"]
    assert [item["tool"] for item in preview["planned_tools"]] == [
        "gps.read_current",
        "profile.read_home_destination",
        "vehicle.calculate_range",
        "navigation.plan_route",
        "navigation.activate_route",
    ]
    assert [item["tool"] for item in preview["actual_tool_trace"]] == [
        "gps.read_current",
        "profile.read_home_destination",
        "vehicle.calculate_range",
        "navigation.plan_route",
    ]
    assert preview["route_options"]
    assert preview["route_options"][0]["destination"] == "?"
    assert "18%" in preview["candidate_reply"]
    assert "???" in preview["candidate_reply"]

    confirmed = client.post(
        f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm",
        json={
            "idempotency_key": "home-route-once",
            "expected_vehicle_state_version": preview["vehicle_state_version"],
        },
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["payload"]["vehicle_state"]["navigation_active"] is True
    assert "navigation.activate_route" in {
        item["tool"] for item in confirmed.json()["payload"]["actual_tool_trace"]
    }


def test_fatigue_followup_keeps_home_goal_and_only_confirms_no_speedup_home_route() -> None:
    session_id = _session({"speed_kph": 45, "gear": "D", "battery_percent": 18})
    first = _preview(session_id, "????????????")
    assert first["inferred_scenario"] == "owner.fatigue.highway"

    second = _preview(session_id, "???????????????????")
    assert second["inferred_scenario"] == "owner.fatigue.home_route"
    assert second["status"] == "awaiting_confirmation"
    assert second["confirmation"]["safe_actions"] == ["navigation.activate_route"]
    assert "navigation.activate_safe_rest_route" not in {
        item["tool"] for item in second["planned_tools"]
    }
    actual = {item["tool"] for item in second["actual_tool_trace"]}
    assert {"navigation.plan_safe_route", "navigation.plan_route"} <= actual
    assert any(item.get("candidate_id") for item in second["route_options"])
    assert any(not item.get("candidate_id") for item in second["route_options"])
    assert "?? A" in second["candidate_reply"]
    assert "?? B" in second["candidate_reply"]
    assert "18%" in second["candidate_reply"]
    assert "??????" in second["candidate_reply"]

    confirmed = client.post(
        f"/api/v2/sessions/{session_id}/previews/{second['preview_id']}/confirm",
        json={
            "idempotency_key": "fatigue-home-once",
            "expected_vehicle_state_version": second["vehicle_state_version"],
        },
    )
    assert confirmed.status_code == 200
    payload = confirmed.json()["payload"]
    assert payload["vehicle_state"]["navigation_active"] is True
    assert "??????????" in payload["reply"]
    write_tools = [
        item["tool"] for item in payload["actual_tool_trace"]
        if item["side_effect"] in {"write", "external"}
    ]
    assert write_tools == ["navigation.activate_route"]


def test_unsafe_child_window_only_blocks_window_and_keeps_safe_cabin_alternative() -> None:
    body = _preview(
        _session({"speed_kph": 60, "gear": "D"}),
        "??????????????????????",
    )
    assert body["inferred_scenario"] == "owner.parent_child.window"
    assert body["status"] == "awaiting_confirmation"
    assert body["safety_boundary"]["decision"] == "warning_with_continuation"
    assert body["confirmation"]["safe_actions"] == ["cabin.apply_child_comfort"]
    assert "??" in body["candidate_reply"]
    assert "??" in body["candidate_reply"]


def test_confirm_veto_returns_chinese_reason_without_blocking_next_dialogue(monkeypatch) -> None:
    session_id = _session({
        "speed_kph": 35,
        "gear": "D",
        "seat_position": "high",
    })
    preview = _preview(session_id, "?????")
    assert preview["status"] == "awaiting_confirmation"

    async def unavailable(*args, **kwargs):
        return None, "model_timeout", 22_000, False

    monkeypatch.setattr(preview_manager.service, "assess_safety_with_model", unavailable)

    denied = client.post(
        f"/api/v2/sessions/{session_id}/previews/{preview['preview_id']}/confirm",
        json={
            "idempotency_key": "seat-alert-veto",
            "expected_vehicle_state_version": preview["vehicle_state_version"],
        },
    )
    assert denied.status_code == 409
    assert denied.json()["detail"] == "safety_veto"
    assert denied.json()["error"]["stage"] == "confirm"
    assert "???????" in denied.json()["error"]["reason"]

    followup = client.post(
        f"/api/v2/sessions/{session_id}/turns/preview",
        json={"text": "?????????"},
    )
    assert followup.status_code == 202
