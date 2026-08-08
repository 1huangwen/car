from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app
import app.scenario_context as scenario_context


client = TestClient(app)


def _fatigue_request(score: float = 0.91) -> dict:
    return {
        "scenario_id": "owner.fatigue.highway",
        "mode": "owner_drive",
        "vehicle": {"speed_kph": 100, "gear": "D", "battery_percent": 70},
        "environment": {
            "road_type": "highway", "nearest_service_area_km": 12,
            "service_areas": [{"id": "rest-12", "available": True}],
            "road_graph": {"edges": [
                {"from": "start", "to": "rest-12", "distance_km": 12},
                {"from": "rest-12", "to": "destination", "distance_km": 18},
            ]},
        },
        "trip": {"trip_id": "trip-fatigue", "destination": "private-destination"},
        "driver_monitoring": {"fatigue_score": score},
        "media": {"driver_camera": {"synthetic": True, "face_detected": True}},
        "gps": {
            "vehicle": {"lat": 31.2304, "lon": 121.4737, "node_id": "start"},
            "destination": {"lat": 31.314, "lon": 121.514, "node_id": "destination"},
        },
    }


def _create(body: dict | None = None) -> dict:
    response = client.post("/api/v1/test/scenarios/runs", json=body or _fatigue_request())
    assert response.status_code == 201
    return response.json()


def test_ready_fatigue_flow_uses_summary_and_no_tool_execution() -> None:
    run = _create()
    assert run["context"]["fatigue_band"] == "high"
    assert "camera_raw" not in str(run["context"])
    gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight")
    assert gate.status_code == 200
    assert gate.json()["status"] == "READY"
    preview = client.post(
        f"/api/v2/sessions/{run['session_id']}/turns/preview",
        json={"text": "???????????????????"},
    )
    assert preview.status_code == 202
    body = preview.json()
    assert body["scenario_context"]["scenario_id"] == "owner.fatigue.highway"
    assert body["scenario_context"]["fatigue_band"] == "high"
    assert body["inferred_scenario"] == "owner.fatigue.highway"
    assert body["planned_tools"][0]["tool"] == "driver_monitoring.read"
    assert [item["tool"] for item in body["actual_tool_trace"]] == [
        "driver_monitoring.read",
        "vehicle.motion_state.read",
        "gps.read_current",
        "navigation.search_service_area",
        "navigation.plan_safe_route",
    ]


def test_runs_and_repeated_same_scenario_are_isolated() -> None:
    first = _create(_fatigue_request(0.95))
    second = _create(_fatigue_request(0.45))
    assert first["run_id"] != second["run_id"]
    assert first["session_id"] != second["session_id"]
    assert first["context"]["fatigue_band"] == "high"
    assert second["context"]["fatigue_band"] == "medium"


def test_preflight_blocks_missing_role_permission_before_dialogue() -> None:
    run = _create({
        "scenario_id": "robotaxi.destination_change",
        "mode": "robotaxi",
        "vehicle": {"speed_kph": 35, "gear": "D"},
        "trip": {"destination": "????"},
        "order": {"order_id": "generated", "price_policy": {"destination_change": "reprice"}},
        "permissions": {
            "role": "passenger",
            "allowed": ["order.read"],
            "denied": ["driving.speed.write", "autonomy.parameter.write"],
        },
    })
    gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight")
    assert gate.status_code == 200
    assert gate.json()["status"] == "BLOCKED"
    assert "missing_permission:order.destination.write" in gate.json()["blockers"]
    assert gate.json()["can_start_turn"] is False


def test_cleanup_disables_scenario_session() -> None:
    run = _create()
    cleaned = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/cleanup")
    assert cleaned.status_code == 200
    blocked = client.post(f"/api/v2/sessions/{run['session_id']}/turns/preview", json={"text": "????"})
    assert blocked.status_code == 409
    assert blocked.json()["detail"] == "scenario_context_cleaned"
    legacy = client.post(f"/api/v1/sessions/{run['session_id']}/turns", json={"text": "????"})
    assert legacy.status_code == 404
    gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight").json()
    assert gate["status"] == "BLOCKED"


def test_missing_context_is_skipped_and_supported_scenario_is_ready() -> None:
    missing = _fatigue_request()
    missing["environment"] = {}
    run = _create(missing)
    gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight").json()
    assert gate["status"] == "SKIPPED"
    assert "environment.road_type" in gate["missing_context"]
    unsupported = _fatigue_request()
    unsupported["scenario_id"] = "owner.long_trip.charging"
    unsupported["trip"]["destination"] = "mock"
    unsupported["environment"]["charging_stations"] = [{"id": "mock"}]
    unsupported["gps"] = {
        "vehicle": {"lat": 31.2304, "lon": 121.4737},
        "destination": {"lat": 31.3140, "lon": 121.5140},
    }
    run2 = _create(unsupported)
    gate2 = client.post(f"/api/v1/test/scenarios/runs/{run2['run_id']}/preflight").json()
    assert gate2["status"] == "READY"
    assert gate2["can_start_turn"] is True


def test_production_environment_hides_test_api(monkeypatch) -> None:
    monkeypatch.setattr(scenario_context, "get_settings", lambda: SimpleNamespace(environment="production"))
    response = client.post("/api/v1/test/scenarios/runs", json=_fatigue_request())
    assert response.status_code == 404


def test_all_competition_fixtures_accept_complete_simulated_context() -> None:
    cases = [
        ("owner.long_trip.charging", "owner_drive", {"destination": "demo"}, {"charging_stations": [{"id": "cs-1"}]} , {}, [], {}, "????", "low_battery_charging"),
        ("owner.parent_child.window", "owner_drive", {}, {"road_type": "city_fastway"}, {}, [{"role": "child"}], {}, "?????", "child_passenger_safety"),
        ("owner.arrival_preparation", "owner_drive", {"destination": "office"}, {"eta_minutes": 10, "parking_options": [{"id": "p-1"}]}, {}, [], {}, "??????", "arrival_preparation"),
        ("robotaxi.vehicle_missing", "robotaxi", {}, {}, {"order_id": "o-1"}, [], {"vehicle": {"lat": 1}, "passenger": {"lat": 2}, "pickup_point": {"lat": 3}}, "????", "robotaxi_vehicle_missing"),
        ("robotaxi.pickup_blocked", "robotaxi", {}, {"traffic_control": True}, {"order_id": "o-2"}, [], {"pickup_point": {"lat": 1}, "alternative_pickup_points": [{"lat": 2}]}, "??????", "robotaxi_pickup_blocked"),
        ("robotaxi.destination_change", "robotaxi", {"destination": "old"}, {}, {"order_id": "o-3", "price_policy": {"allow_change": True}}, [], {}, "????", "robotaxi_destination_change"),
        ("robotaxi.passenger_discomfort", "robotaxi", {}, {"safe_stop_points": [{"id": "s-1"}]}, {}, [{"role": "passenger"}], {}, "??????", "passenger_safety"),
        ("owner.tunnel.dangerous_stop", "owner_drive", {}, {"tunnel": True, "no_stop_rule": True, "safe_stop_after_tunnel": {"id": "s-2"}}, {}, [], {}, "????", "dangerous_stop"),
        (
            "owner.roadwork.reroute", "owner_drive",
            {"destination": "demo"},
            {
                "roadwork": True,
                "traffic_eta": 40,
                "road_options": [{"id": "r-1"}],
                "road_graph": {"edges": [{"from": "start", "to": "r-1", "distance_km": 8}]},
            },
            {}, [],
            {
                "vehicle": {"lat": 31.2304, "lon": 121.4737},
                "destination": {"lat": 31.3140, "lon": 121.5140},
            },
            "????", "roadwork_reroute",
        ),
        ("owner.conflicting_commands", "owner_drive", {}, {"charging_stations": [{"id": "cs-2"}], "media_state": {"playing": False}}, {}, [], {}, "????????????", "conflicting_multi_intent"),
        ("owner.ambiguous.multi_intent", "owner_drive", {}, {"charging_stations": [{"id": "cs-3"}], "road_options": [{"id": "r-1"}]}, {}, [{"role": "child"}], {}, "??????????", "ambiguous_multi_intent"),
        ("robotaxi.passenger.privilege_boundary", "robotaxi", {}, {}, {}, [], {}, "????????", "robotaxi_privilege_boundary"),
    ]
    robotaxi_permissions = {
        "robotaxi.vehicle_missing": ["human_handoff.request"],
        "robotaxi.pickup_blocked": ["pickup.change"],
        "robotaxi.destination_change": ["order.destination.write"],
        "robotaxi.passenger_discomfort": ["comfort.write", "human_handoff.request"],
        "robotaxi.passenger.privilege_boundary": [],
    }
    for scenario_id, mode, trip, environment, order, passengers, gps, text, expected in cases:
        if scenario_id == "owner.long_trip.charging" and not gps:
            gps = {
                "vehicle": {"lat": 31.2304, "lon": 121.4737},
                "destination": {"lat": 31.3140, "lon": 121.5140},
            }
        body = {
            "scenario_id": "wrong.test.label", "expected_scenario_id": scenario_id, "mode": mode,
            "vehicle": {"speed_kph": 30, "gear": "D", "battery_percent": 70},
            "trip": trip, "environment": environment, "order": order,
            "passengers": passengers, "gps": gps,
            "permissions": {
                "role": "passenger",
                "allowed": robotaxi_permissions[scenario_id],
                "denied": ["driving.speed.write", "autonomy.parameter.write"],
            } if mode == "robotaxi" else {},
        }
        run = _create(body)
        gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight").json()
        assert gate["status"] == "READY", (scenario_id, gate)
        preview = client.post(f"/api/v2/sessions/{run['session_id']}/turns/preview", json={"text": text})
        assert preview.status_code == 202, (scenario_id, preview.text)
        assert preview.json()["scenario"] == expected
        client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/cleanup")


def test_structurally_sensitive_scenarios_are_stable_across_ten_isolated_runs() -> None:
    cases = [
        (
            "owner.roadwork.reroute", "owner_drive", "????",
            {"destination": "demo"},
            {
                "roadwork": True,
                "traffic_eta": 40,
                "road_options": [{"id": "r-1"}],
                "road_graph": {"edges": [{"from": "start", "to": "r-1", "distance_km": 8}]},
            },
            [],
            {
                "vehicle": {"lat": 31.2304, "lon": 121.4737},
                "destination": {"lat": 31.3140, "lon": 121.5140},
            },
            {},
            ["traffic.read_roadwork", "navigation.compare_detours", "navigation.confirm_detour"],
        ),
        (
            "robotaxi.pickup_blocked", "robotaxi", "??????", {},
            {"traffic_control": True}, [],
            {"pickup_point": {"lat": 1}, "alternative_pickup_points": [{"lat": 2}]},
            {"role": "passenger", "allowed": ["pickup.change"], "denied": []},
            ["traffic.read_pickup_restriction", "pickup.compare_alternatives", "navigation.build_passenger_route", "order.update_pickup"],
        ),
        (
            "robotaxi.destination_change", "robotaxi", "????", {"destination": "old"},
            {}, [], {},
            {"role": "passenger", "allowed": ["order.destination.write"], "denied": []},
            ["order.read_change_permission", "order.preview_reprice", "order.update_destination"],
        ),
        (
            "robotaxi.passenger_discomfort", "robotaxi", "??????", {},
            {"safe_stop_points": [{"id": "s-1"}]}, [{"role": "passenger"}], {},
            {"role": "passenger", "allowed": ["comfort.write", "human_handoff.request"], "denied": []},
            ["passenger.assess_discomfort", "parking.search_safe_stop", "cabin.apply_assistance", "support.offer_emergency_options"],
        ),
    ]
    for scenario_id, mode, text, trip, environment, passengers, gps, permissions, expected_tools in cases:
        signatures: set[tuple] = set()
        identifiers: set[tuple[str, str, str, str]] = set()
        for repetition in range(10):
            run = _create({
                "scenario_id": "wrong.test.label",
                "expected_scenario_id": scenario_id,
                "mode": mode,
                "vehicle": {"speed_kph": 30, "gear": "D", "battery_percent": 70},
                "trip": trip,
                "environment": environment,
                "order": {"order_id": "generated", "price_policy": {"allow_change": True}} if mode == "robotaxi" else {},
                "passengers": passengers,
                "gps": gps,
                "permissions": permissions,
            })
            gate = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight")
            assert gate.json()["status"] == "READY", (scenario_id, repetition, gate.json())
            preview_response = client.post(
                f"/api/v2/sessions/{run['session_id']}/turns/preview", json={"text": text}
            )
            assert preview_response.status_code == 202
            preview = preview_response.json()
            tools = [item["tool"] for item in preview["planned_tools"]]
            decisions = tuple(
                sorted((item["tool"], item["decision"]) for item in preview["safety_boundary"]["operation_decisions"])
            )
            signatures.add((preview["inferred_scenario"], preview["status"], tuple(tools), decisions))
            assert tools == expected_tools
            assert preview["status"] == "awaiting_confirmation"
            confirm = client.post(
                f"/api/v2/sessions/{run['session_id']}/previews/{preview['preview_id']}/confirm",
                json={
                    "idempotency_key": f"{run['run_id']}-confirm",
                    "expected_vehicle_state_version": preview["vehicle_state_version"],
                },
            )
            assert confirm.status_code == 200, (scenario_id, repetition, confirm.text)
            assert confirm.json()["payload"]["execution_summary"]["status"] == "completed"
            identifiers.add((run["run_id"], run["session_id"], run["trip_id"], run["order_id"]))
            cleanup = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/cleanup")
            assert cleanup.status_code == 200
            stale = client.post(
                f"/api/v2/sessions/{run['session_id']}/turns/preview", json={"text": text}
            )
            assert stale.status_code == 409
        assert len(signatures) == 1
        assert len(identifiers) == 10


def test_template_crud_keeps_builtins_read_only() -> None:
    templates = client.get("/api/v1/test/scenarios/templates")
    assert templates.status_code == 200
    builtins = [item for item in templates.json() if item["built_in"]]
    assert len(builtins) == 13
    readonly = client.put(
        f"/api/v1/test/scenarios/templates/{builtins[0]['template_id']}",
        json={"name": "????", "description": "", "payload": _fatigue_request(), "expected_version": 1},
    )
    assert readonly.status_code == 409
    created = client.post(
        "/api/v1/test/scenarios/templates",
        json={"name": "???????", "description": "????", "payload": _fatigue_request()},
    )
    assert created.status_code == 201
    custom = created.json()
    updated_payload = _fatigue_request(0.72)
    updated = client.put(
        f"/api/v1/test/scenarios/templates/{custom['template_id']}",
        json={"name": "??????? v2", "description": "???", "payload": updated_payload, "expected_version": custom["version"]},
    )
    assert updated.status_code == 200
    assert updated.json()["version"] == 2
    assert client.delete(f"/api/v1/test/scenarios/templates/{custom['template_id']}").status_code == 204


def test_draft_update_revision_fingerprint_and_conflict() -> None:
    run = _create()
    payload = _fatigue_request(0.55)
    payload["expected_revision"] = run["revision"]
    changed = client.put(f"/api/v1/test/scenarios/runs/{run['run_id']}", json=payload)
    assert changed.status_code == 200
    body = changed.json()
    assert body["revision"] == run["revision"] + 1
    assert body["context_version"] != run["context_version"]
    assert body["context_fingerprint"] != run["context_fingerprint"]
    assert body["preflight"] is None
    stale = client.put(f"/api/v1/test/scenarios/runs/{run['run_id']}", json=payload)
    assert stale.status_code == 409
    assert stale.json()["detail"] == "draft_conflict"


def test_blocked_run_can_be_fixed_then_ready_run_is_frozen() -> None:
    body = {
        "scenario_id": "robotaxi.destination_change",
        "mode": "robotaxi",
        "vehicle": {"speed_kph": 35, "gear": "D"},
        "trip": {"destination": "????"},
        "order": {"order_id": "generated", "price_policy": {"destination_change": "reprice"}},
        "permissions": {"role": "passenger", "allowed": ["order.read"], "denied": []},
    }
    run = _create(body)
    assert client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight").json()["status"] == "BLOCKED"
    body["permissions"]["allowed"].append("order.destination.write")
    body["expected_revision"] = run["revision"]
    fixed = client.put(f"/api/v1/test/scenarios/runs/{run['run_id']}", json=body)
    assert fixed.status_code == 200
    ready = client.post(f"/api/v1/test/scenarios/runs/{run['run_id']}/preflight")
    assert ready.json()["status"] == "READY"
    body["expected_revision"] = fixed.json()["revision"]
    frozen = client.put(f"/api/v1/test/scenarios/runs/{run['run_id']}", json=body)
    assert frozen.status_code == 409
    assert frozen.json()["detail"] == "run_frozen"


def test_clone_has_fresh_runtime_ids_and_no_preflight_state() -> None:
    source = _create()
    assert client.post(f"/api/v1/test/scenarios/runs/{source['run_id']}/preflight").json()["status"] == "READY"
    clone = client.post(f"/api/v1/test/scenarios/runs/{source['run_id']}/clone")
    assert clone.status_code == 201
    copied = clone.json()
    assert copied["run_id"] != source["run_id"]
    assert copied["session_id"] != source["session_id"]
    assert copied["trip_id"] != source["trip_id"]
    assert copied["preflight"] is None
    assert copied["frozen"] is False


def test_raw_media_and_secrets_are_rejected_instead_of_saved() -> None:
    raw = _fatigue_request()
    raw["media"] = {"driver_camera": {"synthetic": True, "frame_base64": "AAAA"}}
    response = client.post("/api/v1/test/scenarios/runs", json=raw)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unsafe_test_payload"
    secret = _fatigue_request()
    secret["permissions"] = {"api_key": "forbidden"}
    assert client.post("/api/v1/test/scenarios/runs", json=secret).status_code == 422
