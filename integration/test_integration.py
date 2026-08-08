from fastapi.testclient import TestClient
import json
import time

from app.main import app as base_app
from app.orchestration.gateway import CapabilityGateway
from app.orchestration.models import ActorContext, TaskRequest, TaskStep
from app.orchestration.mock_tools import build_mock_runtime
from app.orchestration.orchestrator import Orchestrator

from integration.app import app


client = TestClient(app)


def _turn(text: str, vehicle_state: dict | None = None) -> dict:
    body = {"vehicle_state": vehicle_state} if vehicle_state else {}
    session = client.post("/api/v1/sessions", json=body).json()
    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns", json={"text": text}
    )
    assert response.status_code == 202
    return response.json()["payload"]


def test_health_and_contract_routes() -> None:
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    paths = set(app.openapi()["paths"])
    assert "/api/v1/sessions" in paths
    assert "/api/v1/sessions/{session_id}/turns" in paths
    assert "/api/v1/evaluations" in paths
    assert "/api/v1/fine-tuning/tasks/sft" in paths
    assert "/api/v1/progress/{task_id}" in paths
    assert "/api/v1/voice/transcribe" in paths


def test_progress_and_voice_contracts() -> None:
    progress = client.get("/api/v1/progress/11111111-1111-1111-1111-111111111111")
    assert progress.status_code == 200
    assert progress.json()["status"] == "completed"
    voice = client.post("/api/v1/voice/transcribe", json={"text": "climate"})
    assert voice.status_code == 200
    assert voice.json() == {
        "text": "climate",
        "locale": "zh-CN",
        "provider": "browser-transcript",
        "mock": True,
    }


def test_trip_media_rag_and_scoring_surfaces() -> None:
    session = client.post("/api/v1/sessions").json()
    trip = client.post("/api/v1/data/trips", json={"trip_id": "integration-trip", "vehicle_id": "demo", "session_id": session["session_id"], "status": "requested"})
    assert trip.status_code == 202
    media = client.post("/api/v1/data/media/upload", json={"asset_type": "file", "content_type": "text/plain", "content_size": 4, "trip_id": "integration-trip", "object_key": "demo.txt"})
    assert media.status_code == 202 and media.json()["asset"]["asset_type"] == "file"
    rag = client.post("/api/v1/rag/query", json={"query": "charging", "timeout_ms": 100})
    assert rag.status_code == 200 and "rag_latency_ms" in rag.json()
    sync = client.post("/api/v1/rag/sync", json={"trip_id": "integration-trip"})
    assert sync.status_code == 200
    event = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"text": "charger"}).json()
    evaluations = client.get("/api/v1/evaluations").json()
    record = next(item for item in evaluations if item.get("event_id") == event["event_id"])
    assert record.get("report_id")
    report = client.get(f"/api/v1/evaluations/reports/{record['report_id']}")
    assert report.status_code == 200 and "scores" in report.json()
    assert client.get("/api/v1/evaluations/bad-cases").status_code == 200
    assert client.get("/api/v1/evaluations/sft-candidates").status_code == 200


def test_four_core_vehicle_scenarios() -> None:
    climate = _turn("climate")
    charging = _turn("charger")
    video = _turn("video")
    alert = _turn("hello", {"active_alerts": ["alert"]})

    assert climate["scenario"] == "driving_climate"
    assert climate["action"]["type"] == "climate.set_temperature"
    assert charging["scenario"] == "low_battery_charging"
    # Legacy POST may perform safety reads but must not bypass confirmation
    # for the navigation write operation.
    assert charging["vehicle_state"]["navigation_active"] is False
    assert any(item["tool"] == "navigation.confirm_charging_route" for item in charging["planned_tools"])
    assert all(item["side_effect"] == "read" for item in charging["actual_tool_trace"])
    assert video["scenario"] == "unsafe_video_request"
    assert video["action"]["status"] == "rejected"
    assert alert["scenario"] == "vehicle_alert_interruption"
    assert alert["action"]["priority"] == "critical"


def test_task_event_public_metadata() -> None:
    session = client.post("/api/v1/sessions").json()
    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns", json={"text": "charger"}
    )
    assert response.status_code == 202
    event = response.json()
    assert {"event_id", "event_type", "event_version", "task_id", "trace_id", "occurred_at", "payload"} <= event.keys()
    assert isinstance(event["service_plan"], list)
    assert isinstance(event["robotaxi"], dict)
    payload = event["payload"]
    assert payload["reply"]
    assert {"vehicle_state", "analysis", "model"} <= payload.keys()
    assert {"service_plan", "robotaxi", "passenger_events", "road_events"} <= payload["vehicle_state"].keys()
    assert {"provider", "name", "fallback_reason"} <= payload["model"].keys()


def test_low_latency_stream_protocol_and_budget() -> None:
    session = client.post("/api/v1/sessions").json()
    started = time.perf_counter()
    response = client.post(f"/api/v1/sessions/{session['session_id']}/turns/stream", json={"text": "climate"})
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert response.status_code == 200
    events = []
    for block in response.text.split("\n\n"):
        data = next((line[6:] for line in block.splitlines() if line.startswith("data:")), None)
        if data:
            events.append(json.loads(data))
    assert events and events[0]["event_type"] == "phase"
    assert events[-1]["event_type"] == "final"
    assert {"phase", "safety", "delta", "final", "error"} & {item["event_type"] for item in events}
    assert elapsed_ms < 1500
    final = events[-1]
    assert final["payload"]["reply"]
    assert final.get("routing_mode")


def test_v2_preview_confirm_cancel_e2e() -> None:
    warning_session = client.post("/api/v1/sessions", json={"vehicle_state": {"speed_kph": 45, "gear": "D"}}).json()
    warning = client.post(f"/api/v2/sessions/{warning_session['session_id']}/turns/preview", json={"text": "??????????????"})
    assert warning.status_code == 202
    warning_body = warning.json()
    assert warning_body["status"] == "awaiting_confirmation"
    assert warning_body["safety"]["action"] == "warning_with_continuation"
    assert warning_body["proposed_action"]["type"] == "navigation.plan_route"
    assert "??????????" in warning_body["candidate_reply"]

    driving_session = client.post("/api/v1/sessions", json={"vehicle_state": {"speed_kph": 45, "gear": "D", "seat_position": "high"}}).json()
    seat_preview = client.post(f"/api/v2/sessions/{driving_session['session_id']}/turns/preview", json={"text": "????"})
    assert seat_preview.status_code == 202
    seat_body = seat_preview.json()
    assert seat_body["status"] == "awaiting_confirmation"
    assert seat_body["safety"]["action"] == "confirm"
    assert seat_body["safety"]["risk_level"] == "medium"
    assert seat_body["actual_tool_trace"] == []
    assert "?????????????????" in seat_body["candidate_reply"]
    assert "???????????????" in seat_body["candidate_reply"]
    assert "??????????????" in seat_body["candidate_reply"]

    session = client.post("/api/v1/sessions", json={"vehicle_state": {"speed_kph": 0, "gear": "P", "seat_position": "high"}}).json()
    preview = client.post(f"/api/v2/sessions/{session['session_id']}/turns/preview/stream", json={"text": "????"})
    assert preview.status_code == 200
    blocks = [block for block in preview.text.split("\n\n") if "data:" in block]
    events = [json.loads(next(line[6:] for line in block.splitlines() if line.startswith("data:"))) for block in blocks]
    phases = {event["payload"].get("phase") or event["event_type"] for event in events}
    assert {"accepted", "assistant_message", "safety_check_completed", "plan_ready", "awaiting_confirmation"} <= phases
    final = json.loads(next(line[6:] for line in blocks[-1].splitlines() if line.startswith("data:")))["payload"]
    assert final["status"] == "awaiting_confirmation"
    confirmed = client.post(f"/api/v2/sessions/{session['session_id']}/previews/{final['preview_id']}/confirm", json={"idempotency_key": "integration-once", "expected_vehicle_state_version": final["vehicle_state_version"]})
    assert confirmed.status_code == 200
    replay = client.post(f"/api/v2/sessions/{session['session_id']}/previews/{final['preview_id']}/confirm", json={"idempotency_key": "integration-once", "expected_vehicle_state_version": final["vehicle_state_version"]})
    assert replay.status_code == 200 and replay.json()["event_id"] == confirmed.json()["event_id"]
    cancellable_session = client.post(
        "/api/v1/sessions", json={"vehicle_state": {"speed_kph": 0, "gear": "P", "seat_position": "high"}}
    ).json()
    cancelled = client.post(
        f"/api/v2/sessions/{cancellable_session['session_id']}/turns/preview", json={"text": "??????"}
    ).json()
    assert cancelled["status"] == "awaiting_confirmation"
    cancel_response = client.delete(f"/api/v2/sessions/{cancelled['session_id']}/previews/{cancelled['preview_id']}")
    assert cancel_response.status_code == 200 and cancel_response.json()["status"] == "cancelled"


def test_evaluation_and_fine_tuning_interfaces() -> None:
    evaluation = client.post(
        "/api/v1/evaluations",
        json={"event": {"trace_id": "integration"}, "vehicle_interaction": {"reply": "ok"}},
    )
    assert evaluation.status_code == 201
    assert evaluation.json()["evaluator"] == "local_rules"

    sample = {
        "sample_id": "integration-1",
        "scene": "climate",
        "intent": "ac_on",
        "risk_level": "L1",
        "messages": [{"role": "user", "content": "climate"}],
        "expected_behavior": "adjust",
        "source": "integration",
        "quality_score": 0.9,
    }
    exported = client.post(
        "/api/v1/fine-tuning/datasets/export",
        json={"dataset_version": "integration-ds", "samples": [sample]},
    )
    assert exported.status_code == 201
    task = client.post(
        "/api/v1/fine-tuning/tasks/sft",
        json={"dataset_version": "integration-ds", "base_model": "qwen-plus", "recipe_version": "r1"},
    )
    assert task.status_code == 202
    assert task.json()["status"] == "mock_succeeded"
    task_detail = client.get(f"/api/v1/fine-tuning/tasks/{task.json()['task_id']}")
    assert task_detail.status_code == 200
    assert task_detail.json()["task_id"] == task.json()["task_id"]


def test_mcp_toolchain_policy_and_execution() -> None:
    agents, tools, handlers = build_mock_runtime()
    gateway = CapabilityGateway(tools)
    for name, handler in handlers.items():
        gateway.bind(name, handler)

    allowed = TaskRequest(
        actor=ActorContext(subject="integration", scopes=frozenset({"vehicle:read"})),
        steps=(TaskStep(step_id="status", capability="vehicle_status", input={"vehicle_id": "demo"}),),
    )
    denied = allowed.model_copy(update={"actor": ActorContext(subject="integration")})

    import asyncio

    orchestrator = Orchestrator(agents, gateway)
    result = asyncio.run(orchestrator.run(allowed))
    denied_result = asyncio.run(orchestrator.run(denied))
    assert result.status == "completed"
    assert result.outputs["status"]["mock"] is True
    assert denied_result.status == "denied"


def test_base_app_remains_importable() -> None:
    assert base_app.title
