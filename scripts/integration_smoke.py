"""Run integration smoke checks without downloading dependencies."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PYTHONPATH", str(ROOT / "backend"))
# Smoke tests validate wiring, not paid/real-provider availability.  The real
# Qwen gate is scripts/scenario_suite.py and must remain the only such runner.
os.environ["CAR_MODEL_PROVIDER"] = "mock"
os.environ["CAR_SAFETY_MODEL_MODE"] = "mock"
os.environ.pop("CAR_MODEL_API_KEY", None)
os.environ.pop("DASHSCOPE_API_KEY", None)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))


def check_backend() -> None:
    subprocess.run([sys.executable, "-m", "compileall", "-q", "backend"], cwd=ROOT, check=True)
    from fastapi.testclient import TestClient
    from integration.app import app

    client = TestClient(app)
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    contract_paths = set(app.openapi()["paths"])
    for path in ("/health/live", "/health/ready", "/api/v1/sessions", "/api/v1/sessions/{session_id}/turns"):
        assert path in contract_paths, path
    assert "/api/v1/progress/{task_id}" in contract_paths
    assert "/api/v1/voice/transcribe" in contract_paths

    for text, state, expected in (
        ("climate", {}, "driving_climate"),
        ("charger", {}, "low_battery_charging"),
        ("video", {}, "unsafe_video_request"),
        ("hello", {"active_alerts": ["alert"]}, "vehicle_alert_interruption"),
    ):
        session = client.post("/api/v1/sessions", json={"vehicle_state": state}).json()
        response = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"text": text})
        assert response.status_code == 202, response.text
        event = response.json()
        assert event["payload"]["scenario"] == expected
        assert event["payload"]["reply"]
        assert isinstance(event["service_plan"], list)
        assert isinstance(event["robotaxi"], dict)
        assert isinstance(event["passenger_events"], list)
        assert isinstance(event["road_events"], list)
        assert {"provider", "name", "fallback_reason"} <= event["payload"]["model"].keys()
        assert {"needs_confirmation", "risk_level"} <= event["payload"]["analysis"].keys()

    evaluation = client.post(
        "/api/v1/evaluations",
        json={"event": {"trace_id": "smoke"}, "vehicle_interaction": {"reply": "ok"}},
    )
    assert evaluation.status_code == 201

    sample = {
        "sample_id": "smoke-1", "scene": "climate", "intent": "ac_on", "risk_level": "L1",
        "messages": [{"role": "user", "content": "climate"}], "expected_behavior": "adjust",
        "source": "smoke", "quality_score": 0.9,
    }
    assert client.post("/api/v1/fine-tuning/datasets/export", json={"dataset_version": "smoke", "samples": [sample]}).status_code == 201
    assert client.post("/api/v1/fine-tuning/tasks/sft", json={"dataset_version": "smoke", "base_model": "qwen-plus", "recipe_version": "r1"}).status_code == 202
    progress = client.get("/api/v1/progress/11111111-1111-1111-1111-111111111111")
    assert progress.status_code == 200 and progress.json()["progress"] == 100
    voice = client.post("/api/v1/voice/transcribe", json={"text": "climate"})
    assert voice.status_code == 200 and voice.json()["text"] == "climate"

    session_id = client.post("/api/v1/sessions").json()["session_id"]
    trip = client.post("/api/v1/data/trips", json={"trip_id": "smoke-trip", "vehicle_id": "demo", "session_id": session_id, "status": "requested"})
    assert trip.status_code == 202
    media = client.post("/api/v1/data/media/upload", json={"asset_type": "file", "content_type": "text/plain", "content_size": 1, "trip_id": "smoke-trip", "object_key": "smoke.txt"})
    assert media.status_code == 202
    rag = client.post("/api/v1/rag/query", json={"query": "climate", "timeout_ms": 100})
    assert rag.status_code == 200 and "rag_latency_ms" in rag.json()
    assert client.post("/api/v1/rag/sync", json={"trip_id": "smoke-trip"}).status_code == 200

    session = client.post("/api/v1/sessions", json={}).json()
    started = time.perf_counter()
    streamed = client.post(f"/api/v1/sessions/{session['session_id']}/turns/stream", json={"text": "climate"})
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert streamed.status_code == 200
    blocks = [block for block in streamed.text.split("\n\n") if "data:" in block]
    assert blocks and "event_type" in blocks[0] and '"event_type": "phase"' in blocks[0]
    assert '"event_type": "final"' in blocks[-1]
    assert elapsed_ms < 1500
    print(json.dumps({"stream_total_ms": round(elapsed_ms, 2), "stream_events": len(blocks)}))

    preview_session = client.post("/api/v1/sessions", json={"vehicle_state": {"speed_kph": 0, "gear": "P"}}).json()
    preview = client.post(f"/api/v2/sessions/{preview_session['session_id']}/turns/preview", json={"text": "????"})
    assert preview.status_code == 202 and preview.json()["status"] == "awaiting_confirmation"
    preview_body = preview.json()
    confirmed = client.post(f"/api/v2/sessions/{preview_body['session_id']}/previews/{preview_body['preview_id']}/confirm", json={"idempotency_key": "smoke-once", "expected_vehicle_state_version": preview_body["vehicle_state_version"]})
    assert confirmed.status_code == 200
    replay = client.post(f"/api/v2/sessions/{preview_body['session_id']}/previews/{preview_body['preview_id']}/confirm", json={"idempotency_key": "smoke-once", "expected_vehicle_state_version": preview_body["vehicle_state_version"]})
    assert replay.status_code == 200 and replay.json()["event_id"] == confirmed.json()["event_id"]


def check_frontend_dist() -> None:
    index = ROOT / "frontend" / "dist" / "index.html"
    assert index.is_file() and index.stat().st_size > 0
    html = index.read_text(encoding="utf-8")
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', html)
    assert assets, "frontend index has no bundled assets"
    for asset in assets:
        assert (ROOT / "frontend" / "dist" / asset.lstrip("/")).is_file(), asset


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    check_backend()
    check_frontend_dist()
    print(json.dumps({"backend": "ok", "frontend_dist": "ok"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
