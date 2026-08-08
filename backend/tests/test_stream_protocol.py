import json

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_stream_endpoint_emits_public_event_sequence() -> None:
    session = client.post("/api/v1/sessions", json={}).json()["session_id"]
    response = client.post(
        f"/api/v1/sessions/{session}/turns/stream",
        json={"text": "climate"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for chunk in response.text.strip().split("\n\n"):
        lines = chunk.splitlines()
        event_type = next(line.split(": ", 1)[1] for line in lines if line.startswith("event: "))
        data = next(line.split(": ", 1)[1] for line in lines if line.startswith("data: "))
        events.append((event_type, json.loads(data)))
    assert [event_type for event_type, _ in events] == ["phase", "safety", "final"]
    assert events[-1][1]["payload"]["scenario"] == "driving_climate"
    assert events[-1][1]["routing_mode"] == "rules"
    assert "total_latency_ms" in events[-1][1]


def test_legacy_turn_endpoint_remains_unchanged() -> None:
    session = client.post("/api/v1/sessions", json={}).json()["session_id"]
    response = client.post(f"/api/v1/sessions/{session}/turns", json={"text": "climate"})
    assert response.status_code == 202
    assert response.json()["event_type"] == "vehicle.interaction.completed"
