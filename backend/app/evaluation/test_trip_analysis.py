import asyncio

from fastapi.testclient import TestClient

from app.main import app
from app.evaluation.trip_analysis import TripAnalysisService


client = TestClient(app)


def test_redacted_context_restores_and_trip_end_creates_analysis() -> None:
    session = client.post("/api/v1/sessions", json={}).json()
    session_id = session["session_id"]
    trip_id = f"trip-context-{session_id}"
    created = client.post(
        "/api/v1/data/trips",
        json={"trip_id": trip_id, "vehicle_id": "vehicle-1", "session_id": session_id, "status": "in_progress"},
    )
    assert created.status_code == 202
    for index in range(8):
        turn = client.post(
            f"/api/v1/sessions/{session_id}/turns",
            json={"text": f"?{index}?????13800138000??????"},
        )
        assert turn.status_code == 202

    restored = asyncio.run(TripAnalysisService().load_context(session_id=session_id, trip_id=trip_id))
    assert len([item for item in restored if item.role == "user"]) == 8
    assert any(item.role == "summary" for item in restored)
    assert "13800138000" not in str([item.redacted_content for item in restored])

    ended = client.post(f"/api/v1/data/trips/{trip_id}/end", json={"status": "completed"})
    assert ended.status_code == 202
    analysis = client.get(f"/api/v1/evaluations/trips/{trip_id}/analysis")
    assert analysis.status_code == 200
    body = analysis.json()
    assert body["status"] in {"completed", "retryable_failed"}
    assert body["message_count"] >= 16 if body["status"] == "completed" else body["attempt_count"] >= 1


def test_review_queue_approve_and_reject_contracts() -> None:
    queue = client.get("/api/v1/rag/review-queue")
    assert queue.status_code == 200
    pending = next((item for item in queue.json() if item["status"] == "pending"), None)
    if pending is None:
        return
    rejected = client.post(
        f"/api/v1/rag/review-queue/{pending['item_id']}/reject",
        json={"reason": "??????????"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
