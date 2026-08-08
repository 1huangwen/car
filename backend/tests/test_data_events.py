from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.data_events import AssetRef, DataEvent
from app.config import Settings
from app.main import app
from app.persistence import sanitize_payload
from app.public_contracts import TripContext


client = TestClient(app)


def test_data_event_validates_privacy_and_asset_metadata() -> None:
    event = DataEvent(
        event_type="image.captured",
        trace_id="trace-1",
        classification="SENSITIVE_PERSONAL",
        privacy={"contains_image": True, "redaction_status": "pending"},
        assets=[
            AssetRef(
                asset_type="image",
                bucket="vehicle-images",
                object_key="vehicle-1/asset.jpg",
            )
        ],
        consent_id="consent-1",
    )

    assert event.privacy.contains_image is True
    assert event.assets[0].bucket == "vehicle-images"


def test_storage_configuration_accepts_project_adapters() -> None:
    settings = Settings(
        database_url="postgresql+asyncpg://car:car@postgres:5432/car_agents",
        minio_endpoint="minio:9000",
        minio_access_key="access",
        minio_secret_key="secret",
    )

    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert settings.minio_endpoint == "minio:9000"


def test_event_api_reports_memory_fallback() -> None:
    result = type("Result", (), {"mode": "memory", "inserted": True})()
    with patch("app.api.persist_with_fallback", AsyncMock(return_value=result)):
        response = client.post(
            "/api/v1/data/events",
            json={"event_type": "tool_call.completed", "trace_id": "trace-2"},
        )

    assert response.status_code == 202
    assert response.headers["x-persistence-mode"] == "memory"
    assert response.headers["x-event-inserted"] == "true"
    assert response.json()["event_type"] == "tool_call.completed"


def test_event_api_rejects_invalid_privacy_classification() -> None:
    response = client.post(
        "/api/v1/data/events",
        json={
            "event_type": "voice.asr.completed",
            "trace_id": "trace-3",
            "classification": "SECRET",
        },
    )

    assert response.status_code == 422


def test_task_event_api_returns_robotaxi_safety_context() -> None:
    result = type("Result", (), {"mode": "memory", "inserted": True})()
    with patch("app.api.persist_with_fallback", AsyncMock(return_value=result)):
        response = client.post(
            "/api/v1/data/task-events",
            json={
                "event_type": "vehicle.interaction.completed",
                "trace_id": "trace-4",
                "robotaxi": {"mode": "remote", "service_status": "waiting"},
            },
        )

    assert response.status_code == 202
    assert response.json()["category"] == "robotaxi"
    assert response.json()["classification"] == "SAFETY_CRITICAL"


def test_latency_dimensions_and_telemetry_sanitization() -> None:
    event = DataEvent(
        event_type="tool_call.completed",
        trace_id="trace-5",
        session_id="session-5",
        model_name="qwen-plus",
        tool_name="vehicle.status",
        routing_mode="tier_2",
        first_event_ms=3,
        first_token_ms=19,
        safety_latency_ms=2,
        rag_latency_ms=7,
        model_latency_ms=31,
        tool_latency_ms=4,
        total_latency_ms=48,
        cache_hit=True,
        timeout=False,
        fallback_reason="not_needed",
    )
    safe = sanitize_payload({"api_key": "secret", "raw_query": "????"})
    assert event.total_latency_ms == 48
    assert safe["api_key"] == "[REDACTED]"
    assert safe["raw_query"]["length"] == 4
    assert "????" not in str(safe)


def test_trip_lifecycle_and_end_event() -> None:
    trip = TripContext(trip_id="trip-1", vehicle_id="vehicle-1", status="in_progress")
    with patch("app.api.create_trip", AsyncMock(return_value=trip)), patch(
        "app.api.end_trip", AsyncMock(return_value=trip.model_copy(update={"status": "completed"}))
    ), patch("app.api.persist_with_fallback", AsyncMock(return_value=type("R", (), {"mode": "memory", "inserted": True})())):
        created = client.post("/api/v1/data/trips", json=trip.model_dump(mode="json"))
        ended = client.post("/api/v1/data/trips/trip-1/end", json={"status": "completed"})

    assert created.status_code == 202
    assert ended.status_code == 202
    assert ended.json()["status"] == "completed"


def test_media_upload_routes_raw_and_redacted_buckets() -> None:
    result = type("Result", (), {"mode": "memory", "inserted": True})()
    with patch("app.api.persist_with_fallback", AsyncMock(return_value=result)):
        raw = client.post(
            "/api/v1/data/media/upload",
            json={"asset_type": "audio", "content_type": "audio/wav", "consent_id": "consent-1", "trip_id": "trip-1"},
        )
        redacted = client.post(
            "/api/v1/data/media/upload",
            json={"asset_type": "image", "content_type": "image/jpeg", "redacted": True},
        )

    assert raw.status_code == 202
    assert raw.json()["asset"]["bucket"] == "vehicle-raw"
    assert redacted.status_code == 202
    assert redacted.json()["asset"]["bucket"] == "vehicle-redacted"


def test_event_query_accepts_trip_session_and_time_filters() -> None:
    event = DataEvent(event_type="vehicle.state.snapshot", trace_id="trace-q", trip_id="trip-1", session_id="session-1")
    with patch("app.api.query_events", AsyncMock(return_value=[event.model_dump(mode="json")])):
        response = client.get("/api/v1/data/events?trip_id=trip-1&session_id=session-1&limit=10")

    assert response.status_code == 200
    assert response.json()[0]["trip_id"] == "trip-1"
