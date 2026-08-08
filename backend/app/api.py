from datetime import datetime, timezone, timedelta
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Response, status

from .config import get_settings
from .data_events import DataEvent, MediaUploadRequest, PrivacyMetadata, TripEndRequest
from .orchestration.models import TaskEvent
from .persistence import create_trip, end_trip, persist_with_fallback, query_events
from .public_contracts import MediaArtifact, TripContext

router = APIRouter(prefix="/api/v1/data", tags=["data"])


def _media_privacy(asset_type: str, redacted: bool) -> PrivacyMetadata:
    return PrivacyMetadata(
        contains_audio=asset_type == "audio",
        contains_image=asset_type == "image",
        contains_video=asset_type == "video",
        redaction_status="redacted" if redacted else "pending",
        redaction_version="local-v1" if redacted else None,
    )


@router.post("/events", response_model=DataEvent, status_code=status.HTTP_202_ACCEPTED)
async def ingest_event(event: DataEvent, response: Response) -> DataEvent:
    result = await persist_with_fallback(event)
    response.headers["X-Persistence-Mode"] = result.mode
    response.headers["X-Event-Inserted"] = str(result.inserted).lower()
    return event


@router.post("/trips", response_model=TripContext, status_code=status.HTTP_202_ACCEPTED)
async def start_trip(trip: TripContext) -> TripContext:
    return await create_trip(trip)


@router.post("/trips/{trip_id}/end", response_model=TripContext, status_code=status.HTTP_202_ACCEPTED)
async def finish_trip(trip_id: str, request: TripEndRequest | None = None) -> TripContext:
    request = request or TripEndRequest()
    ended_at = request.ended_at or datetime.now(timezone.utc)
    trip = await end_trip(trip_id, ended_at, request.status)
    if trip is None:
        raise HTTPException(status_code=404, detail="trip_not_found")
    event = DataEvent(
        event_type="trip.ended", trace_id=str(uuid4()), trip_id=trip_id,
        session_id=trip.session_id, category="vehicle", priority="high",
        payload={"status": request.status, "ended_at": ended_at.isoformat()},
    )
    await persist_with_fallback(event)
    return trip


@router.get("/events", response_model=list[DataEvent])
async def list_events(
    trip_id: str | None = None,
    session_id: str | None = None,
    occurred_from: datetime | None = Query(default=None),
    occurred_to: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[DataEvent]:
    rows = await query_events(trip_id, session_id, occurred_from, occurred_to, limit)
    return [DataEvent.model_validate(row) for row in rows]


@router.post("/media", response_model=MediaArtifact, status_code=status.HTTP_202_ACCEPTED)
async def register_media(
    artifact: MediaArtifact,
    response: Response,
    trip_id: str | None = None,
    session_id: str | None = None,
) -> MediaArtifact:
    asset = artifact.asset
    if asset.asset_type in {"audio", "image", "video"} and artifact.privacy.redaction_status != "redacted" and not artifact.consent_id:
        raise HTTPException(status_code=422, detail="consent_id required for raw media")
    settings = get_settings()
    bucket = settings.minio_redacted_bucket if artifact.privacy.redaction_status == "redacted" else settings.minio_raw_bucket
    asset = asset.model_copy(update={"bucket": bucket})
    retention_until = artifact.retention_until or datetime.now(timezone.utc) + timedelta(days=settings.media_metadata_ttl_days)
    normalized = MediaArtifact(asset=asset, consent_id=artifact.consent_id, privacy=artifact.privacy, retention_until=retention_until)
    event = DataEvent(
        event_type="media.registered", trace_id=str(uuid4()), trip_id=trip_id,
        session_id=session_id, category=("voice" if asset.asset_type == "audio" else asset.asset_type if asset.asset_type in {"image", "video"} else "system"),
        classification="SENSITIVE_PERSONAL" if asset.asset_type in {"audio", "image", "video"} else "INTERNAL",
        consent_id=artifact.consent_id, privacy=artifact.privacy, assets=[asset],
        payload={"retention_until": retention_until.isoformat()},
    )
    result = await persist_with_fallback(event)
    response.headers["X-Persistence-Mode"] = result.mode
    return normalized


@router.post("/media/upload", response_model=MediaArtifact, status_code=status.HTTP_202_ACCEPTED)
async def create_media_upload(request: MediaUploadRequest, response: Response) -> MediaArtifact:
    settings = get_settings()
    if request.asset_type in {"audio", "image", "video"} and not request.redacted and not request.consent_id:
        raise HTTPException(status_code=422, detail="consent_id required for raw media")
    suffix = request.content_type.split("/")[-1] if request.content_type else "bin"
    key = request.object_key or f"pending/{uuid4()}.{suffix}"
    artifact = MediaArtifact(
        asset={
            "asset_type": request.asset_type, "bucket": settings.minio_raw_bucket,
            "object_key": key, "content_type": request.content_type,
            "content_size": request.content_size,
            "redaction_status": "redacted" if request.redacted else "pending",
        },
        consent_id=request.consent_id, privacy=_media_privacy(request.asset_type, request.redacted),
        retention_until=datetime.now(timezone.utc) + timedelta(days=settings.media_metadata_ttl_days),
    )
    return await register_media(artifact, response, request.trip_id, request.session_id)


@router.post("/task-events", response_model=DataEvent, status_code=status.HTTP_202_ACCEPTED)
async def ingest_task_event(task_event: TaskEvent, response: Response) -> DataEvent:
    """???????Robotaxi???????????"""
    category = "safety" if task_event.passenger_events or task_event.road_events else (
        "robotaxi" if task_event.robotaxi is not None else "system"
    )
    event = DataEvent(
        event_id=task_event.event_id,
        event_type=task_event.event_type,
        event_version=task_event.event_version,
        task_id=str(task_event.task_id) if task_event.task_id else None,
        trace_id=task_event.trace_id,
        occurred_at=task_event.occurred_at,
        payload=task_event.payload,
        session_id=task_event.payload.get("session_id") if isinstance(task_event.payload.get("session_id"), str) else None,
        request_id=task_event.payload.get("request_id") if isinstance(task_event.payload.get("request_id"), str) else None,
        model_name=(task_event.payload.get("model") or {}).get("name") if isinstance(task_event.payload.get("model"), dict) else None,
        tool_name=task_event.payload.get("tool_name") if isinstance(task_event.payload.get("tool_name"), str) else None,
        routing_mode=task_event.routing_mode,
        first_event_ms=task_event.first_event_ms,
        first_token_ms=task_event.first_token_ms,
        safety_latency_ms=task_event.safety_latency_ms,
        rag_latency_ms=task_event.rag_latency_ms,
        model_latency_ms=task_event.model_latency_ms,
        tool_latency_ms=task_event.payload.get("tool_latency_ms") if isinstance(task_event.payload.get("tool_latency_ms"), int) else None,
        total_latency_ms=task_event.total_latency_ms,
        cache_hit=task_event.cache_hit,
        timeout=task_event.payload.get("timeout") is True or task_event.payload.get("status") in {"timeout", "timed_out"},
        fallback_reason=(task_event.payload.get("fallback_reason") if isinstance(task_event.payload.get("fallback_reason"), str) else (
            (task_event.payload.get("model") or {}).get("fallback_reason")
            if isinstance(task_event.payload.get("model"), dict) else None
        )),
        category=category,
        classification="SAFETY_CRITICAL" if category in {"robotaxi", "safety"} else "INTERNAL",
        service_plan=task_event.service_plan,
        robotaxi=task_event.robotaxi,
        passenger_events=task_event.passenger_events,
        road_events=task_event.road_events,
    )
    result = await persist_with_fallback(event)
    response.headers["X-Persistence-Mode"] = result.mode
    response.headers["X-Event-Inserted"] = str(result.inserted).lower()
    return event
