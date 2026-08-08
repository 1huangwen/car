from __future__ import annotations

from collections.abc import Awaitable, Callable
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .cleaning import clean_text
from .masking import mask_sensitive_text
from .models import DataDocument
from .retrieval import RagService


EventReader = Callable[..., Awaitable[list[dict[str, Any]]]]
Route = Literal["rag", "sft_candidate", "rejected"]


class SFTCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    source_event_id: str
    trip_id: str | None = None
    input_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_event_id: str
    trip_id: str | None = None
    route: Route
    reason: str
    content_hash: str | None = None
    document_id: str | None = None
    chunk_count: int = 0
    sft_candidate: SFTCandidate | None = None


class SyncResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    decisions: tuple[IngestionDecision, ...]
    rag_count: int
    sft_candidate_count: int
    rejected_count: int
    duplicate_count: int


class DataCenterIngestor:
    """Read data-center events, enforce privacy, then route to RAG or SFT."""

    def __init__(self, service: RagService, event_reader: EventReader) -> None:
        self.service = service
        self.event_reader = event_reader
        self._seen_hashes: set[str] = set()

    async def sync(
        self,
        *,
        trip_id: str | None = None,
        session_id: str | None = None,
        limit: int = 100,
    ) -> SyncResult:
        events = await self.event_reader(trip_id=trip_id, session_id=session_id, limit=limit)
        decisions: list[IngestionDecision] = []
        for event in events:
            decision = await self._process_event(event)
            decisions.append(decision)
        return SyncResult(
            decisions=tuple(decisions),
            rag_count=sum(item.route == "rag" for item in decisions),
            sft_candidate_count=sum(item.route == "sft_candidate" for item in decisions),
            rejected_count=sum(item.route == "rejected" for item in decisions),
            duplicate_count=sum(item.reason == "duplicate" for item in decisions),
        )

    async def _process_event(self, event: dict[str, Any]) -> IngestionDecision:
        event_id = str(event.get("event_id", ""))
        trip_id = event.get("trip_id")
        if not event_id:
            return IngestionDecision(source_event_id="unknown", trip_id=trip_id, route="rejected", reason="missing_event_id")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if event.get("is_test") is True or payload.get("is_test") is True:
            return IngestionDecision(source_event_id=event_id, trip_id=trip_id, route="rejected", reason="test_data_excluded")
        privacy_error = _privacy_error(event)
        if privacy_error:
            return IngestionDecision(source_event_id=event_id, trip_id=trip_id, route="rejected", reason=privacy_error)

        text = _extract_text(payload)
        if not text:
            return IngestionDecision(source_event_id=event_id, trip_id=trip_id, route="rejected", reason="no_text_content")
        cleaned = clean_text(text)
        masked, _ = mask_sensitive_text(cleaned)
        content_hash = sha256(masked.encode("utf-8")).hexdigest()
        if content_hash in self._seen_hashes:
            return IngestionDecision(source_event_id=event_id, trip_id=trip_id, route="rejected", reason="duplicate", content_hash=content_hash)
        self._seen_hashes.add(content_hash)

        route = _route_for(event, payload)
        metadata = {
            "source_event_id": event_id,
            "trip_id": trip_id,
            "session_id": event.get("session_id"),
            "event_type": event.get("event_type"),
            "classification": event.get("classification", "INTERNAL"),
            "content_hash": content_hash,
        }
        if route == "rag":
            result = await self.service.ingest(
                DataDocument(
                    document_id=f"event-{event_id}",
                    source_uri=f"data-event://{event_id}",
                    text=cleaned,
                    metadata=metadata,
                ),
                trace_id=str(event.get("trace_id", event_id)),
            )
            return IngestionDecision(
                source_event_id=event_id,
                trip_id=trip_id,
                route="rag",
                reason="ingested",
                content_hash=content_hash,
                document_id=result.document_id,
                chunk_count=len(result.chunks),
            )

        if route == "sft_candidate":
            candidate = SFTCandidate(
                candidate_id=f"sft-{content_hash[:16]}",
                source_event_id=event_id,
                trip_id=trip_id,
                input_text=masked,
                metadata=metadata,
            )
            return IngestionDecision(
                source_event_id=event_id,
                trip_id=trip_id,
                route=route,
                reason="sft_candidate",
                content_hash=content_hash,
                sft_candidate=candidate,
            )

        return IngestionDecision(source_event_id=event_id, trip_id=trip_id, route="rejected", reason="unclassified_route", content_hash=content_hash)


def _extract_text(payload: dict[str, Any]) -> str:
    for key in ("text", "transcript", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _route_for(event: dict[str, Any], payload: dict[str, Any]) -> Route:
    explicit = payload.get("route") or event.get("route")
    if explicit in {"rag", "sft_candidate"}:
        return explicit
    event_type = str(event.get("event_type", ""))
    if event_type.startswith(("knowledge.", "rag.")):
        return "rag"
    if event_type.startswith(("training.", "annotation.")):
        return "sft_candidate"
    return "rejected"


def _privacy_error(event: dict[str, Any]) -> str | None:
    assets = event.get("assets") if isinstance(event.get("assets"), list) else []
    for asset in assets:
        if not isinstance(asset, dict):
            return "invalid_media_metadata"
        asset_type = asset.get("asset_type")
        if asset_type in {"audio", "image", "video"} and asset.get("redaction_status") != "redacted":
            return "media_not_redacted"
        bucket = str(asset.get("bucket", "")).lower()
        if asset.get("redaction_status") == "redacted" and "raw" in bucket and "redact" not in bucket:
            return "redacted_media_in_raw_bucket"
    privacy = event.get("privacy") if isinstance(event.get("privacy"), dict) else {}
    if assets and privacy.get("redaction_status") in {"pending", "failed"}:
        return "privacy_not_redacted"
    return None
