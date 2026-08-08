"""Stable public contracts shared across production pipeline boundaries.

This module is intentionally free of business services. Existing domain models
are re-exported where they already define the canonical wire shape.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from .data_events import AssetRef, DataEvent, PrivacyMetadata
from .data_platform.models import SensitiveMatch
from .evaluation.models import EvaluationRecord, EvaluationRequest
from .orchestration.models import StreamEvent, TaskFailure, ToolSpec


class TripContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trip_id: str = Field(min_length=1, max_length=200)
    vehicle_id: str = Field(min_length=1, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)
    status: Literal["requested", "assigned", "approaching", "in_progress", "completed", "cancelled"]
    origin: dict[str, Any] | None = None
    destination: dict[str, Any] | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None


class TripEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trip: TripContext
    event: DataEvent


class MediaArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset: AssetRef
    consent_id: str | None = None
    privacy: PrivacyMetadata = Field(default_factory=PrivacyMetadata)
    retention_until: datetime | None = None


class CleaningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=200)
    text: str
    language: str = Field(default="zh-CN", min_length=2, max_length=20)
    classification: Literal["PUBLIC", "INTERNAL", "PERSONAL", "SENSITIVE_PERSONAL", "SAFETY_CRITICAL"] = "INTERNAL"


class CleaningResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    status: Literal["cleaned", "rejected", "failed"] = "cleaned"
    cleaned_text: str
    masked_text: str
    sensitive_matches: tuple[SensitiveMatch, ...] = ()
    cleaning_version: str = "v1"


class EvaluationEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: EvaluationRequest
    result: EvaluationRecord | None = None


class MCPCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: UUID = Field(default_factory=uuid4)
    trace_id: str = Field(min_length=1, max_length=200)
    tool_name: str = Field(min_length=1, max_length=200)
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, max_length=200)
    deadline_ms: int = Field(default=30_000, gt=0)


class MCPResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: UUID
    status: Literal["completed", "failed", "denied", "timeout"]
    output: dict[str, Any] = Field(default_factory=dict)
    error: TaskFailure | None = None
    latency_ms: int | None = Field(default=None, ge=0)
    completed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


__all__ = [
    "AssetRef",
    "CleaningRequest",
    "CleaningResult",
    "DataEvent",
    "EvaluationEnvelope",
    "EvaluationRecord",
    "EvaluationRequest",
    "MCPCall",
    "MCPResult",
    "MediaArtifact",
    "PrivacyMetadata",
    "StreamEvent",
    "ToolSpec",
    "TripContext",
    "TripEvent",
]
