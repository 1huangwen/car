from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .orchestration.models import PassengerEvent, RoadEvent, RobotaxiState, ServicePlan


class AssetRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: UUID = Field(default_factory=uuid4)
    asset_type: Literal["audio", "image", "video", "file"]
    bucket: str = Field(min_length=3, max_length=63)
    object_key: str = Field(min_length=1, max_length=1024)
    content_hash: str | None = None
    content_size: int | None = Field(default=None, ge=0)
    content_type: str | None = None
    capture_time: datetime | None = None
    redaction_status: Literal["not_required", "pending", "redacted", "failed"] = "pending"

    @model_validator(mode="after")
    def validate_object_key(self) -> "AssetRef":
        parts = self.object_key.replace("\\", "/").split("/")
        if self.object_key.startswith("/") or ".." in parts:
            raise ValueError("object_key must stay within its MinIO bucket")
        if self.redaction_status == "failed" and not self.content_hash:
            raise ValueError("failed redaction requires content_hash for quarantine tracking")
        return self


class PrivacyMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contains_audio: bool = False
    contains_image: bool = False
    contains_video: bool = False
    contains_location: bool = False
    redaction_status: Literal["not_required", "pending", "redacted", "failed"] = "not_required"
    redaction_version: str | None = None


class DataEvent(BaseModel):
    """Public event model compatible with contracts/events/task-events.schema.json."""

    model_config = ConfigDict(extra="allow")

    event_id: UUID = Field(default_factory=uuid4)
    event_type: str = Field(min_length=1, max_length=200)
    event_version: int = Field(default=1, ge=1)
    task_id: str | None = None
    trace_id: str = Field(min_length=1, max_length=200)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any] = Field(default_factory=dict)
    vehicle_id: str | None = None
    device_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    trip_id: str | None = None
    request_id: str | None = None
    model_name: str | None = Field(default=None, max_length=200)
    tool_name: str | None = Field(default=None, max_length=200)
    routing_mode: str = Field(default="unknown", max_length=100)
    first_event_ms: int | None = Field(default=None, ge=0)
    first_token_ms: int | None = Field(default=None, ge=0)
    safety_latency_ms: int | None = Field(default=None, ge=0)
    rag_latency_ms: int | None = Field(default=None, ge=0)
    model_latency_ms: int | None = Field(default=None, ge=0)
    tool_latency_ms: int | None = Field(default=None, ge=0)
    total_latency_ms: int | None = Field(default=None, ge=0)
    cache_hit: bool = False
    timeout: bool = False
    fallback_reason: str | None = Field(default=None, max_length=200)
    category: Literal[
        "voice", "image", "video", "vehicle", "tool_call", "user_action",
        "robotaxi", "safety", "system"
    ] | None = None
    classification: Literal[
        "PUBLIC", "INTERNAL", "PERSONAL", "SENSITIVE_PERSONAL", "SAFETY_CRITICAL"
    ] = "INTERNAL"
    priority: Literal["low", "normal", "high", "critical"] = "normal"
    consent_id: str | None = None
    privacy: PrivacyMetadata = Field(default_factory=PrivacyMetadata)
    assets: list[AssetRef] = Field(default_factory=list)
    service_plan: tuple[ServicePlan, ...] = ()
    robotaxi: RobotaxiState | None = None
    passenger_events: tuple[PassengerEvent, ...] = ()
    road_events: tuple[RoadEvent, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def infer_category_and_privacy(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        event_type = str(values.get("event_type", ""))
        category = values.get("category") or event_type.split(".", 1)[0]
        if category not in {"voice", "image", "video", "vehicle", "tool_call", "user_action", "robotaxi", "safety", "system"}:
            category = "system"
        values["category"] = category
        privacy = dict(values.get("privacy") or {})
        assets = values.get("assets") or []
        asset_flags = {"audio": "contains_audio", "image": "contains_image", "video": "contains_video"}
        for asset in assets:
            asset_type = asset.get("asset_type") if isinstance(asset, dict) else getattr(asset, "asset_type", None)
            flag = asset_flags.get(asset_type)
            if flag:
                if privacy.get(flag) is False:
                    raise ValueError(f"privacy.{flag} must be true when {asset_type} asset is attached")
                privacy[flag] = True
        values["privacy"] = privacy
        if "classification" not in values:
            values["classification"] = "SAFETY_CRITICAL" if category in {"robotaxi", "safety"} else (
                "SENSITIVE_PERSONAL" if category in {"voice", "image", "video"} else "INTERNAL"
            )
        return values

    @model_validator(mode="after")
    def validate_privacy(self) -> "DataEvent":
        media_attached = any(asset.asset_type in {"audio", "image", "video"} for asset in self.assets)
        raw_media = any(asset.redaction_status != "redacted" for asset in self.assets if asset.asset_type in {"audio", "image", "video"})
        if media_attached and raw_media and not self.consent_id:
            raise ValueError("consent_id required for non-redacted media assets")
        if self.category in {"robotaxi", "safety"} and self.classification != "SAFETY_CRITICAL":
            raise ValueError("robotaxi and safety events must be SAFETY_CRITICAL")
        return self


class TripEndRequest(BaseModel):
    ended_at: datetime | None = None
    status: Literal["completed", "cancelled"] = "completed"


class MediaUploadRequest(BaseModel):
    asset_type: Literal["file", "audio", "image", "video"]
    content_type: str | None = Field(default=None, max_length=200)
    content_size: int | None = Field(default=None, ge=0)
    trip_id: str | None = Field(default=None, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)
    consent_id: str | None = Field(default=None, max_length=200)
    redacted: bool = False
    object_key: str | None = Field(default=None, max_length=1024)
