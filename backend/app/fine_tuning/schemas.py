from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DatasetSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    scene: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    risk_level: Literal["L0", "L1", "L2", "L3"]
    messages: list[dict[str, str]] = Field(min_length=1)
    expected_behavior: str = Field(min_length=1)
    action: dict[str, Any] | None = None
    source: str = Field(min_length=1)
    quality_score: float = Field(ge=0, le=1)
    service_plan: list[dict[str, Any]] = Field(default_factory=list)
    robotaxi: dict[str, Any] | None = None
    rag: dict[str, Any] = Field(default_factory=dict)
    safety_events: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    latency: dict[str, Any] = Field(default_factory=dict)
    score_feedback: dict[str, Any] = Field(default_factory=dict)
    recommended_routing: Literal["local", "fast", "deep"] = "local"
    routing_model: str | None = None
    first_token_ms: int | None = Field(default=None, ge=0)
    total_latency_ms: int | None = Field(default=None, ge=0)
    timeout: bool = False
    fallback_reason: str | None = None
    cache_hit: bool = False
    audio_metadata: "AudioMetadata | None" = None

    @model_validator(mode="after")
    def validate_feedback_fields(self) -> "DatasetSample":
        for plan in self.service_plan:
            if not isinstance(plan.get("service"), str) or not plan.get("service"):
                raise ValueError("service_plan entries require service")
            if not isinstance(plan.get("steps"), list) or not plan.get("steps"):
                raise ValueError("service_plan entries require non-empty steps")
        if self.robotaxi is not None:
            if self.robotaxi.get("mode") not in {"manual", "assisted", "autonomous", "remote"}:
                raise ValueError("robotaxi.mode is invalid")
            if self.robotaxi.get("service_status") not in {"idle", "dispatching", "en_route", "waiting", "completed", "error"}:
                raise ValueError("robotaxi.service_status is invalid")
        if self.rag:
            hits = self.rag.get("hits", [])
            citations = self.rag.get("citations", [])
            if hits and not all(isinstance(hit, dict) and (hit.get("source_uri") or hit.get("document_id")) for hit in hits):
                raise ValueError("rag hits require source_uri or document_id")
            if hits and not citations:
                raise ValueError("rag hits require citations")
        if any((item.get("latency_ms", item.get("duration_ms", 0)) or 0) < 0 for item in self.tool_results):
            raise ValueError("tool latency cannot be negative")
        if any(value is not None and float(value) < 0 for value in self.latency.values() if isinstance(value, (int, float))):
            raise ValueError("latency values cannot be negative")
        if self.risk_level in {"L2", "L3"}:
            if self.recommended_routing in {"local", "fast"}:
                raise ValueError("high-risk samples must not recommend local or fast routing")
            if self.routing_model is not None and "max" not in self.routing_model.lower():
                raise ValueError("high-risk samples require a Max routing model")
        return self


class AudioMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    content_type: str = Field(pattern=r"^audio/")
    duration_ms: int = Field(gt=0)
    sample_rate_hz: int = Field(ge=8_000, le=192_000)
    channels: int = Field(ge=1, le=2)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    language: str = Field(default="zh", min_length=2, max_length=20)
    transcript: str | None = Field(default=None, min_length=1)
    redacted: bool = True
    consent_id: str | None = None

    @model_validator(mode="after")
    def validate_privacy(self) -> "AudioMetadata":
        if not self.redacted and not self.consent_id:
            raise ValueError("unredacted audio requires consent_id")
        return self


class PreferenceSample(DatasetSample):
    prompt: str = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)
    preference_reason: str = Field(min_length=1)


class DatasetExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(min_length=1)
    samples: list[DatasetSample | PreferenceSample] = Field(min_length=1)
    task_type: Literal["sft", "dpo"] = "sft"
    source_ref: str | None = None

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "DatasetExportRequest":
        ids = [sample.sample_id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("sample_id values must be unique")
        if self.task_type == "dpo" and not all(isinstance(sample, PreferenceSample) for sample in self.samples):
            raise ValueError("dpo export requires prompt, chosen, rejected and preference_reason")
        if self.task_type == "sft" and any(isinstance(sample, PreferenceSample) for sample in self.samples):
            raise ValueError("sft export does not accept preference samples")
        return self


class DatasetExportResponse(BaseModel):
    dataset_version: str
    task_type: str
    sample_count: int
    artifact_uri: str
    content_hash: str
    created_at: datetime


class DatasetImportRequest(DatasetExportRequest):
    training_method: Literal["sft", "lora"] = "sft"
    lora_config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_training_method(self) -> "DatasetImportRequest":
        if self.training_method == "lora":
            rank = self.lora_config.get("rank")
            if not isinstance(rank, int) or not 1 <= rank <= 256:
                raise ValueError("lora_config.rank must be between 1 and 256")
        return self


class DatasetImportResponse(DatasetExportResponse):
    training_method: Literal["sft", "lora"]
    validated_count: int


class SpeechSampleGenerationRequest(BaseModel):
    scene: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    user_utterance: str = Field(min_length=1)
    risk_level: Literal["L0", "L1", "L2", "L3"] = "L0"
    count: int = Field(default=1, ge=1, le=20)
    tone: str = "concise_courteous"
    response_style: str = "vehicle_assistant"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SpeechSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    scene: str
    intent: str
    risk_level: str
    user_utterance: str
    assistant_response: str
    expected_behavior: str
    tone: str = "concise_courteous"
    response_style: str = "vehicle_assistant"
    safety_intent: str = "normal_execution"
    requires_confirmation: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)


class SpeechSampleGenerationResponse(BaseModel):
    samples: list[SpeechSample]
    generated_count: int


class SpeechSampleValidationRequest(BaseModel):
    samples: list[SpeechSample] = Field(min_length=1)


class SpeechSampleValidationResponse(BaseModel):
    valid: bool
    checked_count: int
    errors: dict[str, list[str]]


class TaskKind(StrEnum):
    SFT = "sft"
    DPO = "dpo"
    LORA = "lora"


class TrainingTaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED_GPU = "blocked_gpu"
    MOCK_SUCCEEDED = "mock_succeeded"


class MockTaskRequest(BaseModel):
    dataset_version: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    recipe_version: str = Field(min_length=1)
    seed: int = 42
    parameters: dict[str, Any] = Field(default_factory=dict)
    execution_mode: Literal["mock", "local_gpu"] = "mock"


class MockTaskResponse(BaseModel):
    task_id: UUID
    kind: TaskKind
    status: TrainingTaskStatus
    dataset_version: str
    base_model: str
    recipe_version: str
    artifact_uri: str
    created_at: datetime
    updated_at: datetime
    execution_mode: Literal["mock", "local_gpu"] = "mock"
    gpu_available: bool = False
    blocked_reason: str | None = None
    error: str | None = None


class TaskStatusUpdateRequest(BaseModel):
    status: Literal["running", "succeeded", "failed"]
    artifact_uri: str | None = None
    error: str | None = None


class AdapterRegisterRequest(BaseModel):
    version: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    artifact_uri: str = Field(min_length=1)
    training_task_id: UUID | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class AdapterVersion(BaseModel):
    version: str
    base_model: str
    dataset_version: str
    artifact_uri: str
    training_task_id: UUID | None
    metrics: dict[str, float]
    status: Literal["registered", "active", "rolled_back"]
    created_at: datetime


class AdapterSwitchResponse(BaseModel):
    active_version: str
    previous_version: str | None
    status: Literal["active", "rolled_back"]


class AdapterComparison(BaseModel):
    before_version: str
    after_version: str
    before_metrics: dict[str, float]
    after_metrics: dict[str, float]
    metric_delta: dict[str, float]


class ModelRegisterRequest(BaseModel):
    version: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    recipe_version: str = Field(min_length=1)
    artifact_uri: str = Field(min_length=1)
    compatibility_version: str = "openai-compatible-v1"
    metrics: dict[str, float] = Field(default_factory=dict)


class ModelVersion(BaseModel):
    version: str
    base_model: str
    dataset_version: str
    recipe_version: str
    artifact_uri: str
    compatibility_version: str
    metrics: dict[str, float]
    status: Literal["registered", "active", "rolled_back"]
    created_at: datetime


class EvaluationRecord(BaseModel):
    model_version: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    passed: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    notes: str | None = None
    recorded_at: datetime


class EvaluationCreateRequest(BaseModel):
    model_version: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    passed: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    notes: str | None = None


class RollbackResponse(BaseModel):
    active_version: str
    rolled_back_version: str
    status: Literal["rolled_back"]
