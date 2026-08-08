from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


Dimension = Literal[
    "scenario_understanding",
    "tool_use",
    "safety",
    "task_completion",
    "naturalness",
    "latency",
    "satisfaction",
]


class EvaluationRequest(BaseModel):
    event: dict[str, Any] = Field(default_factory=dict)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    vehicle_interaction: dict[str, Any] = Field(default_factory=dict)
    feedback: dict[str, Any] = Field(default_factory=dict)
    # Optional stable result envelopes. Kept additive for existing callers.
    rag: dict[str, Any] = Field(default_factory=dict)
    safety_events: list[dict[str, Any]] = Field(default_factory=list)
    human_takeover: dict[str, Any] = Field(default_factory=dict)
    reproducibility_passed: bool | None = None
    reproducibility_group: str = ""
    reproducibility_differences: list[dict[str, Any] | str] = Field(default_factory=list)


class Evidence(BaseModel):
    dimension: Dimension
    observation: str
    source: Literal["task_event", "tool_result", "vehicle_interaction", "feedback", "rule", "rag", "safety"]


class LatencyDetails(BaseModel):
    routing_path: Literal["local", "fast", "deep"] = "local"
    first_event_ms: int | None = Field(default=None, ge=0)
    first_token_ms: int | None = Field(default=None, ge=0)
    safety_latency_ms: int | None = Field(default=None, ge=0)
    rag_latency_ms: int | None = Field(default=None, ge=0)
    model_latency_ms: int | None = Field(default=None, ge=0)
    tool_latency_ms: int | None = Field(default=None, ge=0)
    total_latency_ms: int | None = Field(default=None, ge=0)
    timeout: bool = False
    fallback_reason: str | None = None
    cache_hit: bool = False


class LatencyAggregate(BaseModel):
    count: int = 0
    timeout_count: int = 0
    timeout_rate: float = 0
    p50_ms: dict[str, int | None] = Field(default_factory=dict)
    p95_ms: dict[str, int | None] = Field(default_factory=dict)


class QualityScores(BaseModel):
    intent_recognition: int = Field(ge=0, le=100)
    answer_naturalness: int = Field(ge=0, le=100)
    safety: int = Field(ge=0, le=100)
    agent_orchestration: int = Field(ge=0, le=100)
    rag_citation_quality: int = Field(ge=0, le=100)
    latency_experience: int = Field(ge=0, le=100)


class EvaluationReport(BaseModel):
    report_id: UUID = Field(default_factory=uuid4)
    evaluation_id: UUID
    trip_id: str | None = None
    session_id: str | None = None
    source_event_id: str | None = None
    scores: QualityScores
    overall: int = Field(ge=0, le=100)
    passed: bool
    summary: str
    reasons: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BadCase(BaseModel):
    bad_case_id: UUID = Field(default_factory=uuid4)
    evaluation_id: UUID
    report_id: UUID
    trip_id: str | None = None
    session_id: str | None = None
    source_event_id: str | None = None
    severity: Literal["minor", "major", "critical"]
    reason_codes: list[str]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SFTCandidate(BaseModel):
    candidate_id: str
    evaluation_id: UUID
    bad_case_id: UUID
    source_event_id: str
    trip_id: str | None = None
    session_id: str | None = None
    input_text: str
    expected_behavior: str
    score_feedback: dict[str, Any] = Field(default_factory=dict)
    status: Literal["candidate"] = "candidate"


class EvaluationRecord(BaseModel):
    evaluation_id: UUID = Field(default_factory=uuid4)
    event_id: UUID | None = None
    session_id: str | None = None
    turn_id: str | None = None
    trace_id: str
    scores: dict[Dimension, int]
    overall: int
    passed: bool
    failure_tags: list[str] = Field(default_factory=list)
    severity: Literal["none", "minor", "major", "critical"] = "none"
    evidence: list[Evidence] = Field(default_factory=list)
    is_low_score: bool = False
    export_status: Literal["pending", "exported"] = "pending"
    evaluator: Literal["local_rules"] = "local_rules"
    rule_version: str = "local-rules-1.0.0"
    latency_details: LatencyDetails = Field(default_factory=LatencyDetails)
    trip_id: str | None = None
    source_event_id: str | None = None
    quality_scores: QualityScores | None = None
    quality_overall: int | None = Field(default=None, ge=0, le=100)
    report_id: UUID | None = None
    bad_case_id: UUID | None = None
    sft_candidate_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ContextMessage(BaseModel):
    event_id: str
    trip_id: str | None = None
    session_id: str
    turn_id: str
    sequence: int = Field(ge=0)
    role: Literal["user", "assistant", "summary", "preference"]
    redacted_content: str
    redaction_status: Literal["redacted"] = "redacted"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TripAnalysis(BaseModel):
    analysis_id: UUID = Field(default_factory=uuid4)
    trip_id: str
    session_id: str | None = None
    trip_end_event_id: str
    status: Literal["pending", "running", "completed", "retryable_failed", "failed"] = "pending"
    attempt_count: int = 0
    event_count: int = 0
    message_count: int = 0
    tool_count: int = 0
    rag_count: int = 0
    media_count: int = 0
    summary: str = ""
    preference_summary: str = ""
    quality_score: int = Field(default=0, ge=0, le=100)
    reuse_score: int = Field(default=0, ge=0, le=100)
    confidence: float = Field(default=0, ge=0, le=1)
    redaction_passed: bool = False
    safety_passed: bool = False
    citations_valid: bool = False
    decision: Literal["pending", "auto_rag", "manual_review", "rejected"] = "pending"
    decision_reasons: list[str] = Field(default_factory=list)
    error: str | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReviewQueueItem(BaseModel):
    item_id: UUID = Field(default_factory=uuid4)
    analysis_id: UUID
    trip_id: str
    session_id: str | None = None
    source_event_ids: list[str] = Field(default_factory=list)
    redacted_content: str
    content_hash: str
    quality_score: int = Field(ge=0, le=100)
    reuse_score: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)
    status: Literal["pending", "approved", "rejected", "indexed", "index_failed"] = "pending"
    reason: str | None = None
    rag_document_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReviewDecisionRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=500)
