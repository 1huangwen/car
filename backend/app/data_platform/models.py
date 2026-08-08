from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.orchestration.models import TaskEvent


class DataDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SensitiveMatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: str
    count: int = Field(gt=0)


class RagChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    source_uri: str
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: tuple[float, ...]


class PipelineResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    cleaned_text: str
    masked_text: str
    sensitive_matches: tuple[SensitiveMatch, ...]
    chunks: tuple[RagChunk, ...]
    events: tuple[TaskEvent, ...]


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    source_uri: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    hits: tuple[SearchHit, ...]


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=1)
    chunk_id: str
    document_id: str
    source_uri: str
    score: float


class TurnRetrievalContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    hits: tuple[SearchHit, ...]
    citations: tuple[Citation, ...]
    rag_latency_ms: int = Field(ge=0)
    fallback_reason: str | None = None
    cache_hit: bool = False
    status_fingerprint: str
