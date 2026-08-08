from __future__ import annotations

from typing import Any

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from app.config import get_settings
from app.persistence import query_events

from .embeddings import DeterministicEmbeddingProvider
from .ingestion import DataCenterIngestor, SyncResult
from .models import Citation, DataDocument, SearchHit, TurnRetrievalContext
from .pipeline import DataPipeline
from .retrieval import RagService
from .vector_store import PgVectorStore, ResilientVectorStore


class RagIngestRequest(DataDocument):
    trace_id: str | None = None


class RagIngestResponse(BaseModel):
    document_id: str
    chunk_count: int
    sensitive_match_count: int
    storage_mode: str
    degraded: bool
    degradation_reason: str | None


class RagQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    max_context_chars: int = Field(default=2_000, ge=100, le=8_000)
    timeout_ms: int = Field(default=400, ge=100, le=1_000)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)


class RagQueryResponse(BaseModel):
    hits: tuple[SearchHit, ...]
    citations: tuple[Citation, ...]
    context: str
    rag_latency_ms: int
    fallback_reason: str | None
    cache_hit: bool
    status_fingerprint: str
    storage_mode: str
    degraded: bool
    degradation_reason: str | None
    embedding_mode: str


class RagStatusResponse(BaseModel):
    storage_mode: str
    degraded: bool
    degradation_reason: str | None
    embedding_mode: str
    status_fingerprint: str
    cache_size: int


class RagSyncRequest(BaseModel):
    trip_id: str | None = None
    session_id: str | None = None
    limit: int = Field(default=100, ge=1, le=500)


def build_default_service() -> RagService:
    settings = get_settings()
    embedding_provider = DeterministicEmbeddingProvider(dimensions=8)
    vector_store = ResilientVectorStore(PgVectorStore(settings.database_url, dimensions=8))
    pipeline = DataPipeline(embedding_provider, vector_store)
    return RagService(pipeline, embedding_provider, vector_store)


def build_router(service: RagService, event_reader=query_events) -> APIRouter:
    router = APIRouter(prefix="/api/v1/rag", tags=["rag"])
    ingestor = DataCenterIngestor(service, event_reader)

    @router.post("/documents", response_model=RagIngestResponse, status_code=status.HTTP_201_CREATED)
    async def ingest_document(request: RagIngestRequest) -> RagIngestResponse:
        document = DataDocument.model_validate(request.model_dump(exclude={"trace_id"}))
        result = await service.ingest(document, request.trace_id)
        store_status = service.status
        return RagIngestResponse(
            document_id=result.document_id,
            chunk_count=len(result.chunks),
            sensitive_match_count=sum(match.count for match in result.sensitive_matches),
            storage_mode=store_status.mode,
            degraded=store_status.degraded,
            degradation_reason=store_status.reason,
        )

    @router.post("/query", response_model=RagQueryResponse)
    async def query_rag(request: RagQueryRequest) -> RagQueryResponse:
        retrieval_context = await service.retrieve_turn_context(
            request.query,
            top_k=request.top_k,
            max_chars=request.max_context_chars,
            metadata_filters=request.metadata_filters,
            timeout_ms=request.timeout_ms,
        )
        store_status = service.status
        return RagQueryResponse(
            hits=retrieval_context.hits,
            citations=retrieval_context.citations,
            context=retrieval_context.text,
            rag_latency_ms=retrieval_context.rag_latency_ms,
            fallback_reason=retrieval_context.fallback_reason,
            cache_hit=retrieval_context.cache_hit,
            status_fingerprint=retrieval_context.status_fingerprint,
            storage_mode=store_status.mode,
            degraded=store_status.degraded,
            degradation_reason=store_status.reason,
            embedding_mode=service.embedding_mode,
        )

    @router.post("/turn-context", response_model=TurnRetrievalContext)
    async def retrieve_turn_context(request: RagQueryRequest) -> TurnRetrievalContext:
        return await service.retrieve_turn_context(
            request.query,
            top_k=request.top_k,
            max_chars=request.max_context_chars,
            metadata_filters=request.metadata_filters,
            timeout_ms=request.timeout_ms,
        )

    @router.get("/status", response_model=RagStatusResponse)
    async def rag_status() -> RagStatusResponse:
        store_status = service.status
        return RagStatusResponse(
            storage_mode=store_status.mode,
            degraded=store_status.degraded,
            degradation_reason=store_status.reason,
            embedding_mode=service.embedding_mode,
            status_fingerprint=service.status_fingerprint,
            cache_size=service.cache_size,
        )

    @router.post("/sync", response_model=SyncResult)
    async def sync_data_center(request: RagSyncRequest) -> SyncResult:
        return await ingestor.sync(
            trip_id=request.trip_id,
            session_id=request.session_id,
            limit=request.limit,
        )

    return router


router = build_router(build_default_service())
