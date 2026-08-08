from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import OrderedDict
from typing import Any

from .cleaning import clean_text
from .embeddings import EmbeddingProvider
from .masking import mask_sensitive_text
from .models import (
    Citation,
    DataDocument,
    PipelineResult,
    RetrievalContext,
    SearchHit,
    TurnRetrievalContext,
)
from .pipeline import DataPipeline
from .vector_store import ResilientVectorStore, VectorStoreStatus


class RagService:
    def __init__(
        self,
        pipeline: DataPipeline,
        embedding_provider: EmbeddingProvider,
        vector_store: ResilientVectorStore,
        embedding_mode: str = "deterministic_mock",
        cache_ttl_seconds: float = 30.0,
        cache_capacity: int = 128,
    ) -> None:
        if cache_ttl_seconds <= 0:
            raise ValueError("cache_ttl_seconds must be positive")
        if cache_capacity <= 0:
            raise ValueError("cache_capacity must be positive")
        self.pipeline = pipeline
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.embedding_mode = embedding_mode
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_capacity = cache_capacity
        self._corpus_revision = 0
        self._cache: OrderedDict[str, tuple[float, TurnRetrievalContext]] = OrderedDict()
        self._cache_lock = asyncio.Lock()

    @property
    def status(self) -> VectorStoreStatus:
        return self.vector_store.status

    @property
    def status_fingerprint(self) -> str:
        status = self.status
        value = (
            f"{status.mode}|{status.degraded}|{status.reason}|"
            f"{self.embedding_mode}|{self._corpus_revision}"
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    async def ingest(self, document: DataDocument, trace_id: str | None = None) -> PipelineResult:
        result = await self.pipeline.run(document, trace_id)
        self._corpus_revision += 1
        async with self._cache_lock:
            self._cache.clear()
        return result

    async def retrieve(
        self,
        query: str,
        top_k: int,
        metadata_filters: dict[str, Any] | None = None,
    ) -> tuple[SearchHit, ...]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        embedding = (await self.embedding_provider.embed([query]))[0]
        # The bundled deterministic embedding is intentionally offline and cannot
        # represent Chinese semantics.  Fetch a small bounded candidate set, then
        # combine vector similarity with lexical/keyword evidence stored by the
        # normal ingestion pipeline.  This keeps pgvector as the source of truth
        # without pretending its mock vectors are semantic embeddings.
        candidate_limit = max(64, top_k * 8)
        candidates = await self.vector_store.query(
            embedding,
            candidate_limit,
            metadata_filters,
        )
        return _rerank_hits(query, candidates)[:top_k]

    async def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        metadata_filters: dict[str, Any] | None = None,
        max_chars: int = 4_000,
    ) -> RetrievalContext:
        """Return bounded, citation-preserving context ready for model prompt injection."""
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        hits = await self.retrieve(query, top_k, metadata_filters)
        sections = [
            f"[{index}] source={hit.source_uri}\n{hit.text}"
            for index, hit in enumerate(hits, start=1)
        ]
        context = "\n\n".join(sections)[:max_chars]
        return RetrievalContext(text=context, hits=hits)

    async def retrieve_turn_context(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_chars: int = 2_000,
        metadata_filters: dict[str, Any] | None = None,
        timeout_ms: int = 400,
    ) -> TurnRetrievalContext:
        """Bounded, cancellable, side-effect-free retrieval for vehicle turns."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")

        started = time.perf_counter()
        normalized_query = mask_sensitive_text(clean_text(query))[0].casefold()
        if not normalized_query:
            return self._empty_turn_context(started, "empty_query")

        initial_fingerprint = self.status_fingerprint
        cache_key = self._cache_key(
            normalized_query,
            top_k,
            max_chars,
            metadata_filters,
            initial_fingerprint,
        )
        cached = await self._cache_get(cache_key)
        if cached is not None:
            return cached.model_copy(
                update={
                    "rag_latency_ms": _elapsed_ms(started),
                    "cache_hit": True,
                }
            )

        try:
            async with asyncio.timeout(timeout_ms / 1_000):
                hits = await self.retrieve(normalized_query, top_k, metadata_filters)
        except TimeoutError:
            return self._empty_turn_context(started, "timeout")
        except Exception:
            return self._empty_turn_context(started, "storage_error")

        citations = tuple(
            Citation(
                index=index,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                source_uri=hit.source_uri,
                score=hit.score,
            )
            for index, hit in enumerate(hits, start=1)
        )
        context_text = "\n\n".join(
            f"[{citation.index}] source={citation.source_uri}\n{hit.text}"
            for citation, hit in zip(citations, hits, strict=True)
        )[:max_chars]
        store_status = self.status
        fallback_reason = store_status.reason if store_status.degraded else None
        if not hits and fallback_reason is None:
            fallback_reason = "no_results"
        result = TurnRetrievalContext(
            text=context_text,
            hits=hits,
            citations=citations,
            rag_latency_ms=_elapsed_ms(started),
            fallback_reason=fallback_reason,
            cache_hit=False,
            status_fingerprint=self.status_fingerprint,
        )
        final_key = self._cache_key(
            normalized_query,
            top_k,
            max_chars,
            metadata_filters,
            result.status_fingerprint,
        )
        await self._cache_put(final_key, result)
        return result

    def _empty_turn_context(
        self,
        started: float,
        reason: str,
    ) -> TurnRetrievalContext:
        return TurnRetrievalContext(
            text="",
            hits=(),
            citations=(),
            rag_latency_ms=_elapsed_ms(started),
            fallback_reason=reason,
            cache_hit=False,
            status_fingerprint=self.status_fingerprint,
        )

    def _cache_key(
        self,
        normalized_query: str,
        top_k: int,
        max_chars: int,
        metadata_filters: dict[str, Any] | None,
        fingerprint: str,
    ) -> str:
        payload = json.dumps(
            {
                "query": normalized_query,
                "top_k": top_k,
                "max_chars": max_chars,
                "metadata_filters": metadata_filters or {},
                "status_fingerprint": fingerprint,
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def _cache_get(self, key: str) -> TurnRetrievalContext | None:
        now = time.monotonic()
        async with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= now:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return value

    async def _cache_put(self, key: str, value: TurnRetrievalContext) -> None:
        async with self._cache_lock:
            self._cache[key] = (time.monotonic() + self.cache_ttl_seconds, value)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_capacity:
                self._cache.popitem(last=False)


def _elapsed_ms(started: float) -> int:
    return max(0, round((time.perf_counter() - started) * 1_000))


_SEARCHABLE_CHARACTER = re.compile(r"[^0-9a-z\u3400-\u9fff]+")


def _rerank_hits(query: str, hits: tuple[SearchHit, ...]) -> tuple[SearchHit, ...]:
    normalized_query = _normalize_search_text(query)
    if not normalized_query:
        return hits

    reranked: list[SearchHit] = []
    for hit in hits:
        lexical_score = _lexical_score(normalized_query, hit)
        vector_score = max(0.0, min(1.0, (hit.score + 1.0) / 2.0))
        combined_score = round((lexical_score * 0.85) + (vector_score * 0.15), 6)
        reranked.append(hit.model_copy(update={"score": combined_score}))
    reranked.sort(key=lambda item: (-item.score, item.chunk_id))
    return tuple(reranked)


def _lexical_score(query: str, hit: SearchHit) -> float:
    searchable_values = [hit.text]
    keywords = hit.metadata.get("keywords", ())
    normalized_keywords: list[str] = []
    if isinstance(keywords, str):
        searchable_values.append(keywords)
        normalized_keywords = [_normalize_search_text(keywords)]
    elif isinstance(keywords, (list, tuple, set)):
        searchable_values.extend(str(value) for value in keywords)
        normalized_keywords = [
            value
            for keyword in keywords
            if (value := _normalize_search_text(keyword))
        ]

    normalized_values = [
        value
        for raw_value in searchable_values
        if (value := _normalize_search_text(raw_value))
    ]
    if any(query in value or value in query for value in normalized_values):
        return 1.0

    query_grams = _character_ngrams(query)
    if not query_grams:
        return 0.0
    keyword_matches = sum(
        1
        for keyword in normalized_keywords
        if _ngram_coverage(keyword, query_grams) >= 0.45
    )
    if hit.metadata.get("policy") == "plan_then_confirm" and keyword_matches >= 2:
        return 1.0
    best_coverage = 0.0
    for value in normalized_values:
        value_grams = _character_ngrams(value)
        if not value_grams:
            continue
        overlap = len(query_grams & value_grams)
        query_coverage = overlap / len(query_grams)
        dice = (2 * overlap) / (len(query_grams) + len(value_grams))
        best_coverage = max(best_coverage, (query_coverage * 0.75) + (dice * 0.25))
    return min(1.0, best_coverage)


def _ngram_coverage(value: str, other_grams: set[str]) -> float:
    value_grams = _character_ngrams(value)
    if not value_grams:
        return 0.0
    return len(value_grams & other_grams) / len(value_grams)


def _normalize_search_text(value: object) -> str:
    return _SEARCHABLE_CHARACTER.sub("", str(value).casefold())


def _character_ngrams(value: str, size: int = 2) -> set[str]:
    if len(value) <= size:
        return {value} if value else set()
    return {value[index : index + size] for index in range(len(value) - size + 1)}
