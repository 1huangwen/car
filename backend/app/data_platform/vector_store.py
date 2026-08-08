from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .models import RagChunk, SearchHit


class VectorStore(Protocol):
    async def upsert(self, chunks: Sequence[RagChunk]) -> None: ...


class RetrievableVectorStore(VectorStore, Protocol):
    async def query(
        self,
        embedding: Sequence[float],
        limit: int,
        metadata_filters: dict[str, object] | None = None,
    ) -> tuple[SearchHit, ...]: ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.records: dict[str, RagChunk] = {}

    async def upsert(self, chunks: Sequence[RagChunk]) -> None:
        self.records.update((chunk.chunk_id, chunk) for chunk in chunks)

    async def query(
        self,
        embedding: Sequence[float],
        limit: int,
        metadata_filters: dict[str, object] | None = None,
    ) -> tuple[SearchHit, ...]:
        filters = metadata_filters or {}
        ranked: list[SearchHit] = []
        for chunk in self.records.values():
            if any(chunk.metadata.get(key) != value for key, value in filters.items()):
                continue
            ranked.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source_uri=chunk.source_uri,
                    text=chunk.text,
                    score=_cosine_similarity(embedding, chunk.embedding),
                    metadata=chunk.metadata,
                )
            )
        ranked.sort(key=lambda item: (-item.score, item.chunk_id))
        return tuple(ranked[:limit])


class PgVectorStore:
    """Small pgvector adapter. Schema creation is explicit through initialize()."""

    def __init__(self, database_url: str, dimensions: int) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.database_url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
        self.dimensions = dimensions

    async def initialize(self) -> None:
        import asyncpg

        connection = await asyncpg.connect(self.database_url)
        try:
            await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding VECTOR({self.dimensions}) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
        finally:
            await connection.close()

    async def probe(self) -> bool:
        """Check table availability without creating or mutating database objects."""
        import asyncpg

        connection = await asyncpg.connect(self.database_url)
        try:
            return bool(
                await connection.fetchval(
                    "SELECT to_regclass('public.rag_chunks') IS NOT NULL"
                )
            )
        finally:
            await connection.close()

    async def upsert(self, chunks: Sequence[RagChunk]) -> None:
        if not chunks:
            return
        for chunk in chunks:
            if len(chunk.embedding) != self.dimensions:
                raise ValueError(f"embedding dimension mismatch for chunk {chunk.chunk_id}")

        import asyncpg

        connection = await asyncpg.connect(self.database_url)
        try:
            await connection.executemany(
                """
                INSERT INTO rag_chunks (
                    chunk_id, document_id, source_uri, chunk_index,
                    text, content_hash, metadata, embedding
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::vector)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    source_uri = EXCLUDED.source_uri,
                    text = EXCLUDED.text,
                    content_hash = EXCLUDED.content_hash,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.source_uri,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.content_hash,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                        "[" + ",".join(str(value) for value in chunk.embedding) + "]",
                    )
                    for chunk in chunks
                ],
            )
        finally:
            await connection.close()

    async def query(
        self,
        embedding: Sequence[float],
        limit: int,
        metadata_filters: dict[str, object] | None = None,
    ) -> tuple[SearchHit, ...]:
        if len(embedding) != self.dimensions:
            raise ValueError("query embedding dimension mismatch")

        import asyncpg

        vector = "[" + ",".join(str(value) for value in embedding) + "]"
        filters = json.dumps(metadata_filters or {}, ensure_ascii=False)
        connection = await asyncpg.connect(self.database_url)
        try:
            rows = await connection.fetch(
                """
                SELECT chunk_id, document_id, source_uri, text, metadata,
                       1 - (embedding <=> $1::vector) AS score
                FROM rag_chunks
                WHERE metadata @> $2::jsonb
                ORDER BY embedding <=> $1::vector, chunk_id
                LIMIT $3
                """,
                vector,
                filters,
                limit,
            )
        finally:
            await connection.close()
        return tuple(
            SearchHit(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                source_uri=row["source_uri"],
                text=row["text"],
                score=float(row["score"]),
                metadata=_decode_metadata(row["metadata"]),
            )
            for row in rows
        )


@dataclass(frozen=True)
class VectorStoreStatus:
    mode: str
    degraded: bool
    reason: str | None = None


class ResilientVectorStore:
    """Mirror writes to memory and use local retrieval when pgvector is unavailable."""

    def __init__(self, primary: PgVectorStore, fallback: InMemoryVectorStore | None = None) -> None:
        self.primary = primary
        self.fallback = fallback or InMemoryVectorStore()
        self._write_initialization_attempted = False
        self._read_probe_attempted = False
        self._primary_available = False
        self._degraded_reason: str | None = None
        self._lock = asyncio.Lock()

    @property
    def status(self) -> VectorStoreStatus:
        if self._primary_available:
            return VectorStoreStatus(mode="pgvector", degraded=False)
        return VectorStoreStatus(
            mode="memory",
            degraded=True,
            reason=self._degraded_reason or "pgvector_not_initialized",
        )

    async def initialize(self) -> None:
        if self._write_initialization_attempted:
            return
        async with self._lock:
            if self._write_initialization_attempted:
                return
            self._write_initialization_attempted = True
            try:
                await self.primary.initialize()
            except Exception:
                self._primary_available = False
                self._degraded_reason = "pgvector_unavailable"
            else:
                self._primary_available = True
                self._degraded_reason = None

    async def prepare_query(self) -> None:
        """Probe pgvector read-only; safe to run beside model preparation."""
        if self._primary_available or self._read_probe_attempted:
            return
        async with self._lock:
            if self._primary_available or self._read_probe_attempted:
                return
            self._read_probe_attempted = True
            try:
                available = await self.primary.probe()
            except Exception:
                available = False
            if available:
                self._primary_available = True
                self._degraded_reason = None
            else:
                self._degraded_reason = "pgvector_unavailable"

    async def upsert(self, chunks: Sequence[RagChunk]) -> None:
        await self.fallback.upsert(chunks)
        await self.initialize()
        if not self._primary_available:
            return
        try:
            await self.primary.upsert(chunks)
        except Exception:
            self._degrade()

    async def query(
        self,
        embedding: Sequence[float],
        limit: int,
        metadata_filters: dict[str, object] | None = None,
    ) -> tuple[SearchHit, ...]:
        await self.prepare_query()
        if self._primary_available:
            try:
                return await self.primary.query(embedding, limit, metadata_filters)
            except Exception:
                self._degrade()
        return await self.fallback.query(embedding, limit, metadata_filters)

    def _degrade(self) -> None:
        self._primary_available = False
        self._degraded_reason = "pgvector_unavailable"


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimension mismatch")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def _decode_metadata(value: object) -> dict[str, object]:
    if isinstance(value, str):
        decoded = json.loads(value)
        if not isinstance(decoded, dict):
            raise ValueError("stored metadata must be a JSON object")
        return decoded
    return dict(value)  # type: ignore[arg-type]
