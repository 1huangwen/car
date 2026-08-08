from __future__ import annotations

from hashlib import sha256
from uuid import uuid4

from app.orchestration.models import TaskEvent

from .chunking import TextChunker
from .cleaning import clean_text
from .embeddings import EmbeddingProvider
from .masking import mask_sensitive_text
from .models import DataDocument, PipelineResult, RagChunk
from .vector_store import VectorStore


class DataPipeline:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        chunker: TextChunker | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.chunker = chunker or TextChunker()

    async def run(self, document: DataDocument, trace_id: str | None = None) -> PipelineResult:
        current_trace_id = trace_id or str(uuid4())
        task_id = uuid4()
        started = TaskEvent(
            event_type="data.pipeline.started",
            task_id=task_id,
            trace_id=current_trace_id,
            payload={"document_id": document.document_id},
        )

        cleaned = clean_text(document.text)
        masked, matches = mask_sensitive_text(cleaned)
        chunk_specs = self.chunker.split(document.document_id, masked)
        embeddings = await self.embedding_provider.embed([spec[1] for spec in chunk_specs])
        chunks = tuple(
            RagChunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                source_uri=document.source_uri,
                chunk_index=chunk_index,
                text=chunk_text,
                content_hash=sha256(chunk_text.encode("utf-8")).hexdigest(),
                metadata=document.metadata,
                embedding=embedding,
            )
            for (chunk_id, chunk_text, chunk_index), embedding in zip(chunk_specs, embeddings, strict=True)
        )
        await self.vector_store.upsert(chunks)

        completed = TaskEvent(
            event_type="data.pipeline.completed",
            task_id=task_id,
            trace_id=current_trace_id,
            payload={
                "document_id": document.document_id,
                "chunk_count": len(chunks),
                "sensitive_match_count": sum(match.count for match in matches),
            },
        )
        return PipelineResult(
            document_id=document.document_id,
            cleaned_text=cleaned,
            masked_text=masked,
            sensitive_matches=matches,
            chunks=chunks,
            events=(started, completed),
        )

