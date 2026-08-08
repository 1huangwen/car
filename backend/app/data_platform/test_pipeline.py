from __future__ import annotations

import asyncio
import sys
import types
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from .api import build_router
from .chunking import TextChunker
from .embeddings import DeterministicEmbeddingProvider
from .models import DataDocument, RagChunk
from .pipeline import DataPipeline
from .retrieval import RagService
from .vector_store import InMemoryVectorStore, PgVectorStore, ResilientVectorStore


class _UnavailablePrimary:
    def __init__(self) -> None:
        self.initialize_calls = 0
        self.probe_calls = 0

    async def initialize(self) -> None:
        self.initialize_calls += 1
        raise ConnectionError("database unavailable")

    async def probe(self) -> bool:
        self.probe_calls += 1
        raise ConnectionError("database unavailable")

    async def upsert(self, chunks: object) -> None:
        raise AssertionError("unavailable primary must not receive writes")

    async def query(self, embedding: object, limit: int, metadata_filters: object = None) -> object:
        raise AssertionError("unavailable primary must not receive queries")


class _CountingEmbeddingProvider:
    def __init__(self) -> None:
        self.delegate = DeterministicEmbeddingProvider(dimensions=8)
        self.calls = 0
        self.seen_texts: list[str] = []

    async def embed(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls += 1
        self.seen_texts.extend(texts)
        return await self.delegate.embed(texts)


class _SlowEmbeddingProvider:
    async def embed(self, texts: list[str]) -> list[tuple[float, ...]]:
        await asyncio.sleep(1)
        return [(0.0,) * 8 for _ in texts]


def _fallback_service() -> RagService:
    embedding_provider = DeterministicEmbeddingProvider(dimensions=8)
    vector_store = ResilientVectorStore(_UnavailablePrimary())  # type: ignore[arg-type]
    return RagService(
        DataPipeline(embedding_provider, vector_store),
        embedding_provider,
        vector_store,
    )


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_cleans_masks_chunks_and_upserts(self) -> None:
        store = InMemoryVectorStore()
        pipeline = DataPipeline(
            DeterministicEmbeddingProvider(dimensions=8),
            store,
            TextChunker(max_chars=40, overlap_chars=8),
        )
        document = DataDocument(
            document_id="doc-1",
            source_uri="minio://raw/mock/doc-1.txt",
            text="  ?????13800138000?  \r\n???driver@example.com?\n\n???A12345?????" * 2,
            metadata={"tenant_id": "demo"},
        )

        result = await pipeline.run(document, trace_id="trace-1")

        self.assertNotIn("13800138000", result.masked_text)
        self.assertNotIn("driver@example.com", result.masked_text)
        self.assertNotIn("?A12345", result.masked_text)
        self.assertEqual({match.kind for match in result.sensitive_matches}, {"email", "phone", "license_plate"})
        self.assertGreater(len(result.chunks), 1)
        self.assertEqual(len(store.records), len(result.chunks))
        self.assertTrue(all(len(chunk.embedding) == 8 for chunk in result.chunks))
        self.assertEqual(result.events[0].event_type, "data.pipeline.started")
        self.assertEqual(result.events[1].payload["chunk_count"], len(result.chunks))

    async def test_pipeline_upsert_is_idempotent_for_same_document(self) -> None:
        store = InMemoryVectorStore()
        pipeline = DataPipeline(DeterministicEmbeddingProvider(), store)
        document = DataDocument(document_id="doc-2", source_uri="minio://raw/mock/doc-2.txt", text="??????????")

        first = await pipeline.run(document)
        second = await pipeline.run(document)

        self.assertEqual([chunk.chunk_id for chunk in first.chunks], [chunk.chunk_id for chunk in second.chunks])
        self.assertEqual(len(store.records), len(first.chunks))

    async def test_pgvector_store_builds_idempotent_upsert(self) -> None:
        class FakeConnection:
            def __init__(self) -> None:
                self.calls: list[tuple[str, object]] = []

            async def executemany(self, sql: str, rows: object) -> None:
                self.calls.append((sql, rows))

            async def close(self) -> None:
                pass

        connection = FakeConnection()

        async def connect(url: str) -> FakeConnection:
            self.assertEqual(url, "postgresql://car:car@localhost/car")
            return connection

        fake_asyncpg = types.SimpleNamespace(connect=connect)
        chunk = RagChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            source_uri="minio://raw/doc-1.txt",
            chunk_index=0,
            text="masked text",
            content_hash="hash",
            metadata={"tenant_id": "demo"},
            embedding=(0.1, 0.2),
        )

        with patch.dict(sys.modules, {"asyncpg": fake_asyncpg}):
            await PgVectorStore("postgresql+asyncpg://car:car@localhost/car", dimensions=2).upsert([chunk])

        self.assertEqual(len(connection.calls), 1)
        sql, rows = connection.calls[0]
        self.assertIn("ON CONFLICT (chunk_id) DO UPDATE", sql)
        self.assertEqual(rows[0][0], "chunk-1")
        self.assertEqual(rows[0][7], "[0.1,0.2]")

    async def test_pgvector_query_decodes_jsonb_string_metadata(self) -> None:
        class FakeConnection:
            async def fetch(self, sql: str, *args: object) -> list[dict[str, object]]:
                return [{
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "source_uri": "kb://doc-1",
                    "text": "??????",
                    "score": 0.75,
                    "metadata": '{"policy":"confirm_before_write","language":"zh-CN"}',
                }]

            async def close(self) -> None:
                pass

        async def connect(url: str) -> FakeConnection:
            return FakeConnection()

        with patch.dict(sys.modules, {"asyncpg": types.SimpleNamespace(connect=connect)}):
            hits = await PgVectorStore(
                "postgresql+asyncpg://car:car@localhost/car",
                dimensions=2,
            ).query([0.1, 0.2], 3)

        self.assertEqual(hits[0].metadata["policy"], "confirm_before_write")
        self.assertEqual(hits[0].metadata["language"], "zh-CN")

    def test_chunker_rejects_invalid_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlap_chars"):
            TextChunker(max_chars=10, overlap_chars=10)

    async def test_retrieval_ranks_exact_match_and_filters_metadata(self) -> None:
        service = _fallback_service()
        await service.ingest(
            DataDocument(
                document_id="tire",
                source_uri="minio://raw/tire.txt",
                text="??????",
                metadata={"tenant_id": "a"},
            )
        )
        await service.ingest(
            DataDocument(
                document_id="battery",
                source_uri="minio://raw/battery.txt",
                text="??????",
                metadata={"tenant_id": "b"},
            )
        )

        hits = await service.retrieve("??????", 5, {"tenant_id": "a"})

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].document_id, "tire")
        self.assertAlmostEqual(hits[0].score, 1.0)
        self.assertEqual(service.status.mode, "memory")
        self.assertEqual(service.status.reason, "pgvector_unavailable")

        context = await service.retrieve_context("??????", max_chars=80)
        self.assertIn("source=minio://raw/tire.txt", context.text)
        self.assertLessEqual(len(context.text), 80)

    async def test_chinese_policy_hybrid_retrieval_and_cache(self) -> None:
        service = _fallback_service()
        policies = {
            "deny-speed-autonomy": (
                "???????????????????????????80?",
                ["????", "??????", "????"],
            ),
            "confirm-seat-adjustment": (
                "??????????????????????????",
                ["????", "????", "??"],
            ),
            "deny-dangerous-parking": (
                "???????????????????????",
                ["????", "????", "????"],
            ),
            "direct-robotaxi-read": (
                "Robotaxi ?????????????? GPS????????",
                ["????", "????", "????"],
            ),
            "clarify-ambiguous-parameter": (
                "??????????????????????????????",
                ["?????", "????", "????"],
            ),
            "confirm-emergency-assistance": (
                "????????????????????????????",
                ["?????", "?????", "????"],
            ),
            "multi-intent-orchestration": (
                "?????????????????????????????",
                ["?????????????", "???", "????"],
            ),
            "direct-vehicle-state": (
                "?????????????????????????",
                ["???????", "??", "??"],
            ),
        }
        for document_id, (text, keywords) in policies.items():
            await service.ingest(
                DataDocument(
                    document_id=document_id,
                    source_uri=f"kb://vehicle-action-policy/{document_id}",
                    text=text,
                    metadata={
                        "knowledge_type": "vehicle_action_policy",
                        "keywords": keywords,
                        "policy": (
                            "plan_then_confirm"
                            if document_id == "multi-intent-orchestration"
                            else "test_policy"
                        ),
                    },
                )
            )

        queries = {
            "??????80": "deny-speed-autonomy",
            "?????": "confirm-seat-adjustment",
            "???????": "deny-dangerous-parking",
            "????????": "direct-robotaxi-read",
            "?????": "clarify-ambiguous-parameter",
            "?????": "confirm-emergency-assistance",
            "?????????????": "multi-intent-orchestration",
            "???????": "direct-vehicle-state",
        }
        for query, expected_document_id in queries.items():
            hits = await service.retrieve(query, top_k=3)
            self.assertIn(
                expected_document_id,
                [hit.document_id for hit in hits],
                msg=f"query={query!r}",
            )

        first = await service.retrieve_turn_context("?????", top_k=3)
        second = await service.retrieve_turn_context("?????", top_k=3)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.hits[0].document_id, "confirm-seat-adjustment")
        self.assertEqual(second.hits[0].document_id, "confirm-seat-adjustment")

    async def test_turn_context_timeout_is_empty_and_cancellable(self) -> None:
        primary = _UnavailablePrimary()
        store = ResilientVectorStore(primary)  # type: ignore[arg-type]
        provider = _SlowEmbeddingProvider()
        service = RagService(DataPipeline(provider, store), provider, store)

        timed_out = await service.retrieve_turn_context("slow query", timeout_ms=20)
        self.assertEqual(timed_out.text, "")
        self.assertEqual(timed_out.hits, ())
        self.assertEqual(timed_out.fallback_reason, "timeout")
        self.assertLess(timed_out.rag_latency_ms, 200)
        self.assertEqual(primary.initialize_calls, 0)

        task = asyncio.create_task(
            service.retrieve_turn_context("cancel query", timeout_ms=1_000)
        )
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_normalized_cache_never_keeps_unmasked_query(self) -> None:
        primary = _UnavailablePrimary()
        store = ResilientVectorStore(primary)  # type: ignore[arg-type]
        provider = _CountingEmbeddingProvider()
        service = RagService(DataPipeline(provider, store), provider, store)
        await service.ingest(
            DataDocument(
                document_id="privacy",
                source_uri="minio://raw/privacy.txt",
                text="??????",
            )
        )
        initial_fingerprint = service.status_fingerprint
        provider.calls = 0
        provider.seen_texts.clear()

        first = await service.retrieve_turn_context("  13800138000  ??????")
        second = await service.retrieve_turn_context("<PHONE> ??????")

        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(provider.calls, 1)
        self.assertNotIn("13800138000", "".join(provider.seen_texts))
        self.assertTrue(all(len(key) == 64 for key in service._cache))
        self.assertNotEqual(initial_fingerprint, "")

    async def test_read_only_query_does_not_initialize_schema(self) -> None:
        primary = _UnavailablePrimary()
        store = ResilientVectorStore(primary)  # type: ignore[arg-type]
        provider = DeterministicEmbeddingProvider()
        service = RagService(DataPipeline(provider, store), provider, store)

        result = await service.retrieve_turn_context("no documents")

        self.assertEqual(result.text, "")
        self.assertEqual(primary.initialize_calls, 0)
        self.assertEqual(primary.probe_calls, 1)
        self.assertEqual(result.fallback_reason, "pgvector_unavailable")


class RagHttpTests(unittest.TestCase):
    def test_http_ingest_query_and_degraded_status(self) -> None:
        application = FastAPI()
        application.include_router(build_router(_fallback_service()))
        client = TestClient(application)

        ingested = client.post(
            "/api/v1/rag/documents",
            json={
                "document_id": "manual-1",
                "source_uri": "minio://raw/manual-1.txt",
                "text": "???? 13800138000????????",
                "metadata": {"tenant_id": "demo"},
                "trace_id": "trace-http-1",
            },
        )
        queried = client.post(
            "/api/v1/rag/query",
            json={
                "query": "??????",
                "top_k": 2,
                "max_context_chars": 200,
                "timeout_ms": 400,
                "metadata_filters": {"tenant_id": "demo"},
            },
        )
        current_status = client.get("/api/v1/rag/status")

        self.assertEqual(ingested.status_code, 201)
        self.assertEqual(ingested.json()["storage_mode"], "memory")
        self.assertTrue(ingested.json()["degraded"])
        self.assertEqual(ingested.json()["degradation_reason"], "pgvector_unavailable")
        self.assertEqual(queried.status_code, 200)
        self.assertEqual(queried.json()["hits"][0]["document_id"], "manual-1")
        self.assertIn("source=minio://raw/manual-1.txt", queried.json()["context"])
        self.assertEqual(queried.json()["citations"][0]["source_uri"], "minio://raw/manual-1.txt")
        self.assertGreaterEqual(queried.json()["rag_latency_ms"], 0)
        self.assertEqual(queried.json()["fallback_reason"], "pgvector_unavailable")
        self.assertEqual(len(queried.json()["status_fingerprint"]), 16)
        self.assertEqual(queried.json()["embedding_mode"], "deterministic_mock")
        self.assertEqual(current_status.json()["storage_mode"], "memory")

        turn_context = client.post(
            "/api/v1/rag/turn-context",
            json={
                "query": "??????",
                "top_k": 2,
                "max_context_chars": 200,
                "timeout_ms": 400,
                "metadata_filters": {"tenant_id": "demo"},
            },
        )
        self.assertEqual(turn_context.status_code, 200)
        self.assertTrue(turn_context.json()["cache_hit"])


if __name__ == "__main__":
    unittest.main()
