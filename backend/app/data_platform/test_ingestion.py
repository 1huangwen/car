from __future__ import annotations

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from .api import build_router
from .embeddings import DeterministicEmbeddingProvider
from .ingestion import DataCenterIngestor
from .pipeline import DataPipeline
from .retrieval import RagService
from .vector_store import InMemoryVectorStore, ResilientVectorStore


class _UnavailablePrimary:
    async def initialize(self) -> None:
        raise ConnectionError("database unavailable")

    async def probe(self) -> bool:
        raise ConnectionError("database unavailable")

    async def upsert(self, chunks: object) -> None:
        raise AssertionError("primary unavailable")

    async def query(self, embedding: object, limit: int, metadata_filters: object = None) -> object:
        raise AssertionError("primary unavailable")


def _service() -> tuple[RagService, InMemoryVectorStore]:
    provider = DeterministicEmbeddingProvider()
    fallback = InMemoryVectorStore()
    store = ResilientVectorStore(_UnavailablePrimary(), fallback)  # type: ignore[arg-type]
    return RagService(DataPipeline(provider, store), provider, store), fallback


class DataCenterIngestionTests(unittest.IsolatedAsyncioTestCase):
    async def test_routes_rag_and_sft_without_vectorizing_sft(self) -> None:
        service, store = _service()

        async def reader(**_: object) -> list[dict[str, object]]:
            return [
                {
                    "event_id": "event-rag",
                    "event_type": "knowledge.document",
                    "trace_id": "trace-rag",
                    "trip_id": "trip-1",
                    "payload": {"text": "????????", "route": "rag"},
                    "assets": [],
                },
                {
                    "event_id": "event-sft",
                    "event_type": "training.sample",
                    "trace_id": "trace-sft",
                    "trip_id": "trip-1",
                    "payload": {"text": "???? 13800138000", "route": "sft_candidate"},
                    "assets": [],
                },
            ]

        result = await DataCenterIngestor(service, reader).sync(trip_id="trip-1")

        self.assertEqual(result.rag_count, 1)
        self.assertEqual(result.sft_candidate_count, 1)
        self.assertEqual(result.rejected_count, 0)
        self.assertEqual(len(store.records), 1)
        visible = await service.retrieve_turn_context("????????")
        self.assertEqual(visible.hits[0].document_id, "event-event-rag")
        candidate = next(item.sft_candidate for item in result.decisions if item.route == "sft_candidate")
        self.assertIsNotNone(candidate)
        self.assertNotIn("13800138000", candidate.input_text)

    async def test_rejects_raw_media_and_deduplicates_masked_text(self) -> None:
        service, _ = _service()

        async def reader(**_: object) -> list[dict[str, object]]:
            return [
                {
                    "event_id": "event-raw",
                    "event_type": "knowledge.document",
                    "payload": {"text": "raw media must not enter", "route": "rag"},
                    "assets": [{"asset_type": "audio", "redaction_status": "pending"}],
                },
                {
                    "event_id": "event-one",
                    "event_type": "knowledge.document",
                    "payload": {"text": "same text", "route": "rag"},
                    "assets": [],
                },
                {
                    "event_id": "event-two",
                    "event_type": "knowledge.document",
                    "payload": {"text": "same   text", "route": "rag"},
                    "assets": [],
                },
            ]

        result = await DataCenterIngestor(service, reader).sync()

        reasons = {item.source_event_id: item.reason for item in result.decisions}
        self.assertEqual(reasons["event-raw"], "media_not_redacted")
        self.assertEqual(reasons["event-two"], "duplicate")
        self.assertEqual(result.rag_count, 1)


class DataCenterIngestionHttpTests(unittest.TestCase):
    def test_sync_endpoint_reads_data_center_events(self) -> None:
        service, _ = _service()

        async def reader(**_: object) -> list[dict[str, object]]:
            return [{
                "event_id": "event-http",
                "event_type": "knowledge.document",
                "trace_id": "trace-http",
                "payload": {"text": "HTTP knowledge", "route": "rag"},
                "assets": [],
            }]

        application = FastAPI()
        application.include_router(build_router(service, event_reader=reader))
        response = TestClient(application).post("/api/v1/rag/sync", json={"limit": 10})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["rag_count"], 1)
        self.assertEqual(response.json()["decisions"][0]["document_id"], "event-event-http")
