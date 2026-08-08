from __future__ import annotations

import asyncio
import json

from .embeddings import DeterministicEmbeddingProvider
from .models import DataDocument
from .pipeline import DataPipeline
from .vector_store import InMemoryVectorStore


async def main() -> None:
    store = InMemoryVectorStore()
    pipeline = DataPipeline(DeterministicEmbeddingProvider(), store)
    result = await pipeline.run(
        DataDocument(
            document_id="mock-vehicle-manual-001",
            source_uri="minio://raw/mock/vehicle-manual.txt",
            text="""  ????????13800138000??? owner@example.com?\n\n???A12345???????????????  """,
            metadata={"source": "mock", "category": "vehicle_manual"},
        ),
        trace_id="mock-trace-001",
    )
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

