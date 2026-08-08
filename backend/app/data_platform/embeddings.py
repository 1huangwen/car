from __future__ import annotations

from hashlib import sha256
from typing import Protocol, Sequence


class EmbeddingProvider(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...


class DeterministicEmbeddingProvider:
    """Offline embedding provider for demos and tests; never use for semantic production search."""

    def __init__(self, dimensions: int = 8) -> None:
        if dimensions <= 0 or dimensions > 32:
            raise ValueError("dimensions must be between 1 and 32")
        self.dimensions = dimensions

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            digest = sha256(text.encode("utf-8")).digest()
            vectors.append(tuple(round((byte / 127.5) - 1.0, 6) for byte in digest[: self.dimensions]))
        return vectors

