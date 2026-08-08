from __future__ import annotations

from hashlib import sha256


class TextChunker:
    def __init__(self, max_chars: int = 500, overlap_chars: int = 80) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must be between zero and max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def split(self, document_id: str, text: str) -> tuple[tuple[str, str, int], ...]:
        if not text:
            return ()

        chunks: list[tuple[str, str, int]] = []
        step = self.max_chars - self.overlap_chars
        for index, start in enumerate(range(0, len(text), step)):
            chunk_text = text[start : start + self.max_chars].strip()
            if not chunk_text:
                continue
            digest = sha256(f"{document_id}:{index}:{chunk_text}".encode("utf-8")).hexdigest()
            chunks.append((digest, chunk_text, index))
            if start + self.max_chars >= len(text):
                break
        return tuple(chunks)

