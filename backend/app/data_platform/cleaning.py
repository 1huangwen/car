from __future__ import annotations

import re
import unicodedata


_HORIZONTAL_SPACE = re.compile(r"[^\S\r\n]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace while preserving paragraph boundaries."""

    normalized = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = (_HORIZONTAL_SPACE.sub(" ", line).strip() for line in normalized.split("\n"))
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()

