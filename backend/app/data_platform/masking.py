from __future__ import annotations

import re
from dataclasses import dataclass

from .models import SensitiveMatch


@dataclass(frozen=True)
class _MaskRule:
    kind: str
    pattern: re.Pattern[str]


_RULES = (
    _MaskRule("email", re.compile(r"(?<![\w.-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.-])")),
    _MaskRule("cn_id", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    _MaskRule("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    _MaskRule("license_plate", re.compile(r"(?<![A-Z0-9])[\u4e00-\u9fff][A-Z][A-Z0-9]{5,6}(?![A-Z0-9])")),
)


def mask_sensitive_text(text: str) -> tuple[str, tuple[SensitiveMatch, ...]]:
    masked = text
    matches: list[SensitiveMatch] = []
    for rule in _RULES:
        masked, count = rule.pattern.subn(f"<{rule.kind.upper()}>", masked)
        if count:
            matches.append(SensitiveMatch(kind=rule.kind, count=count))
    return masked, tuple(matches)
