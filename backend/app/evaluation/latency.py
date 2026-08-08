from __future__ import annotations

from typing import Any, Literal

RoutingPath = Literal["local", "fast", "deep"]

SEGMENTS = ("first_event", "first_token", "safety", "rag", "model", "tool", "total")

PATH_THRESHOLDS: dict[RoutingPath, dict[str, int]] = {
    "local": {"first_event": 100, "first_token": 0, "safety": 100, "rag": 400, "model": 0, "tool": 1_000, "total": 500},
    "fast": {"first_event": 250, "first_token": 1_500, "safety": 100, "rag": 400, "model": 3_000, "tool": 1_000, "total": 4_000},
    "deep": {"first_event": 400, "first_token": 2_500, "safety": 100, "rag": 400, "model": 8_000, "tool": 1_000, "total": 10_000},
}


def extract_latency(request: Any, payload: dict[str, Any]) -> tuple[RoutingPath, dict[str, int | None], bool, str | None, bool]:
    event = request.event if isinstance(request.event, dict) else {}
    model = payload.get("model", {}) if isinstance(payload.get("model"), dict) else {}
    routing = event.get("routing_mode") or payload.get("routing_mode") or model.get("routing")
    model_name = str(model.get("name", "")).lower()
    model_used = model.get("used") is True
    if routing == "deep" or "max" in model_name:
        path: RoutingPath = "deep"
    elif routing == "fast" or "plus" in model_name or model_used:
        path = "fast"
    else:
        path = "local"

    def value(name: str) -> int | None:
        aliases = (f"{name}_ms", name)
        for source in (event, payload):
            for key in aliases:
                candidate = source.get(key)
                if isinstance(candidate, (int, float)) and candidate >= 0:
                    return round(candidate)
        return None

    tool_total = sum(
        round(item.get("latency_ms", item.get("duration_ms", 0)) or 0)
        for item in request.tool_results
        if isinstance(item, dict)
    )
    metrics = {
        "first_event": value("first_event"),
        "first_token": value("first_token"),
        "safety": value("safety_latency"),
        "rag": value("rag_latency"),
        "model": value("model_latency"),
        "tool": value("tool_latency"),
        "total": value("total_latency"),
    }
    if metrics["model"] is None and isinstance(model.get("latency_ms"), (int, float)):
        metrics["model"] = round(model["latency_ms"])
    if metrics["tool"] is None and tool_total:
        metrics["tool"] = tool_total
    if metrics["total"] is None:
        legacy = payload.get("latency_ms", {})
        if isinstance(legacy, dict):
            metrics["total"] = legacy.get("end_to_end", legacy.get("end_to_end_ms"))
    known_total = sum(value for name, value in metrics.items() if name not in {"first_event", "first_token", "total"} and value is not None)
    if metrics["total"] is None and known_total:
        metrics["total"] = known_total

    timeout = bool(event.get("timeout") or payload.get("timeout") or payload.get("status") in {"timeout", "timed_out"})
    timeout = timeout or any(item.get("status") in {"timeout", "timed_out"} for item in request.tool_results if isinstance(item, dict))
    fallback = event.get("fallback_reason") or payload.get("fallback_reason") or model.get("fallback_reason")
    fallback = fallback if isinstance(fallback, str) and fallback not in {"", "not_needed"} else None
    cache_hit = bool(event.get("cache_hit") or payload.get("cache_hit") or model.get("cache_hit"))
    return path, metrics, timeout, fallback, cache_hit


def percentile(values: list[int], percentile_value: int) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, (percentile_value * len(ordered) + 99) // 100 - 1)
    return ordered[index]
