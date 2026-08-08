"""Probe the configured OpenAI-compatible model without printing credentials."""

from __future__ import annotations

import json
import os

import httpx


def main() -> None:
    base_url = os.environ["CAR_MODEL_BASE_URL"].rstrip("/")
    response = httpx.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['CAR_MODEL_API_KEY']}"},
        json={
            "model": os.environ["CAR_MODEL_NAME"],
            "messages": [{"role": "user", "content": "Return one JSON object: {\"status\":\"ok\"}."}],
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
        },
        timeout=60,
    )
    try:
        data = response.json()
    except ValueError:
        data = {}
    error = data.get("error") if isinstance(data.get("error"), dict) else {}
    result = {
        "http_status": response.status_code,
        "code": data.get("code") or error.get("code"),
        "message": data.get("message") or error.get("message"),
        "request_id": data.get("request_id"),
        "success": response.is_success,
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
