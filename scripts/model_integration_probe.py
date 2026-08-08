"""Send one complex request through the running backend and print safe model metadata."""

from __future__ import annotations

import json
import urllib.request


def post(url: str, body: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=75) as response:
        return json.load(response)


def main() -> None:
    session = post("http://localhost:8000/api/v1/sessions", {})
    event = post(
        f"http://localhost:8000/api/v1/sessions/{session['session_id']}/turns",
        {"text": "?????????????????18%????????????????????"},
    )
    payload = event["payload"]
    result = {
        "provider": payload["model"]["provider"],
        "model": payload["model"]["name"],
        "used": payload["model"]["used"],
        "fallback_reason": payload["model"]["fallback_reason"],
        "analysis_source": payload["analysis"]["source"],
        "risk_level": payload["analysis"]["risk_level"],
        "goals": payload["analysis"]["goals"],
        "reply": payload["reply"],
    }
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
