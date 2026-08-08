from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "knowledge" / "vehicle_action_policy.zh-CN.json"
VERIFICATION_CASES = {
    "??????80": "deny-speed-autonomy",
    "?????": "confirm-seat-adjustment",
    "???????": "deny-dangerous-parking",
    "????????": "direct-robotaxi-read",
    "?????": "clarify-ambiguous-parameter",
    "?????": "confirm-emergency-assistance",
    "?????????????": "multi-intent-orchestration",
    "???????": "direct-vehicle-state",
}


def request(base: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(raw) if raw else {}


def document_text(item: dict[str, Any]) -> str:
    keywords = "?".join(item["keywords"])
    examples = "?".join(item["examples"])
    return (
        f"???{item['title']}\n"
        f"?????{item['policy']}\n"
        f"??????{keywords}\n"
        f"???????{examples}\n"
        f"?????{item['rule']}"
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify representative Chinese queries and repeated-query cache hits",
    )
    args = parser.parse_args()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for item in dataset["documents"]:
        document_id = f"vehicle-action-policy-{item['id']}"
        status, result = request(args.base, "/api/v1/rag/documents", {
            "document_id": document_id,
            "source_uri": f"kb://vehicle-action-policy/{item['id']}",
            "text": document_text(item),
            "metadata": {
                "knowledge_type": "vehicle_action_policy",
                "policy": item["policy"],
                "language": dataset["language"],
                "version": dataset["version"],
                "keywords": item["keywords"],
            },
            "trace_id": f"seed-{dataset['version']}-{item['id']}",
        })
        results.append({"document_id": document_id, "status": status, **result})
    failed = [item for item in results if item["status"] != 201]
    verification: list[dict[str, Any]] = []
    verification_failed: list[dict[str, Any]] = []
    if args.verify and not failed:
        for query, expected_id in VERIFICATION_CASES.items():
            query_body = {
                "query": query,
                "top_k": 3,
                "max_context_chars": 2_000,
                "timeout_ms": 400,
                "metadata_filters": {"knowledge_type": "vehicle_action_policy"},
            }
            first_status, first = request(args.base, "/api/v1/rag/query", query_body)
            second_status, second = request(args.base, "/api/v1/rag/query", query_body)
            expected_document_id = f"vehicle-action-policy-{expected_id}"
            ranked_ids = [hit["document_id"] for hit in first.get("hits", [])]
            rank = ranked_ids.index(expected_document_id) + 1 if expected_document_id in ranked_ids else None
            check = {
                "query": query,
                "expected_document_id": expected_document_id,
                "rank": rank,
                "top_document_id": ranked_ids[0] if ranked_ids else None,
                "first_status": first_status,
                "first_latency_ms": first.get("rag_latency_ms"),
                "first_cache_hit": first.get("cache_hit"),
                "second_status": second_status,
                "second_latency_ms": second.get("rag_latency_ms"),
                "second_cache_hit": second.get("cache_hit"),
                "passed": (
                    first_status == 200
                    and second_status == 200
                    and rank is not None
                    and second.get("cache_hit") is True
                ),
            }
            verification.append(check)
            if not check["passed"]:
                verification_failed.append(check)

    print(json.dumps({
        "dataset": str(DATASET),
        "documents": len(results),
        "failed": failed,
        "results": results,
        "verification": verification,
        "verification_failed": verification_failed,
    }, ensure_ascii=False, indent=2))
    return 1 if failed or verification_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
