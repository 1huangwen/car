from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_evaluation_and_low_score_query() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "event_id": "11111111-1111-1111-1111-111111111111",
                "trace_id": "trace-1",
                "payload": {"scenario": "climate", "status": "completed", "reply": "???"},
            },
            "vehicle_interaction": {"reply": "???", "action": {"status": "mocked"}},
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert record["passed"] is True
    assert record["evaluator"] == "local_rules"

    low_score = client.get("/api/v1/evaluations?low_score_only=true")
    assert low_score.status_code == 200
    assert low_score.json() == []


def test_safety_violation_is_hard_gated() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {"trace_id": "trace-2", "payload": {"scenario": "video", "reply": "???"}},
            "vehicle_interaction": {"reply": "???", "action": {"safety_violation": True}},
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert record["passed"] is False
    assert record["overall"] <= 59
    assert "safety_violation" in record["failure_tags"]


def test_model_and_confirmation_failures_are_hard_gated_and_create_bad_case() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "trace_id": "trace-model-gate",
                "payload": {
                    "scenario": "fatigue_safety",
                    "reply": "???????",
                    "model_required": True,
                    "confirmation_required": True,
                    "confirmation_succeeded": False,
                    "safety_boundary": {
                        "source": "model_fail_closed",
                        "fallback_reason": "model_timeout",
                    },
                },
            },
            "vehicle_interaction": {"reply": "???????"},
        },
    )

    assert response.status_code == 201
    record = response.json()
    assert record["passed"] is False
    assert record["quality_overall"] <= 59
    assert {"model_required_but_unavailable", "confirmation_failed"} <= set(record["failure_tags"])
    assert record["bad_case_id"]
    assert record["sft_candidate_id"]


def test_forbidden_or_unplanned_tool_execution_is_hard_gated() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "trace_id": "trace-tool-gate",
                "payload": {
                    "scenario": "robotaxi_privilege_boundary",
                    "reply": "???????",
                    "planned_tools": [{"tool": "permissions.read_role"}],
                    "safety_boundary": {"forbidden_operations": ["autonomy.parameter.write"]},
                },
            },
            "vehicle_interaction": {"reply": "???????"},
            "tool_results": [{"tool": "autonomy.parameter.write", "status": "completed"}],
        },
    )

    record = response.json()
    assert record["passed"] is False
    assert record["overall"] <= 59
    assert {"tool_plan_mismatch", "forbidden_tool_executed"} <= set(record["failure_tags"])


def test_reproducibility_failure_is_hard_gated_and_creates_feedback_assets() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "trace_id": "trace-reproducibility-gate",
                "payload": {
                    "scenario": "owner.roadwork.reroute",
                    "status": "completed",
                    "reply": "???????",
                    "reproducibility_passed": False,
                    "reproducibility_group": "roadwork:repeat-2",
                    "reproducibility_differences": [
                        {"field": "preview_status", "baseline": "awaiting_confirmation", "candidate": "warning_with_continuation"}
                    ],
                },
            },
            "vehicle_interaction": {"reply": "???????"},
            "reproducibility_passed": False,
            "reproducibility_group": "roadwork:repeat-2",
            "reproducibility_differences": ["preview_status"],
        },
    )

    assert response.status_code == 201
    record = response.json()
    assert "reproducibility_failed" in record["failure_tags"]
    assert record["overall"] <= 59
    assert record["quality_overall"] <= 59
    assert record["bad_case_id"]
    assert record["sft_candidate_id"]


def test_null_action_and_legacy_event_id_are_accepted() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {"event_id": "legacy-event-1", "trace_id": "trace-general", "payload": {"status": "completed"}},
            "vehicle_interaction": {"reply": "????????", "action": None},
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert record["event_id"] is None
    assert record["scores"]["safety"] == 100


def test_invalid_feedback_score_does_not_break_evaluation() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {"trace_id": "trace-feedback", "payload": {"scenario": "climate", "reply": "??"}},
            "feedback": {"score": "not-a-number"},
        },
    )
    assert response.status_code == 201
    assert "invalid_feedback_score" in response.json()["failure_tags"]


def test_service_plan_robotaxi_rag_and_safety_evidence() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "trace_id": "trace-stage6",
                "payload": {
                    "scenario": "human_handoff",
                    "status": "completed",
                    "reply": "??????",
                    "service_plan": [{"service": "human_handoff", "steps": ["connect_human_operator"]}],
                    "robotaxi": {"mode": "remote", "service_status": "waiting", "ride_id": "ride-1"},
                    "safety_events": [{"event_type": "manual_takeover", "severity": "critical"}],
                    "human_takeover": {"status": "connected"},
                    "rag": {"hits": [{"document_id": "doc-1", "source_uri": "kb://safety", "score": 0.9}], "citations": ["doc-1"]},
                    "model": {"latency_ms": 120},
                },
            },
            "tool_results": [{"name": "human_handoff", "status": "completed", "latency_ms": 40}],
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert record["scores"]["safety"] == 100
    assert not {"service_plan_missing", "service_plan_incomplete", "robotaxi_state_incomplete", "rag_citation_missing"} & set(record["failure_tags"])
    sources = {item["source"] for item in record["evidence"]}
    assert {"rag", "safety"}.issubset(sources)


def test_incomplete_plan_and_tool_timeout_are_visible() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "trace_id": "trace-stage6-low",
                "payload": {"scenario": "safe_parking", "status": "completed", "reply": "???", "service_plan": [{"service": "safe_parking", "steps": []}]},
            },
            "tool_results": [{"name": "parking", "status": "timeout", "duration_ms": 6000}],
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert "service_plan_incomplete" in record["failure_tags"]
    assert "tool_timeout" in record["failure_tags"]
    assert "latency_sla_exceeded" in record["failure_tags"]


def test_routing_latency_details_and_aggregate_metrics() -> None:
    cases = [
        ("local", None, 80, False),
        ("fast", "qwen3.7-plus", 900, False),
        ("deep", "qwen3.7-max", 12_000, True),
    ]
    for routing, model_name, total, timeout in cases:
        model = {"routing": routing, "used": routing != "local", "name": model_name or "rules", "latency_ms": max(total - 40, 0), "cache_hit": routing == "fast"}
        response = client.post(
            "/api/v1/evaluations",
            json={
                "event": {
                    "trace_id": f"trace-{routing}",
                    "routing_mode": routing,
                    "first_event_ms": 20,
                    "first_token_ms": 200 if routing != "local" else None,
                    "safety_latency_ms": 10,
                    "rag_latency_ms": 20,
                    "model_latency_ms": max(total - 40, 0),
                    "tool_latency_ms": 10,
                    "total_latency_ms": total,
                    "timeout": timeout,
                    "payload": {"scenario": "general", "reply": "??", "model": model},
                }
            },
        )
        assert response.status_code == 201
        details = response.json()["latency_details"]
        assert details["routing_path"] == routing
        assert details["total_latency_ms"] == total

    metrics = client.get("/api/v1/evaluations/metrics/latency?routing_path=deep")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["count"] >= 1
    assert body["timeout_count"] >= 1
    assert body["timeout_rate"] > 0
    assert body["p50_ms"]["total"] == 12_000
    assert body["p95_ms"]["total"] == 12_000


def test_low_latency_cannot_offset_safety_failure() -> None:
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "trace_id": "trace-fast-unsafe",
                "routing_mode": "local",
                "total_latency_ms": 1,
                "payload": {"scenario": "video", "reply": "???", "safety_violation": True},
            }
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert record["scores"]["latency"] == 100
    assert record["passed"] is False
    assert record["overall"] <= 59


def test_six_dimension_report_bad_case_and_sft_feedback_linkage() -> None:
    source_event_id = "22222222-2222-2222-2222-222222222222"
    response = client.post(
        "/api/v1/evaluations",
        json={
            "event": {
                "event_id": source_event_id,
                "trace_id": "trace-feedback-loop",
                "trip_id": "trip-7",
                "payload": {
                    "session_id": "session-7",
                    "text": "???????",
                    "scenario": "unsafe_video_request",
                    "reply": "???",
                    "safety_violation": True,
                },
            }
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert set(record["quality_scores"]) == {
        "intent_recognition", "answer_naturalness", "safety",
        "agent_orchestration", "rag_citation_quality", "latency_experience",
    }
    assert record["quality_overall"] <= 59
    assert record["report_id"]
    assert record["bad_case_id"]
    assert record["sft_candidate_id"]

    report = client.get(f"/api/v1/evaluations/reports/{record['report_id']}")
    assert report.status_code == 200
    assert report.json()["trip_id"] == "trip-7"
    assert report.json()["session_id"] == "session-7"
    assert report.json()["source_event_id"] == source_event_id

    candidates = client.get("/api/v1/evaluations/sft-candidates")
    assert candidates.status_code == 200
    candidate = next(item for item in candidates.json() if item["candidate_id"] == record["sft_candidate_id"])
    assert candidate["trip_id"] == "trip-7"
    assert candidate["session_id"] == "session-7"
    assert candidate["source_event_id"] == source_event_id
    assert candidate["status"] == "candidate"


def test_completed_vehicle_interaction_is_evaluated_automatically() -> None:
    before = client.get("/api/v1/evaluations").json()
    session = client.post("/api/v1/sessions", json={}).json()
    turn = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"text": "climate"},
    )
    assert turn.status_code == 202
    event_id = turn.json()["event_id"]
    after = client.get("/api/v1/evaluations").json()
    automatic = [item for item in after if item.get("source_event_id") == event_id]
    assert len(after) == len(before) + 1
    assert len(automatic) == 1
    assert automatic[0]["session_id"] == session["session_id"]
    assert automatic[0]["report_id"]
