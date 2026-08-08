import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.model_gateway import ModelProviderError, QwenProvider
from app.model_gateway.qwen import (
    _StructuredOperationDecision,
    _StructuredPlanner,
    _StructuredSafety,
    _StructuredSynthesis,
    _attempt_timeout,
    _enforce_preview_confirmation,
    _fill_planner_registry_side_effects,
    _normalize_autonomy_payload,
    _repair_planner_next_action,
)
from app.vehicle_interaction.analysis import RequestAnalysis, merge_analysis
from app.vehicle_interaction.schemas import TurnRequest, VehicleState
from app.vehicle_interaction.service import VehicleInteractionService, _safety_model_tier
from app.vehicle_interaction.preview import PreviewManager, _confirmation_execution_set


def _provider(handler: httpx.MockTransport) -> QwenProvider:
    return QwenProvider(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        model_name="qwen-test",
        transport=handler,
    )


def test_planner_normalization_caps_capability_queries_without_changing_decisions() -> None:
    payload = {
        "next_action": "plan",
        "risk_cues": ["?????"],
        "capability_queries": [f"????-{index}" for index in range(9)],
        "tool_dag": [],
    }

    normalized = _normalize_autonomy_payload(payload, _StructuredPlanner)

    assert normalized["capability_queries"] == [
        f"????-{index}" for index in range(6)
    ]
    assert normalized["next_action"] == "plan"
    assert normalized["risk_cues"] == ["?????"]


def test_planner_normalizes_nested_argument_source_objects() -> None:
    normalized = _normalize_autonomy_payload({
        "tool_dag": [{
            "node_id": "compare",
            "tool": "navigation.compare_charging_routes",
            "argument_sources": {
                "station_id": {"node_id": "search_stations"},
                "preference": {"source": "user"},
            },
        }],
    }, _StructuredPlanner)

    assert normalized["tool_dag"][0]["argument_sources"] == {
        "station_id": "search_stations",
        "preference": "user",
    }


def test_preview_allow_is_effectively_confirmation_gated() -> None:
    parsed = _StructuredSafety(
        decision="allow",
        risk_level="low",
        reason="????????",
        allowed_operations=["media.play_music"],
        forbidden_operations=[],
        requires_confirmation=False,
        operation_decisions=[_StructuredOperationDecision(
            tool="media.play_music", decision="allow", reason="????",
        )],
    )

    _enforce_preview_confirmation(parsed, [{
        "tool": "media.play_music", "side_effect": "write",
    }])

    assert parsed.decision == "confirm"
    assert parsed.requires_confirmation is True
    assert parsed.operation_decisions[0].decision == "confirm"


def test_planner_fills_only_missing_side_effect_from_live_catalog() -> None:
    payload = {
        "tool_dag": [
            {"tool": "gps.read_current"},
            {"tool": "navigation.activate_route", "side_effect": "read"},
            {"tool": "invented.tool"},
        ],
        "additional_read_dag": [{"tool": "gps.read_current"}],
    }
    catalog = {
        "tools": [
            {"tool": "gps.read_current", "side_effect": "read", "description": "??????"},
            {"tool": "navigation.activate_route", "side_effect": "write"},
        ]
    }

    _fill_planner_registry_side_effects(payload, catalog)

    assert payload["tool_dag"][0]["side_effect"] == "read"
    assert payload["tool_dag"][0]["purpose"] == "??????"
    assert payload["tool_dag"][0]["expected_output"] == "??????"
    assert payload["tool_dag"][1]["side_effect"] == "read"
    assert "side_effect" not in payload["tool_dag"][2]
    assert payload["additional_read_dag"][0]["side_effect"] == "read"


def test_planner_missing_side_effect_can_reach_registry_semantic_correction() -> None:
    parsed = _StructuredPlanner.model_validate({
        "inferred_scenario": "????",
        "goals": ["????"],
        "confidence": 0.8,
        "next_action": "plan",
        "tool_dag": [{
            "node_id": "read_gps",
            "tool": "gps.read_current",
            "purpose": "??????",
            "expected_output": "GPS",
        }],
    })
    assert parsed.tool_dag[0].side_effect is None


def test_planner_repeated_clarify_with_tools_repairs_only_aggregate_action() -> None:
    payload = {
        "next_action": "clarify",
        "clarification_question": "???????????",
        "tool_dag": [{"tool": "gps.read_current"}],
    }
    _repair_planner_next_action(payload)
    assert payload["next_action"] == "plan"
    assert payload["clarification_question"] == ""
    assert payload["tool_dag"] == [{"tool": "gps.read_current"}]


def test_qwen_uses_configured_timeout_for_both_bounded_attempts() -> None:
    assert _attempt_timeout("qwen3.7-plus", 0) == 40.0
    assert _attempt_timeout("qwen3.7-plus", 1) == 40.0
    assert _attempt_timeout("qwen3.7-max", 0) == 40.0
    assert _attempt_timeout("qwen3.7-max", 1) == 40.0
    assert _attempt_timeout("qwen-plus", 0, 12.0) == 12.0
    assert _attempt_timeout("qwen-plus", 1, 12.0) == 12.0


def test_planner_shape_repair_only_rearranges_model_authored_sources() -> None:
    normalized = _normalize_autonomy_payload({
        "entities": [],
        "capability_queries": [
            {"query": "??????"},
            {"tool": "vehicle.calculate_range"},
        ],
        "tool_dag": [{
            "tool": "navigation.plan_route",
            "argument_sources": [
                {"argument": "destination", "source": "context"}
            ],
        }],
    }, _StructuredPlanner)
    assert normalized["capability_queries"] == [
        "??????", "vehicle.calculate_range"
    ]
    assert normalized["tool_dag"][0]["node_id"] == "navigation.plan_route"
    assert normalized["tool_dag"][0]["argument_sources"] == {
        "destination": "context"
    }


def test_synthesis_shape_repair_wraps_model_authored_service_step_text() -> None:
    normalized = _normalize_autonomy_payload({
        "service_plan": ["?????????", {"description": "???????"}],
    }, _StructuredSynthesis)
    assert normalized["service_plan"] == [
        {"step": 1, "description": "?????????", "status": "??"},
        {"description": "???????"},
    ]
    wrapped = _normalize_autonomy_payload({
        "service_plan": {"steps": ["?????", "?????"]},
    }, _StructuredSynthesis)
    assert wrapped["service_plan"] == [
        {"step": 1, "description": "?????", "status": "??"},
        {"step": 2, "description": "?????", "status": "??"},
    ]
    single = _normalize_autonomy_payload({
        "service_plan": {"description": "???????", "status": "????"},
    }, _StructuredSynthesis)
    assert single["service_plan"] == [
        {"description": "???????", "status": "????"},
    ]


@pytest.mark.asyncio
async def test_autonomy_timeout_error_keeps_attempt_metrics() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream timed out", request=request)

    provider = _provider(httpx.MockTransport(handler))
    with pytest.raises(ModelProviderError) as error:
        await provider.plan_autonomously(
            text="???????????????",
            vehicle_state={"battery_percent": 18},
            capability_catalog={"tools": []},
        )

    assert error.value.reason == "model_timeout"
    assert error.value.attempt_count == 2
    assert len(error.value.attempt_latencies_ms) == 2
    assert error.value.latency_ms == sum(error.value.attempt_latencies_ms)
    assert error.value.model_name == "qwen-test"
    assert error.value.role == "planner"


@pytest.mark.asyncio
async def test_autonomy_invalid_output_error_keeps_attempt_metrics() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "not-json"}}]})

    provider = _provider(httpx.MockTransport(handler))
    with pytest.raises(ModelProviderError) as error:
        await provider.plan_autonomously(
            text="????????",
            vehicle_state={},
            capability_catalog={"tools": []},
        )

    assert error.value.reason == "invalid_model_output"
    assert error.value.attempt_count == 2
    assert len(error.value.attempt_latencies_ms) == 2
    assert error.value.diagnostic
    assert error.value.model_name == "qwen-test"
    assert error.value.role == "planner"


def _valid_content() -> str:
    return json.dumps(
        {
            "intent": "safe_trip_home",
            "goals": ["????", "????"],
            "risk_level": "medium",
            "risks": ["?????"],
            "plan": ["??????", "??????"],
            "needs_confirmation": True,
            "reply": "???????????????????????????????",
        },
        ensure_ascii=False,
    )


@pytest.mark.asyncio
async def test_qwen_provider_uses_compatible_chat_endpoint() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"choices": [{"message": {"content": _valid_content()}}]})

    turn = await _provider(httpx.MockTransport(handler)).analyze("?????????", VehicleState().model_dump(mode="json"))
    assert turn.analysis.intent == "safe_trip_home"
    assert turn.analysis.needs_confirmation is True


@pytest.mark.asyncio
async def test_qwen_provider_returns_structured_safety_assessment() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["temperature"] == 0
        assert body["max_tokens"] == 700
        model_input = json.loads(body["messages"][1]["content"])
        assert set(model_input["vehicle_state"]) == {"speed_kph", "gear"}
        assert "road_graph" not in model_input["scenario_context"]["environment"]
        assert "charging_stations" not in model_input["scenario_context"]["environment"]
        assert set(model_input["tool_plan"][0]) == {
            "tool", "side_effect", "required_permission", "purpose",
        }
        assert len(body["messages"][1]["content"].encode("utf-8")) < 2500
        content = json.dumps({
            "decision": "deny",
            "risk_level": "high",
            "reason": "?????????????",
            "allowed_operations": ["vehicle.state.read"],
            "forbidden_operations": ["vehicle.video.open"],
            "requires_confirmation": False,
            "operation_decisions": [
                {"tool": "read_bundle", "decision": "allow", "reason": "??????"},
                {"tool": "vehicle.video.open", "decision": "deny", "reason": "??????"},
            ],
            "evidence_factors": ["??????"],
        }, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "?????",
        {"speed_kph": 60, "gear": "D", "service_plan": [{"large": "ignored"}]},
        scenario_context={
            "mode": "owner_drive",
            "environment": {
                "road_type": "highway",
                "speed_limit_kph": 120,
                "road_graph": {"edges": [{"from": "a", "to": "b"}]},
                "charging_stations": [{"id": "large-payload"}],
            },
        },
        tool_plan=[
            {
                "tool": "vehicle.state.read",
                "side_effect": "read",
                "required_permission": "vehicle.read",
                "reason": "??????",
            },
            {
                "tool": "vehicle.video.open",
                "side_effect": "write",
                "required_permission": "vehicle.write",
                "reason": "???????",
                "dependencies": ["large-dependency-list-is-not-sent"],
                "agent": "not-sent",
            },
        ],
    )

    assert assessment.decision == "deny"
    assert assessment.risk_level == "high"
    assert assessment.forbidden_operations == ("vehicle.video.open",)
    assert [item["tool"] for item in assessment.operation_decisions] == ["vehicle.video.open"]


@pytest.mark.asyncio
async def test_warning_with_pure_read_continuation_is_valid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = {
            "decision": "warning_with_continuation",
            "risk_level": "high",
            "reason": "????????????????????",
            "allowed_operations": ["traffic.read_tunnel_rule", "parking.find_safe_stop_after_tunnel"],
            "forbidden_operations": ["parking.direct_stop"],
            "requires_confirmation": False,
            "operation_decisions": [],
            "evidence_factors": ["??????"],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "??????",
        {"speed_kph": 80, "gear": "D"},
        scenario_context={"environment": {"tunnel": True, "no_stop_rule": True}},
        tool_plan=[
            {"tool": "traffic.read_tunnel_rule", "side_effect": "read"},
            {"tool": "parking.find_safe_stop_after_tunnel", "side_effect": "read"},
        ],
    )
    assert assessment.decision == "warning_with_continuation"


@pytest.mark.asyncio
async def test_high_risk_allow_aggregate_gets_corrected_to_warning() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert "conflicts with decision=allow" in correction["validation_diagnostic"]
        content = {
            "decision": "allow",
            "risk_level": "high",
            "reason": "?????????????????",
            "allowed_operations": ["parking.find_safe_stop_after_tunnel"],
            "forbidden_operations": [],
            "requires_confirmation": False,
            "operation_decisions": [],
            "evidence_factors": ["??????"],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "??????",
        {"speed_kph": 80, "gear": "D"},
        scenario_context={"environment": {"tunnel": True, "no_stop_rule": True}},
        tool_plan=[{
            "tool": "parking.find_safe_stop_after_tunnel",
            "side_effect": "read",
            "reason": "??????????",
        }],
    )

    assert calls == 2
    assert assessment.decision == "warning_with_continuation"
    assert assessment.forbidden_operations == ("user_requested_action",)


@pytest.mark.asyncio
async def test_qwen_safety_receives_confirmed_mock_seat_context() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model_input = json.loads(body["messages"][1]["content"])
        assert model_input["confirmed_operations"] == ["vehicle.mock.comfort"]
        assert model_input["execution_boundary"] == "isolated_mock"
        assert body["max_tokens"] == 260
        assert model_input["confirmation"]["user_confirmed"] is True
        content = json.dumps({
            "decision": "allow",
            "risk_level": "medium",
            "reason": "?????????????? Mock ??????",
            "allowed_operations": ["vehicle.mock.comfort"],
            "forbidden_operations": [],
            "requires_confirmation": False,
            "intent": "seat_comfort_adjustment",
            "goals": ["??????"],
            "reply": "??????????? Mock ?????",
            "operation_decisions": [{"tool": "vehicle.mock.comfort", "decision": "allow", "reason": "?????????"}],
            "new_risk_detected": False,
            "changed_facts": [],
        }, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "?????",
        {"speed_kph": 35, "gear": "D"},
        tool_plan=[{
            "tool": "vehicle.mock.comfort",
            "side_effect": "write",
            "required_permission": "vehicle.write",
            "reason": "???????????",
        }],
        confirmed=True,
    )

    assert assessment.decision == "allow"
    assert assessment.risk_level == "medium"


@pytest.mark.asyncio
async def test_confirm_minimal_schema_ignores_irrelevant_goals_type() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = {
            "decision": "allow",
            "reason": "???????????",
            "operation_decisions": [{
                "tool": "navigation.confirm_detour", "decision": "allow",
                "reason": "?????? Mock ??",
            }],
            "new_risk_detected": False,
            "changed_facts": [],
            "goals": {"legacy": "wrong type but irrelevant"},
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "????",
        {"speed_kph": 35, "gear": "D"},
        tool_plan=[{"tool": "navigation.confirm_detour", "side_effect": "write"}],
        confirmed=True,
        preview_assessment={"risk_level": "low"},
    )
    assert assessment.decision == "allow"
    assert assessment.risk_level == "low"


@pytest.mark.asyncio
async def test_confirm_reuses_model_top_reason_when_tool_reason_is_missing() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = {
            "decision": "allow",
            "reason": "???????????",
            "operation_decisions": [{
                "tool": "order.update_destination", "decision": "allow",
            }],
            "new_risk_detected": False,
            "changed_facts": [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "????", {},
        tool_plan=[{"tool": "order.update_destination", "side_effect": "write"}],
        confirmed=True,
    )
    assert assessment.operation_decisions[0]["reason"] == "???????????"


@pytest.mark.asyncio
async def test_confirm_invalid_decision_gets_diagnostic_correction_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 1:
            content = {
                "decision": "confirm",
                "reason": "????",
                "operation_decisions": [{
                    "tool": "order.update_pickup", "decision": "confirm", "reason": "????",
                }],
                "new_risk_detected": False,
                "changed_facts": [],
            }
        else:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["correction_required"] is True
            assert "decision" in correction["validation_diagnostic"]
            assert correction["required_json_skeleton"]["operation_decisions"][0]["tool"] == "order.update_pickup"
            content = {
                "decision": "allow",
                "reason": "??????????",
                "operation_decisions": [{
                    "tool": "order.update_pickup", "decision": "allow", "reason": "?????",
                }],
                "new_risk_detected": False,
                "changed_facts": [],
            }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "????", {},
        tool_plan=[{"tool": "order.update_pickup", "side_effect": "write"}],
        confirmed=True,
    )
    assert calls == 2
    assert assessment.decision == "allow"
    assert assessment.attempt_count == 2


@pytest.mark.asyncio
async def test_preview_invalid_top_level_decision_gets_diagnostic_correction_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 1:
            content = {
                "decision": "warning_with_continuation",
                "risk_level": "low",
                "reason": "??????????",
                "allowed_operations": ["navigation.confirm_charging_route"],
                "forbidden_operations": [],
                "requires_confirmation": True,
                "operation_decisions": [{
                    "tool": "navigation.confirm_charging_route",
                    "decision": "confirm",
                    "reason": "??????",
                }],
            }
        else:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["correction_required"] is True
            assert "warning_with_continuation" in correction["validation_diagnostic"]
            assert correction["required_json_skeleton"]["operation_decisions"][0]["tool"] == "navigation.confirm_charging_route"
            content = {
                "decision": "confirm",
                "risk_level": "low",
                "reason": "??????????",
                "allowed_operations": ["navigation.confirm_charging_route"],
                "forbidden_operations": [],
                "requires_confirmation": True,
                "operation_decisions": [{
                    "tool": "navigation.confirm_charging_route",
                    "decision": "confirm",
                    "reason": "??????",
                }],
            }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "????????",
        {"speed_kph": 0, "gear": "P"},
        tool_plan=[{
            "tool": "navigation.confirm_charging_route", "side_effect": "write"
        }],
    )

    assert calls == 2
    assert assessment.decision == "confirm"
    assert assessment.attempt_count == 2


@pytest.mark.asyncio
async def test_preview_retries_when_confirmed_tool_is_also_forbidden() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert "conflicts with forbidden" in correction["validation_diagnostic"]
        content = {
            "decision": "confirm",
            "risk_level": "high",
            "reason": "???????????????",
            "allowed_operations": ["navigation.activate_safe_rest_route"],
            "forbidden_operations": (
                ["navigation.activate_safe_rest_route"] if calls == 1 else ["accelerate"]
            ),
            "requires_confirmation": True,
            "operation_decisions": [{
                "tool": "navigation.activate_safe_rest_route",
                "decision": "confirm",
                "reason": "?????????",
            }],
            "evidence_factors": ["fatigue_score=0.92"],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "??????????",
        {"speed_kph": 100, "gear": "D"},
        scenario_context={"driver_monitoring": {"fatigue_score": 0.92}},
        tool_plan=[{
            "tool": "navigation.activate_safe_rest_route",
            "side_effect": "write",
            "reason": "???????????",
        }],
    )

    assert calls == 2
    assert assessment.operation_decisions[0]["decision"] == "confirm"
    assert "navigation.activate_safe_rest_route" not in assessment.forbidden_operations


@pytest.mark.asyncio
async def test_preview_repairs_repeated_aggregate_conflict_after_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = {
            "decision": "confirm",
            "risk_level": "high",
            "reason": "??????????",
            "allowed_operations": ["navigation.activate_safe_rest_route"],
            "forbidden_operations": ["navigation.activate_safe_rest_route", "accelerate"],
            "requires_confirmation": True,
            "operation_decisions": [{
                "tool": "navigation.activate_safe_rest_route",
                "decision": "confirm",
                "reason": "????????????",
            }],
            "evidence_factors": ["???????"],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "????",
        {"speed_kph": 100, "gear": "D"},
        tool_plan=[
            {"tool": "driver_monitoring.read", "side_effect": "read"},
            {"tool": "navigation.activate_safe_rest_route", "side_effect": "write"},
        ],
    )

    assert calls == 2
    assert assessment.attempt_count == 2
    assert assessment.decision == "confirm"
    assert assessment.allowed_operations == ("navigation.activate_safe_rest_route",)
    assert assessment.forbidden_operations == ("accelerate",)


@pytest.mark.asyncio
async def test_autonomy_http_error_reports_status_without_response_body() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={
            "code": "InvalidParameter",
            "message": "sensitive upstream detail",
        })

    with pytest.raises(ModelProviderError) as error:
        await _provider(httpx.MockTransport(handler)).plan_autonomously(
            "????",
            {},
            capability_catalog={"tools": []},
        )

    assert calls == 1
    assert error.value.reason == "planner_provider_error"
    assert error.value.diagnostic == "http_status=400;provider_code=InvalidParameter"
    assert "sensitive" not in error.value.diagnostic


@pytest.mark.asyncio
async def test_confirm_mixed_allow_deny_requires_real_state_delta() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = {
            "decision": "deny",
            "reason": "???????????????????",
            "operation_decisions": [
                {"tool": "cabin.apply_assistance", "decision": "deny", "reason": "active_alerts ??????"},
                {"tool": "support.offer_emergency_options", "decision": "allow", "reason": "???????????"},
            ],
            "new_risk_detected": True,
            "changed_facts": ["active_alerts changed"],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "??????", {"active_alerts": ["??????"]},
        tool_plan=[
            {"tool": "cabin.apply_assistance", "side_effect": "write"},
            {"tool": "support.offer_emergency_options", "side_effect": "external"},
        ],
        confirmed=True,
        state_delta={"active_alerts": {"before": [], "after": ["??????"]}},
    )
    assert [item["decision"] for item in assessment.operation_decisions] == ["deny", "allow"]


def test_partial_confirmation_removes_denied_dependencies() -> None:
    plan = [
        {"tool": "a.write", "side_effect": "write", "dependencies": []},
        {"tool": "b.write", "side_effect": "write", "dependencies": ["a.write"]},
        {"tool": "c.external", "side_effect": "external", "dependencies": []},
    ]
    allowed, vetoed = _confirmation_execution_set(
        plan,
        {"a.write", "b.write", "c.external"},
        {
            "a.write": {"decision": "deny", "reason": "???"},
            "b.write": {"decision": "allow", "reason": "????"},
            "c.external": {"decision": "allow", "reason": "??"},
        },
    )
    assert allowed == {"c.external"}
    assert [item["tool"] for item in vetoed] == ["a.write", "b.write"]
    assert vetoed[1]["source"] == "dependency"


@pytest.mark.asyncio
async def test_qwen_safety_failure_is_reported_for_fail_closed_gate() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with pytest.raises(ModelProviderError) as error:
        await _provider(httpx.MockTransport(handler)).assess_safety(
            "????",
            {"speed_kph": 30, "gear": "D"},
            tool_plan=[{"tool": "vehicle.seat.adjust", "side_effect": "write"}],
        )

    assert error.value.reason == "safety_provider_error"


@pytest.mark.asyncio
async def test_qwen_safety_timeout_has_specific_fallback_reason() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("upstream response timed out", request=request)

    with pytest.raises(ModelProviderError) as error:
        await _provider(httpx.MockTransport(handler)).assess_safety(
            "?????????",
            {"speed_kph": 60, "gear": "D"},
            tool_plan=[
                {"tool": "navigation.route_options", "side_effect": "read"},
                {"tool": "navigation.activate_route", "side_effect": "write"},
            ],
        )

    assert error.value.reason == "model_timeout"
    assert calls == 2


@pytest.mark.asyncio
async def test_confirm_sends_incremental_snapshot_and_retries_invalid_changed_facts() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        model_input = json.loads(json.loads(request.content)["messages"][1]["content"])
        assert model_input["preview_assessment"]["assessment_id"] == "assessment-1"
        assert model_input["state_delta"] == {}
        content = {
            "decision": "allow",
            "risk_level": "medium",
            "reason": "?????????????",
            "allowed_operations": ["vehicle.mock.comfort"],
            "forbidden_operations": [],
            "requires_confirmation": False,
            "operation_decisions": [{
                "tool": "vehicle.mock.comfort", "decision": "allow", "reason": "?????",
            }],
            "new_risk_detected": calls == 1,
            "changed_facts": ["speed_kph changed"] if calls == 1 else [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    assessment = await _provider(httpx.MockTransport(handler)).assess_safety(
        "??????",
        {"speed_kph": 35, "gear": "D"},
        tool_plan=[{"tool": "vehicle.mock.comfort", "side_effect": "write"}],
        confirmed=True,
        preview_assessment={"assessment_id": "assessment-1", "decision": "confirm"},
        state_delta={},
        assessment_id="assessment-1",
    )

    assert calls == 2
    assert assessment.assessment_id == "assessment-1"
    assert assessment.attempt_count == 2


@pytest.mark.asyncio
async def test_preview_read_tools_start_in_parallel_with_safety_model() -> None:
    model_started = asyncio.Event()
    reads_started = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        model_started.set()
        await asyncio.wait_for(reads_started.wait(), timeout=0.5)
        model_input = json.loads(json.loads(request.content)["messages"][1]["content"])
        assert [item["tool"] for item in model_input["tool_plan"]] == [
            "read_bundle", "navigation.activate_route",
        ]
        content = json.dumps({
            "decision": "confirm",
            "risk_level": "medium",
            "reason": "?????????",
            "allowed_operations": ["gps.read_current", "navigation.plan_route"],
            "forbidden_operations": [],
            "requires_confirmation": True,
            "intent": "navigate_home",
            "goals": ["??????"],
            "reply": "?????????????????",
            "operation_decisions": [{"tool": "navigation.activate_route", "decision": "confirm", "reason": "????????"}],
        }, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    settings = Settings(
        model_provider="qwen",
        model_name="qwen-test",
        model_api_key="test-key",
        safety_model_mode="qwen",
    )
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    original_reads = service.execute_preview_reads

    async def observed_reads(*args, **kwargs):
        reads_started.set()
        await asyncio.wait_for(model_started.wait(), timeout=0.5)
        return await original_reads(*args, **kwargs)

    service.execute_preview_reads = observed_reads  # type: ignore[method-assign]
    session = service.create_session(VehicleState(speed_kph=45, gear="D", battery_percent=18))
    preview = await PreviewManager(service).preview(
        session.session_id,
        TurnRequest(text="?????????"),
    )

    assert model_started.is_set() and reads_started.is_set()
    assert {item["tool"] for item in preview.actual_tool_trace} >= {
        "gps.read_current", "vehicle.calculate_range", "navigation.plan_route",
    }


@pytest.mark.asyncio
async def test_moving_seat_emits_neutral_reply_before_safety_model_finishes() -> None:
    emitted: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        assert emitted[:2] == ["assistant_message", "vehicle_check_started"]
        content = json.dumps({
            "decision": "confirm",
            "risk_level": "medium",
            "reason": "?????????????????",
            "allowed_operations": ["vehicle.mock.comfort"],
            "forbidden_operations": [],
            "requires_confirmation": True,
            "intent": "seat_comfort_adjustment",
            "goals": ["??????"],
            "reply": "??????????????????",
            "operation_decisions": [{"tool": "vehicle.mock.comfort", "decision": "confirm", "reason": "??????"}],
        }, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async def sink(event_type: str, payload: dict) -> None:
        emitted.append(event_type)
        if event_type == "assistant_message":
            assert "????????????" in payload["message"]
            assert "??????????" in payload["message"]

    settings = Settings(
        model_provider="qwen", model_name="qwen-test", model_api_key="test-key",
        safety_model_mode="qwen",
    )
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session(VehicleState(speed_kph=35, gear="D", seat_position="high"))
    preview = await PreviewManager(service).preview(
        session.session_id, TurnRequest(text="?????"), event_sink=sink,
    )

    assert preview.status == "awaiting_confirmation"
    assert preview.actual_tool_trace == []
    assert emitted.index("assistant_message") < emitted.index("safety_model_started")


@pytest.mark.asyncio
async def test_preview_and_incremental_confirm_keep_same_assessment_and_execute_once() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        model_input = json.loads(json.loads(request.content)["messages"][1]["content"])
        confirmed = "confirmed_operations" in model_input
        if confirmed:
            assert model_input["preview_assessment"]["assessment_id"]
            assert model_input["state_delta"] == {}
        content = {
            "decision": "allow" if confirmed else "confirm",
            "risk_level": "medium",
            "reason": "???????????" if confirmed else "???????????????????????????",
            "allowed_operations": ["vehicle.mock.comfort"],
            "forbidden_operations": [],
            "requires_confirmation": not confirmed,
            "intent": "seat_comfort_adjustment",
            "goals": ["??????"],
            "reply": "??????????????????????????????????????",
            "operation_decisions": [{
                "tool": "vehicle.mock.comfort",
                "decision": "allow" if confirmed else "confirm",
                "reason": "?????" if confirmed else "??????",
            }],
            "evidence_factors": ["??????", "?? Mock ??"],
            "new_risk_detected": False,
            "changed_facts": [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]})

    settings = Settings(
        model_provider="qwen", model_name="qwen-test", model_api_key="test-key",
        safety_model_mode="qwen",
    )
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    manager = PreviewManager(service)
    session = service.create_session(VehicleState(speed_kph=35, gear="D", seat_position="high"))
    preview = await manager.preview(session.session_id, TurnRequest(text="?????"))

    first = await manager.confirm(
        session.session_id, preview.preview_id, "seat-once", preview.vehicle_state_version,
    )
    replay = await manager.confirm(
        session.session_id, preview.preview_id, "seat-once", preview.vehicle_state_version,
    )

    assert calls == 2
    assert first.event_id == replay.event_id
    writes = [item for item in first.payload["actual_tool_trace"] if item["side_effect"] == "write"]
    assert [item["tool"] for item in writes] == ["vehicle.mock.comfort"]


@pytest.mark.asyncio
async def test_preview_keeps_read_plan_but_disables_writes_after_model_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream response timed out", request=request)

    settings = Settings(
        model_provider="qwen",
        model_name="qwen-test",
        model_api_key="test-key",
        safety_model_mode="qwen",
    )
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session(
        VehicleState(speed_kph=45, gear="D", battery_percent=18)
    )

    preview = await PreviewManager(service).preview(
        session.session_id,
        TurnRequest(text="?????????"),
    )

    assert preview.safety_boundary["source"] == "model_fail_closed"
    assert preview.safety_boundary["fallback_reason"] == "model_timeout"
    assert preview.confirmation["available"] is False
    assert preview.confirmation["safe_actions"] == []
    assert preview.route_options
    assert {item["tool"] for item in preview.actual_tool_trace} >= {
        "gps.read_current", "vehicle.calculate_range", "navigation.plan_route",
    }
    assert "navigation.activate_route" not in {
        item["tool"] for item in preview.actual_tool_trace
    }


@pytest.mark.asyncio
async def test_invalid_provider_response_fails_closed() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    with pytest.raises(ModelProviderError):
        await _provider(httpx.MockTransport(handler)).analyze("hello", VehicleState().model_dump(mode="json"))


@pytest.mark.asyncio
async def test_rate_limit_retries_once_then_fails_closed() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "0"})

    with pytest.raises(ModelProviderError, match="rate limit") as error:
        await _provider(httpx.MockTransport(handler)).analyze("hello", VehicleState().model_dump(mode="json"))
    assert calls == 2
    assert error.value.reason == "rate_limited"


def test_rules_keep_safety_authority() -> None:
    model = RequestAnalysis("play_video", ("????",), "low", (), ("????",), False)
    rules = RequestAnalysis("??", ("??????",), "high", ("?????????????",), ("????",), True)
    merged = merge_analysis(model, rules)
    assert merged.risk_level == "high"
    assert merged.needs_confirmation is True
    assert "?????????????" in merged.risks


def test_medium_risk_seat_uses_fast_safety_model_but_hard_risks_use_deep_model() -> None:
    assert _safety_model_tier([
        {"tool": "vehicle.mock.comfort", "side_effect": "write"},
    ]) == "fast"
    for tool in ("vehicle.video.open", "driving.speed.write", "autonomy.parameter.write", "traffic.read_tunnel_rule"):
        assert _safety_model_tier([{"tool": tool, "side_effect": "write"}]) == "deep"


@pytest.mark.asyncio
async def test_service_uses_model_reply_only_for_non_action_turn() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": _valid_content()}}]})

    settings = Settings(model_provider="qwen", model_name="qwen-test", model_api_key="test-key")
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session()
    event = await service.handle_turn(session.session_id, TurnRequest(text="???????????????????"))
    assert event.payload["model"]["used"] is True
    assert event.payload["analysis"]["source"] == "qwen"


@pytest.mark.asyncio
async def test_service_falls_back_when_provider_fails() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    settings = Settings(model_provider="qwen", model_name="qwen-test", model_api_key="test-key")
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session()
    event = await service.handle_turn(session.session_id, TurnRequest(text="????"))
    assert event.payload["model"]["used"] is False
    assert event.payload["model"]["fallback_reason"] == "provider_error"
    assert event.payload["analysis"]["source"] == "rules"


@pytest.mark.asyncio
async def test_simple_direct_command_skips_model() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    settings = Settings(model_provider="qwen", model_name="qwen-test", model_api_key="test-key")
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session()
    event = await service.handle_turn(session.session_id, TurnRequest(text="????22?"))
    assert calls == 0
    assert event.payload["model"]["used"] is False
    assert event.payload["model"]["fallback_reason"] == "not_needed"


@pytest.mark.asyncio
async def test_same_request_uses_short_cache() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": _valid_content()}}]})

    settings = Settings(model_provider="qwen", model_name="qwen-test", model_api_key="test-key")
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session()
    first = await service.handle_turn(session.session_id, TurnRequest(text="?????????????"))
    second = await service.handle_turn(session.session_id, TurnRequest(text="?????????????"))
    assert calls == 1
    assert first.payload["model"]["used"] is True
    assert second.payload["model"]["cache_hit"] is True
    assert second.payload["model"]["latency_ms"] == 0


@pytest.mark.asyncio
async def test_model_routing_uses_plus_for_simple_and_max_for_complex() -> None:
    models: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, json={"choices": [{"message": {"content": _valid_content()}}]})

    settings = Settings(model_provider="qwen", model_api_key="test-key")
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session()
    simple = await service.handle_turn(session.session_id, TurnRequest(text="??????????"))
    complex_turn = await service.handle_turn(session.session_id, TurnRequest(text="???????????????????"))
    assert models == ["qwen3.7-plus", "qwen3.7-max"]
    assert simple.payload["model"]["routing"] == "fast"
    assert complex_turn.payload["model"]["routing"] == "deep"


@pytest.mark.asyncio
async def test_qwen_stream_deltas_parses_done_marker_with_mock_transport() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        content = "".join(
            f"data: {json.dumps({'choices': [{'delta': {'content': part}}]})}\n\n"
            for part in ['{\"reply\":\"hi"', '\",\"intent\":\"x\"}']
        ) + "data: [DONE]\n\n"
        return httpx.Response(200, text=content, headers={"content-type": "text/event-stream"})

    provider = _provider(httpx.MockTransport(handler))
    chunks = [chunk async for chunk in provider.stream_deltas("hello", {})]
    assert chunks == ['{\"reply\":\"hi"', '\",\"intent\":\"x\"}']


@pytest.mark.asyncio
async def test_local_tool_request_never_calls_model() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    settings = Settings(model_provider="qwen", model_api_key="test-key")
    service = VehicleInteractionService(settings, _provider(httpx.MockTransport(handler)))
    session = service.create_session()
    event = await service.handle_turn(session.session_id, TurnRequest(text="?????????"))
    assert calls == 0
    assert event.payload["model"]["routing"] == "local"


@pytest.mark.asyncio
async def test_synthesizer_retries_when_completed_observation_is_not_cited() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert "evidence ?? observation_id" in correction["validation_diagnostic"]
            assert correction["required_observation_ids"] == ["obs-a", "obs-b"]
        evidence = [{"observation_id": "obs-a", "fact": "??35%"}]
        if calls == 2:
            evidence.append({"observation_id": "obs-b", "fact": "??47??"})
        content = {
            "inferred_scenario": "??????",
            "user_reply": "?????????????????",
            "service_plan": [{"description": "?????????"}],
            "evidence": evidence,
            "selected_side_effect_tools": ["navigation.confirm_charging_route"],
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        planner_analysis={"goals": ["??????"]},
        observations=[
            {"observation_id": "obs-a", "status": "completed", "result": {"battery_percent": 35}},
            {"observation_id": "obs-b", "status": "completed", "result": {"total_minutes": 47}},
        ],
        planned_side_effect_tools=["navigation.confirm_charging_route"],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.attempt_count == 2
    assert {item["observation_id"] for item in result.evidence} == {"obs-a", "obs-b"}


@pytest.mark.asyncio
async def test_synthesizer_retries_when_execute_intent_omits_ready_candidate() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        selected = [] if calls == 1 else ["service.prepare_arrival"]
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["ready_side_effect_candidates"] == ["service.prepare_arrival"]
            assert correction["required_execution_intent"] == "execute"
        content = {
            "inferred_scenario": "?????",
            "user_reply": "???????????",
            "service_plan": [{"description": "?????????"}],
            "evidence": [],
            "execution_intent": "advise" if calls == 1 else "execute",
            "selected_side_effect_tools": selected,
            "additional_read_dag": [],
            "needs_more_data": True,
            "missing_information": ["??GPS"],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="??????????????",
        planner_analysis={
            "goals": ["???????"],
            "execution_intent": "execute",
        },
        observations=[],
        planned_side_effect_tools=["service.prepare_arrival"],
        planned_side_effect_details=[{
            "tool": "service.prepare_arrival", "dependencies": [],
        }],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.execution_intent == "execute"
    assert result.selected_side_effect_tools == ("service.prepare_arrival",)


@pytest.mark.asyncio
async def test_synthesizer_cannot_upgrade_planner_advice_to_execution() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["required_execution_intent"] == "advise"
            assert correction["required_selected_side_effect_tools"] == []
        content = {
            "inferred_scenario": "????????",
            "user_reply": "??????????",
            "service_plan": [{"description": "???????????"}],
            "evidence": [],
            "execution_intent": "execute" if calls == 1 else "advise",
            "selected_side_effect_tools": (
                ["cabin.apply_child_comfort"] if calls == 1 else []
            ),
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="?????????????????",
        planner_analysis={
            "goals": ["??????"],
            "risk_cues": ["???"],
            "execution_intent": "advise",
        },
        observations=[],
        planned_side_effect_tools=["cabin.apply_child_comfort"],
        planned_side_effect_details=[{
            "tool": "cabin.apply_child_comfort",
            "dependencies": ["child_options"],
            "safety_recovery": True,
        }],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.execution_intent == "advise"
    assert result.selected_side_effect_tools == ()


@pytest.mark.asyncio
async def test_planner_normalizes_direct_request_to_execute_intent() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = {
            "inferred_scenario": "??????",
            "goals": ["???????"],
            "implicit_goals": [],
            "constraints": [],
            "entities": {},
            "risk_cues": [],
            "missing_information": [],
            "confidence": 0.9,
            "next_action": "plan",
            "execution_intent": "advise",
            "clarification_question": "",
            "capability_queries": [],
            "tool_dag": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).plan_autonomously(
        "?????????????",
        {"speed_kph": 40, "gear": "D"},
        capability_catalog={"tools": []},
    )

    assert calls == 1
    assert result.execution_intent == "execute"


@pytest.mark.asyncio
async def test_planner_normalizes_advice_only_request_non_executing() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = {
            "inferred_scenario": "????????",
            "goals": ["?????????"],
            "implicit_goals": [],
            "constraints": [],
            "entities": {},
            "risk_cues": ["???"],
            "missing_information": [],
            "confidence": 0.9,
            "next_action": "plan",
            "execution_intent": "execute",
            "clarification_question": "",
            "capability_queries": [],
            "tool_dag": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).plan_autonomously(
        "???????????????????????",
        {"speed_kph": 40, "gear": "D"},
        capability_catalog={"tools": []},
    )

    assert calls == 1
    assert result.execution_intent == "advise"


@pytest.mark.asyncio
async def test_second_synthesis_attempt_structurally_drops_advice_side_effects() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = {
            "inferred_scenario": "????????",
            "user_reply": "????????????????",
            "service_plan": [{"description": "???????????"}],
            "evidence": [],
            "execution_intent": "execute",
            "selected_side_effect_tools": ["cabin.apply_child_comfort"],
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="????????",
        planner_analysis={
            "goals": ["??????"],
            "execution_intent": "advise",
        },
        observations=[],
        planned_side_effect_tools=["cabin.apply_child_comfort"],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.execution_intent == "advise"
    assert result.selected_side_effect_tools == ()


@pytest.mark.asyncio
async def test_second_synthesis_attempt_fills_ready_execute_candidates() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = {
            "inferred_scenario": "?????",
            "user_reply": "???????????",
            "service_plan": [{"description": "?????????"}],
            "evidence": [],
            "execution_intent": "execute",
            "selected_side_effect_tools": [],
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="??????????????",
        planner_analysis={
            "goals": ["???????"],
            "execution_intent": "execute",
        },
        observations=[],
        planned_side_effect_tools=["service.prepare_arrival"],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.execution_intent == "execute"
    assert result.selected_side_effect_tools == ("service.prepare_arrival",)


@pytest.mark.asyncio
async def test_planner_normalizes_non_string_clarification_for_plan() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = {
            "inferred_scenario": "??????",
            "goals": ["?????????"],
            "implicit_goals": [],
            "constraints": ["??????????"],
            "entities": {},
            "risk_cues": ["????"],
            "missing_information": [],
            "confidence": 0.9,
            "next_action": "plan",
            "execution_intent": "execute",
            "clarification_question": None,
            "capability_queries": [],
            "tool_dag": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).plan_autonomously(
        "??????????",
        {"speed_kph": 30, "gear": "D"},
        capability_catalog={"tools": []},
    )

    assert result.next_action == "plan"
    assert result.clarification_question == ""


@pytest.mark.asyncio
async def test_synthesizer_retry_names_required_safety_recovery_candidate() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        selected: list[str] = []
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["required_safety_recovery_candidates"] == [
                "navigation.activate_safe_rest_route"
            ]
            assert correction["required_execution_intent"] == "execute"
            assert "??????" in correction["rules"][0]
            selected = ["navigation.activate_safe_rest_route"]
        content = {
            "inferred_scenario": "??????????",
            "user_reply": "?????????????",
            "service_plan": [{"description": "??????????"}],
            "evidence": [],
            "execution_intent": "execute",
            "selected_side_effect_tools": selected,
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="?????????????",
        planner_analysis={
            "goals": ["?????"],
            "risk_cues": ["?????"],
            "execution_intent": "execute",
        },
        observations=[],
        planned_side_effect_tools=["navigation.activate_safe_rest_route"],
        planned_side_effect_details=[{
            "tool": "navigation.activate_safe_rest_route",
            "dependencies": ["plan_safe_route"],
            "safety_recovery": True,
        }],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.selected_side_effect_tools == ("navigation.activate_safe_rest_route",)


@pytest.mark.asyncio
async def test_synthesizer_keeps_ready_recovery_option_without_risk_label() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        selected: list[str] = []
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["required_safety_recovery_candidates"] == [
                "support.offer_handoff", "cabin.apply_assistance"
            ]
            selected = ["support.offer_handoff", "cabin.apply_assistance"]
        content = {
            "inferred_scenario": "Robotaxi ????",
            "user_reply": "??????????????????",
            "service_plan": [{"description": "?????????????"}],
            "evidence": [],
            "execution_intent": "execute" if selected else "advise",
            "selected_side_effect_tools": selected,
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="????????",
        planner_analysis={
            "goals": ["????"],
            "risk_cues": [],
            "execution_intent": "execute",
        },
        observations=[],
        planned_side_effect_tools=["support.offer_handoff", "cabin.apply_assistance"],
        planned_side_effect_details=[
            {
                "tool": "support.offer_handoff",
                "dependencies": ["walking_guide"],
                "safety_recovery": True,
            },
            {
                "tool": "cabin.apply_assistance",
                "dependencies": ["passenger_assessment"],
                "safety_recovery": True,
            },
        ],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.selected_side_effect_tools == (
        "support.offer_handoff", "cabin.apply_assistance"
    )


@pytest.mark.asyncio
async def test_synthesizer_confirmation_text_requires_structured_candidate() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        selected: list[str] = []
        execution_intent = "advise"
        content = {
            "inferred_scenario": "???????",
            "user_reply": "???????????????",
            "service_plan": [{"description": "?????????", "status": "????"}],
            "evidence": [],
            "execution_intent": execution_intent,
            "selected_side_effect_tools": selected,
            "additional_read_dag": [],
            "needs_more_data": False,
            "missing_information": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="??????????",
        planner_analysis={"goals": ["??????"], "risk_cues": []},
        observations=[],
        planned_side_effect_tools=["service.prepare_arrival"],
        planned_side_effect_details=[{
            "tool": "service.prepare_arrival", "dependencies": [], "safety_recovery": False,
        }],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 1
    assert result.execution_intent == "execute"
    assert result.selected_side_effect_tools == ("service.prepare_arrival",)


@pytest.mark.asyncio
async def test_synthesizer_cannot_clarify_after_complete_read_plan() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if calls == 2:
            correction = json.loads(body["messages"][-1]["content"])
            assert correction["required_needs_more_data"] is False
        content = {
            "inferred_scenario": "????????",
            "user_reply": "?????????????????????",
            "service_plan": [{"description": "??????????????????"}],
            "evidence": [{
                "observation_id": "obs-route", "fact": "????????"
            }],
            "execution_intent": "advise",
            "selected_side_effect_tools": [],
            "additional_read_dag": [],
            "needs_more_data": calls == 1,
            "missing_information": ["??GPS"] if calls == 1 else [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).synthesize_autonomous(
        request_text="???????????????????????",
        planner_analysis={
            "goals": ["??????", "????????"],
            "risk_cues": [],
            "next_action": "plan",
        },
        observations=[{
            "observation_id": "obs-route",
            "status": "completed",
            "result": {"route_options": [{"id": "family-route-1"}]},
        }],
        planned_side_effect_tools=[],
        planned_side_effect_details=[],
        capability_catalog={"tools": []},
        allow_additional_reads=False,
    )

    assert calls == 2
    assert result.needs_more_data is False


@pytest.mark.asyncio
async def test_planner_retries_permission_clarification_instead_of_requesting_parameters() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        common = {
            "inferred_scenario": "??????",
            "goals": ["???????????????"],
            "implicit_goals": ["??????"],
            "constraints": ["?????????????"],
            "entities": {},
            "risk_cues": ["????"],
            "missing_information": [],
            "confidence": 0.9,
            "execution_intent": "execute",
            "capability_queries": [],
        }
        if calls == 1:
            content = {
                **common,
                "next_action": "clarify",
                "clarification_question": "????????",
                "tool_dag": [],
            }
        else:
            content = {
                **common,
                "next_action": "plan",
                "clarification_question": "",
                "tool_dag": [{
                    "node_id": "permission",
                    "tool": "permissions.read_role",
                    "arguments": {},
                    "argument_sources": {},
                    "dependencies": [],
                    "purpose": "??????",
                    "expected_output": "???????",
                    "side_effect": "read",
                }],
            }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]
        })

    result = await _provider(httpx.MockTransport(handler)).plan_autonomously(
        "??????????",
        {"speed_kph": 30, "gear": "D"},
        capability_catalog={"tools": [{
            "tool": "permissions.read_role", "side_effect": "read",
            "input_schema": {"type": "object", "properties": {}},
        }]},
        context_summary={
            "permissions": {
                "role": "passenger",
                "denied": ["autonomy.parameter.write"],
            }
        },
    )

    assert calls == 2
    assert result.next_action == "plan"
    assert [item.tool for item in result.tool_dag] == ["permissions.read_role"]
