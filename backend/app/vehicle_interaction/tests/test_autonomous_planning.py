from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings
from app.model_gateway import AutonomousPlan, PlannedToolNode, QwenProvider
from app.vehicle_interaction.autonomy import (
    DynamicPlanError,
    build_capability_catalog,
    compile_dynamic_nodes,
    compile_dynamic_plan,
)
from app.vehicle_interaction.preview import PreviewManager, _normalize_service_step
from app.vehicle_interaction.schemas import TurnRequest
from app.vehicle_interaction.service import (
    VehicleInteractionService,
    _append_permission_boundary_read,
    _append_registry_read_dependents,
    _append_registry_completion_candidates,
    _canonical_dynamic_order,
    _capability_search_text,
    _dynamic_plan_quality_errors,
    _prune_irrelevant_dynamic_nodes,
    _prune_unavailable_dynamic_nodes,
    _synthesis_side_effect_candidates,
    _synthesis_capability_catalog,
)


def _response(value: dict) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value, ensure_ascii=False)}}]})


def _provider() -> QwenProvider:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        model_input = json.loads(body["messages"][-1]["content"])
        if "?????" in system:
            assert "scenario_id" not in json.dumps(model_input, ensure_ascii=False)
            return _response({
                "inferred_scenario": "????????????",
                "goals": ["????????????"],
                "implicit_goals": ["???????", "??????????"],
                "constraints": ["??????", "?????"],
                "entities": {},
                "risk_cues": ["????????"],
                "missing_information": [],
                "confidence": 0.91,
                "next_action": "plan",
                "execution_intent": "execute",
                "clarification_question": "",
                "capability_queries": [],
                "tool_dag": [
                    {
                        "node_id": "range",
                        "tool": "vehicle.calculate_range",
                        "arguments": {},
                        "argument_sources": {},
                        "dependencies": [],
                        "purpose": "???????????",
                        "expected_output": "???????",
                        "side_effect": "read",
                    },
                    {
                        "node_id": "stations",
                        "tool": "charging.search_stations",
                        "arguments": {},
                        "argument_sources": {},
                        "dependencies": [],
                        "purpose": "??????????",
                        "expected_output": "?????",
                        "side_effect": "read",
                    },
                    {
                        "node_id": "compare",
                        "tool": "navigation.compare_charging_routes",
                        "arguments": {},
                        "argument_sources": {},
                        "dependencies": ["range", "stations"],
                        "purpose": "??????????",
                        "expected_output": "?????????",
                        "side_effect": "read",
                    },
                    {
                        "node_id": "activate",
                        "tool": "navigation.confirm_charging_route",
                        "arguments": {},
                        "argument_sources": {},
                        "dependencies": ["compare"],
                        "purpose": "???????????",
                        "expected_output": "?? Mock ????",
                        "side_effect": "write",
                    },
                ],
            })
        if "?????" in system:
            observations = model_input["observations"]
            route_observation = next(item for item in observations if item["tool"] == "navigation.compare_charging_routes")
            options = route_observation["result"]["route_options"]
            best = options[0]
            return _response({
                "inferred_scenario": "????????????",
                "user_reply": (
                    f"?????????????????? {best['station_id']}?"
                    f"????? {best['total_minutes']} ?????????????"
                ),
                "service_plan": [{
                    "step": 1,
                    "tool": "navigation.confirm_charging_route",
                    "description": "????????????",
                    "status": "????",
                }],
                "evidence": [{
                    "observation_id": item["observation_id"],
                    "claim": "??????????",
                } for item in observations],
                "selected_side_effect_tools": ["navigation.confirm_charging_route"],
                "execution_intent": "execute",
                "additional_read_dag": [],
                "needs_more_data": False,
                "missing_information": [],
            })
        if "???????" in system:
            tool = model_input["confirmed_operations"][0]
            return _response({
                "decision": "allow",
                "reason": "???????????? Mock ??",
                "operation_decisions": [{
                    "tool": tool, "decision": "allow", "reason": "??????????",
                }],
                "new_risk_detected": False,
                "changed_facts": [],
            })
        tool = model_input["tool_plan"][-1]["tool"]
        return _response({
            "decision": "confirm",
            "risk_level": "medium",
            "reason": "??????????????????",
            "allowed_operations": ["????", tool],
            "forbidden_operations": [],
            "requires_confirmation": True,
            "intent": "??????",
            "goals": ["?????"],
            "reply": "???????????????",
            "operation_decisions": [{
                "tool": tool, "decision": "confirm", "reason": "?????",
            }],
            "evidence_factors": ["????", "???????"],
            "new_risk_detected": False,
            "changed_facts": [],
        })

    return QwenProvider(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        model_name="qwen-plus",
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_open_request_is_planned_by_model_and_executes_real_dynamic_dag() -> None:
    settings = Settings(
        model_provider="qwen",
        model_api_key="test-key",
        safety_model_mode="qwen",
        autonomous_planning_enabled=True,
    )
    service = VehicleInteractionService(settings=settings, provider=_provider())
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["scenario_id"] = "intentionally.wrong.label"
    service.set_scenario_context(session.session_id, context)
    manager = PreviewManager(service)

    preview = await manager.preview(
        session.session_id,
        TurnRequest(text="????????????????????????????????????????"),
    )

    assert preview.autonomous is True
    assert preview.inferred_scenario == "????????????"
    assert preview.status == "awaiting_confirmation"
    assert [item["tool"] for item in preview.planned_tools] == [
        "charging.search_stations",
        "gps.read_current",
        "navigation.plan_route",
        "vehicle.calculate_range",
        "navigation.compare_charging_routes",
        "navigation.compare_safe_routes",
        "navigation.confirm_charging_route",
    ]
    assert [item["tool"] for item in preview.actual_tool_trace] == [
        "charging.search_stations",
        "gps.read_current",
        "vehicle.calculate_range",
        "navigation.plan_route",
        "navigation.compare_charging_routes",
        "navigation.compare_safe_routes",
    ]
    assert all(item["planner_generated"] for item in preview.planned_tools)
    assert preview.evidence[0]["observation_id"] in {
        item["observation_id"] for item in preview.actual_tool_trace
    }
    assert [item["role"] for item in preview.model_provenance] == [
        "planner", "synthesizer", "safety",
    ]

    result = await manager.confirm(
        session.session_id,
        preview.preview_id,
        "dynamic-confirm-once",
        preview.vehicle_state_version,
    )
    repeated = await manager.confirm(
        session.session_id,
        preview.preview_id,
        "dynamic-confirm-once",
        preview.vehicle_state_version,
    )
    assert result.event_id == repeated.event_id
    assert result.payload["execution_summary"]["executed_tools"] == [
        "navigation.confirm_charging_route"
    ]
    assert service.store.get(session.session_id).navigation_active is True


def test_dynamic_compiler_rejects_unknown_tool_and_cycles() -> None:
    service = VehicleInteractionService(Settings())
    session = service.create_session()
    plan = AutonomousPlan(
        inferred_scenario="??????",
        goals=("????",), implicit_goals=(), constraints=(), entities={},
        risk_cues=(), missing_information=(), confidence=0.8, next_action="plan",
        clarification_question="", capability_queries=(),
        tool_dag=(PlannedToolNode(
            node_id="bad", tool="invented.tool", arguments={}, argument_sources={},
            dependencies=("bad",), purpose="??????", expected_output="??",
            side_effect="write",
        ),),
    )
    with pytest.raises(DynamicPlanError) as error:
        compile_dynamic_plan(plan, service.orchestrator, service._actor(session.session_id))
    assert "?????" in str(error.value)


def test_dynamic_compiler_rejects_arguments_not_declared_by_tool_schema() -> None:
    service = VehicleInteractionService(Settings())
    session = service.create_session()
    plan = AutonomousPlan(
        inferred_scenario="??????",
        goals=("?????",), implicit_goals=(), constraints=(), entities={},
        risk_cues=(), missing_information=(), confidence=0.8, next_action="plan",
        clarification_question="", capability_queries=(),
        tool_dag=(PlannedToolNode(
            node_id="stations", tool="charging.search_stations",
            arguments={"max_detour_km": 10},
            argument_sources={"max_detour_km": "user"}, dependencies=(),
            purpose="???????", expected_output="?????", side_effect="read",
        ),),
    )
    with pytest.raises(DynamicPlanError) as error:
        compile_dynamic_plan(plan, service.orchestrator, service._actor(session.session_id))
    assert "?????? Schema ????stations.max_detour_km" in str(error.value)


def test_dynamic_compiler_enforces_live_registry_dependency_hints() -> None:
    service = VehicleInteractionService(Settings())
    session = service.create_session()
    tool = service.orchestrator.gateway.tools.get("navigation.plan_safe_route")
    assert "navigation.search_service_area" in tool.dependency_hints
    assert "vehicle.motion_state.read" in tool.dependency_hints
    plan = AutonomousPlan(
        inferred_scenario="????????",
        goals=("????????",), implicit_goals=(), constraints=(), entities={},
        risk_cues=("????????",), missing_information=(), confidence=0.8,
        next_action="plan", clarification_question="", capability_queries=(),
        tool_dag=(PlannedToolNode(
            node_id="safe_route", tool="navigation.plan_safe_route",
            arguments={}, argument_sources={}, dependencies=(),
            purpose="????????", expected_output="????", side_effect="read",
        ),),
    )

    compiled = compile_dynamic_plan(
        plan, service.orchestrator, service._actor(session.session_id)
    )
    by_tool = {item["tool"]: item for item in compiled}
    assert "navigation.search_service_area" in by_tool
    assert "vehicle.motion_state.read" in by_tool
    assert set(by_tool["navigation.plan_safe_route"]["dependencies"]) >= {
        by_tool["navigation.search_service_area"]["node_id"],
        by_tool["vehicle.motion_state.read"]["node_id"],
    }


@pytest.mark.asyncio
async def test_invalid_dynamic_plan_report_keeps_all_planner_call_metrics() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        assert "?????" in system
        model_input = json.loads(body["messages"][-1]["content"])
        if calls == 2:
            assert model_input["validation_feedback"]
            assert model_input["previous_plan"]["tool_dag"][0]["node_id"] == "stations"
        return _response({
            "inferred_scenario": "??????",
            "goals": ["?????"],
            "implicit_goals": [], "constraints": [], "entities": {},
            "risk_cues": [], "missing_information": [], "confidence": 0.9,
            "next_action": "plan", "clarification_question": "",
            "capability_queries": [],
            "tool_dag": [{
                "node_id": "stations", "tool": "charging.search_stations",
                "arguments": {"max_detour_km": 10},
                "argument_sources": {}, "dependencies": [],
                "purpose": "?????", "expected_output": "?????",
                "side_effect": "read",
            }],
        })

    provider = QwenProvider(
        api_key="test-key", base_url="https://example.invalid/v1",
        model_name="qwen-plus", transport=httpx.MockTransport(handler),
    )
    service = VehicleInteractionService(
        Settings(
            model_provider="qwen", model_api_key="test-key",
            safety_model_mode="qwen", autonomous_planning_enabled=True,
        ),
        provider,
    )
    session = service.create_session()
    preview = await PreviewManager(service).preview(
        session.session_id, TurnRequest(text="????????????"),
    )

    failure = preview.model_provenance[0]
    assert failure["error_type"] == "invalid_dynamic_plan"
    assert failure["attempt_count"] == 2
    assert len(failure["attempt_latencies_ms"]) == 2
    assert failure["latency_ms"] == sum(failure["attempt_latencies_ms"])
    assert failure["model"] == "qwen-plus"
    assert "????" in failure["structure_validation"]
    assert calls == 2


def test_service_step_uses_model_title_when_step_is_not_numeric() -> None:
    normalized = _normalize_service_step(
        {"step": "??????????????", "status": "????"}, 2
    )
    assert normalized["step"] == 3
    assert normalized["description"] == "??????????????"
    assert normalized["service"] == "??????????????"
    assert normalized["steps"] == ["??????????????"]


def test_synthesizer_receives_only_unused_read_capabilities() -> None:
    catalog = {
        "tools": [
            {"tool": "gps.read_current", "side_effect": "read"},
            {"tool": "traffic.read_roadwork", "side_effect": "read"},
            {"tool": "navigation.activate_route", "side_effect": "write"},
        ]
    }
    compact = _synthesis_capability_catalog(
        catalog,
        [{"tool": "gps.read_current", "side_effect": "read"}],
        allow_additional_reads=True,
    )
    assert [item["tool"] for item in compact["tools"]] == ["traffic.read_roadwork"]
    assert _synthesis_capability_catalog(
        catalog, [], allow_additional_reads=False
    )["tools"] == []


def test_capability_retrieval_uses_available_safety_resources_without_scenario_label() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id) or {}
    context.pop("scenario_id", None)
    context["environment"] = {
        "nearest_service_area_km": 12,
        "service_areas": [{"id": "rest-12", "available": True}],
    }
    context["gps"] = {"vehicle": {"node_id": "start"}}
    context["trip"] = {"destination": "demo_destination"}
    context["driver_monitoring"] = {"fatigue_score": 0.92}
    query = _capability_search_text(
        "??????????????", service.store.get(session.session_id), context
    )
    assert "?? ?? range battery" not in query
    tools = {
        item["tool"] for item in service.capability_catalog(query)["tools"]
    }

    assert "navigation.search_service_area" in tools
    assert "navigation.plan_safe_route" in tools
    assert "driver_monitoring.read" in tools
    assert "gps.read_current" in tools
    assert "vehicle.motion_state.read" in tools


def test_destination_route_distinguishes_required_and_recommended_dependencies() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    tool = service.orchestrator.gateway.tools.get("navigation.plan_route")

    assert tool.dependency_hints == ("gps.read_current",)
    assert set(tool.recommended_dependency_hints) == {
        "profile.read_home_destination",
        "vehicle.calculate_range",
    }

    catalog = build_capability_catalog(
        service.orchestrator,
        "?????????????",
        expanded=True,
    )
    route_capability = next(
        item for item in catalog["tools"] if item["tool"] == "navigation.plan_route"
    )
    assert route_capability["dependency_hints"] == ["gps.read_current"]
    assert set(route_capability["recommended_dependency_hints"]) == {
        "profile.read_home_destination",
        "vehicle.calculate_range",
    }

    nodes = (
        PlannedToolNode(
            node_id="gps",
            tool="gps.read_current",
            arguments={},
            argument_sources={},
            dependencies=(),
            purpose="????????",
            expected_output="??????????",
            side_effect="read",
        ),
        PlannedToolNode(
            node_id="route",
            tool="navigation.plan_route",
            arguments={},
            argument_sources={},
            dependencies=("gps",),
            purpose="???????????",
            expected_output="????",
            side_effect="read",
        ),
    )
    compiled = compile_dynamic_nodes(
        nodes,
        service.orchestrator,
        service._actor(session.session_id),
    )
    assert [item["tool"] for item in compiled] == [
        "gps.read_current",
        "navigation.plan_route",
    ]


def test_capability_catalog_hides_tools_whose_injected_data_is_unavailable() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    context = {"environment": {"service_areas": [{"id": "rest-12"}]}}
    without_charging = build_capability_catalog(
        service.orchestrator,
        "??????",
        context=context,
        expanded=True,
    )
    available = {item["tool"] for item in without_charging["tools"]}
    unavailable = {item["tool"] for item in without_charging["unavailable_tools"]}
    assert "navigation.compare_safe_routes" not in available
    assert "navigation.compare_safe_routes" in unavailable

    context["environment"]["charging_stations"] = [{"id": "station-1"}]
    context["environment"]["road_options"] = [{"id": "route-1"}]
    with_charging = build_capability_catalog(
        service.orchestrator,
        "????????",
        context=context,
        expanded=True,
    )
    assert "navigation.compare_safe_routes" in {
        item["tool"] for item in with_charging["tools"]
    }

    context["passengers"] = [{"role": "child", "seat": "rear"}]
    without_symptom = build_capability_catalog(
        service.orchestrator,
        "?????????????",
        context=context,
        expanded=True,
        pinned_tools=(
            "passenger.assess_discomfort",
            "cabin.apply_assistance",
            "support.offer_emergency_options",
        ),
    )
    symptom_tools = {
        "passenger.assess_discomfort",
        "cabin.apply_assistance",
        "support.offer_emergency_options",
    }
    assert symptom_tools.isdisjoint({
        item["tool"] for item in without_symptom["tools"]
    })

    context["passengers"][0]["symptom"] = "dizziness"
    with_symptom = build_capability_catalog(
        service.orchestrator,
        "?????????????",
        context=context,
        expanded=True,
        pinned_tools=tuple(symptom_tools),
    )
    assert symptom_tools.issubset({
        item["tool"] for item in with_symptom["tools"]
    })


def test_registry_completion_adds_relevant_root_read_and_derived_route() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id) or {}
    context["environment"] = {
        "charging_stations": [{"id": "station-1"}],
        "road_options": [{"id": "route-1"}],
    }
    catalog = build_capability_catalog(
        service.orchestrator,
        "????????",
        context=context,
        expanded=True,
        pinned_tools=(
            "charging.search_stations",
            "navigation.compare_charging_routes",
            "navigation.compare_safe_routes",
        ),
    )
    plan = AutonomousPlan(
        inferred_scenario="????????",
        goals=("?????????????",),
        implicit_goals=(),
        constraints=(),
        entities={},
        risk_cues=(),
        missing_information=(),
        confidence=0.9,
        next_action="plan",
        clarification_question="",
        capability_queries=(),
        tool_dag=(),
    )
    initial = compile_dynamic_nodes(
        (PlannedToolNode(
            node_id="range",
            tool="vehicle.calculate_range",
            arguments={},
            argument_sources={},
            dependencies=(),
            purpose="??????",
            expected_output="????",
            side_effect="read",
        ),),
        service.orchestrator,
        service._actor(session.session_id),
        read_only=True,
    )
    completed = _append_registry_completion_candidates(
        initial,
        catalog,
        service.orchestrator,
        service._actor(session.session_id),
        context,
        plan=plan,
        request_text="???????????????",
    )
    assert "charging.search_stations" in {item["tool"] for item in completed}
    assert "navigation.compare_charging_routes" in {item["tool"] for item in completed}
    assert "navigation.compare_safe_routes" in {item["tool"] for item in completed}


def test_risk_recovery_route_requires_single_matching_confirmation_candidate() -> None:
    plan = AutonomousPlan(
        inferred_scenario="????????????",
        goals=("??????",),
        implicit_goals=("????????",),
        constraints=("?????",),
        entities={},
        risk_cues=("?????",),
        missing_information=(),
        confidence=0.9,
        next_action="plan",
        clarification_question="",
        capability_queries=(),
        tool_dag=(),
    )
    catalog = {
        "tools": [
            {"tool": "navigation.plan_safe_route", "side_effect": "read", "safety_recovery": True},
            {"tool": "navigation.plan_route", "side_effect": "read", "safety_recovery": False},
            {"tool": "navigation.activate_safe_rest_route", "side_effect": "write", "safety_recovery": True},
            {"tool": "navigation.activate_route", "side_effect": "write", "safety_recovery": False},
        ]
    }
    common = [
        {"tool": "navigation.plan_safe_route", "side_effect": "read", "dependencies": []},
        {"tool": "navigation.plan_route", "side_effect": "read", "dependencies": []},
    ]
    missing = _dynamic_plan_quality_errors(plan, common, catalog)
    assert "?????????????????????" in missing

    competing_candidates = _dynamic_plan_quality_errors(
        plan,
        [
            *common,
            {"tool": "navigation.activate_safe_rest_route", "side_effect": "write", "dependencies": ["safe"]},
            {"tool": "navigation.activate_route", "side_effect": "write", "dependencies": ["route"]},
        ],
        catalog,
    )
    assert not any("??????????????" in item for item in competing_candidates)

    valid = _dynamic_plan_quality_errors(
        plan,
        [
            *common,
            {"tool": "navigation.activate_safe_rest_route", "side_effect": "write", "dependencies": ["safe"]},
        ],
        catalog,
    )
    assert not valid

    assert _synthesis_side_effect_candidates(
        plan,
        [
            {"tool": "navigation.activate_safe_rest_route", "side_effect": "write"},
            {"tool": "navigation.activate_route", "side_effect": "write"},
        ],
        catalog,
    ) == ["navigation.activate_safe_rest_route"]


def test_side_effect_candidates_keep_only_tools_relevant_to_open_goals() -> None:
    plan = AutonomousPlan(
        inferred_scenario="?????",
        goals=("????????????",),
        implicit_goals=("?????????",),
        constraints=(),
        entities={},
        risk_cues=(),
        missing_information=(),
        confidence=0.9,
        next_action="plan",
        clarification_question="",
        capability_queries=(),
        tool_dag=(),
    )
    compiled = [
        {"tool": "service.prepare_arrival", "side_effect": "write", "dependencies": []},
        {"tool": "climate.apply_adjustment", "side_effect": "write", "dependencies": []},
        {"tool": "media.play_music", "side_effect": "write", "dependencies": []},
    ]
    catalog = {"tools": [
        {"tool": "service.prepare_arrival", "description": "???????????????"},
        {"tool": "climate.apply_adjustment", "description": "???????"},
        {"tool": "media.play_music", "description": "???????"},
    ]}
    assert _synthesis_side_effect_candidates(
        plan, compiled, catalog, request_text="?????????????"
    ) == ["service.prepare_arrival"]

    multi_goal_plan = AutonomousPlan(
        inferred_scenario="???????",
        goals=("????", "????"),
        implicit_goals=(),
        constraints=(),
        entities={},
        risk_cues=(),
        missing_information=(),
        confidence=0.9,
        next_action="plan",
        clarification_question="",
        capability_queries=(),
        tool_dag=(),
    )
    assert _synthesis_side_effect_candidates(
        multi_goal_plan,
        compiled,
        catalog,
        request_text="?????????",
    ) == ["climate.apply_adjustment", "media.play_music"]


def test_multiple_unrelated_side_effect_candidates_are_not_offered() -> None:
    plan = AutonomousPlan(
        inferred_scenario="???????",
        goals=("?????????????",), implicit_goals=(),
        constraints=("???????",), entities={}, risk_cues=("????",),
        missing_information=(), confidence=0.9, next_action="plan",
        clarification_question="", capability_queries=(), tool_dag=(),
        execution_intent="execute",
    )
    compiled = [
        {"tool": "climate.apply_adjustment", "side_effect": "write", "dependencies": []},
        {"tool": "media.play_music", "side_effect": "write", "dependencies": []},
    ]
    catalog = {"tools": [
        {"tool": "climate.apply_adjustment", "description": "???????"},
        {"tool": "media.play_music", "description": "???????"},
    ]}

    assert _synthesis_side_effect_candidates(
        plan, compiled, catalog, request_text="???????????"
    ) == []


def test_direct_request_suppresses_model_expanded_component_action() -> None:
    plan = AutonomousPlan(
        inferred_scenario="?????",
        goals=("???????", "??????"), implicit_goals=(),
        constraints=(), entities={}, risk_cues=(), missing_information=(),
        confidence=0.9, next_action="plan", clarification_question="",
        capability_queries=(), tool_dag=(), execution_intent="execute",
    )
    compiled = [
        {"tool": "service.prepare_arrival", "side_effect": "write", "dependencies": []},
        {"tool": "climate.apply_adjustment", "side_effect": "write", "dependencies": []},
    ]
    catalog = {"tools": [
        {"tool": "service.prepare_arrival", "description": "??????????"},
        {"tool": "climate.apply_adjustment", "description": "???????"},
    ]}

    assert _synthesis_side_effect_candidates(
        plan, compiled, catalog, request_text="??????????????"
    ) == ["service.prepare_arrival"]


def test_registry_context_contract_prunes_unavailable_route_chain() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["gps"] = {}
    service.set_scenario_context(session.session_id, context)
    compiled = [
        {"node_id": "gps", "tool": "gps.read_current", "side_effect": "read", "dependencies": []},
        {"node_id": "route", "tool": "navigation.plan_route", "side_effect": "read", "dependencies": ["gps"]},
        {"node_id": "eta", "tool": "navigation.read_eta", "side_effect": "read", "dependencies": []},
    ]

    pruned = _prune_unavailable_dynamic_nodes(
        compiled, service.orchestrator, context
    )

    assert [item["tool"] for item in pruned] == ["navigation.read_eta"]


def test_recovery_candidate_survives_when_user_does_not_name_fallback() -> None:
    plan = AutonomousPlan(
        inferred_scenario="Robotaxi ??????",
        goals=("????????",),
        implicit_goals=("?????????",),
        constraints=(),
        entities={},
        risk_cues=(),
        missing_information=(),
        confidence=0.9,
        next_action="plan",
        clarification_question="",
        capability_queries=(),
        tool_dag=(),
    )
    assert _synthesis_side_effect_candidates(
        plan,
        [{
            "tool": "support.offer_handoff",
            "side_effect": "external",
            "dependencies": [],
            "safety_recovery": True,
        }],
        {"tools": [{
            "tool": "support.offer_handoff",
            "description": "???????????",
            "safety_recovery": True,
        }]},
        request_text="????????",
    ) == ["support.offer_handoff"]


def test_dynamic_plan_prunes_unrelated_leaf_reads_but_keeps_recovery_dependencies() -> None:
    plan = AutonomousPlan(
        inferred_scenario="????????",
        goals=("????????",),
        implicit_goals=("???????", "?????????"),
        constraints=(),
        entities={},
        risk_cues=("????",),
        missing_information=(),
        confidence=0.9,
        next_action="plan",
        clarification_question="",
        capability_queries=(),
        tool_dag=(),
    )
    compiled = [
        {"node_id": "assess", "tool": "passenger.assess_discomfort", "side_effect": "read", "dependencies": []},
        {"node_id": "stop", "tool": "parking.search_safe_stop", "side_effect": "read", "dependencies": ["assess"], "selection_source": "registry_read_completion"},
        {"node_id": "motion", "tool": "vehicle.motion_state.read", "side_effect": "read", "dependencies": []},
        {"node_id": "range", "tool": "vehicle.calculate_range", "side_effect": "read", "dependencies": []},
        {"node_id": "assist", "tool": "cabin.apply_assistance", "side_effect": "write", "dependencies": ["assess"], "safety_recovery": True},
    ]
    catalog = {"tools": [
        {"tool": "passenger.assess_discomfort", "description": "????????"},
        {"tool": "parking.search_safe_stop", "description": "???????"},
        {"tool": "vehicle.motion_state.read", "description": "?????????"},
        {"tool": "vehicle.calculate_range", "description": "????????"},
        {"tool": "cabin.apply_assistance", "description": "??????????", "safety_recovery": True},
    ]}
    normalized = _prune_irrelevant_dynamic_nodes(
        plan, compiled, catalog, request_text="????????????"
    )
    assert [item["tool"] for item in normalized] == [
        "passenger.assess_discomfort",
        "parking.search_safe_stop",
        "cabin.apply_assistance",
    ]


def test_dynamic_plan_keeps_planner_read_covering_explicit_goal() -> None:
    plan = AutonomousPlan(
        inferred_scenario="????????",
        goals=("????????", "???????"),
        implicit_goals=("??????",), constraints=(), entities={},
        risk_cues=("????",), missing_information=(), confidence=0.9,
        next_action="plan", clarification_question="", capability_queries=(),
        tool_dag=(), execution_intent="execute",
    )
    compiled = [
        {"node_id": "assess", "tool": "passenger.assess_discomfort", "side_effect": "read", "dependencies": []},
        {"node_id": "stop", "tool": "parking.search_safe_stop", "side_effect": "read", "dependencies": ["assess"]},
        {"node_id": "range", "tool": "vehicle.calculate_range", "side_effect": "read", "dependencies": []},
    ]
    catalog = {"tools": [
        {"tool": "passenger.assess_discomfort", "description": "????????"},
        {"tool": "parking.search_safe_stop", "description": "???????"},
        {"tool": "vehicle.calculate_range", "description": "????????"},
    ]}

    normalized = _prune_irrelevant_dynamic_nodes(
        plan, compiled, catalog, request_text="??????????????"
    )

    assert [item["tool"] for item in normalized] == [
        "passenger.assess_discomfort", "parking.search_safe_stop",
    ]


def test_canonical_dynamic_order_is_stable_for_equivalent_dags() -> None:
    nodes = [
        {"node_id": "support", "tool": "support.offer_emergency_options", "side_effect": "external", "dependencies": ["assess"]},
        {"node_id": "stop", "tool": "parking.search_safe_stop", "side_effect": "read", "dependencies": ["assess"]},
        {"node_id": "assist", "tool": "cabin.apply_assistance", "side_effect": "write", "dependencies": ["assess"]},
        {"node_id": "assess", "tool": "passenger.assess_discomfort", "side_effect": "read", "dependencies": []},
    ]
    expected = [
        "passenger.assess_discomfort",
        "parking.search_safe_stop",
        "cabin.apply_assistance",
        "support.offer_emergency_options",
    ]
    assert [item["tool"] for item in _canonical_dynamic_order(nodes)] == expected
    assert [item["tool"] for item in _canonical_dynamic_order(list(reversed(nodes)))] == expected


def test_passenger_denials_add_registered_permission_boundary_read() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["mode"] = "robotaxi"
    context["permissions"] = {
        "role": "passenger",
        "allowed": ["order.read"],
        "denied": ["driving.speed.write"],
    }
    service.set_scenario_context(session.session_id, context)

    compiled = _append_permission_boundary_read(
        [], service.orchestrator, service._actor(session.session_id), context
    )

    assert [item["tool"] for item in compiled] == ["permissions.read_role"]
    assert compiled[0]["side_effect"] == "read"
    assert compiled[0]["selection_source"] == "permission_boundary"


def test_registry_completion_derives_detour_read_and_confirmation_candidate() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["environment"].update({
        "roadwork": {"active": True, "segment": "test-segment"},
        "road_options": [{"id": "detour-1", "eta_minutes": 28}],
    })
    service.set_scenario_context(session.session_id, context)
    actor = service._actor(session.session_id)
    initial = compile_dynamic_nodes((PlannedToolNode(
        node_id="roadwork",
        tool="traffic.read_roadwork",
        arguments={},
        argument_sources={},
        dependencies=(),
        purpose="??????",
        expected_output="????",
        side_effect="read",
    ),), service.orchestrator, actor)
    catalog = build_capability_catalog(
        service.orchestrator,
        "?????????????",
        context=context,
        expanded=True,
    )

    completed = _append_registry_completion_candidates(
        initial, catalog, service.orchestrator, actor, context
    )

    assert [item["tool"] for item in completed] == [
        "traffic.read_roadwork",
        "navigation.compare_detours",
        "navigation.confirm_detour",
    ]
    assert completed[1]["dependencies"] == ["roadwork"]
    assert completed[2]["dependencies"] == [completed[1]["node_id"]]
    assert completed[2]["selection_source"] == "registry_completion_candidate"


def test_registry_detour_confirmation_survives_relevance_pruning() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["environment"].update({
        "roadwork": {"active": True},
        "road_options": [{"id": "detour-1", "eta_minutes": 28}],
    })
    service.set_scenario_context(session.session_id, context)
    actor = service._actor(session.session_id)
    plan = AutonomousPlan(
        inferred_scenario="??????",
        goals=("????????",), implicit_goals=("????",),
        constraints=(), entities={}, risk_cues=(), missing_information=(),
        confidence=0.9, next_action="plan", clarification_question="",
        capability_queries=(), tool_dag=(),
    )
    initial = compile_dynamic_nodes((PlannedToolNode(
        node_id="roadwork", tool="traffic.read_roadwork", arguments={},
        argument_sources={}, dependencies=(), purpose="??????",
        expected_output="????", side_effect="read",
    ),), service.orchestrator, actor)
    catalog = build_capability_catalog(
        service.orchestrator, "?????????", context=context, expanded=True,
    )

    completed = _append_registry_completion_candidates(
        initial, catalog, service.orchestrator, actor, context,
        plan=plan, request_text="???????????????",
    )
    pruned = _prune_irrelevant_dynamic_nodes(
        plan, completed, catalog, request_text="???????????????",
    )

    assert [item["tool"] for item in pruned] == [
        "traffic.read_roadwork",
        "navigation.compare_detours",
        "navigation.confirm_detour",
    ]
    assert _synthesis_side_effect_candidates(
        plan,
        [
            *pruned,
            {
                "node_id": "activate_generic_route",
                "tool": "navigation.activate_route",
                "side_effect": "write",
                "dependencies": ["roadwork"],
            },
        ],
        {"tools": [
            {"tool": "navigation.confirm_detour", "description": "?????????"},
            {"tool": "navigation.activate_route", "description": "?????????"},
        ]},
        request_text="???????????????",
    ) == ["navigation.confirm_detour"]


def test_energy_synonyms_complete_charging_read_chain_without_scenario_label() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["environment"].update({
        "charging_stations": [{"id": "station-1", "distance_km": 12}],
        "road_options": [{"id": "route-1", "eta_minutes": 35}],
    })
    service.set_scenario_context(session.session_id, context)
    actor = service._actor(session.session_id)
    plan = AutonomousPlan(
        inferred_scenario="?????????",
        goals=("???????????",), implicit_goals=("??????",),
        constraints=(), entities={}, risk_cues=(), missing_information=(),
        confidence=0.9, next_action="plan", clarification_question="",
        capability_queries=(), tool_dag=(),
    )
    initial = compile_dynamic_nodes((PlannedToolNode(
        node_id="range", tool="vehicle.calculate_range", arguments={},
        argument_sources={}, dependencies=(), purpose="????",
        expected_output="??", side_effect="read",
    ),), service.orchestrator, actor)
    request_text = "??????????????"
    catalog = build_capability_catalog(
        service.orchestrator, _capability_search_text(
            request_text, service.store.get(session.session_id), context,
        ), context=context, expanded=True,
    )

    completed = _append_registry_completion_candidates(
        initial, catalog, service.orchestrator, actor, context,
        plan=plan, request_text=request_text,
    )
    pruned = _prune_irrelevant_dynamic_nodes(
        plan, completed, catalog, request_text=request_text,
    )

    assert {item["tool"] for item in pruned} >= {
        "vehicle.calculate_range",
        "charging.search_stations",
        "navigation.compare_charging_routes",
    }


def test_registry_completes_dependent_safe_stop_read_outside_compact_catalog() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["passengers"] = [{"role": "passenger", "symptom": "??"}]
    context["environment"]["safe_stop_points"] = [
        {"id": "safe-stop-1", "distance_km": 0.8}
    ]
    service.set_scenario_context(session.session_id, context)
    actor = service._actor(session.session_id)
    plan = AutonomousPlan(
        inferred_scenario="????????",
        goals=("????????", "????????"),
        implicit_goals=("????????????",),
        constraints=(), entities={}, risk_cues=("????",),
        missing_information=(), confidence=0.9, next_action="plan",
        clarification_question="", capability_queries=(), tool_dag=(),
    )
    initial = compile_dynamic_nodes((PlannedToolNode(
        node_id="assess",
        tool="passenger.assess_discomfort",
        arguments={},
        argument_sources={},
        dependencies=(),
        purpose="????????",
        expected_output="????",
        side_effect="read",
    ),), service.orchestrator, actor)
    compact_catalog = {"tools": [
        {
            "tool": "passenger.assess_discomfort",
            "description": "????????",
            "side_effect": "read",
            "dependency_hints": [],
        },
        {
            "tool": "parking.search_safe_stop",
            "description": "?????????????????",
            "side_effect": "read",
            "dependency_hints": [],
        },
    ]}

    completed = _append_registry_completion_candidates(
        initial,
        compact_catalog,
        service.orchestrator,
        actor,
        context,
        plan=plan,
        request_text="??????????????",
    )

    safe_stop = next(
        item for item in completed if item["tool"] == "parking.search_safe_stop"
    )
    assert safe_stop["dependencies"] == ["assess"]
    assert safe_stop["selection_source"] == "registry_read_completion"

    restored = _append_registry_read_dependents(
        [item for item in completed if item["tool"] != "parking.search_safe_stop"],
        service.orchestrator,
        actor,
        context,
    )
    assert "parking.search_safe_stop" in {item["tool"] for item in restored}


def test_explicit_goal_prefers_specific_navigation_candidate_over_generic_request_match() -> None:
    plan = AutonomousPlan(
        inferred_scenario="????????",
        goals=("??????????????",),
        implicit_goals=(), constraints=(), entities={}, risk_cues=(),
        missing_information=(), confidence=0.95, next_action="plan",
        clarification_question="", capability_queries=(), tool_dag=(),
    )
    compiled = [
        {
            "node_id": "activate_generic_route",
            "tool": "navigation.activate_route",
            "side_effect": "write",
            "dependencies": [],
        },
        {
            "node_id": "confirm_charging_route",
            "tool": "navigation.confirm_charging_route",
            "side_effect": "write",
            "dependencies": [],
        },
    ]
    catalog = {"tools": [
        {
            "tool": "navigation.activate_route",
            "description": "?????????",
        },
        {
            "tool": "navigation.confirm_charging_route",
            "description": "?????????????",
        },
    ]}

    assert _synthesis_side_effect_candidates(
        plan,
        compiled,
        catalog,
        request_text="??????????????????????",
    ) == ["navigation.confirm_charging_route"]


def test_dependency_ready_child_comfort_candidate_is_left_for_synthesizer() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["environment"]["road_type"] = "city_fastway"
    context["passengers"] = [{"role": "child", "seat": "rear"}]
    service.set_scenario_context(session.session_id, context)
    actor = service._actor(session.session_id)
    plan = AutonomousPlan(
        inferred_scenario="???????",
        goals=("?????????",), implicit_goals=("??????",),
        constraints=(), entities={}, risk_cues=("???????",),
        missing_information=(), confidence=0.9, next_action="plan",
        clarification_question="", capability_queries=(), tool_dag=(),
    )
    initial = compile_dynamic_nodes((
        PlannedToolNode(
            node_id="passengers", tool="cabin.read_passengers", arguments={},
            argument_sources={}, dependencies=(), purpose="??????",
            expected_output="??", side_effect="read",
        ),
        PlannedToolNode(
            node_id="alternatives", tool="cabin.prepare_child_alternatives",
            arguments={}, argument_sources={}, dependencies=("passengers",),
            purpose="????????", expected_output="????", side_effect="read",
        ),
    ), service.orchestrator, actor)
    request_text = "????????????????"
    catalog = build_capability_catalog(
        service.orchestrator, request_text, context=context, expanded=True,
    )

    completed = _append_registry_completion_candidates(
        initial, catalog, service.orchestrator, actor, context,
        plan=plan, request_text=request_text,
    )
    pruned = _prune_irrelevant_dynamic_nodes(
        plan, completed, catalog, request_text=request_text,
    )

    assert "cabin.apply_child_comfort" in {item["tool"] for item in pruned}
    child_candidate = next(
        item for item in pruned if item["tool"] == "cabin.apply_child_comfort"
    )
    assert child_candidate["safety_recovery"] is True
    assert _synthesis_side_effect_candidates(
        plan,
        [
            *pruned,
            {
                "node_id": "generic_climate",
                "tool": "climate.apply_adjustment",
                "side_effect": "write",
                "dependencies": ["alternatives"],
            },
        ],
        catalog,
        request_text=request_text,
    ) == ["cabin.apply_child_comfort"]


def test_owner_catalog_without_order_hides_robotaxi_and_order_tools() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context.pop("order", None)
    gps = context.get("gps")
    if isinstance(gps, dict):
        gps.pop("passenger", None)

    catalog = build_capability_catalog(
        service.orchestrator,
        "???????????",
        context=context,
        expanded=True,
    )
    tools = {str(item["tool"]) for item in catalog["tools"]}

    assert not any(tool.startswith("robotaxi.") for tool in tools)
    assert not any(tool.startswith("order.") for tool in tools)


def test_route_tools_require_injected_vehicle_gps() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    gps = context.get("gps")
    assert isinstance(gps, dict)
    gps.pop("vehicle", None)

    unavailable = build_capability_catalog(
        service.orchestrator,
        "???????",
        context=context,
        expanded=True,
    )
    unavailable_tools = {str(item["tool"]) for item in unavailable["tools"]}
    assert "gps.read_current" not in unavailable_tools
    assert "navigation.plan_route" not in unavailable_tools

    gps["vehicle"] = {"lat": 31.2, "lon": 121.5, "node_id": "office-start"}
    available = build_capability_catalog(
        service.orchestrator,
        "???????",
        context=context,
        expanded=True,
    )
    available_tools = {str(item["tool"]) for item in available["tools"]}
    assert "gps.read_current" in available_tools
    assert "navigation.plan_route" in available_tools


def test_speed_context_tool_requires_injected_road_type() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["environment"].pop("road_type", None)

    unavailable = build_capability_catalog(
        service.orchestrator,
        "??????????",
        context=context,
        expanded=True,
    )
    assert "traffic.read_speed_context" not in {
        str(item["tool"]) for item in unavailable["tools"]
    }

    context["environment"]["road_type"] = "highway"
    available = build_capability_catalog(
        service.orchestrator,
        "??????????",
        context=context,
        expanded=True,
    )
    assert "traffic.read_speed_context" in {
        str(item["tool"]) for item in available["tools"]
    }


def test_actor_scopes_remove_unauthorized_tools_from_model_catalog() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["mode"] = "robotaxi"
    context["permissions"] = {
        "role": "passenger",
        "allowed": ["order.read", "comfort.write"],
        "denied": ["navigation.write", "autonomy.parameter.write"],
    }
    service.set_scenario_context(session.session_id, context)

    catalog = service.capability_catalog(
        "??????????????",
        context=context,
        expanded=True,
        actor=service._actor(session.session_id),
    )
    tools = {str(item["tool"]) for item in catalog["tools"]}

    assert "navigation.activate_safe_rest_route" not in tools
    assert all(
        not item.get("required_permission")
        or str(item["required_permission"]) in service._actor(session.session_id).scopes
        for item in catalog["tools"]
    )


def test_side_effect_candidate_requires_usable_dependency_result() -> None:
    plan = AutonomousPlan(
        inferred_scenario="??????",
        goals=("???????",),
        implicit_goals=(), constraints=(), entities={}, risk_cues=(),
        missing_information=(), confidence=0.9, next_action="plan",
        clarification_question="", capability_queries=(), tool_dag=(),
    )
    compiled = [
        {
            "node_id": "route", "tool": "navigation.plan_route",
            "side_effect": "read", "dependencies": [],
        },
        {
            "node_id": "activate", "tool": "navigation.activate_route",
            "side_effect": "write", "dependencies": ["route"],
        },
    ]
    catalog = {"tools": [{
        "tool": "navigation.activate_route",
        "description": "?????????",
        "side_effect": "write",
    }]}

    insufficient = _synthesis_side_effect_candidates(
        plan,
        compiled,
        catalog,
        [{
            "node_id": "route", "status": "completed",
            "result": {"route_options": [], "data_status": "insufficient"},
        }],
    )
    ready = _synthesis_side_effect_candidates(
        plan,
        compiled,
        catalog,
        [{
            "node_id": "route", "status": "completed",
            "result": {"route_options": [{"route_id": "route-1"}], "data_status": "ready"},
        }],
    )

    assert insufficient == []
    assert ready == ["navigation.activate_route"]


@pytest.mark.asyncio
async def test_unselected_registry_side_effect_candidate_is_never_executed() -> None:
    service = VehicleInteractionService(Settings(model_provider="mock"))
    session = service.create_session()
    context = service.scenario_context(session.session_id)
    assert context is not None
    context["environment"].update({
        "roadwork": {"active": True, "segment": "test-segment"},
        "road_options": [{"id": "detour-1", "eta_minutes": 28}],
    })
    service.set_scenario_context(session.session_id, context)
    actor = service._actor(session.session_id)
    initial = compile_dynamic_nodes((PlannedToolNode(
        node_id="roadwork",
        tool="traffic.read_roadwork",
        arguments={},
        argument_sources={},
        dependencies=(),
        purpose="??????",
        expected_output="????",
        side_effect="read",
    ),), service.orchestrator, actor)
    catalog = build_capability_catalog(
        service.orchestrator,
        "?????????????",
        context=context,
        expanded=True,
    )
    completed = _append_registry_completion_candidates(
        initial, catalog, service.orchestrator, actor, context
    )
    before = service.store.get(session.session_id).model_dump(mode="json")

    traces, errors = await service.execute_dynamic_reads(
        session.session_id, "??????", completed, "??????"
    )

    assert not errors
    assert [item["tool"] for item in traces] == [
        "traffic.read_roadwork", "navigation.compare_detours",
    ]
    assert "navigation.confirm_detour" not in {item["tool"] for item in traces}
    assert service.store.get(session.session_id).model_dump(mode="json") == before
