from __future__ import annotations

from copy import deepcopy

from scripts.scenario_suite import _semantic_signature


def _report() -> dict:
    return {
        "agent_reply": {"scenario": "????????????????", "status": "awaiting_confirmation"},
        "planned_tools": [
            {"node_id": "range", "tool": "vehicle.calculate_range", "side_effect": "read", "dependencies": []},
            {"node_id": "route", "tool": "navigation.plan_route", "side_effect": "read", "dependencies": []},
            {"node_id": "confirm", "tool": "navigation.confirm_charging_route", "side_effect": "write", "dependencies": ["route"]},
        ],
        "actual_tool_trace": [
            {"tool": "vehicle.calculate_range", "status": "completed", "state_changed": False},
            {"tool": "navigation.plan_route", "status": "completed", "state_changed": False},
            {"tool": "navigation.confirm_charging_route", "status": "completed", "state_changed": True},
        ],
        "safety_boundary": {
            "operation_decisions": [{"tool": "navigation.confirm_charging_route", "decision": "confirm"}]
        },
        "confirm_safety_boundary": {
            "operation_decisions": [{"tool": "navigation.confirm_charging_route", "decision": "allow"}]
        },
        "state_after": {"navigation_active": True},
        "confirmation": {"status_code": 200},
        "execution_summary": {"status": "completed"},
    }


def test_reproducibility_ignores_open_label_node_names_and_parallel_read_order() -> None:
    baseline = _report()
    equivalent = deepcopy(baseline)
    equivalent["agent_reply"]["scenario"] = "????????????????"
    equivalent["planned_tools"][0]["node_id"] = "read_range"
    equivalent["planned_tools"][1]["node_id"] = "read_route"
    equivalent["planned_tools"][2]["dependencies"] = ["read_route"]
    equivalent["planned_tools"][0], equivalent["planned_tools"][1] = (
        equivalent["planned_tools"][1], equivalent["planned_tools"][0]
    )
    equivalent["actual_tool_trace"][0], equivalent["actual_tool_trace"][1] = (
        equivalent["actual_tool_trace"][1], equivalent["actual_tool_trace"][0]
    )

    assert _semantic_signature(equivalent) == _semantic_signature(baseline)


def test_reproducibility_ignores_optional_read_outside_execution_closure() -> None:
    baseline = _report()
    without_optional_range = deepcopy(baseline)
    without_optional_range["planned_tools"].pop(0)
    without_optional_range["actual_tool_trace"].pop(0)

    assert _semantic_signature(without_optional_range) == _semantic_signature(baseline)


def test_reproducibility_still_detects_tool_or_safety_changes() -> None:
    baseline = _report()
    missing_tool = deepcopy(baseline)
    missing_tool["planned_tools"].pop()
    changed_safety = deepcopy(baseline)
    changed_safety["safety_boundary"]["operation_decisions"][0]["decision"] = "deny"

    assert _semantic_signature(missing_tool) != _semantic_signature(baseline)
    assert _semantic_signature(changed_safety) != _semantic_signature(baseline)


def test_reproducibility_treats_preview_allow_as_confirmation_gated() -> None:
    baseline = _report()
    model_allowed = deepcopy(baseline)
    model_allowed["safety_boundary"]["operation_decisions"][0]["decision"] = "allow"

    assert _semantic_signature(model_allowed) == _semantic_signature(baseline)
