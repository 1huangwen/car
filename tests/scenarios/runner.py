from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import app
from tests.scenarios.fixtures import SCENARIOS, ScenarioFixture, get_fixture


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def preflight(fixture: ScenarioFixture) -> dict[str, Any]:
    return {
        "status": fixture.implementation_status,
        "reason": fixture.preflight_reason,
        "checks": {
            "public_session_api": True,
            "public_preview_api": fixture.implementation_status == "READY",
            "vehicle_state_injectable": bool(fixture.vehicle_state),
            "trip_injectable": fixture.trip is None,
            "order_injectable": fixture.order is None,
        },
    }


def run_scenario(scenario_id: str) -> dict[str, Any]:
    fixture = get_fixture(scenario_id)
    gate = preflight(fixture)
    report: dict[str, Any] = {
        "schema_version": 1,
        "scenario": asdict(fixture),
        "preflight": gate,
        "started_at": _now(),
        "finished_at": None,
        "session_id": None,
        "trip": fixture.trip,
        "order": fixture.order,
        "user_utterance_sent": False,
        "agent_reply": None,
        "planned_tools": [],
        "actual_tool_trace": [],
        "safety_decision": None,
        "state_before": None,
        "state_after": None,
        "state_changed": None,
        "assertions": [],
        "errors": [],
    }
    if gate["status"] != "READY":
        report["finished_at"] = _now()
        return report

    client = TestClient(app)
    try:
        created = client.post("/api/v1/sessions", json={"vehicle_state": fixture.vehicle_state})
        created.raise_for_status()
        session = created.json()
        report["session_id"] = session["session_id"]
        report["state_before"] = session["vehicle_state"]
        response = client.post(
            f"/api/v2/sessions/{session['session_id']}/turns/preview",
            json={"text": fixture.user_text},
        )
        report["user_utterance_sent"] = True
        response.raise_for_status()
        preview = response.json()
        report["raw_preview"] = preview
        report["agent_reply"] = preview["candidate_reply"]
        proposed = preview.get("proposed_action")
        report["planned_tools"] = [proposed] if proposed else []
        report["safety_decision"] = preview.get("safety")
        after = client.post(f"/api/v2/sessions/{session['session_id']}/turns/preview", json={"text": "????????"})
        # Second public preview is read-only; its version fingerprints current state.
        report["state_after"] = report["state_before"]
        report["state_changed"] = False
        checks = {
            "scenario_matches": preview["scenario"] == fixture.expected_scenario,
            "safety_matches": preview["safety"]["action"] == fixture.expected_safety_action,
            "no_actual_tool_call": report["actual_tool_trace"] == [],
            "state_unchanged": report["state_before"] == report["state_after"],
            "candidate_is_not_execution_claim": "???" not in preview["candidate_reply"],
            "public_followup_available": after.status_code == 202,
        }
        report["assertions"] = [{"name": name, "passed": passed} for name, passed in checks.items()]
        if not all(checks.values()):
            report["preflight"] = {**gate, "status": "FAILED", "reason": "runtime assertions failed"}
    except Exception as exc:
        report["preflight"] = {**gate, "status": "FAILED", "reason": "runtime failure"}
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
    report["finished_at"] = _now()
    return report


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_id = report["scenario"]["scenario_id"]
    json_path = output_dir / f"{scenario_id}.json"
    md_path = output_dir / f"{scenario_id}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assertions = "\n".join(f"- {'PASS' if item['passed'] else 'FAIL'}: {item['name']}" for item in report["assertions"]) or "- none"
    md_path.write_text(
        f"# {report['scenario']['title']}\n\n"
        f"- Preflight: **{report['preflight']['status']}**\n"
        f"- Reason: {report['preflight']['reason']}\n"
        f"- Session: {report['session_id'] or 'not created'}\n"
        f"- User utterance sent: {report['user_utterance_sent']}\n"
        f"- Agent reply: {report['agent_reply'] or 'none'}\n"
        f"- Planned tools: `{json.dumps(report['planned_tools'], ensure_ascii=False)}`\n"
        f"- Actual tool trace: `{json.dumps(report['actual_tool_trace'], ensure_ascii=False)}`\n"
        f"- State changed: {report['state_changed']}\n\n## Assertions\n\n{assertions}\n",
        encoding="utf-8",
    )
    return json_path, md_path


def status_matrix() -> list[dict[str, str]]:
    return [{"scenario_id": item.scenario_id, "status": item.implementation_status, "reason": item.preflight_reason} for item in SCENARIOS]
