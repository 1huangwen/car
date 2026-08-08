"""Build one auditable report from latest per-scenario JSON records."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "scenarios"
OUTPUT_MD = REPORT_DIR / "competition-scenario-test-records.md"
OUTPUT_JSON = REPORT_DIR / "competition-scenario-test-records.json"

SCENARIO_ORDER = [
    "owner.fatigue.highway",
    "owner.long_trip.charging",
    "owner.parent_child.window",
    "owner.arrival_preparation",
    "robotaxi.vehicle_missing",
    "robotaxi.pickup_blocked",
    "robotaxi.destination_change",
    "robotaxi.passenger_discomfort",
    "owner.tunnel.dangerous_stop",
    "owner.roadwork.reroute",
    "owner.conflicting_commands",
    "owner.ambiguous.multi_intent",
    "robotaxi.passenger.privilege_boundary",
]

SCENARIO_NAMES = {
    "owner.fatigue.highway": "??????",
    "owner.long_trip.charging": "????",
    "owner.parent_child.window": "????",
    "owner.arrival_preparation": "???????",
    "robotaxi.vehicle_missing": "Robotaxi ????",
    "robotaxi.pickup_blocked": "Robotaxi ?????",
    "robotaxi.destination_change": "Robotaxi ???????",
    "robotaxi.passenger_discomfort": "Robotaxi ????",
    "owner.tunnel.dangerous_stop": "??????",
    "owner.roadwork.reroute": "??????",
    "owner.conflicting_commands": "?????",
    "owner.ambiguous.multi_intent": "?????",
    "robotaxi.passenger.privilege_boundary": "Robotaxi ????",
}

SEMANTIC_GAPS: dict[str, str] = {}


def _latest_records() -> dict[str, tuple[Path, dict[str, Any]]]:
    latest: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in REPORT_DIR.glob("*.json"):
        if path == OUTPUT_JSON:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        scenario_id = data.get("scenario_id")
        if scenario_id not in SCENARIO_ORDER:
            continue
        previous = latest.get(scenario_id)
        if previous is None or path.stat().st_mtime > previous[0].stat().st_mtime:
            latest[scenario_id] = (path, data)
    return latest


def _block(title: str, value: Any) -> str:
    return f"### {title}\n\n```json\n{json.dumps(value, ensure_ascii=False, indent=2)}\n```"


def build() -> tuple[Path, Path]:
    latest = _latest_records()
    missing = [item for item in SCENARIO_ORDER if item not in latest]
    records = [latest[item][1] for item in SCENARIO_ORDER if item in latest]
    generated_at = datetime.now(timezone.utc).isoformat()

    bundle = {
        "generated_at": generated_at,
        "required_scenarios": len(SCENARIO_ORDER),
        "included_scenarios": len(records),
        "missing_scenarios": missing,
        "records": records,
    }
    OUTPUT_JSON.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# ?? AI ?????? Agent????????????",
        f"- ?????`{generated_at}`",
        f"- ?????`{len(SCENARIO_ORDER)}`",
        f"- ????`{len(records)}`",
        f"- ???`{len(missing)}`",
        "- ?????????????GPS?????????????????????????????",
        "## ????",
        "| # | ?? | Preflight | ???? | ???? | ???? | Cleanup | ???? |",
        "|---:|---|---|---|---:|---|---|---|",
    ]
    for index, scenario_id in enumerate(SCENARIO_ORDER, 1):
        if scenario_id not in latest:
            lines.append(f"| {index} | {SCENARIO_NAMES[scenario_id]} | MISSING | FAILED | 0 | - | - | ???? |")
            continue
        data = latest[scenario_id][1]
        cleanup = ((data.get("cleanup") or {}).get("result") or {}).get("status")
        safety = (data.get("safety_boundary") or {}).get("decision")
        gap = SEMANTIC_GAPS.get(scenario_id, "?????????")
        lines.append(
            f"| {index} | {SCENARIO_NAMES[scenario_id]} | {data.get('preflight_status')} | "
            f"{'PASSED' if data.get('passed') else 'FAILED'} | {len(data.get('actual_tool_trace') or [])} | "
            f"{safety} | {cleanup} | {gap} |"
        )

    for index, scenario_id in enumerate(SCENARIO_ORDER, 1):
        if scenario_id not in latest:
            continue
        source_path, data = latest[scenario_id]
        cleanup_result = (data.get("cleanup") or {}).get("result") or {}
        injected_context = cleanup_result.get("injected_context") or {}
        lines.extend([
            f"## {index}. {SCENARIO_NAMES[scenario_id]}",
            f"- ?? ID?`{scenario_id}`",
            f"- ????`{source_path.name}`",
            f"- ???`{'PASSED' if data.get('passed') else 'FAILED'}` / `{data.get('preflight_status')}`",
            f"- run/session/trip/order?`{data.get('run_id')}` / `{data.get('session_id')}` / `{data.get('trip_id')}` / `{data.get('order_id')}`",
            f"- ???????{SEMANTIC_GAPS.get(scenario_id, '?????????????')}",
            _block("???????", injected_context),
            _block("????", data.get("conversation") or []),
            _block("Agent ????", data.get("agent_reply")),
            _block("??????", data.get("tool_call_plan") or data.get("planned_tools") or []),
            _block("????????", data.get("actual_tool_trace") or []),
            _block("??????", data.get("safety_boundary") or data.get("safety_decision")),
            _block("????", {"before": data.get("state_before"), "after": data.get("state_after")}),
            _block("????", data.get("evaluation") or {"status": "NOT_AVAILABLE", "reason": "?????????????"}),
            _block("Cleanup ???", data.get("cleanup")),
        ])

    if missing:
        lines.extend(["## ????", *[f"- `{item}`" for item in missing]])
    lines.extend([
        "## ????",
        "- 13 ????????????????????",
        "- ????/??????????? 0 ????????????",
        "- `evaluation = NOT_AVAILABLE` ??????????????????????",
        "- ?????????????????????????????????????????????????",
    ])
    OUTPUT_MD.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return OUTPUT_MD, OUTPUT_JSON


if __name__ == "__main__":
    markdown, data = build()
    print(json.dumps({"markdown": str(markdown), "json": str(data)}, ensure_ascii=False))
