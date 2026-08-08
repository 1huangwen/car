"""Extract only user/assistant dialogue from one strict-suite report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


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


def _clean_conversation(record: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    labels = {"request": "????", "preview": "Agent ????", "executed": "Agent ?????"}
    for item in record.get("conversation") or []:
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        messages.append({
            "role": str(item.get("role") or "unknown"),
            "stage": str(item.get("stage") or ""),
            "label": labels.get(str(item.get("stage") or ""), str(item.get("stage") or "??")),
            "content": content.strip(),
        })
    return messages


def extract(source: Path) -> tuple[Path, Path]:
    suite = json.loads(source.read_text(encoding="utf-8"))
    dialogues = [{
        "scenario_id": record.get("scenario_id"),
        "scenario_name": SCENARIO_NAMES.get(str(record.get("scenario_id")), str(record.get("scenario_id"))),
        "repetition": record.get("repetition"),
        "passed": bool(record.get("passed")),
        "conversation": _clean_conversation(record),
    } for record in suite.get("reports") or []]

    bundle = {
        "source_report": source.name,
        "run_count": len(dialogues),
        "passed_count": sum(item["passed"] for item in dialogues),
        "dialogues": dialogues,
    }
    json_output = source.with_name(source.stem + "-dialogues.json")
    md_output = source.with_name(source.stem + "-dialogues.md")
    json_output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# ?? Agent ???????????",
        "",
        f"- ?????`{source.name}`",
        f"- ?????`{len(dialogues)}`",
        f"- ???`{bundle['passed_count']}`",
        "",
    ]
    for index, item in enumerate(dialogues, 1):
        lines.extend([
            f"## {index}. {item['scenario_name']}??? {item['repetition']}?",
            "",
            f"- ?? ID?`{item['scenario_id']}`",
            f"- ???`{'PASSED' if item['passed'] else 'FAILED'}`",
            "",
        ])
        for message in item["conversation"]:
            lines.extend([f"**{message['label']}**", "", message["content"], ""])
    md_output.write_text("\n".join(lines), encoding="utf-8")
    return md_output, json_output


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    md_output, json_output = extract(args.source.resolve())
    print(json.dumps({"markdown": str(md_output), "json": str(json_output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
