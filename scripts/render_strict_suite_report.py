"""Render one strict scenario-suite JSON file as a human-readable Markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "scenarios"


def _json_block(title: str, value: Any) -> list[str]:
    return [f"### {title}", "", "```json", json.dumps(value, ensure_ascii=False, indent=2), "```", ""]


def _latest_suite() -> Path:
    suites = sorted(REPORT_DIR.glob("strict-suite-*.json"), key=lambda path: path.stat().st_mtime)
    if not suites:
        raise FileNotFoundError("??????????")
    return suites[-1]


def render(source: Path) -> Path:
    suite = json.loads(source.read_text(encoding="utf-8"))
    records = suite.get("reports") or []
    ready = sum(item.get("preflight_status") == "READY" for item in records)
    qwen = sum((item.get("safety_boundary") or {}).get("source") == "qwen" for item in records)
    cleanup = sum((item.get("cleanup") or {}).get("status_code") == 200 for item in records)
    isolated = sum((item.get("cleanup") or {}).get("old_session_status") == 409 for item in records)

    lines = [
        "# ??? Agent ????????",
        "",
        f"- ?????`{suite.get('generated_at')}`",
        f"- ?????`{suite.get('scenario_count')}`",
        f"- ?????`{suite.get('run_count')}`",
        f"- ?????`{suite.get('passed_count')}`",
        f"- ?????`{suite.get('failed_count')}`",
        f"- Preflight READY?`{ready}/{len(records)}`",
        f"- Preview ???? Qwen?`{qwen}/{len(records)}`",
        f"- Cleanup ???`{cleanup}/{len(records)}`",
        f"- Cleanup ?? session ???`{isolated}/{len(records)}`",
        "- ???????????????????GPS???????????????????????? Agent/Orchestrator/Mock ?????????????????",
        "",
        "## ??",
        "",
        "| ?? | ?? | ?? | Preflight | ??? | ???? | ??/???? | Confirm | ???? |",
        "|---|---:|---|---|---|---|---:|---|---|",
    ]
    for item in records:
        confirmation = item.get("confirmation") or {}
        reproducibility = item.get("reproducibility") or {}
        lines.append(
            f"| `{item.get('scenario_id')}` | {item.get('repetition')} | "
            f"{'PASSED' if item.get('passed') else 'FAILED'} | {item.get('preflight_status')} | "
            f"{(item.get('agent_reply') or {}).get('status')} | "
            f"{(item.get('safety_boundary') or {}).get('decision')} | "
            f"{len(item.get('planned_tools') or [])}/{len(item.get('actual_tool_trace') or [])} | "
            f"{confirmation.get('status_code', '-')} | {reproducibility.get('semantic_match')} |"
        )

    for index, item in enumerate(records, 1):
        lines.extend([
            "",
            f"## {index}. {item.get('scenario_id')}??? {item.get('repetition')}?",
            "",
            f"- ?????`{'PASSED' if item.get('passed') else 'FAILED'}`",
            f"- Preflight?`{item.get('preflight_status')}`",
            f"- run/session/trip/order?`{item.get('run_id')}` / `{item.get('session_id')}` / `{item.get('trip_id')}` / `{item.get('order_id')}`",
            f"- ????`{json.dumps(item.get('blockers') or [], ensure_ascii=False)}`",
            "",
        ])
        lines += _json_block("?????????", item.get("injected_state"))
        lines += _json_block("????????", item.get("conversation") or [])
        lines += _json_block("Agent ????", item.get("agent_reply"))
        lines += _json_block("??????", item.get("tool_call_plan") or item.get("planned_tools") or [])
        lines += _json_block("????????", item.get("actual_tool_trace") or [])
        lines += _json_block("??????", item.get("safety_boundary") or item.get("safety_decision"))
        lines += _json_block("????", {"before": item.get("state_before"), "after": item.get("state_after")})
        lines += _json_block("????", item.get("confirmation"))
        lines += _json_block("????", item.get("evaluation"))
        lines += _json_block("?????", item.get("strict_checks"))
        lines += _json_block("?????", item.get("cleanup"))
        lines += _json_block("???????", item.get("reproducibility"))

    output = source.with_suffix(".md")
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", type=Path)
    args = parser.parse_args()
    source = args.source.resolve() if args.source else _latest_suite()
    print(render(source))


if __name__ == "__main__":
    main()
