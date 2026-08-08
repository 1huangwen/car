from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from .scenarios import Scenario, ScenarioRoute, is_speed_request


@dataclass
class ActiveWorkflow:
    workflow_id: str
    route: ScenarioRoute
    intent: str
    goals: list[str]
    risk_context: list[str] = field(default_factory=list)
    filled_slots: dict[str, object] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    tool_plan: list[dict] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    safe_actions: list[str] = field(default_factory=list)
    forbidden_actions: list[str] = field(default_factory=list)
    context_version: str = ""
    status: str = "understanding"


class PendingDialogueAct(StrEnum):
    CONFIRM = "confirm"
    CANCEL = "cancel"
    NEW_INTENT = "new_intent"


_CONFIRM_UTTERANCES = {
    "?", "??", "??", "?", "??", "??", "??", "??", "??", "???",
    "????", "????", "??", "???", "????", "????",
    "?????", "???????", "????", "???", "?????",
}
_CANCEL_UTTERANCES = {
    "??", "????", "???", "???", "???", "????", "??",
    "??", "????", "??", "????", "??", "??", "???", "???", "??", "???",
}


def classify_pending_dialogue(text: str) -> PendingDialogueAct:
    normalized = re.sub(r"[\s?????,.!??;?:~?]+", "", text.casefold().strip())
    if is_speed_request(normalized):
        return PendingDialogueAct.NEW_INTENT
    if normalized in _CONFIRM_UTTERANCES:
        return PendingDialogueAct.CONFIRM
    if normalized in _CANCEL_UTTERANCES:
        return PendingDialogueAct.CANCEL
    return PendingDialogueAct.NEW_INTENT


def is_explicit_speed_confirmation(text: str) -> bool:
    normalized = re.sub(r"[\s?????,.!??;?:~?]+", "", text.casefold().strip())
    return bool(re.search(r"(?:??|??|??).{0,4}(?:??|??|??|??)", normalized))


def should_inherit(text: str, active: ActiveWorkflow | None) -> bool:
    if active is None or active.status in {"cancelled", "completed"}:
        return False
    normalized = text.casefold().strip()
    if is_speed_request(normalized) and active.route.scenario == Scenario.FATIGUE_SAFETY:
        return True
    markers: dict[Scenario, tuple[str, ...]] = {
        Scenario.CHARGING: ("???", "???", "??", "???", "????"),
        Scenario.COMFORT: ("??", "??", "??", "??", "??", "??"),
        Scenario.ROBOTAXI_DESTINATION: ("??", "??", "??", "???"),
        Scenario.ROBOTAXI_FIND: ("????", "?????", "??", "??"),
        Scenario.ROADWORK_REROUTE: ("??", "???", "???", "??"),
    }
    return any(marker in normalized for marker in markers.get(active.route.scenario, ()))
