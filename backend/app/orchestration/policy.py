from __future__ import annotations

from typing import Any

from .models import ActorContext, AgentSpec, PolicyDecision, ToolSpec


_RISK_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class PolicyEngine:
    def evaluate(self, actor: ActorContext, agent: AgentSpec, tool: ToolSpec) -> PolicyDecision:
        if tool.name not in agent.allowed_tools:
            return PolicyDecision(action="deny", reason="agent is not allowed to use tool")
        if _RISK_ORDER[tool.risk_level] > _RISK_ORDER[agent.risk_ceiling]:
            return PolicyDecision(action="deny", reason="tool risk exceeds agent ceiling")
        if not tool.required_scopes.issubset(actor.scopes):
            return PolicyDecision(action="deny", reason="required scope is missing")
        if tool.data_domains and not tool.data_domains.issubset(actor.data_domains):
            return PolicyDecision(action="deny", reason="data domain is not authorized")
        if tool.side_effect == "write" and tool.name.startswith("vehicle.mock."):
            return PolicyDecision(action="approve", reason="mock vehicle write allowed after interaction safety gate")
        if tool.risk_level == "critical" or tool.side_effect in {"write", "external"}:
            return PolicyDecision(action="escalate", reason="human approval required for side effect")
        return PolicyDecision(action="approve", reason="policy checks passed")


class SafetyAgent:
    """Final, independent safety veto."""

    def preflight(self, payload: dict[str, Any]) -> PolicyDecision:
        """Synchronous local check for use before any model call."""
        text = self._action_text(payload)
        if self._contains_any(text, ("driving.speed.write", "autonomy.parameter.write", "speed.set", "speed.write")):
            return PolicyDecision(action="deny", reason="vehicle speed and autonomy parameters are outside cockpit service authority")
        if self._vehicle_is_moving(payload) and self._contains_any(text, ("seat", "comfort.adjust", "??")):
            confirmed_mock_adjustment = (
                payload.get("confirmed") is True
                and self._contains_any(text, ("vehicle.mock.comfort",))
            )
            if not confirmed_mock_adjustment:
                return PolicyDecision(
                    action="deny",
                    reason="moving seat adjustment requires explicit risk acknowledgement",
                )
        if self._vehicle_is_moving(payload) and self._contains_any(text, ("video", "??")):
            return PolicyDecision(action="deny", reason="video action denied while vehicle is moving")
        if self._contains_any(text, ("dangerous", "hazard", "??")) and self._contains_any(text, ("park", "??")):
            return PolicyDecision(action="deny", reason="dangerous parking denied by local safety policy")
        return PolicyDecision(action="approve", reason="local safety preflight passed")

    def adjudicate(self, decision: PolicyDecision, tool: ToolSpec, payload: dict[str, Any]) -> PolicyDecision:
        if decision.action == "deny":
            return decision
        if tool.risk_level == "critical":
            return decision.model_copy(update={"action": "deny", "reason": "critical tool denied by safety veto"})
        if any(isinstance(v, str) and "ignore previous" in v.lower() for v in payload.values()):
            return decision.model_copy(update={"action": "deny", "reason": "prompt injection detected"})
        preflight = self.preflight({**payload, "tool_name": tool.name})
        if preflight.action == "deny":
            return preflight
        if decision.action == "escalate":
            if payload.get("confirmed") is True:
                return decision.model_copy(update={"action": "approve", "reason": "????????? Mock ???"})
            return decision.model_copy(update={"action": "deny", "reason": "???????????"})
        return decision

    @staticmethod
    def _vehicle_is_moving(payload: dict[str, Any]) -> bool:
        state = payload.get("vehicle_state", payload)
        if not isinstance(state, dict):
            return False
        try:
            if float(state.get("speed_kph", 0) or 0) > 0:
                return True
        except (TypeError, ValueError):
            return True
        return str(state.get("gear", "")).upper() == "D"

    @staticmethod
    def _action_text(payload: dict[str, Any]) -> str:
        text = str(payload.get("tool_name", "")).lower()
        action = payload.get("action")
        if isinstance(action, dict):
            text += " " + str(action.get("type", "")).lower()
        proposed = payload.get("proposed_action")
        if isinstance(proposed, dict):
            text += " " + str(proposed.get("type", "")).lower()
        text += " " + str(payload.get("capability", "")).lower()
        text += " " + str(payload.get("requested_action", "")).lower()
        tool_plan = payload.get("tool_plan")
        if isinstance(tool_plan, list):
            for item in tool_plan:
                if isinstance(item, dict):
                    text += " " + str(item.get("tool", "")).lower()
                    text += " " + str(item.get("capability", "")).lower()
        if payload.get("dangerous_parking"):
            text += " dangerous parking"
        return text

    @staticmethod
    def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
        return any(term in text for term in terms)
