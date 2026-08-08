from __future__ import annotations

from typing import Any

from .models import AgentSpec, ToolSpec
from .registry import AgentRegistry, ToolRegistry


async def mock_vehicle_status(payload: dict[str, Any]) -> dict[str, Any]:
    return {"vehicle_id": payload.get("vehicle_id", "demo"), "status": "parked", "mock": True}


def build_mock_runtime() -> tuple[AgentRegistry, ToolRegistry, dict[str, Any]]:
    tools = ToolRegistry()
    tool = tools.register(ToolSpec(name="vehicle.status", description="Read mock vehicle status", required_scopes=frozenset({"vehicle:read"})))
    agents = AgentRegistry()
    agents.register(AgentSpec(agent_id="vehicle-agent", capabilities=frozenset({"vehicle_status"}), allowed_tools=frozenset({tool.name}), capability_tools={"vehicle_status": tool.name}, risk_ceiling="low"))
    return agents, tools, {tool.name: mock_vehicle_status}
