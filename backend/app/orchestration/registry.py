from __future__ import annotations

from typing import Any

from .models import AgentSpec, ToolSpec


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        existing = self._tools.get(spec.name)
        if existing and existing.version != spec.version:
            raise ValueError(f"tool {spec.name!r} already registered at {existing.version}")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"unknown tool: {name}") from exc

    def list(self) -> tuple[ToolSpec, ...]:
        return tuple(self._tools.values())


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    def register(self, spec: AgentSpec) -> AgentSpec:
        if spec.agent_id in self._agents:
            raise ValueError(f"agent {spec.agent_id!r} already registered")
        unknown_capabilities = set(spec.capability_tools) - set(spec.capabilities)
        unknown_tools = set(spec.capability_tools.values()) - set(spec.allowed_tools)
        if unknown_capabilities or unknown_tools:
            raise ValueError("capability_tools must reference declared capabilities and allowed tools")
        self._agents[spec.agent_id] = spec
        return spec

    def register_manifest(self, manifest: dict[str, Any] | AgentSpec) -> AgentSpec:
        """Register a provider-neutral custom Agent manifest."""
        return self.register(manifest if isinstance(manifest, AgentSpec) else AgentSpec.model_validate(manifest))

    def get(self, agent_id: str) -> AgentSpec:
        try:
            return self._agents[agent_id]
        except KeyError as exc:
            raise KeyError(f"unknown agent: {agent_id}") from exc

    def find_by_capability(self, capability: str) -> tuple[AgentSpec, ...]:
        return tuple(a for a in self._agents.values() if a.enabled and capability in a.capabilities)

    def find_by_tool(self, tool: str) -> tuple[AgentSpec, ...]:
        return tuple(a for a in self._agents.values() if a.enabled and tool in a.allowed_tools)

    def manifest(self) -> tuple[dict[str, Any], ...]:
        return tuple(agent.model_dump(mode="json") for agent in self._agents.values())

    def disable(self, agent_id: str) -> None:
        self._agents[agent_id] = self.get(agent_id).model_copy(update={"enabled": False})

    def enable(self, agent_id: str) -> None:
        self._agents[agent_id] = self.get(agent_id).model_copy(update={"enabled": True})

    def resolve(self, capability: str) -> tuple[AgentSpec, str]:
        agents = tuple(a for a in self._agents.values() if capability in a.capabilities)
        enabled = tuple(a for a in agents if a.enabled)
        if not enabled:
            fallback_ids = [a.fallback_agent_id for a in agents if a.fallback_agent_id]
            enabled = tuple(self._agents[item] for item in fallback_ids if item in self._agents and self._agents[item].enabled)
        agents = enabled
        if not agents:
            raise LookupError(f"no agent for capability: {capability}")
        agent = agents[0]
        tool = agent.capability_tools.get(capability)
        if tool is None and len(agent.allowed_tools) == 1:
            tool = next(iter(agent.allowed_tools))
        if tool is None:
            raise LookupError(f"agent has no explicit tool mapping for capability: {capability}")
        return agent, tool
