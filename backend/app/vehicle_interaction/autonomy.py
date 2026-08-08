from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable

from app.model_gateway import AutonomousPlan, PlannedToolNode
from app.orchestration.models import ActorContext
from app.orchestration.orchestrator import Orchestrator


class DynamicPlanError(ValueError):
    def __init__(self, errors: Iterable[str]) -> None:
        self.errors = tuple(dict.fromkeys(str(item) for item in errors if item))
        super().__init__("?".join(self.errors) or "????????")


def build_capability_catalog(
    orchestrator: Orchestrator,
    query: str,
    *,
    context: dict[str, Any] | None = None,
    expanded: bool = False,
    candidate_limit: int = 14,
    pinned_tools: Iterable[str] = (),
    allowed_scopes: Iterable[str] | None = None,
) -> dict[str, object]:
    """Build a compact live catalog from the registries, never from scenario fixtures."""
    families: dict[str, list[str]] = defaultdict(list)
    rows: list[dict[str, object]] = []
    query_grams = _grams(query)
    actor_scopes = set(allowed_scopes) if allowed_scopes is not None else None
    for tool in orchestrator.gateway.tools.list():
        if actor_scopes is not None and set(tool.required_scopes) - actor_scopes:
            continue
        agents = orchestrator.agents.find_by_tool(tool.name)
        capabilities = sorted({
            capability
            for agent in agents
            for capability in agent.capabilities
            if agent.capability_tools.get(capability) in {None, tool.name}
        })
        family = tool.name.split(".", 1)[0]
        families[family].append(tool.name)
        searchable = f"{tool.name} {tool.description} {' '.join(capabilities)}"
        overlap = len(query_grams & _grams(searchable))
        rows.append({
            "tool": tool.name,
            "description": tool.description[:72],
            "side_effect": "read" if tool.side_effect in {"none", "read"} else tool.side_effect,
            "required_permission": sorted(tool.required_scopes)[0] if tool.required_scopes else None,
            "capabilities": capabilities,
            "agents": [agent.agent_id for agent in agents],
            "input_schema": _compact_schema(tool.input_schema),
            "dependency_hints": list(tool.dependency_hints),
            "recommended_dependency_hints": list(tool.recommended_dependency_hints),
            "required_context_paths": list(tool.required_context_paths),
            "safety_recovery": tool.safety_recovery,
            "_score": overlap,
        })
    available_rows = [
        row for row in rows
        if not row["required_context_paths"]
        or all(_context_path_available(context, path) for path in row["required_context_paths"])
    ]
    unavailable_rows = [row for row in rows if row not in available_rows]
    available_rows.sort(key=lambda item: (-int(item["_score"]), str(item["tool"])))
    unavailable_rows.sort(key=lambda item: (-int(item["_score"]), str(item["tool"])))
    # Expanded discovery still searches the complete live registry, but sends
    # only the strongest candidates rather than every tool description.
    expanded_limit = min(len(available_rows), max(candidate_limit, 22))
    chosen = _balanced_candidates(
        available_rows, expanded_limit if expanded else candidate_limit
    )
    chosen_names = {str(item["tool"]) for item in chosen}
    pinned = {str(item) for item in pinned_tools}
    chosen.extend(
        row for row in available_rows
        if str(row["tool"]) in pinned and str(row["tool"]) not in chosen_names
    )
    return {
        "source": "live_agent_and_tool_registries",
        "families": {key: sorted(value) for key, value in sorted(families.items())},
        "tools": [{key: value for key, value in row.items() if key != "_score"} for row in chosen],
        "unavailable_tools": [
            {
                "tool": str(row["tool"]),
                "missing_context": [
                    path for path in row["required_context_paths"]
                    if not _context_path_available(context, path)
                ],
            }
            for row in unavailable_rows[:5]
        ],
        "tool_count": len(rows),
        "expanded": expanded,
    }


def _context_path_available(context: dict[str, Any] | None, path: str) -> bool:
    if context is None:
        return True
    values: list[Any] = [context]
    for part in path.split("."):
        next_values: list[Any] = []
        for value in values:
            if part == "*" and isinstance(value, list):
                next_values.extend(value)
            elif part == "*" and isinstance(value, dict):
                next_values.extend(value.values())
            elif isinstance(value, dict) and part in value:
                next_values.append(value[part])
        if not next_values:
            return False
        values = next_values
    return any(value not in (None, "", [], {}) for value in values)


def _balanced_candidates(
    rows: list[dict[str, object]], candidate_limit: int
) -> list[dict[str, object]]:
    """Keep the prompt compact while retaining side-effect peers of read tools."""
    if len(rows) <= candidate_limit:
        return list(rows)
    reserve = min(4, max(2, candidate_limit // 5))
    chosen = list(rows[: max(1, candidate_limit - reserve)])
    chosen_names = {str(item["tool"]) for item in chosen}
    read_tokens = set().union(*(
        _tool_tokens(str(item["tool"]))
        for item in chosen
        if item.get("side_effect") == "read"
    ))
    peers = [
        item for item in rows
        if str(item["tool"]) not in chosen_names
        and item.get("side_effect") in {"write", "external"}
        and (_tool_tokens(str(item["tool"])) & read_tokens)
    ]
    peers.sort(key=lambda item: (
        -len(_tool_tokens(str(item["tool"])) & read_tokens),
        -int(item["_score"]),
        str(item["tool"]),
    ))
    for item in peers:
        if len(chosen) >= candidate_limit:
            break
        chosen.append(item)
        chosen_names.add(str(item["tool"]))
    for item in rows:
        if len(chosen) >= candidate_limit:
            break
        if str(item["tool"]) not in chosen_names:
            chosen.append(item)
            chosen_names.add(str(item["tool"]))
    return chosen


def _tool_tokens(tool_name: str) -> set[str]:
    ignored = {
        "read", "write", "get", "set", "apply", "prepare", "confirm",
        "activate", "search", "compare", "plan", "build", "offer",
    }
    tokens = {
        token.rstrip("s")
        for token in re.split(r"[._-]+", tool_name.casefold())
        if len(token) >= 4
    }
    return tokens - ignored


def compile_dynamic_plan(
    plan: AutonomousPlan,
    orchestrator: Orchestrator,
    actor: ActorContext,
) -> list[dict[str, object]]:
    if plan.next_action != "plan":
        if plan.tool_dag:
            raise DynamicPlanError(["???????????????? DAG"])
        return []
    if not plan.tool_dag:
        raise DynamicPlanError(["????????? DAG"])
    nodes = _complete_registered_dependencies(plan.tool_dag, orchestrator)
    return compile_dynamic_nodes(nodes, orchestrator, actor)


def _complete_registered_dependencies(
    nodes: Iterable[PlannedToolNode],
    orchestrator: Orchestrator,
) -> tuple[PlannedToolNode, ...]:
    """Insert only hard dependencies declared by the live ToolRegistry."""
    values = list(nodes)
    by_tool: dict[str, PlannedToolNode] = {}
    used_ids = {item.node_id for item in values}
    for item in values:
        by_tool.setdefault(item.tool, item)

    def node_id_for(tool_name: str) -> str:
        base = "registry_" + re.sub(r"[^a-zA-Z0-9_]+", "_", tool_name).strip("_")
        candidate = base or "registry_dependency"
        suffix = 2
        while candidate in used_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_ids.add(candidate)
        return candidate

    visiting: set[str] = set()

    def ensure(tool_name: str) -> None:
        if tool_name in visiting:
            return
        try:
            spec = orchestrator.gateway.tools.get(tool_name)
        except KeyError:
            return
        if tool_name not in by_tool and spec.side_effect not in {"none", "read"}:
            return
        visiting.add(tool_name)
        for dependency in spec.dependency_hints:
            ensure(dependency)
        visiting.remove(tool_name)
        if tool_name not in by_tool:
            by_tool[tool_name] = PlannedToolNode(
                node_id=node_id_for(tool_name),
                tool=tool_name,
                arguments={},
                argument_sources={},
                dependencies=(),
                purpose=f"?? {spec.description}",
                expected_output=spec.description,
                side_effect="read" if spec.side_effect in {"none", "read"} else spec.side_effect,
            )

    for item in tuple(values):
        ensure(item.tool)

    rebuilt: list[PlannedToolNode] = []
    for tool_name, item in by_tool.items():
        try:
            spec = orchestrator.gateway.tools.get(tool_name)
        except KeyError:
            rebuilt.append(item)
            continue
        required_ids = [
            by_tool[dependency].node_id
            for dependency in spec.dependency_hints
            if dependency in by_tool
        ]
        rebuilt.append(PlannedToolNode(
            node_id=item.node_id,
            tool=item.tool,
            arguments=dict(item.arguments),
            argument_sources=dict(item.argument_sources),
            dependencies=tuple(dict.fromkeys([*item.dependencies, *required_ids])),
            purpose=item.purpose,
            expected_output=item.expected_output,
            side_effect=item.side_effect,
        ))
    return tuple(rebuilt)


def compile_dynamic_nodes(
    nodes: Iterable[PlannedToolNode],
    orchestrator: Orchestrator,
    actor: ActorContext,
    *,
    prior_node_ids: Iterable[str] = (),
    read_only: bool = False,
) -> list[dict[str, object]]:
    values = tuple(nodes)
    prior_ids = set(prior_node_ids)
    errors: list[str] = []
    node_ids = [item.node_id for item in values]
    node_id_by_tool = {item.tool: item.node_id for item in values}
    if len(node_ids) != len(set(node_ids)):
        errors.append("node_id ????")
    known_ids = set(node_ids) | prior_ids
    compiled: list[dict[str, object]] = []
    for node in values:
        try:
            tool = orchestrator.gateway.tools.get(node.tool)
        except KeyError:
            errors.append(f"??????{node.tool}")
            continue
        if not prior_ids:
            for dependency_tool in tool.dependency_hints:
                dependency_node = node_id_by_tool.get(dependency_tool)
                if dependency_node is None:
                    errors.append(f"?????????{node.tool} ?? {dependency_tool}")
                elif dependency_node not in node.dependencies:
                    errors.append(f"????????{node.tool} ?????? {dependency_node}")
        actual_side_effect = "read" if tool.side_effect in {"none", "read"} else tool.side_effect
        if node.side_effect != actual_side_effect:
            errors.append(
                f"???????????{node.tool} ?? {actual_side_effect}????? {node.side_effect}"
            )
        if read_only and actual_side_effect != "read":
            errors.append(f"??????????????{node.tool}")
        missing_scopes = sorted(set(tool.required_scopes) - set(actor.scopes))
        if missing_scopes:
            errors.append(f"???????{node.tool} ?? {','.join(missing_scopes)}")
        agents = orchestrator.agents.find_by_tool(node.tool)
        if not agents:
            errors.append(f"??????????? Agent?{node.tool}")
            continue
        agent = agents[0]
        capability = next(
            (
                name for name, mapped_tool in agent.capability_tools.items()
                if mapped_tool == node.tool
            ),
            next(iter(agent.capabilities), ""),
        )
        if not capability:
            errors.append(f"Agent ????????{agent.agent_id}")
        unknown_dependencies = sorted(set(node.dependencies) - known_ids)
        if unknown_dependencies:
            errors.append(
                f"?? {node.node_id} ????????{','.join(unknown_dependencies)}"
            )
        if node.node_id in node.dependencies:
            errors.append(f"?????????{node.node_id}")
        for argument in node.arguments:
            source = node.argument_sources.get(argument)
            if not source:
                errors.append(f"???????{node.node_id}.{argument}")
            elif source not in {"user", "context", "workflow"} and source not in known_ids:
                errors.append(f"???????{node.node_id}.{argument}={source}")
            elif source in known_ids and source not in node.dependencies:
                errors.append(f"??????????????{node.node_id}.{argument}={source}")
        errors.extend(_validate_arguments(node.node_id, node.arguments, tool.input_schema))
        compiled.append({
            "node_id": node.node_id,
            "tool": node.tool,
            "capability": capability,
            "agent": agent.agent_id,
            "side_effect": actual_side_effect,
            "required_permission": sorted(tool.required_scopes)[0] if tool.required_scopes else None,
            "reason": node.purpose,
            "expected_output": node.expected_output,
            "dependencies": list(node.dependencies),
            "arguments": dict(node.arguments),
            "argument_sources": dict(node.argument_sources),
            "status": "planned",
            "planner_generated": True,
            "safety_recovery": bool(tool.safety_recovery),
        })
    errors.extend(_cycle_errors(compiled, prior_node_ids=prior_ids))
    if errors:
        raise DynamicPlanError(errors)
    return _topological_order(compiled, prior_node_ids=prior_ids)


def _cycle_errors(plan: list[dict[str, object]], *, prior_node_ids: set[str]) -> list[str]:
    remaining = {str(item["node_id"]): set(map(str, item["dependencies"])) - prior_node_ids for item in plan}
    completed = set(prior_node_ids)
    while remaining:
        ready = [node_id for node_id, dependencies in remaining.items() if dependencies <= completed]
        if not ready:
            return ["?? DAG ?????????????"]
        for node_id in ready:
            completed.add(node_id)
            remaining.pop(node_id)
    return []


def _topological_order(
    plan: list[dict[str, object]], *, prior_node_ids: set[str]
) -> list[dict[str, object]]:
    pending = list(plan)
    ordered: list[dict[str, object]] = []
    completed = set(prior_node_ids)
    while pending:
        ready = [item for item in pending if set(map(str, item["dependencies"])) <= completed]
        for item in ready:
            ordered.append(item)
            completed.add(str(item["node_id"]))
            pending.remove(item)
    return ordered


def _validate_arguments(
    node_id: str, arguments: dict[str, object], schema: dict[str, object]
) -> list[str]:
    errors: list[str] = []
    required = schema.get("required", [])
    if isinstance(required, list):
        for key in required:
            if key not in arguments:
                errors.append(f"?????????{node_id}.{key}")
    properties = schema.get("properties", {})
    if isinstance(properties, dict):
        for key in sorted(set(arguments) - set(properties)):
            errors.append(f"?????? Schema ????{node_id}.{key}")
        for key, value in arguments.items():
            expected = properties.get(key)
            if isinstance(expected, dict) and not _matches_type(value, expected.get("type")):
                errors.append(f"?????????{node_id}.{key}")
    return errors


def _matches_type(value: object, expected: object) -> bool:
    if not isinstance(expected, str):
        return True
    mapping = {
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    kind = mapping.get(expected)
    return True if kind is None else isinstance(value, kind)


def _compact_schema(schema: dict[str, object]) -> dict[str, object]:
    return {
        key: schema[key]
        for key in ("type", "properties", "required")
        if key in schema
    }


def _grams(value: str) -> set[str]:
    normalized = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", value.casefold())
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    grams = {normalized[index:index + 2] for index in range(len(normalized) - 1)}
    # Chinese user wording and registry descriptions often use different
    # compounds (for example ???? vs ???/???).  Single CJK characters
    # improve recall without expanding the catalog sent to the model.
    grams.update(char for char in normalized if "\u4e00" <= char <= "\u9fff")
    return grams
