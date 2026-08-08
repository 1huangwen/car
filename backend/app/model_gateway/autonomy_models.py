from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlannedToolNode:
    node_id: str
    tool: str
    arguments: dict[str, object]
    argument_sources: dict[str, str]
    dependencies: tuple[str, ...]
    purpose: str
    expected_output: str
    side_effect: str


@dataclass(frozen=True)
class AutonomousPlan:
    inferred_scenario: str
    goals: tuple[str, ...]
    implicit_goals: tuple[str, ...]
    constraints: tuple[str, ...]
    entities: dict[str, object]
    risk_cues: tuple[str, ...]
    missing_information: tuple[str, ...]
    confidence: float
    next_action: str
    clarification_question: str
    capability_queries: tuple[str, ...]
    tool_dag: tuple[PlannedToolNode, ...]
    execution_intent: str = "unspecified"
    attempt_count: int = 1
    attempt_latencies_ms: tuple[int, ...] = ()
    model_name: str = ""


@dataclass(frozen=True)
class SynthesisResult:
    inferred_scenario: str
    user_reply: str
    service_plan: tuple[dict[str, object], ...]
    evidence: tuple[dict[str, object], ...]
    selected_side_effect_tools: tuple[str, ...]
    additional_read_dag: tuple[PlannedToolNode, ...]
    needs_more_data: bool
    missing_information: tuple[str, ...]
    execution_intent: str = "unspecified"
    attempt_count: int = 1
    attempt_latencies_ms: tuple[int, ...] = ()
    model_name: str = ""
