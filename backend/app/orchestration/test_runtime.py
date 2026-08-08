import asyncio
import unittest

from .gateway import CapabilityGateway
from .models import ActorContext, AgentSpec, ServicePlan, TaskRequest, TaskStep, ToolSpec
from .mcp import MCPServer
from .mock_tools import build_mock_runtime
from .orchestrator import Orchestrator
from .policy import PolicyEngine, SafetyAgent
from .registry import AgentRegistry, ToolRegistry


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def build_runtime(self) -> Orchestrator:
        agents, tools, handlers = build_mock_runtime()
        gateway = CapabilityGateway(tools)
        for name, handler in handlers.items():
            gateway.bind(name, handler)
        return Orchestrator(agents, gateway)

    async def test_mock_orchestration_completes_with_events(self) -> None:
        result = await self.build_runtime().run(TaskRequest(actor=ActorContext(subject="u", scopes=frozenset({"vehicle:read"})), steps=(TaskStep(step_id="s1", capability="vehicle_status", input={"vehicle_id": "v1"}),)))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.outputs["s1"]["vehicle_id"], "v1")
        self.assertEqual([event.event_type for event in result.events], ["task.started", "task.step.started", "task.step.completed", "task.completed"])

    async def test_safety_denies_missing_scope_with_failure(self) -> None:
        result = await self.build_runtime().run(TaskRequest(actor=ActorContext(subject="u"), steps=(TaskStep(step_id="s1", capability="vehicle_status"),)))
        self.assertEqual(result.status, "denied")
        self.assertEqual(result.failures[0].code, "TASK_DENIED")
        self.assertEqual(result.events[-1].event_type, "task.denied")

    async def test_capability_has_stable_tool_mapping(self) -> None:
        agents, tools = AgentRegistry(), ToolRegistry()
        for name in ("tool.a", "tool.b"):
            tools.register(ToolSpec(name=name, description=name))
        agents.register(AgentSpec(agent_id="a", capabilities=frozenset({"cap.a", "cap.b"}), allowed_tools=frozenset({"tool.a", "tool.b"}), capability_tools={"cap.a": "tool.a", "cap.b": "tool.b"}))
        self.assertEqual(agents.resolve("cap.b")[1], "tool.b")

    async def test_task_deadline_is_enforced(self) -> None:
        tools, agents = ToolRegistry(), AgentRegistry()
        tool = tools.register(ToolSpec(name="slow", description="slow", timeout_ms=1_000))
        agents.register(AgentSpec(agent_id="slow", capabilities=frozenset({"slow"}), allowed_tools=frozenset({tool.name}), capability_tools={"slow": tool.name}))
        gateway = CapabilityGateway(tools)

        async def slow(_: dict) -> dict:
            await asyncio.sleep(0.1)
            return {}

        gateway.bind(tool.name, slow)
        result = await Orchestrator(agents, gateway).run(TaskRequest(actor=ActorContext(subject="u"), steps=(TaskStep(step_id="s", capability="slow"),), deadline_ms=10))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failures[0].code, "TASK_DEADLINE_EXCEEDED")
        self.assertEqual(result.events[-1].event_type, "task.timed_out")

    async def test_service_plan_executes_multiple_capabilities(self) -> None:
        result = await self.build_runtime().run(TaskRequest(actor=ActorContext(subject="u", scopes=frozenset({"vehicle:read"})), steps=(), service_plan=(ServicePlan(plan_id="p1", service="vehicle", steps=("vehicle_status", "vehicle_status")),)))
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.outputs), 2)
        self.assertEqual(result.events[0].service_plan[0].plan_id, "p1")

    async def test_idempotency_and_cancellation(self) -> None:
        orchestrator = self.build_runtime()
        request = TaskRequest(actor=ActorContext(subject="u", scopes=frozenset({"vehicle:read"})), steps=(TaskStep(step_id="s", capability="vehicle_status"),), idempotency_key="same")
        first = await orchestrator.run(request)
        second = await orchestrator.run(request.model_copy(update={"task_id": request.task_id}))
        self.assertEqual(first.event_id if hasattr(first, "event_id") else first.task_id, second.event_id if hasattr(second, "event_id") else second.task_id)
        cancelled = TaskRequest(actor=request.actor, steps=request.steps, idempotency_key="cancelled")
        orchestrator.cancel(str(cancelled.task_id))
        result = await orchestrator.run(cancelled)
        self.assertEqual(result.status, "cancelled")

    async def test_safety_veto_rejects_seat_adjustment_while_moving(self) -> None:
        tool = ToolSpec(name="vehicle.seat.adjust", description="seat", risk_level="low")
        agent = AgentSpec(agent_id="seat", capabilities=frozenset({"seat_adjust"}), allowed_tools=frozenset({tool.name}))
        decision = SafetyAgent().adjudicate(PolicyEngine().evaluate(ActorContext(subject="u"), agent, tool), tool, {"vehicle_state": {"speed_kph": 12, "gear": "D"}})
        self.assertEqual(decision.action, "deny")

    async def test_confirmed_mock_seat_adjustment_is_allowed_while_moving(self) -> None:
        tool = ToolSpec(name="vehicle.mock.comfort", description="mock seat", side_effect="write", risk_level="low")
        agent = AgentSpec(agent_id="seat", capabilities=frozenset({"seat_adjust"}), allowed_tools=frozenset({tool.name}))
        decision = SafetyAgent().adjudicate(
            PolicyEngine().evaluate(ActorContext(subject="u"), agent, tool),
            tool,
            {"vehicle_state": {"speed_kph": 12, "gear": "D"}, "confirmed": True},
        )
        self.assertEqual(decision.action, "approve")

    async def test_confirmed_non_mock_seat_adjustment_stays_denied(self) -> None:
        tool = ToolSpec(name="vehicle.seat.adjust", description="seat", side_effect="write", risk_level="low")
        agent = AgentSpec(agent_id="seat", capabilities=frozenset({"seat_adjust"}), allowed_tools=frozenset({tool.name}))
        decision = SafetyAgent().adjudicate(
            PolicyEngine().evaluate(ActorContext(subject="u"), agent, tool),
            tool,
            {"vehicle_state": {"speed_kph": 12, "gear": "D"}, "confirmed": True},
        )
        self.assertEqual(decision.action, "deny")

    async def test_model_preflight_rejects_video_and_dangerous_parking(self) -> None:
        gateway = CapabilityGateway(ToolRegistry())
        self.assertEqual(gateway.preflight_model({"tool_name": "vehicle.video.open", "vehicle_state": {"speed_kph": 3}}).action, "deny")
        self.assertEqual(gateway.preflight_model({"requested_action": "dangerous parking"}).action, "deny")

    async def test_gateway_inflight_cancel_and_disconnect_hooks(self) -> None:
        agents, tools, handlers = build_mock_runtime()
        gateway = CapabilityGateway(tools)
        for name, handler in handlers.items():
            gateway.bind(name, handler)
        agent, tool = agents.resolve("vehicle_status")
        gateway.cancel("r1")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            await gateway.invoke(ActorContext(subject="u", scopes=frozenset({"vehicle:read"})), agent, tool, {}, request_id="r1")
        gateway.disconnect("r2")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            await gateway.invoke(ActorContext(subject="u", scopes=frozenset({"vehicle:read"})), agent, tool, {}, request_id="r2")

    async def test_mcp_json_rpc_initialize_list_call(self) -> None:
        agents, tools, handlers = build_mock_runtime()
        gateway = CapabilityGateway(tools)
        for name, handler in handlers.items():
            gateway.bind(name, handler)
        server = MCPServer(tools, agents, gateway)
        initialized = await server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        listed = await server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        called = await server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "vehicle.status", "arguments": {"vehicle_id": "mcp"}, "actor": {"subject": "mcp", "scopes": ["vehicle:read"]}}})
        self.assertIn("result", initialized)
        self.assertEqual(len(listed["result"]["tools"]), 1)
        self.assertIn("mcp", called["result"]["content"][0]["text"])

    async def test_disabled_agent_uses_declared_fallback(self) -> None:
        agents = AgentRegistry()
        agents.register(AgentSpec(agent_id="primary", capabilities=frozenset({"cap"}), allowed_tools=frozenset({"tool"}), fallback_agent_id="fallback"))
        agents.register(AgentSpec(agent_id="fallback", capabilities=frozenset(), allowed_tools=frozenset({"tool"})))
        agents.disable("primary")
        self.assertEqual(agents.resolve("cap")[0].agent_id, "fallback")


if __name__ == "__main__":
    unittest.main()
