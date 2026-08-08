from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .gateway import CapabilityGateway
from .models import ActorContext
from .registry import AgentRegistry, ToolRegistry


class MCPServer:
    """Small JSON-RPC MCP surface; transport remains separately mountable."""

    def __init__(self, tools: ToolRegistry, agents: AgentRegistry, gateway: CapabilityGateway) -> None:
        self.tools, self.agents, self.gateway = tools, agents, gateway

    async def handle(self, message: dict[str, Any]) -> dict[str, Any]:
        request_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}
        try:
            if method == "initialize":
                result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "car-orchestration", "version": "1.0.0"}}
            elif method == "tools/list":
                result = {"tools": [self._tool_json(tool) for tool in self.tools.list()]}
            elif method == "tools/call":
                result = {"content": [{"type": "text", "text": json.dumps(await self._call(params), ensure_ascii=False)}]}
            else:
                return self._error(request_id, -32601, f"method not found: {method}")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except (KeyError, LookupError) as exc:
            return self._error(request_id, -32602, str(exc))
        except PermissionError as exc:
            return self._error(request_id, -32001, str(exc))
        except Exception as exc:
            return self._error(request_id, -32000, str(exc))

    async def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params["name"])
        arguments = params.get("arguments") or {}
        candidates = self.agents.find_by_tool(name)
        if not candidates:
            raise LookupError(f"no enabled agent for tool: {name}")
        agent = self.agents.get(params["agent_id"]) if params.get("agent_id") else candidates[0]
        actor = ActorContext.model_validate(params.get("actor") or {"subject": "mcp"})
        return await self.gateway.invoke(actor, agent, name, arguments, request_id=params.get("request_id"))

    @staticmethod
    def _tool_json(tool: Any) -> dict[str, Any]:
        return {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def create_mcp_router(server: MCPServer) -> APIRouter:
    router = APIRouter()

    @router.post("/mcp")
    async def rpc(request: Request) -> JSONResponse:
        return JSONResponse(await server.handle(await request.json()))

    @router.get("/mcp/sse")
    async def sse() -> StreamingResponse:
        async def events() -> AsyncIterator[str]:
            yield "event: endpoint\ndata: /mcp\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    return router


def create_mcp_app(server: MCPServer) -> FastAPI:
    app = FastAPI(title="MCP Orchestration")
    app.include_router(create_mcp_router(server))
    return app
