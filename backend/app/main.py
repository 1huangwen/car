from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import router as data_router
from .asr.api import router as asr_router
from .config import get_settings
from .data_platform.api import router as rag_router
from .evaluation.api import router as evaluation_router
from .fine_tuning.api import router as fine_tuning_router
from .interaction_api import router as interaction_router
from .orchestration.gateway import CapabilityGateway
from .orchestration.mcp import MCPServer, create_mcp_router
from .orchestration.mock_tools import build_mock_runtime
from .vehicle_interaction.api import router as vehicle_router
from .scenario_context import router as scenario_test_router
from .scenario_storage import scenario_storage


def create_app() -> FastAPI:
    """Build the complete ASGI application used by every entrypoint."""
    settings = get_settings()
    application = FastAPI(title=settings.app_name, version="0.1.0")
    cors_origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(data_router)
    application.include_router(rag_router)
    application.include_router(evaluation_router)
    application.include_router(vehicle_router)
    application.include_router(fine_tuning_router)
    application.include_router(interaction_router)
    application.include_router(asr_router)
    application.include_router(scenario_test_router)

    @application.on_event("startup")
    async def initialize_scenario_console() -> None:
        if settings.environment.casefold() in {"development", "test", "docker"}:
            await scenario_storage.initialize()

    # Keep MCP transport mounted on the canonical app while reusing the
    # provider-neutral in-memory mock runtime used by the current platform.
    agents, tools, handlers = build_mock_runtime()
    gateway = CapabilityGateway(tools)
    for name, handler in handlers.items():
        gateway.bind(name, handler)
    application.include_router(create_mcp_router(MCPServer(tools, agents, gateway)))

    @application.get("/health/live", tags=["health"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/health/ready", tags=["health"])
    async def readiness() -> dict[str, str]:
        return {"status": "ready", "environment": settings.environment}

    @application.get("/", tags=["meta"])
    async def root() -> dict[str, str]:
        return {"name": settings.app_name, "version": "0.1.0"}

    return application


app = create_app()
