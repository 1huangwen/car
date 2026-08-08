from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from .config import get_settings
from .persistence import (
    load_scenario_run,
    load_scenario_runs,
    load_scenario_template,
    load_scenario_templates,
    save_scenario_run,
    upsert_scenario_template,
)
from .scenario_templates import built_in_templates


class ScenarioPersistenceError(RuntimeError):
    pass


class ScenarioStorage:
    """Durable in Docker/development; deterministic in-memory storage in tests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._initialized = False
        self._templates: dict[str, dict[str, Any]] = {}
        self._runs: dict[str, dict[str, Any]] = {}

    @property
    def memory_mode(self) -> bool:
        return get_settings().environment.casefold() == "test"

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._lock:
            if self._initialized:
                return
            now = datetime.now(timezone.utc)
            templates = built_in_templates()
            if self.memory_mode:
                for item in templates:
                    self._templates[item["template_id"]] = {
                        **deepcopy(item), "created_at": now, "updated_at": now,
                    }
            else:
                try:
                    for item in templates:
                        await upsert_scenario_template({
                            **item,
                            "created_at": now,
                            "updated_at": now,
                        })
                except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
                    raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc
            self._initialized = True

    async def templates(self) -> list[dict[str, Any]]:
        await self.initialize()
        if self.memory_mode:
            return [deepcopy(item) for item in self._templates.values() if not item.get("archived")]
        try:
            return await load_scenario_templates()
        except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
            raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc

    async def template(self, template_id: str) -> dict[str, Any] | None:
        await self.initialize()
        if self.memory_mode:
            value = self._templates.get(template_id)
            return deepcopy(value) if value is not None else None
        try:
            return await load_scenario_template(template_id)
        except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
            raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc

    async def save_template(self, values: dict[str, Any]) -> dict[str, Any]:
        await self.initialize()
        now = datetime.now(timezone.utc)
        stored = {**deepcopy(values), "updated_at": now}
        stored.setdefault("created_at", now)
        if self.memory_mode:
            self._templates[str(stored["template_id"])] = stored
            return deepcopy(stored)
        try:
            return await upsert_scenario_template(stored)
        except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
            raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc

    async def runs(self) -> list[dict[str, Any]]:
        await self.initialize()
        if self.memory_mode:
            return sorted((deepcopy(item) for item in self._runs.values()), key=lambda item: item["updated_at"], reverse=True)
        try:
            return await load_scenario_runs()
        except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
            raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc

    async def run(self, run_id: str) -> dict[str, Any] | None:
        await self.initialize()
        if self.memory_mode:
            value = self._runs.get(run_id)
            return deepcopy(value) if value is not None else None
        try:
            return await load_scenario_run(run_id)
        except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
            raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc

    async def save_run(self, values: dict[str, Any], *, save_revision: bool = False) -> dict[str, Any]:
        await self.initialize()
        stored = deepcopy(values)
        stored["updated_at"] = datetime.now(timezone.utc)
        stored.setdefault("created_at", stored["updated_at"])
        if self.memory_mode:
            self._runs[str(stored["run_id"])] = stored
            return deepcopy(stored)
        try:
            return await save_scenario_run(stored, save_revision=save_revision)
        except (SQLAlchemyError, OSError, TimeoutError, ImportError) as exc:
            raise ScenarioPersistenceError("scenario_postgresql_unavailable") from exc


scenario_storage = ScenarioStorage()
