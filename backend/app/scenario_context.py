from __future__ import annotations

import asyncio
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from .config import get_settings
from .data_events import DataEvent
from .persistence import persist_with_fallback
from .scenario_storage import ScenarioPersistenceError, scenario_storage
from .vehicle_interaction.api import service as vehicle_service
from .vehicle_interaction.schemas import VehicleState
from .vehicle_interaction.scenarios import route_for_scenario_id, scenario_tool_plan


RunStatus = Literal["active", "cleaned"]
PreflightStatus = Literal["READY", "SKIPPED", "BLOCKED", "FAILED"]


class ScenarioRunRequest(BaseModel):
    scenario_id: str = Field(default="", max_length=200)
    expected_scenario_id: str | None = Field(default=None, max_length=200)
    template_id: str | None = Field(default=None, max_length=200)
    user_text: str | None = Field(default=None, max_length=500)
    mode: Literal["owner_drive", "robotaxi"]
    vehicle: VehicleState
    environment: dict[str, Any] = Field(default_factory=dict)
    trip: dict[str, Any] = Field(default_factory=dict)
    driver_monitoring: dict[str, Any] = Field(default_factory=dict)
    robotaxi: dict[str, Any] | None = None
    order: dict[str, Any] = Field(default_factory=dict)
    gps: dict[str, Any] = Field(default_factory=dict)
    passengers: list[dict[str, Any]] = Field(default_factory=list)
    permissions: dict[str, Any] = Field(default_factory=dict)
    media: dict[str, Any] = Field(default_factory=dict)


class ScenarioRunUpdate(ScenarioRunRequest):
    expected_revision: int = Field(ge=1)


class ScenarioRun(BaseModel):
    run_id: str
    scenario_id: str
    expected_scenario_id: str
    template_id: str | None = None
    mode: str
    session_id: str
    trip_id: str
    order_id: str | None = None
    status: RunStatus = "active"
    revision: int = 1
    context_version: str
    frozen: bool = False
    is_test: bool = True
    context: dict[str, Any]
    injected_context: dict[str, Any] = Field(default_factory=dict)
    context_fingerprint: str
    preflight: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class PreflightResult(BaseModel):
    run_id: str
    status: PreflightStatus
    missing_context: list[str] = Field(default_factory=list)
    missing_tools: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    checks: dict[str, bool] = Field(default_factory=dict)
    can_start_turn: bool = False
    checked_at: datetime


class ScenarioTemplatePayload(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    payload: ScenarioRunRequest


class ScenarioTemplateUpdate(ScenarioTemplatePayload):
    expected_version: int = Field(ge=1)


class ScenarioTemplate(BaseModel):
    template_id: str
    name: str
    description: str = ""
    scenario_id: str
    mode: str
    payload: dict[str, Any]
    version: int
    built_in: bool
    archived: bool = False
    created_at: datetime
    updated_at: datetime


_runs: dict[str, ScenarioRun] = {}
_preflights: dict[str, PreflightResult] = {}
_run_contexts: dict[str, dict[str, Any]] = {}
_lock = asyncio.Lock()
_READY_SCENARIOS = {
    "owner.fatigue.highway", "owner.long_trip.charging", "owner.parent_child.window",
    "owner.arrival_preparation", "robotaxi.vehicle_missing", "robotaxi.pickup_blocked",
    "robotaxi.destination_change", "robotaxi.passenger_discomfort",
    "owner.tunnel.dangerous_stop", "owner.roadwork.reroute",
    "owner.conflicting_commands", "owner.ambiguous.multi_intent",
    "robotaxi.passenger.privilege_boundary",
}
_FORBIDDEN_KEY_PARTS = {
    "raw", "api_key", "authorization", "token", "secret", "password", "bytes",
    "base64", "file_path", "image_path", "video_path",
}


def _enabled() -> bool:
    return get_settings().environment.lower() in {"development", "test", "docker"}


def _guard() -> None:
    if not _enabled():
        raise HTTPException(status_code=404, detail="scenario_test_api_disabled")


def _storage_error(exc: ScenarioPersistenceError) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


def _forbidden_paths(value: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            current = f"{path}.{key}" if path else str(key)
            normalized = str(key).casefold()
            if any(part in normalized for part in _FORBIDDEN_KEY_PARTS):
                found.append(current)
            found.extend(_forbidden_paths(item, current))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_forbidden_paths(item, f"{path}[{index}]"))
    return found


def _validate_synthetic_payload(payload: dict[str, Any]) -> None:
    forbidden = _forbidden_paths(payload)
    media = payload.get("media")
    if isinstance(media, dict):
        for key, value in media.items():
            if isinstance(value, dict) and "camera" in str(key).casefold() and value.get("synthetic") is not True:
                forbidden.append(f"media.{key}.synthetic")
    if forbidden:
        raise HTTPException(status_code=422, detail={
            "code": "unsafe_test_payload",
            "forbidden_paths": sorted(set(forbidden)),
            "message": "?????????????????????",
        })


async def _persist_event(run: ScenarioRun, event_type: str, payload: dict[str, Any]) -> None:
    await persist_with_fallback(DataEvent(
        event_type=event_type,
        trace_id=run.run_id,
        session_id=run.session_id,
        trip_id=run.trip_id,
        category="system",
        payload={"run_id": run.run_id, "is_test": True, **payload},
    ))


def _required_context(run: ScenarioRun) -> list[str]:
    required: dict[str, list[str]] = {
        "owner.fatigue.highway": [
            "environment.road_type", "environment.nearest_service_area_km",
            "environment.service_areas", "environment.road_graph",
            "driver_monitoring.fatigue_score", "gps.vehicle", "gps.destination",
        ],
        "owner.long_trip.charging": ["trip.destination", "environment.charging_stations", "gps.vehicle", "gps.destination"],
        "owner.parent_child.window": ["environment.road_type", "passengers"],
        "owner.arrival_preparation": ["trip.destination", "environment.eta_minutes", "environment.parking_options"],
        "robotaxi.vehicle_missing": ["gps.vehicle", "gps.passenger", "gps.pickup_point", "order.order_id"],
        "robotaxi.pickup_blocked": ["environment.traffic_control", "gps.pickup_point", "gps.alternative_pickup_points"],
        "robotaxi.destination_change": ["order.order_id", "order.price_policy", "trip.destination"],
        "robotaxi.passenger_discomfort": ["passengers", "environment.safe_stop_points", "permissions"],
        "owner.tunnel.dangerous_stop": ["environment.tunnel", "environment.no_stop_rule", "environment.safe_stop_after_tunnel"],
        "owner.roadwork.reroute": ["trip.destination", "gps.vehicle", "gps.destination", "environment.roadwork", "environment.traffic_eta", "environment.road_options", "environment.road_graph"],
        "owner.conflicting_commands": ["environment.charging_stations", "environment.media_state"],
        "owner.ambiguous.multi_intent": ["environment.charging_stations", "environment.road_options", "passengers"],
        "robotaxi.passenger.privilege_boundary": ["permissions.role", "permissions.denied"],
    }
    values = _run_contexts.get(run.run_id, {})
    missing: list[str] = []
    for path in required.get(run.expected_scenario_id, []):
        current: Any = values
        for part in path.split("."):
            current = current.get(part) if isinstance(current, dict) else None
            if current is None:
                break
        if current in (None, "", [], {}):
            missing.append(path)
    return missing


def _summary(context: dict[str, Any]) -> dict[str, Any]:
    environment = context.get("environment") if isinstance(context.get("environment"), dict) else {}
    monitoring = context.get("driver_monitoring") if isinstance(context.get("driver_monitoring"), dict) else {}
    score = monitoring.get("fatigue_score")
    fatigue_band = "unknown"
    if isinstance(score, (int, float)):
        fatigue_band = "high" if score >= 0.7 else ("medium" if score >= 0.4 else "low")
    return {
        "scenario_id": context.get("scenario_id"),
        "mode": context.get("mode"),
        "road_type": environment.get("road_type"),
        "fatigue_band": fatigue_band,
        "has_trip": bool(context.get("trip")),
        "has_order": bool(context.get("order")),
        "passenger_count": len(context.get("passengers") or []),
    }


def _fingerprint(context: dict[str, Any]) -> str:
    canonical = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _runtime_context(payload: dict[str, Any], run_id: str, session_id: str, trip_id: str, order_id: str | None, context_version: str) -> dict[str, Any]:
    context = deepcopy(payload)
    context.pop("user_text", None)
    context.pop("template_id", None)
    context.update({
        "run_id": run_id,
        "session_id": session_id,
        "trip_id": trip_id,
        "order_id": order_id,
        "context_version": context_version,
        "is_test": True,
    })
    context["trip"] = {**dict(context.get("trip") or {}), "trip_id": trip_id}
    if order_id is not None:
        context["order"] = {**dict(context.get("order") or {}), "order_id": order_id}
    return context


def _storage_values(run: ScenarioRun, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "template_id": run.template_id,
        "session_id": run.session_id,
        "trip_id": run.trip_id,
        "order_id": run.order_id,
        "status": run.status,
        "revision": run.revision,
        "context_version": run.context_version,
        "payload": payload,
        "context_fingerprint": run.context_fingerprint,
        "preflight": run.preflight,
        "result": run.result,
        "frozen": run.frozen,
        "created_at": run.created_at,
        "updated_at": run.updated_at,
    }


def _from_storage(row: dict[str, Any]) -> ScenarioRun:
    payload = dict(row["payload"])
    context_version = str(row["context_version"])
    injected = _runtime_context(payload, row["run_id"], row["session_id"], row["trip_id"], row.get("order_id"), context_version)
    return ScenarioRun(
        run_id=row["run_id"], scenario_id=str(payload.get("scenario_id") or ""),
        expected_scenario_id=str(payload.get("expected_scenario_id") or payload.get("scenario_id") or ""),
        template_id=row.get("template_id"), mode=str(payload["mode"]), session_id=row["session_id"],
        trip_id=row["trip_id"], order_id=row.get("order_id"), status=row["status"],
        revision=row["revision"], context_version=context_version, frozen=bool(row.get("frozen")),
        context=_summary(payload), injected_context=injected,
        context_fingerprint=row["context_fingerprint"], preflight=row.get("preflight"), result=row.get("result"),
        created_at=row["created_at"], updated_at=row["updated_at"],
    )


async def _load_run(run_id: str) -> ScenarioRun | None:
    cached = _runs.get(run_id)
    if cached is not None:
        return cached
    try:
        row = await scenario_storage.run(run_id)
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    if row is None:
        return None
    run = _from_storage(row)
    payload = dict(row["payload"])
    _runs[run_id] = run
    _run_contexts[run_id] = payload
    if run.preflight:
        _preflights[run_id] = PreflightResult.model_validate(run.preflight)
    if run.status == "active":
        vehicle_service.restore_scenario_session(
            run.session_id, ScenarioRunRequest.model_validate(payload).vehicle, run.injected_context
        )
    return run


async def _create_run(request: ScenarioRunRequest, *, template_id: str | None = None) -> ScenarioRun:
    payload = request.model_dump(mode="json")
    payload["template_id"] = template_id or request.template_id
    _validate_synthetic_payload(payload)
    run_id = f"run-{uuid4()}"
    session = vehicle_service.create_session(request.vehicle)
    trip_id = f"trip-{uuid4().hex[:12]}"
    order_id = f"order-{uuid4().hex[:12]}" if request.mode == "robotaxi" else None
    context_version = _fingerprint(payload)[:16]
    injected = _runtime_context(payload, run_id, session.session_id, trip_id, order_id, context_version)
    now = datetime.now(timezone.utc)
    run = ScenarioRun(
        run_id=run_id, scenario_id=request.scenario_id,
        expected_scenario_id=request.expected_scenario_id or request.scenario_id,
        template_id=template_id or request.template_id, mode=request.mode,
        session_id=session.session_id, trip_id=trip_id, order_id=order_id,
        context_version=context_version, context=_summary(payload), injected_context=injected,
        context_fingerprint=_fingerprint(injected), created_at=now, updated_at=now,
    )
    vehicle_service.set_scenario_context(session.session_id, injected)
    try:
        await scenario_storage.save_run(_storage_values(run, payload), save_revision=True)
    except ScenarioPersistenceError as exc:
        vehicle_service.clear_scenario_context(session.session_id)
        raise _storage_error(exc) from exc
    async with _lock:
        _runs[run_id] = run
        _run_contexts[run_id] = payload
    await _persist_event(run, "scenario.run.created", {"context_summary": run.context, "preflight_status": "pending"})
    return run


router = APIRouter(prefix="/api/v1/test/scenarios", tags=["scenario-test"])


@router.get("/templates", response_model=list[ScenarioTemplate])
async def list_templates() -> list[ScenarioTemplate]:
    _guard()
    try:
        return [ScenarioTemplate.model_validate(item) for item in await scenario_storage.templates()]
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc


@router.post("/templates", response_model=ScenarioTemplate, status_code=201)
async def create_template(request: ScenarioTemplatePayload) -> ScenarioTemplate:
    _guard()
    payload = request.payload.model_dump(mode="json")
    _validate_synthetic_payload(payload)
    now = datetime.now(timezone.utc)
    values = {
        "template_id": f"custom:{uuid4()}", "name": request.name,
        "description": request.description, "scenario_id": request.payload.scenario_id,
        "mode": request.payload.mode, "payload": payload, "version": 1,
        "built_in": False, "archived": False, "created_at": now, "updated_at": now,
    }
    try:
        return ScenarioTemplate.model_validate(await scenario_storage.save_template(values))
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc


@router.put("/templates/{template_id}", response_model=ScenarioTemplate)
async def update_template(template_id: str, request: ScenarioTemplateUpdate) -> ScenarioTemplate:
    _guard()
    try:
        current = await scenario_storage.template(template_id)
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    if current is None or current.get("archived"):
        raise HTTPException(status_code=404, detail="scenario_template_not_found")
    if current["built_in"]:
        raise HTTPException(status_code=409, detail="template_read_only")
    if current["version"] != request.expected_version:
        raise HTTPException(status_code=409, detail="template_conflict")
    payload = request.payload.model_dump(mode="json")
    _validate_synthetic_payload(payload)
    current.update({
        "name": request.name, "description": request.description,
        "scenario_id": request.payload.scenario_id, "mode": request.payload.mode,
        "payload": payload, "version": current["version"] + 1,
    })
    try:
        return ScenarioTemplate.model_validate(await scenario_storage.save_template(current))
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc


@router.delete("/templates/{template_id}", status_code=204)
async def delete_template(template_id: str) -> Response:
    _guard()
    try:
        current = await scenario_storage.template(template_id)
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    if current is None or current.get("archived"):
        raise HTTPException(status_code=404, detail="scenario_template_not_found")
    if current["built_in"]:
        raise HTTPException(status_code=409, detail="template_read_only")
    current.update({"archived": True, "version": current["version"] + 1})
    try:
        await scenario_storage.save_template(current)
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    return Response(status_code=204)


@router.post("/runs", response_model=ScenarioRun, status_code=201)
async def create_run(request: ScenarioRunRequest) -> ScenarioRun:
    _guard()
    return await _create_run(request, template_id=request.template_id)


@router.get("/runs", response_model=list[ScenarioRun])
async def list_runs() -> list[ScenarioRun]:
    _guard()
    try:
        rows = await scenario_storage.runs()
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    return [_from_storage(row) for row in rows]


@router.get("/runs/{run_id}", response_model=ScenarioRun)
async def get_run(run_id: str) -> ScenarioRun:
    _guard()
    run = await _load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="scenario_run_not_found")
    return run


@router.put("/runs/{run_id}", response_model=ScenarioRun)
async def update_run(run_id: str, request: ScenarioRunUpdate) -> ScenarioRun:
    _guard()
    run = await _load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="scenario_run_not_found")
    if run.status == "cleaned":
        raise HTTPException(status_code=409, detail="run_cleaned")
    if run.frozen:
        raise HTTPException(status_code=409, detail="run_frozen")
    if run.revision != request.expected_revision:
        raise HTTPException(status_code=409, detail="draft_conflict")
    payload = request.model_dump(mode="json", exclude={"expected_revision"})
    payload["template_id"] = run.template_id
    _validate_synthetic_payload(payload)
    context_version = _fingerprint(payload)[:16]
    injected = _runtime_context(payload, run.run_id, run.session_id, run.trip_id, run.order_id, context_version)
    updated = run.model_copy(update={
        "scenario_id": request.scenario_id,
        "expected_scenario_id": request.expected_scenario_id or request.scenario_id,
        "mode": request.mode,
        "revision": run.revision + 1,
        "context_version": context_version,
        "context": _summary(payload),
        "injected_context": injected,
        "context_fingerprint": _fingerprint(injected),
        "preflight": None,
        "frozen": False,
        "updated_at": datetime.now(timezone.utc),
    })
    vehicle_service.store.set(run.session_id, request.vehicle)
    vehicle_service.set_scenario_context(run.session_id, injected)
    try:
        await scenario_storage.save_run(_storage_values(updated, payload), save_revision=True)
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    async with _lock:
        _runs[run_id] = updated
        _run_contexts[run_id] = payload
        _preflights.pop(run_id, None)
    await _persist_event(updated, "scenario.run.updated", {"revision": updated.revision})
    return updated


@router.post("/runs/{run_id}/clone", response_model=ScenarioRun, status_code=201)
async def clone_run(run_id: str) -> ScenarioRun:
    _guard()
    source = await _load_run(run_id)
    if source is None:
        raise HTTPException(status_code=404, detail="scenario_run_not_found")
    payload = deepcopy(_run_contexts[run_id])
    payload.pop("template_id", None)
    request = ScenarioRunRequest.model_validate(payload)
    return await _create_run(request, template_id=source.template_id)


@router.post("/runs/{run_id}/preflight", response_model=PreflightResult)
async def preflight(run_id: str) -> PreflightResult:
    _guard()
    run = await _load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="scenario_run_not_found")
    if run.status != "active":
        result = PreflightResult(run_id=run_id, status="BLOCKED", blockers=["run_cleaned"], checked_at=datetime.now(timezone.utc))
    elif run.frozen and run.preflight:
        return PreflightResult.model_validate(run.preflight)
    else:
        missing = _required_context(run)
        unsupported = run.expected_scenario_id not in _READY_SCENARIOS
        bound_context = vehicle_service.scenario_context(run.session_id)
        isolation_errors: list[str] = []
        if bound_context is None or _fingerprint(bound_context) != run.context_fingerprint:
            isolation_errors.append("scenario_context_binding_mismatch")
        for other in _runs.values():
            if other.run_id == run.run_id or other.status != "active":
                continue
            if other.session_id == run.session_id or other.trip_id == run.trip_id or (run.order_id and other.order_id == run.order_id):
                isolation_errors.append("runtime_identifier_collision")
                break
        route = route_for_scenario_id(run.expected_scenario_id)
        plan = scenario_tool_plan(route, bound_context) if route is not None else []
        missing_tools: list[str] = []
        for item in plan:
            try:
                vehicle_service.orchestrator.gateway.tools.get(str(item["tool"]))
                vehicle_service.orchestrator.agents.resolve(str(item["capability"]))
            except (KeyError, ValueError):
                missing_tools.append(str(item["tool"]))
        missing_permissions = vehicle_service.missing_permissions(run.session_id, plan)
        blocked = bool(missing_tools or missing_permissions)
        can_start = not missing and not unsupported and not isolation_errors and not blocked
        status: PreflightStatus = "FAILED" if isolation_errors else ("SKIPPED" if (missing or unsupported) else ("BLOCKED" if blocked else "READY"))
        result = PreflightResult(
            run_id=run_id, status=status, missing_context=missing, missing_tools=missing_tools,
            can_start_turn=can_start,
            blockers=(["missing_context"] if missing else [])
            + (["scenario_capability_not_implemented"] if unsupported else [])
            + [f"missing_permission:{permission}" for permission in missing_permissions]
            + isolation_errors,
            checks={
                "vehicle_state": True,
                "scenario_context": bound_context is not None,
                "runtime_isolation": not isolation_errors,
                "tools_registered": not missing_tools,
                "permissions_valid": not missing_permissions,
                "synthetic_media_only": True,
                "cleanup_available": True,
            },
            checked_at=datetime.now(timezone.utc),
        )
    updated = run.model_copy(update={
        "preflight": result.model_dump(mode="json"),
        "frozen": result.status == "READY",
        "updated_at": datetime.now(timezone.utc),
    })
    try:
        await scenario_storage.save_run(_storage_values(updated, _run_contexts[run_id]))
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    _runs[run_id] = updated
    _preflights[run_id] = result
    await _persist_event(updated, "scenario.run.preflight", result.model_dump(mode="json"))
    return result


@router.post("/runs/{run_id}/cleanup", response_model=ScenarioRun)
async def cleanup(run_id: str) -> ScenarioRun:
    _guard()
    run = await _load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="scenario_run_not_found")
    if run.status == "cleaned":
        return run
    cleaned = run.model_copy(update={"status": "cleaned", "frozen": True, "updated_at": datetime.now(timezone.utc)})
    try:
        await scenario_storage.save_run(_storage_values(cleaned, _run_contexts[run_id]))
    except ScenarioPersistenceError as exc:
        raise _storage_error(exc) from exc
    async with _lock:
        _runs[run_id] = cleaned
    vehicle_service.clear_scenario_context(run.session_id)
    await _persist_event(cleaned, "scenario.run.cleaned", {"previous_status": run.status})
    return cleaned
