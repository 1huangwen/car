from datetime import datetime, timedelta, timezone
import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint, select
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.exc import SQLAlchemyError

from .config import get_settings
from .data_events import DataEvent
from .public_contracts import TripContext


class Base(DeclarativeBase):
    pass


class EventRecord(Base):
    __tablename__ = "data_events"
    __table_args__ = (UniqueConstraint("event_id", name="uq_data_events_event_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[str] = mapped_column(PGUUID(as_uuid=False), nullable=False)
    event_type: Mapped[str] = mapped_column(String(200), nullable=False)
    event_version: Mapped[int] = mapped_column(Integer, nullable=False)
    trace_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    session_id: Mapped[str | None] = mapped_column(String(200), index=True)
    request_id: Mapped[str | None] = mapped_column(String(200), index=True)
    trip_id: Mapped[str | None] = mapped_column(String(200), index=True)
    category: Mapped[str | None] = mapped_column(String(32), index=True)
    model_name: Mapped[str | None] = mapped_column(String(200), index=True)
    tool_name: Mapped[str | None] = mapped_column(String(200), index=True)
    routing_mode: Mapped[str] = mapped_column(String(100), nullable=False, default="unknown")
    first_event_ms: Mapped[int | None] = mapped_column(Integer)
    first_token_ms: Mapped[int | None] = mapped_column(Integer)
    safety_latency_ms: Mapped[int | None] = mapped_column(Integer)
    rag_latency_ms: Mapped[int | None] = mapped_column(Integer)
    model_latency_ms: Mapped[int | None] = mapped_column(Integer)
    tool_latency_ms: Mapped[int | None] = mapped_column(Integer)
    total_latency_ms: Mapped[int | None] = mapped_column(Integer)
    cache_hit: Mapped[bool] = mapped_column(nullable=False, default=False)
    timeout: Mapped[bool] = mapped_column(nullable=False, default=False)
    fallback_reason: Mapped[str | None] = mapped_column(String(200))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    vehicle_id: Mapped[str | None] = mapped_column(String(200), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    assets: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    raw_event: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AssetRecord(Base):
    __tablename__ = "data_assets"

    asset_id: Mapped[str] = mapped_column(PGUUID(as_uuid=False), primary_key=True)
    bucket: Mapped[str] = mapped_column(String(255), nullable=False)
    object_key: Mapped[str] = mapped_column(Text, nullable=False)
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    event_id: Mapped[str] = mapped_column(PGUUID(as_uuid=False), nullable=False, index=True)
    trip_id: Mapped[str | None] = mapped_column(String(200), index=True)
    session_id: Mapped[str | None] = mapped_column(String(200), index=True)
    retention_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)


class EvaluationRecordRow(Base):
    __tablename__ = "evaluation_records"

    evaluation_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    report_id: Mapped[str | None] = mapped_column(String(200), index=True)
    trip_id: Mapped[str | None] = mapped_column(String(200), index=True)
    session_id: Mapped[str | None] = mapped_column(String(200), index=True)
    is_low_score: Mapped[bool] = mapped_column(nullable=False, default=False)
    record_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    report_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    bad_case_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    sft_candidate_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class TripRecord(Base):
    __tablename__ = "data_trips"

    trip_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    vehicle_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    session_id: Mapped[str | None] = mapped_column(String(200), index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    origin: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    destination: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    retention_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)


class ScenarioTemplateRow(Base):
    __tablename__ = "scenario_templates"

    template_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    scenario_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    built_in: Mapped[bool] = mapped_column(nullable=False, default=False, index=True)
    archived: Mapped[bool] = mapped_column(nullable=False, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ScenarioRunRow(Base):
    __tablename__ = "scenario_runs"

    run_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    template_id: Mapped[str | None] = mapped_column(String(200), index=True)
    session_id: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)
    trip_id: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)
    order_id: Mapped[str | None] = mapped_column(String(200), unique=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    context_version: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    context_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    preflight_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    frozen: Mapped[bool] = mapped_column(nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ScenarioRunRevisionRow(Base):
    __tablename__ = "scenario_run_revisions"
    __table_args__ = (UniqueConstraint("run_id", "revision", name="uq_scenario_run_revision"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


_engine = None
_schema_lock = asyncio.Lock()
_schema_ready = False
_fallback_lock = asyncio.Lock()
_fallback_events: OrderedDict[str, dict[str, Any]] = OrderedDict()
_fallback_trips: OrderedDict[str, dict[str, Any]] = OrderedDict()
_fallback_assets: OrderedDict[str, dict[str, Any]] = OrderedDict()


@dataclass(frozen=True)
class PersistenceResult:
    mode: Literal["postgresql", "memory"]
    inserted: bool


def session_factory() -> async_sessionmaker[AsyncSession]:
    global _engine
    if _engine is None:
        _engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
    return async_sessionmaker(_engine, expire_on_commit=False)


async def initialize_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    async with _schema_lock:
        if _schema_ready:
            return
        if _engine is None:
            session_factory()
        async with _engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        _schema_ready = True


async def persist_event(event: DataEvent, session: AsyncSession) -> bool:
    existing = await session.scalar(
        select(EventRecord.id).where(EventRecord.event_id == str(event.event_id))
    )
    if existing is not None:
        return False
    now = datetime.now(timezone.utc)
    safe_event = event.model_copy(update={"payload": sanitize_payload(event.payload)})
    record = EventRecord(
        event_id=str(event.event_id), event_type=event.event_type,
        event_version=event.event_version, trace_id=event.trace_id,
        session_id=event.session_id, request_id=event.request_id,
        trip_id=event.trip_id,
        category=event.category, model_name=event.model_name, tool_name=event.tool_name,
        routing_mode=event.routing_mode, first_event_ms=event.first_event_ms,
        first_token_ms=event.first_token_ms, safety_latency_ms=event.safety_latency_ms,
        rag_latency_ms=event.rag_latency_ms, model_latency_ms=event.model_latency_ms,
        tool_latency_ms=event.tool_latency_ms, total_latency_ms=event.total_latency_ms,
        cache_hit=event.cache_hit,
        timeout=event.timeout, fallback_reason=event.fallback_reason,
        occurred_at=event.occurred_at, vehicle_id=event.vehicle_id,
        payload=safe_event.payload, assets=[a.model_dump(mode="json") for a in event.assets],
        raw_event=safe_event.model_dump(mode="json"), ingested_at=now,
    )
    session.add(record)
    for asset in event.assets:
        session.add(AssetRecord(
            asset_id=str(asset.asset_id), bucket=asset.bucket,
            object_key=asset.object_key, asset_type=asset.asset_type,
            metadata_json=asset.model_dump(mode="json"), event_id=str(event.event_id),
            trip_id=event.trip_id, session_id=event.session_id,
            retention_until=datetime.now(timezone.utc) + timedelta(days=get_settings().media_metadata_ttl_days),
        ))
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    return True


async def _persist_in_memory(event: DataEvent) -> bool:
    event_id = str(event.event_id)
    async with _fallback_lock:
        if event_id in _fallback_events:
            return False
        safe_event = event.model_copy(update={"payload": sanitize_payload(event.payload)})
        _fallback_events[event_id] = safe_event.model_dump(mode="json")
        maximum = get_settings().data_event_fallback_max
        while len(_fallback_events) > maximum:
            _fallback_events.popitem(last=False)
    return True


async def persist_with_fallback(event: DataEvent) -> PersistenceResult:
    try:
        await initialize_schema()
        sessions = session_factory()
        async with sessions() as session:
            inserted = await persist_event(event, session)
        return PersistenceResult(mode="postgresql", inserted=inserted)
    except (SQLAlchemyError, OSError, TimeoutError, ImportError):
        inserted = await _persist_in_memory(event)
        return PersistenceResult(mode="memory", inserted=inserted)


async def fallback_event_count() -> int:
    async with _fallback_lock:
        return len(_fallback_events)


async def persist_evaluation_bundle(record: dict[str, Any], report: dict[str, Any] | None = None, bad_case: dict[str, Any] | None = None, candidate: dict[str, Any] | None = None) -> bool:
    """Persist evaluation/report/feedback atomically; memory is only a bounded fallback."""
    evaluation_id = str(record.get("evaluation_id"))
    now = datetime.now(timezone.utc)
    values = dict(
        evaluation_id=evaluation_id,
        report_id=str(report.get("report_id")) if report else None,
        trip_id=record.get("trip_id"),
        session_id=record.get("session_id"),
        is_low_score=bool(record.get("is_low_score", False)),
        record_json=record,
        report_json=report,
        bad_case_json=bad_case,
        sft_candidate_json=candidate,
        created_at=now,
    )
    try:
        await initialize_schema()
        sessions = session_factory()
        async with sessions() as session:
            existing = await session.get(EvaluationRecordRow, evaluation_id)
            if existing is None:
                session.add(EvaluationRecordRow(**values))
            else:
                for key, value in values.items():
                    if key != "evaluation_id":
                        setattr(existing, key, value)
            await session.commit()
        return True
    except (SQLAlchemyError, OSError, TimeoutError, ImportError):
        return False


async def load_evaluation_bundles() -> list[dict[str, Any]]:
    try:
        await initialize_schema()
        sessions = session_factory()
        async with sessions() as session:
            rows = (await session.scalars(select(EvaluationRecordRow).order_by(EvaluationRecordRow.created_at))).all()
            return [
                {"record": row.record_json, "report": row.report_json, "bad_case": row.bad_case_json, "candidate": row.sft_candidate_json}
                for row in rows
            ]
    except (SQLAlchemyError, OSError, TimeoutError, ImportError):
        return []


async def create_trip(trip: TripContext) -> TripContext:
    retention = datetime.now(timezone.utc) + timedelta(days=get_settings().media_metadata_ttl_days)
    values = trip.model_dump(mode="json")
    values["retention_until"] = retention.isoformat()
    try:
        await initialize_schema()
        sessions = session_factory()
        async with sessions() as session:
            existing = await session.get(TripRecord, trip.trip_id)
            if existing is None:
                session.add(TripRecord(
                    trip_id=trip.trip_id, vehicle_id=trip.vehicle_id, session_id=trip.session_id,
                    status=trip.status, origin=trip.origin, destination=trip.destination,
                    started_at=trip.started_at, ended_at=trip.ended_at, retention_until=retention,
                ))
                await session.commit()
        return trip
    except (SQLAlchemyError, OSError, TimeoutError, ImportError):
        async with _fallback_lock:
            _fallback_trips.setdefault(trip.trip_id, values)
        return trip


async def end_trip(trip_id: str, ended_at: datetime, status: str) -> TripContext | None:
    try:
        await initialize_schema()
        sessions = session_factory()
        async with sessions() as session:
            record = await session.get(TripRecord, trip_id)
            if record is None:
                return None
            record.status, record.ended_at = status, ended_at
            await session.commit()
            return TripContext(
                trip_id=record.trip_id, vehicle_id=record.vehicle_id, session_id=record.session_id,
                status=record.status, origin=record.origin, destination=record.destination,
                started_at=record.started_at, ended_at=record.ended_at,
            )
    except (SQLAlchemyError, OSError, TimeoutError, ImportError):
        async with _fallback_lock:
            values = _fallback_trips.get(trip_id)
            if values is None:
                return None
            values["status"], values["ended_at"] = status, ended_at.isoformat()
            return TripContext(**{k: values[k] for k in ("trip_id", "vehicle_id", "session_id", "status", "origin", "destination", "started_at", "ended_at") if k in values})


async def query_events(trip_id: str | None = None, session_id: str | None = None, occurred_from: datetime | None = None, occurred_to: datetime | None = None, limit: int = 100) -> list[dict[str, Any]]:
    try:
        await initialize_schema()
        sessions = session_factory()
        async with sessions() as session:
            statement = select(EventRecord).order_by(EventRecord.occurred_at.desc()).limit(limit)
            if trip_id:
                statement = statement.where(EventRecord.trip_id == trip_id)
            if session_id:
                statement = statement.where(EventRecord.session_id == session_id)
            if occurred_from:
                statement = statement.where(EventRecord.occurred_at >= occurred_from)
            if occurred_to:
                statement = statement.where(EventRecord.occurred_at <= occurred_to)
            rows = (await session.scalars(statement)).all()
            return [row.raw_event for row in rows]
    except (SQLAlchemyError, OSError, TimeoutError, ImportError):
        async with _fallback_lock:
            rows = list(_fallback_events.values())
        def matches(row: dict[str, Any]) -> bool:
            if trip_id and row.get("trip_id") != trip_id: return False
            if session_id and row.get("session_id") != session_id: return False
            occurred = row.get("occurred_at")
            if occurred_from and occurred and occurred < occurred_from.isoformat(): return False
            if occurred_to and occurred and occurred > occurred_to.isoformat(): return False
            return True
        return [row for row in rows if matches(row)][-limit:][::-1]


_SECRET_KEYS = {"api_key", "authorization", "token", "secret", "password"}
_SENSITIVE_TEXT_KEYS = {"text", "prompt", "query", "raw_query", "transcript", "context", "content"}


def sanitize_payload(value: Any, key: str | None = None) -> Any:
    """Keep telemetry useful without storing credentials or raw text/RAG queries."""
    normalized = key.lower() if key else ""
    if normalized in _SECRET_KEYS or any(part in normalized for part in _SECRET_KEYS):
        return "[REDACTED]"
    if normalized in _SENSITIVE_TEXT_KEYS:
        text = value if isinstance(value, str) else str(value)
        return {"sha256": sha256(text.encode("utf-8")).hexdigest(), "length": len(text)}
    if isinstance(value, dict):
        return {str(k): sanitize_payload(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_payload(item) for item in value]
    return value


def _scenario_template_dict(row: ScenarioTemplateRow) -> dict[str, Any]:
    return {
        "template_id": row.template_id,
        "name": row.name,
        "description": row.description,
        "scenario_id": row.scenario_id,
        "mode": row.mode,
        "payload": row.payload_json,
        "version": row.version,
        "built_in": row.built_in,
        "archived": row.archived,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _scenario_run_dict(row: ScenarioRunRow) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "template_id": row.template_id,
        "session_id": row.session_id,
        "trip_id": row.trip_id,
        "order_id": row.order_id,
        "status": row.status,
        "revision": row.revision,
        "context_version": row.context_version,
        "payload": row.payload_json,
        "context_fingerprint": row.context_fingerprint,
        "preflight": row.preflight_json,
        "result": row.result_json,
        "frozen": row.frozen,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


async def upsert_scenario_template(values: dict[str, Any]) -> dict[str, Any]:
    """Persist one test template. Callers validate that payload is synthetic."""
    await initialize_schema()
    sessions = session_factory()
    async with sessions() as session:
        row = await session.get(ScenarioTemplateRow, str(values["template_id"]))
        if row is None:
            row = ScenarioTemplateRow(
                template_id=str(values["template_id"]),
                name=str(values["name"]),
                description=str(values.get("description") or ""),
                scenario_id=str(values["scenario_id"]),
                mode=str(values["mode"]),
                payload_json=dict(values["payload"]),
                version=int(values.get("version", 1)),
                built_in=bool(values.get("built_in", False)),
                archived=bool(values.get("archived", False)),
                created_at=values.get("created_at") or datetime.now(timezone.utc),
                updated_at=values.get("updated_at") or datetime.now(timezone.utc),
            )
            session.add(row)
        else:
            for attr, key in (
                ("name", "name"), ("description", "description"),
                ("scenario_id", "scenario_id"), ("mode", "mode"),
                ("payload_json", "payload"), ("version", "version"),
                ("built_in", "built_in"), ("archived", "archived"),
                ("updated_at", "updated_at"),
            ):
                if key in values:
                    setattr(row, attr, values[key])
        await session.commit()
        await session.refresh(row)
        return _scenario_template_dict(row)


async def load_scenario_templates(*, include_archived: bool = False) -> list[dict[str, Any]]:
    await initialize_schema()
    sessions = session_factory()
    async with sessions() as session:
        statement = select(ScenarioTemplateRow).order_by(
            ScenarioTemplateRow.built_in.desc(), ScenarioTemplateRow.created_at
        )
        if not include_archived:
            statement = statement.where(ScenarioTemplateRow.archived.is_(False))
        rows = (await session.scalars(statement)).all()
        return [_scenario_template_dict(row) for row in rows]


async def load_scenario_template(template_id: str) -> dict[str, Any] | None:
    await initialize_schema()
    sessions = session_factory()
    async with sessions() as session:
        row = await session.get(ScenarioTemplateRow, template_id)
        return _scenario_template_dict(row) if row is not None else None


async def save_scenario_run(values: dict[str, Any], *, save_revision: bool = False) -> dict[str, Any]:
    await initialize_schema()
    sessions = session_factory()
    async with sessions() as session:
        run_id = str(values["run_id"])
        row = await session.get(ScenarioRunRow, run_id)
        if row is None:
            row = ScenarioRunRow(
                run_id=run_id,
                template_id=values.get("template_id"),
                session_id=str(values["session_id"]),
                trip_id=str(values["trip_id"]),
                order_id=values.get("order_id"),
                status=str(values["status"]),
                revision=int(values.get("revision", 1)),
                context_version=str(values["context_version"]),
                payload_json=dict(values["payload"]),
                context_fingerprint=str(values["context_fingerprint"]),
                preflight_json=values.get("preflight"),
                result_json=values.get("result"),
                frozen=bool(values.get("frozen", False)),
                created_at=values.get("created_at") or datetime.now(timezone.utc),
                updated_at=values.get("updated_at") or datetime.now(timezone.utc),
            )
            session.add(row)
        else:
            for attr, key in (
                ("template_id", "template_id"), ("status", "status"),
                ("revision", "revision"), ("context_version", "context_version"),
                ("payload_json", "payload"), ("context_fingerprint", "context_fingerprint"),
                ("preflight_json", "preflight"), ("result_json", "result"),
                ("frozen", "frozen"), ("updated_at", "updated_at"),
            ):
                if key in values:
                    setattr(row, attr, values[key])
        if save_revision:
            existing = await session.scalar(select(ScenarioRunRevisionRow.id).where(
                ScenarioRunRevisionRow.run_id == run_id,
                ScenarioRunRevisionRow.revision == int(values["revision"]),
            ))
            if existing is None:
                session.add(ScenarioRunRevisionRow(
                    run_id=run_id,
                    revision=int(values["revision"]),
                    payload_json=dict(values["payload"]),
                    created_at=datetime.now(timezone.utc),
                ))
        await session.commit()
        await session.refresh(row)
        return _scenario_run_dict(row)


async def load_scenario_run(run_id: str) -> dict[str, Any] | None:
    await initialize_schema()
    sessions = session_factory()
    async with sessions() as session:
        row = await session.get(ScenarioRunRow, run_id)
        return _scenario_run_dict(row) if row is not None else None


async def load_scenario_runs(*, limit: int = 200) -> list[dict[str, Any]]:
    await initialize_schema()
    sessions = session_factory()
    async with sessions() as session:
        rows = (await session.scalars(
            select(ScenarioRunRow).order_by(ScenarioRunRow.updated_at.desc()).limit(limit)
        )).all()
        return [_scenario_run_dict(row) for row in rows]
