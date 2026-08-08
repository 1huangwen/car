from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.orchestration.models import StreamEvent, TaskEvent

from .schemas import ConfirmationRequest, PreviewResponse, SessionCreateRequest, SessionCreated, TurnRequest
from .service import VehicleInteractionService
from .scenarios import Scenario, route_text
from .preview import PreviewError, PreviewManager


_logger = logging.getLogger(__name__)
router = APIRouter(tags=["vehicle-interaction"])
service = VehicleInteractionService()
preview_manager = PreviewManager(service)


def _request_model_key(model_api_key: str | None, authorization: str | None) -> str | None:
    """Read an ephemeral browser key; never persist or log it."""
    if model_api_key and model_api_key.strip():
        return model_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        value = authorization[7:].strip()
        return value or None
    return None


@router.post("/api/v1/sessions", response_model=SessionCreated)
async def create_session(request: SessionCreateRequest | None = None) -> SessionCreated:
    return service.create_session(request.vehicle_state if request else None)


@router.post(
    "/api/v1/sessions/{session_id}/turns",
    response_model=TaskEvent,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_turn(session_id: str, turn: TurnRequest) -> TaskEvent:
    try:
        return await service.handle_turn(session_id, turn)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc


def _sse(event: StreamEvent) -> str:
    return f"event: {event.event_type}\ndata: {json.dumps(event.model_dump(mode='json'), ensure_ascii=False)}\n\n"


async def _stream_turn(session_id: str, turn: TurnRequest) -> AsyncIterator[str]:
    trace_id = str(uuid4())
    yield _sse(StreamEvent(event_type="phase", trace_id=trace_id, payload={"phase": "accepted"}))
    state = service.store.get(session_id)
    route = service.resolve_route(session_id, turn.text, state)
    if route.scenario != Scenario.GENERAL:
        pass
    else:
        yield _sse(StreamEvent(event_type="safety", trace_id=trace_id, payload={"risk_level": "low"}))
        try:
            async for delta in service.stream_model_deltas(session_id, turn.text):
                yield _sse(StreamEvent(event_type="delta", trace_id=trace_id, payload={"delta": delta}))
        except Exception as exc:
            yield _sse(StreamEvent(event_type="fallback", trace_id=trace_id, payload={"reason": getattr(exc, "reason", "provider_error")}))
    try:
        result = await service.handle_turn(session_id, turn)
    except LookupError:
        yield _sse(StreamEvent(event_type="error", trace_id=trace_id, payload={"code": "session_not_found"}))
        return
    except Exception as exc:
        yield _sse(StreamEvent(event_type="error", trace_id=trace_id, payload={"code": "interaction_failed", "message": str(exc)}))
        return

    payload = result.payload
    model = payload.get("model", {})
    fallback_reason = model.get("fallback_reason")
    if fallback_reason not in (None, "not_needed"):
        yield _sse(StreamEvent(
            event_type="fallback",
            task_id=result.task_id,
            trace_id=result.trace_id,
            payload={"reason": fallback_reason},
            routing_mode="fallback",
            model_latency_ms=model.get("latency_ms", 0),
            cache_hit=model.get("cache_hit", False),
        ))
    if route.scenario != Scenario.GENERAL:
        yield _sse(StreamEvent(
            event_type="safety",
            task_id=result.task_id,
            trace_id=result.trace_id,
            payload={"risk_level": payload.get("analysis", {}).get("risk_level", "low")},
        ))
    if model.get("used"):
        reply = payload.get("reply", "")
        for index in range(0, len(reply), 24):
            yield _sse(StreamEvent(
                event_type="delta",
                task_id=result.task_id,
                trace_id=result.trace_id,
                payload={"delta": reply[index:index + 24], "index": index // 24},
                routing_mode=model.get("routing", "local"),
                model_latency_ms=model.get("latency_ms", 0),
                cache_hit=model.get("cache_hit", False),
            ))
    yield _sse(StreamEvent(
        event_type="final",
        task_id=result.task_id,
        trace_id=result.trace_id,
        payload=payload,
        routing_mode=("rules" if model.get("routing") == "local" else (model.get("routing") or ("model" if model.get("used") else "rules"))),
        model_latency_ms=model.get("latency_ms", 0),
        cache_hit=model.get("cache_hit", False),
    ))


@router.post("/api/v1/sessions/{session_id}/turns/stream")
async def stream_turn(session_id: str, turn: TurnRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream_turn(session_id, turn),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _preview_response(record) -> PreviewResponse:
    return PreviewResponse(
        preview_id=record.preview_id, session_id=record.session_id, status=record.status,
        scenario=record.scenario.value, candidate_reply=record.candidate_reply,
        proposed_action=record.proposed_action, safety=record.safety,
        vehicle_state_version=record.vehicle_state_version, expires_at=record.expires_at,
        scenario_context=record.scenario_context, planned_tools=record.planned_tools,
        actual_tool_trace=record.actual_tool_trace,
        language=record.language, inferred_scenario=record.inferred_scenario,
        goals=record.goals, confidence=record.confidence,
        required_capabilities=record.required_capabilities,
        service_plan=record.service_plan, tool_plan=record.planned_tools,
        safety_boundary=record.safety_boundary,
        workflow_id=record.workflow_id,
        context_version=record.context_version,
        tool_results=record.tool_results,
        route_options=record.route_options,
        confirmation=record.confirmation,
        autonomous=record.autonomous,
        analysis_summary=record.analysis_summary,
        evidence=record.evidence,
        model_provenance=record.model_provenance,
    )


@router.post("/api/v2/sessions/{session_id}/turns/preview", response_model=PreviewResponse, status_code=202)
async def create_preview(session_id: str, turn: TurnRequest, x_model_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> PreviewResponse:
    provider = None
    try:
        key = _request_model_key(x_model_api_key, authorization)
        with service.request_api_key(key) as provider:
            result = _preview_response(await preview_manager.preview(session_id, turn))
        return result
    except PreviewError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="session_not_found") from exc
    finally:
        if provider is not None:
            await provider.aclose()


@router.post("/api/v2/sessions/{session_id}/previews/{preview_id}/confirm", response_model=TaskEvent)
async def confirm_preview(session_id: str, preview_id: str, request: ConfirmationRequest, x_model_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> TaskEvent | JSONResponse:
    provider = None
    try:
        key = _request_model_key(x_model_api_key, authorization)
        with service.request_api_key(key) as provider:
            result = await preview_manager.confirm(session_id, preview_id, request.idempotency_key, request.expected_vehicle_state_version)
        return result
    except PreviewError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.code, "error": exc.details},
        )
    finally:
        if provider is not None:
            await provider.aclose()


@router.delete("/api/v2/sessions/{session_id}/previews/{preview_id}", response_model=PreviewResponse)
async def cancel_preview(session_id: str, preview_id: str) -> PreviewResponse:
    try:
        return _preview_response(await preview_manager.cancel(session_id, preview_id))
    except PreviewError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code) from exc


async def _preview_stream(session_id: str, turn: TurnRequest, model_api_key: str | None = None) -> AsyncIterator[str]:
    trace_id = str(uuid4())
    yield _sse(StreamEvent(event_type="phase", trace_id=trace_id, payload={"phase": "accepted"}))
    queue: asyncio.Queue[StreamEvent] = asyncio.Queue()

    async def emit(event_type: str, payload: dict) -> None:
        await queue.put(StreamEvent(event_type=event_type, trace_id=trace_id, payload=payload))

    with service.request_api_key(model_api_key) as provider:
        try:
            task = asyncio.create_task(preview_manager.preview(session_id, turn, event_sink=emit))
            while not task.done() or not queue.empty():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.05)
                except TimeoutError:
                    continue
                yield _sse(event)
            try:
                record = await task
                _logger.info(
                    "[preview-stream] task_result type=%s preview_id=%s session=%s",
                    type(record).__name__ if record is not None else "None",
                    getattr(record, "preview_id", "") if record is not None else "",
                    session_id,
                )
            except LookupError:
                _logger.warning("[preview-stream] session_not_found")
                yield _sse(StreamEvent(event_type="error", trace_id=trace_id, payload={"code": "session_not_found"}))
                return
            except Exception as exc:
                _logger.exception(
                    "[preview-stream] failed code=%s type=%s reason=%s diagnostic=%s",
                    getattr(exc, "code", "preview_failed"),
                    type(exc).__name__,
                    getattr(exc, "reason", ""),
                    str(getattr(exc, "diagnostic", ""))[:500],
                )
                yield _sse(StreamEvent(event_type="error", trace_id=trace_id, payload={"code": getattr(exc, "code", "preview_failed")}))
                return
            if record is None:
                active_id = preview_manager.session_active.get(session_id)
                record = preview_manager.records.get(active_id) if active_id else None
                _logger.warning(
                    "[preview-stream] task_returned_none recovered=%s session=%s",
                    bool(record), session_id,
                )
                if record is None:
                    yield _sse(StreamEvent(
                        event_type="error",
                        trace_id=trace_id,
                        payload={"code": "preview_failed", "message": "????????"},
                    ))
                    return
        finally:
            if provider is not None:
                await provider.aclose()
    yield _sse(StreamEvent(event_type="phase", trace_id=trace_id, payload={"phase": "awaiting_confirmation" if record.status == "awaiting_confirmation" else record.status}))
    yield _sse(StreamEvent(
        event_type="final", trace_id=trace_id,
        payload=_preview_response(record).model_dump(mode="json"),
        routing_mode="autonomous" if record.autonomous else "rules",
    ))


@router.post("/api/v2/sessions/{session_id}/turns/preview/stream")
async def stream_preview(session_id: str, turn: TurnRequest, x_model_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> StreamingResponse:
    key = _request_model_key(x_model_api_key, authorization)
    return StreamingResponse(_preview_stream(session_id, turn, key), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _confirm_stream(
    session_id: str, preview_id: str, request: ConfirmationRequest, model_api_key: str | None = None
) -> AsyncIterator[str]:
    trace_id = str(uuid4())
    yield _sse(StreamEvent(event_type="execution_started", trace_id=trace_id, payload={"phase": "execution_started"}))
    queue: asyncio.Queue[StreamEvent] = asyncio.Queue()

    async def emit(event_type: str, payload: dict) -> None:
        await queue.put(StreamEvent(event_type=event_type, trace_id=trace_id, payload=payload))

    with service.request_api_key(model_api_key) as provider:
        try:
            task = asyncio.create_task(preview_manager.confirm(
                session_id,
                preview_id,
                request.idempotency_key,
                request.expected_vehicle_state_version,
                event_sink=emit,
            ))
            while not task.done() or not queue.empty():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.05)
                except TimeoutError:
                    continue
                yield _sse(event)
            try:
                result = await task
            except Exception as exc:
                yield _sse(StreamEvent(event_type="error", trace_id=trace_id, payload={
                    "code": getattr(exc, "code", "confirmation_failed"),
                    "error": getattr(exc, "details", {}),
                }))
                return
        finally:
            if provider is not None:
                await provider.aclose()
    yield _sse(StreamEvent(event_type="execution_completed", trace_id=trace_id, payload={"phase": "execution_completed"}))
    yield _sse(StreamEvent(event_type="final", trace_id=trace_id, payload=result.model_dump(mode="json"), routing_mode="rules"))


@router.post("/api/v2/sessions/{session_id}/previews/{preview_id}/confirm/stream")
async def stream_confirm_preview(
    session_id: str, preview_id: str, request: ConfirmationRequest,
    x_model_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)
) -> StreamingResponse:
    key = _request_model_key(x_model_api_key, authorization)
    return StreamingResponse(
        _confirm_stream(session_id, preview_id, request, key),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
