from uuid import UUID
from functools import wraps

from fastapi import APIRouter, HTTPException, status

from .models import BadCase, EvaluationRecord, EvaluationReport, EvaluationRequest, LatencyAggregate, ReviewDecisionRequest, ReviewQueueItem, SFTCandidate, TripAnalysis
from .service import EvaluationService
from .trip_analysis import trip_analysis_service

evaluation_router = APIRouter(prefix="/api/v1/evaluations", tags=["evaluation"])
review_router = APIRouter(prefix="/api/v1/rag", tags=["rag-review"])
service = EvaluationService()

# Vehicle service already exposes a publisher hook. Installing the evaluator
# here keeps automatic scoring inside the evaluation boundary.
try:
    from app.vehicle_interaction.api import service as vehicle_service
    vehicle_service.event_publisher = service.evaluate_published_event
    if not getattr(vehicle_service, "_evaluation_context_installed", False):
        original_handle_turn = vehicle_service.handle_turn

        @wraps(original_handle_turn)
        async def handle_turn_with_context(session_id, turn, *args, **kwargs):
            trip_id = await trip_analysis_service.active_trip_for_session(session_id)
            restored = await trip_analysis_service.build_model_history(session_id, trip_id)
            if restored:
                vehicle_service._conversation_history[session_id] = restored
            event = await original_handle_turn(session_id, turn, *args, **kwargs)
            await trip_analysis_service.record_turn(
                session_id=session_id, trip_id=trip_id, turn_id=str(event.event_id),
                user_text=turn.text, assistant_text=str(event.payload.get("reply", "")),
            )
            return event

        vehicle_service.handle_turn = handle_turn_with_context
        vehicle_service._evaluation_context_installed = True
except ImportError:
    pass

try:
    import app.api as data_api
    if not getattr(data_api, "_trip_analysis_installed", False):
        original_persist = data_api.persist_with_fallback

        @wraps(original_persist)
        async def persist_with_trip_analysis(event):
            result = await original_persist(event)
            if event.event_type == "trip.ended" and event.trip_id:
                await trip_analysis_service.enqueue_trip_end(event)
            return result

        data_api.persist_with_fallback = persist_with_trip_analysis
        data_api._trip_analysis_installed = True
except ImportError:
    pass


@evaluation_router.post("", response_model=EvaluationRecord, status_code=status.HTTP_201_CREATED)
async def create_evaluation(request: EvaluationRequest) -> EvaluationRecord:
    record = service.evaluate(request)
    await service.persist_record(record)
    return record


@evaluation_router.get("/metrics/latency", response_model=LatencyAggregate)
async def get_latency_metrics(routing_path: str | None = None) -> LatencyAggregate:
    if routing_path not in {None, "local", "fast", "deep"}:
        raise HTTPException(status_code=422, detail="routing_path must be local, fast, or deep")
    await service.ensure_hydrated()
    return service.latency_metrics(routing_path=routing_path)


@evaluation_router.get("/reports/{report_id}", response_model=EvaluationReport)
async def get_report(report_id: UUID) -> EvaluationReport:
    await service.ensure_hydrated()
    report = service.get_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="evaluation report not found")
    return report


@evaluation_router.get("/bad-cases", response_model=list[BadCase])
async def list_bad_cases() -> list[BadCase]:
    await service.ensure_hydrated()
    return service.list_bad_cases()


@evaluation_router.get("/sft-candidates", response_model=list[SFTCandidate])
async def list_sft_candidates() -> list[SFTCandidate]:
    await service.ensure_hydrated()
    return service.list_sft_candidates()


@evaluation_router.get("/trips/{trip_id}/analysis", response_model=TripAnalysis)
async def get_trip_analysis(trip_id: str) -> TripAnalysis:
    analysis = await trip_analysis_service.get_analysis(trip_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="trip analysis not found")
    return analysis


@review_router.get("/review-queue", response_model=list[ReviewQueueItem])
async def list_review_queue() -> list[ReviewQueueItem]:
    return await trip_analysis_service.list_review()


@review_router.post("/review-queue/{item_id}/approve", response_model=ReviewQueueItem)
async def approve_review_item(item_id: UUID, request: ReviewDecisionRequest) -> ReviewQueueItem:
    item = await trip_analysis_service.approve(item_id, request.reason)
    if item is None:
        raise HTTPException(status_code=404, detail="review item not found")
    return item


@review_router.post("/review-queue/{item_id}/reject", response_model=ReviewQueueItem)
async def reject_review_item(item_id: UUID, request: ReviewDecisionRequest) -> ReviewQueueItem:
    item = await trip_analysis_service.reject(item_id, request.reason)
    if item is None:
        raise HTTPException(status_code=404, detail="review item not found")
    return item


@evaluation_router.get("/{evaluation_id}", response_model=EvaluationRecord)
async def get_evaluation(evaluation_id: UUID) -> EvaluationRecord:
    await service.ensure_hydrated()
    record = service.get(evaluation_id)
    if record is None:
        raise HTTPException(status_code=404, detail="evaluation not found")
    return record


@evaluation_router.get("", response_model=list[EvaluationRecord])
async def list_evaluations(low_score_only: bool = False) -> list[EvaluationRecord]:
    await service.ensure_hydrated()
    return service.list_records(low_score_only=low_score_only)


router = APIRouter()
router.include_router(evaluation_router)
router.include_router(review_router)
