from uuid import uuid4

from app.data_events import DataEvent
from app.public_contracts import (
    CleaningRequest,
    CleaningResult,
    EvaluationEnvelope,
    MCPCall,
    MCPResult,
    MediaArtifact,
    StreamEvent,
    TripContext,
    TripEvent,
)


def test_trip_and_event_contract_round_trip() -> None:
    event = DataEvent(event_type="trip.started", trace_id="trace", trip_id="trip-1")
    contract = TripEvent(
        trip=TripContext(
            trip_id="trip-1",
            vehicle_id="vehicle-1",
            status="in_progress",
        ),
        event=event,
    )
    restored = TripEvent.model_validate(contract.model_dump(mode="json"))
    assert restored.trip.trip_id == restored.event.trip_id


def test_media_and_cleaning_contracts_are_implementation_neutral() -> None:
    media_schema = MediaArtifact.model_json_schema()
    assert "asset" in media_schema["properties"]
    request = CleaningRequest(document_id="doc-1", text=" raw ")
    result = CleaningResult(document_id=request.document_id, cleaned_text="raw", masked_text="raw")
    assert result.status == "cleaned"


def test_evaluation_mcp_and_sse_contracts_are_serializable() -> None:
    envelope = EvaluationEnvelope(request={"event": {"trace_id": "trace"}})
    assert envelope.result is None
    call = MCPCall(trace_id="trace", tool_name="vehicle_status")
    result = MCPResult(call_id=call.call_id, status="completed", output={"mock": True})
    assert result.call_id == call.call_id
    event = StreamEvent(event_type="final", trace_id="trace", task_id=uuid4())
    assert event.model_dump(mode="json")["event_type"] == "final"
