from app.orchestration.models import PassengerEvent, RobotaxiState, RoadEvent, ServicePlan, TaskEvent
from app.vehicle_interaction.schemas import VehicleState


def test_vehicle_state_new_fields_are_optional_and_round_trip() -> None:
    state = VehicleState(
        service_plan=[ServicePlan(plan_id="p1", service="pickup", steps=("arrive",))],
        robotaxi=RobotaxiState(mode="autonomous", service_status="en_route", ride_id="ride-1"),
        passenger_events=[PassengerEvent(event_type="boarded", seat="rear-left")],
        road_events=[RoadEvent(event_type="construction", severity="warning", distance_m=120)],
    )
    data = state.model_dump(mode="json")
    restored = VehicleState.model_validate(data)
    assert restored.robotaxi.mode == "autonomous"
    assert restored.service_plan[0].plan_id == "p1"
    assert restored.passenger_events[0].seat == "rear-left"
    assert restored.road_events[0].distance_m == 120


def test_task_event_keeps_legacy_shape_and_supports_context_fields() -> None:
    legacy = TaskEvent(event_type="legacy", trace_id="trace-1")
    assert legacy.payload == {}
    event = TaskEvent(
        event_type="vehicle.interaction.completed",
        trace_id="trace-2",
        service_plan=(ServicePlan(plan_id="p1", service="dropoff"),),
        robotaxi=RobotaxiState(service_status="waiting"),
        passenger_events=(PassengerEvent(event_type="alighted"),),
        road_events=(RoadEvent(event_type="toll"),),
    )
    assert event.service_plan[0].service == "dropoff"
    assert event.robotaxi.service_status == "waiting"
    assert event.passenger_events[0].event_type == "alighted"
    assert event.road_events[0].event_type == "toll"
