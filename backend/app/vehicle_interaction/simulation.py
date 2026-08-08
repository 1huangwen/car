from __future__ import annotations

import hashlib
import json
from uuid import uuid4

from .schemas import VehicleState


def build_default_simulation_context(session_id: str, state: VehicleState) -> dict[str, object]:
    """Create a complete, isolated baseline context for an ordinary cockpit session.

    Runtime identifiers are unique.  Semantic data is intentionally stable so
    repeated demonstrations are comparable and route calculations reproducible.
    """
    trip_id = f"trip-{uuid4().hex[:12]}"
    simulation_id = f"simulation-{uuid4().hex[:12]}"
    context: dict[str, object] = {
        "scenario_id": "",
        "expected_scenario_id": "",
        "mode": "owner_drive",
        "simulation_id": simulation_id,
        "session_id": session_id,
        "trip_id": trip_id,
        "seed": "default-cockpit-v1",
        "vehicle": state.model_dump(mode="json"),
        "gps": {
            "vehicle": {"name": "????", "lat": 31.2304, "lon": 121.4737, "node_id": "start"},
            "destination": {"name": "?", "lat": 31.3140, "lon": 121.5140, "node_id": "destination"},
            "pickup_point": {"name": "?????", "lat": 31.2310, "lon": 121.4742},
            "alternative_pickup_points": [
                {"name": "???????", "lat": 31.2321, "lon": 121.4760, "walking_minutes": 4},
                {"name": "???????", "lat": 31.2289, "lon": 121.4720, "walking_minutes": 6},
            ],
        },
        "trip": {
            "trip_id": trip_id,
            "origin": "????",
            "destination": "?",
            "remaining_distance_km": 18.6,
        },
        "profile": {
            "home_destination": {"name": "?", "lat": 31.3140, "lon": 121.5140, "node_id": "destination"},
        },
        "environment": {
            "road_type": "city_arterial",
            "traffic_level": "moderate",
            "speed_limit_kph": 60,
            "nearest_service_area_km": 8.4,
            "service_areas": [
                {"id": "rest-east", "name": "???????", "lat": 31.2740, "lon": 121.4980, "node_id": "rest-east", "available": True},
                {"id": "rest-north", "name": "?????", "lat": 31.2960, "lon": 121.4820, "node_id": "rest-north", "available": True},
            ],
            "charging_stations": [
                {"id": "charge-a", "name": "?????", "lat": 31.2660, "lon": 121.4930, "queue_minutes": 6, "available_piles": 8},
                {"id": "charge-b", "name": "??????", "lat": 31.2910, "lon": 121.4810, "queue_minutes": 14, "available_piles": 4},
            ],
            "parking_options": [
                {"id": "parking-a", "name": "???????", "available_spaces": 12, "exit_convenience": 0.9},
                {"id": "parking-b", "name": "???????", "available_spaces": 28, "exit_convenience": 0.7},
            ],
            "safe_stop_points": [
                {"id": "safe-stop-a", "name": "?????????", "lat": 31.2440, "lon": 121.4810},
            ],
            "road_options": [
                {"id": "main", "name": "????", "distance_km": 18.6, "traffic_factor": 1.25},
                {"id": "east", "name": "?????", "distance_km": 20.1, "traffic_factor": 0.9},
            ],
            "road_graph": {
                "edges": [
                    {"from": "start", "to": "rest-east", "distance_km": 8.4, "traffic_factor": 1.1},
                    {"from": "start", "to": "rest-north", "distance_km": 10.2, "traffic_factor": 0.95},
                    {"from": "rest-east", "to": "destination", "distance_km": 11.0, "traffic_factor": 1.0},
                    {"from": "rest-north", "to": "destination", "distance_km": 10.4, "traffic_factor": 0.9},
                    {"from": "start", "to": "destination", "distance_km": 18.6, "traffic_factor": 1.25},
                ]
            },
            "eta_minutes": 28,
            "media_state": {"available": True},
            "roadwork": False,
            "traffic_control": False,
        },
        "driver_monitoring": {
            "continuous_drive_hours": 1.6,
            "blink_rate": "normal",
            "fatigue_score": 0.32,
            "camera_status": "available_redacted",
        },
        "passengers": [],
        "permissions": {
            "role": "driver",
            "allowed": [
                "vehicle.read", "vehicle.write", "navigation.write", "comfort.write",
                "climate.write", "media.write", "service.write",
            ],
            "denied": ["driving.speed.write", "autonomy.parameter.write"],
        },
        "media": {"camera": {"status": "redacted", "face_data": "[redacted]"}},
        "order": {},
        "robotaxi": None,
        "auto_simulation": True,
    }
    runtime_id_keys = {"simulation_id", "session_id", "trip_id", "order_id", "run_id"}

    def semantic_value(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: semantic_value(item)
                for key, item in value.items()
                if key not in runtime_id_keys
            }
        if isinstance(value, list):
            return [semantic_value(item) for item in value]
        return value

    semantic = semantic_value(context)
    context["context_version"] = hashlib.sha256(
        json.dumps(semantic, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return context
