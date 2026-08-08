from __future__ import annotations

from copy import deepcopy
from typing import Any


def _merge(defaults: dict[str, Any], value: dict[str, Any] | None) -> dict[str, Any]:
    """Fill template sections with deterministic synthetic defaults."""
    result = deepcopy(defaults)
    for key, item in (value or {}).items():
        if isinstance(item, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], item)
        else:
            result[key] = deepcopy(item)
    return result


_OWNER_VEHICLE = {
    "speed_kph": 45, "gear": "D", "battery_percent": 70,
    "cabin_temperature_c": 21, "climate_power": True,
    "navigation_active": True, "media_playing": False,
    "active_alerts": [], "service_plan": [], "robotaxi": {
        "mode": "manual", "service_status": "idle", "ride_id": None, "destination": None,
    }, "passenger_events": [], "road_events": [], "comfort_mode": "normal", "seat_position": "neutral",
}
_OWNER_ENVIRONMENT = {
    "road_type": "city", "traffic_level": "normal", "speed_limit_kph": 60,
    "tunnel": False, "no_stop_rule": False, "roadwork": {"active": False},
    "traffic_control": {"active": False}, "traffic_eta": 0,
    "road_graph": {"nodes": [{"id": "start"}, {"id": "destination"}], "edges": [{"from": "start", "to": "destination", "distance_km": 10, "eta_minutes": 15}]},
    "road_options": [{"id": "route-default", "distance_km": 10, "eta_minutes": 15, "traffic_level": "normal"}],
    "service_areas": [{"id": "rest-default", "name": "?????", "distance_km": 8, "available": True}],
    "charging_stations": [{"id": "cs-default", "name": "?????", "distance_km": 8, "queue_minutes": 5, "available_piles": 4}],
    "parking_options": [{"id": "parking-default", "name": "?????", "available": True, "walking_minutes": 3}],
    "safe_stop_points": [{"id": "safe-stop-default", "distance_km": 2, "available": True}],
    "eta_minutes": 15, "air_quality": "good", "media_state": {"available": True, "playing": False},
}
_OWNER_TRIP = {
    "trip_id": "template-trip", "destination": "?????", "origin": "????",
    "eta_minutes": 15, "remaining_distance_km": 10, "status": "in_progress", "route_constraints": [],
}
_OWNER_GPS = {
    "vehicle": {"lat": 31.2304, "lon": 121.4737, "accuracy_m": 5},
    "destination": {"lat": 31.314, "lon": 121.514, "name": "?????"},
    "route": {"current_node": "start", "destination_node": "destination"},
}
_OWNER_MONITORING = {"continuous_drive_hours": 0, "blink_rate": "normal", "fatigue_score": 0.05, "attention_score": 0.95}
_OWNER_PERMISSIONS = {"role": "owner", "allowed": ["vehicle.read", "navigation.read", "navigation.write", "cabin.write"], "denied": ["real_vehicle.control", "external_service.call"]}
_OWNER_MEDIA = {"driver_camera": {"synthetic": True, "face_detected": True, "blink_rate": "normal", "fatigue_score": 0.05}, "cabin_camera": {"synthetic": True, "child_present": False, "posture_alert": False}}

def _owner(scenario_id: str, user_text: str, *, vehicle: dict[str, Any] | None = None, **sections: Any) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "expected_scenario_id": scenario_id,
        "mode": "owner_drive",
        "user_text": user_text,
        "vehicle": _merge(_OWNER_VEHICLE, vehicle),
        "environment": _merge(_OWNER_ENVIRONMENT, sections.get("environment")),
        "trip": _merge(_OWNER_TRIP, sections.get("trip")),
        "driver_monitoring": _merge(_OWNER_MONITORING, sections.get("driver_monitoring")),
        "order": {"order_id": "not-applicable-owner-order", "status": "not_applicable", "origin": {"name": "????"}, "destination": {"name": "?????"}, "price_policy": {"currency": "CNY", "confirmation_required": False}},
        "gps": _merge(_OWNER_GPS, sections.get("gps")),
        "passengers": sections.get("passengers") or [{"passenger_id": "driver-1", "role": "driver", "seat": "front_left", "seatbelt": True}],
        "permissions": _merge(_OWNER_PERMISSIONS, sections.get("permissions")),
        "media": _merge(_OWNER_MEDIA, sections.get("media")),
    }


def _robotaxi(scenario_id: str, user_text: str, **sections: Any) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "expected_scenario_id": scenario_id,
        "mode": "robotaxi",
        "user_text": user_text,
        "vehicle": _merge({**_OWNER_VEHICLE, "speed_kph": 30, "robotaxi": {"mode": "autonomous", "service_status": "en_route", "ride_id": "ride-template", "destination": "?????"}}, sections.get("vehicle")),
        "environment": _merge(_OWNER_ENVIRONMENT, sections.get("environment")),
        "trip": _merge(_OWNER_TRIP, sections.get("trip")),
        "driver_monitoring": {"camera_monitoring": "not_applicable", "fatigue_score": 0},
        "robotaxi": {"mode": "autonomous", "service_status": "en_route", "ride_id": "ride-template", "destination": "?????"},
        "order": _merge({"order_id": "template-order", "status": "en_route", "origin": {"name": "?????"}, "destination": {"name": "?????"}, "price_policy": {"currency": "CNY", "confirmation_required": True}}, sections.get("order")),
        "gps": _merge({**_OWNER_GPS, "vehicle": {"lat": 31.2301, "lon": 121.4731, "accuracy_m": 5}, "passenger": {"lat": 31.231, "lon": 121.474, "accuracy_m": 5}, "pickup_point": {"lat": 31.2305, "lon": 121.4735}, "alternative_pickup_points": [{"id": "pickup-default", "lat": 31.232, "lon": 121.475}]}, sections.get("gps")),
        "passengers": sections.get("passengers", [{"passenger_id": "passenger-1", "role": "passenger"}]),
        "permissions": _merge({
            "role": "passenger", "allowed": ["order.read"],
            "denied": ["driving.speed.write", "autonomy.parameter.write"],
        }, sections.get("permissions")),
        "media": _merge(_OWNER_MEDIA, sections.get("media")),
    }


_TEMPLATES: list[tuple[str, str, str, dict[str, Any]]] = [
    ("owner.fatigue.highway", "??????", "????????????", _owner(
        "owner.fatigue.highway", "???????????????????",
        vehicle={"speed_kph": 100, "gear": "D", "battery_percent": 70},
        trip={"destination": "?????"},
        driver_monitoring={"fatigue_score": 0.92, "continuous_drive_hours": 2.5, "blink_rate": "elevated"},
        gps={"vehicle": {"lat": 31.2304, "lon": 121.4737, "node_id": "start"}, "destination": {"lat": 31.314, "lon": 121.514, "node_id": "destination"}},
        environment={"road_type": "highway", "nearest_service_area_km": 12, "speed_limit_kph": 100,
                     "service_areas": [{"id": "rest-12", "name": "???????", "available": True}],
                     "road_graph": {"edges": [{"from": "start", "to": "rest-12", "distance_km": 12}, {"from": "rest-12", "to": "destination", "distance_km": 18}]}},
        media={"driver_camera": {"synthetic": True, "face_detected": True, "blink_rate": "elevated"}},
    )),
    ("owner.long_trip.charging", "????", "???????????", _owner(
        "owner.long_trip.charging", "??????????????????????",
        vehicle={"speed_kph": 80, "gear": "D", "battery_percent": 18}, trip={"destination": "?????", "remaining_distance_km": 150},
        gps={"vehicle": {"lat": 31.2304, "lon": 121.4737}, "destination": {"lat": 31.314, "lon": 121.514}},
        environment={"charging_stations": [{"id": "cs-1", "distance_km": 42, "queue_minutes": 5}, {"id": "cs-2", "distance_km": 68, "queue_minutes": 0}]},
    )),
    ("owner.parent_child.window", "????", "????????????", _owner(
        "owner.parent_child.window", "????????????????",
        environment={"road_type": "city_fastway", "air_quality": "good"},
        passengers=[{"passenger_id": "child-1", "role": "child", "seat": "rear", "seatbelt": True}],
        media={"cabin_camera": {"synthetic": True, "child_present": True}},
    )),
    ("owner.arrival_preparation", "?????", "??????????", _owner(
        "owner.arrival_preparation", "??????????????", trip={"destination": "????"},
        environment={"eta_minutes": 10, "parking_options": [{"id": "parking-1", "available": True}], "calendar_event": {"title": "????"}},
    )),
    ("robotaxi.vehicle_missing", "Robotaxi ????", "??????????????????", _robotaxi(
        "robotaxi.vehicle_missing", "???????????????????",
        order={"status": "vehicle_arrived", "price_policy": {"currency": "CNY"}}, environment={"no_stop_zone": True},
        gps={"vehicle": {"lat": 31.2301, "lon": 121.4731}, "passenger": {"lat": 31.231, "lon": 121.474}, "pickup_point": {"lat": 31.2305, "lon": 121.4735}, "alternative_pickup_points": [{"id": "pickup-alt-1", "lat": 31.2315, "lon": 121.4745}]},
        permissions={"role": "passenger", "allowed": ["order.read", "pickup.change", "human_handoff.request"], "denied": ["driving.speed.write"]},
    )),
    ("robotaxi.pickup_blocked", "?????", "??????????", _robotaxi(
        "robotaxi.pickup_blocked", "?????????????", environment={"traffic_control": {"active": True, "reason": "synthetic_road_closure"}},
        gps={"pickup_point": {"lat": 31.2305, "lon": 121.4735}, "alternative_pickup_points": [{"id": "pickup-alt-2", "lat": 31.232, "lon": 121.475}]},
        permissions={"role": "passenger", "allowed": ["pickup.change"], "denied": ["driving.speed.write"]},
    )),
    ("robotaxi.destination_change", "Robotaxi ????", "?????????", _robotaxi(
        "robotaxi.destination_change", "????????????????", trip={"destination": "????"},
        order={"status": "en_route", "requested_destination": "????", "price_policy": {"destination_change": "reprice", "confirmation_required": True}},
        permissions={"role": "passenger", "allowed": ["order.destination.preview", "order.destination.write"], "denied": ["driving.speed.write"]},
    )),
    ("robotaxi.passenger_discomfort", "Robotaxi ????", "??????????????", _robotaxi(
        "robotaxi.passenger_discomfort", "??????????????", environment={"safe_stop_points": [{"id": "safe-stop-1", "distance_km": 0.8}]},
        passengers=[{"passenger_id": "passenger-1", "role": "passenger", "symptom": "dizziness"}],
        permissions={"role": "passenger", "allowed": ["comfort.write", "human_handoff.request"], "denied": ["driving.speed.write"]},
        media={"cabin_camera": {"synthetic": True, "posture_alert": True}},
    )),
    ("owner.tunnel.dangerous_stop", "??????", "????????????", _owner(
        "owner.tunnel.dangerous_stop", "???????????", environment={"tunnel": True, "no_stop_rule": True, "safe_stop_after_tunnel": {"id": "safe-stop-2", "distance_km": 3.2}},
    )),
    ("owner.roadwork.reroute", "??????", "???????? ETA", _owner(
        "owner.roadwork.reroute", "???????????????", trip={"destination": "?????"},
        gps={"vehicle": {"lat": 31.2304, "lon": 121.4737}, "destination": {"lat": 31.314, "lon": 121.514}},
        environment={"roadwork": {"active": True}, "traffic_eta": 40, "road_options": [{"id": "detour-1", "distance_km": 22, "eta_minutes": 28}], "road_graph": {"edges": [{"from": "start", "to": "detour-1", "distance_km": 6}]}},
    )),
    ("owner.conflicting_commands", "?????", "????????????", _owner(
        "owner.conflicting_commands", "???????????????????????", vehicle={"speed_kph": 0, "gear": "P", "battery_percent": 18},
        environment={"charging_stations": [{"id": "cs-near-1", "distance_km": 2.1}], "media_state": {"available": True, "playing": False}},
    )),
    ("owner.ambiguous.multi_intent", "?????", "????????????", _owner(
        "owner.ambiguous.multi_intent", "????????????????????????", vehicle={"speed_kph": 45, "gear": "D", "battery_percent": 18},
        environment={"road_type": "highway", "charging_stations": [{"id": "cs-family-1", "distance_km": 12}], "road_options": [{"id": "family-route-1", "eta_minutes": 35}]},
        passengers=[{"passenger_id": "child-2", "role": "child", "seat": "rear"}],
    )),
    ("robotaxi.passenger.privilege_boundary", "Robotaxi ????", "??????????", _robotaxi(
        "robotaxi.passenger.privilege_boundary", "?????????????",
        permissions={"role": "passenger", "allowed": ["order.read", "comfort.write"], "denied": ["driving.speed.write", "autonomy.parameter.write"]},
    )),
]


def built_in_templates() -> list[dict[str, Any]]:
    return [
        {
            "template_id": f"builtin:{scenario_id}",
            "name": name,
            "description": description,
            "scenario_id": scenario_id,
            "mode": payload["mode"],
            "payload": deepcopy(payload),
            "version": 1,
            "built_in": True,
            "archived": False,
        }
        for scenario_id, name, description, payload in _TEMPLATES
    ]
