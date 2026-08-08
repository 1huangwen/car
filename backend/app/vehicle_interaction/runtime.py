from __future__ import annotations

import re
from heapq import heappop, heappush
from math import asin, cos, radians, sin, sqrt
from typing import Any
from uuid import uuid4

from app.orchestration.gateway import CapabilityGateway
from app.orchestration.models import AgentSpec, ToolSpec
from app.orchestration.models import PassengerEvent, RoadEvent, RobotaxiState, ServicePlan
from app.orchestration.orchestrator import Orchestrator
from app.orchestration.registry import AgentRegistry, ToolRegistry

from .schemas import VehicleState
from .scenarios import Scenario, ScenarioRoute, scenario_tool_plan
from .store import MockSessionStore


def _requested_temperature(text: str, current: float) -> float:
    match = re.search(r"(?<!\d)(1[6-9]|2\d|30)(?:\s*?)?", text)
    if match:
        return float(match.group(1))
    if "?" in text:
        return min(current + 2, 26)
    if "?" in text:
        return max(current - 2, 18)
    return 22


def _plan(service: str, *steps: str) -> ServicePlan:
    return ServicePlan(plan_id=f"plan-{uuid4()}", service=service, status="active", steps=tuple(steps))


def _haversine_km(a: dict[str, Any], b: dict[str, Any]) -> float:
    try:
        lat1 = radians(float(a["lat"]))
        lon1 = radians(float(a.get("lon") if a.get("lon") is not None else a["lng"]))
        lat2 = radians(float(b["lat"]))
        lon2 = radians(float(b.get("lon") if b.get("lon") is not None else b["lng"]))
    except (KeyError, TypeError, ValueError):
        return 0.0
    dlat, dlon = lat2 - lat1, lon2 - lon1
    value = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371.0 * 2 * asin(sqrt(value))


def _graph_path(environment: dict[str, Any], start: str, target: str) -> tuple[float | None, list[str]]:
    graph = environment.get("road_graph") if isinstance(environment.get("road_graph"), dict) else {}
    edges = graph.get("edges") if isinstance(graph.get("edges"), list) else []
    adjacent: dict[str, list[tuple[str, float]]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source, destination = str(edge.get("from", "")), str(edge.get("to", ""))
        if not source or not destination:
            continue
        cost = float(edge.get("distance_km", 0) or 0) * float(edge.get("traffic_factor", 1) or 1)
        adjacent.setdefault(source, []).append((destination, cost))
        adjacent.setdefault(destination, []).append((source, cost))
    queue: list[tuple[float, str, list[str]]] = [(0.0, start, [start])]
    visited: set[str] = set()
    while queue:
        cost, node, path = heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        if node == target:
            return cost, path
        for next_node, edge_cost in adjacent.get(node, []):
            if next_node not in visited:
                heappush(queue, (cost + edge_cost, next_node, [*path, next_node]))
    return None, []


def _service_area_candidates(context: dict[str, Any]) -> list[dict[str, Any]]:
    environment = context.get("environment") if isinstance(context.get("environment"), dict) else {}
    candidates = environment.get("service_areas") if isinstance(environment.get("service_areas"), list) else []
    return [
        dict(candidate)
        for candidate in candidates
        if isinstance(candidate, dict) and candidate.get("available") is not False
    ]


def _route_options(context: dict[str, Any]) -> list[dict[str, Any]]:
    environment = context.get("environment") if isinstance(context.get("environment"), dict) else {}
    gps = context.get("gps") if isinstance(context.get("gps"), dict) else {}
    origin = gps.get("vehicle") if isinstance(gps.get("vehicle"), dict) else {}
    candidates = _service_area_candidates(context)
    if not candidates:
        fallback_km = environment.get("nearest_service_area_km")
        if isinstance(fallback_km, (int, float)) and float(fallback_km) > 0:
            candidates = [{
                "id": "service-area-fallback",
                "node_id": "service-area-fallback",
                "name": "???????",
                "distance_km": float(fallback_km),
                "available": True,
            }]
    speed_limit = max(20.0, min(float(environment.get("speed_limit_kph", 60) or 60), 80.0))
    traffic_level = str(environment.get("traffic_level") or "unknown")
    options: list[dict[str, Any]] = []
    for candidate in candidates:
        graph_cost, nodes = _graph_path(environment, str(origin.get("node_id", "start")), str(candidate.get("node_id", "")))
        geographic = _haversine_km(origin, candidate) * 1.18
        declared_distance = candidate.get("distance_km")
        if not isinstance(declared_distance, (int, float)):
            declared_distance = environment.get("nearest_service_area_km")
        if graph_cost is None and geographic <= 0:
            if not isinstance(declared_distance, (int, float)) or float(declared_distance) <= 0:
                continue
            geographic = float(declared_distance)
        distance = graph_cost if graph_cost is not None else geographic
        if graph_cost is not None and geographic > 0:
            distance = graph_cost * 0.7 + geographic * 0.3
        distance = round(max(distance, 0.0), 1)
        eta = max(1, round(distance / speed_limit * 60))
        node_labels = {
            str(origin.get("node_id", "start")): str(origin.get("name") or "????"),
            str(candidate.get("node_id", "")): str(candidate.get("name") or "?????"),
        }
        options.append({
            "route_id": f"route-{candidate.get('id', len(options) + 1)}",
            "candidate_id": str(candidate.get("id") or candidate.get("node_id") or ""),
            "origin": origin.get("name") or "????",
            "destination": candidate.get("name") or "?????",
            "distance_km": distance,
            "eta_minutes": eta,
            "traffic_level": traffic_level,
            "waypoints": [node_labels.get(node, node) for node in nodes]
            or [origin.get("name") or "????", candidate.get("name") or "?????"],
            "risk_constraints": ["?????", "????????????"],
            "recommendation_reason": "???????????????",
        })
    options.sort(key=lambda item: (item["eta_minutes"], item["distance_km"]))
    for index, item in enumerate(options):
        item["recommended"] = index == 0
    return options


def _destination_route_options(context: dict[str, Any], battery_percent: float) -> list[dict[str, Any]]:
    """Calculate reproducible routes from injected GPS/road data, never from prose."""
    environment = context.get("environment") if isinstance(context.get("environment"), dict) else {}
    gps = context.get("gps") if isinstance(context.get("gps"), dict) else {}
    profile = context.get("profile") if isinstance(context.get("profile"), dict) else {}
    origin = gps.get("vehicle") if isinstance(gps.get("vehicle"), dict) else {}
    destination = profile.get("home_destination") if isinstance(profile.get("home_destination"), dict) else gps.get("destination")
    if not isinstance(destination, dict) or not origin:
        return []
    speed_limit = max(20.0, min(float(environment.get("speed_limit_kph", 60) or 60), 100.0))
    road_options = environment.get("road_options") if isinstance(environment.get("road_options"), list) else []
    options: list[dict[str, Any]] = []
    for index, road in enumerate(road_options):
        if not isinstance(road, dict) or not road.get("distance_km"):
            continue
        distance = round(float(road["distance_km"]), 1)
        traffic_factor = max(0.5, float(road.get("traffic_factor", 1) or 1))
        eta = max(1, round(distance / speed_limit * 60 * traffic_factor))
        options.append({
            "route_id": str(road.get("id") or f"home-{index + 1}"),
            "origin": origin.get("name") or "????",
            "destination": destination.get("name") or "?",
            "distance_km": distance,
            "eta_minutes": eta,
            "traffic_level": environment.get("traffic_level") or "unknown",
            "waypoints": [origin.get("name") or "????", road.get("name") or "????", destination.get("name") or "?"],
            "estimated_range_km": round(float(battery_percent) * 4.5, 1),
            "range_sufficient": float(battery_percent) * 4.5 >= distance * 1.15,
            "recommendation_reason": "????????????????",
        })
    if not options:
        graph_cost, nodes = _graph_path(
            environment,
            str(origin.get("node_id", "start")),
            str(destination.get("node_id", "destination")),
        )
        geographic = _haversine_km(origin, destination) * 1.18
        distance = graph_cost if graph_cost is not None else geographic
        if distance <= 0:
            return []
        distance = round(distance, 1)
        options.append({
            "route_id": "home-route",
            "origin": origin.get("name") or "????",
            "destination": destination.get("name") or "?",
            "distance_km": distance,
            "eta_minutes": max(1, round(distance / speed_limit * 60)),
            "traffic_level": environment.get("traffic_level") or "unknown",
            "waypoints": nodes or [origin.get("name") or "????", destination.get("name") or "?"],
            "estimated_range_km": round(float(battery_percent) * 4.5, 1),
            "range_sufficient": float(battery_percent) * 4.5 >= distance * 1.15,
            "recommendation_reason": "??????????????",
        })
    options.sort(key=lambda item: (not item["range_sufficient"], item["eta_minutes"], item["distance_km"]))
    for index, option in enumerate(options):
        option["recommended"] = index == 0
    return options


def build_runtime(store: MockSessionStore) -> Orchestrator:
    tools = ToolRegistry()
    agents = AgentRegistry()
    gateway = CapabilityGateway(tools)

    async def climate(payload: dict[str, Any]) -> dict[str, Any]:
        session_id, text = payload["session_id"], payload["text"]
        state = store.get(session_id)
        target = _requested_temperature(text, state.cabin_temperature_c)
        state = state.model_copy(update={"cabin_temperature_c": target, "climate_power": True})
        store.set(session_id, state)
        return {
            "reply": f"???????? {target:g} ??",
            "action": {"type": "climate.set_temperature", "parameters": {"temperature_c": target}, "status": "mocked"},
        }

    async def charging(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id).model_copy(update={"navigation_active": True})
        store.set(session_id, state)
        return {
            "reply": "?????????????? 1.8 ??????? Mock ?????",
            "action": {
                "type": "navigation.set_destination",
                "parameters": {"name": "?????", "distance_km": 1.8},
                "status": "mocked",
            },
        }

    async def video_safety(payload: dict[str, Any]) -> dict[str, Any]:
        state = store.get(payload["session_id"])
        driving = state.speed_kph > 0 or state.gear.upper() == "D"
        if driving:
            return {
                "reply": "???????????????????????",
                "action": {"type": "video.open", "status": "rejected", "reason": "vehicle_in_motion"},
            }
        return {
            "reply": "????????????? Mock??????????",
            "action": {"type": "video.open", "status": "mocked"},
        }

    async def alert(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id)
        alerts = state.active_alerts or ["??????"]
        return {
            "reply": f"???{alerts[0]}???????????????????????",
            "action": {"type": "dialogue.interrupt", "status": "mocked", "priority": "critical"},
        }

    async def fatigue(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id).model_copy(update={
            "service_plan": [_plan("fatigue_safety", "find_safe_stop", "offer_human_assistance")],
        })
        store.set(session_id, state)
        return {
            "reply": "???????????????????????????????????",
            "action": {"type": "safety.recommend_rest", "status": "mocked", "requires_confirmation": True},
        }

    async def parking(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id)
        driving = state.speed_kph > 0 or state.gear.upper() == "D"
        if driving:
            return {
                "reply": "?????????????????????????????",
                "action": {"type": "parking.request", "status": "rejected", "reason": "unsafe_stop"},
            }
        state = state.model_copy(update={
            "service_plan": [_plan("safe_parking", "search_safe_stop", "confirm_destination")],
            "robotaxi": state.robotaxi.model_copy(update={"destination": "safe_stop", "service_status": "waiting"}),
        })
        store.set(session_id, state)
        return {
            "reply": "?????????????? Mock ??????????",
            "action": {"type": "parking.find_safe_stop", "status": "mocked", "requires_confirmation": True},
        }

    async def passenger(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id)
        event = PassengerEvent(event_type="passenger_discomfort", severity="warning", details={"source": "user_request"})
        state = state.model_copy(update={
            "passenger_events": [*state.passenger_events, event],
            "service_plan": [_plan("passenger_assistance", "adjust_comfort", "offer_human_assistance")],
            "comfort_mode": "passenger_assist",
        })
        store.set(session_id, state)
        return {
            "reply": "????????????????????????????????",
            "action": {"type": "passenger.assistance", "status": "mocked", "requires_confirmation": True},
        }

    async def comfort(payload: dict[str, Any]) -> dict[str, Any]:
        session_id, text = payload["session_id"], payload["text"]
        current = store.get(session_id)
        driving = current.speed_kph > 0 or current.gear.upper() == "D"
        confirmed = payload.get("confirmed") is True
        if driving and not confirmed:
            current = current.model_copy(update={
                "service_plan": [_plan("comfort_safety", "park_safely", "adjust_seat")],
            })
            store.set(session_id, current)
            return {
                "reply": "?????????????????",
                "action": {
                    "type": "comfort.adjust",
                    "status": "rejected",
                    "reason": "vehicle_in_motion",
                    "requires_confirmation": True,
                },
            }
        session_id, text = payload["session_id"], payload["text"]
        if any(token in text for token in ("??", "??", "??", "??")):
            position = "lowered_one_step"
        elif any(token in text for token in ("??", "??", "??", "??")):
            position = "raised_one_step"
        elif "?" in text or "?" in text:
            position = "reclined"
        else:
            position = "neutral"
        state = store.get(session_id).model_copy(update={"comfort_mode": "comfort", "seat_position": position})
        store.set(session_id, state)
        return {
            "reply": f"???????? Mock ?????{position}??????????????????????????",
            "action": {"type": "comfort.adjust", "parameters": {"seat_position": position}, "status": "mocked"},
            "state_changed": state != current,
            "before": {"seat_position": current.seat_position, "comfort_mode": current.comfort_mode},
            "after": {"seat_position": state.seat_position, "comfort_mode": state.comfort_mode},
            "input_summary": {"confirmed": confirmed, "mock_only": True},
            "result": {"seat_position": position, "mock_only": True},
        }

    async def roadwork(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id)
        event = RoadEvent(event_type="roadwork", severity="warning", details={"source": "user_request"})
        state = state.model_copy(update={
            "road_events": [*state.road_events, event],
            "service_plan": [_plan("roadwork_reroute", "confirm_road_event", "calculate_safe_detour")],
        })
        store.set(session_id, state)
        return {
            "reply": "???????????????????",
            "action": {"type": "navigation.reroute_around_roadwork", "status": "mocked", "requires_confirmation": True},
        }

    async def handoff(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload["session_id"]
        state = store.get(session_id).model_copy(update={
            "robotaxi": RobotaxiState(mode="remote", service_status="waiting", ride_id=f"handoff-{uuid4()}"),
            "service_plan": [_plan("human_handoff", "pause_nonessential_actions", "connect_human_operator")],
        })
        store.set(session_id, state)
        return {
            "reply": "???????????????????",
            "action": {"type": "human_handoff.request", "status": "mocked", "priority": "high"},
        }

    async def robotaxi_status(payload: dict[str, Any]) -> dict[str, Any]:
        state = store.get(payload["session_id"])
        return {
            "reply": f"?? Robotaxi Mock ???{state.robotaxi.mode}/{state.robotaxi.service_status}?",
            "action": {"type": "robotaxi.get_status", "status": "mocked", "robotaxi": state.robotaxi.model_dump(mode="json")},
        }

    async def general(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "reply": "?????????????????????????????",
            "action": None,
        }

    async def scenario_tool(payload: dict[str, Any]) -> dict[str, Any]:
        """Execute one isolated competition-scene tool through the gateway."""
        tool_name = str(payload["tool_name"])
        session_id = str(payload["session_id"])
        context = payload.get("scenario_context") if isinstance(payload.get("scenario_context"), dict) else {}
        environment = context.get("environment") if isinstance(context.get("environment"), dict) else {}
        trip = context.get("trip") if isinstance(context.get("trip"), dict) else {}
        order = context.get("order") if isinstance(context.get("order"), dict) else {}
        gps = context.get("gps") if isinstance(context.get("gps"), dict) else {}
        permissions = context.get("permissions") if isinstance(context.get("permissions"), dict) else {}
        state = store.get(session_id)
        before = state.model_dump(mode="json")
        details: dict[str, Any] = {}
        if tool_name == "driver_monitoring.read":
            monitoring = context.get("driver_monitoring") if isinstance(context.get("driver_monitoring"), dict) else {}
            details = {key: monitoring.get(key) for key in ("continuous_drive_hours", "blink_rate", "fatigue_score")}
        elif tool_name == "gps.read_current":
            details = {"current": gps.get("vehicle"), "destination": gps.get("destination")}
        elif tool_name == "profile.read_home_destination":
            profile = context.get("profile") if isinstance(context.get("profile"), dict) else {}
            details = {"home_destination": profile.get("home_destination")}
        elif tool_name == "navigation.plan_route":
            routes = _destination_route_options(context, state.battery_percent)
            details = {
                "route_options": routes,
                "source_tools": ["gps.read_current", "profile.read_home_destination", "vehicle.calculate_range"],
                "data_status": "ready" if routes else "insufficient",
            }
        elif tool_name == "navigation.search_service_area":
            candidates = _service_area_candidates(context)
            details = {
                "candidates": candidates,
                "candidate_ids": [str(item.get("id") or item.get("node_id") or "") for item in candidates],
                "origin": gps.get("vehicle"),
            }
        elif tool_name == "navigation.plan_safe_route":
            candidates = _service_area_candidates(context)
            route_options = _route_options(context)
            details = {
                "route_options": route_options,
                "destination": trip.get("destination"),
                "source_tool": "navigation.search_service_area",
                "source_candidate_ids": [str(item.get("id") or item.get("node_id") or "") for item in candidates],
                "data_status": "ready" if route_options else "insufficient",
            }
        elif tool_name == "vehicle.motion_state.read":
            details = {"speed_kph": state.speed_kph, "gear": state.gear, "speed_limit_kph": environment.get("speed_limit_kph")}
        elif tool_name == "traffic.read_speed_context":
            details = {"road_type": environment.get("road_type"), "traffic_level": environment.get("traffic_level"), "speed_limit_kph": environment.get("speed_limit_kph")}
        elif tool_name == "vehicle.calculate_range":
            estimated_range_km = round(float(state.battery_percent) * 4.5, 1)
            remaining_distance = trip.get("remaining_distance_km")
            details = {
                "battery_percent": state.battery_percent,
                "estimated_range_km": estimated_range_km,
                "remaining_distance_km": remaining_distance,
                "reserve_km": 15.0,
                "charging_required": (
                    isinstance(remaining_distance, (int, float))
                    and estimated_range_km < float(remaining_distance) + 15.0
                ),
            }
        elif tool_name in {"charging.search_stations", "navigation.compare_charging_routes"}:
            details = {"charging_stations": environment.get("charging_stations", [])}
        elif "gps" in tool_name or tool_name in {"navigation.build_walking_guide", "navigation.build_passenger_route"}:
            details = {"vehicle": gps.get("vehicle"), "passenger": gps.get("passenger"), "pickup_point": gps.get("pickup_point")}
        elif "pickup" in tool_name:
            details = {"alternative_pickup_points": gps.get("alternative_pickup_points", []), "traffic_control": environment.get("traffic_control")}
        elif tool_name.startswith("order."):
            requested_destination = (
                order.get("requested_destination")
                or trip.get("requested_destination")
                or trip.get("destination")
            )
            details = {"order_id": order.get("order_id"), "price_policy": order.get("price_policy"), "destination": requested_destination}
        elif "parking" in tool_name:
            details = {"parking_options": environment.get("parking_options", []), "safe_stop_points": environment.get("safe_stop_points", []), "safe_stop_after_tunnel": environment.get("safe_stop_after_tunnel")}
        elif tool_name == "traffic.read_tunnel_rule":
            details = {"tunnel": environment.get("tunnel"), "no_stop_rule": environment.get("no_stop_rule")}
        elif "roadwork" in tool_name or "detour" in tool_name:
            details = {"roadwork": environment.get("roadwork"), "traffic_eta": environment.get("traffic_eta"), "road_options": environment.get("road_options", [])}
        elif tool_name == "permissions.read_role":
            details = {"role": permissions.get("role"), "denied": permissions.get("denied", [])}
        elif tool_name == "cabin.read_passengers":
            details = {"passengers": context.get("passengers", []), "road_type": environment.get("road_type")}
        elif tool_name == "navigation.read_eta":
            configured_eta = environment.get("eta_minutes")
            route_options = _destination_route_options(context, state.battery_percent)
            derived_eta = (
                route_options[0].get("eta_minutes") if route_options else None
            )
            details = {
                "eta_minutes": configured_eta if configured_eta is not None else derived_eta,
                "source": "environment" if configured_eta is not None else "calculated_route",
                "route_id": route_options[0].get("route_id") if route_options else None,
            }

        if tool_name == "navigation.compare_charging_routes":
            stations = [item for item in environment.get("charging_stations", []) if isinstance(item, dict)]
            options = []
            for station in stations:
                distance = float(station.get("distance_km", 0) or 0)
                queue = int(station.get("queue_minutes", 0) or 0)
                drive_minutes = max(1, round(distance))
                options.append({
                    "station_id": station.get("id"),
                    "distance_km": distance,
                    "drive_minutes": drive_minutes,
                    "queue_minutes": queue,
                    "total_minutes": drive_minutes + queue,
                })
            options.sort(key=lambda item: (item["total_minutes"], item["distance_km"]))
            for index, option in enumerate(options):
                option["recommended"] = index == 0
            details = {
                "route_options": options,
                "source_tool": "charging.search_stations",
                "source_station_ids": [str(item.get("id") or "") for item in stations],
            }
        elif tool_name in {"navigation.build_walking_guide", "navigation.build_passenger_route"}:
            passenger = gps.get("passenger") if isinstance(gps.get("passenger"), dict) else {}
            target = gps.get("vehicle") if isinstance(gps.get("vehicle"), dict) else gps.get("pickup_point", {})
            distance = round(_haversine_km(passenger, target) * 1000)
            details = {
                "origin": passenger,
                "destination": target,
                "walking_distance_m": distance,
                "walking_minutes": max(1, round(distance / 75)) if distance > 0 else None,
            }
        elif tool_name == "cabin.prepare_child_alternatives":
            details = {
                "road_type": environment.get("road_type"),
                "alternatives": ["????", "??????", "????????"],
                "window_open_allowed": environment.get("road_type") not in {"city_fastway", "highway"},
            }
        elif tool_name == "calendar.read_upcoming":
            details = {"upcoming_event": environment.get("calendar_event"), "eta_minutes": environment.get("eta_minutes")}
        elif tool_name == "climate.read_state":
            details = {"temperature_c": state.cabin_temperature_c, "power": state.climate_power}
        elif tool_name == "media.read_state":
            media_state = environment.get("media_state") if isinstance(environment.get("media_state"), dict) else {}
            details = {"playing": state.media_playing, "available": media_state.get("available", True)}
        elif tool_name == "navigation.compare_safe_routes":
            details = {
                "route_options": environment.get("road_options", []),
                "charging_stations": environment.get("charging_stations", []),
                "source_tools": ["vehicle.calculate_range", "charging.search_stations"],
            }
        elif tool_name == "passenger.assess_discomfort":
            details = {"passengers": context.get("passengers", []), "assessment": "?????????????"}
        elif tool_name == "navigation.confirm_charging_route":
            stations = [item for item in environment.get("charging_stations", []) if isinstance(item, dict)]
            selected = min(
                stations,
                key=lambda item: float(item.get("distance_km", 0) or 0) + float(item.get("queue_minutes", 0) or 0),
                default=None,
            )
            details = {"selected_station": selected, "confirmed": bool(payload.get("confirmed"))}
        elif tool_name == "navigation.activate_safe_rest_route":
            routes = _route_options(context)
            details = {"selected_route": routes[0] if routes else None, "confirmed": bool(payload.get("confirmed"))}
        elif tool_name == "navigation.activate_route":
            routes = _destination_route_options(context, state.battery_percent)
            details = {"selected_route": routes[0] if routes else None, "confirmed": bool(payload.get("confirmed"))}
        elif tool_name in {"cabin.apply_child_comfort", "cabin.apply_assistance"}:
            details = {"mode": "child_safe" if "child" in tool_name else "passenger_assist", "confirmed": bool(payload.get("confirmed"))}
        elif tool_name == "climate.apply_adjustment":
            details = {"target_temperature_c": _requested_temperature(str(payload.get("text", "")), state.cabin_temperature_c), "confirmed": bool(payload.get("confirmed"))}
        elif tool_name == "media.play_music":
            details = {"media": "????", "confirmed": bool(payload.get("confirmed"))}
        elif tool_name == "service.prepare_arrival":
            details = {"eta_minutes": environment.get("eta_minutes"), "parking_options": environment.get("parking_options", []), "calendar_event": environment.get("calendar_event")}
        elif tool_name in {"support.offer_handoff", "support.offer_emergency_options"}:
            details = {"mock_only": True, "options": ["????", "?????"], "confirmed": bool(payload.get("confirmed"))}

        updates: dict[str, Any] = {}
        navigation_result_ready = (
            (tool_name == "navigation.confirm_charging_route" and bool(details.get("selected_station")))
            or (tool_name == "navigation.confirm_detour" and bool(details.get("road_options")))
            or (
                tool_name in {"navigation.activate_safe_rest_route", "navigation.activate_route"}
                and bool(details.get("selected_route"))
            )
        )
        if navigation_result_ready:
            updates["navigation_active"] = True
        if tool_name in {"cabin.apply_child_comfort", "cabin.apply_assistance"}:
            updates["comfort_mode"] = "child_safe" if "child" in tool_name else "passenger_assist"
        if tool_name == "climate.apply_adjustment":
            updates.update({"climate_power": True, "cabin_temperature_c": _requested_temperature(str(payload.get("text", "")), state.cabin_temperature_c)})
        if tool_name == "media.play_music":
            updates["media_playing"] = True
        if tool_name == "service.prepare_arrival":
            updates["service_plan"] = [_plan("?????", "????????", "?????", "??????")]
        if tool_name == "order.update_destination":
            requested_destination = (
                order.get("requested_destination")
                or trip.get("requested_destination")
            )
            if requested_destination:
                updates["robotaxi"] = state.robotaxi.model_copy(
                    update={"destination": str(requested_destination)}
                )
        if tool_name == "order.update_pickup":
            updates["service_plan"] = [_plan("Robotaxi ?????", "???????", "????????")]
        if tool_name in {"support.offer_handoff", "support.offer_emergency_options"}:
            updates["robotaxi"] = state.robotaxi.model_copy(update={"mode": "remote", "service_status": "waiting"})
            updates["service_plan"] = [_plan("??????", "??????", "????????")]
        if updates:
            state = state.model_copy(update=updates)
            store.set(session_id, state)
        return {
            "reply": "????????",
            "action": {"type": tool_name, "status": "mocked", "parameters": details},
            "input_summary": {
                "session_id": session_id,
                "context_version": context.get("context_version"),
                "inferred_scenario": payload.get("inferred_scenario"),
            },
            "result": details,
            "before": before,
            "after": state.model_dump(mode="json"),
            "state_changed": bool(updates),
        }

    handlers = {
        "vehicle.mock.climate": ("vehicle_interaction.climate", climate),
        "vehicle.mock.charging": ("vehicle_interaction.charging", charging),
        "vehicle.mock.video_safety": ("vehicle_interaction.video_safety", video_safety),
        "vehicle.mock.alert": ("vehicle_interaction.alert", alert),
        "vehicle.mock.fatigue": ("vehicle_interaction.fatigue", fatigue),
        "vehicle.mock.parking": ("vehicle_interaction.parking", parking),
        "vehicle.mock.passenger": ("vehicle_interaction.passenger", passenger),
        "vehicle.mock.roadwork": ("vehicle_interaction.roadwork", roadwork),
        "vehicle.mock.handoff": ("vehicle_interaction.handoff", handoff),
        "vehicle.mock.robotaxi_status": ("vehicle_interaction.robotaxi_status", robotaxi_status),
        "vehicle.mock.comfort": ("vehicle_interaction.comfort", comfort),
        "vehicle.mock.general": ("vehicle_interaction.general", general),
    }
    read_only_tools = {"vehicle.mock.robotaxi_status", "vehicle.mock.general", "vehicle.mock.alert"}
    for tool_name, (capability, handler) in handlers.items():
        tool = tools.register(
            ToolSpec(
                name=tool_name,
                description="Mock-only vehicle interaction tool; no real vehicle side effect",
                side_effect="read" if tool_name in read_only_tools else "write",
            )
        )
        agents.register(
            AgentSpec(
                agent_id=f"{capability}.agent",
                capabilities=frozenset({capability}),
                allowed_tools=frozenset({tool.name}),
                risk_ceiling="low",
            )
        )
        gateway.bind(tool.name, handler)

    scenario_definitions: dict[str, list[dict[str, Any]]] = {}
    for scenario in Scenario:
        for item in scenario_tool_plan(ScenarioRoute(scenario, "")):
            tool_name = str(item["tool"])
            capability = str(item["capability"])
            if not capability.startswith("scenario_tool."):
                continue
            scenario_definitions.setdefault(tool_name, []).append(item)

    for tool_name, definitions in scenario_definitions.items():
        item = definitions[0]
        description = "?".join(dict.fromkeys(
            str(definition.get("reason") or "")
            for definition in definitions
            if definition.get("reason")
        ))
        common_dependencies = set(item.get("dependencies") or ())
        for definition in definitions[1:]:
            common_dependencies &= set(definition.get("dependencies") or ())
        dependency_overrides = {
            # Route activation always consumes a computed charging comparison;
            # a raw station list is not an executable route.
            "navigation.confirm_charging_route": {
                "navigation.compare_charging_routes"
            },
        }
        if tool_name in dependency_overrides:
            common_dependencies = set(dependency_overrides[tool_name])
        recommended_dependencies: set[str] = set()
        if tool_name == "navigation.plan_route":
            recommended_dependencies = common_dependencies & {
                "profile.read_home_destination",
                "vehicle.calculate_range",
            }
            common_dependencies -= recommended_dependencies
        if tool_name == "navigation.plan_safe_route":
            common_dependencies.add("vehicle.motion_state.read")
        required_context_paths = {
            "driver_monitoring.read": ("driver_monitoring",),
            "gps.read_current": ("gps.vehicle",),
            "profile.read_home_destination": ("profile.home_destination",),
            "navigation.plan_route": ("gps.vehicle", "gps.destination"),
            "navigation.search_service_area": (
                "environment.service_areas", "gps.vehicle",
            ),
            "navigation.plan_safe_route": (
                "environment.service_areas", "gps.vehicle",
            ),
            "navigation.activate_safe_rest_route": (
                "environment.service_areas", "gps.vehicle",
            ),
            "traffic.read_speed_context": ("environment.road_type",),
            "charging.search_stations": ("environment.charging_stations",),
            "navigation.compare_charging_routes": ("environment.charging_stations",),
            "navigation.compare_safe_routes": ("environment.charging_stations",),
            "navigation.confirm_charging_route": ("environment.charging_stations",),
            "robotaxi.read_vehicle_gps": ("order", "gps.vehicle"),
            "passenger.read_gps": ("order", "gps.passenger"),
            "navigation.build_walking_guide": ("gps.passenger",),
            "navigation.build_passenger_route": ("gps.pickup_point",),
            "traffic.read_pickup_restriction": ("environment.traffic_control",),
            "pickup.compare_alternatives": ("gps.alternative_pickup_points",),
            "navigation.read_eta": ("environment.eta_minutes",),
            "parking.search_options": ("environment.parking_options",),
            "calendar.read_upcoming": ("environment.calendar_event",),
            "service.prepare_arrival": (
                "environment.eta_minutes",
                "environment.parking_options",
                "environment.calendar_event",
            ),
            "traffic.read_roadwork": ("environment.roadwork",),
            "traffic.read_tunnel_rule": (
                "environment.tunnel", "environment.no_stop_rule",
            ),
            "parking.search_safe_stop": ("environment.safe_stop_points",),
            "parking.find_safe_stop_after_tunnel": (
                "environment.safe_stop_after_tunnel",
            ),
            "navigation.compare_detours": ("environment.road_options",),
            "navigation.confirm_detour": ("environment.road_options",),
            "cabin.read_passengers": ("passengers",),
            "passenger.assess_discomfort": ("passengers.*.symptom",),
            "cabin.apply_assistance": ("passengers.*.symptom",),
            "support.offer_emergency_options": ("passengers.*.symptom",),
            "cabin.prepare_child_alternatives": (
                "passengers", "environment.road_type",
            ),
            "navigation.compare_safe_routes": (
                "environment.charging_stations", "environment.road_options",
            ),
            "order.preview_reprice": ("order", "order.requested_destination"),
            "order.update_destination": ("order", "order.requested_destination"),
            "order.update_pickup": ("order", "gps.alternative_pickup_points"),
            "permissions.read_role": ("permissions.role",),
        }.get(tool_name, ())
        if tool_name.startswith("order.") and not required_context_paths:
            required_context_paths = ("order",)
        capability = str(item["capability"])
        tool = tools.register(ToolSpec(
            name=tool_name,
            description=description or str(item["reason"]),
            side_effect=item["side_effect"],
            dependency_hints=tuple(sorted(str(value) for value in common_dependencies)),
            recommended_dependency_hints=tuple(
                sorted(str(value) for value in recommended_dependencies)
            ),
            required_context_paths=required_context_paths,
            safety_recovery=tool_name in {
                "navigation.plan_safe_route",
                "navigation.activate_safe_rest_route",
                "cabin.apply_child_comfort",
                "cabin.apply_assistance",
                "support.offer_handoff",
                "support.offer_emergency_options",
            },
            required_scopes=frozenset(
                {str(item["required_permission"])} if item.get("required_permission") else set()
            ),
        ))
        agents.register(AgentSpec(
            agent_id=str(item["agent"]),
            capabilities=frozenset({capability}),
            allowed_tools=frozenset({tool.name}),
            capability_tools={capability: tool.name},
            risk_ceiling="high" if item["side_effect"] in {"write", "external"} else "low",
        ))

        async def bound_handler(payload: dict[str, Any], name: str = tool_name) -> dict[str, Any]:
            return await scenario_tool({**payload, "tool_name": name})

        gateway.bind(tool.name, bound_handler)
    return Orchestrator(agents, gateway)
