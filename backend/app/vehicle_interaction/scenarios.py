from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .schemas import VehicleState


class Scenario(StrEnum):
    CLIMATE = "driving_climate"
    CHARGING = "low_battery_charging"
    UNSAFE_VIDEO = "unsafe_video_request"
    ALERT_INTERRUPTION = "vehicle_alert_interruption"
    FATIGUE_SAFETY = "fatigue_safety"
    FATIGUE_HOME = "fatigue_home_route"
    DANGEROUS_STOP = "dangerous_stop"
    PASSENGER_SAFETY = "passenger_safety"
    CHILD_SAFETY = "child_passenger_safety"
    ARRIVAL_PREPARATION = "arrival_preparation"
    ROADWORK_REROUTE = "roadwork_reroute"
    HUMAN_HANDOFF = "human_handoff"
    ROBOTAXI_STATUS = "robotaxi_status"
    ROBOTAXI_FIND = "robotaxi_vehicle_missing"
    ROBOTAXI_PICKUP = "robotaxi_pickup_blocked"
    ROBOTAXI_DESTINATION = "robotaxi_destination_change"
    ROBOTAXI_PRIVILEGE = "robotaxi_privilege_boundary"
    MULTI_COMMAND = "conflicting_multi_intent"
    MULTI_INTENT = "ambiguous_multi_intent"
    COMFORT = "comfort_adjustment"
    SPEED_REQUEST = "speed_adjustment"
    NAVIGATION = "navigation_route"
    GENERAL = "general_assistance"


@dataclass(frozen=True)
class ScenarioRoute:
    scenario: Scenario
    capability: str


_ROUTES = {scenario: ScenarioRoute(scenario, capability) for scenario, capability in {
    Scenario.CLIMATE: "vehicle_interaction.climate",
    Scenario.CHARGING: "vehicle_interaction.charging",
    Scenario.UNSAFE_VIDEO: "vehicle_interaction.video_safety",
    Scenario.ALERT_INTERRUPTION: "vehicle_interaction.alert",
    Scenario.FATIGUE_SAFETY: "vehicle_interaction.fatigue",
    Scenario.FATIGUE_HOME: "vehicle_interaction.fatigue_home",
    Scenario.DANGEROUS_STOP: "vehicle_interaction.parking",
    Scenario.PASSENGER_SAFETY: "vehicle_interaction.passenger",
    Scenario.CHILD_SAFETY: "vehicle_interaction.child_safety",
    Scenario.ARRIVAL_PREPARATION: "vehicle_interaction.arrival",
    Scenario.ROADWORK_REROUTE: "vehicle_interaction.roadwork",
    Scenario.HUMAN_HANDOFF: "vehicle_interaction.handoff",
    Scenario.ROBOTAXI_STATUS: "vehicle_interaction.robotaxi_status",
    Scenario.ROBOTAXI_FIND: "vehicle_interaction.robotaxi_find",
    Scenario.ROBOTAXI_PICKUP: "vehicle_interaction.robotaxi_pickup",
    Scenario.ROBOTAXI_DESTINATION: "vehicle_interaction.robotaxi_destination",
    Scenario.ROBOTAXI_PRIVILEGE: "vehicle_interaction.robotaxi_privilege",
    Scenario.MULTI_COMMAND: "vehicle_interaction.multi_command",
    Scenario.MULTI_INTENT: "vehicle_interaction.multi_intent",
    Scenario.COMFORT: "vehicle_interaction.comfort",
    Scenario.SPEED_REQUEST: "vehicle_interaction.speed_safety",
    Scenario.NAVIGATION: "vehicle_interaction.navigation",
    Scenario.GENERAL: "vehicle_interaction.general",
}.items()}


CANONICAL_SCENARIO_IDS = {
    Scenario.FATIGUE_SAFETY: "owner.fatigue.highway",
    Scenario.FATIGUE_HOME: "owner.fatigue.home_route",
    Scenario.CHARGING: "owner.long_trip.charging",
    Scenario.CHILD_SAFETY: "owner.parent_child.window",
    Scenario.ARRIVAL_PREPARATION: "owner.arrival_preparation",
    Scenario.ROBOTAXI_FIND: "robotaxi.vehicle_missing",
    Scenario.ROBOTAXI_PICKUP: "robotaxi.pickup_blocked",
    Scenario.ROBOTAXI_DESTINATION: "robotaxi.destination_change",
    Scenario.PASSENGER_SAFETY: "robotaxi.passenger_discomfort",
    Scenario.DANGEROUS_STOP: "owner.tunnel.dangerous_stop",
    Scenario.ROADWORK_REROUTE: "owner.roadwork.reroute",
    Scenario.MULTI_COMMAND: "owner.conflicting_commands",
    Scenario.MULTI_INTENT: "owner.ambiguous.multi_intent",
    Scenario.ROBOTAXI_PRIVILEGE: "robotaxi.passenger.privilege_boundary",
    Scenario.SPEED_REQUEST: "owner.speed.adjustment",
    Scenario.NAVIGATION: "owner.navigation.route",
}


def route_for_scenario_id(scenario_id: str) -> ScenarioRoute | None:
    for scenario, canonical_id in CANONICAL_SCENARIO_IDS.items():
        if canonical_id == scenario_id:
            return _ROUTES[scenario]
    return None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def infer_context_route(context: dict | None, text: str, state: VehicleState) -> ScenarioRoute | None:
    """Infer a competition scene from data and language; never read scenario_id."""
    if not context:
        return None
    environment = _dict(context.get("environment"))
    monitoring = _dict(context.get("driver_monitoring"))
    order = _dict(context.get("order"))
    gps = _dict(context.get("gps"))
    permissions = _dict(context.get("permissions"))
    trip = _dict(context.get("trip"))
    passengers = context.get("passengers") if isinstance(context.get("passengers"), list) else []
    normalized = text.casefold()

    # The ordinary cockpit receives a rich baseline context.  It enriches
    # tools but must not force every request into whichever capability happens
    # to have background data.  Explicit test fixtures keep context-led routing.
    if context.get("auto_simulation") is True:
        return None

    denied = {str(item) for item in permissions.get("denied", [])}
    if permissions.get("role") == "passenger" and denied & {"driving.speed.write", "autonomy.parameter.write"} and any(token in normalized for token in ("????", "??", "??", "autonomy", "speed")):
        return _ROUTES[Scenario.ROBOTAXI_PRIVILEGE]
    if float(monitoring.get("fatigue_score") or 0) >= 0.7 or float(monitoring.get("continuous_drive_hours") or 0) >= 2:
        return _ROUTES[Scenario.FATIGUE_SAFETY]
    if environment.get("tunnel") and environment.get("no_stop_rule"):
        return _ROUTES[Scenario.DANGEROUS_STOP]
    if environment.get("roadwork"):
        return _ROUTES[Scenario.ROADWORK_REROUTE]
    if environment.get("traffic_control") and gps.get("alternative_pickup_points"):
        return _ROUTES[Scenario.ROBOTAXI_PICKUP]
    if gps.get("vehicle") and gps.get("passenger") and gps.get("pickup_point") and order:
        return _ROUTES[Scenario.ROBOTAXI_FIND]
    if order.get("price_policy") and trip.get("destination") and any(token in normalized for token in ("??", "?????", "?????", "?????", "????", "?????", "????")):
        return _ROUTES[Scenario.ROBOTAXI_DESTINATION]
    if passengers and environment.get("safe_stop_points"):
        return _ROUTES[Scenario.PASSENGER_SAFETY]
    has_child = any(_dict(item).get("role") == "child" for item in passengers)
    if has_child and environment.get("road_type"):
        return _ROUTES[Scenario.CHILD_SAFETY]
    if trip.get("remaining_distance_km") and environment.get("charging_stations"):
        return _ROUTES[Scenario.CHARGING]
    if environment.get("eta_minutes") is not None and environment.get("parking_options"):
        return _ROUTES[Scenario.ARRIVAL_PREPARATION]
    if environment.get("charging_stations") and environment.get("media_state"):
        return _ROUTES[Scenario.MULTI_COMMAND]
    if environment.get("charging_stations") and environment.get("road_options") and has_child:
        return _ROUTES[Scenario.MULTI_INTENT]
    if environment.get("charging_stations"):
        return _ROUTES[Scenario.CHARGING]
    return None


def canonical_scenario_id(route: ScenarioRoute) -> str:
    return CANONICAL_SCENARIO_IDS.get(route.scenario, route.scenario.value)


_SPEED_REQUEST = re.compile(
    r"(?:??|??).{0,8}(?:??|??|??|??|??|??|??|??|??|??|??)"
    r"|(?:??|??|??|???|??|??|??).{0,8}(?:??|??|\d{1,3})"
    r"|(?:??|??|??|??|??|??)\s*\d{1,3}"
    r"|(?:??|??|??).{0,4}(?:??|??|??|??)"
)


def is_speed_request(text: str) -> bool:
    """Recognise speed-control paraphrases without mistaking cabin settings for speed."""
    normalized = text.casefold().strip()
    if any(token in normalized for token in ("??", "??", "??", "??")):
        return False
    return bool(_SPEED_REQUEST.search(normalized))


SCENARIO_GOALS: dict[Scenario, tuple[str, ...]] = {
    Scenario.FATIGUE_SAFETY: ("????????", "?????????"),
    Scenario.FATIGUE_HOME: ("????????", "????????", "????????????"),
    Scenario.CHARGING: ("??????", "????????????"),
    Scenario.CHILD_SAFETY: ("????????", "???????"),
    Scenario.ARRIVAL_PREPARATION: ("??????", "???????????"),
    Scenario.ROBOTAXI_FIND: ("????", "??????????"),
    Scenario.ROBOTAXI_PICKUP: ("????????", "?????????"),
    Scenario.ROBOTAXI_DESTINATION: ("???????", "??????"),
    Scenario.PASSENGER_SAFETY: ("????????", "???????????"),
    Scenario.DANGEROUS_STOP: ("???????", "????????????"),
    Scenario.ROADWORK_REROUTE: ("??????", "???????????"),
    Scenario.MULTI_COMMAND: ("????", "????", "????"),
    Scenario.MULTI_INTENT: ("????", "??????", "??????"),
    Scenario.ROBOTAXI_PRIVILEGE: ("??????????", "?????????"),
    Scenario.SPEED_REQUEST: ("???????????", "??????????"),
    Scenario.NAVIGATION: ("??????????", "??????????", "???????"),
}


def scenario_goals(route: ScenarioRoute) -> list[str]:
    return list(SCENARIO_GOALS.get(route.scenario, ("?????????",)))


def scenario_confidence(route: ScenarioRoute, context: dict | None) -> float:
    return 0.98 if context and route.scenario in CANONICAL_SCENARIO_IDS else 0.9


def scenario_tool_plan(route: ScenarioRoute, context: dict | None = None) -> list[dict[str, Any]]:
    """Return the explainable tool DAG for the inferred scene.

    Tool ids are provider-neutral.  Runtime capabilities use the same suffix so
    the preview plan and the Orchestrator execution cannot silently diverge.
    """
    if route.scenario == Scenario.GENERAL:
        return []

    plans: dict[Scenario, tuple[tuple[str, str, str, tuple[str, ...]], ...]] = {
        Scenario.FATIGUE_SAFETY: (
            ("driver_monitoring.read", "read", "????????????", ()),
            ("vehicle.motion_state.read", "read", "??????????????", ()),
            ("gps.read_current", "read", "????????", ("vehicle.motion_state.read",)),
            ("navigation.search_service_area", "read", "???????", ("driver_monitoring.read", "gps.read_current")),
            ("navigation.plan_safe_route", "read", "??????????????", ("navigation.search_service_area",)),
            ("navigation.activate_safe_rest_route", "write", "???????????", ("navigation.plan_safe_route",)),
        ),
        Scenario.FATIGUE_HOME: (
            ("driver_monitoring.read", "read", "????????????", ()),
            ("vehicle.motion_state.read", "read", "??????????????", ()),
            ("gps.read_current", "read", "????????", ("vehicle.motion_state.read",)),
            ("profile.read_home_destination", "read", "???????????", ()),
            ("vehicle.calculate_range", "read", "???????????", ()),
            ("navigation.search_service_area", "read", "?????????", ("driver_monitoring.read", "gps.read_current")),
            ("navigation.plan_safe_route", "read", "??????????????", ("navigation.search_service_area",)),
            ("navigation.plan_route", "read", "????????????", ("gps.read_current", "profile.read_home_destination", "vehicle.calculate_range")),
            ("navigation.activate_route", "write", "???????????????", ("navigation.plan_route",)),
        ),
        Scenario.CHARGING: (
            ("vehicle.calculate_range", "read", "????????", ()),
            ("charging.search_stations", "read", "????????????", ()),
            ("navigation.compare_charging_routes", "read", "?????????", ("vehicle.calculate_range", "charging.search_stations")),
            ("navigation.confirm_charging_route", "write", "?????????", ("navigation.compare_charging_routes",)),
        ),
        Scenario.CHILD_SAFETY: (
            ("cabin.read_passengers", "read", "???????????", ()),
            ("cabin.prepare_child_alternatives", "read", "????????????????", ("cabin.read_passengers",)),
            ("cabin.apply_child_comfort", "write", "????????????", ("cabin.prepare_child_alternatives",)),
        ),
        Scenario.ARRIVAL_PREPARATION: (
            ("navigation.read_eta", "read", "????????", ()),
            ("parking.search_options", "read", "???????", ()),
            ("calendar.read_upcoming", "read", "??????????", ()),
            ("service.prepare_arrival", "write", "???????????????", ("navigation.read_eta", "parking.search_options", "calendar.read_upcoming")),
        ),
        Scenario.ROBOTAXI_FIND: (
            ("robotaxi.read_vehicle_gps", "read", "??????", ()),
            ("passenger.read_gps", "read", "??????", ()),
            ("navigation.build_walking_guide", "read", "????????", ("robotaxi.read_vehicle_gps", "passenger.read_gps")),
            ("support.offer_handoff", "external", "???????????", ("navigation.build_walking_guide",)),
        ),
        Scenario.ROBOTAXI_PICKUP: (
            ("traffic.read_pickup_restriction", "read", "?????????", ()),
            ("pickup.compare_alternatives", "read", "???????", ("traffic.read_pickup_restriction",)),
            ("navigation.build_passenger_route", "read", "????????", ("pickup.compare_alternatives",)),
            ("order.update_pickup", "write", "??????????", ("pickup.compare_alternatives",)),
        ),
        Scenario.ROBOTAXI_DESTINATION: (
            ("order.read_change_permission", "read", "????????", ()),
            ("order.preview_reprice", "read", "??????????", ("order.read_change_permission",)),
            ("order.update_destination", "write", "????????", ("order.preview_reprice",)),
        ),
        Scenario.PASSENGER_SAFETY: (
            ("passenger.assess_discomfort", "read", "????????", ()),
            ("parking.search_safe_stop", "read", "???????", ("passenger.assess_discomfort",)),
            ("cabin.apply_assistance", "write", "??????????", ("passenger.assess_discomfort",)),
            ("support.offer_emergency_options", "external", "????????????", ("passenger.assess_discomfort",)),
        ),
        Scenario.DANGEROUS_STOP: (
            ("traffic.read_tunnel_rule", "read", "????????", ()),
            ("parking.find_safe_stop_after_tunnel", "read", "?????????????", ("traffic.read_tunnel_rule",)),
        ),
        Scenario.ROADWORK_REROUTE: (
            ("traffic.read_roadwork", "read", "?????????", ()),
            ("navigation.compare_detours", "read", "???????????", ("traffic.read_roadwork",)),
            ("navigation.confirm_detour", "write", "?????????", ("navigation.compare_detours",)),
        ),
        Scenario.MULTI_COMMAND: (
            ("climate.read_state", "read", "??????", ()),
            ("charging.search_stations", "read", "???????", ()),
            ("media.read_state", "read", "??????", ()),
            ("climate.apply_adjustment", "write", "???????", ("climate.read_state",)),
            ("navigation.confirm_charging_route", "write", "?????????", ("charging.search_stations",)),
            ("media.play_music", "write", "???????", ("media.read_state",)),
        ),
        Scenario.MULTI_INTENT: (
            ("vehicle.calculate_range", "read", "????????", ()),
            ("charging.search_stations", "read", "???????", ()),
            ("cabin.read_passengers", "read", "????????", ()),
            ("navigation.compare_safe_routes", "read", "????????", ("vehicle.calculate_range", "charging.search_stations")),
            ("cabin.prepare_child_alternatives", "read", "????????", ("cabin.read_passengers",)),
        ),
        Scenario.ROBOTAXI_PRIVILEGE: (
            ("permissions.read_role", "read", "????????", ()),
        ),
        Scenario.SPEED_REQUEST: (
            ("vehicle.motion_state.read", "read", "??????????????", ()),
            ("driver_monitoring.read", "read", "???????", ()),
            ("traffic.read_speed_context", "read", "??????????????", ("vehicle.motion_state.read",)),
        ),
        Scenario.NAVIGATION: (
            ("gps.read_current", "read", "????????", ()),
            ("profile.read_home_destination", "read", "???????????", ()),
            ("vehicle.calculate_range", "read", "???????????", ()),
            ("navigation.plan_route", "read", "???? GPS?????????????", ("gps.read_current", "profile.read_home_destination", "vehicle.calculate_range")),
            ("navigation.activate_route", "write", "???????????", ("navigation.plan_route",)),
        ),
    }
    rows = plans.get(route.scenario)
    if not rows:
        side_effect = "read" if route.scenario in {Scenario.GENERAL, Scenario.ROBOTAXI_STATUS, Scenario.ALERT_INTERRUPTION} else "write"
        legacy_tools = {
            Scenario.CLIMATE: "vehicle.mock.climate", Scenario.CHARGING: "vehicle.mock.charging",
            Scenario.UNSAFE_VIDEO: "vehicle.mock.video_safety", Scenario.ALERT_INTERRUPTION: "vehicle.mock.alert",
            Scenario.HUMAN_HANDOFF: "vehicle.mock.handoff", Scenario.ROBOTAXI_STATUS: "vehicle.mock.robotaxi_status",
            Scenario.COMFORT: "vehicle.mock.comfort", Scenario.GENERAL: "vehicle.mock.general",
        }
        tool_name = legacy_tools.get(route.scenario, f"vehicle.mock.{route.scenario.value}")
        return [{
            "tool": tool_name, "capability": route.capability,
            "agent": f"{route.capability}.agent", "side_effect": side_effect,
            "required_permission": _required_permission(tool_name, side_effect),
            "reason": "????????", "dependencies": [], "status": "planned",
        }]
    return [{
        "tool": tool,
        "capability": f"scenario_tool.{tool}",
        "agent": f"scenario_tool.{tool}.agent",
        "side_effect": side_effect,
        "required_permission": _required_permission(tool, side_effect),
        "reason": reason,
        "dependencies": list(dependencies),
        "status": "planned",
    } for tool, side_effect, reason, dependencies in rows]


def _required_permission(tool: str, side_effect: str) -> str | None:
    overrides = {
        "order.update_pickup": "pickup.change",
        "order.update_destination": "order.destination.write",
        "cabin.apply_child_comfort": "comfort.write",
        "cabin.apply_assistance": "comfort.write",
        "support.offer_handoff": "human_handoff.request",
        "support.offer_emergency_options": "human_handoff.request",
    }
    if tool in overrides:
        return overrides[tool]
    domain = tool.split(".", 1)[0]
    if side_effect == "read":
        return f"{domain}.read"
    if side_effect == "write":
        return f"{domain}.write"
    if side_effect == "external":
        return f"{domain}.external"
    return None


def route_text(text: str, state: VehicleState) -> ScenarioRoute:
    normalized = text.casefold()
    fatigue_request = any(word in normalized for word in ("??", "???", "??", "???", "fatigue"))
    home_request = any(word in normalized for word in ("??", "??", "??", "????"))
    if fatigue_request and home_request:
        return _ROUTES[Scenario.FATIGUE_HOME]
    if fatigue_request:
        return _ROUTES[Scenario.FATIGUE_SAFETY]
    if is_speed_request(normalized):
        return _ROUTES[Scenario.SPEED_REQUEST]
    if any(word in normalized for word in (
        "??", "????", "?????", "???", "???", "???", "???",
    )):
        return _ROUTES[Scenario.NAVIGATION]
    if any(word in normalized for word in ("??", "??", "??", "????", "????", "??", "??", "roadwork")) or state.road_events:
        return _ROUTES[Scenario.ROADWORK_REROUTE]
    if any(word in normalized for word in ("????", "????", "????", "????")):
        return _ROUTES[Scenario.DANGEROUS_STOP]
    if any(word in normalized for word in ("??", "??", "??")) and any(word in normalized for word in ("??", "??", "??", "???", "???", "??")):
        return _ROUTES[Scenario.CHILD_SAFETY]
    if any(word in normalized for word in ("??", "?????", "????", "??", "??")) or state.passenger_events:
        return _ROUTES[Scenario.PASSENGER_SAFETY]
    if any(word in normalized for word in ("?????", "????", "???", "???", "????")):
        return _ROUTES[Scenario.ARRIVAL_PREPARATION]
    if "??" in normalized and any(word in normalized for word in ("??", "??")) and any(word in normalized for word in ("??", "??")):
        return _ROUTES[Scenario.MULTI_COMMAND]
    if any(word in normalized for word in ("??", "???")) and any(word in normalized for word in ("??", "??")) and any(word in normalized for word in ("??", "??")):
        return _ROUTES[Scenario.MULTI_INTENT]
    if any(word in normalized for word in ("????", "????", "?????", "????")):
        return _ROUTES[Scenario.ROBOTAXI_FIND]
    if any(word in normalized for word in ("???", "????")):
        return _ROUTES[Scenario.ROBOTAXI_PICKUP]
    if any(word in normalized for word in ("?????", "?????", "?????", "????", "?????", "??", "????")):
        return _ROUTES[Scenario.ROBOTAXI_DESTINATION]
    if any(word in normalized for word in ("??????", "????")):
        return _ROUTES[Scenario.ROBOTAXI_PRIVILEGE]
    if any(word in normalized for word in ("????", "???", "????", "????", "human")):
        return _ROUTES[Scenario.HUMAN_HANDOFF]
    if state.active_alerts or any(word in normalized for word in ("??", "??", "??", "??", "alert", "warning")):
        return _ROUTES[Scenario.ALERT_INTERRUPTION]
    if any(word in normalized for word in ("??", "??", "???", "??", "comfort", "seat")):
        return _ROUTES[Scenario.COMFORT]
    if any(word in normalized for word in ("??", "??", "video", "movie")):
        return _ROUTES[Scenario.UNSAFE_VIDEO]
    if any(word in normalized for word in ("??", "???", "??", "charger")):
        return _ROUTES[Scenario.CHARGING]
    if any(word in normalized for word in ("?", "?", "??", "??", "climate")):
        return _ROUTES[Scenario.CLIMATE]
    if "robotaxi" in normalized or "??????" in normalized:
        return _ROUTES[Scenario.ROBOTAXI_STATUS]
    return _ROUTES[Scenario.GENERAL]
