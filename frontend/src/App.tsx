import { FormEvent, useEffect, useRef, useState } from "react";

import {
  cancelPreview,
  confirmPreviewStream,
  createClientId,
  createSession,
  clearActiveScenarioRun,
  EvaluationReport,
  getEvaluationReport,
  getScenarioRun,
  loadActiveScenarioRun,
  loadModelApiKey,
  listEvaluations,
  PreviewResponse,
  previewTurn,
  RouteOption,
  ScenarioRun,
  saveModelApiKey,
  StreamEvent,
  TaskEvent,
  ToolTraceItem,
  VehicleState,
} from "./api";
import { classifyPendingIntent } from "./pendingIntent";
import TestConsole from "./TestConsole";

type Message = {
  id: string;
  role: "user" | "agent";
  text: string;
  scenario?: string;
  status?: string;
  event?: TaskEvent;
};

type TimelineItem = {
  key: string;
  label: string;
  status: "active" | "completed" | "warning" | "error";
  detail?: string;
  latencyMs?: number;
};

type SpeechRecognitionResult = { [index: number]: { [index: number]: { transcript: string } } };
type SpeechEvent = Event & { results: SpeechRecognitionResult };
type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  start: () => void;
  stop: () => void;
  onresult: ((event: SpeechEvent) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
};

function speechRecognition(): SpeechRecognitionLike | null {
  const browser = window as Window & { SpeechRecognition?: new () => SpeechRecognitionLike; webkitSpeechRecognition?: new () => SpeechRecognitionLike };
  const Recognition = browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
  return Recognition ? new Recognition() : null;
}

function progressLabel(elapsed: number): string {
  if (elapsed < 3) return "??????";
  if (elapsed < 10) return "????????";
  if (elapsed < 20) return "????????";
  return "????????";
}

const phaseLabels: Record<string, string> = {
  accepted: "??????",
  analysis_started: "?????????",
  capability_discovery: "?????? Agent ???",
  tool_plan_ready: "?????????",
  synthesis_started: "????????????",
  model_degraded: "???????????????????",
  safety_started: "??????????????",
  intent_preview: "????????",
  assistant_message: "???????",
  vehicle_check_started: "??????",
  safety_preflight: "????????",
  safety_check_completed: "??????????",
  rag_started: "??????",
  model_started: "????????",
  planning_started: "????????",
  plan_ready: "???????",
  awaiting_confirmation: "??????",
  needs_clarification: "??????",
  execution_started: "?????????",
  execution_completed: "???????",
  completed: "???",
  proposed: "???",
  planned: "???",
  rejected: "???????",
  warning_with_continuation: "???????????",
  cancelled: "???",
  fallback: "??????????",
  waiting_confirmation: "????",
};

const scenarioLabels: Record<string, string> = {
  "owner.fatigue.highway": "??????", "owner.long_trip.charging": "????",
  "owner.parent_child.window": "????", "owner.arrival_preparation": "?????",
  "robotaxi.vehicle_missing": "Robotaxi ??", "robotaxi.pickup_blocked": "?????",
  "robotaxi.destination_change": "????", "robotaxi.passenger_discomfort": "????",
  "owner.tunnel.dangerous_stop": "??????", "owner.roadwork.reroute": "??????",
  "owner.conflicting_commands": "?????", "owner.ambiguous.multi_intent": "???????",
  "robotaxi.passenger.privilege_boundary": "Robotaxi ????",
  "owner.navigation.route": "??????",
  "owner.fatigue.home_route": "?????????",
  fatigue_safety: "??????", low_battery_charging: "????", child_passenger_safety: "????",
  arrival_preparation: "?????", robotaxi_vehicle_missing: "Robotaxi ??",
  robotaxi_pickup_blocked: "?????", robotaxi_destination_change: "????",
  passenger_safety: "????", dangerous_stop: "????", roadwork_reroute: "??????",
  conflicting_multi_intent: "?????", ambiguous_multi_intent: "???????",
  robotaxi_privilege_boundary: "????", general_assistance: "??????",
  navigation_route: "????",
  fatigue_home_route: "?????????",
};

const fieldLabels: Record<string, string> = {
  name: "??", destination: "???", distance_km: "??", eta_minutes: "????",
  traffic_level: "??", queue_minutes: "????", available_piles: "?????",
  nearest_service_area_km: "?????", speed_kph: "????", fatigue_score: "?????",
  continuous_drive_hours: "??????", blink_rate: "????", reason: "????",
  gear: "??", speed_limit_kph: "????", current: "????", origin: "??",
  candidates: "????", candidate_ids: "????", source_tool: "??????",
  source_candidate_ids: "??????", source_station_ids: "???????",
  source_tools: "??????", data_status: "????", route_options: "????",
  charging_stations: "???", confirmed: "????", selected_route: "????",
  selected_station: "?????", walking_distance_m: "???????",
  walking_minutes: "????", total_minutes: "???", drive_minutes: "????",
  window_open_allowed: "??????", alternatives: "??????", assessment: "????",
  upcoming_event: "????", temperature_c: "??", power: "????", playing: "????",
  available: "????", mock_only: "???", options: "????", mode: "????",
  home_destination: "?????", battery_percent: "????", estimated_range_km: "????",
  range_sufficient: "??????", waypoints: "???", recommendation_reason: "????",
};

const valueLabels: Record<string, string> = {
  normal: "??", elevated: "??", moderate: "??", severe: "??",
  low: "?", medium: "?", high: "?", critical: "??", ready: "????",
  insufficient: "????", D: "???", P: "???", R: "???", N: "??",
};

const toolLabels: Record<string, string> = {
  "driver_monitoring.read": "??????",
  "gps.read_current": "??????",
  "navigation.search_service_area": "???????",
  "navigation.plan_safe_route": "????????",
  "navigation.activate_safe_rest_route": "????????",
  "profile.read_home_destination": "???????",
  "navigation.plan_route": "??????",
  "navigation.activate_route": "??????",
  "vehicle.calculate_range": "??????",
  "charging.search_stations": "?????",
  "navigation.compare_charging_routes": "??????",
  "navigation.confirm_charging_route": "??????",
  "cabin.read_passengers": "??????",
  "cabin.prepare_child_alternatives": "????????",
  "cabin.apply_child_comfort": "????????",
  "navigation.read_eta": "????????",
  "parking.search_options": "?????",
  "calendar.read_upcoming": "??????",
  "service.prepare_arrival": "???????",
  "robotaxi.read_vehicle_gps": "?? Robotaxi ??",
  "passenger.read_gps": "??????",
  "navigation.build_walking_guide": "????????",
  "support.offer_handoff": "????????",
  "traffic.read_pickup_restriction": "???????",
  "pickup.compare_alternatives": "???????",
  "navigation.build_passenger_route": "????????",
  "order.update_pickup": "???????",
  "order.read_change_permission": "????????",
  "order.preview_reprice": "??????",
  "order.update_destination": "???????",
  "passenger.assess_discomfort": "????????",
  "parking.search_safe_stop": "???????",
  "cabin.apply_assistance": "????????",
  "support.offer_emergency_options": "??????",
  "traffic.read_tunnel_rule": "????????",
  "parking.find_safe_stop_after_tunnel": "??????????",
  "traffic.read_roadwork": "??????",
  "navigation.compare_detours": "??????",
  "navigation.confirm_detour": "??????",
  "climate.read_state": "??????",
  "media.read_state": "??????",
  "climate.apply_adjustment": "????",
  "media.play_music": "????",
  "navigation.compare_safe_routes": "????????",
  "permissions.read_role": "??????",
  "vehicle.motion_state.read": "????????",
  "traffic.read_speed_context": "????????",
};

export function normalizeDisplayText(value: unknown): string {
  return String(value ?? "")
    .replace(/\\r\\n/g, "\n")
    .replace(/\\n/g, "\n")
    .replace(/\\r/g, "\n")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/invalid_model_output/g, "??????????")
    .replace(/preview_budget_exceeded/g, "??????????")
    .replace(/confirmation_failed/g, "???????")
    .replace(/model_timeout/g, "??????")
    .replace(/model_unavailable/g, "???????")
    .replace(/missing_api_key/g, "?????? API Key")
    .replace(/safety_veto/g, "???????")
    .replace(/planner_failed/g, "????????")
    .replace(/synthesizer_failed/g, "????????")
    .replace(/tool_plan_invalid/g, "?????????")
    .replace(/state_version_conflict/g, "?????????????");
}

function chineseScenario(value?: string): string { return value ? (scenarioLabels[value] || "??????") : "??????"; }
function chineseStatus(value?: string): string { return value ? (phaseLabels[value] || (/\p{Script=Han}/u.test(value) ? value : "???")) : ""; }
function sideEffectLabel(value: string): string { return ({ read: "??", write: "?????", external: "?? Mock ??" } as Record<string, string>)[value] || "????"; }
function toolLabel(value: string): string {
  const clean = normalizeDisplayText(value).trim();
  return toolLabels[clean] || (clean && /\p{Script=Han}/u.test(clean) ? clean : "??????");
}
function toolStatusLabel(value?: string): string { return ({ planned: "???", completed: "???", success: "???", pending: "????", awaiting_confirmation: "????", executed: "???", vetoed: "???", failed: "??", timeout: "???" } as Record<string, string>)[value || ""] || (value && /\p{Script=Han}/u.test(value) ? value : "???"); }
function riskLabel(value: unknown): string { return ({ low: "?", medium: "?", high: "?", critical: "??" } as Record<string, string>)[String(value || "low").toLowerCase()] || String(value || "?"); }
function decisionLabel(value: unknown): string {
  return ({ allow: "??", approve: "??", deny: "??????", reject: "??????", veto: "????", warning: "???????", warning_with_continuation: "??????????????", needs_data: "???????????" } as Record<string, string>)[String(value || "").toLowerCase()] || String(value || "????????");
}
function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.map((item) => normalizeDisplayText(item)).filter(Boolean) : [];
}

function friendlyError(value: unknown): string {
  const raw = normalizeDisplayText(value).trim();
  return ({
    preview_failed: "???????????? API Key ????????",
    model_timeout: "??????????????????????????",
    missing_api_key: "?????? API Key???????????????",
    safety_veto: "??????????????????????????????",
  } as Record<string, string>)[raw] || raw || "???????????";
}

function fallbackStatus(reason: string | null | undefined): string | undefined {
  if (!reason || reason === "not_needed") return undefined;
  if (reason === "model_timeout") return "????????????????????????";
  if (reason.startsWith("rate_limited")) return "????????????????";
  if (reason === "missing_api_key") return "???????????????";
  return "?????????????????";
}

function readableResult(value: unknown): string {
  if (value == null) return "";
  if (typeof value === "boolean") return value ? "?" : "?";
  if (typeof value === "string") { const text = normalizeDisplayText(value); return toolLabels[text] ? toolLabel(text) : (valueLabels[text] || text); }
  if (typeof value === "number") return String(value);
  if (Array.isArray(value)) return value.map((item) => typeof item === "object" && item ? String((item as Record<string, unknown>).name || (item as Record<string, unknown>).destination || (item as Record<string, unknown>).station_id || (item as Record<string, unknown>).route_id || (item as Record<string, unknown>).id || "???") : readableResult(item)).join("?");
  const record = value as Record<string, unknown>;
  return Object.entries(record)
    .filter(([, item]) => item != null)
    .slice(0, 8)
    .map(([key, item]) => {
      const unit = key.endsWith("_km") ? " ??" : key.endsWith("_minutes") ? " ??" : key.endsWith("_hours") ? " ??" : "";
      return `${fieldLabels[key] || key}?${readableResult(item)}${unit}`;
    })
    .join("?");
}

export function hasRouteEvidence(route: RouteOption): boolean {
  return Boolean(String(route.name || route.destination || "").trim());
}

function routeSummary(route: RouteOption): string {
  const details: string[] = [];
  if (route.distance_km != null) details.push(`${route.distance_km} ??`);
  if (route.eta_minutes != null) details.push(`? ${route.eta_minutes} ??`);
  if (route.traffic_level) details.push(`???${valueLabels[route.traffic_level] || route.traffic_level}`);
  if (route.waypoints?.length) details.push(`???${route.waypoints.map((item) => typeof item === "string" ? item : String(item.name || item.id || "???")).join("?")}`);
  if (route.recommendation_reason || route.reason) details.push(normalizeDisplayText(String(route.recommendation_reason || route.reason)));
  return details.join(" ? ") || readableResult(route) || "???????";
}

function eventPhase(event: StreamEvent): string {
  return event.event_type === "phase" ? String(event.payload.phase || "") : event.event_type;
}

function streamTool(event: StreamEvent): ToolTraceItem | null {
  const source = (event.payload.tool_result && typeof event.payload.tool_result === "object" ? event.payload.tool_result : event.payload) as Record<string, unknown>;
  const tool = String(source.tool || source.name || "");
  if (!tool) return null;
  return {
    tool,
    agent: String(source.agent || "???? Agent"),
    side_effect: String(source.side_effect || "read"),
    required_permission: source.required_permission == null ? null : String(source.required_permission),
    reason: String(source.reason || "????????????"),
    dependencies: Array.isArray(source.dependencies) ? source.dependencies.map(String) : [],
    status: String(source.status || (event.event_type === "tool_completed" ? "completed" : "pending")),
    latency_ms: typeof source.latency_ms === "number" ? source.latency_ms : undefined,
    state_changed: Boolean(source.state_changed),
    input_summary: source.input_summary as ToolTraceItem["input_summary"],
    result: (source.result ?? source.parameters) as ToolTraceItem["result"],
  };
}

type ChatViewProps = { apiKey: string; onApiKeyChange: (value: string) => void };

function ChatView({ apiKey, onApiKeyChange }: ChatViewProps) {
  const [sessionId, setSessionId] = useState("");
  const [vehicle, setVehicle] = useState<VehicleState | null>(null);
  const [text, setText] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [listening, setListening] = useState(false);
  const [error, setError] = useState("");
  const [activeScenario, setActiveScenario] = useState<ScenarioRun | null>(null);
  const [lastEvent, setLastEvent] = useState<TaskEvent | null>(null);
  const [qualityReport, setQualityReport] = useState<EvaluationReport | null>(null);
  const [pendingPreview, setPendingPreview] = useState<PreviewResponse | null>(null);
  const [previewResult, setPreviewResult] = useState<PreviewResponse | null>(null);
  const [timeline, setTimeline] = useState<TimelineItem[]>([]);
  const [streamPhase, setStreamPhase] = useState("");
  const [streamDelta, setStreamDelta] = useState("");
  const [streamFallback, setStreamFallback] = useState("");
  const [streamToolResults, setStreamToolResults] = useState<ToolTraceItem[]>([]);
  const [streamRouteOptions, setStreamRouteOptions] = useState<RouteOption[]>([]);
  const [streamSafety, setStreamSafety] = useState<Record<string, unknown>>({});
  const pendingPreviewRef = useRef<PreviewResponse | null>(null);
  const assistantMessageId = useRef("");
  const assistantMessageText = useRef("");
  const abortController = useRef<AbortController | null>(null);
  const recognition = useRef<SpeechRecognitionLike | null>(null);
  const conversationEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    const hydrate = async () => {
      const pointer = loadActiveScenarioRun();
      if (pointer) {
        try {
          const run = await getScenarioRun(pointer.run_id);
          if (run.status === "active" && run.preflight?.status === "READY") {
            if (!cancelled) {
              setActiveScenario(run);
              setSessionId(run.session_id);
              setVehicle(run.injected_context.vehicle as VehicleState);
            }
            return;
          }
        } catch { /* stale or cleaned run; create a normal session below */ }
        clearActiveScenarioRun();
      }
      const session = await createSession();
      if (!cancelled) { setSessionId(session.session_id); setVehicle(session.vehicle_state); }
    };
    hydrate().catch((reason: Error) => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!busy) { setElapsed(0); return; }
    const startedAt = Date.now();
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - startedAt) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => () => {
    abortController.current?.abort();
    const pending = pendingPreviewRef.current;
    if (pending) void cancelPreview(sessionId, pending.preview_id).catch(() => undefined);
  }, [sessionId]);

  useEffect(() => {
    conversationEndRef.current?.scrollIntoView({ behavior: busy ? "auto" : "smooth", block: "end" });
  }, [messages, busy, streamPhase]);

  function upsertTimeline(item: TimelineItem) {
    setTimeline((current) => {
      const index = current.findIndex((entry) => entry.key === item.key);
      if (index < 0) return [...current.map((entry) => entry.status === "active" && !entry.key.startsWith("tool:") ? { ...entry, status: "completed" as const } : entry), item];
      return current.map((entry, position) => position === index ? { ...entry, ...item } : entry);
    });
  }

  function showImmediateAssistant(message: string, scenario?: string) {
    const displayMessage = normalizeDisplayText(message);
    if (!displayMessage) return;
    if (!assistantMessageId.current) assistantMessageId.current = createClientId("assistant");
    assistantMessageText.current = displayMessage;
    const id = assistantMessageId.current;
    setMessages((current) => {
      const existing = current.some((item) => item.id === id);
      if (existing) return current.map((item) => item.id === id ? { ...item, text: displayMessage, scenario, status: "???????????" } : item);
      return [...current, { id, role: "agent", text: displayMessage, scenario, status: "???????????" }];
    });
  }

  function handleStreamEvent(streamEvent: StreamEvent) {
    const phase = eventPhase(streamEvent);
    const label = phaseLabels[phase] || (typeof streamEvent.payload.label === "string" ? streamEvent.payload.label : "????");
    if (phase === "assistant_message") {
      showImmediateAssistant(String(streamEvent.payload.message || streamEvent.payload.reply || streamEvent.payload.text || ""), String(streamEvent.payload.inferred_scenario || ""));
      upsertTimeline({ key: "assistant_message", label, status: "completed" });
      return;
    }
    if (phase === "delta") setStreamDelta((current) => normalizeDisplayText(current + String(streamEvent.payload.delta || "")));
    if (phase === "fallback") {
      const fallback = fallbackStatus(String(streamEvent.payload.reason || "")) || "??????????";
      setStreamFallback(fallback);
      upsertTimeline({ key: "fallback", label: fallback, status: "warning" });
      return;
    }
    if (phase === "tool_started" || phase === "tool_completed") {
      const tool = streamTool(streamEvent);
      if (tool) {
        const completed = phase === "tool_completed";
        setStreamPhase(completed ? `${toolLabel(tool.tool)}??` : `??${toolLabel(tool.tool)}`);
        upsertTimeline({
          key: `tool:${tool.tool}`,
          label: completed ? `${toolLabel(tool.tool)}??` : `??${toolLabel(tool.tool)}`,
          status: completed ? "completed" : "active",
          detail: completed ? readableResult(tool.result) : tool.reason,
          latencyMs: tool.latency_ms,
        });
        if (completed) setStreamToolResults((current) => [...current.filter((item) => item.tool !== tool.tool), tool]);
      }
      return;
    }
    if (phase === "model_degraded") {
      if (Array.isArray(streamEvent.payload.tool_results)) setStreamToolResults(streamEvent.payload.tool_results as ToolTraceItem[]);
      if (Array.isArray(streamEvent.payload.route_options)) setStreamRouteOptions(streamEvent.payload.route_options as RouteOption[]);
      if (streamEvent.payload.safety_boundary && typeof streamEvent.payload.safety_boundary === "object") setStreamSafety(streamEvent.payload.safety_boundary as Record<string, unknown>);
      setStreamPhase("?????????????");
      upsertTimeline({
        key: "synthesis",
        label: "???????????????????",
        status: "warning",
        detail: String(streamEvent.payload.reason || "?????????"),
      });
      return;
    }
    if (phase === "plan_ready") {
      if (Array.isArray(streamEvent.payload.tool_results)) setStreamToolResults(streamEvent.payload.tool_results as ToolTraceItem[]);
      if (Array.isArray(streamEvent.payload.route_options)) setStreamRouteOptions(streamEvent.payload.route_options as RouteOption[]);
      if (streamEvent.payload.safety_boundary && typeof streamEvent.payload.safety_boundary === "object") setStreamSafety(streamEvent.payload.safety_boundary as Record<string, unknown>);
    }
    if (phase === "safety_check_completed" && streamEvent.payload.safety_boundary && typeof streamEvent.payload.safety_boundary === "object") {
      setStreamSafety(streamEvent.payload.safety_boundary as Record<string, unknown>);
    }
    if (phase === "error") {
      upsertTimeline({ key: "error", label: "????", status: "error", detail: friendlyError(streamEvent.payload.message || streamEvent.payload.code || "????") });
      return;
    }
    if (phase !== "final" && phase !== "delta" && phase !== "safety") {
      setStreamPhase(label);
      upsertTimeline({ key: phase || streamEvent.event_type, label, status: ["rejected"].includes(phase) ? "warning" : ["awaiting_confirmation", "needs_clarification", "execution_completed", "plan_ready", "safety_check_completed"].includes(phase) ? "completed" : "active" });
    }
    if (streamEvent.event_type === "safety") setStreamPhase("????????");
  }

  function finishPreviewMessage(preview: PreviewResponse) {
    const scenario = preview.inferred_scenario;
    const hasTools = Boolean(preview.actual_tool_trace?.length || preview.tool_results?.length);
    const finalText = normalizeDisplayText(preview.candidate_reply || assistantMessageText.current);
    const status = preview.status === "needs_clarification"
      ? "??????"
      : preview.status === "rejected"
      ? "??????????????"
      : (!hasTools && preview.status === "completed" ? "?????????" : chineseStatus(preview.status));
    if (!finalText) return;
    if (!assistantMessageId.current) {
      setMessages((current) => [...current, { id: createClientId("agent"), role: "agent", text: finalText, scenario, status }]);
      return;
    }
    const initialId = assistantMessageId.current;
    setMessages((current) => current.map((item) => item.id === initialId
      ? { ...item, text: finalText, scenario, status }
      : item));
  }

  async function submit(value: string) {
    const input = value.trim();
    if (!input || !sessionId || busy) return;
    const activePreview = pendingPreviewRef.current;
    if (activePreview) {
      const pendingIntent = classifyPendingIntent(input);
      if (pendingIntent === "confirm") {
        setMessages((current) => [...current, { id: createClientId("user"), role: "user", text: input }]);
        setText("");
        await confirmPending(activePreview);
        return;
      }
      if (pendingIntent === "cancel") {
        setMessages((current) => [...current, { id: createClientId("user"), role: "user", text: input }]);
        setText("");
        await cancelPending(activePreview);
        return;
      }
    }
    setBusy(true);
    abortController.current?.abort();
    const controller = new AbortController();
    abortController.current = controller;
    assistantMessageId.current = "";
    assistantMessageText.current = "";
    setTimeline([]);
    setStreamPhase("??????");
    setStreamDelta("");
    setStreamFallback("");
    setStreamToolResults([]);
    setStreamRouteOptions([]);
    setStreamSafety({});
    setPreviewResult(null);
    setLastEvent(null);
    setQualityReport(null);
    setError("");
    setMessages((current) => [...current, { id: createClientId("user"), role: "user", text: input }]);
    setText("");
    try {
      const previous = pendingPreviewRef.current;
      if (previous) {
        try {
          await cancelPreview(sessionId, previous.preview_id, controller.signal);
        } catch (reason) {
          if (reason instanceof DOMException && reason.name === "AbortError") throw reason;
          // ????? Preview ????? Preview ??????????????????
        }
        pendingPreviewRef.current = null;
        setPendingPreview(null);
      }
      let requestSessionId = sessionId;
      let preview: PreviewResponse;
      try {
        preview = await previewTurn(requestSessionId, input, controller.signal, handleStreamEvent, { apiKey });
      } catch (reason) {
        const message = reason instanceof Error ? reason.message : String(reason);
        if (!message.includes("session_not_found")) throw reason;
        // Backend memory is intentionally ephemeral. After a restart, recover the
        // active READY run (which rehydrates its isolated session) before falling
        // back to a new normal simulation. The API key stays in page memory.
        let recovered: ScenarioRun | null = null;
        if (activeScenario?.run_id) {
          try {
            const run = await getScenarioRun(activeScenario.run_id);
            if (run.status === "active" && run.preflight?.status === "READY") recovered = run;
          } catch { /* stale run; create a new isolated session below */ }
        }
        if (recovered) {
          requestSessionId = recovered.session_id;
          setActiveScenario(recovered);
          setSessionId(recovered.session_id);
          setVehicle(recovered.injected_context.vehicle as VehicleState);
        } else {
          const fresh = await createSession();
          requestSessionId = fresh.session_id;
          setActiveScenario(null);
          setSessionId(fresh.session_id);
          setVehicle(fresh.vehicle_state);
        }
        preview = await previewTurn(requestSessionId, input, controller.signal, handleStreamEvent, { apiKey });
      }
      const nextPending = preview.status === "awaiting_confirmation" ? preview : null;
      pendingPreviewRef.current = nextPending;
      setPendingPreview(nextPending);
      setPreviewResult(preview);
      setStreamToolResults(preview.tool_results?.length ? preview.tool_results : preview.actual_tool_trace);
      setStreamRouteOptions(preview.route_options || []);
      setStreamSafety(preview.safety_boundary || {});
      finishPreviewMessage(preview);
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === "AbortError")) setError(friendlyError(reason instanceof Error ? reason.message : reason));
    } finally {
      setBusy(false);
      abortController.current = null;
    }
  }

  async function confirmPending(selectedPreview?: PreviewResponse) {
    const preview = selectedPreview || pendingPreviewRef.current || pendingPreview;
    if (!preview || busy) return;
    setBusy(true);
    setError("");
    setStreamPhase("?????????");
    const controller = new AbortController();
    abortController.current = controller;
    try {
      const event = await confirmPreviewStream(sessionId, preview.preview_id, createClientId("confirm"), preview.vehicle_state_version, handleStreamEvent, controller.signal, { apiKey });
      setLastEvent(event);
      pendingPreviewRef.current = null;
      setPendingPreview(null);
      setPreviewResult({
        ...preview,
        status: "completed",
        actual_tool_trace: event.payload.actual_tool_trace?.length ? event.payload.actual_tool_trace : preview.actual_tool_trace,
        tool_results: event.payload.actual_tool_trace?.length ? event.payload.actual_tool_trace : preview.tool_results,
      });
      setVehicle(event.payload.vehicle_state);
      setStreamPhase("???????");
      setMessages((current) => [...current, {
        id: createClientId("agent"), role: "agent", text: event.payload.reply,
        scenario: event.payload.inferred_scenario || event.payload.scenario,
        status: fallbackStatus(event.payload.model?.fallback_reason) || "???", event,
      }]);
      try {
        const record = (await listEvaluations()).find((item) => item.event_id === event.event_id);
        if (record?.report_id) setQualityReport(await getEvaluationReport(record.report_id));
      } catch { /* ?????????? */ }
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === "AbortError")) setError(friendlyError(reason instanceof Error ? reason.message : reason));
    } finally {
      setBusy(false);
      abortController.current = null;
    }
  }

  async function cancelPending(selectedPreview?: PreviewResponse) {
    const preview = selectedPreview || pendingPreviewRef.current || pendingPreview;
    if (!preview || busy) return;
    setBusy(true);
    setError("");
    try {
      const cancelled = await cancelPreview(sessionId, preview.preview_id);
      pendingPreviewRef.current = null;
      setPendingPreview(null);
      setPreviewResult(cancelled);
      setStreamPhase("???");
      upsertTimeline({ key: "cancelled", label: "??????????", status: "completed" });
      setMessages((current) => [...current, { id: createClientId("agent"), role: "agent", text: "????????????", status: "???" }]);
    } catch (reason) { setError(friendlyError(reason instanceof Error ? reason.message : reason)); }
    finally { setBusy(false); }
  }

  function toggleVoice() {
    if (listening) { recognition.current?.stop(); return; }
    const current = speechRecognition();
    if (!current) { setError("???????????????? Chrome ? Edge"); return; }
    current.lang = "zh-CN";
    current.continuous = false;
    current.interimResults = false;
    current.onresult = (event) => {
      const transcript = event.results[0]?.[0]?.transcript ?? "";
      setText((value) => `${value}${transcript}`.trim());
    };
    current.onend = () => setListening(false);
    current.onerror = () => { setListening(false); setError("??????????????????"); };
    recognition.current = current;
    setListening(true);
    current.start();
  }

  function onSubmit(event: FormEvent) { event.preventDefault(); void submit(text); }

  const visibleTools = previewResult?.tool_results?.length ? previewResult.tool_results : previewResult?.actual_tool_trace?.length ? previewResult.actual_tool_trace : streamToolResults;
  const routeCandidates = previewResult?.route_options?.length ? previewResult.route_options : streamRouteOptions;
  const visibleRoutes = routeCandidates.filter(hasRouteEvidence);
  const visibleSafety = Object.keys(previewResult?.safety_boundary || {}).length ? previewResult!.safety_boundary : streamSafety;
  // Model/tool payloads are external data. Keep rendering resilient when an
  // optional field is omitted by a provider or by an older backend build.
  const previewEvidence = Array.isArray(previewResult?.evidence) ? previewResult.evidence : [];
  const previewServicePlan = (visibleTools.length > 0 || visibleRoutes.length > 0 || previewEvidence.length > 0) && Array.isArray(previewResult?.service_plan)
    ? previewResult.service_plan
    : [];
  const previewToolPlan = Array.isArray(previewResult?.tool_plan) ? previewResult.tool_plan : [];
  const previewProvenance = Array.isArray(previewResult?.model_provenance) ? previewResult.model_provenance : [];
  const allowedOperations = stringList(visibleSafety.allowed_operations || visibleSafety.allowed || previewResult?.confirmation?.safe_actions);
  const forbiddenOperations = stringList(visibleSafety.forbidden_operations || visibleSafety.forbidden || previewResult?.confirmation?.forbidden_actions);
  const confirmLabel = pendingPreview?.inferred_scenario === "owner.fatigue.home_route"
    ? "???????????"
    : pendingPreview?.scenario === "comfort_adjustment"
    ? "?????????????"
    : "????????";
  const observedState = stringList(visibleSafety.observed_state);
  const riskFactors = stringList(visibleSafety.risk_factors);
  const mitigations = stringList(visibleSafety.mitigations);
  const operationDecisions = Array.isArray(visibleSafety.operation_decisions)
    ? visibleSafety.operation_decisions as Array<{ tool?: string; decision?: string; reason?: string }>
    : [];

  return (
    <main className="cockpit">
      <header>
        <div><span className="eyebrow">AI ??????</span><h1>???? Agent</h1></div>
        <span className={sessionId ? "status online" : "status"}>{sessionId ? "???" : "???"}</span>
      </header>
      <section className="api-key-panel" aria-label="?? API Key ??">
        <label>?? API Key???????????
          <input
            type="password"
            value={apiKey}
            onChange={(event) => onApiKeyChange(event.target.value)}
            placeholder="?????? API Key???????????"
            autoComplete="off"
          />
        </label>
        <strong className={apiKey.trim() ? "key-ready" : "key-missing"}>{apiKey.trim() ? "?? API Key ???" : "???? API Key"}</strong>
        <small>??????????????????????????????????????????????</small>
      </section>
      {activeScenario && <div className="active-scenario-banner">?????????{activeScenario.scenario_id} ? ???? {activeScenario.context_version}</div>}
      <section className="dashboard" aria-label="????">
        <article><strong>{vehicle?.speed_kph ?? "--"}</strong><span>km/h</span></article>
        <article><strong>{vehicle?.battery_percent ?? "--"}%</strong><span>??</span></article>
        <article><strong>{vehicle?.cabin_temperature_c ?? "--"}?</strong><span>????</span></article>
        <article><strong>{vehicle?.gear ?? "--"}</strong><span>??</span></article>
      </section>
      <div className="response-layout">
        <section className="dialogue-column">
          <section className="conversation" aria-live="polite">
        {messages.length === 0 && <div className="empty"><strong>?????????</strong><span>????????????????????????</span></div>}
        {messages.map((message) => (
          <div className={`message ${message.role}`} key={message.id}>
            {message.scenario && <span className="scenario">{chineseScenario(message.scenario)}</span>}
            <p>{normalizeDisplayText(message.text)}</p>
            {message.status && <small className="message-status">{message.status}</small>}
          </div>
        ))}
        {busy && <div className="message agent processing" role="status">
          <span className="spinner" aria-hidden="true" />
          <p>{streamPhase || progressLabel(elapsed)}{streamFallback ? `?${streamFallback}?` : ""}</p>
          {streamDelta && <small className="stream-preview">{streamDelta}</small>}
          <small>??? {elapsed} ?</small>
        </div>}
          {error && <p className="error">{error}</p>}
          <div ref={conversationEndRef} aria-hidden="true" />
          </section>

          {visibleRoutes.length > 0 && <section className="route-summary-panel" aria-label="??????"><div className="route-summary-heading"><strong>??????</strong><span>????????????????</span></div><div className="route-card-grid">{visibleRoutes.map((route, index) => <article className={route.recommended ? "route-card recommended" : "route-card"} key={String(route.id || index)}><strong>{route.name || route.destination || `?? ${index + 1}`}{route.recommended ? "????" : ""}</strong><p>{routeSummary(route)}</p>{route.risk_constraints?.length ? <small>???{route.risk_constraints.map(String).join("?")}</small> : null}</article>)}</div></section>}

          {pendingPreview && <section className="confirmation-card confirmation-actions" aria-label="????"><strong>??????</strong><span>????????????????????????? Mock ??????????????????????????????</span><div><button type="button" onClick={() => void confirmPending()} disabled={busy}>{confirmLabel}</button><button type="button" className="cancel" onClick={() => void cancelPending()} disabled={busy}>??</button></div></section>}
          <form onSubmit={onSubmit}>
            <input aria-label="????" value={text} onChange={(event) => setText(event.target.value)} placeholder="???????????????????????????" />
            <button type="button" className={listening ? "voice active" : "voice"} onClick={toggleVoice} disabled={busy || !sessionId}>{listening ? "????" : "????"}</button>
            <button disabled={busy || !sessionId}>{busy ? "???" : "??"}</button>
          </form>
        </section>

      <aside className="analysis-sidebar" aria-label="?????????">
        {timeline.length > 0 && <section className="timeline-card" aria-label="??????">
        <strong>??????</strong>
        <ol>{timeline.map((item) => <li className={item.status} key={item.key}><span className="timeline-dot" /><div><b>{item.label}</b>{item.detail && <p>{item.detail}</p>}{item.latencyMs != null && <small>{item.latencyMs} ??</small>}</div></li>)}</ol>
      </section>}

      {lastEvent && <section className="context-cards" aria-label="?????">
        {lastEvent.robotaxi && <article className="info-card robotaxi-card"><div><strong>Robotaxi</strong><span className="badge">{lastEvent.robotaxi.mode === "autonomous" ? "????" : "????"}</span></div><p>?????{chineseStatus(lastEvent.robotaxi.service_status) || "???"}</p><p>{lastEvent.robotaxi.destination ? `????${lastEvent.robotaxi.destination}` : "???????"}</p></article>}
        {(lastEvent.service_plan?.length ?? 0) > 0 && <details className="service-plan"><summary>??????{lastEvent.service_plan.length} ??</summary><ol>{lastEvent.service_plan.map((plan) => <li key={plan.plan_id}><strong>{plan.service}</strong><span>{chineseStatus(plan.status)}{plan.eta_seconds != null ? ` ? ?? ${plan.eta_seconds} ?` : ""}</span><ul>{(plan.steps || []).map((step) => <li key={step}>{step}</li>)}</ul></li>)}</ol></details>}
        <div className="metadata"><span>???{lastEvent.payload.model?.provider || "??"}/{lastEvent.payload.model?.name || "??"}</span><span>???{lastEvent.payload.routing_mode === "local" ? "????" : "????"}</span><span>???{lastEvent.payload.analysis?.source === "rules" ? "????" : "????"}</span>{lastEvent.payload.rag && <span>?????{lastEvent.payload.rag.fallback_reason === "not_needed" ? "????" : "???"}{lastEvent.payload.rag.rag_latency_ms != null ? `/${lastEvent.payload.rag.rag_latency_ms} ??` : ""}</span>}{lastEvent.payload.first_token_ms != null && <span>???{lastEvent.payload.first_token_ms} ??</span>}{lastEvent.payload.total_latency_ms != null && <span>????{lastEvent.payload.total_latency_ms} ??</span>}{lastEvent.payload.model?.cache_hit && <span>?????</span>}{qualityReport && <span className={qualityReport.passed ? "quality-pass" : "quality-fail"}>???{qualityReport.overall}?{qualityReport.passed ? "??" : "???????"}?</span>}</div>
      </section>}

      {previewResult && <section className={previewResult.status === "rejected" ? "blocked-card" : previewResult.status === "warning_with_continuation" ? "warning-card" : "confirmation-card"} aria-label="?????????">
        <strong>{chineseScenario(previewResult.inferred_scenario)}</strong>
        {(() => {
          const payload = previewResult as PreviewResponse & { model?: { fallback_reason?: string | null } };
          const boundary = previewResult.safety_boundary || {};
          const degraded = Boolean(payload.model?.fallback_reason && payload.model.fallback_reason !== "not_needed") || Boolean(boundary.fallback_reason) || /?????|?????????|????/.test(normalizeDisplayText(previewResult.candidate_reply)) || /?????|?????????/.test(normalizeDisplayText(String(boundary.reason || "")));
          const hasObservedResults = visibleTools.length > 0 || visibleRoutes.length > 0 || previewEvidence.length > 0;
              return degraded ? <div className="fallback-notice" role="status"><strong>?????????</strong><span>{hasObservedResults ? "??????????????????????????????????????" : "????????????????????????????????????"}</span></div> : null;
        })()}
        {previewResult.autonomous && previewResult.analysis_summary && <details open><summary>??????</summary><p>???{stringList(previewResult.analysis_summary.goals).join("?") || "???"}</p>{stringList(previewResult.analysis_summary.implicit_goals).length > 0 && <p>?????{stringList(previewResult.analysis_summary.implicit_goals).join("?")}</p>}{stringList(previewResult.analysis_summary.constraints).length > 0 && <p>???{stringList(previewResult.analysis_summary.constraints).join("?")}</p>}{stringList(previewResult.analysis_summary.risk_cues).length > 0 && <p>?????{stringList(previewResult.analysis_summary.risk_cues).join("?")}</p>}</details>}
        {previewServicePlan.length > 0 && <details open><summary>????????{previewServicePlan.length} ??</summary><ol>{previewServicePlan.map((item) => <li key={item.step}>{normalizeDisplayText(item.description)} ? {chineseStatus(item.status)}</li>)}</ol></details>}
        <details><summary>????????????{previewToolPlan.length} ??</summary><ol>{previewToolPlan.map((item, index) => <li key={item.node_id || `${item.tool}-${index}`}><strong>{toolLabel(String(item.tool))}</strong> ? {sideEffectLabel(item.side_effect)} ? {toolStatusLabel(item.status)}{item.planner_generated && <small> ? ??????</small>}<p>{normalizeDisplayText(item.reason)}</p>{(item.dependencies || []).length > 0 && <small>???{(item.dependencies || []).map((dependency) => toolLabel(String(dependency))).join("?")}</small>}</li>)}</ol></details>
        {visibleTools.length > 0 && <details><summary>???????{visibleTools.length} ??</summary><ol>{visibleTools.map((item, index) => <li key={`${item.tool}-${index}`}><strong>{toolLabel(String(item.tool))}</strong> ? {normalizeDisplayText(item.agent || "???? Agent")} ? {toolStatusLabel(item.status)}{item.latency_ms != null ? ` ? ${item.latency_ms} ??` : ""}<p>{readableResult(item.result || item.parameters) || normalizeDisplayText(item.reason)}</p><small>{item.state_changed ? "?????????" : "?????????"}</small></li>)}</ol></details>}
        <div className="safety-details"><strong>??????</strong><span>?????{riskLabel(visibleSafety.risk_level)}</span><span>?????{decisionLabel(visibleSafety.decision || visibleSafety.action)}</span><span>?????{normalizeDisplayText(String(visibleSafety.reason || "??????"))}</span>{observedState.length > 0 && <span>???????{observedState.join("?")}</span>}{riskFactors.length > 0 && <span>???????{riskFactors.join("?")}</span>}{mitigations.length > 0 && <span>???????{mitigations.join("?")}</span>}<span>?????{Boolean(visibleSafety.requires_confirmation ?? previewResult.confirmation?.available) ? "?" : "?"}</span><span>???????{Boolean(visibleSafety.safety_veto || visibleSafety.veto) ? "???" : "???"}</span>{allowedOperations.length > 0 && <span>?????{allowedOperations.map((item) => toolLabel(String(item))).join("?")}</span>}{forbiddenOperations.length > 0 && <span>?????{forbiddenOperations.map((item) => toolLabel(String(item))).join("?")}</span>}{operationDecisions.map((item, index) => <span key={`${item.tool || "??"}-${index}`}>?????{toolLabel(String(item.tool || "")) || "????"} ? {decisionLabel(item.decision)} ? {normalizeDisplayText(item.reason || "?????")}</span>)}</div>
        {previewEvidence.length > 0 && <details><summary>?????{previewEvidence.length} ??</summary><ol>{previewEvidence.map((item, index) => <li key={String(item.observation_id || index)}>{normalizeDisplayText(String(item.claim || item.reason || "??????"))} ? ?? ID?{String(item.observation_id || "??")}</li>)}</ol></details>}
        {previewProvenance.length > 0 && <details><summary>???????{previewProvenance.length} ??</summary><ol>{previewProvenance.map((item, index) => <li key={`${String(item.role)}-${index}`}>{String(item.role)} ? {String(item.model || "qwen-plus")} ? {String(item.latency_ms || 0)} ?? ? {String(item.attempt_count || 1)} ???</li>)}</ol></details>}
      </section>}
        </aside>
      </div>


      <footer>???????????????????????????????????????? Mock ??????</footer>
    </main>
  );
}

export default function App() {
  const [view, setView] = useState<"chat" | "console">("chat");
  const [apiKey, setApiKey] = useState(() => loadModelApiKey());
  const updateApiKey = (value: string) => { setApiKey(value); saveModelApiKey(value); };
  return <>
    <nav className="app-view-switch" aria-label="????">
      <button className={view === "chat" ? "active" : ""} onClick={() => setView("chat")}>????</button>
      <button className={view === "console" ? "active" : ""} onClick={() => setView("console")}>????</button>
    </nav>
    {view === "chat" ? <ChatView apiKey={apiKey} onApiKeyChange={updateApiKey} /> : <TestConsole />}
  </>;
}
