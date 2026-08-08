export type VehicleState = {
  speed_kph: number;
  gear: string;
  battery_percent: number;
  cabin_temperature_c: number;
  climate_power: boolean;
  navigation_active: boolean;
  media_playing: boolean;
  active_alerts: string[];
  service_plan: ServicePlan[];
  robotaxi: RobotaxiState;
  passenger_events: PassengerEvent[];
  road_events: RoadEvent[];
  comfort_mode: string | null;
  seat_position: string | null;
};

export type ServicePlan = {
  plan_id: string;
  service: string;
  status: "proposed" | "active" | "completed" | "cancelled" | string;
  steps: string[];
  eta_seconds: number | null;
};

export type RobotaxiState = {
  mode: "manual" | "assisted" | "autonomous" | "remote" | string;
  service_status: "idle" | "dispatching" | "en_route" | "waiting" | "completed" | "error" | string;
  ride_id: string | null;
  destination: string | null;
};

export type PassengerEvent = Record<string, unknown>;
export type RoadEvent = Record<string, unknown>;

export type InteractionPayload = {
  session_id: string;
  language?: string;
  scenario: string;
  inferred_scenario?: string;
  goals?: string[];
  confidence?: number;
  required_capabilities?: string[];
  reply: string;
  action: Record<string, unknown> | null;
  vehicle_state: VehicleState;
  mock: boolean;
  analysis: {
    intent: string;
    goals: string[];
    risk_level: string;
    risks: string[];
    plan: string[];
    needs_confirmation: boolean;
    source: "qwen" | "rules";
  };
  model: {
    provider: string;
    name: string;
    used: boolean;
    fallback_reason: string | null;
    latency_ms: number;
    cache_hit: boolean;
  };
  routing_mode?: string;
  first_event_ms?: number | null;
  first_token_ms?: number | null;
  safety_latency_ms?: number | null;
  rag_latency_ms?: number | null;
  model_latency_ms?: number | null;
  total_latency_ms?: number | null;
  fallback_reason?: string | null;
  rag?: RagResult;
  service_plan?: Array<Record<string, unknown>>;
  tool_plan?: ToolPlanItem[];
  planned_tools?: ToolPlanItem[];
  actual_tool_trace?: ToolTraceItem[];
  safety_decision?: Record<string, unknown>;
};

export type TaskEvent = {
  event_id: string;
  event_type: string;
  event_version: string | number;
  task_id: string;
  trace_id: string;
  occurred_at: string;
  payload: InteractionPayload;
  service_plan: ServicePlan[];
  robotaxi: RobotaxiState | null;
  passenger_events: PassengerEvent[];
  road_events: RoadEvent[];
};

export type StreamEvent = {
  event_type:
    | "phase"
    | "safety"
    | "delta"
    | "fallback"
    | "assistant_message"
    | "vehicle_check_started"
    | "tool_started"
    | "tool_completed"
    | "safety_check_completed"
    | "planning_started"
    | "plan_ready"
    | "awaiting_confirmation"
    | "needs_clarification"
    | "rejected"
    | "execution_started"
    | "execution_completed"
    | "final"
    | "error"
    | string;
  event_id?: string;
  event_version?: number;
  task_id?: string | null;
  trace_id?: string;
  payload: Record<string, unknown>;
  routing_mode?: string;
  first_event_ms?: number | null;
  first_token_ms?: number | null;
  safety_latency_ms?: number | null;
  rag_latency_ms?: number | null;
  model_latency_ms?: number | null;
  total_latency_ms?: number | null;
  fallback_reason?: string | null;
  cache_hit?: boolean;
};

export type TripContext = { trip_id: string; vehicle_id: string; session_id?: string | null; status: "requested" | "assigned" | "approaching" | "in_progress" | "completed" | "cancelled"; origin?: Record<string, unknown> | null; destination?: Record<string, unknown> | null; started_at?: string; ended_at?: string | null };
export type MediaArtifact = { asset: Record<string, unknown>; consent_id?: string | null; privacy: Record<string, unknown>; retention_until?: string };
export type RagResult = { context: string; citations: Array<Record<string, unknown>>; rag_latency_ms: number; fallback_reason: string | null; cache_hit: boolean; storage_mode?: string; degraded?: boolean };
export type EvaluationRecord = { evaluation_id: string; event_id?: string | null; report_id?: string | null; bad_case_id?: string | null; sft_candidate_id?: string | null; quality_scores?: Record<string, number> | null; quality_overall?: number | null; passed: boolean; latency_details?: Record<string, unknown> };
export type EvaluationReport = { report_id: string; evaluation_id: string; scores: Record<string, number>; overall: number; passed: boolean; summary: string; reasons: string[] };
export type ToolPlanItem = { node_id?: string; tool: string; agent: string; capability?: string; side_effect: "read" | "write" | "external" | string; required_permission?: string | null; reason: string; dependencies: string[]; status: string; planner_generated?: boolean };
export type ToolTraceItem = ToolPlanItem & {
  observation_id?: string;
  latency_ms?: number;
  state_changed?: boolean;
  before?: Record<string, unknown> | null;
  after?: Record<string, unknown> | null;
  parameters?: Record<string, unknown>;
  input_summary?: Record<string, unknown> | string | null;
  result?: Record<string, unknown> | string | null;
};
export type RouteOption = {
  id?: string;
  name?: string;
  destination?: string;
  distance_km?: number;
  eta_minutes?: number;
  traffic_level?: string;
  waypoints?: Array<string | Record<string, unknown>>;
  risk_constraints?: string[];
  reason?: string;
  recommendation_reason?: string;
  recommended?: boolean;
  [key: string]: unknown;
};
export type PreviewResponse = {
  preview_id: string; session_id: string; status: string; scenario: string; candidate_reply: string;
  proposed_action: Record<string, unknown> | null; safety: Record<string, unknown>;
  vehicle_state_version: string; expires_at: number; language: string; inferred_scenario: string;
  goals: string[]; confidence: number; required_capabilities: string[];
  service_plan: Array<{ step: number; description: string; status: string }>;
  tool_plan: ToolPlanItem[]; planned_tools: ToolPlanItem[]; actual_tool_trace: ToolTraceItem[];
  safety_boundary: Record<string, unknown>;
  workflow_id?: string;
  context_version?: string;
  tool_results?: ToolTraceItem[];
  route_options?: RouteOption[];
  confirmation?: {
    available?: boolean;
    safe_actions?: string[];
    forbidden_actions?: string[];
    [key: string]: unknown;
  };
  autonomous?: boolean;
  analysis_summary?: Record<string, unknown>;
  evidence?: Array<Record<string, unknown>>;
  model_provenance?: Array<Record<string, unknown>>;
};

export type ScenarioPayload = {
  scenario_id: string;
  expected_scenario_id?: string | null;
  template_id?: string | null;
  user_text?: string | null;
  mode: "owner_drive" | "robotaxi";
  vehicle: Partial<VehicleState> & { speed_kph: number; gear: string; battery_percent: number };
  environment: Record<string, unknown>;
  trip: Record<string, unknown>;
  driver_monitoring: Record<string, unknown>;
  robotaxi?: Record<string, unknown> | null;
  order: Record<string, unknown>;
  gps: Record<string, unknown>;
  passengers: Array<Record<string, unknown>>;
  permissions: Record<string, unknown>;
  media: Record<string, unknown>;
};

export type ScenarioTemplate = {
  template_id: string;
  name: string;
  description: string;
  scenario_id: string;
  mode: string;
  payload: ScenarioPayload;
  version: number;
  built_in: boolean;
  archived: boolean;
  created_at: string;
  updated_at: string;
};

export type ScenarioPreflight = {
  run_id: string;
  status: "READY" | "SKIPPED" | "BLOCKED" | "FAILED";
  missing_context: string[];
  missing_tools: string[];
  blockers: string[];
  checks: Record<string, boolean>;
  can_start_turn: boolean;
  checked_at: string;
};

export type ScenarioRun = {
  run_id: string;
  scenario_id: string;
  expected_scenario_id: string;
  template_id?: string | null;
  mode: string;
  session_id: string;
  trip_id: string;
  order_id?: string | null;
  status: "active" | "cleaned";
  revision: number;
  context_version: string;
  frozen: boolean;
  is_test: true;
  context: Record<string, unknown>;
  injected_context: ScenarioPayload & Record<string, unknown>;
  context_fingerprint: string;
  preflight?: ScenarioPreflight | null;
  result?: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
};

// Empty base keeps production browser traffic same-origin. A relative URL is
// also convenient for the local Vite proxy and can still be overridden for
// development with VITE_API_BASE.
const apiBase = import.meta.env.VITE_API_BASE ?? "";

/**
 * Browser-compatible client identifier. Some embedded/HTTP pages expose
 * Web Crypto but omit randomUUID (notably non-secure origins and older WebViews).
 * These IDs are only UI keys/idempotency keys, never authentication material.
 */
export function createClientId(prefix = "id"): string {
  const cryptoApi = globalThis.crypto;
  if (typeof cryptoApi?.randomUUID === "function") return `${prefix}-${cryptoApi.randomUUID()}`;
  if (typeof cryptoApi?.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    cryptoApi.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
    return `${prefix}-${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export type RequestOptions = { apiKey?: string };

function modelHeaders(apiKey?: string, accept?: string): Record<string, string> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (accept) headers.Accept = accept;
  const trimmed = apiKey?.trim();
  if (trimmed) headers["X-Model-Api-Key"] = trimmed;
  return headers;
}

async function scenarioJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: string | { message?: string; code?: string } };
    const detail = typeof body.detail === "string" ? body.detail : body.detail?.message || body.detail?.code;
    throw new Error(detail || `?????????${response.status}?`);
  }
  return response.status === 204 ? undefined as T : response.json();
}

export function listScenarioTemplates(): Promise<ScenarioTemplate[]> {
  return scenarioJson("/api/v1/test/scenarios/templates");
}

export function createScenarioTemplate(name: string, description: string, payload: ScenarioPayload): Promise<ScenarioTemplate> {
  return scenarioJson("/api/v1/test/scenarios/templates", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description, payload }),
  });
}

export function updateScenarioTemplate(templateId: string, name: string, description: string, payload: ScenarioPayload, expectedVersion: number): Promise<ScenarioTemplate> {
  return scenarioJson(`/api/v1/test/scenarios/templates/${templateId}`, {
    method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description, payload, expected_version: expectedVersion }),
  });
}

export function deleteScenarioTemplate(templateId: string): Promise<void> {
  return scenarioJson(`/api/v1/test/scenarios/templates/${templateId}`, { method: "DELETE" });
}

export function listScenarioRuns(): Promise<ScenarioRun[]> {
  return scenarioJson("/api/v1/test/scenarios/runs");
}

export function getScenarioRun(runId: string): Promise<ScenarioRun> {
  return scenarioJson(`/api/v1/test/scenarios/runs/${encodeURIComponent(runId)}`);
}

const ACTIVE_SCENARIO_RUN_KEY = "car3.activeScenarioRun";
const MODEL_API_KEY_KEY = "car3.modelApiKey";

export type ActiveScenarioRun = Pick<ScenarioRun, "run_id" | "session_id" | "scenario_id" | "context_version">;

export function loadActiveScenarioRun(): ActiveScenarioRun | null {
  try {
    const raw = localStorage.getItem(ACTIVE_SCENARIO_RUN_KEY);
    return raw ? JSON.parse(raw) as ActiveScenarioRun : null;
  } catch {
    return null;
  }
}

export function setActiveScenarioRun(run: ScenarioRun): void {
  localStorage.setItem(ACTIVE_SCENARIO_RUN_KEY, JSON.stringify({
    run_id: run.run_id, session_id: run.session_id, scenario_id: run.scenario_id, context_version: run.context_version,
  } satisfies ActiveScenarioRun));
}

export function clearActiveScenarioRun(): void {
  localStorage.removeItem(ACTIVE_SCENARIO_RUN_KEY);
}

export function loadModelApiKey(): string {
  try { return localStorage.getItem(MODEL_API_KEY_KEY) || ""; } catch { return ""; }
}

export function saveModelApiKey(value: string): void {
  try {
    if (value) localStorage.setItem(MODEL_API_KEY_KEY, value);
    else localStorage.removeItem(MODEL_API_KEY_KEY);
  } catch { /* private browsing may disable storage; in-memory state still works */ }
}

export function createScenarioRun(payload: ScenarioPayload): Promise<ScenarioRun> {
  return scenarioJson("/api/v1/test/scenarios/runs", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
}

export function updateScenarioRun(runId: string, payload: ScenarioPayload, expectedRevision: number): Promise<ScenarioRun> {
  return scenarioJson(`/api/v1/test/scenarios/runs/${runId}`, {
    method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, expected_revision: expectedRevision }),
  });
}

export function cloneScenarioRun(runId: string): Promise<ScenarioRun> {
  return scenarioJson(`/api/v1/test/scenarios/runs/${runId}/clone`, { method: "POST" });
}

export function preflightScenarioRun(runId: string): Promise<ScenarioPreflight> {
  return scenarioJson(`/api/v1/test/scenarios/runs/${runId}/preflight`, { method: "POST" });
}

export function cleanupScenarioRun(runId: string): Promise<ScenarioRun> {
  return scenarioJson(`/api/v1/test/scenarios/runs/${runId}/cleanup`, { method: "POST" });
}

export async function createSession(): Promise<{ session_id: string; vehicle_state: VehicleState }> {
  const response = await fetch(`${apiBase}/api/v1/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (!response.ok) throw new Error("?????? Mock ??");
  return response.json();
}

export async function sendTurn(sessionId: string, text: string): Promise<TaskEvent> {
  const response = await fetch(`${apiBase}/api/v1/sessions/${sessionId}/turns`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) throw new Error("????????");
  const event = await response.json();
  return event as TaskEvent;
}

async function consumeSse(
  response: Response,
  onEvent: (event: StreamEvent) => void,
): Promise<StreamEvent> {
  if (!response.body) throw new Error("????????");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalEvent: StreamEvent | null = null;
  const consume = (raw: string) => {
    const lines = raw.split(/\r?\n/);
    const type = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
    const data = lines.filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim()).join("\n");
    if (!data) return;
    const event = JSON.parse(data) as StreamEvent;
    event.event_type = type || event.event_type;
    onEvent(event);
    if (event.event_type === "final") finalEvent = event;
    if (event.event_type === "error") {
      const detail = event.payload.error as Record<string, unknown> | undefined;
      throw new Error(String(detail?.reason || event.payload.message || event.payload.code || "??????"));
    }
  };
  while (true) {
    const chunk = await reader.read();
    buffer += decoder.decode(chunk.value || new Uint8Array(), { stream: !chunk.done });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    parts.forEach(consume);
    if (chunk.done) break;
  }
  if (buffer.trim()) consume(buffer);
  const completed = finalEvent as StreamEvent | null;
  if (!completed) throw new Error("??????????");
  return completed;
}

export async function previewTurn(sessionId: string, text: string, signal: AbortSignal, onEvent: (event: StreamEvent) => void, options: RequestOptions = {}): Promise<PreviewResponse> {
  const response = await fetch(`${apiBase}/api/v2/sessions/${sessionId}/turns/preview/stream`, { method: "POST", headers: modelHeaders(options.apiKey, "text/event-stream"), body: JSON.stringify({ text }), signal });
  if (!response.ok) throw new Error(`????????${response.status}?`);
  const finalEvent = await consumeSse(response, onEvent);
  return finalEvent.payload as unknown as PreviewResponse;
}

export async function confirmPreview(sessionId: string, previewId: string, idempotencyKey: string, expectedVehicleStateVersion: string, signal?: AbortSignal, options: RequestOptions = {}): Promise<TaskEvent> {
  const response = await fetch(`${apiBase}/api/v2/sessions/${sessionId}/previews/${previewId}/confirm`, { method: "POST", headers: modelHeaders(options.apiKey), body: JSON.stringify({ idempotency_key: idempotencyKey, expected_vehicle_state_version: expectedVehicleStateVersion }), signal });
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: string; error?: { reason?: string } };
    throw new Error(body.error?.reason || body.detail || `???????${response.status}?`);
  }
  return response.json();
}

export async function confirmPreviewStream(
  sessionId: string,
  previewId: string,
  idempotencyKey: string,
  expectedVehicleStateVersion: string,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
  options: RequestOptions = {},
): Promise<TaskEvent> {
  const body = JSON.stringify({ idempotency_key: idempotencyKey, expected_vehicle_state_version: expectedVehicleStateVersion });
  const response = await fetch(`${apiBase}/api/v2/sessions/${sessionId}/previews/${previewId}/confirm/stream`, {
    method: "POST",
    headers: modelHeaders(options.apiKey, "text/event-stream"),
    body,
    signal,
  });
  if ([404, 405, 501].includes(response.status)) {
    onEvent({ event_type: "phase", payload: { phase: "execution_started", label: "??????????" } });
    const event = await confirmPreview(sessionId, previewId, idempotencyKey, expectedVehicleStateVersion, signal, options);
    onEvent({ event_type: "execution_completed", payload: { phase: "execution_completed", result: event } });
    return event;
  }
  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({})) as { detail?: string; error?: { reason?: string } };
    throw new Error(errorBody.error?.reason || errorBody.detail || `???????${response.status}?`);
  }
  const finalEvent = await consumeSse(response, onEvent);
  const payload = finalEvent.payload as Record<string, unknown>;
  const nested = payload.result as Record<string, unknown> | undefined;
  return ((nested?.event_id ? nested : payload) as unknown) as TaskEvent;
}

export async function cancelPreview(sessionId: string, previewId: string, signal?: AbortSignal): Promise<PreviewResponse> {
  const response = await fetch(`${apiBase}/api/v2/sessions/${sessionId}/previews/${previewId}`, { method: "DELETE", signal });
  if (!response.ok) throw new Error(`???????${response.status}?`);
  return response.json();
}

export async function streamTurn(
  sessionId: string,
  text: string,
  signal: AbortSignal,
  onEvent: (event: StreamEvent) => void,
): Promise<TaskEvent> {
  const response = await fetch(`${apiBase}/api/v1/sessions/${sessionId}/turns/stream`, {
    method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ text }), signal,
  });
  if (!response.ok || !response.body) throw new Error(`stream_unavailable:${response.status}`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalEvent: StreamEvent | null = null;
  const consume = (raw: string) => {
    const lines = raw.split(/\r?\n/);
    const type = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
    const data = lines.find((line) => line.startsWith("data:"))?.slice(5).trim();
    if (!data) return;
    const event = JSON.parse(data) as StreamEvent;
    event.event_type = type || event.event_type;
    onEvent(event);
    if (event.event_type === "final") finalEvent = event;
    if (event.event_type === "error") {
      const detail = event.payload.error as Record<string, unknown> | undefined;
      throw new Error(String(detail?.reason || event.payload.message || event.payload.code || "??????"));
    }
  };
  while (true) {
    const chunk = await reader.read();
    buffer += decoder.decode(chunk.value || new Uint8Array(), { stream: !chunk.done });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    parts.forEach(consume);
    if (chunk.done) break;
  }
  if (buffer.trim()) consume(buffer);
  const completed = finalEvent as StreamEvent | null;
  if (!completed) throw new Error("stream_missing_final");
  const payload = {
    ...(completed.payload as InteractionPayload),
    routing_mode: completed.routing_mode,
    first_event_ms: completed.first_event_ms,
    first_token_ms: completed.first_token_ms,
    safety_latency_ms: completed.safety_latency_ms,
    rag_latency_ms: completed.rag_latency_ms,
    model_latency_ms: completed.model_latency_ms,
    total_latency_ms: completed.total_latency_ms,
    fallback_reason: completed.fallback_reason,
  } as InteractionPayload;
  const state = payload.vehicle_state;
  return {
    event_id: completed.event_id || createClientId("event"), event_type: "vehicle.interaction.completed",
    event_version: completed.event_version || 1, task_id: completed.task_id || "", trace_id: completed.trace_id || "",
    occurred_at: new Date().toISOString(), payload,
    service_plan: (state.service_plan || []) as ServicePlan[], robotaxi: (state.robotaxi || null) as RobotaxiState | null,
    passenger_events: state.passenger_events || [], road_events: state.road_events || [],
  };
}

export async function startTrip(trip: TripContext): Promise<TripContext> {
  const response = await fetch(`${apiBase}/api/v1/data/trips`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(trip) });
  if (!response.ok) throw new Error("trip_start_failed");
  return response.json();
}

export async function uploadMediaMetadata(metadata: { asset_type: "file" | "audio" | "image" | "video"; content_type?: string; content_size?: number; trip_id?: string; session_id?: string; consent_id?: string; redacted?: boolean; object_key?: string }): Promise<MediaArtifact> {
  const response = await fetch(`${apiBase}/api/v1/data/media/upload`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(metadata) });
  if (!response.ok) throw new Error("media_metadata_upload_failed");
  return response.json();
}

export async function queryRag(query: string, signal?: AbortSignal): Promise<RagResult> {
  const response = await fetch(`${apiBase}/api/v1/rag/query`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query }), signal });
  if (!response.ok) throw new Error("rag_query_failed");
  return response.json();
}

export async function syncRag(tripId?: string, sessionId?: string): Promise<Record<string, unknown>> {
  const response = await fetch(`${apiBase}/api/v1/rag/sync`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ trip_id: tripId, session_id: sessionId }) });
  if (!response.ok) throw new Error("rag_sync_failed");
  return response.json();
}

export async function listEvaluations(): Promise<EvaluationRecord[]> {
  const response = await fetch(`${apiBase}/api/v1/evaluations`);
  if (!response.ok) throw new Error("evaluation_query_failed");
  return response.json();
}

export async function getEvaluationReport(reportId: string): Promise<EvaluationReport> {
  const response = await fetch(`${apiBase}/api/v1/evaluations/reports/${reportId}`);
  if (!response.ok) throw new Error("evaluation_report_failed");
  return response.json();
}

export async function transcribeAudio(file: Blob, signal?: AbortSignal): Promise<{ text: string; language?: string }> {
  const form = new FormData(); form.append("file", file, "browser-audio.wav");
  const response = await fetch(`${apiBase}/v1/audio/transcriptions`, { method: "POST", body: form, signal });
  if (!response.ok) throw new Error("asr_unavailable");
  return response.json();
}

/** Optional MCP transport adapter; deployments may expose MCP as a separate ASGI app. */
export async function readMcpSseEndpoint(signal?: AbortSignal): Promise<string | null> {
  const response = await fetch(`${apiBase}/mcp/sse`, { headers: { Accept: "text/event-stream" }, signal });
  if (!response.ok || !response.body) return null;
  const reader = response.body.getReader();
  const text = new TextDecoder().decode((await reader.read()).value || new Uint8Array());
  const line = text.split(/\r?\n/).find((item) => item.startsWith("data:"));
  return line ? line.slice(5).trim() : null;
}
