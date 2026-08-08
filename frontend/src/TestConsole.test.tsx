import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "./api";
import TestConsole from "./TestConsole";

vi.mock("./api", () => ({
  cleanupScenarioRun: vi.fn(), cloneScenarioRun: vi.fn(), confirmPreviewStream: vi.fn(),
  createScenarioRun: vi.fn(), createScenarioTemplate: vi.fn(), deleteScenarioTemplate: vi.fn(),
  getEvaluationReport: vi.fn(), listEvaluations: vi.fn(), listScenarioRuns: vi.fn(),
  listScenarioTemplates: vi.fn(), preflightScenarioRun: vi.fn(), previewTurn: vi.fn(),
  updateScenarioRun: vi.fn(), updateScenarioTemplate: vi.fn(),
}));

const payload: api.ScenarioPayload = {
  scenario_id: "owner.fatigue.highway", expected_scenario_id: "owner.fatigue.highway",
  mode: "owner_drive", user_text: "?????",
  vehicle: { speed_kph: 100, gear: "D", battery_percent: 70 },
  environment: { road_type: "highway", nearest_service_area_km: 12 },
  trip: { destination: "?????" }, driver_monitoring: { fatigue_score: 0.9 },
  order: {}, gps: {}, passengers: [], permissions: {},
  media: { driver_camera: { synthetic: true, face_detected: true } },
};

const template: api.ScenarioTemplate = {
  template_id: "builtin:owner.fatigue.highway", name: "??????", description: "??",
  scenario_id: payload.scenario_id, mode: payload.mode, payload, version: 1, built_in: true,
  archived: false, created_at: "2026-08-06T00:00:00Z", updated_at: "2026-08-06T00:00:00Z",
};

function scenarioRun(frozen = false): api.ScenarioRun {
  return {
    run_id: "run-1", scenario_id: payload.scenario_id, expected_scenario_id: payload.scenario_id,
    template_id: template.template_id, mode: payload.mode, session_id: "session-1", trip_id: "trip-1",
    order_id: null, status: "active", revision: 1, context_version: "ctx-1", frozen, is_test: true,
    context: {}, injected_context: { ...payload, run_id: "run-1" }, context_fingerprint: "abcdef1234567890",
    preflight: frozen ? { run_id: "run-1", status: "READY", missing_context: [], missing_tools: [], blockers: [], checks: { tools_registered: true }, can_start_turn: true, checked_at: "2026-08-06T00:00:00Z" } : null,
    result: null, created_at: "2026-08-06T00:00:00Z", updated_at: "2026-08-06T00:00:00Z",
  };
}

beforeEach(() => {
  vi.mocked(api.listScenarioTemplates).mockResolvedValue([template]);
  vi.mocked(api.listScenarioRuns).mockResolvedValue([]);
  vi.mocked(api.listEvaluations).mockResolvedValue([]);
});

afterEach(cleanup);

describe("TestConsole", () => {
  it("loads built-in templates and keeps form/json editors synchronized", async () => {
    render(<TestConsole />);
    await userEvent.click(await screen.findByRole("button", { name: "??????" }));
    expect(screen.getByDisplayValue("owner.fatigue.highway")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "JSON ???" }));
    expect(screen.getByDisplayValue(/"scenario_id": "owner\.fatigue\.highway"/)).toBeInTheDocument();
  });

  it("freezes READY runs and exposes clone instead of editing", async () => {
    const ready = scenarioRun(true);
    vi.mocked(api.listScenarioRuns).mockResolvedValue([ready]);
    render(<TestConsole />);
    await userEvent.click(await screen.findByRole("button", { name: /owner\.fatigue\.highway/ }));
    expect(screen.getByText("??????")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "????" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "??????" })).toBeEnabled();
  });

  it("shows real preview reply, tool plan, trace and safety boundary", async () => {
    const ready = scenarioRun(true);
    vi.mocked(api.listScenarioRuns).mockResolvedValue([ready]);
    vi.mocked(api.previewTurn).mockImplementation(async (_session, _text, _signal, onEvent) => {
      onEvent({ event_type: "phase", payload: { phase: "analysis_started" } });
      return {
        preview_id: "preview-1", session_id: "session-1", status: "awaiting_confirmation",
        scenario: "fatigue", candidate_reply: "????????????????????",
        proposed_action: {}, safety: {}, vehicle_state_version: "v1", expires_at: 1,
        language: "zh-CN", inferred_scenario: "???????", goals: ["????"], confidence: .9,
        required_capabilities: ["navigation"], service_plan: [{ step: 1, description: "?????", status: "completed" }],
        tool_plan: [{ tool: "navigation.search_service_area", agent: "navigation.agent", side_effect: "read", reason: "???????", dependencies: [], status: "completed" }],
        planned_tools: [], actual_tool_trace: [{ tool: "navigation.search_service_area", agent: "navigation.agent", side_effect: "read", reason: "???????", dependencies: [], status: "completed", latency_ms: 12, state_changed: false, result: { distance_km: 12 } }],
        safety_boundary: { risk_level: "high", decision: "confirm", reason: "?????????" },
        confirmation: { available: true },
      };
    });
    render(<TestConsole />);
    await userEvent.click(await screen.findByRole("button", { name: /owner\.fatigue\.highway/ }));
    await userEvent.click(screen.getByRole("button", { name: "??????" }));
    await waitFor(() => expect(screen.getByText("????????????????????")).toBeInTheDocument());
    expect(screen.getByText("??????")).toBeInTheDocument();
    expect(screen.getByText("??????")).toBeInTheDocument();
    expect(screen.getByText("??????")).toBeInTheDocument();
  });
});
