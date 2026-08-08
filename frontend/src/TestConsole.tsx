import { ChangeEvent, useEffect, useMemo, useRef, useState } from "react";

import {
  cleanupScenarioRun,
  clearActiveScenarioRun,
  cloneScenarioRun,
  createClientId,
  confirmPreviewStream,
  createScenarioRun,
  createScenarioTemplate,
  deleteScenarioTemplate,
  EvaluationReport,
  getEvaluationReport,
  getScenarioRun,
  loadActiveScenarioRun,
  listEvaluations,
  listScenarioRuns,
  listScenarioTemplates,
  setActiveScenarioRun,
  preflightScenarioRun,
  PreviewResponse,
  ScenarioPayload,
  ScenarioPreflight,
  ScenarioRun,
  ScenarioTemplate,
  StreamEvent,
  updateScenarioRun,
  updateScenarioTemplate,
} from "./api";

const sectionNames: Array<[keyof ScenarioPayload, string]> = [
  ["environment", "?????"], ["gps", "GPS????????"],
  ["trip", "??"], ["order", "Robotaxi ??"],
  ["passengers", "??"], ["driver_monitoring", "????"],
  ["media", "???????"], ["permissions", "?????"],
];

const emptyPayload: ScenarioPayload = {
  scenario_id: "", expected_scenario_id: "", mode: "owner_drive",
  vehicle: { speed_kph: 0, gear: "P", battery_percent: 70 },
  environment: {}, trip: {}, driver_monitoring: {}, order: {}, gps: {},
  passengers: [], permissions: {}, media: {},
};

function editablePayload(source: Record<string, unknown>): ScenarioPayload {
  const value = source as Partial<ScenarioPayload>;
  return {
    ...emptyPayload,
    scenario_id: String(value.scenario_id || ""),
    expected_scenario_id: value.expected_scenario_id == null ? null : String(value.expected_scenario_id),
    template_id: value.template_id == null ? null : String(value.template_id),
    mode: value.mode === "robotaxi" ? "robotaxi" : "owner_drive",
    vehicle: { ...emptyPayload.vehicle, ...(value.vehicle || {}) },
    environment: value.environment || {}, trip: value.trip || {},
    driver_monitoring: value.driver_monitoring || {}, robotaxi: value.robotaxi || null,
    order: value.order || {}, gps: value.gps || {}, passengers: value.passengers || [],
    permissions: value.permissions || {}, media: value.media || {},
  };
}

function normalizeConsoleText(value: unknown): string {
  return String(value ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\n/g, "\n")
    .replace(/\r/g, "\n");
}

const consoleToolLabels: Record<string, string> = {
  "driver_monitoring.read": "??????", "gps.read_current": "??????",
  "navigation.search_service_area": "???????", "navigation.plan_safe_route": "????????",
  "profile.read_home_destination": "???????", "navigation.plan_route": "??????",
  "vehicle.calculate_range": "????", "charging.search_stations": "?????",
  "navigation.compare_charging_routes": "??????", "cabin.read_passengers": "??????",
  "cabin.prepare_child_alternatives": "????????", "navigation.read_eta": "????????",
  "parking.search_options": "?????", "calendar.read_upcoming": "??????",
  "robotaxi.read_vehicle_gps": "?? Robotaxi ??", "passenger.read_gps": "??????",
  "navigation.build_walking_guide": "??????", "support.offer_handoff": "??????",
  "traffic.read_pickup_restriction": "???????", "pickup.compare_alternatives": "???????",
  "order.update_pickup": "???????", "order.read_change_permission": "????????",
  "order.preview_reprice": "??????", "order.update_destination": "???????",
  "passenger.assess_discomfort": "??????", "parking.search_safe_stop": "???????",
  "cabin.apply_assistance": "????????", "support.offer_emergency_options": "??????",
  "traffic.read_tunnel_rule": "????????", "parking.find_safe_stop_after_tunnel": "????????",
  "traffic.read_roadwork": "??????", "navigation.compare_detours": "??????",
  "climate.read_state": "??????", "media.read_state": "??????",
  "climate.apply_adjustment": "????", "media.play_music": "????",
  "permissions.read_role": "??????", "vehicle.motion_state.read": "????????",
};
function displaySideEffect(value: unknown): string {
  return ({ read: "??", write: "?????", external: "?? Mock ??" } as Record<string, string>)[String(value || "")] || "????";
}
function displayStatus(value: unknown): string {
  return ({ planned: "???", pending: "????", completed: "???", success: "???", executed: "???", awaiting_confirmation: "????", vetoed: "???", failed: "??", timeout: "???" } as Record<string, string>)[String(value || "")] || "???";
}

function displayTool(value: unknown): string {
  const clean = normalizeConsoleText(value).trim();
  if (consoleToolLabels[clean]) return consoleToolLabels[clean];
  if (!clean || /\p{Script=Han}/u.test(clean)) return clean || "????";
  const parts = clean.split(".");
  const action = parts[parts.length - 1];
  const actionLabels: Record<string, string> = { read: "??", search: "??", plan: "??", compare: "??", build: "??", update: "??", apply: "??", confirm: "??", calculate: "??", preview: "??", offer: "??" };
  return "?????" + (actionLabels[action] || "??") + "?";
}

function pretty(value: unknown): string {
  return normalizeConsoleText(JSON.stringify(value, null, 2)).replace(/([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)/g, (token) => displayTool(token));
}

function phaseLabel(event: StreamEvent): string {
  const phase = String(event.payload.phase || event.event_type);
  const labels: Record<string, string> = {
    accepted: "?????", analysis_started: "??????", capability_discovery: "????????",
    tool_plan_ready: "???????", preview_failed: "??????", vehicle_check_started: "???????GPS ?????",
    tool_started: "??????", tool_completed: "??????", synthesis_started: "??????",
    safety_started: "????????", plan_ready: "?????", awaiting_confirmation: "??????",
    execution_started: "?????????", execution_completed: "????", final: "????",
  };
  return labels[phase] || labels[event.event_type] || phase;
}

function localIssues(payload: ScenarioPayload): string[] {
  const issues: string[] = [];
  if (!payload.scenario_id.trim()) issues.push("????????????????");
  if (!payload.vehicle.gear) issues.push("??????");
  const requiredSections: Array<[keyof ScenarioPayload, string]> = [
    ["environment", "?????"], ["gps", "GPS????????"], ["trip", "??"],
    ["order", "Robotaxi ??"], ["driver_monitoring", "????"],
    ["permissions", "?????"], ["media", "???????"],
  ];
  for (const [key, label] of requiredSections) {
    const value = payload[key];
    if (!value || (typeof value === "object" && !Array.isArray(value) && Object.keys(value as object).length === 0)) {
      issues.push(`?????????${label}`);
    }
  }
  if (!Array.isArray(payload.passengers) || payload.passengers.length === 0) issues.push("????/???????");
  const serialized = JSON.stringify(payload).toLowerCase();
  for (const token of ["api_key", "token", "secret", "base64", "camera_raw", "frame_raw"]) {
    if (serialized.includes(`\"${token}\"`)) issues.push(`?????????${token}`);
  }
  return issues;
}

export default function TestConsole() {
  const [templates, setTemplates] = useState<ScenarioTemplate[]>([]);
  const [runs, setRuns] = useState<ScenarioRun[]>([]);
  const [selectedTemplate, setSelectedTemplate] = useState<ScenarioTemplate | null>(null);
  const [run, setRun] = useState<ScenarioRun | null>(null);
  const [payload, setPayload] = useState<ScenarioPayload>(emptyPayload);
  const [jsonText, setJsonText] = useState(pretty(emptyPayload));
  const [sectionDrafts, setSectionDrafts] = useState<Record<string, string>>({});
  const [editorMode, setEditorMode] = useState<"form" | "json">("form");
  const [preflight, setPreflight] = useState<ScenarioPreflight | null>(null);
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [events, setEvents] = useState<string[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [templateName, setTemplateName] = useState("?????");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const syncPayload = (next: ScenarioPayload) => {
    const environmentOnly = { ...next } as ScenarioPayload;
    delete environmentOnly.user_text;
    setPayload(environmentOnly);
    setJsonText(pretty(environmentOnly));
    setSectionDrafts(Object.fromEntries(sectionNames.map(([key]) => [key, pretty(environmentOnly[key])] )));
  };

  const reload = async () => {
    const [templateList, runList] = await Promise.all([listScenarioTemplates(), listScenarioRuns()]);
    setTemplates(templateList);
    setRuns(runList);
  };

  useEffect(() => {
    let disposed = false;
    (async () => {
      try {
        const [templateList, runList] = await Promise.all([listScenarioTemplates(), listScenarioRuns()]);
        if (disposed) return;
        setTemplates(templateList);
        setRuns(runList);

        const active = loadActiveScenarioRun();
        if (!active) {
          const defaultTemplate = templateList.find((item) => item.built_in) || templateList[0];
          if (defaultTemplate) {
            setSelectedTemplate(defaultTemplate);
            setTemplateName(defaultTemplate.built_in ? defaultTemplate.name + "????" : defaultTemplate.name);
            syncPayload({ ...editablePayload(defaultTemplate.payload), template_id: defaultTemplate.template_id });
          }
          return;
        }
        const restored = runList.find((item) => item.run_id === active.run_id) || await getScenarioRun(active.run_id);
        if (disposed) return;
        if (restored.status === "active" && restored.preflight?.status === "READY") {
          setRun(restored);
          setSelectedTemplate(templateList.find((item) => item.template_id === restored.template_id) || null);
          setPreflight(restored.preflight);
          syncPayload(editablePayload(restored.injected_context));
          setError("");
        } else {
          clearActiveScenarioRun();
          setError("????????? READY??????????????????????????");
        }
      } catch (reason) {
        if (!disposed) setError(reason instanceof Error ? reason.message : String(reason));
      }
    })();
    return () => { disposed = true; };
  }, []);

  const issues = useMemo(() => localIssues(payload), [payload]);
  const locked = Boolean(run?.frozen || run?.status === "cleaned");
  const selectedCustom = selectedTemplate && !selectedTemplate.built_in ? selectedTemplate : null;

  const selectTemplate = (item: ScenarioTemplate) => {
    setSelectedTemplate(item); setRun(null); setPreflight(null); setPreview(null); setEvaluation(null); setEvents([]);
    clearActiveScenarioRun();
    setTemplateName(item.built_in ? `${item.name}????` : item.name);
    syncPayload({ ...editablePayload(item.payload), template_id: item.template_id });
  };

  const selectRun = (item: ScenarioRun) => {
    setRun(item); setSelectedTemplate(templates.find((entry) => entry.template_id === item.template_id) || null);
    setPreflight(item.preflight || null); setPreview(null); setEvaluation(null); setEvents([]);
    syncPayload(editablePayload(item.injected_context));
    if (item.preflight?.status === "READY" && item.status === "active") setActiveScenarioRun(item);
    else clearActiveScenarioRun();
  };

  const execute = async (task: () => Promise<void>) => {
    setBusy(true); setError("");
    try { await task(); } catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
    finally { setBusy(false); }
  };

  const applyJson = () => {
    try { syncPayload(editablePayload(JSON.parse(jsonText))); setError(""); }
    catch { setError("JSON ???????????????"); }
  };

  const applySection = (key: keyof ScenarioPayload) => {
    try {
      const value = JSON.parse(sectionDrafts[String(key)] || "null");
      syncPayload({ ...payload, [key]: value } as ScenarioPayload);
      setError("");
    } catch { setError(`${sectionNames.find(([item]) => item === key)?.[1] || key} JSON ????`); }
  };

  const importEnvironment = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>;
      const source = (parsed.injected_context || parsed.payload || parsed.environment_settings || parsed) as Record<string, unknown>;
      const imported = editablePayload(source);
      syncPayload(imported);
      setSelectedTemplate(null);
      setRun(null);
      setPreflight(null);
      clearActiveScenarioRun();
      setPreview(null);
      setEvents([]);
      setError("???????????????? Preflight");
    } catch {
      setError("?? JSON ?????????????GPS????????");
    }
  };

  const exportEnvironment = () => {
    const exportPayload = { ...payload, user_text: undefined };
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${payload.scenario_id || "scenario-environment"}-${createClientId("export")}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const createRun = () => execute(async () => {
    if (issues.length) throw new Error(issues.join("?"));
    const created = await createScenarioRun(payload);
    const result = await preflightScenarioRun(created.run_id);
    const refreshed = await getScenarioRun(created.run_id);
    setRun(refreshed);
    setPreflight(result);
    setPreview(null);
    setEvents([]);
    if (result.status === "READY" && refreshed.status === "active") {
      setActiveScenarioRun(refreshed);
      setError("");
    } else {
      clearActiveScenarioRun();
      setError(
        result.blockers?.length
          ? "?????????" + result.blockers.join("?")
          : "???????????????????????",
      );
    }
    await reload();
  });

  const saveDraft = () => execute(async () => {
    if (!run) throw new Error("????????");
    const updated = await updateScenarioRun(run.run_id, payload, run.revision);
    setRun(updated); setPreflight(null); clearActiveScenarioRun(); await reload();
  });

  const runPreflight = () => execute(async () => {
    if (!run) throw new Error("????????");
    const result = await preflightScenarioRun(run.run_id);
    setPreflight(result);
    const refreshed = (await listScenarioRuns()).find((item) => item.run_id === run.run_id);
    if (refreshed) {
      setRun(refreshed);
      if (result.status === "READY" && refreshed.status === "active") setActiveScenarioRun(refreshed);
      else clearActiveScenarioRun();
    }
    await reload();
  });

  const confirm = () => execute(async () => {
    if (!run || !preview) throw new Error("?????????");
    const controller = new AbortController();
    await confirmPreviewStream(
      run.session_id, preview.preview_id, createClientId("confirm"), preview.vehicle_state_version,
      (event) => setEvents((current) => [...current, phaseLabel(event)]), controller.signal,
    );
    const records = await listEvaluations();
    const latest = [...records].reverse().find((item) => item.report_id);
    if (latest?.report_id) setEvaluation(await getEvaluationReport(latest.report_id));
  });

  const clone = () => execute(async () => {
    if (!run) throw new Error("??????");
    const copied = await cloneScenarioRun(run.run_id);
    setRun(copied); setPreflight(null); setPreview(null); setEvents([]);
    clearActiveScenarioRun();
    syncPayload(editablePayload(copied.injected_context));
    await reload();
  });

  const cleanup = () => execute(async () => {
    if (!run) throw new Error("??????");
    const cleaned = await cleanupScenarioRun(run.run_id);
    setRun(cleaned); clearActiveScenarioRun(); await reload();
  });

  const saveTemplate = () => execute(async () => {
    const saved = await createScenarioTemplate(templateName, "?????????? Mock ??", payload);
    setSelectedTemplate(saved); await reload();
  });

  const updateTemplate = () => execute(async () => {
    if (!selectedCustom) throw new Error("???????????????????");
    const saved = await updateScenarioTemplate(selectedCustom.template_id, templateName, selectedCustom.description, payload, selectedCustom.version);
    setSelectedTemplate(saved); await reload();
  });

  const removeTemplate = () => execute(async () => {
    if (!selectedCustom) throw new Error("????????");
    await deleteScenarioTemplate(selectedCustom.template_id);
    setSelectedTemplate(null); syncPayload(emptyPayload); await reload();
  });

  return (
    <main className="test-console">
      <header className="console-header">
        <div><span className="eyebrow">????????? Mock ???</span><h1>???????</h1></div>
        <strong className="mock-banner">?? Mock ?? ? ????????</strong>
      </header>

      <section className="console-grid">
        <aside className="console-sidebar">
          <h2>????</h2>
          <h3>?????{templates.filter((item) => item.built_in).length}?</h3>
          {templates.filter((item) => item.built_in).map((item) => <button className={selectedTemplate?.template_id === item.template_id ? "selected" : ""} key={item.template_id} onClick={() => selectTemplate(item)}>{item.name}</button>)}
          <h3>?????</h3>
          {templates.filter((item) => !item.built_in).map((item) => <button className={selectedTemplate?.template_id === item.template_id ? "selected" : ""} key={item.template_id} onClick={() => selectTemplate(item)}>{item.name} ? v{item.version}</button>)}
          <h2>?????</h2>
          {runs.map((item) => <button className={run?.run_id === item.run_id ? "selected" : ""} key={item.run_id} onClick={() => selectRun(item)}><span>{item.scenario_id}</span><small>r{item.revision} ? {item.status === "cleaned" ? "???" : item.frozen ? "???" : "??"}</small></button>)}
        </aside>

        <section className="console-editor">
          <div className="editor-toolbar">
            <button onClick={() => setEditorMode("form")} className={editorMode === "form" ? "active" : ""}>?????</button>
            <button onClick={() => setEditorMode("json")} className={editorMode === "json" ? "active" : ""}>JSON ???</button>
            <span>{locked ? "??????" : "?????"}</span>
          </div>
          {editorMode === "form" ? <div className="structured-form">
            <label>????<input disabled={locked} value={payload.scenario_id} onChange={(event) => syncPayload({ ...payload, scenario_id: event.target.value })} /></label>
            <label>??<select disabled={locked} value={payload.mode} onChange={(event) => syncPayload({ ...payload, mode: event.target.value as ScenarioPayload["mode"] })}><option value="owner_drive">????</option><option value="robotaxi">Robotaxi</option></select></label>
            <fieldset className="wide"><legend>????</legend>
              <label>?? km/h<input type="number" disabled={locked} value={payload.vehicle.speed_kph} onChange={(event) => syncPayload({ ...payload, vehicle: { ...payload.vehicle, speed_kph: Number(event.target.value) } })} /></label>
              <label>??<input disabled={locked} value={payload.vehicle.gear} onChange={(event) => syncPayload({ ...payload, vehicle: { ...payload.vehicle, gear: event.target.value } })} /></label>
              <label>?? %<input type="number" disabled={locked} value={payload.vehicle.battery_percent} onChange={(event) => syncPayload({ ...payload, vehicle: { ...payload.vehicle, battery_percent: Number(event.target.value) } })} /></label>
            </fieldset>
            {sectionNames.map(([key, label]) => <label className="wide json-section" key={String(key)}>{label}
              <textarea disabled={locked} value={sectionDrafts[String(key)] ?? pretty(payload[key])} onChange={(event) => setSectionDrafts({ ...sectionDrafts, [String(key)]: event.target.value })} />
              <button disabled={locked} type="button" onClick={() => applySection(key)}>???? JSON</button>
            </label>)}
          </div> : <div className="raw-editor">
            <textarea disabled={locked} value={jsonText} onChange={(event) => setJsonText(event.target.value)} spellCheck={false} />
            <button disabled={locked} onClick={applyJson}>?? JSON ???</button>
          </div>}
          <div className="console-actions">
            <button disabled={busy || locked || issues.length > 0} onClick={createRun}>????</button>
            <button disabled={busy || !run || locked || issues.length > 0} onClick={saveDraft}>????</button>
            <button disabled={busy || !run || locked} onClick={runPreflight}>Preflight</button>
            <button type="button" disabled={busy || locked} onClick={() => importInputRef.current?.click()}>???? JSON</button>
            <button type="button" disabled={busy || locked} onClick={exportEnvironment}>???? JSON</button>
            <button disabled={busy || !preview?.confirmation?.available} onClick={confirm}>??????</button>
            <button disabled={busy || !run} onClick={cleanup}>Cleanup</button>
            <button disabled={busy || !run} onClick={clone}>??????</button>
          </div>
          <input ref={importInputRef} type="file" accept="application/json,.json" hidden onChange={importEnvironment} />
          <div className="template-actions">
            <input value={templateName} onChange={(event) => setTemplateName(event.target.value)} aria-label="????" />
            <button disabled={busy || issues.length > 0} onClick={saveTemplate}>????????</button>
            <button disabled={busy || !selectedCustom} onClick={updateTemplate}>???????</button>
            <button disabled={busy || !selectedCustom} onClick={removeTemplate}>???????</button>
          </div>
        </section>

        <aside className="console-inspector">
          <h2>???????</h2>
          <dl><dt>run_id</dt><dd>{run?.run_id || "????"}</dd><dt>session_id</dt><dd>{run?.session_id || "-"}</dd><dt>trip_id</dt><dd>{run?.trip_id || "-"}</dd><dt>order_id</dt><dd>{run?.order_id || "-"}</dd><dt>revision</dt><dd>{run?.revision || "-"}</dd><dt>context version</dt><dd>{run?.context_version || "-"}</dd><dt>??</dt><dd>{run?.context_fingerprint?.slice(0, 16) || "-"}</dd></dl>
          <h3>????</h3>{issues.length ? <ul className="check-fail">{issues.map((item) => <li key={item}>{item}</li>)}</ul> : <p className="check-pass">????????</p>}
          <h3>Preflight</h3><strong className={`preflight ${preflight?.status || "PENDING"}`}>{preflight?.status || "PENDING"}</strong>
          {preflight && <><ul>{Object.entries(preflight.checks).map(([name, ok]) => <li key={name}>{ok ? "??" : "??"} ? {name}</li>)}</ul>{preflight.blockers.length > 0 && <p className="check-fail">{preflight.blockers.join("?")}</p>}</>}
          {error && <p className="console-error">{error}</p>}
        </aside>
      </section>

      <section className="console-results">
        <h2>??????</h2>
        {events.length > 0 && <article><h3>SSE ??</h3><ol>{events.map((item, index) => <li key={`${item}-${index}`}>{item}</li>)}</ol></article>}
        {preview ? <>
          <article><h3>Agent ??????????</h3><blockquote>{normalizeConsoleText(preview.candidate_reply)}</blockquote></article>
          <article><h3>???????</h3><ol>{preview.service_plan.map((item) => <li key={item.step}>{normalizeConsoleText(item.description)} ? {displayStatus(item.status)}</li>)}</ol></article>
          <article><h3>??????</h3><ol>{preview.tool_plan.map((item, index) => <li key={item.node_id || `${item.tool}-${index}`}><strong>{displayTool(item.tool)}</strong> ? {item.side_effect} ? {item.status}<p>{normalizeConsoleText(item.reason)}</p><small>???{item.dependencies.map((dependency) => displayTool(dependency)).join("?") || "?"}</small></li>)}</ol></article>
          <article><h3>??????</h3><ol>{preview.actual_tool_trace.map((item, index) => <li key={`${item.tool}-${index}`}><strong>{displayTool(item.tool)}</strong> ? {item.status} ? {item.latency_ms ?? 0}ms<p>{pretty(item.result)}</p><small>{item.state_changed ? "???????" : "?????"}</small></li>)}</ol></article>
          <article><h3>??????</h3><pre>{pretty(preview.safety_boundary)}</pre></article>
        </> : <p className="empty-result">?? Preflight ??????????????? Agent???? Safety ???</p>}
        {evaluation && <article><h3>??</h3><strong>{evaluation.overall} ? {evaluation.passed ? "??" : "???"}</strong><p>{evaluation.summary}</p></article>}
      </section>
    </main>
  );
}
