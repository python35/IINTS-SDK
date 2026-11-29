// Exercise real event handlers against an in-memory native bridge. No model,
// desktop dialogs or external services are invoked by this regression check.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL, fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const html = readFileSync(join(root, "frontend/index.html"), "utf8");
const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]));
function element(tag = "div") {
  return {
    tagName: tag, children: [], attributes: {}, dataset: {}, style: {}, listeners: {},
    value: "", textContent: "", checked: false, hidden: false, disabled: false,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    appendChild(child) { this.children.push(child); return child; },
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    setAttribute(key, value) { this.attributes[key] = String(value); },
    getAttribute(key) { return this.attributes[key]; },
    removeAttribute(key) { delete this.attributes[key]; },
    addEventListener(key, fn) { (this.listeners[key] ||= []).push(fn); },
    removeEventListener() {}, focus() { this.focused = true; }, scrollIntoView() {},
    scrollTo(options) { this.scrollTop = options.top; },
    querySelector: () => null, querySelectorAll: () => [],
    getBoundingClientRect: () => ({ width: 700, height: 260 }),
  };
}
const elements = new Map([...ids].map((id) => [id, element()]));
const get = (id) => { assert.ok(elements.has(id), `Missing element ${id}`); return elements.get(id); };
const navButtons = [...html.matchAll(/<button class="nav-item[^"]*" data-view="([^"]+)"/g)].map((match) => {
  const button = element("button");
  button.dataset.view = match[1];
  button.textContent = match[1];
  button.closest = (selector) => selector === "details.nav-toolbox"
    && ["foundation", "research", "eucys", "evidence"].includes(match[1]) ? get("nav-toolbox") : null;
  return button;
});
const viewPanels = [...html.matchAll(/data-view-panel="([^"]+)"/g)].map((match) => {
  const panel = element();
  panel.dataset.viewPanel = match[1];
  return panel;
});
const documentListeners = {};
globalThis.document = {
  getElementById: get, createElement: element, createElementNS: (_, tag) => element(tag),
  createTextNode: (text) => ({ textContent: text }),
  querySelector: () => null,
  querySelectorAll: (selector) => selector === "[data-view]" ? navButtons
    : selector === "[data-view-panel]" ? viewPanels : [],
  addEventListener(key, fn) { (documentListeners[key] ||= []).push(fn); },
  documentElement: element(), body: element(),
};
const calls = [];
const bundle = {
  status: "ready", workflow_title: "Meal experiment", preset_name: "quickstart_meal", seed: 42,
  output_dir: "/fixture/run", results_csv: "/fixture/run/results.csv", row_count: 3,
  report_pdf: "/fixture/run/report.pdf", steps: [{ key: "mdmp", title: "Data check", status: "ready" }],
  artifacts: [{ label: "PDF report", path: "/fixture/run/report.pdf" }],
  mdmp: { certificate_path: "/fixture/run/certificate.json", grade: "research", row_count: 3 },
  academic_bundle: { artifact_count: 5, readiness_status: "review", ro_crate_metadata: "/fixture/run/ro-crate-metadata.json" },
};
const preview = (csv) => ({ csv_path: csv, row_count: 3,
  rows: [["0", "100"], ["5", "125"], ["10", "110"]],
  columns: ["time_minutes", "glucose_actual_mgdl"], metrics: { "Mean glucose": "112 mg/dL" },
  bundle: csv === bundle.results_csv ? bundle : null,
});
let pendingPreview = null;
let pendingForecasting = null;
let forecastingStatus = { study_loaded: false, capabilities: { onnxruntime_available: false } };
async function invoke(command, args) {
  calls.push({ command, args });
  if (command === "desktop_status") return { sdk_version: "fixture", bridge_api_version: 4, features: ["automatic_run_bundle"] };
  if (command === "forecasting_workbench_status") {
    if (args?.studyDir === "/fixture/slow-study") return await new Promise(resolve => {pendingForecasting = resolve;});
    if (args?.studyDir === "/fixture/missing-study") throw new Error("Study unavailable");
    return forecastingStatus;
  }
  if (command === "run_history") return { history: [] };
  if (command === "list_workflows") return { workflows: [{ key: "booth-demo", title: "Meal", description: "A test", expected_output: "Report" }] };
  if (command === "start_workflow_job") return { job_id: "test-job" };
  if (command === "workflow_job_status") return { status: "completed", phase: "complete", result: { ...bundle, bundle } };
  if (command === "preview_results") {
    if (args.csv === "/fixture/missing.csv") throw new Error("CSV file does not exist: /fixture/missing.csv");
    if (args.csv === "/fixture/slow.csv") return await new Promise((resolve) => { pendingPreview = resolve; });
    return preview(args.csv);
  }
  if (command === "compartment_timeline") return { available: false, reason: "No fixture compartments" };
  return {};
}
globalThis.window = { __TAURI__: { core: { invoke } }, addEventListener() {},
  scrollTo() {}, setTimeout, matchMedia: () => ({ matches: false, addEventListener() {} }), location: {} };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.fetch = async () => ({ ok: false, status: 404 });
globalThis.requestAnimationFrame = () => 1;
Object.defineProperty(globalThis, "navigator", { value: { userAgent: "node", clipboard: { writeText: async () => {} } }, configurable: true });
await import(pathToFileURL(join(root, "frontend/main.js")));
async function fire(id, event = "click") {
  for (const fn of get(id).listeners[event] || []) await fn({ target: get(id) });
}
// Hidden advanced tools must remain reachable through the same navigation path
// used by quick jump / keyboard shortcuts, with a visible selected destination.
const advancedNav = navButtons.find((button) => button.dataset.view === "eucys");
get("workspace-content").scrollTop = 800;
assert.ok(advancedNav);
assert.equal(get("nav-toolbox").getAttribute("open"), undefined);
for (const fn of advancedNav.listeners.click) await fn();
assert.equal(get("nav-toolbox").getAttribute("open"), "");
assert.equal(advancedNav.getAttribute("aria-current"), "page");
assert.equal(get("view-title").focused, true);
assert.equal(get("workspace-content").scrollTop, 0, "Navigation resets the content pane, not the outer window");
assert.ok(viewPanels.filter((panel) => panel.dataset.viewPanel === "eucys").every((panel) => !panel.hidden));
assert.ok(viewPanels.filter((panel) => panel.dataset.viewPanel !== "eucys").every((panel) => panel.hidden));
get("nav-toolbox").removeAttribute("open");
let preventedShortcut = false;
for (const fn of documentListeners.keydown || []) {
  fn({ key: "ç", code: "Digit9", ctrlKey: true, altKey: false,
    preventDefault() { preventedShortcut = true; } });
}
assert.ok(preventedShortcut, "AZERTY workspace shortcut must suppress the browser shortcut");
assert.equal(get("nav-toolbox").getAttribute("open"), "");
assert.equal(advancedNav.getAttribute("aria-current"), "page");
await fire("refresh-btn");
await fire("run-btn");
assert.equal(get("ov-kpi-forecasting").textContent, "No study loaded");
assert.match(get("ov-kpi-forecasting-sub").textContent, /ONNX Runtime missing/);
const start = calls.find((item) => item.command === "start_workflow_job");
assert.equal(start.args.autoPrepare, true);
assert.equal(start.args.aiReview, false);
assert.equal(get("result-handover").hidden, false);
assert.equal(get("result-run-title").textContent, "Meal experiment");
assert.equal(get("open-certificate-btn").disabled, false);
assert.equal(get("academic-open-metadata-btn").disabled, false);
assert.ok(get("result-artifacts").children.some((item) => item.textContent === "PDF report"));
assert.ok(!calls.some((item) => ["certify_mdmp", "export_academic_bundle"].includes(item.command)), "Preparation was run twice");

// Editing the file clears the old experiment and invalidates pending responses.
get("csv-path").value = "/fixture/slow.csv";
await fire("csv-path", "input");
assert.equal(get("open-report-btn").disabled, true);
const slow = fire("preview-btn");
assert.equal(get("result-handover").hidden, true, "Loading cannot advertise the previous run as ready");
assert.equal(get("open-certificate-btn").disabled, true);
get("csv-path").value = "/fixture/new.csv";
await fire("csv-path", "input");
await fire("preview-btn");
pendingPreview(preview("/fixture/slow.csv"));
await slow;
assert.ok(get("result-run-meta").textContent.includes("/fixture/new.csv"));
assert.equal(get("open-certificate-btn").disabled, true);

// Reopening the earlier run restores its certificate/package without rerunning it.
get("csv-path").value = bundle.results_csv;
await fire("csv-path", "input");
await fire("preview-btn");
assert.equal(get("open-certificate-btn").disabled, false);
assert.equal(get("academic-open-metadata-btn").disabled, false);
// A history/native-picker load changes the value programmatically, without an
// input event. A failed replacement must not retain the old scientific result.
get("csv-path").value = "/fixture/missing.csv";
await fire("preview-btn");
assert.match(get("results-status").textContent, /does not exist/);
assert.equal(get("result-handover").hidden, true);
assert.equal(get("metrics").children.length, 0);
assert.equal(get("preview-table").children.length, 0);
assert.equal(get("open-certificate-btn").disabled, true);
assert.equal(get("academic-open-metadata-btn").disabled, true);
assert.equal(get("result-source-controls").open, true, "Failure recovery controls must be visible");

// Empty is not seed zero: never silently change the reproducibility inputs.
get("seed").value = "";
await fire("seed", "input");
assert.equal(get("run-btn").disabled, true);
const callsBeforeInvalidSeed = calls.filter(c=>c.command === "start_workflow_job").length;
await fire("run-btn");
assert.equal(calls.filter(c=>c.command === "start_workflow_job").length, callsBeforeInvalidSeed);
get("seed").value = "0";
await fire("seed", "input");
assert.equal(get("run-btn").disabled, false, "Explicit seed zero remains valid");
get("settings-seed").value = "";
await fire("settings-save-btn");
assert.match(get("settings-status").textContent, /Seed must be an integer/);
forecastingStatus = { study_loaded: true, registry_entries: [{}], dataset_id: "fixture", capabilities: { onnxruntime_available: true } };
await fire("update-refresh-btn");
assert.equal(get("ov-kpi-forecasting").textContent, "1 registered model");
assert.match(get("ov-kpi-forecasting-sub").textContent, /ONNX Runtime available/);
// Importing another remote study must not retain the old metrics, model bundle
// or a late response from a previous study request.
forecastingStatus = {study_loaded: true, is_synthetic: true, registry_entries: [],
  summary_table: [{model_id: "old-model", mae: 5}], edge_bundles: ["/fixture/old.iints_edge.json"]};
get("forecasting-study-dir").value = "/fixture/old-study";
await fire("forecasting-load-study-btn");
assert.equal(get("fc-metric-best-model").textContent, "5.00 mg/dL");
assert.equal(get("forecasting-edge-bundle").value, "/fixture/old.iints_edge.json");
get("forecasting-study-dir").value = "/fixture/slow-study";
const slowStudy = fire("forecasting-load-study-btn");
assert.equal(get("fc-metric-best-model").textContent, "Not loaded");
assert.equal(get("forecasting-edge-bundle").value, "");
get("forecasting-study-dir").value = "/fixture/missing-study";
await fire("forecasting-load-study-btn");
pendingForecasting(forecastingStatus);
await slowStudy;
assert.equal(get("fc-metric-best-model").textContent, "Not loaded");
assert.match(get("forecasting-status").textContent, /Study unavailable/);
console.log("IINTS run preparation, result handover and stale-response checks passed");
