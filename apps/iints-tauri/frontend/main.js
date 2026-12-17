import {
  clarkeErrorGrid,
  coefficientOfVariation,
  drawSyntheticBanner,
  glycemicBands,
  seededRandom,
} from "./science.js";
import {
  HYPO_VASCULAR_COLOR,
  LIVER_CARD_CAPTION,
  ORGAN_LAYOUT,
  nearestRecordedTime,
  resolvePhysiologyBindings,
  lookupEquation,
  resolveHypoState,
} from "./digital-twin-data.js";
import { createRemoteCompute } from "./remote-compute.js";

let remoteComputeController = null;

const tauriCore = window.__TAURI__?.core;
const invoke = tauriCore?.invoke;
const nativeOpenDialog = window.__TAURI__?.dialog?.open;
const nativeUpdater = window.__TAURI__?.updater;
const nativeProcess = window.__TAURI__?.process;
const isNativeDesktop = typeof invoke === "function";
const COPYABLE_CONTEXT_SELECTOR = [
  "input",
  "textarea",
  "pre",
  "code",
  "table",
  ".metric strong",
  ".status-box",
  ".ai-answer",
  ".medgemma-narrative-card",
  "[data-copyable]"
].join(", ");

let selectedWorkflow = null;
let workflows = [];
let lastPreview = null;
let lastRun = null;
let lastRunBundle = null;
let recentRuns = [];
let historyRequestId = 0;
let previewRequestId = 0;
let previewBusy = false;
let lastMdmp = null;
let lastAcademicBundle = null;
let lastScientificPortfolio = null;
let molecules = [];
let evidenceConnectors = [];
let updateInfo = null;
let lastGenomics = null;
let lastTissue = null;
let lastMechanistic = null;
let lastCopasi = null;
let lastCellml = null;
let lastFmi = null;
let lastBinding = null;
let appInfo = null;
let runBusy = false;
let activeWorkflowJob = null;
let researchBusy = false;
let aiBusy = false;
let medgemmaBusy = false;
let lastMedgemmaPayload = null;
let engineCompatible = false;
let supportsAutoPreparation = false;
let moleculeReturnFocus = null;
const REQUIRED_BRIDGE_API_VERSION = 4;
const ESSENTIAL_RESULT_COLUMNS = new Set([
  "time_minutes",
  "timestamp",
  "glucose_actual_mgdl",
  "glucose_to_algo_mgdl",
  "glucose_trend_mgdl_min",
  "predicted_glucose_30min",
  "delivered_insulin_units",
  "carb_intake_grams",
  "patient_iob_units",
  "patient_cob_grams",
  "sensor_status",
  "pump_status",
  "predictor_used",
  "predictor_uncertainty_std_mgdl",
  "safety_level",
  "safety_triggered",
  "safety_reason"
]);
const moleculeViewer = {
  molecule: null,
  rotationX: -0.35,
  rotationY: 0.55,
  zoom: 1,
  dragging: false,
  pointerX: 0,
  pointerY: 0,
  autoRotate: false,
  animationFrame: null
};

const SETTINGS_STORAGE_KEY = "iints-af.workbench.settings.v1";
const DEFAULT_SETTINGS = Object.freeze({
  outputDir: "~/IINTS-Tauri-Runs",
  seed: 42,
  aiModel: "ministral-3:8b",
  aiHost: "http://127.0.0.1:11434",
  autoDiagnostics: true,
  autoPrepare: true,
  autoAi: false
});
let workbenchSettings = { ...DEFAULT_SETTINGS };

const $ = (id) => document.getElementById(id);

const VIEW_METADATA = {
  compute: {
    eyebrow: "Remote compute",
    title: "Remote Jetson",
    description: "Connect to your registered worker, submit experiments, and import verified results."
  },
  overview: {
    eyebrow: "Workspace",
    title: "Research workspace",
    description: "Start an experiment or continue reviewing your latest results."
  },
  settings: {
    eyebrow: "Application",
    title: "Settings",
    description: "Configure local defaults, maintain the SDK and desktop app, and open documentation."
  },
  run: {
    eyebrow: "Experiment",
    title: "New experiment",
    description: "Choose a protocol, check the settings, then run your simulation."
  },
  results: {
    eyebrow: "Analysis",
    title: "Results & insights",
    description: "Explore the glucose response, inspect the patient model, and review your evidence."
  },
  reproducibility: {
    eyebrow: "Research record",
    title: "Reproducibility package",
    description: "Create reviewable metadata, checksums, evidence references, and a conservative audit trail."
  },
  ai: {
    eyebrow: "Local assistant",
    title: "AI-supported interpretation",
    description: "Use a local Ollama model to summarize outputs; deterministic SDK results remain authoritative."
  },
  forecasting: {
    eyebrow: "Forecasting & Edge",
    title: "Forecasting lab",
    description: "Compare glucose prediction models, test sensor faults, and evaluate edge deployment."
  },
  research: {
    eyebrow: "Methods",
    title: "Cross-scale research labs",
    description: "Inspect biological, mechanistic, and physical evidence without silently changing patient parameters."
  },
  foundation: {
    eyebrow: "Representation research",
    title: "CGM representation laboratory",
    description: "Train and inspect the independent GlucoFM reproduction, then compare traceable evaluation artifacts produced under one shared benchmark contract."
  },
  eucys: {
    eyebrow: "Publication dossier",
    title: "Scientific evidence dossier",
    description: "Assemble traceable local figures and a manifest; missing inputs remain explicitly ungenerated."
  },
  evidence: {
    eyebrow: "Provenance",
    title: "Evidence connectors",
    description: "Review official scientific resources, integration boundaries, and locally generated evidence artifacts."
  }
};

const loadedViews = new Set(["overview"]);

async function loadViewData(view) {
  if (loadedViews.has(view)) return;
  if (!engineCompatible && view !== "settings") return;
  loadedViews.add(view);
  if (view === "run") {
    await Promise.allSettled([loadWorkflows(), loadHistory()]);
  } else if (view === "compute") {
    await remoteComputeController.load();
  } else if (view === "ai") {
    await listAiModels();
  } else if (view === "forecasting") {
    await loadForecastingWorkbench();
  } else if (view === "foundation") {
    renderFoundationChart(activeChartTab);
  } else if (view === "research") {
    await Promise.allSettled([loadMolecules(), loadMechanisticStatus(), loadCrossScaleStatus()]);
  } else if (view === "evidence") {
    await loadEvidenceConnectors();
  } else if (view === "settings") {
    await Promise.allSettled([loadUpdateInfo(), loadAppInfo()]);
  }
}

function setActiveView(view, focusHeading = true) {
  const metadata = VIEW_METADATA[view];
  if (!metadata) return;

  const effectiveView = view;
  remoteComputeController?.setVisible(view === "compute");
  document.querySelectorAll("[data-view-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.viewPanel !== effectiveView;
  });
  // The illustrated diagram's playback interval and conduit-flow animation
  // frame both keep running even while their panel is set `hidden` (not
  // unmounted); stop them when the user navigates away, the same way
  // closeMoleculeViewer() cancels its own animation frame rather than
  // leaving it spinning in the background.
  if (effectiveView !== "results") {
    stopDigitalTwinPlayback();
  }
  document.querySelectorAll("[data-view]").forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("is-active", active);
    if (active) {
      button.setAttribute("aria-current", "page");
      // Keyboard shortcuts and quick jump can select a tool inside the closed group.
      button.closest?.("details.nav-toolbox")?.setAttribute("open", "");
    } else {
      button.removeAttribute("aria-current");
    }
  });

  setText("view-eyebrow", metadata.eyebrow);
  setText("view-title", metadata.title);
  setText("view-description", metadata.description);
  document.title = `${metadata.title} | IINTS-AF`;
  if (focusHeading) {
    $("workspace-content").scrollTo?.({ top: 0, behavior: "auto" });
    $("view-title").setAttribute("tabindex", "-1");
    $("view-title").focus({ preventScroll: true });
  }
  void loadViewData(view);
}

function initializeNavigation() {
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.setAttribute("title", button.textContent.trim().replace(/\s+/g, " "));
    button.addEventListener("click", () => setActiveView(button.dataset.view));
  });
  setActiveView("overview", false);
}

function initializeNativeInteractionPolicy() {
  document.documentElement.classList.toggle("native-desktop", isNativeDesktop);
  if (!isNativeDesktop) return;

  document.addEventListener("contextmenu", (event) => {
    const target = event.target;
    if (target instanceof Element && target.closest(COPYABLE_CONTEXT_SELECTOR)) return;
    event.preventDefault();
  });

  document.addEventListener("dragstart", (event) => {
    const target = event.target;
    if (target instanceof HTMLImageElement || target instanceof HTMLButtonElement) {
      event.preventDefault();
    }
  });
}

function setText(id, value) {
  $(id).textContent = value;
}

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

function errorMessage(error) {
  return String(error).replace(/^Error:\s*/i, "").trim();
}

function readStoredSettings() {
  try {
    const stored = JSON.parse(localStorage.getItem(SETTINGS_STORAGE_KEY) || "{}");
    return {
      outputDir: typeof stored.outputDir === "string" && stored.outputDir.trim()
        ? stored.outputDir.trim()
        : DEFAULT_SETTINGS.outputDir,
      seed: Number.isInteger(stored.seed) && stored.seed >= 0 && stored.seed <= 2147483647
        ? stored.seed
        : DEFAULT_SETTINGS.seed,
      aiModel: typeof stored.aiModel === "string" && stored.aiModel.trim()
        ? stored.aiModel.trim()
        : DEFAULT_SETTINGS.aiModel,
      aiHost: isAllowedLocalAiHost(stored.aiHost) ? stored.aiHost : DEFAULT_SETTINGS.aiHost,
      autoPrepare: typeof stored.autoPrepare === "boolean" ? stored.autoPrepare : DEFAULT_SETTINGS.autoPrepare,
      autoAi: typeof stored.autoAi === "boolean" ? stored.autoAi : DEFAULT_SETTINGS.autoAi,
      autoDiagnostics: typeof stored.autoDiagnostics === "boolean"
        ? stored.autoDiagnostics
        : DEFAULT_SETTINGS.autoDiagnostics
    };
  } catch (_error) {
    return { ...DEFAULT_SETTINGS };
  }
}

function isAllowedLocalAiHost(value) {
  if (typeof value !== "string" || !value.trim()) return false;
  try {
    const url = new URL(value.trim());
    const localHosts = new Set(["127.0.0.1", "localhost", "[::1]"]);
    return ["http:", "https:"].includes(url.protocol)
      && localHosts.has(url.hostname)
      && !url.username
      && !url.password
      && (url.pathname === "" || url.pathname === "/")
      && !url.search
      && !url.hash;
  } catch (_error) {
    return false;
  }
}

function applyWorkbenchSettings(settings) {
  workbenchSettings = { ...settings };
  $("output-dir").value = settings.outputDir;
  $("seed").value = String(settings.seed);
  $("ai-model").value = settings.aiModel;
  $("ai-host").value = settings.aiHost;
  $("settings-output-dir").value = settings.outputDir;
  $("settings-seed").value = String(settings.seed);
  $("settings-ai-model").value = settings.aiModel;
  $("settings-ai-host").value = settings.aiHost;
  $("settings-auto-diagnostics").checked = settings.autoDiagnostics;
  $("settings-auto-prepare").checked = settings.autoPrepare;
  $("settings-auto-ai").checked = settings.autoAi;
  $("run-auto-prepare").checked = settings.autoPrepare;
  $("run-auto-ai").checked = settings.autoAi;
  setText("footer-workspace-path", settings.outputDir);
}

function seedInputValue(id) {
  const raw = String($(id).value ?? "").trim();
  return raw ? Number(raw) : Number.NaN;
}

function collectSettingsForm() {
  const outputDir = $("settings-output-dir").value.trim();
  const seed = seedInputValue("settings-seed");
  const aiModel = $("settings-ai-model").value.trim();
  const aiHost = $("settings-ai-host").value.trim();
  if (!outputDir) throw new Error("Default output folder is required.");
  if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
    throw new Error("Seed must be an integer between 0 and 2147483647.");
  }
  if (!aiModel) throw new Error("Default Ollama model is required.");
  if (!isAllowedLocalAiHost(aiHost)) {
    throw new Error("Ollama host must be a local http(s) URL using localhost, 127.0.0.1, or ::1.");
  }
  return {
    outputDir,
    seed,
    aiModel,
    aiHost,
    autoDiagnostics: $("settings-auto-diagnostics").checked,
    autoPrepare: $("settings-auto-prepare").checked,
    autoAi: $("settings-auto-ai").checked
  };
}

function saveWorkbenchSettings() {
  try {
    const settings = collectSettingsForm();
    const outputChanged = settings.outputDir !== workbenchSettings.outputDir;
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    applyWorkbenchSettings(settings);
    if (outputChanged) void loadHistory();
    refreshActionAvailability();
    setText("settings-status", "Settings saved locally and applied to this workbench session.");
  } catch (error) {
    setText("settings-status", errorMessage(error));
  }
}

function resetWorkbenchSettings() {
  try {
    localStorage.removeItem(SETTINGS_STORAGE_KEY);
  } catch (_error) {
    // The defaults still apply when browser storage is unavailable.
  }
  applyWorkbenchSettings({ ...DEFAULT_SETTINGS });
  lastRun = null;
  refreshActionAvailability();
  setText("settings-status", "Default settings restored and applied.");
}

function initializeSettings() {
  const settings = readStoredSettings();
  applyWorkbenchSettings(settings);
  return settings;
}

async function call(command, args = {}) {
  if (!invoke) {
    throw new Error("The native desktop bridge is unavailable. Open the installed IINTS-AF app instead of this browser preview.");
  }
  return await invoke(command, args);
}

function dialogDefaultPath(value) {
  const candidate = String(value || "").trim();
  if (/^(?:\/|[A-Za-z]:[\\/]|\\\\)/.test(candidate)) return candidate;
  return undefined;
}

async function chooseLocalPath({
  inputId,
  buttonId,
  statusId,
  title,
  directory = false,
  filters = [],
  selectedLabel
}) {
  if (typeof nativeOpenDialog !== "function") {
    setText(
      statusId,
      "The native file chooser is unavailable in this preview. Open the installed desktop application."
    );
    return;
  }

  const input = $(inputId);
  const button = $(buttonId);
  button.disabled = true;
  try {
    const options = {
      title,
      directory,
      multiple: false
    };
    const defaultPath = dialogDefaultPath(input.value);
    if (defaultPath) options.defaultPath = defaultPath;
    if (!directory && filters.length) options.filters = filters;

    const selected = await nativeOpenDialog(options);
    const path = Array.isArray(selected) ? selected[0] : selected;
    if (typeof path !== "string" || !path.trim()) return;
    const allowedExtensions = filters
      .flatMap((filter) => filter.extensions || [])
      .map((extension) => String(extension).toLowerCase());
    const selectedExtension = path.includes(".") ? path.split(".").pop().toLowerCase() : "";
    if (!directory && allowedExtensions.length && !allowedExtensions.includes(selectedExtension)) {
      input.setAttribute("aria-invalid", "true");
      setText(
        statusId,
        `Unsupported file type. Choose one of: ${allowedExtensions.map((extension) => `.${extension}`).join(", ")}.`
      );
      return;
    }

    input.value = path;
    input.title = path;
    input.setAttribute("aria-invalid", "false");
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    setText(statusId, `${selectedLabel}:\n${path}`);
    return path;
  } catch (error) {
    setText(statusId, `Could not open the native selector.\n${errorMessage(error)}`);
  } finally {
    refreshActionAvailability();
  }
}

async function chooseSettingsOutputFolder() {
  await chooseLocalPath({
    inputId: "settings-output-dir",
    buttonId: "settings-output-browse-btn",
    statusId: "settings-status",
    title: "Choose the default IINTS-AF output folder",
    directory: true,
    selectedLabel: "Default output folder selected"
  });
}

async function chooseRunOutputFolder() {
  await chooseLocalPath({
    inputId: "output-dir",
    buttonId: "output-browse-btn",
    statusId: "run-status",
    title: "Choose an IINTS-AF output folder",
    directory: true,
    selectedLabel: "Run output folder selected"
  });
}

async function chooseResultsCsv() {
  const chosen = await chooseLocalPath({
    inputId: "csv-path",
    buttonId: "csv-browse-btn",
    statusId: "results-status",
    title: "Choose an IINTS-AF results CSV",
    filters: [{ name: "CSV results", extensions: ["csv"] }],
    selectedLabel: "Results CSV selected"
  });
  if (chosen) await previewCsv({ deferCompartment: true });
}

async function chooseAcademicRunFolder() {
  await chooseLocalPath({
    inputId: "academic-run-dir",
    buttonId: "academic-run-browse-btn",
    statusId: "academic-status",
    title: "Choose a completed IINTS-AF run folder",
    directory: true,
    selectedLabel: "Completed run folder selected"
  });
}

async function chooseResearchModel(inputId, buttonId, statusId, title, name, extensions) {
  await chooseLocalPath({
    inputId,
    buttonId,
    statusId,
    title,
    filters: [{ name, extensions }],
    selectedLabel: `${name} selected`
  });
}

function workflowCard(workflow) {
  const card = document.createElement("article");
  card.className = "workflow-card";
  card.tabIndex = 0;
  card.setAttribute("role", "button");
  card.setAttribute("aria-pressed", "false");
  card.dataset.key = workflow.key;
  card.innerHTML = `
    <h3>${escapeHtml(workflow.title)}</h3>
    <p class="workflow-meta">${escapeHtml(workflow.audience)} · ${escapeHtml(workflow.preset_name)}</p>
    <p>${escapeHtml(workflow.description)}</p>
  `;
  card.addEventListener("click", () => selectWorkflow(workflow.key));
  card.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectWorkflow(workflow.key);
    }
  });
  return card;
}

function renderWorkflows() {
  const list = $("workflow-list");
  list.replaceChildren();
  for (const workflow of workflows) {
    list.appendChild(workflowCard(workflow));
  }
  if (!selectedWorkflow && workflows.length) {
    selectWorkflow(workflows[0].key);
  } else {
    markSelectedWorkflow();
  }
}

function markSelectedWorkflow() {
  document.querySelectorAll(".workflow-card").forEach((card) => {
    const selected = card.dataset.key === selectedWorkflow;
    card.classList.toggle("selected", selected);
    card.setAttribute("aria-pressed", selected ? "true" : "false");
  });
}

function selectWorkflow(key) {
  if (runBusy) return;
  selectedWorkflow = key;
  const workflow = workflows.find((item) => item.key === key);
  setText("selected-protocol-summary", workflow ? `${workflow.title} · ${workflow.expected_output}` : "Select a protocol.");
  markSelectedWorkflow();
  refreshActionAvailability();
}

async function loadStatus() {
  try {
    const status = await call("desktop_status");
    const bridgeApiVersion = Number(status.bridge_api_version || 0);
    engineCompatible = bridgeApiVersion >= REQUIRED_BRIDGE_API_VERSION;
    supportsAutoPreparation = Array.isArray(status.features) && status.features.includes("automatic_run_bundle");
    setText("run-preparation-help", supportsAutoPreparation
      ? "Metrics, plots, full CSV check and reproducibility metadata are prepared in a new folder for each run."
      : "This engine can run simulations. Update the Python SDK in Settings to enable automatic preparation and saved run handovers.");
    $("sdk-status").textContent = engineCompatible
      ? `SDK ${status.sdk_version}${status.python_version ? ` · Python ${status.python_version}` : ""}`
      : `SDK ${status.sdk_version} needs a compatibility update`;
    $("sdk-status").title = status.python_executable || "";
    $("sdk-status-dot").className = engineCompatible ? "status-dot ok" : "status-dot warn";
    $("install-engine-btn").hidden = engineCompatible;
    setText("engine-readiness", engineCompatible ? "Ready to run. Optional tools are listed below." : "Update the Python engine in Settings.");
    setText("settings-sdk-version", status.sdk_version || "Unknown");
    setText("settings-python-path", status.python_executable || "Python path unavailable");
    setText("ov-kpi-engine", engineCompatible ? `SDK ${status.sdk_version}` : "Update needed");
    setText("ov-kpi-engine-sub", `Python ${status.python_version || "3.x"} · Bridge API v${bridgeApiVersion}`);
    setText("footer-engine-pill", engineCompatible ? `Engine ready · SDK ${status.sdk_version}` : "Engine update needed");
    setText(
      "run-status",
      engineCompatible
        ? "Python SDK bridge ready.\nSelect a workflow and run it."
        : [
            "Python SDK update required before protocols can run.",
            `Installed bridge API: ${bridgeApiVersion || "legacy"}; required: ${REQUIRED_BRIDGE_API_VERSION}.`,
            "Open Settings and choose Install or update Python SDK, then refresh versions."
          ].join("\n")
    );
    refreshActionAvailability();
    if (engineCompatible) {
      void loadHistory();
      void refreshOverviewCounters();
      const activeView = document.querySelector("[data-view][aria-current='page']")?.dataset.view;
      if (activeView) void loadViewData(activeView);
    }
  } catch (error) {
    engineCompatible = false;
    $("sdk-status").textContent = "Python bridge unavailable";
    $("sdk-status-dot").className = "status-dot error";
    $("install-engine-btn").hidden = false;
    setText("engine-readiness", "Engine unavailable. Open Settings to repair it, then refresh versions.");
    setText("workspace-summary", "Your runs stay on disk. Connect the Python engine to load this workspace.");
    setText("settings-sdk-version", "Unavailable");
    setText("settings-python-path", errorMessage(error));
    setText("ov-kpi-engine", "Offline");
    setText("ov-kpi-engine-sub", "Configure Python engine in Settings");
    setText("footer-engine-pill", "Engine offline");
    setText("run-status", errorMessage(error));
    refreshActionAvailability();
  }
}

async function runDiagnostics() {
  const grid = $("diagnostics-grid");
  grid.replaceChildren(diagnosticRow("Diagnostics", "Running...", "info"));
  try {
    const payload = await call("desktop_diagnostics");
    renderDiagnostics(payload);
  } catch (error) {
    grid.replaceChildren(diagnosticRow("Diagnostics", errorMessage(error), "bad"));
  }
}

function humanVersionStatus(status) {
  const labels = {
    current: "up to date",
    update_available: "update available",
    ahead: "newer than published release",
    development: "development checkout",
    unknown: "not verified"
  };
  return labels[status] || String(status || "not verified").replaceAll("_", " ");
}

async function loadUpdateInfo(refresh = false) {
  setText("update-status", "Checking SDK/app update information...");
  try {
    updateInfo = await call("desktop_update_info", { refresh });
    setText("settings-sdk-version", updateInfo.current_version || "Unknown");
    setText(
      "settings-sdk-latest",
      `Latest stable: ${updateInfo.latest_version || "not verified"} · ${humanVersionStatus(updateInfo.sdk_status)}`
    );
    setText(
      "settings-app-latest",
      `Latest beta: ${updateInfo.app_latest_version || "not verified"} · ${humanVersionStatus(updateInfo.app_status)}`
    );
    $("update-terminal-btn").textContent = updateInfo.sdk_update_available === true
      ? "Update Python SDK"
      : updateInfo.sdk_update_available === false
        ? "Repair or reinstall Python SDK"
        : "Check or update Python SDK";
    $("update-download-btn").textContent = updateInfo.app_update_available === true
      ? "Download app update"
      : "Open app downloads";
    setText("settings-python-path", updateInfo.python_executable || "Python path unavailable");
    const sdkWarning = updateInfo.sdk_check_error
      ? `SDK check warning: ${updateInfo.sdk_check_error}`
      : "";
    const appWarning = updateInfo.app_check_error
      ? `App check warning: ${updateInfo.app_check_error}`
      : "";
    const metadataWarning = updateInfo.version_metadata_matches_code === false
      ? `Environment warning: package metadata reports ${updateInfo.current_version}, but active code reports ${updateInfo.active_code_version}. Repair the Python SDK environment.`
      : "";
    const warnings = [sdkWarning, appWarning, metadataWarning].filter(Boolean);
    setText(
      "update-status",
      [
        `Installed SDK: ${updateInfo.current_version || "unknown"}`,
        `Active SDK code: ${updateInfo.active_code_version || "unknown"}`,
        `Latest stable SDK: ${updateInfo.latest_version || "not verified"}`,
        `SDK status: ${humanVersionStatus(updateInfo.sdk_status)} (${updateInfo.sdk_check_source || "unknown source"})`,
        `Installed app: ${updateInfo.app_current_version || appInfo?.app_version || "unknown"}`,
        `Latest app beta: ${updateInfo.app_latest_version || "not verified"}`,
        `App status: ${humanVersionStatus(updateInfo.app_status)} (${updateInfo.app_check_source || "unknown source"})`,
        `Python: ${updateInfo.python_executable || "unknown"}`,
        `Package: ${updateInfo.package_spec}`,
        ...(warnings.length ? ["", ...warnings] : []),
        "",
        "SDK update command:",
        updateInfo.pip_command,
        "",
        "Use Open app downloads for .exe/.dmg/Linux bundles."
      ].join("\n")
    );
  } catch (error) {
    setText("settings-sdk-latest", "Latest release could not be checked");
    setText("settings-app-latest", "Latest release could not be checked");
    setText(
      "update-status",
      `${errorMessage(error)}\n\nUse 'Install or update Python SDK' to create or repair the private app engine.`
    );
  }
}

let pendingAppUpdate = null;

async function checkForAppUpdate() {
  if (!nativeUpdater) {
    setText(
      "update-status",
      "In-app updates are only available in the installed desktop app; use Download manually below."
    );
    return;
  }
  $("app-update-check-btn").disabled = true;
  $("app-update-install-btn").hidden = true;
  pendingAppUpdate = null;
  setText("update-status", "Checking for a signed app update...");
  try {
    const update = await nativeUpdater.check();
    if (!update) {
      setText(
        "update-status",
        `You are running the latest signed build (${appInfo?.app_version || "current version"}).`
      );
      return;
    }
    pendingAppUpdate = update;
    $("app-update-install-btn").hidden = false;
    setText(
      "update-status",
      [
        `Update available: ${update.currentVersion} → ${update.version}`,
        update.date ? `Published: ${update.date}` : "",
        update.body || ""
      ].filter(Boolean).join("\n")
    );
  } catch (error) {
    setText("update-status", `Update check failed: ${errorMessage(error)}\n\nUse Download manually below instead.`);
  } finally {
    $("app-update-check-btn").disabled = false;
  }
}

async function installAppUpdate() {
  if (!nativeUpdater || !nativeProcess) return;
  if (!pendingAppUpdate) {
    await checkForAppUpdate();
    if (!pendingAppUpdate) return;
  }
  const update = pendingAppUpdate;
  $("app-update-install-btn").disabled = true;
  $("app-update-progress-panel").hidden = false;
  $("app-update-progress").value = 0;
  setText("app-update-progress-value", "0%");
  setText("app-update-progress-label", "Starting download...");
  let contentLength = 0;
  let downloadedBytes = 0;
  try {
    await update.downloadAndInstall((event) => {
      if (event.event === "Started") {
        contentLength = event.data.contentLength || 0;
        setText("app-update-progress-label", "Downloading update...");
      } else if (event.event === "Progress") {
        downloadedBytes += event.data.chunkLength || 0;
        const percent = contentLength > 0
          ? Math.min(100, Math.round((downloadedBytes / contentLength) * 100))
          : 0;
        $("app-update-progress").value = percent;
        setText("app-update-progress-value", `${percent}%`);
      } else if (event.event === "Finished") {
        $("app-update-progress").value = 100;
        setText("app-update-progress-value", "100%");
        setText("app-update-progress-label", "Installing...");
      }
    });
    pendingAppUpdate = null;
    setText("update-status", "Update installed. Restarting the app...");
    await nativeProcess.relaunch();
  } catch (error) {
    const message = errorMessage(error);
    // The Rust side already points $TMPDIR at a folder next to the running
    // app bundle so this can't happen for a normal install; it still can if
    // that folder couldn't be created (e.g. a read-only volume) or the app
    // itself was moved mid-run. Cross-device is the one failure mode with a
    // clear, actionable fix, so it gets its own message.
    const guidance = /cross-device/i.test(message)
      ? "\n\nThis usually means the app is running from a location the update process can't write next to (e.g. a read-only or restricted volume). Move the app to a writable folder such as Applications and try again, or use Download manually below."
      : "\n\nUse Download manually below instead.";
    setText("update-status", `Update install failed: ${message}${guidance}`);
  } finally {
    $("app-update-progress-panel").hidden = true;
    $("app-update-install-btn").disabled = false;
  }
}

async function loadAppInfo() {
  try {
    appInfo = await call("desktop_app_info");
    setText("settings-app-version", appInfo.app_version || "Unknown");
    setText(
      "settings-app-platform",
      `${appInfo.platform || "native"} · ${appInfo.architecture || "unknown architecture"}`
    );
  } catch (error) {
    setText("settings-app-version", "Unavailable");
    setText("settings-app-platform", errorMessage(error));
  }
}

async function refreshSoftwareVersions() {
  setText("update-status", "Refreshing app and Python-engine compatibility...");
  // Python imports can touch large research environments. Run bridge checks
  // sequentially so removable disks and first-start caches cannot deadlock startup.
  await loadAppInfo();
  await loadStatus();
  await loadUpdateInfo(true);
  await runDiagnostics();
}

async function openAppDownloads() {
  const url = updateInfo?.app_download_url || appInfo?.release_url || "https://github.com/python35/IINTS-SDK/releases/tag/tauri-beta-latest";
  await openExternalUrl(url, "update-status");
}

async function openUpdateDocs() {
  const url = updateInfo?.update_docs_url || "https://python35.github.io/IINTS-SDK/APP_INSTALL/";
  await openExternalUrl(url, "update-status");
}

async function openUserGuide() {
  await openExternalUrl(
    "https://python35.github.io/IINTS-SDK/RESEARCH_WORKBENCH_GUIDE/",
    "sdk-status"
  );
}

async function openInstallGuide() {
  await openExternalUrl("https://python35.github.io/IINTS-SDK/APP_INSTALL/", "settings-status");
}

async function openDocsHome() {
  await openExternalUrl("https://python35.github.io/IINTS-SDK/", "settings-status");
}

async function openProjectWebsite() {
  await openExternalUrl("https://iints.org/", "settings-status");
}

async function copyUpdateCommand() {
  if (!updateInfo) {
    await loadUpdateInfo();
  }
  const command = updateInfo?.pip_command;
  if (!command) {
    setText("update-status", "No SDK update command available yet.");
    return;
  }
  try {
    await navigator.clipboard.writeText(command);
    setText("update-status", `Copied SDK update command:\n${command}`);
  } catch (_error) {
    setText("update-status", `Copy failed. Select and copy manually:\n${command}`);
  }
}

async function openSdkUpdateTerminal() {
  setText("update-status", "Opening a terminal to install or update the private Python SDK engine...");
  try {
    await call("open_sdk_update_terminal");
    setText(
      "update-status",
      [
        "Python engine maintenance terminal launched.",
        "If no engine exists, the app creates ~/.iints-af/python-engine and installs the SDK there.",
        "If an engine already exists, the fixed Rust-owned command updates it.",
        "When the terminal reports completion, choose Refresh versions. Restarting the app is not normally required.",
        "",
        updateInfo?.pip_command || "The installed SDK version will appear after maintenance completes."
      ].join("\n")
    );
  } catch (error) {
    setText("update-status", errorMessage(error));
  }
}

async function loadMolecules() {
  const list = $("molecule-list");
  list.replaceChildren(statusPill("loading", "Loading molecule assets..."));
  try {
    const payload = await call("list_molecule_assets", {
      outputDir: $("output-dir").value.trim()
    });
    molecules = payload.molecules || [];
    renderMolecules(molecules);
    setText(
      "biology-status",
      `Loaded ${molecules.length} bundled structures. Select View 3D for local inspection or generate a PAE artifact from AlphaFold evidence.`
    );
  } catch (error) {
    list.replaceChildren(statusPill("bad", errorMessage(error)));
    setText("biology-status", errorMessage(error));
  }
}

async function loadEvidenceConnectors() {
  const list = $("evidence-list");
  list.replaceChildren(statusPill("loading", "Loading official evidence connectors..."));
  setText("evidence-status", "Loading evidence connector metadata from the Python SDK bridge...");
  try {
    const payload = await call("list_evidence_connectors");
    evidenceConnectors = payload.connectors || [];
    renderEvidenceConnectors(evidenceConnectors);
    const integrated = evidenceConnectors.filter((item) => item.integration_level === "integrated").length;
    const partial = evidenceConnectors.filter((item) => item.integration_level === "partial").length;
    setText(
      "evidence-status",
      `Loaded ${evidenceConnectors.length} curated resources: ${integrated} integrated and ${partial} partially integrated. Portal-only and planned resources are labelled explicitly; remote pages open in your browser.`
    );
  } catch (error) {
    list.replaceChildren(statusPill("bad", errorMessage(error)));
    setText("evidence-status", errorMessage(error));
  }
}

function renderEvidenceConnectors(items) {
  const list = $("evidence-list");
  list.replaceChildren();
  const query = $("evidence-search").value.trim().toLowerCase();
  const level = $("evidence-level").value;
  const visibleItems = items.filter((connector) => {
    if (level !== "all" && connector.integration_level !== level) return false;
    if (!query) return true;
    return [
      connector.title,
      connector.key,
      connector.category,
      connector.why_it_matters,
      connector.workbench_use,
      connector.integration_status
    ].some((value) => String(value || "").toLowerCase().includes(query));
  });
  setText("evidence-status", `Showing ${visibleItems.length} of ${items.length} curated evidence resources.`);
  if (!visibleItems.length) {
    list.appendChild(statusPill(
      "warn",
      items.length ? "No evidence resources match the current filters." : "No evidence connectors returned by the SDK bridge."
    ));
    return;
  }
  for (const connector of visibleItems) {
    const card = document.createElement("article");
    card.className = "evidence-card";
    card.innerHTML = `
      <div class="connector-meta">
        <span>${escapeHtml(connector.category || "Evidence")}</span>
        <span class="connector-status ${escapeHtml(connector.integration_level || "portal")}">${escapeHtml(connector.integration_status || "Connector")}</span>
      </div>
      <h3>${escapeHtml(connector.title || connector.key || "Evidence connector")}</h3>
      <p>${escapeHtml(connector.why_it_matters || "")}</p>
      <p><strong>Workbench use:</strong> ${escapeHtml(connector.app_use || "")}</p>
      <p><strong>Access:</strong> ${escapeHtml(connector.access_mode || "Official portal")}</p>
      <p><strong>Local evidence:</strong> ${connector.writes_local_evidence ? "writes a reviewable artifact" : "no automatic local evidence artifact"}</p>
      <p class="muted">${escapeHtml(connector.provenance_note || "External evidence must be reviewed before it supports a scientific claim.")}</p>
      <p class="muted"><strong>Typical query:</strong> ${escapeHtml(connector.default_query || "")}</p>
    `;

    const actions = document.createElement("div");
    actions.className = "button-row";
    actions.appendChild(actionButton("Open portal", () => openExternalUrl(connector.primary_url, "evidence-status"), !connector.primary_url));
    actions.appendChild(actionButton("Open API docs", () => openExternalUrl(connector.docs_url, "evidence-status"), !connector.docs_url));
    card.appendChild(actions);
    list.appendChild(card);
  }
}

function renderMolecules(items) {
  const list = $("molecule-list");
  list.replaceChildren();
  if (!items.length) {
    list.appendChild(statusPill("warn", "No molecule assets found."));
    return;
  }
  for (const molecule of items) {
    const card = document.createElement("article");
    card.className = "molecule-card";

    if (molecule.image_data_url) {
      const image = document.createElement("img");
      image.src = molecule.image_data_url;
      image.alt = `${molecule.title} AlphaFold render`;
      image.loading = "lazy";
      card.appendChild(image);
    }

    const body = document.createElement("div");
    body.className = "molecule-body";
    body.innerHTML = `
      <h3>${escapeHtml(molecule.title)}</h3>
      <p class="muted">UniProt ${escapeHtml(molecule.uniprot_id)}</p>
      <p>${escapeHtml(molecule.explanation)}</p>
      <p><strong>${escapeHtml(molecule.sdk_link)}</strong></p>
      <p class="muted">${escapeHtml(molecule.pae_note || "")}</p>
    `;

    const actions = document.createElement("div");
    actions.className = "button-row";
    actions.appendChild(
      moleculeActionButton(
        "View 3D",
        () => openMoleculeViewer(molecule),
        !molecule.backbone?.atoms?.length
      )
    );
    actions.appendChild(
      moleculeActionButton(
        "Open PNG",
        () => openPath(molecule.image_path, "biology-status"),
        !molecule.image_exists
      )
    );
    actions.appendChild(
      moleculeActionButton(
        "Reveal mmCIF",
        () => revealPath(molecule.structure_path, "biology-status"),
        !molecule.structure_exists
      )
    );
    if (molecule.pae_path) {
      actions.appendChild(
        moleculeActionButton(
          molecule.pae_exists ? "Open PAE" : "Generate PAE",
          () => molecule.pae_exists
            ? openPath(molecule.pae_path, "biology-status")
            : generateMoleculePae(molecule),
          !molecule.pae_target
        )
      );
    }
    actions.appendChild(
      moleculeActionButton(
        "AlphaFold entry",
        () => openExternalUrl(molecule.alphafold_url, "biology-status"),
        !molecule.alphafold_url
      )
    );
    if (molecule.structure_error) {
      const warning = document.createElement("p");
      warning.className = "inline-warning";
      warning.textContent = `3D viewer unavailable: ${molecule.structure_error}`;
      body.appendChild(warning);
    }
    body.appendChild(actions);
    card.appendChild(body);
    list.appendChild(card);
  }
}

function confidenceColor(confidence) {
  if (confidence === null || confidence === undefined || confidence === "") {
    return "#687780";
  }
  const value = Number(confidence);
  if (!Number.isFinite(value)) return "#687780";
  if (value >= 90) return "#1f3b8f";
  if (value >= 70) return "#41b6c4";
  if (value >= 50) return "#f0c94d";
  return "#d96b31";
}

function resetMoleculeViewer() {
  moleculeViewer.rotationX = -0.35;
  moleculeViewer.rotationY = 0.55;
  moleculeViewer.zoom = 1;
  drawMoleculeViewer();
}

function openMoleculeViewer(molecule) {
  if (!molecule.backbone?.atoms?.length) {
    setText(
      "biology-status",
      molecule.structure_error || `No readable C-alpha backbone is available for ${molecule.title}.`
    );
    return;
  }
  moleculeReturnFocus = document.activeElement;
  moleculeViewer.molecule = molecule;
  const panel = $("molecule-viewer-panel");
  panel.hidden = false;
  setText("molecule-viewer-title", molecule.title);
  setText(
    "molecule-viewer-meta",
    `UniProt ${molecule.uniprot_id} · ${molecule.backbone.atoms.length} C-alpha atoms · ${molecule.backbone.chain_count} chain(s)`
  );
  resetMoleculeViewer();
  $("molecule-viewer-canvas").focus({ preventScroll: true });
  panel.scrollIntoView({ block: "start", behavior: "auto" });
  setText(
    "biology-status",
    `Inspecting ${molecule.title} locally. AlphaFold confidence is structural evidence only and is not converted into a physiological effect.`
  );
  refreshActionAvailability();
}

function closeMoleculeViewer() {
  setMoleculeAutoRotate(false);
  moleculeViewer.molecule = null;
  $("molecule-viewer-panel").hidden = true;
  moleculeReturnFocus?.focus?.({ preventScroll: true });
  refreshActionAvailability();
}

function setMoleculeAutoRotate(enabled) {
  moleculeViewer.autoRotate = Boolean(enabled);
  const button = $("molecule-viewer-rotate-btn");
  button.setAttribute("aria-pressed", String(moleculeViewer.autoRotate));
  button.textContent = `Auto-rotate: ${moleculeViewer.autoRotate ? "on" : "off"}`;
  if (moleculeViewer.autoRotate && moleculeViewer.animationFrame === null) {
    moleculeViewer.animationFrame = requestAnimationFrame(animateMoleculeViewer);
  } else if (!moleculeViewer.autoRotate && moleculeViewer.animationFrame !== null) {
    cancelAnimationFrame(moleculeViewer.animationFrame);
    moleculeViewer.animationFrame = null;
  }
}

function animateMoleculeViewer() {
  moleculeViewer.animationFrame = null;
  if (!moleculeViewer.autoRotate || !moleculeViewer.molecule) return;
  moleculeViewer.rotationY += 0.008;
  drawMoleculeViewer();
  moleculeViewer.animationFrame = requestAnimationFrame(animateMoleculeViewer);
}

function projectedBackbone(canvas) {
  const backbone = moleculeViewer.molecule?.backbone;
  if (!backbone?.atoms?.length) return [];
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(320, rect.width);
  const height = Math.max(260, rect.height);
  const center = backbone.center || [0, 0, 0];
  const radius = Math.max(1, Number(backbone.radius) || 1);
  const cosY = Math.cos(moleculeViewer.rotationY);
  const sinY = Math.sin(moleculeViewer.rotationY);
  const cosX = Math.cos(moleculeViewer.rotationX);
  const sinX = Math.sin(moleculeViewer.rotationX);
  const scale = Math.min(width, height) * 0.4 * moleculeViewer.zoom / radius;

  return backbone.atoms.map((atom) => {
    const x = Number(atom.x) - Number(center[0]);
    const y = Number(atom.y) - Number(center[1]);
    const z = Number(atom.z) - Number(center[2]);
    const rotatedX = x * cosY - z * sinY;
    const firstZ = x * sinY + z * cosY;
    const rotatedY = y * cosX - firstZ * sinX;
    const rotatedZ = y * sinX + firstZ * cosX;
    const perspective = 1 / Math.max(0.55, 1 + rotatedZ / (radius * 6));
    return {
      ...atom,
      screenX: width / 2 + rotatedX * scale * perspective,
      screenY: height / 2 - rotatedY * scale * perspective,
      depth: rotatedZ,
      pointRadius: Math.max(1.8, 2.7 * perspective)
    };
  });
}

function drawMoleculeViewer() {
  const canvas = $("molecule-viewer-canvas");
  if (!canvas || $("molecule-viewer-panel").hidden) return;
  const rect = canvas.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(320, Math.round(rect.width));
  const height = Math.max(260, Math.round(rect.height));
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#f7f9f9";
  context.fillRect(0, 0, width, height);

  const points = projectedBackbone(canvas);
  if (!points.length) {
    context.fillStyle = "#53636d";
    context.font = '14px "Avenir Next", "Segoe UI", sans-serif';
    context.fillText("No readable backbone data.", 18, 28);
    return;
  }

  context.lineWidth = 2;
  context.lineCap = "round";
  context.lineJoin = "round";
  for (let index = 1; index < points.length; index += 1) {
    const previous = points[index - 1];
    const current = points[index];
    if (
      previous.chain_id !== current.chain_id
      || Math.abs(Number(current.residue_index) - Number(previous.residue_index)) > 2
    ) {
      continue;
    }
    context.beginPath();
    context.moveTo(previous.screenX, previous.screenY);
    context.lineTo(current.screenX, current.screenY);
    const averageConfidence = previous.confidence !== null
      && previous.confidence !== undefined
      && current.confidence !== null
      && current.confidence !== undefined
      && Number.isFinite(Number(previous.confidence))
      && Number.isFinite(Number(current.confidence))
      ? (Number(previous.confidence) + Number(current.confidence)) / 2
      : null;
    context.strokeStyle = confidenceColor(averageConfidence);
    context.stroke();
  }

  const sortedPoints = [...points].sort((left, right) => left.depth - right.depth);
  for (const point of sortedPoints) {
    context.beginPath();
    context.arc(point.screenX, point.screenY, point.pointRadius, 0, Math.PI * 2);
    context.fillStyle = confidenceColor(point.confidence);
    context.fill();
  }

  context.fillStyle = "#53636d";
  context.font = '12px "SFMono-Regular", "Cascadia Code", monospace';
  context.fillText("C-alpha backbone · colour = pLDDT", 14, height - 14);
}

async function generateMoleculePae(molecule) {
  const outputDir = $("output-dir").value.trim();
  if (!outputDir) {
    setText("biology-status", "Choose an output folder before generating a PAE heatmap.");
    return;
  }
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("biology-status", `Downloading AlphaFold PAE evidence for ${molecule.title}...`);
  try {
    const payload = await call("generate_molecule_pae", {
      target: molecule.pae_target,
      outputDir
    });
    molecule.pae_path = payload.html_path;
    molecule.pae_exists = true;
    renderMolecules(molecules);
    setText(
      "biology-status",
      [
        `PAE heatmap generated for ${molecule.title}.`,
        `Artifact: ${payload.html_path}`,
        `Residues: ${payload.residue_count}; maximum reported PAE: ${payload.max_predicted_aligned_error}`,
        "This is structural prediction evidence only; it is not a dosing or physiological-severity metric."
      ].join("\n")
    );
    await openPath(payload.html_path, "biology-status");
  } catch (error) {
    setText("biology-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

function actionButton(label, handler, disabled = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.disabled = disabled;
  button.addEventListener("click", handler);
  return button;
}

function moleculeActionButton(label, handler, unavailable = false) {
  const button = actionButton(label, handler, unavailable || researchBusy);
  button.dataset.unavailable = String(Boolean(unavailable));
  return button;
}

function renderDiagnostics(payload) {
  const grid = $("diagnostics-grid");
  grid.replaceChildren();
  grid.appendChild(diagnosticRow("IINTS-AF SDK", payload.sdk_version, "good"));
  const bridgeApiVersion = Number(payload.bridge_api_version || 0);
  grid.appendChild(diagnosticRow(
    "Desktop bridge",
    bridgeApiVersion >= REQUIRED_BRIDGE_API_VERSION
      ? `Compatible (API ${bridgeApiVersion})`
      : `Update required (API ${bridgeApiVersion || "legacy"})`,
    bridgeApiVersion >= REQUIRED_BRIDGE_API_VERSION ? "good" : "bad"
  ));
  grid.appendChild(diagnosticRow("Python", payload.python_version, "good"));
  const ollamaInstalled = payload.ollama_installed ?? payload.ollama_on_path;
  const ollamaState = ollamaInstalled
    ? payload.ollama_on_path
      ? "Installed and available on PATH"
      : "Installed outside PATH; the app can still use it"
    : "Not installed";
  grid.appendChild(diagnosticRow("Ollama command", ollamaState, ollamaInstalled ? "good" : "warn"));
  const modules = payload.optional_modules || {};
  for (const [name, available] of Object.entries(modules)) {
    grid.appendChild(diagnosticRow(name, available ? "Ready" : "Optional dependency missing", available ? "good" : "warn"));
  }
  if ((payload.recommended_checks || []).length) {
    const note = document.createElement("div");
    note.className = "diagnostic-note";
    note.innerHTML = `
      <strong>Recommended checks</strong>
      <ul>${payload.recommended_checks.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
    `;
    grid.appendChild(note);
  }
}

function diagnosticRow(label, state, kind = "info") {
  const row = document.createElement("div");
  row.className = "diagnostic-row";
  const name = document.createElement("strong");
  name.textContent = label;
  const value = document.createElement("span");
  value.className = `diagnostic-state ${kind}`;
  value.textContent = state;
  row.append(name, value);
  return row;
}

function statusPill(kind, text) {
  const pill = document.createElement("div");
  pill.className = `status-pill ${kind}`;
  pill.textContent = text;
  return pill;
}

async function loadWorkflows() {
  setText("run-status", "Loading curated SDK workflows...");
  try {
    const payload = await call("list_workflows");
    workflows = payload.workflows || [];
    renderWorkflows();
    setText("run-status", `Loaded ${workflows.length} workflows.`);
  } catch (error) {
    $("workflow-list").replaceChildren(statusPill("bad", `Protocols could not be loaded. ${errorMessage(error)}`));
    loadedViews.delete("run");
    setText("run-status", errorMessage(error));
  }
}

const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));

function renderWorkflowProgress(job) {
  const panel = $("run-progress-panel");
  const rawPercent = Number(job?.progress_percent ?? 0);
  const percent = Number.isFinite(rawPercent) ? Math.min(100, Math.max(0, rawPercent)) : 0;
  panel.hidden = false;
  $("run-progress").value = percent;
  $("run-progress").textContent = `${Math.round(percent)}%`;
  setText("run-progress-value", `${Math.round(percent)}%`);
  setText("run-progress-label", job?.message || job?.phase || "Workflow running");
  const phases = ["simulation", "review", "mdmp", "ai", "package", "complete"];
  const current = phases.indexOf(job?.phase);
  document.querySelectorAll("[data-stage]").forEach((item) => {
    const index = phases.indexOf(item.dataset.stage);
    item.classList.toggle("is-current", index === current);
    item.classList.toggle("is-complete", current > index);
  });
  $("run-cancel-btn").disabled = !["queued", "running"].includes(job?.status);
}

async function waitForWorkflowJob(jobId) {
  while (activeWorkflowJob === jobId) {
    const job = await call("workflow_job_status", { jobId });
    renderWorkflowProgress(job);
    if (job.status === "completed") return job.result;
    if (job.status === "cancelled") {
      throw new Error(job.message || "Workflow cancelled by the user.");
    }
    if (job.status === "failed") {
      throw new Error(job.error || job.message || "Workflow failed.");
    }
    await wait(350);
  }
  throw new Error("Workflow monitoring stopped before completion.");
}

async function cancelSelectedWorkflow() {
  if (!activeWorkflowJob) return;
  $("run-cancel-btn").disabled = true;
  setText("run-progress-label", "Requesting cancellation at a safe simulation boundary...");
  try {
    const job = await call("cancel_workflow_job", { jobId: activeWorkflowJob });
    renderWorkflowProgress(job);
  } catch (error) {
    setText("run-status", `Cancellation request failed.\n${errorMessage(error)}`);
  }
}

function resetResultDerivedArtifacts() {
  lastMdmp = null;
  lastAcademicBundle = null;
  setText("ai-answer", "Ask a question about the selected result, or enable automatic local review for your next run.");
  setText("mdmp-status", "No MDMP data-contract certificate generated for this selected result yet.");
  setText("academic-status", "No reproducibility package generated for this selected run yet.");
}

function clearResultContext({ keepRun = false } = {}) {
  stopDigitalTwinPlayback();
  compartmentTimeline = null;
  lastPreview = null;
  lastRunBundle = null;
  if (!keepRun) lastRun = null;
  $("academic-run-dir").value = keepRun ? lastRun?.output_dir || "" : "";
  $("result-handover").hidden = true;
  $("result-artifacts").replaceChildren();
  $("result-stage-list").replaceChildren();
  renderMetrics({});
  renderTable([], []);
  $("glucose-chart").replaceChildren(svgText(24, 40, "Load the selected CSV to show its glucose trajectory."));
  $("compartment-viewer").hidden = true;
  $("result-source-controls").open = true;
  setText("ai-context", "No verified result CSV is attached.");
  lastMedgemmaPayload = null;
  resetMedgemmaStudio();
  resetResultDerivedArtifacts();
}

async function runSelectedWorkflow() {
  if (runBusy || researchBusy || aiBusy) return;
  if (!engineCompatible) {
    setText(
      "run-status",
      "Update the Python SDK in Settings before running a protocol. This prevents the app and scientific engine from using incompatible workflow parameters."
    );
    return;
  }
  if (!selectedWorkflow) {
    setText("run-status", "Select a workflow first.");
    return;
  }
  const outputDir = $("output-dir").value.trim();
  const seed = seedInputValue("seed");
  if (!outputDir) {
    $("output-dir").setAttribute("aria-invalid", "true");
    setText("run-status", "Choose an output folder before starting the protocol.");
    return;
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
    $("seed").setAttribute("aria-invalid", "true");
    setText("run-status", "Seed must be an integer between 0 and 2147483647.");
    return;
  }
  setBusy(true);
  $("run-progress-panel").hidden = false;
  $("run-complete-actions").hidden = true;
  $("run-progress").value = 0;
  setText("run-progress-value", "0%");
  setText("run-progress-label", "Queueing deterministic workflow...");
  setText("run-status", `Running ${selectedWorkflow} through the Python SDK...\nThis may take a minute.`);
  try {
    const started = await call("start_workflow_job", {
      workflowKey: selectedWorkflow,
      outputDir,
      seed,
      autoPrepare: supportsAutoPreparation ? $("run-auto-prepare").checked : null,
      aiReview: supportsAutoPreparation && $("run-auto-ai").checked,
      aiModel: $("ai-model").value.trim(),
      aiHost: $("ai-host").value.trim()
    });
    activeWorkflowJob = started.job_id;
    const result = await waitForWorkflowJob(activeWorkflowJob);
    lastRun = result;
    resetResultDerivedArtifacts();
    if (result.output_dir) {
      $("academic-run-dir").value = result.output_dir;
    }
    setText("run-status", result.summary || pretty(result));
    if (result.results_csv) {
      $("csv-path").value = result.results_csv;
      $("run-complete-actions").hidden = false;
      await previewCsv({ deferCompartment: true });
      applyRunBundle(result.bundle);
    }
    setText("run-status", `Completed: ${result.workflow_title || selectedWorkflow}. Results and preparation status are ready to review.`);
    await loadHistory();
  } catch (error) {
    const message = errorMessage(error);
    setText(
      "run-status",
      message.includes("unexpected keyword argument")
        ? `The installed Python engine is incompatible with this protocol. Update it in Settings, refresh versions, and retry.\n\nTechnical summary: ${message.split("\n", 1)[0]}`
        : message
    );
  } finally {
    activeWorkflowJob = null;
    $("run-cancel-btn").disabled = true;
    setBusy(false);
  }
}

async function previewCsv({ deferCompartment = false } = {}) {
  const csv = $("csv-path").value.trim();
  if (!csv) {
    clearResultContext();
    refreshActionAvailability();
    setText("results-status", "Choose a results CSV before loading a preview.");
    return;
  }
  const requestId = ++previewRequestId;
  previewBusy = true;
  clearResultContext({ keepRun: lastRun?.results_csv === csv });
  setActiveView("results", false);
  refreshActionAvailability();
  setText("results-status", "Loading results and calculating the full-file summary...");
  try {
    const preview = await call("preview_results", { csv, maxRows: 80 });
    if (requestId !== previewRequestId) return;
    lastPreview = preview;
    resetResultDerivedArtifacts();
    lastRunBundle = null;
    if (lastRun?.results_csv !== String(preview.csv_path)) lastRun = null;
    $("academic-run-dir").value = parentPath(preview.csv_path || csv);
    renderMetrics(preview.metrics || {});
    renderTable(preview.columns || [], preview.rows || []);
    drawGlucoseChart(preview);
    void loadMedgemmaVisualDigest(preview.csv_path || csv, requestId);
    setText("results-status", `${preview.row_count} samples in the full file. The table shows up to 80 representative rows.`);
    setText("ai-context", `Attached result CSV: ${csv}`);
    setActiveView("results", false);
    applyRunBundle(preview.bundle);
    refreshActionAvailability();
    setText("compartment-status", "Loading the run's compartment timeline in the background...");
    const timelineLoad = loadCompartmentTimeline(preview.csv_path || csv);
    if (deferCompartment) {
      void timelineLoad;
    } else {
      await timelineLoad;
    }
  } catch (error) {
    if (requestId !== previewRequestId) return;
    clearResultContext();
    setText("results-status", errorMessage(error));
  } finally {
    if (requestId === previewRequestId) previewBusy = false;
    refreshActionAvailability();
  }
}

async function loadHistory() {
  const requestId = ++historyRequestId;
  const outputDir = $("output-dir").value.trim();
  if (!outputDir) {
    setText("run-status", "Output folder is required before loading history.");
    return;
  }
  try {
    const payload = await call("run_history", { outputDir, limit: 25 });
    if (requestId !== historyRequestId || outputDir !== $("output-dir").value.trim()) return;
    recentRuns = payload.history || [];
    renderHistory(recentRuns);
    renderRecentRuns();
  } catch (error) {
    if (requestId !== historyRequestId) return;
    setText("run-status", String(error));
  }
}

function entryHasExistingCsv(entry) {
  return Boolean(entry?.results_csv && entry.results_csv_exists !== false);
}

function renderHistory(entries) {
  const container = $("history-list");
  container.replaceChildren();
  if (!entries.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No previous runs found for this output folder.";
    container.appendChild(empty);
    return;
  }
  for (const entry of entries) {
    const item = document.createElement("article");
    item.className = "history-item";
    item.innerHTML = `
      <div>
        <strong>${escapeHtml(entry.workflow_title || entry.preset_name || "IINTS run")}</strong>
        <span>${escapeHtml(entry.timestamp_utc || "")}</span>
      </div>
      <p>${escapeHtml(entry.output_dir || "")}</p>
    `;
    if (entry.results_csv) {
      const exists = entryHasExistingCsv(entry);
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = exists ? "Open results" : "CSV removed from disk";
      button.disabled = runBusy || !exists;
      if (exists) button.addEventListener("click", () => openHistoryEntry(entry));
      item.appendChild(button);
    }
    container.appendChild(item);
  }
}

async function openHistoryEntry(entry) {
  if (runBusy || !entryHasExistingCsv(entry)) return;
  lastRun = entry;
  $("csv-path").value = entry.results_csv;
  await previewCsv({ deferCompartment: true });
}

function renderRecentRuns() {
  const list = $("recent-runs");
  list.replaceChildren();
  const outDir = $("output-dir").value.trim();
  const validRuns = recentRuns.filter(entryHasExistingCsv);
  setText("ov-kpi-runs", String(validRuns.length));
  setText("ov-kpi-runs-sub", outDir ? `Folder: ${outDir}` : "Select an output directory");
  if (outDir) setText("footer-workspace-path", outDir);
  setText("workspace-summary", validRuns.length ? `Saved in ${outDir}` : "No experiments yet. Choose New experiment to create your first run.");
  setDisabled("resume-result-btn", runBusy || !validRuns[0]?.results_csv);
  for (const entry of recentRuns.slice(0, 4)) {
    const exists = entryHasExistingCsv(entry);
    const row = document.createElement("article");
    row.className = "recent-run";
    const date = new Date(entry.timestamp_utc);
    row.innerHTML = `<div><strong>${escapeHtml(entry.workflow_title)}</strong><span>${escapeHtml(Number.isNaN(date.getTime()) ? entry.timestamp_utc : date.toLocaleString())} · seed ${escapeHtml(String(entry.seed ?? "—"))}${exists ? "" : " · CSV removed"}</span></div>`;
    row.appendChild(actionButton(exists ? "Open results" : "Missing CSV", () => openHistoryEntry(entry), runBusy || !exists));
    list.appendChild(row);
  }
}

function applyRunBundle(bundle) {
  lastRunBundle = bundle || null;
  $("result-handover").hidden = !lastPreview;
  if (!lastPreview) return;
  $("result-source-controls").open = !bundle;
  if (bundle) lastRun = { ...lastRun, ...bundle };
  setText("result-run-title", bundle?.workflow_title || lastRun?.workflow_title || "Imported result");
  setText("result-run-meta", bundle ? `${bundle.preset_name} · seed ${bundle.seed} · ${bundle.row_count ?? lastPreview.row_count} samples` : `${lastPreview.row_count} samples · ${lastPreview.csv_path}`);
  setText("result-ready-label", bundle?.status === "preparing" ? "Preparation interrupted; inspect saved outputs" : bundle?.status === "ready_with_warnings" ? "Review preparation warnings" : "Ready to inspect");
  $("result-ready-label").classList.toggle("has-warning", bundle?.status === "ready_with_warnings");
  const steps = $("result-stage-list");
  steps.replaceChildren();
  for (const step of bundle?.steps || []) {
    const row = document.createElement("div");
    row.className = `prepared-step ${step.status}`;
    row.innerHTML = `<strong>${escapeHtml(step.title)}</strong><span>${escapeHtml(step.status === "warning" ? "Needs attention" : step.status)}</span>`;
    if (step.detail) {
      const detail = document.createElement("p");
      detail.textContent = step.detail;
      row.appendChild(detail);
    }
    steps.appendChild(row);
  }
  const artifacts = $("result-artifacts");
  artifacts.replaceChildren();
  const extraArtifacts = $("result-extra-artifacts");
  extraArtifacts.replaceChildren();
  const files = bundle?.artifacts || [{ label: "Results CSV", path: lastPreview.csv_path }, ...(lastRun?.report_pdf ? [{ label: "PDF report", path: lastRun.report_pdf }] : [])];
  for (const file of files) {
    const primary = ["Results CSV", "PDF report", "Glucose figure", "Run guide"].includes(file.label);
    (primary ? artifacts : extraArtifacts).appendChild(actionButton(file.label, () => openPath(file.path, "results-status")));
  }
  $("result-extra-files").hidden = !extraArtifacts.children.length;
  lastMdmp = bundle?.mdmp || null;
  lastAcademicBundle = bundle?.academic_bundle || null;
  if (lastMdmp) setText("mdmp-status", `Full CSV checked · contract grade ${lastMdmp.grade} · ${lastMdmp.row_count} rows. Certificate and report are available above.`);
  if (lastAcademicBundle) setText("academic-status", `Prepared automatically: ${lastAcademicBundle.artifact_count} artifacts inventoried. Readiness: ${String(lastAcademicBundle.readiness_status).replaceAll("_", " ")}. Add authorship and licence details when ready.`);
  if (bundle?.ai_review) renderAiAnswer(bundle.ai_review);
  refreshActionAvailability();
}

async function certifyMdmp() {
  const csv = $("csv-path").value.trim();
  if (!csv) {
    setText("mdmp-status", "Load or run a results CSV first.");
    return;
  }
  setText("mdmp-status", "Checking the CSV against the standard diabetes data contract...");
  try {
    const payload = await call("certify_mdmp", { csv, quickRows: 5000, full: false });
    lastMdmp = payload;
    setText(
      "mdmp-status",
      [
        `Contract grade: ${payload.grade}`,
        `Data-contract compliance score: ${payload.compliance_score}`,
        `Rows reviewed: ${payload.row_count}`,
        `Certificate: ${payload.certificate_path}`,
        `Report: ${payload.report_path}`,
        `Public key: ${payload.public_key_path}`,
        "",
        "This grade concerns the declared data contract. It does not establish physiological realism, clinical quality, or suitability for patient care."
      ].join("\n")
    );
    refreshActionAvailability();
  } catch (error) {
    setText("mdmp-status", errorMessage(error));
  }
}

async function exportAcademicBundle() {
  const runDir = $("academic-run-dir").value.trim()
    || lastRun?.output_dir
    || parentPath(lastPreview?.csv_path || $("csv-path").value.trim());
  if (!runDir) {
    setText("academic-status", "Run a workflow or choose a completed run folder first.");
    return;
  }
  $("academic-run-dir").value = runDir;
  const sourceIds = $("academic-source-ids").value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
  setText("academic-status", "Hashing run artifacts and building the reproducibility package...");
  $("academic-export-btn").disabled = true;
  try {
    const payload = await call("export_academic_bundle", {
      runDir,
      title: $("academic-title").value.trim() || null,
      description: null,
      creator: $("academic-creator").value.trim() || null,
      orcid: $("academic-orcid").value.trim() || null,
      licenseId: $("academic-license").value.trim() || "NOASSERTION",
      sourceIds
    });
    lastAcademicBundle = payload;
    setText(
      "academic-status",
      [
        `Readiness: ${payload.readiness_status}`,
        `Audit score: ${payload.readiness_score_pct}%`,
        `Artifacts inventoried: ${payload.artifact_count}`,
        `Evidence sources associated: ${payload.source_count}`,
        `RO-Crate: ${payload.ro_crate_metadata}`,
        `Audit: ${payload.audit_json}`,
        `Review guide: ${payload.readme_md}`,
        "",
        "This package supports review and reuse; it is not peer review, privacy approval, or clinical validation."
      ].join("\n")
    );
    refreshActionAvailability();
  } catch (error) {
    setText("academic-status", errorMessage(error));
  } finally {
    refreshActionAvailability();
  }
}

async function openAcademicMetadata() {
  await openPath(lastAcademicBundle?.ro_crate_metadata, "academic-status");
}

async function openAcademicAudit() {
  await openPath(lastAcademicBundle?.audit_json, "academic-status");
}

async function openAcademicGuide() {
  await openPath(lastAcademicBundle?.readme_md, "academic-status");
}

function renderMetrics(metrics) {
  const container = $("metrics");
  const technical = $("technical-metrics");
  container.replaceChildren();
  technical.replaceChildren();
  const primary = new Set(["Mean glucose", "Time in 70-180", "Time below 70", "Time above 180", "Glucose CV", "Duration"]);
  for (const [key, value] of Object.entries(metrics)) {
    const item = document.createElement("div");
    item.className = "metric";
    item.innerHTML = `<small>${escapeHtml(key)}</small><strong>${escapeHtml(String(value))}</strong>`;
    (primary.has(key) ? container : technical).appendChild(item);
  }
  $("technical-metrics-details").hidden = !technical.children.length;
}

function renderTable(columns, rows) {
  const table = $("preview-table");
  table.replaceChildren();
  if (!columns.length) {
    setText("table-preview-summary", "No tabular data loaded");
    return;
  }
  const showAll = $("show-all-columns").checked;
  let columnIndices = columns
    .map((column, index) => ({ column: String(column), index }))
    .filter(({ column }) => showAll || ESSENTIAL_RESULT_COLUMNS.has(column.toLowerCase()));
  if (!columnIndices.length) {
    columnIndices = columns.slice(0, 12).map((column, index) => ({ column: String(column), index }));
  }
  setText(
    "table-preview-summary",
    `Showing ${columnIndices.length} of ${columns.length} columns and ${rows.length} bounded rows`
  );
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const { column } of columnIndices) {
    const th = document.createElement("th");
    th.textContent = column;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const { index } of columnIndices) {
      const cell = row[index] ?? "";
      const td = document.createElement("td");
      const fullText = String(cell);
      if (fullText.length > 180) {
        td.textContent = `${fullText.slice(0, 176)}...`;
        td.title = fullText.length <= 2000 ? fullText : "Long structured value. Open the CSV for the complete content.";
        td.classList.add("truncated-cell");
      } else {
        td.textContent = fullText;
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
}

function drawGlucoseChart(preview, digest = null) {
  const svg = $("glucose-chart");
  svg.replaceChildren();
  svg.dataset.renderMode = "immediate";
  svg.dataset.digestLoaded = String(Boolean(digest));

  let pairs = [];
  if (Array.isArray(digest?.trace) && digest.trace.length >= 2) {
    pairs = digest.trace
      .map((pt) => ({ g: Number(pt.glucose_mgdl), t: Number(pt.t_min) }))
      .filter((item) => Number.isFinite(item.g) && Number.isFinite(item.t));
  } else {
    const rows = preview?.rows || [];
    const columns = preview?.columns || [];
    const glucoseIndex = firstIndex(columns, [
      "glucose_actual_mgdl",
      "glucose",
      "cgm_mgdl",
      "sensor_glucose_mgdl",
      "glucose_mgdl"
    ]);
    const timeIndex = firstIndex(columns, ["time_minutes", "t_min", "minutes"]);
    if (glucoseIndex < 0 || rows.length < 2) {
      svg.appendChild(svgText(24, 40, "No glucose preview available."));
      return;
    }
    pairs = rows
      .map((row, idx) => ({
        g: Number.parseFloat(row[glucoseIndex]),
        t: timeIndex >= 0 ? Number.parseFloat(row[timeIndex]) : idx * 5
      }))
      .filter((item) => Number.isFinite(item.g));
  }
  const values = pairs.map((item) => item.g);
  if (values.length < 2) {
    svg.appendChild(svgText(24, 40, "Glucose values are not numeric."));
    return;
  }

  const width = 700;
  const height = 260;
  const pad = { left: 56, right: 20, top: 30, bottom: 38 };
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const meanVal = digest?.summary?.mean_mgdl ?? (values.reduce((acc, v) => acc + v, 0) / values.length);
  const minY = Math.min(45, Math.floor((minVal - 5) / 10) * 10);
  const maxY = Math.max(250, Math.ceil((maxVal + 14) / 10) * 10);
  const tStart = pairs[0].t;
  const tEnd = pairs[pairs.length - 1].t;
  const useTimeAxis = Number.isFinite(tStart) && Number.isFinite(tEnd) && tEnd > tStart;
  const xForTime = (tVal, fallbackIdx = 0) => {
    if (useTimeAxis) {
      const u = Math.max(0, Math.min(1, (tVal - tStart) / (tEnd - tStart)));
      return pad.left + u * (width - pad.left - pad.right);
    }
    return pad.left + (fallbackIdx / (values.length - 1)) * (width - pad.left - pad.right);
  };
  const yScale = (value) =>
    pad.top + (1 - (value - minY) / (maxY - minY)) * (height - pad.top - pad.bottom);

  // Target 70-180 mg/dL zone
  svg.appendChild(svgRect(pad.left, yScale(180), width - pad.left - pad.right, yScale(70) - yScale(180), "#e6f5ec", 0.85));

  for (const tick of [54, 70, 110, 180, 250]) {
    if (tick < minY || tick > maxY) continue;
    const stroke = tick === 70 ? "#b91c1c" : tick === 54 ? "#7f1d1d" : tick === 180 ? "#b45309" : "#d8e1e8";
    const dash = tick === 70 || tick === 180 ? "5 4" : tick === 54 ? "2 3" : "";
    svg.appendChild(svgLine(pad.left, yScale(tick), width - pad.right, yScale(tick), stroke, 1, dash));
    svg.appendChild(svgText(10, yScale(tick) + 4, `${tick}`));
  }

  svg.appendChild(svgLine(pad.left, pad.top, pad.left, height - pad.bottom, "#94a3b8", 1.2));
  svg.appendChild(svgLine(pad.left, height - pad.bottom, width - pad.right, height - pad.bottom, "#94a3b8", 1.2));

  const points = pairs.map((item, index) => `${xForTime(item.t, index).toFixed(1)},${yScale(item.g).toFixed(1)}`).join(" ");
  const polyline = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
  polyline.setAttribute("points", points);
  polyline.setAttribute("fill", "none");
  polyline.setAttribute("stroke", "#18587a");
  polyline.setAttribute("stroke-width", "2.5");
  polyline.setAttribute("stroke-linejoin", "round");
  polyline.setAttribute("stroke-linecap", "round");
  svg.appendChild(polyline);

  // Overlay annotated episode keyframes (Meals, Peak, Nadir, Safety Guard) when digest is present
  if (Array.isArray(digest?.keyframes) && useTimeAxis) {
    const colorMap = { nadir: "#b91c1c", peak: "#b45309", meal: "#334bb1", safety: "#1b6948" };
    for (const kf of digest.keyframes.slice(0, 8)) {
      const kx = xForTime(Number(kf.time_min));
      const ky = yScale(Number(kf.glucose_mgdl));
      if (!Number.isFinite(kx) || !Number.isFinite(ky)) continue;
      const col = colorMap[kf.kind] || "#334bb1";
      if (kf.kind === "meal") {
        svg.appendChild(svgLine(kx, pad.top + 4, kx, height - pad.bottom, col, 1, "2 3"));
      }
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", kx.toFixed(1));
      dot.setAttribute("cy", ky.toFixed(1));
      dot.setAttribute("r", kf.kind === "nadir" || kf.kind === "peak" ? "4.6" : "3.8");
      dot.setAttribute("fill", col);
      dot.setAttribute("stroke", "#ffffff");
      dot.setAttribute("stroke-width", "1.4");
      svg.appendChild(dot);

      if (kf.kind === "nadir" || kf.kind === "peak") {
        const lbl = svgText(Math.min(width - 108, Math.max(pad.left + 4, kx - 26)), kf.kind === "peak" ? Math.max(pad.top + 11, ky - 8) : Math.min(height - pad.bottom - 4, ky + 14), kf.label);
        lbl.setAttribute("fill", col);
        lbl.setAttribute("font-weight", "600");
        lbl.setAttribute("font-size", "10.5");
        svg.appendChild(lbl);
      }
    }
  }

  if (useTimeAxis) {
    svg.appendChild(svgText(pad.left, height - 11, `${Math.round(tStart)} min`));
    svg.appendChild(svgText(Math.round((pad.left + width - pad.right) / 2) - 24, height - 11, `${Math.round((tStart + tEnd) / 2)} min`));
    svg.appendChild(svgText(width - pad.right - 56, height - 11, `${Math.round(tEnd)} min`));
  } else {
    svg.appendChild(svgText(pad.left, height - 11, "Bounded preview samples"));
  }
  const fullTag = digest ? `Volledige run (${digest.row_count} stappen)` : "Preview";
  svg.appendChild(svgText(pad.left, 19, `${fullTag} · Gem. ${Number(meanVal).toFixed(1)} · Bereik ${minVal.toFixed(0)}–${maxVal.toFixed(0)} mg/dL`));
  svg.appendChild(svgText(width - 154, 19, "Target zone: 70–180 mg/dL"));
}

async function checkAi() {
  setText("ai-status", "Checking local Ollama...");
  try {
    const payload = await call("check_local_ai", {
      model: $("ai-model").value.trim(),
      host: $("ai-host").value.trim()
    });
    setText(
      "ai-status",
      [
        `Connection: ${payload.available ? "ready" : "not ready"}`,
        `Model: ${payload.resolved_model || $("ai-model").value.trim() || "not resolved"}`,
        payload.message || "No additional status returned."
      ].join("\n")
    );
  } catch (error) {
    setText("ai-status", errorMessage(error));
  }
}

async function startAi() {
  setText("ai-status", "Starting Ollama and preparing the selected local model...");
  try {
    const payload = await call("start_local_ai", {
      model: $("ai-model").value.trim(),
      host: $("ai-host").value.trim(),
      noPull: false
    });
    setText(
      "ai-status",
      [
        `Connection: ${payload.available ? "ready" : "not ready"}`,
        `Model: ${payload.resolved_model || $("ai-model").value.trim() || "not resolved"}`,
        `Ollama started by app: ${payload.started_process ? "yes" : "no"}`,
        `Model downloaded: ${payload.pulled_model ? "yes" : "no"}`,
        payload.message || ""
      ].filter(Boolean).join("\n")
    );
  } catch (error) {
    setText("ai-status", errorMessage(error));
  }
}

async function listAiModels() {
  setText("ai-status", "Listing local Ollama models...");
  try {
    const payload = await call("list_local_ai_models", { host: $("ai-host").value.trim() });
    const models = Array.isArray(payload.models) ? payload.models.filter(Boolean) : [];
    const options = $("ai-model-options");
    options.replaceChildren();
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model;
      options.appendChild(option);
    }
    setText(
      "ai-status",
      models.length
        ? `Selectable models (${models.length}). Installed models appear first; a suggested model may need to be downloaded:\n${models.map((model) => `- ${model}`).join("\n")}`
        : "No local or recommended models were returned."
    );
  } catch (error) {
    setText("ai-status", errorMessage(error));
  }
}

async function askAi() {
  if (aiBusy || runBusy || researchBusy) return;
  const question = $("ai-question").value.trim();
  if (!question) {
    setText("ai-answer", "Write a question first.");
    return;
  }
  const csv = $("csv-path").value.trim();
  aiBusy = true;
  refreshActionAvailability();
  setText("ai-answer", "Running local AI analysis. The model is local; generation can take several minutes on small machines.");
  try {
    const payload = await call("ask_local_ai", {
      question,
      model: $("ai-model").value.trim(),
      host: $("ai-host").value.trim(),
      csv: csv || null
    });
    renderAiAnswer(payload);
  } catch (error) {
    setText("ai-answer", errorMessage(error));
  } finally {
    aiBusy = false;
    refreshActionAvailability();
  }
}

function renderAiAnswer(payload) {
  const container = $("ai-answer");
  container.replaceChildren();

  const metadata = document.createElement("dl");
  metadata.className = "ai-metadata";
  const guard = payload.policy_action || ((payload.policy_violations || []).length ? "blocked" : "clear");
  const suppressedLineCount = Number(payload.suppressed_line_count || 0);
  const suppressedAdviceLineCount = Number(payload.suppressed_advice_line_count || 0);
  for (const [label, value] of [
    ["Model", payload.model || "unknown"],
    ["CSV context", payload.context_used ? "used" : "not used"],
    ["Policy guard", guard],
    [
      "Numeric claim audit",
      suppressedLineCount
        ? `${suppressedLineCount} unsupported line${suppressedLineCount === 1 ? "" : "s"} hidden`
        : "no unsupported values detected"
    ],
    [
      "Treatment-advice filter",
      suppressedAdviceLineCount
        ? `${suppressedAdviceLineCount} advisory line${suppressedAdviceLineCount === 1 ? "" : "s"} hidden`
        : "no adjustment advice detected"
    ],
    ["AI scope", payload.interpretation_restricted ? "limitations + next checks" : "general research question"]
  ]) {
    const item = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = label;
    const description = document.createElement("dd");
    description.textContent = value;
    item.append(term, description);
    metadata.appendChild(item);
  }
  container.appendChild(metadata);

  const deterministicMetrics = payload.deterministic_metrics || {};
  if (Object.keys(deterministicMetrics).length) {
    const factsHeading = document.createElement("h3");
    factsHeading.textContent = "Deterministic SDK facts";
    container.appendChild(factsHeading);
    const facts = document.createElement("dl");
    facts.className = "ai-facts";
    for (const [label, value] of Object.entries(deterministicMetrics)) {
      const item = document.createElement("div");
      const term = document.createElement("dt");
      term.textContent = label;
      const description = document.createElement("dd");
      description.textContent = String(value);
      item.append(term, description);
      facts.appendChild(item);
    }
    container.appendChild(facts);
  }

  const alerts = [
    ...(payload.policy_violations || []).map((text) => `Policy violation: ${text}`),
    ...(payload.policy_warnings || []).map((text) => `Policy warning: ${text}`),
    ...(payload.numeric_claim_warnings || []).map((text) => `Factuality warning: ${text}`)
  ];
  if (alerts.length) {
    const list = document.createElement("ul");
    list.className = "ai-alert-list";
    for (const alert of alerts) {
      const item = document.createElement("li");
      item.textContent = alert;
      list.appendChild(item);
    }
    container.appendChild(list);
  }

  appendReadableText(container, payload.answer || "No answer returned.");
}

function resetMedgemmaStudio() {
  const tirSvg = $("medgemma-tir-svg");
  const griSvg = $("medgemma-gri-svg");
  const kfBox = $("medgemma-keyframes");
  const narBox = $("medgemma-narrative-card");
  if (tirSvg) tirSvg.replaceChildren(svgText(12, 62, "Laad een CSV om de 5-bands verdeling te tonen."));
  if (griSvg) griSvg.replaceChildren(svgText(12, 62, "Laad een CSV om GRI, LBGI en HBGI te tonen."));
  setText("medgemma-tir-caption", "Battelino et al. (2019)");
  const pill = $("medgemma-gri-zone-pill");
  if (pill) {
    pill.className = "medgemma-badge";
    pill.textContent = "Nog niet geladen";
  }
  if (kfBox) {
    kfBox.hidden = true;
    kfBox.replaceChildren();
  }
  if (narBox) {
    narBox.innerHTML = `<p class="muted">Zodra een resultaat-CSV geladen is, verschijnt hier direct de deterministische samenvatting en kun je met één klik een numeriek gecontroleerde MedGemma 2-uitleg genereren.</p>`;
  }
}

function renderMedgemmaTirBar(digest) {
  const svg = $("medgemma-tir-svg");
  if (!svg || !digest?.bands) return;
  svg.replaceChildren();
  const b = digest.bands;
  const segments = [
    { label: "<54", pct: Number(b.vlow_lt54_pct || 0), color: "#881337" },
    { label: "54–69", pct: Number(b.low_54_69_pct || 0), color: "#dc2626" },
    { label: "70–180 (TIR)", pct: Number(b.tir_70_180_pct || 0), color: "#15803d" },
    { label: "181–250", pct: Number(b.high_181_250_pct || 0), color: "#d97706" },
    { label: ">250", pct: Number(b.vhigh_gt250_pct || 0), color: "#92400e" }
  ];
  setText(
    "medgemma-tir-caption",
    `TIR ${Number(b.tir_70_180_pct || 0).toFixed(1)}% · TBR ${Number(b.tbr_lt70_pct || 0).toFixed(1)}%`
  );

  const barX = 10;
  const barY = 18;
  const barW = 440;
  const barH = 30;
  svg.appendChild(svgRect(barX, barY, barW, barH, "#edf2f6", 1));

  let curX = barX;
  for (const seg of segments) {
    const w = Math.max(0, (seg.pct / 100) * barW);
    if (w > 0.4) {
      const r = svgRect(curX, barY, w, barH, seg.color, 0.92);
      svg.appendChild(r);
      if (w >= 42) {
        const t = svgText(curX + w / 2 - 15, barY + 19, `${seg.pct.toFixed(1)}%`);
        t.setAttribute("fill", "#ffffff");
        t.setAttribute("font-weight", "700");
        t.setAttribute("font-size", "11");
        svg.appendChild(t);
      }
    }
    curX += w;
  }

  // Legend row underneath stacked bar
  let lx = 10;
  for (const seg of segments) {
    svg.appendChild(svgRect(lx, 66, 9, 9, seg.color, 0.95));
    const lt = svgText(lx + 13, 74, `${seg.label}: ${seg.pct.toFixed(1)}%`);
    lt.setAttribute("font-size", "10.5");
    lt.setAttribute("fill", "#2e414d");
    svg.appendChild(lt);
    lx += seg.label.includes("TIR") ? 112 : 82;
  }
  const foot = svgText(
    10,
    102,
    `Consensusdoel: TIR >70%, TBR <70 mg/dL <4%, <54 mg/dL <1% (${digest.integration_method === "trapezoidal_continuous_time" ? "continue tijdintegratie" : "steekproeffractie"})`
  );
  foot.setAttribute("font-size", "10");
  foot.setAttribute("fill", "#586b77");
  svg.appendChild(foot);
}

function renderMedgemmaGriGauge(digest) {
  const svg = $("medgemma-gri-svg");
  const pill = $("medgemma-gri-zone-pill");
  if (!svg || !digest?.summary) return;
  svg.replaceChildren();
  const s = digest.summary;
  const gri = Math.max(0, Math.min(100, Number(s.gri || 0)));
  if (pill) {
    const cls = gri <= 20 ? "good" : gri <= 40 ? "medgemma-badge" : gri <= 60 ? "warn" : "danger";
    pill.className = cls === "medgemma-badge" ? "medgemma-badge" : `medgemma-badge ${cls}`;
    pill.textContent = `${s.gri_zone_label} · GRI ${gri.toFixed(1)}`;
  }

  const zones = [
    { label: "A", w: 0.2, col: "#16a34a" },
    { label: "B", w: 0.2, col: "#65a30d" },
    { label: "C", w: 0.2, col: "#eab308" },
    { label: "D", w: 0.2, col: "#ea580c" },
    { label: "E", w: 0.2, col: "#dc2626" }
  ];
  const gx = 10;
  const gy = 22;
  const gw = 340;
  const gh = 20;
  let cx = gx;
  for (const z of zones) {
    const zw = z.w * gw;
    svg.appendChild(svgRect(cx, gy, zw - 1.5, gh, z.col, 0.85));
    const zt = svgText(cx + zw / 2 - 4, gy + 14, z.label);
    zt.setAttribute("fill", "#ffffff");
    zt.setAttribute("font-size", "10.5");
    zt.setAttribute("font-weight", "700");
    svg.appendChild(zt);
    cx += zw;
  }

  // Pointer needle for exact GRI
  const px = gx + (gri / 100) * gw;
  svg.appendChild(svgLine(px, gy - 5, px, gy + gh + 5, "#101c24", 2.4));

  const kpiRows = [
    [`LBGI: ${Number(s.lbgi || 0).toFixed(2)}`, `HBGI: ${Number(s.hbgi || 0).toFixed(2)}`],
    [`CV: ${Number(s.cv_pct || 0).toFixed(1)}% (doel <=36%)`, `GMI: ${Number(s.gmi_pct || 0).toFixed(2)}%`]
  ];
  const r1a = svgText(10, 68, kpiRows[0][0]);
  const r1b = svgText(185, 68, kpiRows[0][1]);
  const r2a = svgText(10, 92, kpiRows[1][0]);
  const r2b = svgText(185, 92, kpiRows[1][1]);
  for (const node of [r1a, r1b, r2a, r2b]) {
    node.setAttribute("font-size", "11");
    node.setAttribute("fill", "#2e414d");
    svg.appendChild(node);
  }
}

function jumpTwinToMinute(targetMin) {
  if (!Number.isFinite(targetMin) || !compartmentTimeline?.available) return;
  const twinSlider = $("digital-twin-time");
  if (twinSlider) {
    digitalTwinMinutes = Math.max(Number(twinSlider.min || 0), Math.min(Number(twinSlider.max || 1440), targetMin));
    twinSlider.value = String(Math.round(digitalTwinMinutes));
    setText("digital-twin-time-label", `${Math.round(digitalTwinMinutes)} min`);
    activateCompartmentMode("twin");
    $("compartment-viewer")?.scrollIntoView({ block: "nearest" });
  }
}

function renderMedgemmaKeyframes(digest) {
  const box = $("medgemma-keyframes");
  if (!box) return;
  box.replaceChildren();
  const kfs = Array.isArray(digest?.keyframes) ? digest.keyframes : [];
  if (!kfs.length) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  for (const kf of kfs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `medgemma-chip kind-${escapeHtml(kf.kind)}`;
    btn.textContent = `${kf.label} @ ${Math.round(Number(kf.time_min))} min`;
    btn.title = "Klik om de Digital Twin fysiologiekaart naar dit tijdstip te verplaatsen";
    btn.addEventListener("click", () => jumpTwinToMinute(Number(kf.time_min)));
    box.appendChild(btn);
  }
}

function renderMedgemmaNarrative(payload) {
  const card = $("medgemma-narrative-card");
  if (!card || !payload?.explanation) return;
  card.replaceChildren();

  const exp = payload.explanation;
  const langNl = (payload.language || "nl") === "nl";
  const strip = document.createElement("div");
  strip.className = "medgemma-meta-strip";

  const modelBadge = document.createElement("span");
  modelBadge.className = payload.ai_status === "medgemma_ready" ? "medgemma-badge good" : "medgemma-badge warn";
  modelBadge.textContent = payload.ai_status === "medgemma_ready"
    ? `MedGemma 2 actief (${payload.model_used})`
    : payload.ai_status === "digest_only"
      ? (langNl ? "Deterministische SDK-analyse" : "Deterministic SDK briefing")
      : (langNl ? "Deterministische fallback (MedGemma 2 nog niet geladen)" : "Deterministic fallback");
  strip.appendChild(modelBadge);

  const groundBadge = document.createElement("span");
  groundBadge.className = payload.is_numerically_grounded ? "medgemma-badge good" : "medgemma-badge warn";
  groundBadge.textContent = payload.is_numerically_grounded
    ? (langNl ? "Numerieke audit: 100% gegrond op CSV" : "Numeric audit: 100% grounded")
    : (langNl ? "Ongegronde getallen gefilterd" : "Ungrounded numbers filtered");
  strip.appendChild(groundBadge);

  const scopeBadge = document.createElement("span");
  scopeBadge.className = "medgemma-badge";
  scopeBadge.textContent = "Research only · geen medisch hulpmiddel";
  strip.appendChild(scopeBadge);
  card.appendChild(strip);

  if (payload.ai_status_message) {
    const statusNote = document.createElement("p");
    statusNote.className = "field-help";
    statusNote.style.marginBottom = "0.55rem";
    statusNote.textContent = payload.ai_status_message;
    card.appendChild(statusNote);
  }

  const h4 = document.createElement("p");
  h4.className = "medgemma-headline";
  h4.textContent = exp.headline || "";
  card.appendChild(h4);

  const summary = document.createElement("p");
  summary.className = "medgemma-exec-summary";
  summary.textContent = exp.executive_summary || "";
  card.appendChild(summary);

  const cards = Array.isArray(exp.phase_cards) ? exp.phase_cards : [];
  if (cards.length) {
    const grid = document.createElement("div");
    grid.className = "medgemma-phase-grid";
    for (const c of cards) {
      const box = document.createElement("div");
      box.className = "medgemma-phase-card";
      box.innerHTML = `
        <h4>${escapeHtml(c.phase || "")}</h4>
        <p><strong>${langNl ? "Observatie" : "Observation"}:</strong> ${escapeHtml(c.observation || "")}</p>
        <p><strong>${langNl ? "Hypothese" : "Hypothesis"}:</strong> ${escapeHtml(c.hypothesis || "")}</p>
      `;
      grid.appendChild(box);
    }
    card.appendChild(grid);
  }

  const checks = Array.isArray(exp.next_checks) ? exp.next_checks : [];
  if (checks.length) {
    const chkTitle = document.createElement("strong");
    chkTitle.style.fontSize = "0.84rem";
    chkTitle.textContent = langNl ? "Aanbevolen vervolgchecks in de workbench:" : "Recommended workbench follow-up checks:";
    card.appendChild(chkTitle);
    const ol = document.createElement("ol");
    ol.className = "medgemma-checks-list";
    for (const item of checks) {
      const li = document.createElement("li");
      li.textContent = item;
      ol.appendChild(li);
    }
    card.appendChild(ol);
  }
}

async function loadMedgemmaVisualDigest(csv, expectedRequestId = null) {
  if (!csv) return;
  try {
    const lang = $("medgemma-lang")?.value || "nl";
    const payload = await call("explain_results_medgemma", {
      csv,
      language: lang,
      digestOnly: true
    });
    if (expectedRequestId !== null && expectedRequestId !== previewRequestId) return;
    lastMedgemmaPayload = payload;
    if (lastPreview && payload.digest) {
      drawGlucoseChart(lastPreview, payload.digest);
    }
    renderMedgemmaTirBar(payload.digest);
    renderMedgemmaGriGauge(payload.digest);
    renderMedgemmaKeyframes(payload.digest);
    renderMedgemmaNarrative(payload);
  } catch (_err) {
    // Non-blocking: standard preview remains usable even if digest fails
  }
}

async function explainResultsWithMedgemma() {
  const csv = $("csv-path")?.value.trim();
  if (!csv || medgemmaBusy || runBusy) return;
  medgemmaBusy = true;
  refreshActionAvailability();
  const lang = $("medgemma-lang")?.value || "nl";
  const narCard = $("medgemma-narrative-card");
  if (narCard) {
    narCard.innerHTML = `<p class="muted">${lang === "nl" ? "MedGemma 2 analyseert de deterministische run-telemetrie lokaal via Ollama..." : "MedGemma 2 is analyzing the deterministic run telemetry locally..."}</p>`;
  }
  try {
    const rawModel = $("ai-model")?.value.trim() || "";
    const modelForMedgemma = rawModel.toLowerCase().includes("medgemma2") ? rawModel : null;
    const payload = await call("explain_results_medgemma", {
      csv,
      model: modelForMedgemma,
      host: $("ai-host")?.value.trim() || "http://127.0.0.1:11434",
      language: lang,
      digestOnly: false,
      question: $("medgemma-focus")?.value.trim() || null
    });
    lastMedgemmaPayload = payload;
    if (lastPreview && payload.digest) {
      drawGlucoseChart(lastPreview, payload.digest);
    }
    renderMedgemmaTirBar(payload.digest);
    renderMedgemmaGriGauge(payload.digest);
    renderMedgemmaKeyframes(payload.digest);
    renderMedgemmaNarrative(payload);
  } catch (error) {
    if (narCard) {
      narCard.innerHTML = `<p class="muted">${escapeHtml(errorMessage(error))}</p>`;
    }
  } finally {
    medgemmaBusy = false;
    refreshActionAvailability();
  }
}

function appendReadableText(container, text) {
  let activeList = null;
  let activeListKind = null;
  for (const rawLine of String(text).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) {
      activeList = null;
      activeListKind = null;
      continue;
    }
    const normalized = line.replace(/^#{1,6}\s*/, "").replaceAll("**", "").trim();
    if ([
      "Deterministic Facts",
      "Interpretation",
      "Limitations",
      "Next Checks",
      "Clinical Overview",
      "Biomathematical Observations",
      "Algorithmic Behavior",
      "Conclusions"
    ].includes(normalized)) {
      activeList = null;
      activeListKind = null;
      const heading = document.createElement("h3");
      heading.textContent = normalized;
      container.appendChild(heading);
      continue;
    }
    if (/^(?:[-*]|•)\s+/.test(line)) {
      if (!activeList || activeListKind !== "ul") {
        activeList = document.createElement("ul");
        activeListKind = "ul";
        container.appendChild(activeList);
      }
      const item = document.createElement("li");
      item.textContent = normalized.replace(/^(?:[-*]|•)\s+/, "");
      activeList.appendChild(item);
      continue;
    }
    if (/^\d+[.)]\s+/.test(line)) {
      if (!activeList || activeListKind !== "ol") {
        activeList = document.createElement("ol");
        activeListKind = "ol";
        container.appendChild(activeList);
      }
      const item = document.createElement("li");
      item.textContent = normalized.replace(/^\d+[.)]\s+/, "");
      activeList.appendChild(item);
      continue;
    }
    activeList = null;
    activeListKind = null;
    const paragraph = document.createElement("p");
    paragraph.textContent = normalized;
    container.appendChild(paragraph);
  }
}

async function openPath(path, statusId = "run-status") {
  if (!path) {
    setText(statusId, "Nothing to open yet.");
    return;
  }
  try {
    await call("open_path", { path });
  } catch (error) {
    setText(statusId, errorMessage(error));
  }
}

async function revealPath(path, statusId = "run-status") {
  if (!path) {
    setText(statusId, "Nothing to reveal yet.");
    return;
  }
  try {
    await call("reveal_path", { path });
    setText(statusId, `Revealed local artifact:\n${path}`);
  } catch (error) {
    setText(statusId, errorMessage(error));
  }
}

async function openExternalUrl(url, statusId = "evidence-status") {
  if (!url) {
    setText(statusId, "No evidence URL available for this connector.");
    return;
  }
  try {
    await call("open_external_url", { url });
    setText(statusId, `Opened allowlisted evidence link:\n${url}`);
  } catch (error) {
    setText(statusId, errorMessage(error));
  }
}

async function openOutputFolder() {
  await openPath($("output-dir").value.trim(), "run-status");
}

async function openLatestRunFolder() {
  await openPath(lastRun?.output_dir, "run-status");
}

async function openLatestReport() {
  await openPath(lastRun?.report_pdf, "run-status");
}

async function openLoadedCsv() {
  await openPath($("csv-path").value.trim(), "results-status");
}

async function openLatestCertificate() {
  await openPath(lastMdmp?.certificate_path, "mdmp-status");
}

async function openStructuralFolder() {
  await openPath(`${$("output-dir").value.trim()}/structural`, "biology-status");
}

async function runGenomicsSimulation() {
  const gene = $("genomics-gene").value.trim() || "INSR";
  const variant = $("genomics-variant").value.trim();
  const outputDir = $("output-dir").value.trim();
  if (!variant) {
    setText("biology-status", "Variant is required, e.g. V938M.");
    return;
  }
  setText("biology-status", `Running genomics simulation for ${gene} ${variant}...`);
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  try {
    const payload = await call("run_genomics_simulation", {
      gene,
      variant,
      outputDir,
      durationMinutes: 360
    });
    lastGenomics = payload;
    setText(
      "biology-status",
      [
        `Genomics simulation completed: ${gene} ${variant}`,
        `Plot: ${payload.html_path}`,
        `Description: ${payload.metadata?.desc || "n/a"}`,
        `Scenario functional scalar: ${payload.metadata?.scalar ?? "n/a"}`,
        "The scalar is an explicit research assumption; AlphaFold pLDDT is not pathogenicity or metabolic severity.",
        "Research only: not a medical device."
      ].join("\n")
    );
  } catch (error) {
    setText("biology-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function runTissueStressTest() {
  const outputDir = $("output-dir").value.trim();
  const musclePercent = Number.parseFloat($("tissue-muscle").value || "30");
  const liverPercent = Number.parseFloat($("tissue-liver").value || "100");
  setText("biology-status", `Running tissue stress test: muscle ${musclePercent}%, liver ${liverPercent}%...`);
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  try {
    const payload = await call("run_tissue_stress", {
      musclePercent,
      liverPercent,
      outputDir
    });
    lastTissue = payload;
    setText(
      "biology-status",
      [
        "Tissue-specific resistance stress test completed.",
        `Plot: ${payload.html_path}`,
        `Muscle scalar: ${payload.metadata?.muscle}`,
        `Liver scalar: ${payload.metadata?.liver}`,
        "Research only: not a medical device."
      ].join("\n")
    );
  } catch (error) {
    setText("biology-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function openGenomicsPlot() {
  await openPath(lastGenomics?.html_path, "biology-status");
}

async function openTissuePlot() {
  await openPath(lastTissue?.html_path, "biology-status");
}

async function loadMechanisticStatus() {
  try {
    const payload = await call("mechanistic_engine_status");
    const lines = [
      `SBML inspection: ${payload.inspection_available ? "available" : "unavailable"}`,
      `Execution engine: ${payload.engine} ${payload.version || "not installed"}`,
      payload.message,
      "Execution is independent reference-model evidence, not biological validation."
    ];
    setText("mechanistic-status", lines.join("\n"));
  } catch (error) {
    setText("mechanistic-status", errorMessage(error));
  }
}

async function inspectMechanisticModel() {
  const model = $("mechanistic-model").value.trim();
  if (!model) {
    setText("mechanistic-status", "Choose a local .xml or .sbml model first.");
    return;
  }
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("mechanistic-status", "Inspecting SBML structure without executing equations...");
  try {
    const payload = await call("inspect_mechanistic_model", { model });
    const summary = payload.summary || {};
    const counts = summary.counts || {};
    const warnings = Array.isArray(summary.warnings) && summary.warnings.length
      ? summary.warnings.map((warning) => `- ${warning}`).join("\n")
      : "- No structural inspection warnings.";
    setText(
      "mechanistic-status",
      [
        `Model: ${summary.model_name || summary.model_id || model}`,
        `SBML: Level ${summary.sbml_level ?? "?"}, version ${summary.sbml_version ?? "?"}`,
        `Readiness: ${summary.readiness_status}`,
        `Species: ${counts.species ?? 0}; reactions: ${counts.reactions ?? 0}; parameters: ${counts.parameters ?? 0}`,
        `Model units: ${pretty(summary.model_units || {})}`,
        `SHA-256: ${summary.sha256 || "n/a"}`,
        `Warnings:\n${warnings}`,
        "This is safe structural inspection, not full SBML schema or biological validation."
      ].join("\n")
    );
  } catch (error) {
    setText("mechanistic-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function runMechanisticModel() {
  const model = $("mechanistic-model").value.trim();
  if (!model) {
    setText("mechanistic-status", "Choose a local .xml or .sbml model first.");
    return;
  }
  const outputDir = joinPath($("output-dir").value.trim(), "mechanistic_reference");
  const variables = $("mechanistic-variables").value
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
  const sourceUrl = $("mechanistic-source-url").value.trim();
  const modelLicense = $("mechanistic-license").value.trim() || "NOASSERTION";
  const start = Number.parseFloat($("mechanistic-start").value || "0");
  const end = Number.parseFloat($("mechanistic-end").value || "1440");
  const points = Number.parseInt($("mechanistic-points").value || "289", 10);
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("mechanistic-status", "Executing independent SBML reference model through libRoadRunner...");
  try {
    const payload = await call("run_mechanistic_model", {
      request: {
        model,
        outputDir,
        start,
        end,
        points,
        variables,
        sourceUrl: sourceUrl || null,
        modelLicense
      }
    });
    lastMechanistic = payload;
    setText(
      "mechanistic-status",
      [
        `Reference run completed with ${payload.engine} ${payload.engine_version}.`,
        `Rows: ${payload.row_count}`,
        `Selections: ${(payload.selections || []).join(", ")}`,
        `Run folder: ${payload.run_dir}`,
        `Results: ${payload.results_csv}`,
        `Manifest: ${payload.manifest_json}`,
        "No unit conversion or automatic IINTS calibration was performed."
      ].join("\n")
    );
  } catch (error) {
    setText("mechanistic-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function openMechanisticFolder() {
  await openPath(lastMechanistic?.run_dir, "mechanistic-status");
}

async function openMechanisticReport() {
  await openPath(lastMechanistic?.report_md, "mechanistic-status");
}

async function openMechanisticResults() {
  await openPath(lastMechanistic?.results_csv, "mechanistic-status");
}

function warningLines(warnings) {
  return Array.isArray(warnings) && warnings.length
    ? warnings.map((warning) => `- ${warning}`).join("\n")
    : "- None reported by static inspection.";
}

async function loadCrossScaleStatus() {
  setText("cross-scale-status", "Checking optional academic engines...");
  try {
    const payload = await call("cross_scale_engine_status");
    const copasi = payload.copasi || {};
    const opencor = payload.opencor || {};
    const fmpy = payload.fmpy || {};
    setText(
      "cross-scale-status",
      [
        "Static inspection: COPASI, CellML, and FMU available without optional engines.",
        `CopasiSE: ${copasi.available ? "available" : "not found"}${copasi.path ? ` · ${copasi.path}` : ""}`,
        `OpenCOR: ${opencor.available ? "available" : "not found"}${opencor.version ? ` · ${opencor.version}` : ""}`,
        `FMPy: ${fmpy.available ? `available · ${fmpy.version || "unknown version"}` : "not installed"}`,
        "BindingDB: read-only HTTPS evidence connector; network required.",
        "No external result is coupled to patient parameters automatically."
      ].join("\n")
    );
  } catch (error) {
    setText("cross-scale-status", errorMessage(error));
  }
}

async function inspectCopasiModel() {
  const model = $("copasi-model").value.trim();
  if (!model) {
    setText("copasi-status", "Choose a local .cps model first.");
    return;
  }
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("copasi-status", "Inspecting COPASI tasks without executing them...");
  try {
    const payload = await call("inspect_copasi_model", { model });
    const summary = payload.summary || {};
    const tasks = Array.isArray(summary.tasks) ? summary.tasks : [];
    const taskLines = tasks.length
      ? tasks.map((task) => `- ${task.name || task.raw_type}: ${task.kind}; scheduled=${task.scheduled}; method=${task.method_name || "n/a"}`).join("\n")
      : "- No tasks found.";
    setText(
      "copasi-status",
      [
        `Model: ${summary.model_name || model}`,
        `Readiness: ${summary.readiness_status}`,
        `Sensitivity tasks: ${summary.sensitivity_task_count ?? 0}`,
        `Parameter-estimation tasks: ${summary.parameter_estimation_task_count ?? 0}`,
        `Scheduled tasks: ${summary.scheduled_task_count ?? 0}`,
        `SHA-256: ${summary.sha256 || "n/a"}`,
        `Tasks:\n${taskLines}`,
        `Warnings:\n${warningLines(summary.warnings)}`,
        "Task presence does not prove identifiability or convergence."
      ].join("\n")
    );
  } catch (error) {
    setText("copasi-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function runCopasiAnalysis() {
  const model = $("copasi-model").value.trim();
  if (!model) {
    setText("copasi-status", "Choose a local .cps model first.");
    return;
  }
  if (!$("copasi-consent").checked) {
    setText("copasi-status", "Review the configured tasks/data paths and tick the execution confirmation first.");
    return;
  }
  const outputDir = joinPath($("output-dir").value.trim(), "copasi");
  const task = $("copasi-task").value.trim();
  const timeoutSeconds = Number.parseInt($("copasi-timeout").value || "900", 10);
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("copasi-status", "Running the reviewed COPASI task in an evidence directory...");
  try {
    const payload = await call("run_copasi_analysis", {
      request: {
        model,
        outputDir,
        task: task || null,
        timeoutSeconds,
        allowExternalExecution: true
      }
    });
    lastCopasi = payload;
    setText(
      "copasi-status",
      [
        "COPASI analysis completed.",
        `Task: ${payload.selected_task || "task scheduled in model"}`,
        `Run folder: ${payload.run_dir}`,
        `Report: ${payload.report_txt}`,
        `Manifest: ${payload.manifest_json}`,
        "Review residuals, units, bounds, convergence, and profile-likelihood evidence before interpretation."
      ].join("\n")
    );
  } catch (error) {
    setText("copasi-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function inspectCellmlModel() {
  const model = $("cellml-model").value.trim();
  if (!model) {
    setText("cellml-status", "Choose a local .cellml or .xml model first.");
    return;
  }
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("cellml-status", "Inspecting CellML metadata without resolving imports...");
  try {
    const payload = await call("inspect_cellml_reference", { model });
    const summary = payload.summary || {};
    setText(
      "cellml-status",
      [
        `Model: ${summary.model_name || model}`,
        `CellML: ${summary.cellml_version || "unknown"}`,
        `Readiness: ${summary.readiness_status}`,
        `Components: ${summary.component_count ?? 0}; variables: ${summary.variable_count ?? 0}; MathML blocks: ${summary.math_block_count ?? 0}`,
        `Imports: ${(summary.imports || []).join(", ") || "none"}`,
        `SHA-256: ${summary.sha256 || "n/a"}`,
        `Warnings:\n${warningLines(summary.warnings)}`,
        "Static inspection does not execute equations or trust imported files."
      ].join("\n")
    );
  } catch (error) {
    setText("cellml-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function validateCellmlModel() {
  const model = $("cellml-model").value.trim();
  if (!model) {
    setText("cellml-status", "Choose a local .cellml or .xml model first.");
    return;
  }
  const outputDir = joinPath($("output-dir").value.trim(), "cellml");
  const timeoutSeconds = Number.parseInt($("cellml-timeout").value || "120", 10);
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("cellml-status", "Validating CellML through OpenCOR CellMLTools...");
  try {
    const payload = await call("validate_cellml_reference", {
      request: { model, outputDir, timeoutSeconds }
    });
    lastCellml = payload;
    setText(
      "cellml-status",
      [
        `OpenCOR validation result: ${payload.valid ? "valid" : "invalid or errors reported"}`,
        `Return code: ${payload.return_code}`,
        `Run folder: ${payload.run_dir}`,
        `Validation log: ${payload.validation_log}`,
        `Manifest: ${payload.manifest_json}`,
        "CellML validation does not establish biological or clinical validity."
      ].join("\n")
    );
  } catch (error) {
    setText("cellml-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function inspectFmiModel() {
  const model = $("fmi-model").value.trim();
  if (!model) {
    setText("fmi-status", "Choose a local .fmu first.");
    return;
  }
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("fmi-status", "Reading FMU archive metadata only; native code is not being loaded...");
  try {
    const payload = await call("inspect_fmu_model", { model });
    const summary = payload.summary || {};
    setText(
      "fmi-status",
      [
        `Model: ${summary.model_name || model}`,
        `FMI: ${summary.fmi_version || "unknown"}`,
        `Interfaces: ${(summary.interfaces || []).map((item) => item.type).join(", ") || "none"}`,
        `Variables: ${summary.variable_count ?? 0}`,
        `Platforms: ${(summary.platforms || []).join(", ") || "none"}`,
        `Native binaries: ${Boolean(summary.has_native_binaries)}`,
        `SHA-256: ${summary.sha256 || "n/a"}`,
        `Warnings:\n${warningLines(summary.warnings)}`,
        "Static inspection completed without loading FMU binaries."
      ].join("\n")
    );
  } catch (error) {
    setText("fmi-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function runFmiModel() {
  const model = $("fmi-model").value.trim();
  if (!model) {
    setText("fmi-status", "Choose a local .fmu first.");
    return;
  }
  if (!$("fmi-consent").checked) {
    setText("fmi-status", "Inspect the FMU and explicitly accept the native-code boundary before execution.");
    return;
  }
  const outputDir = joinPath($("output-dir").value.trim(), "fmi");
  const start = Number.parseFloat($("fmi-start").value || "0");
  const end = Number.parseFloat($("fmi-end").value || "60");
  const outputInterval = Number.parseFloat($("fmi-interval").value || "0.1");
  const timeoutSeconds = Number.parseInt($("fmi-timeout").value || "300", 10);
  const variables = $("fmi-variables").value.split(",").map((value) => value.trim()).filter(Boolean);
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("fmi-status", "Executing the explicitly trusted FMU through FMPy...");
  try {
    const payload = await call("run_fmi_model", {
      request: {
        model,
        outputDir,
        start,
        end,
        outputInterval,
        variables,
        timeoutSeconds,
        trustNativeCode: true
      }
    });
    lastFmi = payload;
    setText(
      "fmi-status",
      [
        `Trusted FMU run completed with ${payload.engine} ${payload.engine_version}.`,
        `Rows: ${payload.row_count}; columns: ${(payload.columns || []).join(", ")}`,
        `Run folder: ${payload.run_dir}`,
        `Results: ${payload.results_csv}`,
        `Manifest: ${payload.manifest_json}`,
        "Execution success is not bench validation and no result controls a real device."
      ].join("\n")
    );
  } catch (error) {
    setText("fmi-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function queryBindingEvidence() {
  const uniprot = $("binding-uniprot").value.trim().toUpperCase();
  const outputDir = joinPath($("output-dir").value.trim(), "bindingdb");
  const cutoffNm = Number.parseInt($("binding-cutoff").value || "10000", 10);
  const maxRecords = Number.parseInt($("binding-max-records").value || "5000", 10);
  if (!uniprot) {
    setText("binding-status", "Enter one UniProt accession first.");
    return;
  }
  if (runBusy || researchBusy || aiBusy) return;
  setResearchBusy(true);
  setText("binding-status", `Fetching measured BindingDB records for ${uniprot} over verified HTTPS...`);
  try {
    const payload = await call("query_bindingdb_evidence", {
      request: { uniprot, outputDir, cutoffNm, maxRecords, timeoutSeconds: 30 }
    });
    lastBinding = payload;
    setText(
      "binding-status",
      [
        `BindingDB query completed for ${payload.uniprot_accession}.`,
        `Cutoff: ${payload.cutoff_nm} nM; exported records: ${payload.record_count}`,
        `Truncated by local limit: ${payload.truncated}`,
        `CSV: ${payload.records_csv}`,
        `Evidence JSON: ${payload.evidence_json}`,
        "Ki, Kd, IC50, AlphaFold confidence, and in-vivo effects remain separate evidence types."
      ].join("\n")
    );
  } catch (error) {
    setText("binding-status", errorMessage(error));
  } finally {
    setResearchBusy(false);
  }
}

async function openCopasiBundle() {
  await openPath(lastCopasi?.run_dir, "copasi-status");
}

async function openCellmlBundle() {
  await openPath(lastCellml?.run_dir, "cellml-status");
}

async function openFmiBundle() {
  await openPath(lastFmi?.run_dir, "fmi-status");
}

async function openFmiResults() {
  await openPath(lastFmi?.results_csv, "fmi-status");
}

async function openBindingBundle() {
  await openPath(lastBinding?.output_dir, "binding-status");
}

async function openBindingCsv() {
  await openPath(lastBinding?.records_csv, "binding-status");
}

function setDisabled(id, disabled) {
  const element = $(id);
  if (element) element.disabled = Boolean(disabled);
}

function pathHasExtension(path, extensions) {
  const value = String(path || "").trim().toLowerCase();
  return extensions.some((extension) => value.endsWith(`.${extension.toLowerCase()}`));
}

function refreshActionAvailability() {
  const operationBusy = runBusy || researchBusy || aiBusy;
  const outputDir = $("output-dir").value.trim();
  const seed = seedInputValue("seed");
  const seedValid = Number.isInteger(seed) && seed >= 0 && seed <= 2147483647;
  const csv = $("csv-path").value.trim();
  const csvValid = pathHasExtension(csv, ["csv"]);
  const aiQuestionValid = Boolean($("ai-question").value.trim());
  const academicRun = $("academic-run-dir").value.trim()
    || lastRun?.output_dir
    || parentPath(lastPreview?.csv_path || csv);
  const mechanisticModel = $("mechanistic-model").value.trim();
  const copasiModel = $("copasi-model").value.trim();
  const cellmlModel = $("cellml-model").value.trim();
  const fmiModel = $("fmi-model").value.trim();
  const mechanisticValid = pathHasExtension(mechanisticModel, ["xml", "sbml"]);
  const copasiValid = pathHasExtension(copasiModel, ["cps"]);
  const cellmlValid = pathHasExtension(cellmlModel, ["cellml", "xml"]);
  const fmiValid = pathHasExtension(fmiModel, ["fmu"]);

  setDisabled("run-btn", runBusy || researchBusy || aiBusy || !engineCompatible || !selectedWorkflow || !outputDir || !seedValid);
  setDisabled("resume-result-btn", runBusy || !recentRuns.some(entryHasExistingCsv));
  setDisabled("new-run-btn", runBusy);
  setDisabled("result-folder-btn", previewBusy || !lastRun?.output_dir);
  for (const id of ["output-dir", "seed", "run-auto-prepare", "run-auto-ai", "settings-save-btn", "settings-reset-btn"]) setDisabled(id, runBusy);
  setDisabled("run-auto-prepare", runBusy || !supportsAutoPreparation);
  setDisabled("run-auto-ai", runBusy || !supportsAutoPreparation);
  document.querySelectorAll(".history-list button").forEach((button) => { button.disabled = runBusy; });
  setDisabled("run-cancel-btn", !runBusy || !activeWorkflowJob);
  setDisabled("refresh-btn", runBusy);
  setDisabled("history-btn", runBusy || !outputDir);
  setDisabled("output-browse-btn", runBusy);
  setDisabled("preview-btn", runBusy || previewBusy || !csvValid);
  setDisabled("csv-browse-btn", runBusy);
  setDisabled("open-csv-btn", runBusy || !csvValid);
  setDisabled("mdmp-btn", runBusy || !csvValid);
  setDisabled("open-run-folder-btn", runBusy || previewBusy || !lastRun?.output_dir);
  setDisabled("open-report-btn", runBusy || previewBusy || !lastRun?.report_pdf);
  setDisabled("open-certificate-btn", runBusy || !lastMdmp?.certificate_path);
  setDisabled("academic-export-btn", runBusy || previewBusy || !academicRun);
  setDisabled("academic-run-browse-btn", runBusy);
  setDisabled("academic-open-metadata-btn", !lastAcademicBundle?.ro_crate_metadata);
  setDisabled("academic-open-audit-btn", !lastAcademicBundle?.audit_json);
  setDisabled("academic-open-guide-btn", !lastAcademicBundle?.readme_md);
  setDisabled("portfolio-open-btn", !lastScientificPortfolio?.index_html_path);
  setDisabled("portfolio-manifest-btn", !lastScientificPortfolio?.manifest_json_path);
  setDisabled("portfolio-reveal-btn", !lastScientificPortfolio?.output_dir);
  setDisabled("ai-ask-btn", aiBusy || runBusy || researchBusy || previewBusy || !aiQuestionValid);
  setDisabled("medgemma-explain-btn", medgemmaBusy || aiBusy || runBusy || previewBusy || !csvValid);
  if ($("medgemma-explain-btn")) {
    const nl = ($("medgemma-lang")?.value || "nl") === "nl";
    $("medgemma-explain-btn").textContent = medgemmaBusy
      ? (nl ? "MedGemma 2 verwoordt..." : "MedGemma 2 explaining...")
      : (nl ? "Verklaar met MedGemma 2" : "Explain with MedGemma 2");
  }
  $("ai-ask-btn").textContent = aiBusy
    ? "Analyzing..."
    : csvValid
      ? "Analyze loaded result"
      : "Ask local AI without result";

  for (const id of [
    "mechanistic-model-browse-btn",
    "copasi-model-browse-btn",
    "cellml-model-browse-btn",
    "fmi-model-browse-btn"
  ]) {
    setDisabled(id, operationBusy);
  }
  setDisabled("molecule-refresh-btn", operationBusy);
  setDisabled("open-structural-folder-btn", operationBusy || !outputDir);
  setDisabled("molecule-viewer-reset-btn", !moleculeViewer.molecule);
  setDisabled("molecule-viewer-rotate-btn", !moleculeViewer.molecule);
  document.querySelectorAll("#molecule-list button[data-unavailable]").forEach((button) => {
    button.disabled = operationBusy || button.dataset.unavailable === "true";
  });
  setDisabled("genomics-run-btn", operationBusy);
  setDisabled("genomics-open-btn", operationBusy || !lastGenomics?.html_path);
  setDisabled("tissue-run-btn", operationBusy);
  setDisabled("tissue-open-btn", operationBusy || !lastTissue?.html_path);
  setDisabled("mechanistic-status-btn", operationBusy);
  setDisabled("mechanistic-inspect-btn", operationBusy || !mechanisticValid);
  setDisabled("mechanistic-run-btn", operationBusy || !mechanisticValid || !outputDir);
  setDisabled("mechanistic-open-folder-btn", operationBusy || !lastMechanistic?.run_dir);
  setDisabled("mechanistic-open-report-btn", operationBusy || !lastMechanistic?.report_md);
  setDisabled("mechanistic-open-results-btn", operationBusy || !lastMechanistic?.results_csv);
  setDisabled("cross-scale-status-btn", operationBusy);
  setDisabled("copasi-inspect-btn", operationBusy || !copasiValid);
  setDisabled("copasi-run-btn", operationBusy || !copasiValid || !outputDir || !$("copasi-consent").checked);
  setDisabled("copasi-open-btn", operationBusy || !lastCopasi?.run_dir);
  setDisabled("cellml-inspect-btn", operationBusy || !cellmlValid);
  setDisabled("cellml-validate-btn", operationBusy || !cellmlValid || !outputDir);
  setDisabled("cellml-open-btn", operationBusy || !lastCellml?.run_dir);
  setDisabled("fmi-inspect-btn", operationBusy || !fmiValid);
  setDisabled("fmi-run-btn", operationBusy || !fmiValid || !outputDir || !$("fmi-consent").checked);
  setDisabled("fmi-open-btn", operationBusy || !lastFmi?.run_dir);
  setDisabled("fmi-results-btn", operationBusy || !lastFmi?.results_csv);
  setDisabled("binding-query-btn", operationBusy || !$("binding-uniprot").value.trim() || !outputDir);
  setDisabled("binding-open-btn", operationBusy || !lastBinding?.output_dir);
  setDisabled("binding-csv-btn", operationBusy || !lastBinding?.records_csv);
  setDisabled("foundation-glucofm-pretrain-btn", operationBusy || !engineCompatible || !$("foundation-glucofm-train-source").value.trim() || !$("foundation-glucofm-train-output").value.trim());
  setDisabled("foundation-glucofm-btn", operationBusy || !engineCompatible || !$("foundation-glucofm-csv").value.trim() || !$("foundation-glucofm-checkpoint").value.trim());
  setDisabled("foundation-arena-btn", operationBusy || !engineCompatible || !foundationArenaResultFiles.length);
  refreshForecastingActionAvailability(operationBusy);
}

function setBusy(isBusy) {
  runBusy = Boolean(isBusy);
  document.documentElement.classList.toggle("run-busy", runBusy);
  $("run-btn").textContent = runBusy ? "Preparing experiment..." : "Run and prepare results";
  $("run-progress-panel").setAttribute("aria-busy", String(runBusy));
  refreshActionAvailability();
}

function setResearchBusy(isBusy) {
  researchBusy = Boolean(isBusy);
  document.documentElement.classList.toggle("research-busy", researchBusy);
  $("run-progress-panel").setAttribute("aria-busy", String(runBusy));
  refreshActionAvailability();
}

function initializeFormState() {
  $("output-dir").addEventListener("change", () => { if (engineCompatible && $("output-dir").value.trim()) void loadHistory(); });
  $("output-dir").addEventListener("input", () => {
    historyRequestId += 1;
    recentRuns = [];
    renderHistory([]);
    renderRecentRuns();
    $("output-dir").setAttribute("aria-invalid", String(!$("output-dir").value.trim()));
    refreshActionAvailability();
  });
  $("seed").addEventListener("input", () => {
    const seed = seedInputValue("seed");
    $("seed").setAttribute(
      "aria-invalid",
      String(!Number.isInteger(seed) || seed < 0 || seed > 2147483647)
    );
    refreshActionAvailability();
  });
  $("csv-path").addEventListener("input", () => {
    previewRequestId += 1;
    previewBusy = false;
    const value = $("csv-path").value.trim();
    $("csv-path").setAttribute("aria-invalid", String(Boolean(value) && !pathHasExtension(value, ["csv"])));
    clearResultContext();
    refreshActionAvailability();
  });
  $("academic-run-dir").addEventListener("input", () => {
    lastAcademicBundle = null;
    refreshActionAvailability();
  });
  $("portfolio-output-dir").addEventListener("input", () => {
    lastScientificPortfolio = null;
    setText("portfolio-status", "No evidence dossier generated for this selected folder yet.");
    refreshActionAvailability();
  });
  $("mechanistic-model").addEventListener("input", () => {
    const value = $("mechanistic-model").value.trim();
    $("mechanistic-model").setAttribute(
      "aria-invalid",
      String(Boolean(value) && !pathHasExtension(value, ["xml", "sbml"]))
    );
    lastMechanistic = null;
    refreshActionAvailability();
  });
  $("copasi-model").addEventListener("input", () => {
    const value = $("copasi-model").value.trim();
    $("copasi-model").setAttribute(
      "aria-invalid",
      String(Boolean(value) && !pathHasExtension(value, ["cps"]))
    );
    lastCopasi = null;
    refreshActionAvailability();
  });
  $("cellml-model").addEventListener("input", () => {
    const value = $("cellml-model").value.trim();
    $("cellml-model").setAttribute(
      "aria-invalid",
      String(Boolean(value) && !pathHasExtension(value, ["cellml", "xml"]))
    );
    lastCellml = null;
    refreshActionAvailability();
  });
  $("fmi-model").addEventListener("input", () => {
    const value = $("fmi-model").value.trim();
    $("fmi-model").setAttribute(
      "aria-invalid",
      String(Boolean(value) && !pathHasExtension(value, ["fmu"]))
    );
    lastFmi = null;
    refreshActionAvailability();
  });
  for (const id of ["copasi-consent", "fmi-consent", "binding-uniprot"]) {
    $(id).addEventListener("input", refreshActionAvailability);
    $(id).addEventListener("change", refreshActionAvailability);
  }
}

function initializeMoleculeViewer() {
  const canvas = $("molecule-viewer-canvas");
  canvas.addEventListener("pointerdown", (event) => {
    if (!moleculeViewer.molecule) return;
    moleculeViewer.dragging = true;
    moleculeViewer.pointerX = event.clientX;
    moleculeViewer.pointerY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("is-dragging");
    setMoleculeAutoRotate(false);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!moleculeViewer.dragging) return;
    const deltaX = event.clientX - moleculeViewer.pointerX;
    const deltaY = event.clientY - moleculeViewer.pointerY;
    moleculeViewer.pointerX = event.clientX;
    moleculeViewer.pointerY = event.clientY;
    moleculeViewer.rotationY += deltaX * 0.01;
    moleculeViewer.rotationX = Math.max(
      -Math.PI / 2,
      Math.min(Math.PI / 2, moleculeViewer.rotationX + deltaY * 0.01)
    );
    drawMoleculeViewer();
  });
  const stopDragging = (event) => {
    moleculeViewer.dragging = false;
    canvas.classList.remove("is-dragging");
    if (canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
  };
  canvas.addEventListener("pointerup", stopDragging);
  canvas.addEventListener("pointercancel", stopDragging);
  canvas.addEventListener("wheel", (event) => {
    if (!moleculeViewer.molecule) return;
    event.preventDefault();
    const factor = event.deltaY > 0 ? 0.9 : 1.1;
    moleculeViewer.zoom = Math.max(0.45, Math.min(3.5, moleculeViewer.zoom * factor));
    drawMoleculeViewer();
  }, { passive: false });
  canvas.addEventListener("keydown", (event) => {
    if (!moleculeViewer.molecule) return;
    const rotationStep = 0.08;
    if (event.key === "ArrowLeft") moleculeViewer.rotationY -= rotationStep;
    else if (event.key === "ArrowRight") moleculeViewer.rotationY += rotationStep;
    else if (event.key === "ArrowUp") moleculeViewer.rotationX -= rotationStep;
    else if (event.key === "ArrowDown") moleculeViewer.rotationX += rotationStep;
    else if (event.key === "+" || event.key === "=") {
      moleculeViewer.zoom = Math.min(3.5, moleculeViewer.zoom * 1.1);
    } else if (event.key === "-" || event.key === "_") {
      moleculeViewer.zoom = Math.max(0.45, moleculeViewer.zoom * 0.9);
    } else if (event.key === "0") {
      resetMoleculeViewer();
      event.preventDefault();
      return;
    } else if (event.key === "Escape") {
      closeMoleculeViewer();
      event.preventDefault();
      return;
    } else {
      return;
    }
    event.preventDefault();
    drawMoleculeViewer();
  });

  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(() => drawMoleculeViewer());
    observer.observe(canvas);
  } else {
    window.addEventListener("resize", drawMoleculeViewer);
  }
}

function initializeKeyboardShortcuts() {
  const orderedViews = [
    "overview",
    "run",
    "results",
    "reproducibility",
    "forecasting",
    "ai",
    "foundation",
    "research",
    "eucys"
  ];
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !$("command-palette-backdrop").hidden) {
      event.preventDefault();
      closeCommandPalette();
      return;
    }
    if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
    const lower = event.key.toLowerCase();
    // AZERTY number-row keys report symbols (for example ç) without Shift.
    // Keep the advertised Ctrl+1..9 workspace shortcuts usable on that layout.
    const digit = /^[1-9]$/.test(event.key) ? Number(event.key)
      : /^Digit[1-9]$/.test(event.code || "") ? Number(event.code.slice(-1)) : 0;
    if (lower === "k") {
      event.preventDefault();
      if ($("command-palette-backdrop").hidden) openCommandPalette();
      else closeCommandPalette();
    } else if (event.key === ",") {
      event.preventDefault();
      setActiveView("settings");
      $("settings-output-dir").focus();
    } else if (lower === "o") {
      event.preventDefault();
      setActiveView("results");
      void chooseResultsCsv();
    } else if (digit) {
      const targetView = orderedViews[digit - 1];
      if (targetView) {
        event.preventDefault();
        setActiveView(targetView);
      }
    }
  });
}

function firstIndex(columns, candidates) {
  const lower = columns.map((column) => String(column).toLowerCase());
  for (const candidate of candidates) {
    const index = lower.indexOf(candidate.toLowerCase());
    if (index >= 0) return index;
  }
  return -1;
}

function parentPath(path) {
  const value = String(path || "").trim().replace(/[\\/]+$/, "");
  if (!value) return "";
  const separatorIndex = Math.max(value.lastIndexOf("/"), value.lastIndexOf("\\"));
  if (separatorIndex === 0) return value[0];
  if (separatorIndex === 2 && value[1] === ":") return value.slice(0, 3);
  return separatorIndex > 0 ? value.slice(0, separatorIndex) : "";
}

function joinPath(base, child) {
  const root = String(base || "").trim().replace(/[\\/]+$/, "");
  if (!root) return child;
  const separator = root.includes("\\") && !root.includes("/") ? "\\" : "/";
  return `${root}${separator}${child}`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function svgText(x, y, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "text");
  node.setAttribute("x", String(x));
  node.setAttribute("y", String(y));
  node.setAttribute("fill", "#607080");
  node.setAttribute("font-size", "12");
  node.textContent = text;
  return node;
}

function svgLine(x1, y1, x2, y2, stroke, width, dash = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "line");
  node.setAttribute("x1", String(x1));
  node.setAttribute("y1", String(y1));
  node.setAttribute("x2", String(x2));
  node.setAttribute("y2", String(y2));
  node.setAttribute("stroke", stroke);
  node.setAttribute("stroke-width", String(width));
  if (dash) node.setAttribute("stroke-dasharray", dash);
  return node;
}

function svgRect(x, y, width, height, fill, opacity) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  node.setAttribute("x", String(x));
  node.setAttribute("y", String(y));
  node.setAttribute("width", String(width));
  node.setAttribute("height", String(height));
  node.setAttribute("fill", fill);
  node.setAttribute("opacity", String(opacity));
  return node;
}

// --- Compartment model viewer -------------------------------------------
// The diagram is built from the schema the run itself exported. Nothing about
// the physiology is re-implemented here: every number drawn is a value the
// simulator computed and wrote to results.csv.

const SVG_NS = "http://www.w3.org/2000/svg";

// Anatomical left-to-right ordering. Sites absent from a model's schema are
// simply skipped, so the same layout serves any backend that declares sites.
const COMPARTMENT_SITE_ORDER = ["gut", "subcutaneous", "plasma", "periphery", "signal"];
const COMPARTMENT_SITE_LABELS = {
  gut: "Gut",
  subcutaneous: "Subcutaneous",
  plasma: "Plasma",
  periphery: "Periphery",
  signal: "Signals",
};

let compartmentTimeline = null;

function compartmentRange(series) {
  let low = Infinity;
  let high = -Infinity;
  for (const value of series) {
    if (!Number.isFinite(value)) continue;
    if (value < low) low = value;
    if (value > high) high = value;
  }
  if (!Number.isFinite(low)) return null;
  return { low, high };
}

function formatCompartmentValue(value) {
  const magnitude = Math.abs(value);
  if (magnitude === 0) return "0";
  if (magnitude >= 1000 || magnitude < 0.001) return value.toExponential(2);
  if (magnitude >= 10) return value.toFixed(1);
  if (magnitude >= 1) return value.toFixed(2);
  return value.toFixed(4);
}

function svgNode(name, attributes) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

function compartmentIsVisible(compartment, showSignals) {
  if (showSignals) return true;
  // Effect and legacy states are not amounts of a substance; hiding them by
  // default keeps the initial view to actual contents.
  return compartment.kind === "pool" || compartment.kind === "concentration";
}

// Moves `centre` out to the border of its 104x40 node box, along the line
// towards `towards`, plus a small gap so the arrowhead is drawn in open space
// instead of underneath the box. Returns the centre unchanged for a degenerate
// direction, which keeps the caller's zero-length guard meaningful.
function trimToBox(centre, towards, halfWidth = 52, halfHeight = 20, gap = 7) {
  const dx = towards.x - centre.x;
  const dy = towards.y - centre.y;
  const length = Math.hypot(dx, dy);
  if (!Number.isFinite(length) || length < 1) return centre;
  const scale = Math.min(
    Math.abs(dx) > 0.001 ? (halfWidth + gap) / Math.abs(dx) : Infinity,
    Math.abs(dy) > 0.001 ? (halfHeight + gap) / Math.abs(dy) : Infinity
  );
  // Never overshoot the far endpoint: for boxes closer than their own border
  // the arrow would otherwise flip direction.
  const t = Math.min(scale, 0.45);
  return { x: centre.x + dx * t, y: centre.y + dy * t };
}

function layoutCompartments(compartments) {
  const bySite = new Map();
  for (const compartment of compartments) {
    const site = COMPARTMENT_SITE_ORDER.includes(compartment.site) ? compartment.site : "signal";
    if (!bySite.has(site)) bySite.set(site, []);
    bySite.get(site).push(compartment);
  }
  const sites = COMPARTMENT_SITE_ORDER.filter((site) => bySite.has(site));
  const positions = new Map();
  const columnWidth = 760 / Math.max(sites.length, 1);
  sites.forEach((site, columnIndex) => {
    const column = bySite.get(site);
    const centreX = columnWidth * (columnIndex + 0.5);
    const spacing = 320 / Math.max(column.length, 1);
    column.forEach((compartment, rowIndex) => {
      positions.set(compartment.key, {
        x: centreX,
        y: 70 + spacing * (rowIndex + 0.5),
        site,
        compartment,
      });
    });
  });
  return { positions, sites, columnWidth };
}

function renderCompartmentDiagram() {
  const diagram = $("compartment-diagram");
  const timeline = compartmentTimeline;
  if (!diagram || !timeline || !timeline.available) return;

  const showSignals = $("compartment-show-signals").checked;
  const index = Number($("compartment-time").value) || 0;
  const compartments = (timeline.schema.compartments || []).filter((compartment) =>
    compartmentIsVisible(compartment, showSignals)
  );
  const visibleKeys = new Set(compartments.map((compartment) => compartment.key));
  const { positions, sites, columnWidth } = layoutCompartments(compartments);

  diagram.replaceChildren();
  const defs = svgNode("defs", {});
  for (const [id, colour] of [
    ["compartment-arrow", "#3f6f9f"],
    ["compartment-arrow-weak", "#b8c4cf"],
  ]) {
    const marker = svgNode("marker", {
      id,
      viewBox: "0 0 10 10",
      refX: 9,
      refY: 5,
      // Fixed size in user units. The SVG default scales the head with stroke
      // width, which lets the thickest flux draw a head wide enough to cover
      // the box it points at; thickness alone carries the magnitude.
      markerUnits: "userSpaceOnUse",
      markerWidth: 9,
      markerHeight: 9,
      orient: "auto-start-reverse",
    });
    marker.appendChild(svgNode("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: colour }));
    defs.appendChild(marker);
  }
  diagram.appendChild(defs);

  sites.forEach((site, columnIndex) => {
    diagram.appendChild(
      svgText(columnWidth * columnIndex + 12, 28, COMPARTMENT_SITE_LABELS[site] || site)
    );
  });

  // Several boundary fluxes can share one compartment -- plasma glucose has
  // production, uptake, renal clearance, exercise and dawn terms. Give each a
  // slot along the box edge, otherwise they are drawn on top of one another
  // and read as a single flux.
  const boundarySlots = new Map();
  const boundaryCounts = new Map();
  for (const flux of timeline.schema.fluxes || []) {
    if (!timeline.fluxes[flux.key]) continue;
    if (flux.source && flux.target) continue;
    const key = flux.source || flux.target;
    if (!positions.has(key)) continue;
    boundarySlots.set(flux.key, boundaryCounts.get(key) || 0);
    boundaryCounts.set(key, (boundaryCounts.get(key) || 0) + 1);
  }

  // Fluxes first, so node boxes are drawn over the arrow ends.
  let hiddenEndpointFluxes = 0;
  for (const flux of timeline.schema.fluxes || []) {
    const series = timeline.fluxes[flux.key];
    if (!series) continue; // declared but not numerically recorded
    const rate = series[index];
    if (!Number.isFinite(rate)) continue;
    const extreme = timeline.flux_extremes[flux.key] || [0, 0];
    const scale = Math.max(Math.abs(extreme[0]), Math.abs(extreme[1]));
    const strength = scale > 0 ? Math.abs(rate) / scale : 0;
    const source = positions.get(flux.source);
    const target = positions.get(flux.target);
    // One or both endpoints belong to a state the user has hidden.
    if (flux.source && flux.target && (!source || !target)) {
      hiddenEndpointFluxes += 1;
      continue;
    }
    if (!source && !target) {
      hiddenEndpointFluxes += 1;
      continue;
    }

    // A flux with only one endpoint inside the patient crosses the boundary:
    // an infusion, an elimination, or a production term. It gets a stub that
    // starts or ends outside the box, never a line between the same point.
    const boundary = !flux.source || !flux.target;
    const anchor = source || target;
    const slotCount = boundary ? boundaryCounts.get(flux.source || flux.target) || 1 : 1;
    const slot = boundary ? boundarySlots.get(flux.key) || 0 : 0;
    // Slots spread across the box width, so each boundary flux leaves the box
    // at its own point on the edge.
    const slotX = anchor.x + (slotCount > 1 ? (slot - (slotCount - 1) / 2) * (88 / (slotCount - 1)) : 0);
    // Both stub endpoints are placed directly: just clear of the box edge on
    // the inside, and 33px further out. The 27 keeps the arrowhead of an
    // inbound flux clear of the box that is drawn over it.
    const direction = flux.source ? 1 : -1;
    const inside = { x: slotX, y: anchor.y + direction * 27 };
    const outside = { x: slotX, y: anchor.y + direction * 60 };
    let start = boundary ? (flux.source ? inside : outside) : { x: source.x, y: source.y };
    let end = boundary ? (flux.source ? outside : inside) : { x: target.x, y: target.y };
    // Only a box centre needs trimming; stub endpoints are already positioned.
    let startOnBox = !boundary;
    let endOnBox = !boundary;
    // A negative rate means the term runs the other way; the arrow is
    // reversed rather than clamped, so the direction stays truthful.
    if (rate < 0) {
      [start, end] = [end, start];
      [startOnBox, endOnBox] = [endOnBox, startOnBox];
    }
    // Node boxes are drawn over the arrows, so a line between two box centres
    // has both ends -- including its head -- hidden under a box, and the
    // direction becomes invisible. Pull each end back to the box border.
    if (startOnBox) start = trimToBox(start, end);
    if (endOnBox) end = trimToBox(end, start);

    const line = svgNode("line", {
      x1: start.x,
      y1: start.y,
      x2: end.x,
      y2: end.y,
      stroke: strength > 0.01 ? "#3f6f9f" : "#b8c4cf",
      "stroke-width": (0.8 + strength * 4.2).toFixed(2),
      "stroke-dasharray": boundary ? "4 3" : "",
      "marker-end": strength > 0.01 ? "url(#compartment-arrow)" : "url(#compartment-arrow-weak)",
      opacity: strength > 0.01 ? 0.9 : 0.35,
    });
    const title = svgNode("title", {});
    title.textContent =
      `${flux.label}: ${formatCompartmentValue(rate)} ${flux.unit}\n` +
      `${flux.rate_expression}\n${flux.provenance}` +
      (flux.description ? `\n${flux.description}` : "");
    line.appendChild(title);
    diagram.appendChild(line);
  }

  for (const [key, position] of positions) {
    const series = timeline.compartments[key] || [];
    const value = series[index];
    const range = compartmentRange(series);
    // Fill is normalised per compartment over the whole run: the states have
    // incompatible units, so a shared scale would be meaningless.
    const fraction =
      range && range.high > range.low && Number.isFinite(value)
        ? (value - range.low) / (range.high - range.low)
        : 0;
    const group = svgNode("g", {});
    group.appendChild(
      svgNode("rect", {
        x: position.x - 52,
        y: position.y - 20,
        width: 104,
        height: 40,
        rx: 8,
        fill: position.compartment.provenance === "extension" ? "#f2e9dc" : "#e7eef5",
        stroke: position.compartment.kind === "pool" ? "#3f6f9f" : "#7f8f9f",
        "stroke-width": 1.2,
        "stroke-dasharray": position.compartment.provenance === "extension" ? "3 2" : "",
      })
    );
    group.appendChild(
      svgNode("rect", {
        x: position.x - 52,
        y: position.y + 12,
        width: 104 * Math.max(0, Math.min(1, fraction)),
        height: 8,
        rx: 3,
        fill: "#3f6f9f",
        opacity: 0.75,
      })
    );
    const symbol = svgText(position.x - 44, position.y - 4, position.compartment.symbol);
    symbol.setAttribute("fill", "#22303c");
    symbol.setAttribute("font-size", "13");
    group.appendChild(symbol);
    const reading = svgText(
      position.x - 44,
      position.y + 9,
      Number.isFinite(value) ? formatCompartmentValue(value) : "n/a"
    );
    reading.setAttribute("font-size", "11");
    group.appendChild(reading);
    const title = svgNode("title", {});
    title.textContent =
      `${position.compartment.label}\n` +
      `${Number.isFinite(value) ? formatCompartmentValue(value) : "n/a"} ${position.compartment.unit}\n` +
      `${position.compartment.kind}, ${position.compartment.provenance}` +
      (range ? `\nrun range ${formatCompartmentValue(range.low)} to ${formatCompartmentValue(range.high)}` : "") +
      (position.compartment.description ? `\n${position.compartment.description}` : "");
    group.appendChild(title);
    diagram.appendChild(group);
  }

  const hidden = (timeline.schema.compartments || []).length - visibleKeys.size;
  const unrecorded = (timeline.schema.fluxes || []).filter(
    (flux) => !timeline.fluxes[flux.key]
  );
  const minutes = timeline.times[index];
  $("compartment-time-label").textContent =
    Number.isFinite(minutes) ? `${Math.round(minutes)} min` : `step ${index}`;
  $("compartment-caption").textContent =
    "Bar fill inside each box and arrow thickness are normalised per variable " +
    "over this run; the states carry incompatible units, so thicknesses are not " +
    "comparable between arrows. Arrow values are instantaneous rates at the end " +
    "of a step, not amounts transferred during it. Dashed boxes are project " +
    "extensions to the published model; dashed arrows cross the patient boundary." +
    (hidden > 0
      ? ` ${hidden} signal or effect states hidden` +
        (hiddenEndpointFluxes > 0
          ? `, along with ${hiddenEndpointFluxes} fluxes that touch them.`
          : ".")
      : "") +
    (unrecorded.length > 0
      ? ` Not drawn as a rate: ${unrecorded.map((flux) => flux.label).join(", ")}.`
      : "");
  renderCompartmentTable(index, compartments);
}

function renderCompartmentTable(index, compartments) {
  const table = $("compartment-table");
  if (!table) return;
  const rows = compartments
    .map((compartment) => {
      const value = (compartmentTimeline.compartments[compartment.key] || [])[index];
      return `<tr><td>${escapeHtml(compartment.symbol)}</td><td>${escapeHtml(
        compartment.label
      )}</td><td>${escapeHtml(
        Number.isFinite(value) ? formatCompartmentValue(value) : "n/a"
      )}</td><td>${escapeHtml(compartment.unit)}</td><td>${escapeHtml(
        compartment.provenance
      )}</td></tr>`;
    })
    .join("");
  table.innerHTML =
    "<thead><tr><th>State</th><th>Compartment</th><th>Value</th><th>Unit</th><th>Source</th></tr></thead>" +
    `<tbody>${rows}</tbody>`;
}

function digitalTwinModelTag(schema) {
  const modelKey = String(schema?.model_key || "").toLowerCase();
  const modelLabel = String(schema?.model_label || "Loaded model");
  let family = modelLabel.split(/[,(]/, 1)[0].trim() || "Loaded model";
  if (modelKey.includes("hovorka") || modelLabel.toLowerCase().includes("hovorka")) family = "Hovorka";
  if (modelKey.includes("bergman") || modelLabel.toLowerCase().includes("bergman")) family = "Bergman";
  const stateCount = Array.isArray(schema?.compartments) ? schema.compartments.length : 0;
  return `${family.toUpperCase()}${stateCount ? ` · ${stateCount} STATES` : ""}`;
}

function digitalTwinBounds() {
  const times = (compartmentTimeline?.times || []).filter(Number.isFinite);
  if (!times.length) return { minimum: 0, maximum: 0 };
  return {
    minimum: Math.min(...times),
    maximum: Math.max(...times)
  };
}

async function loadCompartmentTimeline(csv) {
  const requestId = previewRequestId;
  const viewer = $("compartment-viewer");
  try {
    const timeline = await call("compartment_timeline", { csv, maxPoints: 400 });
    if (requestId !== previewRequestId) return;
    compartmentTimeline = timeline;
    selectedTwinPart = null;
    $("digital-twin-card").hidden = true;
    if (!timeline.available) {
      viewer.hidden = true;
      setText("compartment-status", timeline.reason);
      setText("compartment-summary", "Not available for this run");
      return;
    }
    const slider = $("compartment-time");
    slider.max = String(Math.max(0, timeline.times.length - 1));
    slider.value = "0";
    viewer.hidden = false;
    setText(
      "compartment-status",
      `${timeline.schema.model_label}\n` +
        `${(timeline.schema.compartments || []).length} states, ` +
        `${Object.keys(timeline.fluxes).length} recorded fluxes, ` +
        `${timeline.times.length} of ${timeline.step_count} steps shown` +
        (timeline.stride > 1 ? ` (every ${timeline.stride}nd step)` : "")
    );
    setText("compartment-summary", timeline.schema.model_label);
    setText(
      "digital-twin-description",
      `Recorded pathways in ${timeline.schema.model_label}. This is a model map, not an anatomical reconstruction. Values snap to recorded samples; source and sink terms are not organ volumes.`
    );
    setText("digital-twin-model-label", digitalTwinModelTag(timeline.schema));
    $("digital-twin-illustration").setAttribute(
      "aria-label",
      `Recorded pathway map for ${timeline.schema.model_label}`
    );
    renderCompartmentDiagram();
    stopDigitalTwinPlayback();
    const bounds = digitalTwinBounds();
    digitalTwinMinutes = bounds.minimum;
    $("digital-twin-time").min = String(bounds.minimum);
    $("digital-twin-time").max = String(bounds.maximum);
    $("digital-twin-time").value = String(bounds.minimum);
    setText("digital-twin-time-label", `${Math.round(bounds.minimum)} min`);
    renderDigitalTwinDiagram();
  } catch (error) {
    if (requestId !== previewRequestId) return;
    compartmentTimeline = null;
    viewer.hidden = true;
    setText("compartment-status", errorMessage(error));
  }
}

$("compartment-time").addEventListener("input", renderCompartmentDiagram);
$("compartment-show-signals").addEventListener("change", renderCompartmentDiagram);

// Model-aware pathway map: all values and equations are read from the run.
const DIGITAL_TWIN_BASE_MINUTES_PER_SECOND = 24; // full 1440-minute run in ~60s at 1x
const DIGITAL_TWIN_TICK_MS = 100;
let digitalTwinPlaying = false;
let digitalTwinSpeed = 1;
let digitalTwinMinutes = 0;
let digitalTwinIntervalId = null;

function currentDigitalTwinMinutes() {
  const bounds = digitalTwinBounds();
  const value = Number($("digital-twin-time").value);
  if (!Number.isFinite(value)) return bounds.minimum;
  return nearestRecordedTime(compartmentTimeline?.times, Math.min(bounds.maximum, Math.max(bounds.minimum, value)));
}

function showDigitalTwinCard(html) {
  const card = $("digital-twin-card");
  card.innerHTML = html;
  card.hidden = false; // instant, per the app's global no-transition rule
}

function organCompartmentKeys(organConfig) {
  return (compartmentTimeline?.schema?.compartments || [])
    .filter((compartment) => compartment.site === organConfig.site && compartmentIsVisible(compartment, false))
    .map((compartment) => compartment.key);
}

function renderCompartmentCard(organLabel, compartmentKeys) {
  const rows = compartmentKeys.map((key) => {
    const schemaEntry = (compartmentTimeline?.schema?.compartments || []).find((c) => c.key === key);
    const series = compartmentTimeline?.compartments?.[key];
    const value = recordedTwinValue(series);
    return `<div>${escapeHtml(schemaEntry?.label || key)}: <strong>${Number.isFinite(value) ? value.toFixed(2) : "--"}</strong> ${escapeHtml(schemaEntry?.unit || "")}</div>`;
  });
  showDigitalTwinCard(`<h4>${escapeHtml(organLabel)}</h4>${rows.join("") || "<div>No separately stored state at this site in the loaded model. Inspect its recorded flux instead.</div>"}`);
}

function renderFluxCard(fluxKey, { isLiver = false } = {}) {
  const schemaEntry = (compartmentTimeline?.schema?.fluxes || []).find((f) => f.key === fluxKey);
  const series = compartmentTimeline?.fluxes?.[fluxKey];
  const value = recordedTwinValue(series);
  const equation = lookupEquation(compartmentTimeline?.schema || {}, fluxKey);
  showDigitalTwinCard(`
    <h4>${escapeHtml(schemaEntry?.label || fluxKey)}</h4>
    <div>${Number.isFinite(value) ? value.toFixed(3) : "--"} ${escapeHtml(schemaEntry?.unit || "")}</div>
    ${equation ? `<code>${escapeHtml(equation)}</code>` : ""}
    ${isLiver ? `<p>${escapeHtml(LIVER_CARD_CAPTION)}</p>` : ""}
  `);
}

let selectedTwinPart = null;

function recordedTwinValue(series) {
  const index = compartmentTimeline?.times?.indexOf(currentDigitalTwinMinutes()) ?? -1;
  const value = index >= 0 ? series?.[index] : null;
  return Number.isFinite(value) ? value : NaN;
}

function updateTwinSelection() {
  if (!selectedTwinPart || !compartmentTimeline) return;
  const binding = resolvePhysiologyBindings(compartmentTimeline.schema);
  const organ = ORGAN_LAYOUT.find((item) => item.id === selectedTwinPart);
  if (selectedTwinPart === "plasma") {
    renderCompartmentCard("Plasma states", organCompartmentKeys(organ));
  } else if (selectedTwinPart === "subcutaneous") {
    renderCompartmentCard("Subcutaneous insulin states", organCompartmentKeys(organ).filter((key) => {
      const state = compartmentTimeline.schema.compartments.find((c) => c.key === key);
      return /insulin/i.test(state?.label || "") || ["S1", "S2"].includes(key);
    }));
  } else if (binding[selectedTwinPart]) {
    renderFluxCard(binding[selectedTwinPart], { isLiver: selectedTwinPart === "liver" });
    if (selectedTwinPart === "gut") {
      const card = $("digital-twin-card");
      const heading = card.innerHTML;
      renderCompartmentCard("Gastrointestinal states", organCompartmentKeys(organ));
      card.innerHTML = heading + card.innerHTML;
    }
  } else {
    showDigitalTwinCard("<h4>Not represented as a recorded pathway</h4><p>The loaded model does not provide this channel. No value or organ mass is inferred.</p>");
  }
}

function renderDigitalTwinDiagram() {
  if (!compartmentTimeline?.available) return;
  const schema = compartmentTimeline.schema;
  const bindings = resolvePhysiologyBindings(schema);
  const glucose = recordedTwinValue(compartmentTimeline.plasma_glucose_mgdl);
  const isHypo = resolveHypoState(glucose);
  const sampleIndex = compartmentTimeline.times.indexOf(currentDigitalTwinMinutes());
  setText("digital-twin-time-label", `${currentDigitalTwinMinutes()} min · sample ${sampleIndex + 1}/${compartmentTimeline.times.length}`);

  for (const organ of ORGAN_LAYOUT) {
    const el = $(organ.elementId);
    el.style.stroke = organ.id === "plasma" && isHypo ? HYPO_VASCULAR_COLOR : organ.color;
    el.style.strokeWidth = "1.5";
    el.style.opacity = "1";
  }
  setText("twin-val-plasma", Number.isFinite(glucose) ? `${glucose.toFixed(1)} mg/dL` : "Not recorded");
  const plasmaInsulin = schema.compartments.find((c) => c.site === "plasma" && (c.key === "I" || c.label === "Plasma insulin"));
  const insulin = recordedTwinValue(compartmentTimeline.compartments?.[plasmaInsulin?.key]);
  setText("twin-note-plasma", Number.isFinite(insulin) ? `Insulin ${insulin.toFixed(2)} ${plasmaInsulin.unit}` : "Plasma insulin not recorded");
  for (const key of ["gut", "liver", "periphery", "subcutaneous"]) {
    const isDepot = key === "subcutaneous";
    const entries = isDepot ? schema.compartments : schema.fluxes;
    const entry = entries.find((item) => item.key === bindings[key]);
    const series = isDepot ? compartmentTimeline.compartments?.[entry?.key] : compartmentTimeline.fluxes?.[entry?.key];
    const value = recordedTwinValue(series);
    const label = Number.isFinite(value) ? `${Math.abs(value) >= 100000 ? value.toExponential(2) : value.toFixed(isDepot ? 1 : 2)} ${entry?.unit || ""}` : "Not recorded";
    setText(`twin-val-${key}`, label);
    const edge = $( `twin-edge-${key}` );
    const edgeValue = isDepot ? recordedTwinValue(compartmentTimeline.fluxes?.[bindings.insulinFlux]) : value;
    edge.setAttribute("visibility", Number.isFinite(edgeValue) ? "visible" : "hidden");
    edge.setAttribute("marker-end", edgeValue > 0 ? "url(#twin-arrow)" : "none");
    edge.setAttribute("marker-start", edgeValue < 0 ? "url(#twin-arrow)" : "none");
    edge.setAttribute("stroke-dasharray", edgeValue === 0 ? "3 3" : "none");
    edge.setAttribute("aria-label", `${isDepot ? "Insulin appearance" : entry?.label || key}: ${edgeValue < 0 ? "reverse" : edgeValue === 0 ? "zero" : "forward"} recorded flow`);
  }
  setText("twin-title-periphery", bindings.periphery === "glucose_uptake" ? "Glucose disappearance" : "Peripheral exchange");
  setText("twin-note-periphery", bindings.periphery === "glucose_uptake" ? "Lumped term; no separate tissue mass" : "Exchange is not total uptake");
  setText("twin-note-subcutaneous", bindings.subcutaneous ? `Depot ${bindings.subcutaneous}; not total IOB` : "No insulin depot recorded");
  const high = glucose > 180;
  const known = Number.isFinite(glucose);
  setText("twin-status-text", !known ? "Glucose not recorded" : isHypo ? "GLUCOSE BELOW 70 mg/dL" : high ? "GLUCOSE ABOVE 180 mg/dL" : "GLUCOSE IN 70–180 mg/dL");
  $("twin-status-bg").setAttribute("fill", isHypo ? "#fff2f1" : high ? "#fff8ef" : "#f3f6f5");
  $("twin-status-bg").setAttribute("stroke", "#b3c0c7");
  $("twin-status-dot").setAttribute("fill", !known ? "#6b7780" : isHypo ? "#b44238" : high ? "#a76620" : "#477164");
  const table = $("digital-twin-flux-table");
  table.innerHTML = "<thead><tr><th>Recorded term</th><th>Signed value</th><th>Unit</th><th>Source → target</th></tr></thead><tbody>" + schema.fluxes.filter((f) => f.recorded !== false && compartmentTimeline.fluxes?.[f.key]).map((f) => {
    const value = recordedTwinValue(compartmentTimeline.fluxes[f.key]);
    return `<tr><td>${escapeHtml(f.label)}</td><td>${Number.isFinite(value) ? value.toPrecision(5) : "Not recorded"}</td><td>${escapeHtml(f.unit)}</td><td>${escapeHtml(f.source || "boundary")} → ${escapeHtml(f.target || "boundary")}</td></tr>`;
  }).join("") + "</tbody>";
  updateTwinSelection();
}

for (const organ of ORGAN_LAYOUT) {
  const el = $(organ.elementId);
  const activate = () => { selectedTwinPart = organ.id; updateTwinSelection(); };
  el.addEventListener("click", activate);
  el.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    activate();
  });
}

function stopDigitalTwinPlayback() {
  digitalTwinPlaying = false;
  if (digitalTwinIntervalId !== null) {
    clearInterval(digitalTwinIntervalId);
    digitalTwinIntervalId = null;
  }
  const button = $("digital-twin-play-btn");
  button.dataset.playing = "false";
  button.textContent = "Play";
}

function tickDigitalTwinPlayback() {
  const bounds = digitalTwinBounds();
  const nextMinutes = digitalTwinMinutes + (DIGITAL_TWIN_TICK_MS / 1000) * DIGITAL_TWIN_BASE_MINUTES_PER_SECOND * digitalTwinSpeed;
  digitalTwinMinutes = Math.min(bounds.maximum, nextMinutes);
  $("digital-twin-time").value = String(Math.round(digitalTwinMinutes));
  setText("digital-twin-time-label", `${Math.round(digitalTwinMinutes)} min`);
  renderDigitalTwinDiagram();
  if (nextMinutes >= bounds.maximum) stopDigitalTwinPlayback(); // no auto-loop
}

function activateCompartmentMode(mode) {
  document.querySelectorAll("[data-compartment-mode]").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.compartmentMode === mode);
  });
  document.querySelectorAll("[data-compartment-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.compartmentPanel !== mode;
  });
  if (mode === "twin") {
    renderDigitalTwinDiagram();
  } else {
    stopDigitalTwinPlayback();
  }
}

document.querySelectorAll("[data-compartment-mode]").forEach((btn) => {
  btn.addEventListener("click", () => activateCompartmentMode(btn.dataset.compartmentMode));
});

$("digital-twin-time").addEventListener("input", (event) => {
  digitalTwinMinutes = Number(event.target.value) || 0;
  setText("digital-twin-time-label", `${Math.round(digitalTwinMinutes)} min`);
  renderDigitalTwinDiagram();
});

$("digital-twin-play-btn").addEventListener("click", () => {
  if (digitalTwinPlaying) {
    stopDigitalTwinPlayback();
    return;
  }
  const bounds = digitalTwinBounds();
  if (digitalTwinMinutes >= bounds.maximum) {
    digitalTwinMinutes = bounds.minimum; // restart, not a Play no-op at the end
    $("digital-twin-time").value = String(bounds.minimum);
    setText("digital-twin-time-label", `${Math.round(bounds.minimum)} min`);
  }
  digitalTwinPlaying = true;
  const button = $("digital-twin-play-btn");
  button.dataset.playing = "true";
  button.textContent = "Pause";
  digitalTwinIntervalId = setInterval(tickDigitalTwinPlayback, DIGITAL_TWIN_TICK_MS);
});

$("digital-twin-speed").addEventListener("change", (event) => {
  digitalTwinSpeed = Number(event.target.value) || 1;
});

$("run-btn").addEventListener("click", runSelectedWorkflow);
$("new-run-btn").addEventListener("click", () => setActiveView("run"));
$("resume-result-btn").addEventListener("click", () => {
  const latestValid = recentRuns.find(entryHasExistingCsv);
  if (latestValid) void openHistoryEntry(latestValid);
});
$("result-folder-btn").addEventListener("click", () => revealPath(lastRun?.output_dir, "results-status"));
$("result-ai-btn").addEventListener("click", () => {
  if ($("medgemma-results-studio") && $("csv-path")?.value.trim()) {
    $("medgemma-results-studio").scrollIntoView({ block: "start" });
    void explainResultsWithMedgemma();
  } else {
    setActiveView("ai");
  }
});
$("medgemma-explain-btn")?.addEventListener("click", explainResultsWithMedgemma);
$("medgemma-lang")?.addEventListener("change", () => {
  refreshActionAvailability();
  const csv = $("csv-path")?.value.trim();
  if (csv && !medgemmaBusy) void loadMedgemmaVisualDigest(csv);
});
$("result-package-btn").addEventListener("click", () => setActiveView("reproducibility"));
$("view-results-btn").addEventListener("click", async () => {
  setActiveView("results");
  await activateCompartmentMode("twin");
});
$("run-cancel-btn").addEventListener("click", cancelSelectedWorkflow);
$("guide-btn").addEventListener("click", openUserGuide);
$("settings-save-btn").addEventListener("click", saveWorkbenchSettings);
$("settings-reset-btn").addEventListener("click", resetWorkbenchSettings);
$("settings-output-browse-btn").addEventListener("click", chooseSettingsOutputFolder);
$("settings-guide-btn").addEventListener("click", openUserGuide);
$("settings-install-guide-btn").addEventListener("click", openInstallGuide);
$("settings-docs-btn").addEventListener("click", openDocsHome);
$("settings-website-btn").addEventListener("click", openProjectWebsite);
$("refresh-btn").addEventListener("click", loadWorkflows);
$("history-btn").addEventListener("click", loadHistory);
$("diagnostics-btn").addEventListener("click", runDiagnostics);
$("open-output-btn").addEventListener("click", openOutputFolder);
$("install-engine-btn").addEventListener("click", openSdkUpdateTerminal);
$("update-refresh-btn").addEventListener("click", refreshSoftwareVersions);
$("app-update-check-btn").addEventListener("click", checkForAppUpdate);
$("app-update-install-btn").addEventListener("click", installAppUpdate);
$("update-download-btn").addEventListener("click", openAppDownloads);
$("update-docs-btn").addEventListener("click", openUpdateDocs);
$("update-copy-btn").addEventListener("click", copyUpdateCommand);
$("update-terminal-btn").addEventListener("click", openSdkUpdateTerminal);
$("open-run-folder-btn").addEventListener("click", openLatestRunFolder);
$("open-report-btn").addEventListener("click", openLatestReport);
$("output-browse-btn").addEventListener("click", chooseRunOutputFolder);
$("preview-btn").addEventListener("click", previewCsv);
$("csv-browse-btn").addEventListener("click", chooseResultsCsv);
$("show-all-columns").addEventListener("change", () => {
  if (lastPreview) renderTable(lastPreview.columns || [], lastPreview.rows || []);
});
$("mdmp-btn").addEventListener("click", certifyMdmp);
$("open-csv-btn").addEventListener("click", openLoadedCsv);
$("open-certificate-btn").addEventListener("click", openLatestCertificate);
$("academic-export-btn").addEventListener("click", exportAcademicBundle);
$("academic-run-browse-btn").addEventListener("click", chooseAcademicRunFolder);
$("academic-open-metadata-btn").addEventListener("click", openAcademicMetadata);
$("academic-open-audit-btn").addEventListener("click", openAcademicAudit);
$("academic-open-guide-btn").addEventListener("click", openAcademicGuide);
$("ai-start-btn").addEventListener("click", startAi);
$("ai-check-btn").addEventListener("click", checkAi);
$("ai-models-btn").addEventListener("click", listAiModels);
$("ai-question").addEventListener("input", refreshActionAvailability);
$("ai-ask-btn").addEventListener("click", askAi);
$("molecule-refresh-btn").addEventListener("click", loadMolecules);
$("open-structural-folder-btn").addEventListener("click", openStructuralFolder);
$("molecule-viewer-reset-btn").addEventListener("click", resetMoleculeViewer);
$("molecule-viewer-rotate-btn").addEventListener("click", () => {
  setMoleculeAutoRotate(!moleculeViewer.autoRotate);
});
$("molecule-viewer-close-btn").addEventListener("click", closeMoleculeViewer);
$("genomics-run-btn").addEventListener("click", runGenomicsSimulation);
$("genomics-open-btn").addEventListener("click", openGenomicsPlot);
$("tissue-run-btn").addEventListener("click", runTissueStressTest);
$("tissue-open-btn").addEventListener("click", openTissuePlot);
$("mechanistic-status-btn").addEventListener("click", loadMechanisticStatus);
$("mechanistic-model-browse-btn").addEventListener("click", () => chooseResearchModel(
  "mechanistic-model",
  "mechanistic-model-browse-btn",
  "mechanistic-status",
  "Choose an SBML reference model",
  "SBML model",
  ["xml", "sbml"]
));
$("mechanistic-inspect-btn").addEventListener("click", inspectMechanisticModel);
$("mechanistic-run-btn").addEventListener("click", runMechanisticModel);
$("mechanistic-open-folder-btn").addEventListener("click", openMechanisticFolder);
$("mechanistic-open-report-btn").addEventListener("click", openMechanisticReport);
$("mechanistic-open-results-btn").addEventListener("click", openMechanisticResults);
$("cross-scale-status-btn").addEventListener("click", loadCrossScaleStatus);
$("copasi-model-browse-btn").addEventListener("click", () => chooseResearchModel(
  "copasi-model",
  "copasi-model-browse-btn",
  "copasi-status",
  "Choose a COPASI model",
  "COPASI model",
  ["cps"]
));
$("copasi-inspect-btn").addEventListener("click", inspectCopasiModel);
$("copasi-run-btn").addEventListener("click", runCopasiAnalysis);
$("copasi-open-btn").addEventListener("click", openCopasiBundle);
$("cellml-model-browse-btn").addEventListener("click", () => chooseResearchModel(
  "cellml-model",
  "cellml-model-browse-btn",
  "cellml-status",
  "Choose a CellML model",
  "CellML model",
  ["cellml", "xml"]
));
$("cellml-inspect-btn").addEventListener("click", inspectCellmlModel);
$("cellml-validate-btn").addEventListener("click", validateCellmlModel);
$("cellml-open-btn").addEventListener("click", openCellmlBundle);
$("fmi-model-browse-btn").addEventListener("click", () => chooseResearchModel(
  "fmi-model",
  "fmi-model-browse-btn",
  "fmi-status",
  "Choose a Functional Mock-up Unit",
  "FMI model",
  ["fmu"]
));
$("fmi-inspect-btn").addEventListener("click", inspectFmiModel);
$("fmi-run-btn").addEventListener("click", runFmiModel);
$("fmi-open-btn").addEventListener("click", openFmiBundle);
$("fmi-results-btn").addEventListener("click", openFmiResults);
$("binding-query-btn").addEventListener("click", queryBindingEvidence);
$("binding-open-btn").addEventListener("click", openBindingBundle);
$("binding-csv-btn").addEventListener("click", openBindingCsv);
$("evidence-refresh-btn").addEventListener("click", loadEvidenceConnectors);
$("evidence-search").addEventListener("input", () => renderEvidenceConnectors(evidenceConnectors));
$("evidence-level").addEventListener("change", () => renderEvidenceConnectors(evidenceConnectors));

// Foundation AI & Visualizer Logic
let activeChartTab = "glucofm";

const CHART_DESCRIPTIONS = {
  glucofm: {
    title: "IINTS GlucoFM v2 independent method reproduction",
    desc: "A mask-preserving 288-position daily grid is decomposed causally into state and event streams. Both streams use 24 one-hour patches; the fused token and pooled embedding dimension is 128. Official Google weights are not bundled."
  },
  embedding: {
    title: "Last checkpoint-backed embedding",
    desc: "The chart is populated only after a trained local checkpoint has processed a selected CGM CSV. The checkpoint SHA-256 and observed-grid coverage remain visible in the result log."
  },
  clarke: {
    title: "Clarke Error Grid Analysis (demonstration)",
    desc: "Clarke zone classification per Clarke et al. (Diabetes Care, 1987). The zone percentages shown on the chart are counted from the plotted pairs by the shared classifier in science.js. No paired evaluation data is loaded in the workbench yet, so the plotted pairs are a fixed-seed synthetic demonstration and the chart is labelled as such. ISO 15197 is a bench standard for glucose meters and does not apply to model predictions."
  }
};

// Real held-out evaluation output, produced by
// `research/export_desktop_evidence.py`. When the file is present the Clarke
// chart shows measured pairs; when it is absent the chart falls back to a
// clearly-labelled synthetic demonstration. It must never silently show
// generated data as if it were a result.
let forecastEvidence = null;
let forecastEvidenceState = "loading";

async function loadForecastEvidence() {
  try {
    const res = await fetch("./evidence/forecast_evidence.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    if (!payload?.pooled?.model?.zone_percentages || !payload?.scatter?.reference) {
      throw new Error("evidence file missing required fields");
    }
    forecastEvidence = payload;
    forecastEvidenceState = "ready";
  } catch (err) {
    forecastEvidence = null;
    forecastEvidenceState = "absent";
    console.info("No forecast evidence loaded; Clarke chart falls back to demo.", err);
  }
  if (activeChartTab === "clarke") renderFoundationChart("clarke");
}

loadForecastEvidence();

/*
 * Cross-fold evidence. The scatter above is one checkpoint on the two subjects
 * it held out; that is a demonstration of the method, not a measure of it. The
 * cross-fold file pools several checkpoints over their own held-out subjects
 * and puts a subject-level interval on every claim. When it is present the
 * panel text is qualified by it, so the app can never state a single-fold
 * advantage that the subject-level interval does not support.
 */
let crossfoldEvidence = null;
let crossfoldEvidenceState = "loading";

async function loadCrossfoldEvidence() {
  try {
    const res = await fetch("./evidence/crossfold_evidence.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    if (!payload?.paired_model_minus_persistence?.clarke_zone_a ||
        !payload?.primary_outcome_hypoglycemia_detection?.paired_model_minus_persistence) {
      throw new Error("cross-fold evidence missing required fields");
    }
    crossfoldEvidence = payload;
    crossfoldEvidenceState = "ready";
  } catch (err) {
    crossfoldEvidence = null;
    crossfoldEvidenceState = "absent";
    console.info("No cross-fold evidence loaded; panel text stays single-fold.", err);
  }
  if (activeChartTab === "clarke") renderFoundationChart("clarke");
}

loadCrossfoldEvidence();

/** Subject-level qualification of the single-fold numbers. Empty when absent. */
function crossfoldSentence() {
  if (crossfoldEvidenceState !== "ready") return "";
  const c = crossfoldEvidence;
  const za = c.paired_model_minus_persistence.clarke_zone_a;
  const hy = c.primary_outcome_hypoglycemia_detection;
  const hp = hy.paired_model_minus_persistence;
  const dyn = c.summary.model.directional.trend_dynamics;
  const zaVerdict = za.model_better_at_95pct
    ? "which excludes zero"
    : "which includes zero, so this advantage is not established";
  const hypoVerdict = hp.estimate < 0
    ? `the model detects ${Math.abs(hp.estimate).toFixed(1)} percentage points FEWER ` +
      `hypoglycemic windows than carrying the last reading forward ` +
      `(95% CI ${hp.ci_low.toFixed(1)} to ${hp.ci_high.toFixed(1)})`
    : `the model detects ${hp.estimate.toFixed(1)} percentage points more hypoglycemic ` +
      `windows than the baseline (95% CI ${hp.ci_low.toFixed(1)} to ${hp.ci_high.toFixed(1)})`;
  const flat = dyn.flat_forecast
    ? ` The forecast reproduces only ${(dyn.rate_attenuation * 100).toFixed(0)}% of the ` +
      `observed rate-of-change spread, so it carries level information but little trend.`
    : "";
  return (
    ` Across ${c.folds.length} folds covering ${c.n_subjects} held-out subjects, the ` +
    `paired Zone A advantage over the baseline is ${za.estimate >= 0 ? "+" : ""}` +
    `${za.estimate.toFixed(1)} points (95% CI ${za.ci_low.toFixed(1)} to ` +
    `${za.ci_high.toFixed(1)}), ${zaVerdict}. On the primary safety outcome, ` +
    `${hypoVerdict}.${flat}`
  );
}

/** Description text for the Clarke tab, derived from the evidence provenance. */
function clarkeDescription() {
  if (forecastEvidenceState !== "ready") return CHART_DESCRIPTIONS.clarke.desc;
  const p = forecastEvidence.provenance;
  const m = forecastEvidence.pooled.model;
  const b = forecastEvidence.pooled.persistence;
  const sl = forecastEvidence.subject_level_zone_a;
  const meal = p.meal_announcement_minutes
    ? ` Meals are announced ${p.meal_announcement_minutes} min ahead, which is information the model receives about the near future.`
    : "";
  return (
    `Clarke zone classification (Clarke et al., 1987) of ${m.n_pairs.toLocaleString()} forecast ` +
    `endpoints at a ${p.horizon_minutes}-minute horizon, on subjects ${(p.test_subjects || []).join(" and ")} — ` +
    `held out of both training and model selection. ` +
    `Model: ${m.zone_percentages.A.toFixed(1)}% Zone A, MAE ${m.mae.toFixed(1)} mg/dL. ` +
    `Carrying the last reading forward: ${b.zone_percentages.A.toFixed(1)}% Zone A, MAE ${b.mae.toFixed(1)} mg/dL. ` +
    `Zone A ranges from ${sl.min.toFixed(1)}% to ${sl.max.toFixed(1)}% across only ${sl.n_subjects} subjects, ` +
    `so the pooled figure is far more precise than the evidence warrants.${meal}` +
    crossfoldSentence()
  );
}

function renderFoundationChart(tab) {
  activeChartTab = tab;
  const canvas = $("foundation-chart-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const info = CHART_DESCRIPTIONS[tab] || CHART_DESCRIPTIONS.glucofm;
  let title = info.title;
  let desc = info.desc;
  if (tab === "clarke" && forecastEvidenceState === "ready") {
    title = "Clarke Error Grid Analysis (held-out evaluation)";
    desc = clarkeDescription();
  }
  $("chart-explanation").innerHTML = `<h3>${title}</h3><p>${desc}</p>`;

  if (tab === "clarke") {
    drawClarkeErrorGridChart(ctx, w, h);
  } else if (tab === "glucofm") {
    drawGlucoFMDecompositionChart(ctx, w, h);
  } else if (tab === "embedding") {
    drawEmbeddingChart(ctx, w, h);
  }
}

let lastGlucoFMEmbedding = null;

function drawEmbeddingChart(ctx, w, h) {
  const values = Array.isArray(lastGlucoFMEmbedding) ? lastGlucoFMEmbedding : [];
  ctx.fillStyle = "#1e293b";
  ctx.font = "bold 14px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Last checkpoint-backed 128D embedding", 38, 34);
  if (!values.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillText("No embedding has been generated in this session.", 38, 72);
    return;
  }
  const left = 48;
  const right = w - 32;
  const top = 64;
  const bottom = h - 48;
  const maxAbs = Math.max(...values.map((value) => Math.abs(Number(value) || 0)), 1e-6);
  ctx.strokeStyle = "#94a3b8";
  ctx.beginPath();
  ctx.moveTo(left, (top + bottom) / 2);
  ctx.lineTo(right, (top + bottom) / 2);
  ctx.stroke();
  const barWidth = (right - left) / values.length;
  values.forEach((raw, index) => {
    const value = Number(raw) || 0;
    const height = (Math.abs(value) / maxAbs) * ((bottom - top) / 2 - 8);
    const x = left + index * barWidth;
    const zero = (top + bottom) / 2;
    ctx.fillStyle = value >= 0 ? "#1d4ed8" : "#b45309";
    ctx.fillRect(x, value >= 0 ? zero - height : zero, Math.max(1, barWidth - 1), height);
  });
  ctx.fillStyle = "#475569";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(`Dimensions: ${values.length}; scale: +/-${maxAbs.toFixed(3)}`, left, h - 18);
}

function drawGlucoFMDecompositionChart(ctx, w, h) {
  const boxes = [
    { x: 45, y: 135, width: 150, title: "24-hour CGM", detail: "288 x 5-minute grid" },
    { x: 245, y: 72, width: 160, title: "State stream", detail: "causal Gaussian filter" },
    { x: 245, y: 205, width: 160, title: "Event stream", detail: "observed - state" },
    { x: 455, y: 72, width: 165, title: "24 state patches", detail: "12 positions each" },
    { x: 455, y: 205, width: 165, title: "24 event patches", detail: "12 positions each" },
    { x: 680, y: 135, width: 175, title: "Fused representation", detail: "24 tokens x 128D" }
  ];
  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 15px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("IINTS GlucoFM v2 independent method reproduction", 38, 34);
  ctx.fillStyle = "#475569";
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillText("Missingness is preserved with a physical observation mask; no official Google weights are bundled.", 38, 56);

  const arrows = [
    [195, 170, 245, 110], [195, 170, 245, 242],
    [405, 110, 455, 110], [405, 242, 455, 242],
    [620, 110, 680, 170], [620, 242, 680, 170]
  ];
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 2;
  arrows.forEach(([x1, y1, x2, y2]) => {
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  });
  boxes.forEach((box, index) => {
    ctx.fillStyle = index === boxes.length - 1 ? "#e0f2fe" : "#f8fafc";
    ctx.strokeStyle = index === boxes.length - 1 ? "#0369a1" : "#94a3b8";
    ctx.lineWidth = 1.5;
    ctx.fillRect(box.x, box.y, box.width, 70);
    ctx.strokeRect(box.x, box.y, box.width, 70);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(box.title, box.x + box.width / 2, box.y + 28);
    ctx.fillStyle = "#475569";
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText(box.detail, box.x + box.width / 2, box.y + 49);
  });
  ctx.fillStyle = "#475569";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Pretraining: masked contextual reconstruction + temporal-dynamics objective with an EMA target encoder.", 38, h - 32);
}

function drawClarkeErrorGridChart(ctx, w, h) {
  const pad = 50;
  const size = Math.min(w - 2 * pad, h - 2 * pad);
  const startX = (w - size) / 2;
  const startY = (h - size) / 2 + 10;

  // Background
  ctx.fillStyle = "#f8fafd";
  ctx.fillRect(startX, startY, size, size);

  // Zone A Polygon
  ctx.fillStyle = "rgba(30, 142, 62, 0.12)";
  ctx.beginPath();
  ctx.moveTo(startX, startY + size);
  ctx.lineTo(startX + (70/400)*size, startY + size - (56/400)*size);
  ctx.lineTo(startX + size, startY + size - (320/400)*size);
  ctx.lineTo(startX + size, startY);
  ctx.lineTo(startX + (58.33/400)*size, startY + size - (70/400)*size);
  ctx.lineTo(startX, startY + size - (70/400)*size);
  ctx.closePath();
  ctx.fill();

  // Grid box
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(startX, startY, size, size);

  // Diagonal line
  ctx.strokeStyle = "#64748b";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(startX, startY + size);
  ctx.lineTo(startX + size, startY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Scatter points.
  //
  // No paired evaluation data is loaded in the workbench yet, so these points
  // are generated. They are drawn with a fixed seed (reproducible across
  // repaints), the zone percentages below are counted from these exact points
  // by the shared classifier, and the chart is labelled as synthetic. Wire
  // real (reference, predicted) arrays into this function and both the
  // scatter and the percentages follow automatically.
  const AXIS_MAX = 400;
  const plot = (ref, pred, radius) => {
    const px = startX + (Math.min(ref, AXIS_MAX) / AXIS_MAX) * size;
    const py = startY + size - (Math.min(pred, AXIS_MAX) / AXIS_MAX) * size;
    ctx.beginPath();
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    ctx.fill();
  };

  let zoneA, zoneB, hazardous, nPairs, isReal = false;

  if (forecastEvidenceState === "ready") {
    // Measured pairs from a held-out evaluation. The percentages come from the
    // exporter, which computed them over ALL pairs; the scatter may be a
    // subsample for legibility, so the two are deliberately not recomputed here.
    const ev = forecastEvidence;
    const refs = ev.scatter.reference;
    const preds = ev.scatter.predicted;
    ctx.fillStyle = "rgba(26, 115, 232, 0.35)";
    for (let i = 0; i < refs.length; i++) plot(refs[i], preds[i], 1.6);
    const m = ev.pooled.model;
    zoneA = m.zone_percentages.A;
    zoneB = m.zone_percentages.B;
    hazardous = m.hazardous_pct;
    nPairs = m.n_pairs;
    isReal = true;
  } else {
    // No evaluation output present. Generate a demonstration with a fixed seed
    // (reproducible across repaints), count the zones from exactly these
    // points, and say plainly that they are synthetic.
    const rand = seededRandom(42);
    const refVals = [];
    const predVals = [];
    ctx.fillStyle = "rgba(26, 115, 232, 0.6)";
    for (let i = 0; i < 200; i++) {
      const ref = 60 + rand() * 300;
      const noise = (rand() - 0.5) * (ref * 0.08 + 4);
      const pred = Math.max(40, Math.min(380, ref + noise));
      refVals.push(ref);
      predVals.push(pred);
      plot(ref, pred, 2.5);
    }
    const ega = clarkeErrorGrid(refVals, predVals);
    zoneA = ega.percentages.A;
    zoneB = ega.percentages.B;
    hazardous = ega.hazardousPct;
    nPairs = ega.nPairs;
  }

  ctx.fillStyle = "#137333";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.fillText(`Zone A: ${zoneA.toFixed(1)}% clinically accurate (n = ${nPairs.toLocaleString()})`,
               startX + 20, startY + 30);
  ctx.fillStyle = "#5f6368";
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillText(`Zone B: ${zoneB.toFixed(1)}% | Zone C/D/E: ${hazardous.toFixed(1)}%`,
               startX + 20, startY + 48);
  ctx.fillText("Reference Glucose (mg/dL) →", startX + size/2 - 60, startY + size + 25);

  if (isReal) {
    const p = forecastEvidence.provenance;
    const b = forecastEvidence.pooled.persistence;
    ctx.fillStyle = "#5f6368";
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(
      `${p.horizon_minutes} min horizon | held-out subjects ${(p.test_subjects || []).join(", ")} | ` +
      `persistence baseline: ${b.zone_percentages.A.toFixed(1)}% Zone A`,
      startX + 20, startY + size - 12);
  } else {
    drawSyntheticBanner(ctx, startX + 20, startY + size - 26);
  }
}

// Chart tab switching
document.querySelectorAll("[data-chart-tab]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-chart-tab]").forEach(b => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    renderFoundationChart(btn.dataset.chartTab);
  });
});

// Scientific portfolio / evidence dossier actions live in their own workspace.
$("portfolio-output-browse-btn")?.addEventListener("click", () => chooseLocalPath({
  inputId: "portfolio-output-dir",
  buttonId: "portfolio-output-browse-btn",
  statusId: "portfolio-status",
  title: "Choose the scientific evidence dossier folder",
  directory: true,
  selectedLabel: "Dossier output folder selected"
}));

$("portfolio-generate-btn")?.addEventListener("click", async () => {
  const outputDir = $("portfolio-output-dir").value.trim();
  if (!outputDir) {
    setText("portfolio-status", "Choose a dossier output folder first.");
    return;
  }
  $("portfolio-generate-btn").disabled = true;
  setText(
    "portfolio-status",
    "Generating the evidence dossier. Figures without required measured inputs are marked as ungenerated rather than fabricated..."
  );
  try {
    const result = await call("generate_eucys_playbook", { outputDir });
    lastScientificPortfolio = result;
    const figures = Array.isArray(result.figures) ? result.figures : [];
    const renderedCount = figures.filter(
      (figure) => figure.png_path && !String(figure.subtitle || "").toLowerCase().includes("not generated")
    ).length;
    setText(
      "portfolio-status",
      [
        "Evidence dossier generated.",
        `Rendered figures: ${renderedCount} of ${result.total_figures ?? figures.length}`,
        `Interactive dossier: ${result.index_html_path}`,
        `Manifest: ${result.manifest_json_path}`,
        "",
        "Review every figure, caption, source file, unit, cohort definition, and licence before sharing."
      ].join("\n")
    );
  } catch (error) {
    lastScientificPortfolio = null;
    setText("portfolio-status", `Evidence dossier generation failed: ${errorMessage(error)}`);
  } finally {
    $("portfolio-generate-btn").disabled = false;
    refreshActionAvailability();
  }
});

$("portfolio-open-btn")?.addEventListener("click", () =>
  openPath(lastScientificPortfolio?.index_html_path, "portfolio-status")
);
$("portfolio-manifest-btn")?.addEventListener("click", () =>
  openPath(lastScientificPortfolio?.manifest_json_path, "portfolio-status")
);
$("portfolio-reveal-btn")?.addEventListener("click", () =>
  revealPath(lastScientificPortfolio?.output_dir, "portfolio-status")
);

// Foundation model inputs and evidence-only actions
let foundationArenaResultFiles = [];

$("foundation-glucofm-train-source-browse-btn")?.addEventListener("click", () => chooseLocalPath({
  inputId: "foundation-glucofm-train-source",
  buttonId: "foundation-glucofm-train-source-browse-btn",
  statusId: "foundation-status",
  title: "Choose a multi-subject CGM training dataset",
  filters: [{ name: "CGM table", extensions: ["csv", "tsv", "txt", "parquet", "pq"] }],
  selectedLabel: "Pretraining dataset selected"
}));

$("foundation-glucofm-train-output-browse-btn")?.addEventListener("click", () => chooseLocalPath({
  inputId: "foundation-glucofm-train-output",
  buttonId: "foundation-glucofm-train-output-browse-btn",
  statusId: "foundation-status",
  title: "Choose the GlucoFM training output folder",
  directory: true,
  selectedLabel: "Training output folder selected"
}));

$("foundation-glucofm-csv-browse-btn")?.addEventListener("click", () => chooseLocalPath({
  inputId: "foundation-glucofm-csv",
  buttonId: "foundation-glucofm-csv-browse-btn",
  statusId: "foundation-status",
  title: "Choose a 24-hour CGM CSV",
  filters: [{ name: "CSV data", extensions: ["csv"] }],
  selectedLabel: "CGM CSV selected"
}));

$("foundation-glucofm-checkpoint-browse-btn")?.addEventListener("click", () => chooseLocalPath({
  inputId: "foundation-glucofm-checkpoint",
  buttonId: "foundation-glucofm-checkpoint-browse-btn",
  statusId: "foundation-status",
  title: "Choose a trained GlucoFM checkpoint",
  filters: [{ name: "PyTorch checkpoint", extensions: ["pt"] }],
  selectedLabel: "Checkpoint selected"
}));

$("foundation-glucofm-checkpoint")?.addEventListener("input", () => {
  const path = $("foundation-glucofm-checkpoint").value.trim();
  setText("metric-glucofm-checkpoint", path ? "Selected" : "Not selected");
});

$("foundation-arena-results-browse-btn")?.addEventListener("click", async () => {
  if (typeof nativeOpenDialog !== "function") {
    setText("foundation-status", "The native file chooser is available only in the installed app.");
    return;
  }
  try {
    const selected = await nativeOpenDialog({
      title: "Choose comparable foundation evaluation artifacts",
      directory: false,
      multiple: true,
      filters: [{ name: "IINTS evaluation JSON", extensions: ["json"] }]
    });
    foundationArenaResultFiles = (Array.isArray(selected) ? selected : [selected])
      .filter((path) => typeof path === "string" && path.trim());
    $("foundation-arena-results").value = foundationArenaResultFiles.join("; ");
    refreshActionAvailability();
    setText(
      "foundation-status",
      foundationArenaResultFiles.length
        ? `${foundationArenaResultFiles.length} evaluation artifact(s) selected. Comparability is validated before ranking.`
        : "No evaluation artifacts selected."
    );
  } catch (error) {
    setText("foundation-status", `Could not select evaluation artifacts: ${errorMessage(error)}`);
  }
});

$("foundation-arena-btn")?.addEventListener("click", async () => {
  if (runBusy || researchBusy || aiBusy) return;
  if (!foundationArenaResultFiles.length) {
    setText("foundation-status", "Choose measured evaluation JSON files first. The app does not generate placeholder scores.");
    return;
  }
  setText("foundation-status", "Validating benchmark contracts and comparing supplied evidence...");
  setResearchBusy(true);
  try {
    const result = await call("run_foundation_arena", {
      outputDir: "results/foundation_arena",
      resultFiles: foundationArenaResultFiles
    });
    const modelCount = result.total_models_evaluated ?? result.models?.length ?? 0;
    setText("metric-foundation-evaluation", `${modelCount} model${modelCount === 1 ? "" : "s"}`);
    setText(
      "foundation-status",
      `Evidence comparison complete.\nBenchmark: ${result.benchmark_id}\nModels: ${modelCount}\nReport: ${result.report_md_path}`
    );
  } catch (error) {
    setText("foundation-status", `Evidence comparison failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
});

$("foundation-glucofm-pretrain-btn")?.addEventListener("click", async () => {
  if (runBusy || researchBusy || aiBusy) return;
  const source = $("foundation-glucofm-train-source").value.trim();
  const outputDir = $("foundation-glucofm-train-output").value.trim();
  if (!source || !outputDir) {
    setText("foundation-status", "Choose a multi-subject CGM dataset and an output folder first.");
    return;
  }
  setText("foundation-status", "Pretraining the independent GlucoFM reproduction. This can take a long time; the UI remains responsive...");
  setResearchBusy(true);
  try {
    const result = await call("pretrain_glucofm", {
      source,
      outputDir,
      glucoseColumn: $("foundation-glucose-column").value.trim() || null,
      timestampColumn: $("foundation-timestamp-column").value.trim() || null,
      subjectColumn: "subject_id",
      epochs: Number($("foundation-glucofm-epochs").value || 120),
      batchSize: Number($("foundation-glucofm-batch-size").value || 128),
      device: "auto",
      seed: 42
    });
    const checkpoint = result.checkpoint_path;
    if (checkpoint) {
      $("foundation-glucofm-checkpoint").value = checkpoint;
      setText("metric-glucofm-checkpoint", "Trained");
    }
    setText(
      "foundation-status",
      `Pretraining complete.\nTrain/validation subjects: ${result.train_subjects}/${result.validation_subjects}\nBest validation loss: ${Number(result.best_validation_loss).toFixed(6)}\nCheckpoint: ${checkpoint}\nReport: ${result.report_path}`
    );
  } catch (error) {
    setText("foundation-status", `GlucoFM pretraining failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
});

$("foundation-glucofm-btn")?.addEventListener("click", async () => {
  if (runBusy || researchBusy || aiBusy) return;
  const csv = $("foundation-glucofm-csv").value.trim();
  const checkpoint = $("foundation-glucofm-checkpoint").value.trim();
  if (!csv || !checkpoint) {
    setText("foundation-status", "Choose both a 24-hour CGM CSV and a trained GlucoFM checkpoint.");
    return;
  }
  setText("foundation-status", "Extracting a checkpoint-backed 128D representation...");
  setResearchBusy(true);
  try {
    const result = await call("extract_glucofm_embedding", {
      csv,
      checkpoint,
      glucoseColumn: $("foundation-glucose-column").value.trim() || null,
      timestampColumn: $("foundation-timestamp-column").value.trim() || null
    });
    lastGlucoFMEmbedding = result.embedding || null;
    setText("metric-glucofm-checkpoint", "Verified");
    setText(
      "foundation-status",
      `Embedding generated.\nModel: ${result.model}\nOfficial Google checkpoint: no\nLatent dimension: ${result.latent_dim}\nObserved-grid coverage: ${((result.input_coverage || 0) * 100).toFixed(1)}%\nCheckpoint SHA-256: ${result.checkpoint_sha256}`
    );
    document.querySelectorAll("[data-chart-tab]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.chartTab === "embedding");
    });
    renderFoundationChart("embedding");
  } catch (error) {
    setText("foundation-status", `GlucoFM embedding failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
});

for (const id of ["foundation-glucofm-train-source", "foundation-glucofm-train-output", "foundation-glucofm-csv", "foundation-glucofm-checkpoint"]) {
  $(id).addEventListener("input", refreshActionAvailability);
}

// ============================================================================
// Neural Forecasting & NVIDIA Jetson Edge Workbench
// ============================================================================
let forecastingSnapshot = null;
let forecastingSandboxResult = null;
let forecastingMcuFanResult = null;
let forecastingStudyEpoch = 0;
let forecastingSandboxEpoch = 0;
let forecastingMcuFanEpoch = 0;
let forecastingRequestedStudyDir = null;
let activeForecastingChartTab = "accuracy";
let activeForecastingTableTab = "summary";

const FORECASTING_WINDOW_PRESETS = {
  rising_postmeal: "118, 122, 128, 136, 145, 154, 163, 171, 178, 184, 189, 193",
  falling_hypo_approach: "132, 125, 118, 111, 104, 97, 91, 85, 80, 76, 72, 69",
  stable_euglycemia: "112, 113, 111, 114, 115, 113, 112, 114, 116, 115, 114, 113"
};

function refreshForecastingActionAvailability(operationBusy) {
  const dataset = $("forecasting-dataset")?.value || "iints_virtual";
  const needsPath = dataset === "ohiot1dm" || dataset === "carelink";
  const hasDataPath = Boolean($("forecasting-data-path")?.value.trim());
  const hasStudyDir = Boolean($("forecasting-study-dir")?.value.trim());
  const hasEdgeBundle = Boolean($("forecasting-edge-bundle")?.value.trim());
  const sourceReady = !needsPath || hasDataPath;
  const isNativeMcuTab = activeForecastingChartTab === "mcu_fan";

  setDisabled("forecasting-study-dir-browse-btn", operationBusy);
  setDisabled("forecasting-data-path-browse-btn", operationBusy || dataset === "iints_virtual");
  setDisabled("forecasting-virtual-subjects", operationBusy || dataset !== "iints_virtual");
  setDisabled("forecasting-load-study-btn", operationBusy || !engineCompatible || !hasStudyDir);
  setDisabled("forecasting-validate-btn", operationBusy || !engineCompatible || !sourceReady);
  setDisabled("forecasting-baselines-btn", operationBusy || !engineCompatible || !hasStudyDir || !sourceReady);
  setDisabled("forecasting-train-study-btn", operationBusy || !engineCompatible || !hasStudyDir || !sourceReady);
  setDisabled("forecasting-open-report-btn", !forecastingSnapshot?.report_md_path);
  setDisabled("forecasting-open-dashboard-btn", !forecastingSnapshot?.dashboard_png_path);
  setDisabled("forecasting-reveal-study-btn", !forecastingSnapshot?.study_loaded);
  setDisabled("forecasting-predict-window-btn", operationBusy || (!isNativeMcuTab && !engineCompatible));
  setDisabled("forecasting-edge-bundle-browse-btn", operationBusy);
  setDisabled("forecasting-edge-bench-btn", operationBusy || !engineCompatible || !hasEdgeBundle);
}

function formatNum(val, digits = 3) {
  const num = Number(val);
  return Number.isFinite(num) ? num.toFixed(digits) : "—";
}

function applyForecastingSnapshot(payload) {
  forecastingSnapshot = payload || null;
  const caps = payload?.capabilities || {};
  const tierEl = $("fc-metric-tier");
  tierEl.classList.remove("fc-badge-synthetic", "fc-badge-primary");

  if (!payload?.study_loaded) {
    setText("fc-metric-tier", "Not loaded");
    setText("fc-metric-tier-sub", "Run or select a study folder");
  } else if (payload.is_synthetic) {
    setText("fc-metric-tier", "SYNTHETIC");
    tierEl.classList.add("fc-badge-synthetic");
    setText("fc-metric-tier-sub", `${payload.dataset_id || "iints_virtual"} · NOT human clinical data`);
  } else {
    setText("fc-metric-tier", payload.benchmark_tier === "primary_ohiot1dm" ? "OHIOT1DM" : "EMPIRICAL");
    tierEl.classList.add("fc-badge-primary");
    setText("fc-metric-tier-sub", `${payload.dataset_id || "human cohort"} · held-out split`);
  }

  const stackParts = [];
  if (caps.torch_available) stackParts.push(`PyTorch ${caps.torch_version || ""}`.trim());
  if (caps.onnxruntime_available) stackParts.push(`ORT ${caps.onnxruntime_version || ""}`.trim());
  setText("fc-metric-runtime", stackParts.length ? stackParts.join(" + ") : "NumPy / Ridge only");
  const hwSub = [
    caps.onnx_available ? `ONNX ${caps.onnx_version || "ready"}` : "ONNX missing",
    caps.trtexec_available ? "trtexec ready" : "trtexec on Jetson",
    caps.tegrastats_available ? "tegrastats live" : "host PC"
  ];
  setText("fc-metric-runtime-sub", hwSub.join(" · "));

  const summary = Array.isArray(payload?.summary_table) ? payload.summary_table : [];
  if (summary.length) {
    const sorted = [...summary].sort((a, b) => Number(a.mae ?? Infinity) - Number(b.mae ?? Infinity));
    const best = sorted[0];
    setText("fc-metric-best-model", `${formatNum(best.mae, 2)} mg/dL`);
    setText(
      "fc-metric-best-sub",
      `${best.model_id} · Subj MAE ${formatNum(best.mean_subject_mae, 2)} ± ${formatNum(best.sd_subject_mae, 2)}`
    );
  } else {
    setText("fc-metric-best-model", "Not loaded");
    setText("fc-metric-best-sub", "Subject-level paired protocol");
  }

  const edgeRows = Array.isArray(payload?.edge_summary) ? payload.edge_summary : [];
  if (edgeRows.length) {
    const neuralEdge = edgeRows.filter((row) => String(row.model_id || "").includes("tcn") || String(row.model_id || "").includes("gru"));
    const pick = (neuralEdge.length ? neuralEdge : edgeRows)[0];
    setText("fc-metric-edge-p50", `${formatNum(pick.median_latency_ms, 3)} ms`);
    setText(
      "fc-metric-edge-sub",
      `${pick.model_id} · max diff ${formatNum(pick.max_parity_diff_mgdl, 6)} mg/dL`
    );
  } else {
    setText("fc-metric-edge-p50", "Not run");
    setText("fc-metric-edge-sub", "Numerical parity vs PyTorch");
  }

  const bundles = Array.isArray(payload?.edge_bundles) ? payload.edge_bundles : [];
  if (bundles.length && !$("forecasting-edge-bundle").value.trim()) {
    const preferred = bundles.find((item) => item.includes("tcn")) || bundles[0];
    $("forecasting-edge-bundle").value = preferred;
    updateDefaultEdgeCommands(preferred);
  }

  renderForecastingEvidenceTable(activeForecastingTableTab);
  renderForecastingChart(activeForecastingChartTab);
  refreshActionAvailability();
}

function updateDefaultEdgeCommands(bundlePath) {
  if (!bundlePath) return;
  const onnxPath = bundlePath.replace(/\.iints_edge\.json$/i, ".onnx");
  const planPath = onnxPath.replace(/\.onnx$/i, ".fp16.plan");
  setText(
    "forecasting-edge-commands",
    [
      `# 1. Compile FP16 TensorRT engine on NVIDIA Jetson Orin Nano Super`,
      `/usr/src/tensorrt/bin/trtexec --onnx="${onnxPath}" --saveEngine="${planPath}" --fp16`,
      ``,
      `# 2. Launch localhost-only read-only research worker (clinical_use=false)`,
      `iints forecasting serve-jetson-worker "${bundlePath}" --host 127.0.0.1 --port 8770`
    ].join("\n")
  );
}

async function loadForecastingWorkbench() {
  const studyDir = $("forecasting-study-dir").value.trim() || "results/neural_forecasting_v1";
  const generation = ++forecastingStudyEpoch;
  forecastingSandboxResult = null;
  if (forecastingRequestedStudyDir !== studyDir) {
    forecastingRequestedStudyDir = studyDir;
    $("forecasting-edge-bundle").value = "";
    setText("forecasting-edge-commands", "Load the selected study to inspect its edge exports.");
    applyForecastingSnapshot(null);
  }
  setText("forecasting-status", `Inspecting forecasting workspace '${studyDir}'...`);
  try {
    const payload = await call("forecasting_workbench_status", { studyDir });
    if (generation !== forecastingStudyEpoch) return false;
    applyForecastingSnapshot(payload);
    if (payload.study_loaded) {
      const regCount = (payload.registry_entries || []).length;
      setText(
        "forecasting-status",
        [
          `Loaded stored study (${payload.study_mode}) from: ${payload.study_dir}`,
          `Dataset: ${payload.dataset_id || "unknown"} | Synthetic: ${payload.is_synthetic ? "YES (software validation only)" : "NO (empirical cohort)"}`,
          `SHA-256 verified registry checkpoints: ${regCount} | Models in summary: ${(payload.summary_table || []).length}`,
          "Research boundary: clinical_use=false. Never connect forecasts to insulin dosing."
        ].join("\n")
      );
      if (!forecastingSandboxResult) {
        void evaluateForecastingSandboxWindow({ silentStatus: true });
      }
    } else {
      setText(
        "forecasting-status",
        `No saved forecasting artifacts found in '${payload.study_dir}'. Validate a dataset or run Phase 2 / full multi-seed training above.`
      );
    }
    return Boolean(payload.study_loaded);
  } catch (error) {
    if (generation === forecastingStudyEpoch) {
      applyForecastingSnapshot(null);
      setText("forecasting-status", `Could not load forecasting workspace: ${errorMessage(error)}`);
    }
    return false;
  }
}

async function validateForecastingDatasetAction() {
  if (runBusy || researchBusy || aiBusy) return;
  const dataset = $("forecasting-dataset").value;
  const dataPath = $("forecasting-data-path").value.trim() || null;
  const virtualSubjects = Number.parseInt($("forecasting-virtual-subjects").value || "12", 10);
  const horizonMinutes = Number.parseInt($("forecasting-horizon").value || "30", 10);
  setResearchBusy(true);
  setText("forecasting-status", `Auditing dataset '${dataset}' for duplicate/conflicting timestamps, gaps, and embargo splits...`);
  try {
    const res = await call("validate_forecasting_dataset", {
      dataset,
      dataPath,
      virtualSubjects,
      seed: Number($("seed").value || 42),
      horizonMinutes
    });
    const q = res.quality || {};
    const sc = res.split_counts || {};
    const ws = res.window_spec || {};
    setText(
      "forecasting-status",
      [
        `Dataset audit passed: ${q.dataset_id} (tier: ${q.benchmark_tier}, is_synthetic=${q.is_synthetic})`,
        `Subjects: ${q.n_subjects} | Valid CGM rows: ${q.total_valid_rows} / ${q.total_raw_rows} | Duplicates flagged: ${q.total_duplicates_flagged} | Gaps > threshold: ${q.total_gaps_over_threshold}`,
        `Window protocol: ${ws.n_input_samples} samples (${ws.elapsed_span_minutes} min elapsed span) -> +${ws.prediction_horizon_minutes} min target`,
        `Embargoed splits: train_fit=${sc.train_fit ?? 0}, val=${sc.val ?? 0}, embargo_purged=${sc.embargo_purged ?? 0}, test=${sc.test ?? 0}`,
        `Dataset SHA-256: ${res.dataset_sha256}`
      ].join("\n")
    );
  } catch (error) {
    setText("forecasting-status", `Dataset validation failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
}

async function runForecastingBaselinesAction() {
  if (runBusy || researchBusy || aiBusy) return;
  const dataset = $("forecasting-dataset").value;
  const dataPath = $("forecasting-data-path").value.trim() || null;
  const outputDir = $("forecasting-study-dir").value.trim();
  const virtualSubjects = Number.parseInt($("forecasting-virtual-subjects").value || "12", 10);
  const horizonMinutes = Number.parseInt($("forecasting-horizon").value || "30", 10);
  setResearchBusy(true);
  setText("forecasting-status", "Running leakage-audited Phase 2 baselines (Persistence + Ridge) and registering SHA-256 checkpoints...");
  try {
    const payload = await call("run_forecasting_baselines", {
      dataset,
      dataPath,
      outputDir,
      virtualSubjects,
      seed: Number($("seed").value || 42),
      horizonMinutes
    });
    forecastingSandboxResult = null;
    applyForecastingSnapshot(payload);
    setText(
      "forecasting-status",
      [
        `Phase 2 baselines completed in: ${payload.study_dir}`,
        `Dataset: ${payload.dataset_id} (is_synthetic=${payload.is_synthetic})`,
        `Models evaluated: ${(payload.summary_table || []).map((r) => `${r.model_id} (${formatNum(r.mae, 2)} mg/dL)`).join(", ")}`
      ].join("\n")
    );
    await evaluateForecastingSandboxWindow({ silentStatus: true });
  } catch (error) {
    setText("forecasting-status", `Phase 2 baseline run failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
}

async function runForecastingStudyAction() {
  if (runBusy || researchBusy || aiBusy) return;
  const dataset = $("forecasting-dataset").value;
  const dataPath = $("forecasting-data-path").value.trim() || null;
  const outputDir = $("forecasting-study-dir").value.trim();
  const seeds = $("forecasting-seeds").value.trim() || "11,23,42,67,89";
  const epochs = Number.parseInt($("forecasting-epochs").value || "35", 10);
  const virtualSubjects = Number.parseInt($("forecasting-virtual-subjects").value || "12", 10);
  const horizonMinutes = Number.parseInt($("forecasting-horizon").value || "30", 10);
  const includeRobustness = $("forecasting-include-robustness").checked;
  const includeEdge = $("forecasting-include-edge").checked;

  setResearchBusy(true);
  setText(
    "forecasting-status",
    `Training multi-seed Persistence, Ridge, PyTorch GRU-32 & Causal TCN-16 (seeds=${seeds}, max_epochs=${epochs})...\nThis runs asynchronously in the Python research engine; the desktop UI remains responsive.`
  );
  try {
    const payload = await call("run_forecasting_study", {
      dataset,
      dataPath,
      outputDir,
      seeds,
      epochs,
      virtualSubjects,
      seed: Number($("seed").value || 42),
      horizonMinutes,
      includeRobustness,
      includeEdge
    });
    forecastingSandboxResult = null;
    applyForecastingSnapshot(payload);
    setText(
      "forecasting-status",
      [
        `Full neural forecasting study completed in: ${payload.study_dir}`,
        `Dataset: ${payload.dataset_id} | Synthetic validation: ${payload.is_synthetic ? "YES" : "NO"}`,
        `Summary: ${(payload.summary_table || []).map((r) => `${r.model_id}=${formatNum(r.mae, 2)} mg/dL`).join(" · ")}`,
        payload.report_md_path ? `Report: ${payload.report_md_path}` : ""
      ].filter(Boolean).join("\n")
    );
    await evaluateForecastingSandboxWindow({ silentStatus: true });
  } catch (error) {
    setText("forecasting-status", `Neural forecasting study failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
}

async function evaluateForecastingSandboxWindow({ silentStatus = false } = {}) {
  const generation = ++forecastingSandboxEpoch;
  const studyGeneration = forecastingStudyEpoch;
  const raw = $("forecasting-window-values").value.trim();
  const values = raw
    .split(",")
    .map((part) => Number.parseFloat(part.trim()))
    .filter((num) => !Number.isNaN(num));
  if (values.length !== 12) {
    if (!silentStatus) {
      setText("forecasting-status", `Sandbox requires exactly 12 comma-separated CGM readings (got ${values.length}).`);
    }
    return;
  }
  const [perturbation, sevRaw] = ($("forecasting-window-perturbation").value || "clean:0").split(":");
  const severity = Number.parseFloat(sevRaw || "0");
  const studyDir = $("forecasting-study-dir").value.trim() || "results/neural_forecasting_v1";
  const horizonMinutes = Number.parseInt($("forecasting-horizon").value || "30", 10);

  try {
    const res = await call("predict_forecasting_window", {
      studyDir,
      values,
      perturbation,
      severity,
      horizonMinutes
    });
    if (generation !== forecastingSandboxEpoch || studyGeneration !== forecastingStudyEpoch) return;
    forecastingSandboxResult = res;
    if (activeForecastingChartTab === "sandbox") {
      renderForecastingChart("sandbox");
    }
    if (!silentStatus) {
      const lines = (res.predictions || []).map(
        (p) => `${p.model_id}: clean=${formatNum(p.clean_predicted_mgdl, 1)} mg/dL, perturbed=${formatNum(p.perturbed_predicted_mgdl, 1)} mg/dL (Δ=${p.delta_mgdl >= 0 ? "+" : ""}${formatNum(p.delta_mgdl, 2)} mg/dL)`
      );
      setText(
        "forecasting-status",
        [
          `12-sample research prediction (${res.perturbation_label}, input_quality=${res.input_quality}, clinical_use=false):`,
          ...lines
        ].join("\n")
      );
    }
  } catch (error) {
    if (generation !== forecastingSandboxEpoch || studyGeneration !== forecastingStudyEpoch) return;
    if (!silentStatus) {
      setText("forecasting-status", `Window evaluation failed: ${errorMessage(error)}`);
    }
  }
}

async function evaluateForecastingMcuFan({ silentStatus = false } = {}) {
  const generation = ++forecastingMcuFanEpoch;
  const raw = $("forecasting-window-values").value.trim();
  const values = raw
    .split(",")
    .map((part) => Number.parseFloat(part.trim()))
    .filter((num) => !Number.isNaN(num));
  if (values.length !== 12) {
    if (!silentStatus) {
      setText("forecasting-status", `Native Rust INT8 fan requires exactly 12 comma-separated CGM readings (got ${values.length}).`);
    }
    return;
  }
  const [perturbation, sevRaw] = ($("forecasting-window-perturbation").value || "clean:0").split(":");
  const severity = Number.parseFloat(sevRaw || "0");
  const basalUHr = Number.parseFloat($("forecasting-mcu-basal")?.value || "0.85");
  const bolusU = Number.parseFloat($("forecasting-mcu-bolus-u")?.value || "0");
  const bolusMinutesAgo = Number.parseInt($("forecasting-mcu-bolus-ago")?.value || "20", 10);
  const mealCarbsG = Number.parseFloat($("forecasting-mcu-carbs-g")?.value || "0");
  const mealMinutesAgo = Number.parseInt($("forecasting-mcu-meal-ago")?.value || "30", 10);

  try {
    const res = await call("predict_mcu_int8_fan", {
      request: {
        values,
        perturbation,
        severity,
        basalUHr: Number.isFinite(basalUHr) ? basalUHr : 0.85,
        bolusU: Number.isFinite(bolusU) ? bolusU : 0.0,
        bolusMinutesAgo: Number.isFinite(bolusMinutesAgo) ? bolusMinutesAgo : 20,
        mealCarbsG: Number.isFinite(mealCarbsG) ? mealCarbsG : 0.0,
        mealMinutesAgo: Number.isFinite(mealMinutesAgo) ? mealMinutesAgo : 30,
        minuteOfDay: 480
      }
    });
    if (generation !== forecastingMcuFanEpoch) return;
    forecastingMcuFanResult = res;
    if (activeForecastingChartTab === "mcu_fan") {
      renderForecastingChart("mcu_fan");
    }
    if (!silentStatus) {
      const selKey = $("forecasting-mcu-model")?.value || "micro_c12_fault_kd";
      const m = (res.models || []).find((item) => item.key === selKey) || (res.models || [])[0];
      const pk = res.pkpd_origin_state || {};
      if (m) {
        const fanLine = (res.horizons_minutes || [15, 30, 60, 90])
          .map((hor, idx) => `+${hor}m=${formatNum(m.perturbed_median_mgdl[idx], 1)} [${formatNum(m.pi90_lower_mgdl[idx], 0)}, ${formatNum(m.pi90_upper_mgdl[idx], 0)}] (P<70=${(100 * Number(m.hypo_prob[idx])).toFixed(1)}%)`)
          .join(" · ");
        setText(
          "forecasting-status",
          [
            `Native #![no_std] Rust INT8 fan (${m.label}, ${formatNum(m.latency_us, 1)} µs, clinical_use=false):`,
            `Sensor state: ${res.perturbation_label} | Causal PK/PD @ t=0: IOB=${formatNum(pk.iob_units, 2)} U, COB=${formatNum(pk.cob_grams, 1)} g`,
            fanLine
          ].join("\n")
        );
      }
    }
  } catch (error) {
    if (generation !== forecastingMcuFanEpoch) return;
    if (!silentStatus) {
      setText("forecasting-status", `Native Rust INT8 fan failed: ${errorMessage(error)}`);
    }
  }
}

async function runForecastingEdgeBenchmarkAction() {
  if (runBusy || researchBusy || aiBusy) return;
  const bundlePath = $("forecasting-edge-bundle").value.trim();
  if (!bundlePath) {
    setText("forecasting-edge-status", "Choose an exported .iints_edge.json or .onnx artifact first.");
    return;
  }
  const runs = Number.parseInt($("forecasting-edge-runs").value || "300", 10);
  const idlePowerMw = Number.parseFloat($("forecasting-edge-idle-mw").value || "0");
  setResearchBusy(true);
  setText("forecasting-edge-status", `Running ${runs} batch-size-1 local inference iterations on ${bundlePath}...`);
  try {
    const res = await call("benchmark_forecasting_edge", {
      bundlePath,
      warmup: 30,
      runs,
      idlePowerMw
    });
    const b = res.benchmark || {};
    const teg = b.telemetry || {};
    setText(
      "forecasting-edge-commands",
      [
        `# 1. Compile FP16 TensorRT engine on NVIDIA Jetson Orin Nano Super`,
        res.jetson_tensorrt_command,
        ``,
        `# 2. Launch localhost-only read-only research worker (clinical_use=false)`,
        res.jetson_worker_command
      ].join("\n")
    );
    setText(
      "forecasting-edge-status",
      [
        `Runtime: ${b.runtime} (${b.n_runs} batch-size-1 runs after ${b.n_warmup} warmups)`,
        `Latency: P50=${formatNum(b.median_latency_ms, 4)} ms | P95=${formatNum(b.p95_latency_ms, 4)} ms | P99=${formatNum(b.p99_latency_ms, 4)} ms`,
        `Throughput: ${formatNum(b.throughput_preds_per_sec, 1)} predictions/sec | Peak RSS: ${formatNum(b.peak_ram_mb, 2)} MB`,
        teg.telemetry_source === "jetson_tegrastats"
          ? `Jetson tegrastats: mean VDD_IN=${formatNum(teg.mean_vdd_in_mw, 1)} mW | total=${formatNum(b.energy_per_prediction_mj, 4)} mJ/pred | dynamic=${formatNum(b.dynamic_energy_per_prediction_mj, 4)} mJ/pred`
          : "Jetson tegrastats: not detected on this host PC (run on Jetson Orin Nano for live VDD_IN power telemetry).",
        `Saved JSON: ${res.benchmark_json_path}`
      ].join("\n")
    );
  } catch (error) {
    setText("forecasting-edge-status", `Edge benchmark failed: ${errorMessage(error)}`);
  } finally {
    setResearchBusy(false);
  }
}

function renderSimpleRecordsTable(tableEl, columns, rows) {
  tableEl.replaceChildren();
  if (!rows.length) {
    const tbody = document.createElement("tbody");
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.textContent = "No stored records available for this view yet.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    tableEl.appendChild(tbody);
    return;
  }
  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  for (const col of columns) {
    const th = document.createElement("th");
    th.textContent = col.label;
    htr.appendChild(th);
  }
  thead.appendChild(htr);
  tableEl.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const col of columns) {
      const td = document.createElement("td");
      const raw = typeof col.format === "function" ? col.format(row) : row[col.key];
      td.textContent = raw === null || raw === undefined || raw === "" ? "—" : String(raw);
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  tableEl.appendChild(tbody);
}

function renderForecastingEvidenceTable(tab) {
  activeForecastingTableTab = tab;
  const tableEl = $("forecasting-evidence-table");
  if (!tableEl) return;
  const snap = forecastingSnapshot || {};

  if (tab === "summary") {
    setText(
      "forecasting-table-caption",
      "Clean held-out test set metrics (pooled MAE/RMSE/MedAE + subject-level mean ± SD across participants)."
    );
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "model_id", label: "Model" },
        { key: "is_synthetic", label: "Synthetic", format: (r) => (r.is_synthetic ? "YES (virtual)" : "NO") },
        { key: "n_subjects", label: "Subjects" },
        { key: "n_samples", label: "Test windows" },
        { key: "n_effective_bartlett", label: "N_eff (Bartlett)", format: (r) => (r.n_effective_bartlett === null || r.n_effective_bartlett === undefined ? "—" : formatNum(r.n_effective_bartlett, 1)) },
        { key: "mae", label: "Pooled MAE (mg/dL)", format: (r) => formatNum(r.mae, 3) },
        { key: "rmse", label: "RMSE (mg/dL)", format: (r) => formatNum(r.rmse, 3) },
        { key: "risk_space_rmse", label: "Kovatchev Risk RMSE", format: (r) => (r.risk_space_rmse === null || r.risk_space_rmse === undefined ? "—" : formatNum(r.risk_space_rmse, 4)) },
        { key: "median_abs_error", label: "MedAE (mg/dL)", format: (r) => formatNum(r.median_abs_error, 3) },
        { key: "mean_subject_mae", label: "Subject MAE ± SD", format: (r) => `${formatNum(r.mean_subject_mae, 3)} ± ${formatNum(r.sd_subject_mae, 3)}` },
        { key: "clarke_ab_pct", label: "Clarke A+B %", format: (r) => `${formatNum(r.clarke_ab_pct, 2)}%` }
      ],
      snap.summary_table || []
    );
  } else if (tab === "paired") {
    setText(
      "forecasting-table-caption",
      "Subject-level paired differences (Candidate − Reference MAE per subject, 95% BCa confidence interval on ΔMAE, and two-sided exact permutation / Wilcoxon Holm p-values)."
    );
    const intervalRows = (snap.temporal_interval_paired || []).map((r) => ({
      ...r,
      candidate_model: `${String(r.model_id || "").replace("iints-", "").replace("-glucose-v1", "")} (${r.candidate_setting} @ +${r.fixed_horizon_minutes}m)`,
      reference_model: `${String(r.model_id || "").replace("iints-", "").replace("-glucose-v1", "")} (${r.reference_setting} @ +${r.fixed_horizon_minutes}m)`
    }));
    const combined = [
      ...intervalRows,
      ...(snap.vs_persistence_table || []),
      ...(snap.vs_ridge_table || []).filter((r) => r.candidate_model !== r.reference_model)
    ];
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "candidate_model", label: "Candidate" },
        { key: "reference_model", label: "Reference" },
        { key: "n_subjects", label: "Paired subjects" },
        { key: "mean_delta_mae", label: "Mean ΔMAE (mg/dL)", format: (r) => formatNum(r.mean_delta_mae, 3) },
        { key: "hodges_lehmann_delta", label: "Hodges–Lehmann Δ", format: (r) => formatNum(r.hodges_lehmann_delta ?? r.median_delta_mae, 3) },
        { key: "ci95_delta_low", label: "95% BCa CI (ΔMAE)", format: (r) => `[${formatNum(r.ci95_delta_low ?? r.ci95_low, 3)}, ${formatNum(r.ci95_delta_high ?? r.ci95_high, 3)}]` },
        { key: "rank_biserial_r", label: "Rank-biserial r", format: (r) => formatNum(r.rank_biserial_r, 3) },
        { key: "subjects_improved", label: "Improved", format: (r) => `${r.subjects_improved ?? "—"} / ${r.n_subjects ?? "—"}` },
        {
          key: "exact_permutation_p_value",
          label: "Exact Perm p",
          format: (r) =>
            r.exact_permutation_p_value === null || r.exact_permutation_p_value === undefined
              ? "—"
              : Number(r.exact_permutation_p_value).toExponential(2)
        },
        {
          key: "p_holm_bonferroni",
          label: "Wilcoxon / Holm p",
          format: (r) => {
            const p = r.p_holm_bonferroni ?? r.wilcoxon_p_raw ?? r.p_wilcoxon;
            return p === null || p === undefined ? "—" : Number(p).toExponential(2);
          }
        }
      ],
      combined
    );
  } else if (tab === "glycemic") {
    setText(
      "forecasting-table-caption",
      "Held-out test error and Conformal Prediction Interval (PI) coverage stratified by ground-truth target zone (<70 hypoglycemia, 70–180 target, >180 hyperglycemia)."
    );
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "model_id", label: "Model" },
        { key: "glycemic_range", label: "Target zone" },
        { key: "n_samples", label: "Windows" },
        { key: "mae", label: "MAE (mg/dL)", format: (r) => formatNum(r.mae, 3) },
        { key: "rmse", label: "RMSE (mg/dL)", format: (r) => formatNum(r.rmse, 3) },
        { key: "median_abs_error", label: "MedAE (mg/dL)", format: (r) => formatNum(r.median_abs_error, 3) },
        {
          key: "empirical_coverage_pct",
          label: "PI Coverage %",
          format: (r) =>
            r.empirical_coverage_pct == null && r.coverage_90_pct == null
              ? "—"
              : `${formatNum(r.empirical_coverage_pct ?? r.coverage_90_pct, 1)}%`
        },
        {
          key: "mean_interval_width_mgdl",
          label: "PI Width (mg/dL)",
          format: (r) => (r.mean_interval_width_mgdl == null ? "—" : formatNum(r.mean_interval_width_mgdl, 2))
        }
      ],
      snap.by_glycemic_range || []
    );
  } else if (tab === "robustness") {
    setText(
      "forecasting-table-caption",
      "Within-model paired CGM fault degradation vs unperturbed test windows (always evaluated against true future reference glucose)."
    );
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "condition_id", label: "Fault condition" },
        { key: "model_id", label: "Model" },
        { key: "clean_mean_subject_mae", label: "Clean MAE", format: (r) => formatNum(r.clean_mean_subject_mae, 3) },
        { key: "perturbed_mean_subject_mae", label: "Perturbed MAE", format: (r) => formatNum(r.perturbed_mean_subject_mae, 3) },
        { key: "mean_delta_mae", label: "ΔMAE (mg/dL)", format: (r) => `+${formatNum(r.mean_delta_mae, 3)}` },
        { key: "ci95_delta_low", label: "95% CI", format: (r) => `[${formatNum(r.ci95_delta_low, 3)}, ${formatNum(r.ci95_delta_high, 3)}]` },
        { key: "p_holm_bonferroni", label: "Holm p", format: (r) => (r.p_holm_bonferroni === null || r.p_holm_bonferroni === undefined ? "—" : Number(r.p_holm_bonferroni).toExponential(2)) }
      ],
      snap.robustness_paired || []
    );
  } else if (tab === "registry") {
    setText(
      "forecasting-table-caption",
      "Immutable Model Registry entries with SHA-256 checkpoint verification and explicit synthetic/clinical provenance flags."
    );
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "model_id", label: "Model ID" },
        { key: "architecture", label: "Arch" },
        { key: "dataset_id", label: "Dataset" },
        { key: "benchmark_tier", label: "Benchmark tier" },
        { key: "is_synthetic", label: "Synthetic", format: (r) => String(Boolean(r.is_synthetic)) },
        { key: "val_mae", label: "Val MAE", format: (r) => formatNum(r.validation_metrics?.mae, 3) },
        { key: "checkpoint_sha256", label: "Checkpoint SHA-256", format: (r) => `${String(r.checkpoint_sha256 || "").slice(0, 16)}...` }
      ],
      snap.registry_entries || []
    );
  } else if (tab === "edge") {
    setText(
      "forecasting-table-caption",
      "Architecture cost & edge deployment summary: parameter count, ONNX/bundle size, numerical parity vs PyTorch, memory footprint, and batch-size-1 Jetson latency."
    );
    const edgeRows = (snap.architecture_costs && snap.architecture_costs.length)
      ? snap.architecture_costs
      : (snap.edge_summary || []);
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "model_id", label: "Model" },
        { key: "history_minutes", label: "Lookback", format: (r) => (r.history_minutes == null ? "60m" : `${r.history_minutes}m`) },
        { key: "horizon_minutes", label: "Horizon", format: (r) => (r.horizon_minutes == null ? "+30m" : `+${r.horizon_minutes}m`) },
        { key: "n_parameters", label: "Params", format: (r) => (r.n_parameters == null ? "—" : Number(r.n_parameters).toLocaleString()) },
        { key: "onnx_kb", label: "ONNX (KB)", format: (r) => (r.onnx_kb == null ? "—" : formatNum(r.onnx_kb, 1)) },
        { key: "runtime", label: "Execution runtime" },
        { key: "max_parity_diff_mgdl", label: "Max |Δ| (mg/dL)", format: (r) => formatNum(r.max_parity_diff_mgdl, 6) },
        { key: "parity_passed", label: "Parity pass", format: (r) => (r.parity_passed == null ? "—" : (r.parity_passed ? "PASS" : "FAIL")) },
        { key: "median_latency_ms", label: "P50 (ms)", format: (r) => formatNum(r.median_latency_ms, 4) },
        { key: "p99_latency_ms", label: "P99 (ms)", format: (r) => formatNum(r.p99_latency_ms, 4) },
        { key: "peak_ram_mb", label: "Peak RSS (MB)", format: (r) => formatNum(r.peak_ram_mb, 2) },
        { key: "cuda_allocated_mb", label: "CUDA (MB)", format: (r) => (r.cuda_allocated_mb == null ? "—" : formatNum(r.cuda_allocated_mb, 2)) }
      ],
      edgeRows
    );
  } else if (tab === "intervals") {
    setText(
      "forecasting-table-caption",
      "Common-origin matched multi-horizon, lookback-window, and sampling-cadence grid across all 4 architectures with disjoint split-conformal Prediction Intervals (PI)."
    );
    renderSimpleRecordsTable(
      tableEl,
      [
        { key: "sample_interval_minutes", label: "Cadence", format: (r) => `${r.sample_interval_minutes ?? 5}m` },
        { key: "history_minutes", label: "Lookback", format: (r) => `${r.history_minutes ?? 60}m` },
        { key: "horizon_minutes", label: "Horizon", format: (r) => `+${r.horizon_minutes ?? 30}m` },
        { key: "model_id", label: "Model" },
        { key: "matched_n_samples", label: "Matched N", format: (r) => String(r.matched_n_samples ?? r.n_samples ?? "—") },
        { key: "window_availability_pct", label: "Avail %", format: (r) => (r.window_availability_pct == null ? "—" : `${formatNum(r.window_availability_pct, 1)}%`) },
        { key: "n_parameters", label: "Params", format: (r) => (r.n_parameters == null ? "—" : Number(r.n_parameters).toLocaleString()) },
        { key: "mae", label: "MAE (mg/dL)", format: (r) => formatNum(r.mae, 3) },
        { key: "risk_space_rmse", label: "Risk RMSE", format: (r) => formatNum(r.risk_space_rmse, 3) },
        {
          key: "empirical_coverage_pct",
          label: "PI Cov %",
          format: (r) => `${formatNum(r.empirical_coverage_pct ?? r.coverage_90_pct, 1)}%`
        },
        {
          key: "min_subject_pi_coverage_pct",
          label: "Min Subj PI %",
          format: (r) => (r.min_subject_pi_coverage_pct == null ? "—" : `${formatNum(r.min_subject_pi_coverage_pct, 1)}%`)
        },
        { key: "mean_interval_width_mgdl", label: "PI Width (mg/dL)", format: (r) => formatNum(r.mean_interval_width_mgdl, 2) },
        { key: "median_latency_ms", label: "P50 (ms)", format: (r) => formatNum(r.median_latency_ms, 3) }
      ],
      snap.temporal_grid || []
    );
  }
}

function drawForecastingIntervalsCanvas(ctx, w, h, snap) {
  const grid = Array.isArray(snap.temporal_grid) ? snap.temporal_grid : [];
  $("forecasting-chart-explanation").innerHTML =
    "<h3>Multi-horizon degradation &amp; split-conformal prediction interval growth</h3>" +
    "<p>Left: held-out MAE (mg/dL) across forecast horizons (+15 to +120 min). Right: distribution-free conformal interval width (mg/dL) as lead time expands.</p>";

  if (!grid.length) {
    drawEmptyForecastingCanvas(
      ctx,
      w,
      h,
      "No multi-horizon temporal interval grid in this folder. Run a Temporal Interval Sweep in Remote Jetson."
    );
    return;
  }

  const palette = ["#1b4965", "#2a7f62", "#b45309", "#9b2226"];
  const models = [...new Set(grid.map((r) => r.model_id))];
  const histories = [...new Set(grid.map((r) => Number(r.history_minutes || 60)))].sort((a, b) => a - b);
  const primaryHist = histories.includes(60) ? 60 : histories[0];
  const primaryCad = Number(grid[0]?.sample_interval_minutes || 5);
  const sub = grid.filter(
    (r) => Number(r.history_minutes || 60) === primaryHist && Number(r.sample_interval_minutes || 5) === primaryCad
  );
  const horizons = [...new Set(sub.map((r) => Number(r.horizon_minutes || 30)))].sort((a, b) => a - b);

  const drawPanel = (ox, pw, title, key) => {
    const ty = 58, ph = h - 118;
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(ox, ty, pw, ph);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 13px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(title, ox, 34);

    const maxY = Math.max(15, ...sub.map((r) => Number(r[key]) || 0)) * 1.18;
    const xFor = (hor) =>
      horizons.length === 1 ? ox + pw / 2 : ox + ((hor - horizons[0]) / Math.max(1, horizons[horizons.length - 1] - horizons[0])) * pw;
    const yFor = (v) => ty + (1 - v / maxY) * ph;

    horizons.forEach((hor) => {
      const px = xFor(hor);
      ctx.fillStyle = "#334155";
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(`+${hor}m`, px, ty + ph + 18);
    });

    models.forEach((mid, idx) => {
      const color = palette[idx % palette.length];
      const pts = horizons
        .map((hor) => {
          const row = sub.find((r) => r.model_id === mid && Number(r.horizon_minutes || 30) === hor);
          const v = Number(row?.[key]);
          return Number.isFinite(v) ? { x: xFor(hor), y: yFor(v) } : null;
        })
        .filter(Boolean);
      if (!pts.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.stroke();
      ctx.fillStyle = color;
      pts.forEach((p) => {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.8, 0, Math.PI * 2);
        ctx.fill();
      });
    });
  };

  drawPanel(54, 370, `A. MAE vs Horizon (${primaryHist}m lookback, ${primaryCad}m dt)`, "mae");
  drawPanel(478, w - 510, "B. Conformal Interval Width (mg/dL) vs Horizon", "mean_interval_width_mgdl");
}

function renderForecastingChart(tab) {
  activeForecastingChartTab = tab;
  const sandboxPanel = $("forecasting-sandbox-controls");
  if (sandboxPanel) sandboxPanel.hidden = tab !== "sandbox" && tab !== "mcu_fan";
  const mcuControls = $("forecasting-mcu-controls");
  if (mcuControls) mcuControls.hidden = tab !== "mcu_fan";
  refreshActionAvailability();

  const canvas = $("forecasting-chart-canvas");
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const snap = forecastingSnapshot || {};
  const isSyn = Boolean(snap.is_synthetic);

  if (tab === "accuracy") {
    drawForecastingAccuracyCanvas(ctx, w, h, snap);
  } else if (tab === "intervals") {
    drawForecastingIntervalsCanvas(ctx, w, h, snap);
  } else if (tab === "robustness") {
    drawForecastingRobustnessCanvas(ctx, w, h, snap);
  } else if (tab === "sandbox") {
    drawForecastingSandboxCanvas(ctx, w, h, forecastingSandboxResult);
  } else if (tab === "mcu_fan") {
    drawForecastingMcuFanCanvas(ctx, w, h, forecastingMcuFanResult);
  } else if (tab === "edge") {
    drawForecastingEdgeCanvas(ctx, w, h, snap);
  }

  if (tab !== "mcu_fan" && (isSyn || (!snap.study_loaded && tab === "sandbox"))) {
    drawSyntheticBanner(ctx, w - 275, 16);
  }
}

function drawEmptyForecastingCanvas(ctx, w, h, message) {
  ctx.fillStyle = "#475569";
  ctx.font = "13px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(message, w / 2, h / 2);
  ctx.textAlign = "left";
}

function drawForecastingAccuracyCanvas(ctx, w, h, snap) {
  const summary = Array.isArray(snap.summary_table) ? snap.summary_table : [];
  const gly = Array.isArray(snap.by_glycemic_range) ? snap.by_glycemic_range : [];
  $("forecasting-chart-explanation").innerHTML =
    "<h3>Held-out test MAE &amp; glycemic-range stratification</h3>" +
    "<p>Left: pooled held-out MAE vs subject-level mean MAE across models. Right: MAE stratified by ground-truth target zone (&lt;70 hypoglycemia, 70–180 euglycemia, &gt;180 hyperglycemia). Lower bars indicate smaller prediction error.</p>";

  if (!summary.length) {
    drawEmptyForecastingCanvas(ctx, w, h, "No held-out model summary loaded yet. Load or run a study above.");
    return;
  }

  const palette = ["#1b4965", "#2a7f62", "#b45309", "#9b2226"];
  const leftX = 58;
  const leftW = 355;
  const topY = 58;
  const plotH = h - 118;
  const maxMae = Math.max(20, ...summary.map((r) => Number(r.mae) || 0), ...gly.map((r) => Number(r.mae) || 0)) * 1.15;

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.fillText("A. Overall Held-Out Test MAE (mg/dL)", leftX, 34);

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(leftX, topY, leftW, plotH);

  const barStep = leftW / Math.max(summary.length, 1);
  summary.forEach((row, idx) => {
    const val = Number(row.mae) || 0;
    const bh = (val / maxMae) * (plotH - 28);
    const bx = leftX + idx * barStep + barStep * 0.18;
    const bw = barStep * 0.64;
    const by = topY + plotH - bh;
    ctx.fillStyle = palette[idx % palette.length];
    ctx.fillRect(bx, by, bw, bh);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(val.toFixed(2), bx + bw / 2, by - 6);
    ctx.fillStyle = "#334155";
    ctx.font = "11px system-ui, sans-serif";
    const shortName = String(row.model_id || "").replace("iints-", "").replace("-glucose-v1", "");
    ctx.fillText(shortName.slice(0, 14), bx + bw / 2, topY + plotH + 18);
  });

  const rightX = 475;
  const rightW = w - rightX - 32;
  ctx.textAlign = "left";
  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.fillText("B. MAE by Target Glycemic Stratum (mg/dL)", rightX, 34);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(rightX, topY, rightW, plotH);

  if (gly.length) {
    const strata = [
      { key: "hypo_lt_70", shortKey: "hypo", label: "<70 mg/dL", color: "#b91c1c" },
      { key: "target_70_180", shortKey: "target", label: "70–180", color: "#0f766e" },
      { key: "hyper_gt_180", shortKey: "hyper", label: ">180 mg/dL", color: "#b45309" }
    ];
    const models = summary.map((r) => r.model_id);
    const groupW = rightW / Math.max(models.length, 1);
    models.forEach((mid, mIdx) => {
      const gx = rightX + mIdx * groupW + 10;
      const subW = (groupW - 20) / strata.length;
      strata.forEach((st, sIdx) => {
        const match = gly.find((g) => g.model_id === mid && (g.glycemic_range === st.key || g.glycemic_range === st.shortKey));
        const val = Number(match?.mae) || 0;
        const bh = (val / maxMae) * (plotH - 34);
        const bx = gx + sIdx * subW;
        const by = topY + plotH - bh;
        ctx.fillStyle = st.color;
        ctx.fillRect(bx, by, Math.max(8, subW - 3), bh);
      });
      ctx.fillStyle = "#334155";
      ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "center";
      const shortName = String(mid || "").replace("iints-", "").replace("-glucose-v1", "");
      ctx.fillText(shortName.slice(0, 14), rightX + mIdx * groupW + groupW / 2, topY + plotH + 18);
    });
    strata.forEach((st, idx) => {
      const lx = rightX + 12 + idx * 118;
      ctx.fillStyle = st.color;
      ctx.fillRect(lx, topY + 10, 10, 10);
      ctx.fillStyle = "#334155";
      ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(st.label, lx + 14, topY + 19);
    });
  }
  ctx.textAlign = "left";
}

function drawForecastingRobustnessCanvas(ctx, w, h, snap) {
  const rob = Array.isArray(snap.robustness_summary) ? snap.robustness_summary : [];
  $("forecasting-chart-explanation").innerHTML =
    "<h3>CGM sensor fault robustness curves</h3>" +
    "<p>Left: subject-level MAE across 0, 5, 15, and 30 minutes of CGM signal dropout with causal last-observation-carried-forward (LOCF). Right: clean vs colored AR(1) noise (10 mg/dL) vs 10-minute sensor lag. Predictions are always scored against unperturbed future glucose.</p>";

  if (!rob.length) {
    drawEmptyForecastingCanvas(ctx, w, h, "No CGM robustness benchmark table found in this study folder.");
    return;
  }

  const palette = ["#1b4965", "#2a7f62", "#b45309", "#9b2226"];
  const models = [...new Set(rob.map((r) => r.model_id))];
  const maxY = Math.max(22, ...rob.map((r) => Number(r.mean_subject_mae) || 0)) * 1.12;
  const minY = Math.max(0, Math.min(...rob.map((r) => Number(r.mean_subject_mae) || 0)) * 0.85);

  const lx = 58;
  const lw = 365;
  const ty = 58;
  const ph = h - 118;

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.fillText("A. Dropout + LOCF Duration (0 → 30 min)", lx, 34);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(lx, ty, lw, ph);

  const dropRows = rob.filter((r) => r.family === "clean" || r.family === "dropout_locf");
  models.forEach((mid, idx) => {
    const pts = dropRows
      .filter((r) => r.model_id === mid)
      .sort((a, b) => Number(a.severity_value) - Number(b.severity_value));
    if (!pts.length) return;
    ctx.strokeStyle = palette[idx % palette.length];
    ctx.fillStyle = palette[idx % palette.length];
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((pt, pIdx) => {
      const x = lx + 20 + (Number(pt.severity_value) / 30) * (lw - 40);
      const y = ty + ph - ((Number(pt.mean_subject_mae) - minY) / Math.max(1, maxY - minY)) * (ph - 24) - 8;
      if (pIdx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    pts.forEach((pt) => {
      const x = lx + 20 + (Number(pt.severity_value) / 30) * (lw - 40);
      const y = ty + ph - ((Number(pt.mean_subject_mae) - minY) / Math.max(1, maxY - minY)) * (ph - 24) - 8;
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    });
  });
  [0, 5, 15, 30].forEach((sev) => {
    const x = lx + 20 + (sev / 30) * (lw - 40);
    ctx.fillStyle = "#475569";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${sev}m`, x, ty + ph + 18);
  });

  const rx = 480;
  const rw = w - rx - 32;
  ctx.textAlign = "left";
  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.fillText("B. Clean vs 10 mg/dL Noise vs 10m Delay", rx, 34);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(rx, ty, rw, ph);

  const conds = [
    { id: "A_clean", label: "Clean", color: "#0f766e" },
    { id: "C_noise_10mgdl", label: "+10 Noise", color: "#b45309" },
    { id: "D_delay_10m", label: "10m Delay", color: "#9b2226" }
  ];
  const groupW = rw / Math.max(models.length, 1);
  models.forEach((mid, mIdx) => {
    const gx = rx + mIdx * groupW + 10;
    const subW = (groupW - 20) / conds.length;
    conds.forEach((c, cIdx) => {
      const row = rob.find((r) => r.model_id === mid && r.condition_id === c.id);
      const val = Number(row?.mean_subject_mae) || 0;
      const bh = (val / maxY) * (ph - 34);
      ctx.fillStyle = c.color;
      ctx.fillRect(gx + cIdx * subW, ty + ph - bh, Math.max(8, subW - 3), bh);
    });
    ctx.fillStyle = "#334155";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    const shortName = String(mid || "").replace("iints-", "").replace("-glucose-v1", "");
    ctx.fillText(shortName.slice(0, 14), rx + mIdx * groupW + groupW / 2, ty + ph + 18);
  });

  models.forEach((mid, idx) => {
    ctx.fillStyle = palette[idx % palette.length];
    ctx.fillRect(lx + 12 + idx * 90, ty + 10, 10, 10);
    ctx.fillStyle = "#334155";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "left";
    const shortName = String(mid || "").replace("iints-", "").replace("-glucose-v1", "");
    ctx.fillText(shortName.slice(0, 11), lx + 25 + idx * 90, ty + 19);
  });
}

function drawForecastingSandboxCanvas(ctx, w, h, result) {
  $("forecasting-chart-explanation").innerHTML =
    "<h3>12-sample CGM trajectory &amp; +30 min model predictions (<code>clinical_use=false</code>)</h3>" +
    "<p>Plots the 12 input readings from <code>t − 55 min</code> to <code>t = 0 min</code> alongside the perturbed sensor view and each restored model's +30 min research forecast. Never use these values for insulin dosing.</p>";

  if (!result || !Array.isArray(result.clean_window_mgdl)) {
    drawEmptyForecastingCanvas(ctx, w, h, "Click 'Evaluate window' above to compute +30 min research forecasts.");
    return;
  }

  const clean = result.clean_window_mgdl;
  const pert = result.perturbed_window_mgdl || clean;
  const preds = result.predictions || [];
  const offsets = result.sample_offsets_minutes || [-55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0];
  const horizon = Number(preds[0]?.horizon_minutes || 30);

  const allVals = [
    ...clean,
    ...pert,
    ...preds.flatMap((p) => [
      Number(p.clean_predicted_mgdl),
      Number(p.perturbed_predicted_mgdl),
      Number(p.lower_90_mgdl),
      Number(p.upper_90_mgdl)
    ])
  ].filter(Number.isFinite);

  const minG = Math.min(55, Math.floor((Math.min(...allVals) - 12) / 10) * 10);
  const maxG = Math.max(210, Math.ceil((Math.max(...allVals) + 15) / 10) * 10);

  const pad = { left: 62, right: 230, top: 48, bottom: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const xScale = (minOffset) => pad.left + ((minOffset + 55) / (55 + horizon)) * pw;
  const yScale = (mgdl) => pad.top + (1 - (mgdl - minG) / Math.max(1, maxG - minG)) * ph;

  // Target 70-180 mg/dL band
  const y180 = yScale(Math.min(maxG, 180));
  const y70 = yScale(Math.max(minG, 70));
  ctx.fillStyle = "rgba(22, 163, 74, 0.08)";
  ctx.fillRect(pad.left, y180, pw, Math.max(0, y70 - y180));

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  // Origin t = 0 vertical line
  const xOrigin = xScale(0);
  ctx.strokeStyle = "#94a3b8";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(xOrigin, pad.top);
  ctx.lineTo(xOrigin, pad.top + ph);
  ctx.stroke();
  ctx.setLineDash([]);

  [70, 180].forEach((lvl) => {
    if (lvl >= minG && lvl <= maxG) {
      const y = yScale(lvl);
      ctx.strokeStyle = lvl === 70 ? "#dc2626" : "#d97706";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + pw, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#475569";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${lvl}`, pad.left - 8, y + 4);
    }
  });

  // Clean window trajectory
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  clean.forEach((val, idx) => {
    const x = xScale(offsets[idx]);
    const y = yScale(val);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Perturbed window trajectory if active
  if (result.perturbation !== "clean") {
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    pert.forEach((val, idx) => {
      const x = xScale(offsets[idx]);
      const y = yScale(val);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const palette = ["#1b4965", "#2a7f62", "#b45309", "#7c2d12"];
  const xTarget = xScale(horizon);
  preds.forEach((p, idx) => {
    const color = palette[idx % palette.length];
    const yPred = yScale(Number(p.perturbed_predicted_mgdl));
    const yOrigin = yScale(pert[pert.length - 1]);
    const xJitter = xTarget + (idx - (preds.length - 1) / 2) * 4;

    if (Number.isFinite(Number(p.lower_90_mgdl)) && Number.isFinite(Number(p.upper_90_mgdl))) {
      const yLo = yScale(Number(p.lower_90_mgdl));
      const yHi = yScale(Number(p.upper_90_mgdl));
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xJitter, yHi);
      ctx.lineTo(xJitter, yLo);
      ctx.moveTo(xJitter - 3, yHi);
      ctx.lineTo(xJitter + 3, yHi);
      ctx.moveTo(xJitter - 3, yLo);
      ctx.lineTo(xJitter + 3, yLo);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xOrigin, yOrigin);
    ctx.lineTo(xJitter, yPred);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(xJitter, yPred, 4.5, 0, Math.PI * 2);
    ctx.fill();

    const legendY = pad.top + 16 + idx * 52;
    ctx.fillStyle = color;
    ctx.fillRect(pad.left + pw + 14, legendY - 9, 10, 10);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    const shortName = String(p.model_id || "").replace("iints-", "").replace("-glucose-v1", "");
    ctx.fillText(shortName, pad.left + pw + 28, legendY);
    ctx.fillStyle = "#475569";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(
      `+${horizon}m: ${formatNum(p.perturbed_predicted_mgdl, 1)} mg/dL (Δ${p.delta_mgdl >= 0 ? "+" : ""}${formatNum(p.delta_mgdl, 1)})`,
      pad.left + pw + 28,
      legendY + 15
    );
    if (Number.isFinite(Number(p.lower_90_mgdl)) && Number.isFinite(Number(p.upper_90_mgdl))) {
      ctx.fillStyle = "#64748b";
      ctx.font = "10px ui-monospace, monospace";
      ctx.fillText(
        `90% PI: [${formatNum(p.lower_90_mgdl, 1)}, ${formatNum(p.upper_90_mgdl, 1)}]`,
        pad.left + pw + 28,
        legendY + 29
      );
    }
  });

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`12-Sample Input (−55m → 0m) & +${horizon}m Research Predictions · ${result.perturbation_label}`, pad.left, 28);
  ctx.fillStyle = "#475569";
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.fillText("t − 55 min", pad.left + 28, pad.top + ph + 20);
  ctx.fillText("t = 0 (origin)", xOrigin, pad.top + ph + 20);
  ctx.fillText(`t + ${horizon} min`, xTarget, pad.top + ph + 20);
  ctx.textAlign = "left";
}

function drawForecastingEdgeCanvas(ctx, w, h, snap) {
  const edge = Array.isArray(snap.edge_summary) ? snap.edge_summary : [];
  $("forecasting-chart-explanation").innerHTML =
    "<h3>Batch-size-1 local inference latency (P50 vs P99) &amp; ONNX numerical parity</h3>" +
    "<p>Single-window latency measured locally without multi-sample batching inflation. Exported ONNX Runtime models verify maximum absolute parity discrepancy &lt; 10⁻³ mg/dL against PyTorch checkpoints.</p>";

  if (!edge.length) {
    drawEmptyForecastingCanvas(ctx, w, h, "No edge latency summary found in this study folder yet.");
    return;
  }

  const pad = { left: 68, right: 44, top: 58, bottom: 62 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const maxLat = Math.max(0.05, ...edge.map((r) => Number(r.p99_latency_ms) || 0)) * 1.2;

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px system-ui, sans-serif";
  ctx.fillText("Batch-Size-1 Local Inference Latency: Median (P50) vs Tail (P99) in Milliseconds", pad.left, 34);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  const step = pw / edge.length;
  edge.forEach((row, idx) => {
    const p50 = Number(row.median_latency_ms) || 0;
    const p99 = Number(row.p99_latency_ms) || 0;
    const h50 = (p50 / maxLat) * (ph - 30);
    const h99 = (p99 / maxLat) * (ph - 30);
    const gx = pad.left + idx * step + step * 0.2;
    const bw = step * 0.28;

    ctx.fillStyle = "#0f766e";
    ctx.fillRect(gx, pad.top + ph - h50, bw, h50);
    ctx.fillStyle = "#9b2226";
    ctx.fillRect(gx + bw + 6, pad.top + ph - h99, bw, h99);

    ctx.fillStyle = "#0f172a";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${p50.toFixed(3)}ms`, gx + bw / 2, pad.top + ph - h50 - 6);
    ctx.fillText(`${p99.toFixed(3)}ms`, gx + bw * 1.5 + 6, pad.top + ph - h99 - 6);

    ctx.fillStyle = "#334155";
    ctx.font = "11px system-ui, sans-serif";
    const shortName = String(row.model_id || "").replace("iints-", "").replace("-glucose-v1", "");
    ctx.fillText(shortName, pad.left + idx * step + step / 2, pad.top + ph + 20);
    ctx.fillStyle = "#64748b";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(`|Δ|=${formatNum(row.max_parity_diff_mgdl, 6)}`, pad.left + idx * step + step / 2, pad.top + ph + 36);
  });

  ctx.fillStyle = "#0f766e";
  ctx.fillRect(pad.left + 14, pad.top + 12, 10, 10);
  ctx.fillStyle = "#334155";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Median P50 (ms)", pad.left + 28, pad.top + 21);

  ctx.fillStyle = "#9b2226";
  ctx.fillRect(pad.left + 148, pad.top + 12, 10, 10);
  ctx.fillStyle = "#334155";
  ctx.fillText("Tail P99 (ms)", pad.left + 162, pad.top + 21);
}

$("forecasting-study-dir-browse-btn")?.addEventListener("click", async () => {
  const chosen = await chooseLocalPath({
    inputId: "forecasting-study-dir",
    buttonId: "forecasting-study-dir-browse-btn",
    statusId: "forecasting-status",
    title: "Choose a forecasting study / Model Registry folder",
    directory: true,
    selectedLabel: "Forecasting study folder selected"
  });
  if (chosen && engineCompatible) await loadForecastingWorkbench();
});

$("forecasting-data-path-browse-btn")?.addEventListener("click", async () => {
  const dataset = $("forecasting-dataset").value;
  if (dataset === "carelink") {
    await chooseLocalPath({
      inputId: "forecasting-data-path",
      buttonId: "forecasting-data-path-browse-btn",
      statusId: "forecasting-status",
      title: "Choose a personal CareLink CSV export (exploratory only)",
      directory: false,
      filters: [{ name: "CareLink CSV", extensions: ["csv"] }],
      selectedLabel: "CareLink CSV selected"
    });
  } else {
    await chooseLocalPath({
      inputId: "forecasting-data-path",
      buttonId: "forecasting-data-path-browse-btn",
      statusId: "forecasting-status",
      title: "Choose the folder containing official OhioT1DM XML files",
      directory: true,
      selectedLabel: "OhioT1DM XML folder selected"
    });
  }
});

$("forecasting-edge-bundle-browse-btn")?.addEventListener("click", async () => {
  const chosen = await chooseLocalPath({
    inputId: "forecasting-edge-bundle",
    buttonId: "forecasting-edge-bundle-browse-btn",
    statusId: "forecasting-edge-status",
    title: "Choose an exported .iints_edge.json or .onnx artifact",
    directory: false,
    filters: [{ name: "IINTS Edge Bundle / ONNX", extensions: ["json", "onnx"] }],
    selectedLabel: "Edge artifact selected"
  });
  if (chosen) updateDefaultEdgeCommands(chosen);
});

$("forecasting-dataset")?.addEventListener("change", () => refreshActionAvailability());
$("forecasting-study-dir")?.addEventListener("input", () => refreshActionAvailability());
$("forecasting-data-path")?.addEventListener("input", () => refreshActionAvailability());
$("forecasting-edge-bundle")?.addEventListener("input", () => {
  updateDefaultEdgeCommands($("forecasting-edge-bundle").value.trim());
  refreshActionAvailability();
});

$("forecasting-load-study-btn")?.addEventListener("click", loadForecastingWorkbench);
$("forecasting-validate-btn")?.addEventListener("click", validateForecastingDatasetAction);
$("forecasting-baselines-btn")?.addEventListener("click", runForecastingBaselinesAction);
$("forecasting-train-study-btn")?.addEventListener("click", runForecastingStudyAction);
$("forecasting-open-report-btn")?.addEventListener("click", () =>
  openPath(forecastingSnapshot?.report_md_path, "forecasting-status")
);
$("forecasting-open-dashboard-btn")?.addEventListener("click", () =>
  openPath(forecastingSnapshot?.dashboard_png_path, "forecasting-status")
);
$("forecasting-reveal-study-btn")?.addEventListener("click", () =>
  revealPath(forecastingSnapshot?.study_dir, "forecasting-status")
);

function drawForecastingMcuFanCanvas(ctx, w, h, result) {
  $("forecasting-chart-explanation").innerHTML =
    "<h3>Native <code>#![no_std]</code> Rust &lt;2 KB INT8 multi-horizon fan (+15/+30/+60/+90 min · <code>clinical_use=false</code>)</h3>" +
    "<p>Executes compiled OhioT1DM-distilled INT8 weights (<code>1,964 B</code> Micro-C12 or <code>1,216 B</code> Nano-C8, zero heap) directly inside the Rust Tauri process with 16-byte Hovorka/Wilinska PK/PD state recurrence, calibrated Lag-Safe CQR 90% intervals, and <code>P(G &lt; 70 mg/dL)</code>.</p>";

  if (!result || !Array.isArray(result.models) || !result.models.length) {
    drawEmptyForecastingCanvas(ctx, w, h, "Computing native #![no_std] Rust INT8 multi-horizon fan...");
    return;
  }

  const selKey = $("forecasting-mcu-model")?.value || "micro_c12_fault_kd";
  const primary = result.models.find((m) => m.key === selKey) || result.models[0];
  const stdRef = result.models.find((m) => m.key === "micro_c12_std");
  const clean = result.clean_window_mgdl || [];
  const pert = result.perturbed_window_mgdl || clean;
  const offsets = result.sample_offsets_minutes || [-55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0];
  const horizons = result.horizons_minutes || [15, 30, 60, 90];

  const allVals = [
    ...clean,
    ...pert,
    ...(primary.pi90_lower_mgdl || []),
    ...(primary.pi90_upper_mgdl || []),
    ...(primary.clean_median_mgdl || []),
    ...(stdRef ? stdRef.perturbed_median_mgdl || [] : [])
  ].filter(Number.isFinite);

  const minG = Math.min(50, Math.floor((Math.min(...allVals) - 14) / 10) * 10);
  const maxG = Math.max(210, Math.ceil((Math.max(...allVals) + 16) / 10) * 10);

  const pad = { left: 58, right: 288, top: 48, bottom: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const xScale = (minOff) => pad.left + ((minOff + 55) / (55 + 95)) * pw;
  const yScale = (mgdl) => pad.top + (1 - (mgdl - minG) / Math.max(1, maxG - minG)) * ph;

  // Safe target 70-180 mg/dL band + <70 hypo zone tint
  const y180 = yScale(Math.min(maxG, 180));
  const y70 = yScale(Math.max(minG, 70));
  ctx.fillStyle = "rgba(15, 118, 110, 0.07)";
  ctx.fillRect(pad.left, y180, pw, Math.max(0, y70 - y180));
  if (minG < 70) {
    ctx.fillStyle = "rgba(220, 38, 38, 0.06)";
    ctx.fillRect(pad.left, y70, pw, Math.max(0, pad.top + ph - y70));
  }

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad.left, pad.top, pw, ph);

  [70, 120, 180, 250].forEach((lvl) => {
    if (lvl >= minG && lvl <= maxG) {
      const y = yScale(lvl);
      ctx.strokeStyle = lvl === 70 ? "#dc2626" : lvl === 180 ? "#d97706" : "#e2e8f0";
      ctx.setLineDash(lvl === 120 ? [2, 4] : [5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + pw, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#475569";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${lvl}`, pad.left - 8, y + 4);
    }
  });

  const xOrigin = xScale(0);
  ctx.strokeStyle = "#94a3b8";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(xOrigin, pad.top);
  ctx.lineTo(xOrigin, pad.top + ph);
  ctx.stroke();
  ctx.setLineDash([]);

  const gOrigin = Number(pert[pert.length - 1]);
  const fanT = [0, ...horizons];
  const fanLo90 = [gOrigin, ...(primary.pi90_lower_mgdl || [])];
  const fanHi90 = [gOrigin, ...(primary.pi90_upper_mgdl || [])];
  const fanQ05 = [gOrigin, ...(primary.perturbed_quantiles_mgdl || []).map((q) => q[0])];
  const fanQ50 = [gOrigin, ...(primary.perturbed_median_mgdl || [])];
  const fanQ95 = [gOrigin, ...(primary.perturbed_quantiles_mgdl || []).map((q) => q[2])];

  // 1. Outer 90% Lag-Safe CQR conformal fan
  ctx.fillStyle = "rgba(15, 118, 110, 0.13)";
  ctx.beginPath();
  fanT.forEach((t, i) => {
    const x = xScale(t), y = yScale(fanHi90[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  for (let i = fanT.length - 1; i >= 0; i--) {
    ctx.lineTo(xScale(fanT[i]), yScale(fanLo90[i]));
  }
  ctx.closePath();
  ctx.fill();

  // 2. Inner non-crossing [Q05, Q95] quantile cone
  ctx.fillStyle = "rgba(15, 118, 110, 0.22)";
  ctx.beginPath();
  fanT.forEach((t, i) => {
    const x = xScale(t), y = yScale(fanQ95[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  for (let i = fanT.length - 1; i >= 0; i--) {
    ctx.lineTo(xScale(fanT[i]), yScale(fanQ05[i]));
  }
  ctx.closePath();
  ctx.fill();

  // 3. Clean CGM history (-55m .. 0m)
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 2.3;
  ctx.beginPath();
  clean.forEach((v, i) => {
    const x = xScale(offsets[i]), y = yScale(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // 4. Perturbed CGM input & comparative curves when sensor fault is active
  if (result.perturbation !== "clean") {
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2.0;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    pert.forEach((v, i) => {
      const x = xScale(offsets[i]), y = yScale(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Clean-input reference forecast (slate dotted)
    const cleanMed = [Number(clean[clean.length - 1]), ...(primary.clean_median_mgdl || [])];
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    fanT.forEach((t, i) => {
      const x = xScale(t), y = yScale(cleanMed[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Standard non-fault-hardened INT8 comparison curve (amber dashed)
    if (stdRef && primary.key !== "micro_c12_std") {
      const stdMed = [gOrigin, ...(stdRef.perturbed_median_mgdl || [])];
      ctx.strokeStyle = "#d97706";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      fanT.forEach((t, i) => {
        const x = xScale(t), y = yScale(stdMed[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // 5. Primary INT8 Q50 multi-horizon trajectory
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  fanT.forEach((t, i) => {
    const x = xScale(t), y = yScale(fanQ50[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  horizons.forEach((hor, idx) => {
    const x = xScale(hor);
    const y = yScale(primary.perturbed_median_mgdl[idx]);
    ctx.fillStyle = "#0f766e";
    ctx.beginPath();
    ctx.arc(x, y, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#334155";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`+${hor}m`, x, pad.top + ph + 20);
  });
  ctx.fillText("-55m", xScale(-55) + 14, pad.top + ph + 20);
  ctx.fillText("0m", xOrigin, pad.top + ph + 20);

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 12.5px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`${primary.label} · ${result.perturbation_label}`, pad.left, 28);

  // Right-side HUD: ROM, latency, PK/PD state & per-horizon Q50 [PI90] + P(G<70) bars
  const rx = pad.left + pw + 16;
  const pk = result.pkpd_origin_state || {};
  const pg = result.physics_gate || {};
  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 11.5px system-ui, sans-serif";
  ctx.fillText("Rust #![no_std] INT8 Telemetry", rx, pad.top + 8);
  ctx.fillStyle = "#475569";
  ctx.font = "10.5px ui-monospace, monospace";
  ctx.fillText(`ROM: ${primary.rom_bytes} B · PK/PD RAM: ${primary.pkpd_sram_bytes} B`, rx, pad.top + 24);
  ctx.fillText(`Latency: ${formatNum(primary.latency_us, 1)} µs (12 outputs/pass)`, rx, pad.top + 38);
  ctx.fillText(`IOB: ${formatNum(pk.iob_units, 2)} U · COB: ${formatNum(pk.cob_grams, 1)} g`, rx, pad.top + 52);
  ctx.fillStyle = Number(pg.gate || 0) > 0.05 ? "#7c3aed" : "#0f766e";
  ctx.fillText(
    `Gate g_phys: ${formatNum((Number(pg.gate || 0)) * 100, 0)}% (${pg.fault_branch_executed ? "fault active" : "lazy bypass"})`,
    rx,
    pad.top + 66
  );

  horizons.forEach((hor, idx) => {
    const by = pad.top + 88 + idx * 54;
    const med = Number(primary.perturbed_median_mgdl[idx]);
    const lo = Number(primary.pi90_lower_mgdl[idx]);
    const hi = Number(primary.pi90_upper_mgdl[idx]);
    const hp = Math.max(0, Math.min(1, Number(primary.hypo_prob[idx])));

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px ui-monospace, monospace";
    ctx.fillText(`+${hor}m: ${med.toFixed(1)} mg/dL [${lo.toFixed(0)}, ${hi.toFixed(0)}]`, rx, by);

    const barW = 190;
    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(rx, by + 7, barW, 8);
    ctx.fillStyle = hp >= 0.35 ? "#dc2626" : hp >= 0.15 ? "#d97706" : "#0f766e";
    ctx.fillRect(rx, by + 7, barW * hp, 8);

    ctx.fillStyle = "#475569";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(`P(G < 70): ${(hp * 100).toFixed(1)}%`, rx, by + 27);
  });

  if (result.perturbation !== "clean" && stdRef && primary.key !== "micro_c12_std") {
    ctx.fillStyle = "#b45309";
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(`Amber dashed: Standard INT8 (+30m=${formatNum(stdRef.perturbed_median_mgdl[1], 1)})`, rx, pad.top + ph - 4);
  }
}

$("forecasting-window-preset")?.addEventListener("change", () => {
  const preset = $("forecasting-window-preset").value;
  if (FORECASTING_WINDOW_PRESETS[preset]) {
    $("forecasting-window-values").value = FORECASTING_WINDOW_PRESETS[preset];
    if (preset === "rising_postmeal") {
      $("forecasting-mcu-bolus-u").value = "0.0";
      $("forecasting-mcu-carbs-g").value = "35";
    } else if (preset === "falling_hypo_approach") {
      $("forecasting-mcu-bolus-u").value = "2.5";
      $("forecasting-mcu-carbs-g").value = "0";
    } else if (preset === "stable_euglycemia") {
      $("forecasting-mcu-bolus-u").value = "0.0";
      $("forecasting-mcu-carbs-g").value = "0";
    }
    if (activeForecastingChartTab === "mcu_fan") {
      void evaluateForecastingMcuFan();
    } else {
      void evaluateForecastingSandboxWindow();
    }
  }
});
$("forecasting-window-perturbation")?.addEventListener("change", () => {
  if (activeForecastingChartTab === "mcu_fan") {
    void evaluateForecastingMcuFan();
  } else {
    void evaluateForecastingSandboxWindow();
  }
});
$("forecasting-predict-window-btn")?.addEventListener("click", () => {
  if (activeForecastingChartTab === "mcu_fan") {
    void evaluateForecastingMcuFan();
  } else {
    void evaluateForecastingSandboxWindow();
  }
});
$("forecasting-mcu-model")?.addEventListener("change", () => {
  if (forecastingMcuFanResult) {
    renderForecastingChart("mcu_fan");
  } else {
    void evaluateForecastingMcuFan();
  }
});
for (const id of [
  "forecasting-mcu-basal",
  "forecasting-mcu-bolus-u",
  "forecasting-mcu-bolus-ago",
  "forecasting-mcu-carbs-g",
  "forecasting-mcu-meal-ago"
]) {
  $(id)?.addEventListener("change", () => {
    if (activeForecastingChartTab === "mcu_fan") {
      void evaluateForecastingMcuFan();
    }
  });
}

$("forecasting-edge-bench-btn")?.addEventListener("click", runForecastingEdgeBenchmarkAction);
$("forecasting-edge-copy-cmd-btn")?.addEventListener("click", async () => {
  const text = $("forecasting-edge-commands").textContent || "";
  try {
    await navigator.clipboard.writeText(text);
    setText("forecasting-edge-status", "Copied Jetson Orin Nano TensorRT & worker commands to clipboard.");
  } catch (error) {
    setText("forecasting-edge-status", `Clipboard copy unavailable: ${errorMessage(error)}`);
  }
});

document.querySelectorAll("[data-fc-chart]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-fc-chart]").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    renderForecastingChart(btn.dataset.fcChart);
    if (btn.dataset.fcChart === "sandbox" && !forecastingSandboxResult && engineCompatible) {
      void evaluateForecastingSandboxWindow({ silentStatus: true });
    } else if (btn.dataset.fcChart === "mcu_fan" && !forecastingMcuFanResult) {
      void evaluateForecastingMcuFan({ silentStatus: true });
    }
  });
});

document.querySelectorAll("[data-fc-table]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-fc-table]").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    renderForecastingEvidenceTable(btn.dataset.fcTable);
  });
});

// ============================================================================
// Overview Executive Counters & Command Palette (Ctrl+K)
// ============================================================================

function renderOverviewForecasting(payload) {
  const caps = payload?.capabilities;
  if (!caps) {
    setText("ov-kpi-forecasting", "Not checked");
    setText("ov-kpi-forecasting-sub", "Runtime availability has not been verified");
    return;
  }
  const count = Array.isArray(payload.registry_entries) ? payload.registry_entries.length : 0;
  setText("ov-kpi-forecasting", payload.study_loaded ? `${count} registered ${count === 1 ? "model" : "models"}` : "No study loaded");
  const runtime = caps.onnxruntime_available === true ? "ONNX Runtime available"
    : caps.onnxruntime_available === false ? "ONNX Runtime missing" : "ONNX Runtime not checked";
  setText("ov-kpi-forecasting-sub", `${payload.dataset_id || "Local forecasting"} · ${runtime}`);
}

async function refreshOverviewCounters() {
  try {
    const wfPayload = await call("list_workflows");
    const count = (wfPayload.workflows || []).length;
    if (count) {
      workflows = wfPayload.workflows;
      setText("ov-kpi-protocols", String(count));
      setText("ov-kpi-protocols-sub", "Seeded deterministic scenarios");
    }
  } catch (_err) {
    // Keep default indicator if workflows are unavailable
  }

  try {
    const fcPayload = await call("forecasting_workbench_status", {
      studyDir: $("forecasting-study-dir")?.value.trim() || "results/neural_forecasting_v1"
    });
    renderOverviewForecasting(fcPayload);
  } catch (_err) {
    renderOverviewForecasting(null);
    setText("ov-kpi-forecasting", "Check unavailable");
  }
}

$("ov-jump-run-btn")?.addEventListener("click", () => setActiveView("run"));
$("ov-jump-forecasting-btn")?.addEventListener("click", () => setActiveView("forecasting"));
$("ov-jump-results-btn")?.addEventListener("click", () => setActiveView("results"));
$("ov-jump-research-btn")?.addEventListener("click", () => setActiveView("research"));

const COMMAND_PALETTE_ITEMS = [
  { title: "Go to Overview", subtitle: "Workbench command center & diagnostics", badge: "Ctrl+1", run: () => setActiveView("overview") },
  { title: "Go to Run Protocols", subtitle: "Select and execute seeded simulation scenarios", badge: "Ctrl+2", run: () => setActiveView("run") },
  { title: "Go to Inspect Results & Digital Twin", subtitle: "Glucose trajectories, compartment fluxes, and MDMP check", badge: "Ctrl+3", run: () => setActiveView("results") },
  { title: "Go to Reproducibility Package", subtitle: "FAIR RO-Crate metadata, checksums, and audit export", badge: "Ctrl+4", run: () => setActiveView("reproducibility") },
  { title: "Go to Neural Forecasting & Jetson Edge", subtitle: "Persistence, Ridge, PyTorch GRU/TCN, CGM faults & ONNX latency", badge: "Ctrl+5", run: () => setActiveView("forecasting") },
  { title: "Go to Local AI Review", subtitle: "Summarize deterministic SDK outputs with local Ollama", badge: "Ctrl+6", run: () => setActiveView("ai") },
  { title: "Action: Explain & Visualize Loaded Results with MedGemma 2", subtitle: "5-band TIR, GRI gauge, trajectory pins, and grounded Dutch/English briefing", badge: "MedGemma", run: () => { setActiveView("results"); void explainResultsWithMedgemma(); } },
  { title: "Go to Foundation AI & Visualizer", subtitle: "GlucoFM v2 reproduction & Clarke Error Grid", badge: "Ctrl+7", run: () => setActiveView("foundation") },
  { title: "Go to Cross-Scale Research Tools", subtitle: "AlphaFold 3D, SBML/libRoadRunner, COPASI, CellML, FMI, BindingDB", badge: "Ctrl+8", run: () => setActiveView("research") },
  { title: "Go to Scientific Portfolio", subtitle: "Traceable local evidence dossier & manifest", badge: "Ctrl+9", run: () => setActiveView("eucys") },
  { title: "Go to Evidence Sources", subtitle: "Curated scientific portals and integration boundaries", badge: "View", run: () => setActiveView("evidence") },
  { title: "Go to Settings & Maintenance", subtitle: "Default paths, seeds, Ollama host, and SDK/App updates", badge: "Ctrl+,", run: () => setActiveView("settings") },
  { title: "Action: Run Engine Diagnostics", subtitle: "Verify Python SDK, PyTorch, ONNX Runtime, Ollama, and optional modules", badge: "Action", run: () => { setActiveView("overview"); void runDiagnostics(); } },
  { title: "Action: Load Saved Neural Forecasting Study", subtitle: "Reload Model Registry, robustness tables, and ONNX benchmarks", badge: "Action", run: () => { setActiveView("forecasting"); void loadForecastingWorkbench(); } },
  { title: "Action: Open Default Output Folder", subtitle: "Reveal configured simulation output directory", badge: "Action", run: () => { void openOutputFolder(); } },
  { title: "Action: Open Workbench User Guide", subtitle: "Open official documentation in default browser", badge: "Docs", run: () => { void openUserGuide(); } }
];

let cmdPaletteFiltered = [...COMMAND_PALETTE_ITEMS];
let cmdPaletteSelectedIndex = 0;

function renderCommandPaletteList() {
  const list = $("command-palette-list");
  if (!list) return;
  list.replaceChildren();
  if (!cmdPaletteFiltered.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No matching workspace or action.";
    list.appendChild(empty);
    return;
  }
  cmdPaletteFiltered.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `cmd-palette-item${idx === cmdPaletteSelectedIndex ? " is-selected" : ""}`;
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", String(idx === cmdPaletteSelectedIndex));
    btn.innerHTML = `<div><strong>${escapeHtml(item.title)}</strong><small>${escapeHtml(item.subtitle)}</small></div><span class="cmd-palette-meta">${escapeHtml(item.badge)}</span>`;
    btn.addEventListener("click", () => {
      closeCommandPalette();
      item.run();
    });
    list.appendChild(btn);
  });
}

function openCommandPalette() {
  const backdrop = $("command-palette-backdrop");
  const input = $("command-palette-input");
  if (!backdrop || !input) return;
  backdrop.hidden = false;
  input.value = "";
  cmdPaletteFiltered = [...COMMAND_PALETTE_ITEMS];
  cmdPaletteSelectedIndex = 0;
  renderCommandPaletteList();
  input.focus();
}

function closeCommandPalette() {
  const backdrop = $("command-palette-backdrop");
  if (backdrop) backdrop.hidden = true;
}

$("cmd-palette-open-btn")?.addEventListener("click", openCommandPalette);
$("command-palette-close-btn")?.addEventListener("click", closeCommandPalette);
$("command-palette-backdrop")?.addEventListener("click", (event) => {
  if (event.target === $("command-palette-backdrop")) closeCommandPalette();
});
$("command-palette-input")?.addEventListener("input", () => {
  const q = $("command-palette-input").value.trim().toLowerCase();
  cmdPaletteFiltered = COMMAND_PALETTE_ITEMS.filter(
    (item) => !q || item.title.toLowerCase().includes(q) || item.subtitle.toLowerCase().includes(q) || item.badge.toLowerCase().includes(q)
  );
  cmdPaletteSelectedIndex = 0;
  renderCommandPaletteList();
});
$("command-palette-input")?.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown") {
    event.preventDefault();
    if (cmdPaletteFiltered.length) {
      cmdPaletteSelectedIndex = (cmdPaletteSelectedIndex + 1) % cmdPaletteFiltered.length;
      renderCommandPaletteList();
    }
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    if (cmdPaletteFiltered.length) {
      cmdPaletteSelectedIndex = (cmdPaletteSelectedIndex - 1 + cmdPaletteFiltered.length) % cmdPaletteFiltered.length;
      renderCommandPaletteList();
    }
  } else if (event.key === "Enter") {
    event.preventDefault();
    const chosen = cmdPaletteFiltered[cmdPaletteSelectedIndex];
    if (chosen) {
      closeCommandPalette();
      chosen.run();
    }
  }
});
remoteComputeController = createRemoteCompute({
  call,
  pickFolder: () => chooseLocalPath({inputId: "remote-output", buttonId: "remote-output-browse-btn",
    statusId: "remote-download-status", title: "Choose local Jetson results folder", directory: true,
    selectedLabel: "Local results folder selected"}),
  openStudy: async (path) => {
    $("forecasting-study-dir").value = path;
    loadedViews.add("forecasting");
    if (!await loadForecastingWorkbench()) throw new Error("Download verified, but this study could not be loaded in the forecasting view. Check the local Python engine and study files.");
    setActiveView("forecasting");
  }
});
initializeNativeInteractionPolicy();
initializeFormState();
initializeMoleculeViewer();
initializeKeyboardShortcuts();
const initialSettings = initializeSettings();
initializeNavigation();
refreshActionAvailability();
await loadStatus();
if (initialSettings.autoDiagnostics) {
  await runDiagnostics();
} else {
  $("diagnostics-grid").replaceChildren(
    diagnosticRow("Diagnostics", "Automatic startup check disabled in Settings.", "info")
  );
}
