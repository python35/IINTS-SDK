// Remote jobs use the same registered compute client as the CLI. No credentials
// or shell commands enter the webview. One request at a time; stale node replies
// cannot restore controls belonging to the previous node.
export function createRemoteCompute({ call, openStudy, pickFolder }) {
  const $ = (id) => document.getElementById(id);
  const text = (id, value) => { $(id).textContent = String(value); };
  const make = (tag, value, className) => {
    const el = document.createElement(tag);
    if (value != null) el.textContent = String(value);
    if (className) el.className = className;
    return el;
  };
  let connected = false, busy = false, visible = false, timer = null, epoch = 0;
  let selected = null, imported = null, aliases = [];
  const node = () => $("remote-node").value;
  const request = (action, extra = {}) => call("remote_compute", { request: { action, node_id: node(), ...extra } });
  const numeric = (id, min, max) => {
    const raw = $(id).value.trim();
    const n = raw === "" ? NaN : Number(raw);
    if (!Number.isInteger(n) || n < min || n > max) throw new Error(`${id.replace("remote-", "")}: enter a whole number from ${min} to ${max}.`);
    return n;
  };
  const value = (n, unit = "") => n == null || !Number.isFinite(Number(n)) ? "Unavailable" : `${Number(n).toLocaleString(undefined, {maximumFractionDigits: 2})}${unit}`;

  function availability() {
    const hasNode = Boolean(node());
    $("remote-node").disabled = busy;
    for (const id of ["remote-connect-btn", "remote-refresh-btn"]) $(id).disabled = busy || !hasNode;
    $("remote-reload-nodes-btn").disabled = busy;
    const ohio = $("remote-preset").value === "ohio_study";
    $("remote-dataset-field").hidden = !ohio;
    $("remote-dataset-key").disabled = busy;
    $("remote-subjects").disabled = busy || ohio;
    for (const id of ["remote-preset", "remote-seed", "remote-epochs"]) $(id).disabled = busy;
    $("remote-submit-btn").disabled = busy || !connected || (ohio && !$("remote-dataset-key").value);
    $("remote-job-refresh-btn").disabled = busy || !selected;
    $("remote-cancel-btn").disabled = busy || !["queued", "running"].includes(selected?.status);
    $("remote-download-btn").disabled = busy || selected?.status !== "succeeded" || !selected?.artifact_manifest_sha256;
    $("remote-open-study-btn").hidden = !imported;
    $("remote-open-study-btn").disabled = busy;
    $("remote-output-browse-btn").disabled = busy;
    $("remote-output").disabled = busy;
    $("remote-hardware").setAttribute("aria-busy", String(busy));
    text("remote-preset-help", ohio
      ? "Uses the chosen dataset alias already registered on the remote worker. No local data is uploaded."
      : "Uses synthetic data generated on the worker. No local patient data is uploaded.");
  }

  function resetJob() {
    selected = null;
    text("remote-selected-label", "No job selected");
    text("remote-job-detail", "Select a job to inspect its actual progress and logs.");
    text("remote-logs", "No logs loaded.");
    $("remote-progress").value = 0;
  }

  function resetNode() {
    epoch++;
    connected = false; aliases = []; imported = null;
    resetJob();
    $("remote-jobs").replaceChildren(make("p", "Check this connection to load its queue.", "muted"));
    $("remote-hardware").replaceChildren(make("p", "Hardware not checked for this node.", "muted"));
    $("remote-dataset-key").replaceChildren(make("option", "No remote dataset aliases loaded"));
    $("remote-dataset-key").value = "";
    text("remote-connection-state", "Not checked");
    text("remote-probe-time", "No current hardware readings for this node.");
    text("remote-status", "Check the selected connection.");
    text("remote-submit-status", "Check a connection before submitting.");
    text("remote-download-status", "Only completed jobs with a matching SHA-256 manifest can be imported.");
    availability();
  }

  function renderProbe(payload) {
    connected = payload.reachable === true;
    text("remote-connection-state", connected ? `Connected · ${payload.transport} · ${value(payload.roundtrip_ms, " ms")}` : "Unavailable");
    const caps = payload.capabilities || {}, pt = caps.pytorch || {}, trt = caps.tensorrt || {};
    const live = caps.tegrastats_live || {};
    const rows = [
      ["Worker", caps.board_model || caps.hostname || "Unknown"],
      ["CUDA / GPU", pt.cuda_available ? (pt.device_name || "CUDA available") : "CUDA unavailable / CPU only"],
      ["TensorRT", trt.available ? (trt.python_version || "Available") : "Unavailable"],
      ["Disk free", value(caps.disk?.free_gb, " GiB")],
      ["RAM available", value(caps.memory?.ram_available_mb, " MiB")],
      ["Input power · snapshot", value(live.vdd_in_mw, " mW")],
      ["GPU temperature · snapshot", value(live.gpu_temp_c, " °C")],
      ["GPU utilization · snapshot", value(live.gpu_util_pct, "%")],
    ];
    $("remote-hardware").replaceChildren(...rows.map(([label, reading]) => {
      const card = make("div", null, "remote-hardware-card");
      card.append(make("span", label), make("strong", reading));
      return card;
    }));
    text("remote-probe-time", `Last hardware snapshot: ${new Date().toLocaleTimeString()}. Missing readings remain unavailable.`);
    aliases = caps.worker?.security_policy?.registered_dataset_aliases || [];
    const previous = $("remote-dataset-key").value;
    const options = [make("option", "Choose a registered dataset alias")];
    options[0].value = "";
    for (const alias of aliases) { const option = make("option", alias); option.value = alias; options.push(option); }
    $("remote-dataset-key").replaceChildren(...options);
    $("remote-dataset-key").value = aliases.includes(previous) ? previous : "";
  }

  function renderJob(payload) {
    selected = payload.job;
    const pct = Number(selected.progress_pct);
    $("remote-progress").value = Number.isFinite(pct) ? Math.min(100, Math.max(0, pct)) : 0;
    text("remote-selected-label", `${selected.experiment_name} · ${selected.status}`);
    text("remote-job-detail", `${selected.job_id} · ${value(pct, "%")} · ${selected.progress_message || "No progress message"}${selected.error_summary ? `\n${selected.error_summary}` : ""}`);
    if (payload.logs) text("remote-logs", `STDOUT\n${payload.logs.stdout || "No output yet."}\n\nSTDERR\n${payload.logs.stderr || "No errors reported."}`);
    for (const row of $("remote-jobs").children) {
      if (row.dataset?.jobId === selected.job_id) {
        row.children[1].textContent = selected.status;
        row.children[1].className = `remote-job-state ${selected.status}`;
        row.children[2].textContent = value(selected.progress_pct, "%");
      }
    }
  }

  async function inspect(jobId) {
    const generation = epoch;
    const payload = await request("job", {job_id: jobId});
    if (epoch === generation) renderJob(payload);
  }

  async function refresh() {
    const generation = epoch;
    connected = false;
    text("remote-connection-state", "Checking…");
    text("remote-status", "Contacting the registered worker…");
    try {
      const payload = await request("refresh", selected ? {job_id: selected.job_id} : {});
      if (epoch !== generation) return;
      renderProbe(payload.probe);
      const jobs = payload.jobs || [];
      $("remote-jobs").replaceChildren(...jobs.map((job) => {
        const row = make("button", null, "remote-job-row");
        row.type = "button";
        row.dataset.jobId = job.job_id;
        row.setAttribute("aria-pressed", String(selected?.job_id === job.job_id));
        const name = make("span", null, "remote-job-name");
        name.append(make("strong", job.experiment_name), make("small", `${job.job_id} · ${job.job_type}`));
        row.append(name, make("span", job.status, `remote-job-state ${job.status}`), make("span", value(job.progress_pct, "%")));
        row.disabled = busy;
        row.addEventListener("click", () => run(async () => {
          resetJob();
          text("remote-logs", "Loading selected job…");
          await inspect(job.job_id);
          for (const sibling of $("remote-jobs").children) sibling.setAttribute("aria-pressed", String(sibling === row));
        }));
        return row;
      }));
      if (!jobs.length) $("remote-jobs").append(make("p", "No remote jobs yet. Submit an experiment to begin.", "muted"));
      if (payload.selected) renderJob(payload.selected);
      if (payload.selected_error) { resetJob(); text("remote-job-detail", payload.selected_error); }
      text("remote-status", `${jobs.length} recent jobs · refreshed ${new Date().toLocaleTimeString()}`);
    } catch (error) {
      connected = false;
      text("remote-connection-state", "Connection unavailable");
      text("remote-probe-time", "Readings below are not current. Reconnect to refresh.");
      $("remote-hardware").replaceChildren(make("p", "No current connection or hardware readings.", "muted"));
      $("remote-jobs").replaceChildren(make("p", "Queue could not be refreshed.", "muted"));
      resetJob();
      throw error;
    }
  }

  function schedule() {
    if (timer) clearTimeout(timer);
    timer = null;
    if (visible && $("remote-live").checked) {
      timer = setTimeout(() => { if (!busy) void run(refresh); else schedule(); }, 30000);
    }
  }

  async function run(task, statusId = "remote-status") {
    if (busy) return;
    busy = true; availability();
    for (const row of $("remote-jobs").children) if (row.tagName?.toLowerCase() === "button") row.disabled = true;
    try { await task(); }
    catch (error) { text(statusId, `Request failed: ${String(error).replace(/^Error:\s*/i, "")}`); }
    finally {
      busy = false; availability();
      for (const row of $("remote-jobs").children) if (row.tagName?.toLowerCase() === "button") row.disabled = false;
      schedule();
    }
  }

  async function load() {
    await run(async () => {
      text("remote-connection-state", "Reading saved connections…");
      text("remote-status", "Loading the existing compute-node registry…");
      const payload = await call("remote_compute", {request: {action: "nodes"}});
      const previous = node();
      $("remote-node").replaceChildren(...(payload.nodes || []).map((record) => {
        const option = make("option", `${record.node_id} · ${record.transport}`);
        option.value = record.node_id;
        return option;
      }));
      $("remote-node").value = payload.nodes?.some((record) => record.node_id === previous) ? previous : (payload.default_node || "");
      resetNode();
      if (node()) await refresh();
      else {
        text("remote-connection-state", "No remote connections registered");
        text("remote-status", "Register an SSH or HTTP worker with iints compute register, then reload connections. The local in-process CLI worker is not a persistent remote server.");
      }
    });
  }

  $("remote-node").addEventListener("change", resetNode);
  $("remote-connect-btn").addEventListener("click", () => run(refresh));
  $("remote-refresh-btn").addEventListener("click", () => run(refresh));
  $("remote-reload-nodes-btn").addEventListener("click", load);
  $("remote-live").addEventListener("change", schedule);
  for (const id of ["remote-preset", "remote-dataset-key"]) $(id).addEventListener("change", availability);
  $("remote-output-browse-btn").addEventListener("click", pickFolder);
  $("remote-job-refresh-btn").addEventListener("click", () => run(() => inspect(selected.job_id)));
  $("remote-submit-btn").addEventListener("click", () => run(async () => {
    if (!connected) throw new Error("Check the remote connection first.");
    const payload = { preset: $("remote-preset").value || "synthetic_baselines",
      seed: numeric("remote-seed", 0, 2147483647), subjects: numeric("remote-subjects", 2, 50),
      epochs: numeric("remote-epochs", 1, 100) };
    if (payload.preset === "ohio_study") {
      payload.dataset_key = $("remote-dataset-key").value;
      if (!aliases.includes(payload.dataset_key)) throw new Error("Choose a registered remote dataset alias.");
    }
    text("remote-submit-status", "Submitting… If the connection drops, inspect the queue before retrying.");
    const result = await request("submit", payload);
    renderJob(result);
    text("remote-submit-status", `Accepted by worker: ${result.job.job_id}. You may close this app; the worker owns this job.`);
    await refresh();
  }, "remote-submit-status"));
  $("remote-cancel-btn").addEventListener("click", () => run(async () => {
    const payload = await request("cancel", {job_id: selected.job_id});
    renderJob(payload);
    await refresh();
  }));
  $("remote-download-btn").addEventListener("click", () => run(async () => {
    imported = null;
    text("remote-download-status", "Downloading into quarantine and checking every artifact…");
    const payload = await request("download", {job_id: selected.job_id, output_dir: $("remote-output").value.trim()});
    if (payload.integrity?.verified !== true || !payload.study_dir) throw new Error("Download did not pass integrity verification.");
    imported = payload;
    text("remote-download-status", `SHA-256 verified · ${payload.integrity.checked_files} files · ${payload.download_dir}`);
    await openStudy(payload.study_dir);
  }, "remote-download-status"));
  $("remote-open-study-btn").addEventListener("click", () => run(() => openStudy(imported.study_dir)));
  availability();
  return { load, setVisible(state) { visible = state; schedule(); } };
}
