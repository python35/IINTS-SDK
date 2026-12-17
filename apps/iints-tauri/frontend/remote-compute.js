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
  let selected = null, imported = null, aliases = [], chartMode = "horizon";

  const node = () => $("remote-node").value;
  const request = (action, extra = {}) => call("remote_compute", { request: { action, node_id: node(), ...extra } });

  const numeric = (id, min, max) => {
    const raw = $(id).value.trim();
    const n = raw === "" ? NaN : Number(raw);
    if (!Number.isInteger(n) || n < min || n > max) {
      throw new Error(`${id.replace("remote-", "")}: enter a whole number from ${min} to ${max}.`);
    }
    return n;
  };

  const parseIntList = (id, fallback, min, max, maxItems, label) => {
    const raw = ($(id).value || "").trim() || fallback;
    const parts = raw.split(",").map((s) => s.trim()).filter(Boolean);
    if (!parts.length || parts.length > maxItems) {
      throw new Error(`${label}: specify between 1 and ${maxItems} comma-separated integer values.`);
    }
    const nums = parts.map((p) => Number(p));
    if (nums.some((n) => !Number.isInteger(n) || n < min || n > max)) {
      throw new Error(`${label}: every value must be a whole number in [${min}, ${max}] minutes.`);
    }
    return [...new Set(nums)].sort((a, b) => a - b);
  };

  const value = (n, unit = "") =>
    n == null || !Number.isFinite(Number(n))
      ? "Unavailable"
      : `${Number(n).toLocaleString(undefined, { maximumFractionDigits: 2 })}${unit}`;

  const shortModel = (mid) => String(mid || "").replace("iints-", "").replace("-glucose-v1", "");

  function updateProtocolPreview() {
    const preset = $("remote-preset").value || "synthetic_interval_sweep";
    const isSweep = preset.includes("interval_sweep");
    const isEdge = preset === "edge_benchmark";
    const isBaselines = preset === "synthetic_baselines";
    const seedCount = isBaselines || isEdge ? 1 : Number($("remote-seed-count").value || 3);
    const conf = Number($("remote-conformal-level").value || 90);
    const trt = $("remote-tensorrt").checked !== false ? "TensorRT FP16 enabled" : "ONNX / PyTorch only";

    if (isEdge) {
      text("remote-grid-preview", `Standalone Jetson benchmark · Persistence, SVD-Ridge, GRU & TCN · batch-size-1 P50/P99 & parity · ${trt}`);
      return;
    }
    if (isSweep) {
      try {
        const hList = parseIntList("remote-horizons", "15,30,60,90", 5, 180, 10, "Horizons");
        const wList = parseIntList("remote-histories", "30,60,120", 15, 360, 6, "Lookbacks");
        const cList = parseIntList("remote-cadences", "5", 1, 30, 4, "Cadences");
        const cells = hList.length * wList.length * cList.length;
        text(
          "remote-grid-preview",
          `Factorial design: ${cells} embargoed interval ${cells === 1 ? "cell" : "cells"} (${hList.length} horizons [${hList.join(", ")}m] × ${wList.length} lookbacks [${wList.join(", ")}m] × ${cList.length} ${cList.length === 1 ? "cadence" : "cadences"} [${cList.join(", ")}m]) · matched test origins · ${seedCount} ${seedCount === 1 ? "seed" : "seeds"}/model · ${conf}% disjoint conformal PI · ${trt}`
        );
      } catch (err) {
        text("remote-grid-preview", String(err.message || err));
      }
      return;
    }
    const h = Number($("remote-horizon").value || 30);
    const w = Number($("remote-history").value || 60);
    const c = Number($("remote-cadence").value || 5);
    const steps = Math.max(2, Math.round(w / c));
    text(
      "remote-grid-preview",
      `Single-interval design: ${w} min history (${steps} samples @ ${c} min, ${(steps - 1) * c} min elapsed span) → +${h} min target · ${seedCount} ${seedCount === 1 ? "seed" : "seeds"} · ${conf}% disjoint conformal PI`
    );
  }

  function availability() {
    const hasNode = Boolean(node());
    $("remote-node").disabled = busy;
    for (const id of ["remote-connect-btn", "remote-refresh-btn"]) $(id).disabled = busy || !hasNode;
    $("remote-reload-nodes-btn").disabled = busy;

    const preset = $("remote-preset").value || "synthetic_baselines";
    const ohio = preset === "ohio_study" || preset === "ohio_interval_sweep";
    const isSweep = preset.includes("interval_sweep");
    const isEdge = preset === "edge_benchmark";

    $("remote-dataset-field").hidden = !ohio;
    $("remote-dataset-key").disabled = busy;
    $("remote-sweep-fields").hidden = !isSweep;
    $("remote-single-fields").hidden = isSweep || isEdge;
    $("remote-subjects").disabled = busy || ohio;

    for (const id of [
      "remote-preset",
      "remote-horizons",
      "remote-histories",
      "remote-cadences",
      "remote-horizon",
      "remote-history",
      "remote-cadence",
      "remote-conformal-level",
      "remote-seed-count",
      "remote-seed",
      "remote-epochs",
      "remote-tensorrt"
    ]) {
      $(id).disabled = busy;
    }

    $("remote-submit-btn").disabled = busy || !connected || (ohio && !$("remote-dataset-key").value);
    $("remote-job-refresh-btn").disabled = busy || !selected;
    $("remote-cancel-btn").disabled = busy || !["queued", "running"].includes(selected?.status);
    $("remote-download-btn").disabled = busy || selected?.status !== "succeeded" || !selected?.artifact_manifest_sha256;
    $("remote-open-study-btn").hidden = !imported;
    $("remote-open-study-btn").disabled = busy;
    $("remote-output-browse-btn").disabled = busy;
    $("remote-output").disabled = busy;
    $("remote-hardware").setAttribute("aria-busy", String(busy));

    text(
      "remote-preset-help",
      ohio
        ? "Uses the chosen dataset alias already registered on the remote worker. No local data is uploaded."
        : "Uses synthetic data generated on the worker. No local patient data is uploaded."
    );
    updateProtocolPreview();
  }

  function renderJobTable(rows) {
    const table = $("remote-interval-table");
    if (!rows.length) {
      table.replaceChildren();
      return;
    }
    const thead = make("thead");
    const trHead = make("tr");
    for (const label of [
      "Cadence",
      "History",
      "Horizon",
      "Model",
      "Matched N",
      "Avail %",
      "Params",
      "MAE (mg/dL)",
      "Risk RMSE",
      "PI Cov %",
      "PI Width (mg/dL)",
      "P50 (ms)"
    ]) {
      trHead.append(make("th", label));
    }
    thead.append(trHead);

    const tbody = make("tbody");
    for (const r of rows) {
      const tr = make("tr");
      tr.append(
        make("td", r.sample_interval_minutes != null ? `${r.sample_interval_minutes}m` : "5m"),
        make("td", r.history_minutes != null ? `${r.history_minutes}m` : "60m"),
        make("td", r.horizon_minutes != null ? `+${r.horizon_minutes}m` : "+30m"),
        make("td", shortModel(r.model_id)),
        make("td", r.matched_n_samples != null ? String(r.matched_n_samples) : (r.n_samples != null ? String(r.n_samples) : "—")),
        make("td", r.window_availability_pct != null ? `${Number(r.window_availability_pct).toFixed(1)}%` : "—"),
        make("td", r.n_parameters != null ? Number(r.n_parameters).toLocaleString() : "—"),
        make("td", value(r.mae)),
        make("td", value(r.risk_space_rmse)),
        make("td", r.empirical_coverage_pct != null ? `${Number(r.empirical_coverage_pct).toFixed(1)}%` : (r.coverage_90_pct != null ? `${Number(r.coverage_90_pct).toFixed(1)}%` : "—")),
        make("td", r.mean_interval_width_mgdl != null ? `${Number(r.mean_interval_width_mgdl).toFixed(1)}` : "—"),
        make("td", r.median_latency_ms != null ? Number(r.median_latency_ms).toFixed(3) : "—")
      );
      tbody.append(tr);
    }
    table.replaceChildren(thead, tbody);
  }

  function drawJobAnalysis() {
    const ms = selected?.metrics_summary || {};
    const grid = Array.isArray(ms.interval_grid_summary) && ms.interval_grid_summary.length
      ? ms.interval_grid_summary
      : Array.isArray(ms.models_test_summary) && ms.models_test_summary.length
      ? ms.models_test_summary.map((r) => ({ sample_interval_minutes: 5, history_minutes: 60, horizon_minutes: 30, ...r }))
      : [];

    $("remote-analysis-box").hidden = !grid.length;
    for (const [id, mode] of [
      ["remote-chart-horizon-btn", "horizon"],
      ["remote-chart-uncertainty-btn", "uncertainty"],
      ["remote-chart-lookback-btn", "lookback"]
    ]) {
      $(id).className = chartMode === mode ? "chart-tab-btn is-active" : "chart-tab-btn";
    }
    if (!grid.length) {
      $("remote-interval-table").replaceChildren();
      return;
    }

    renderJobTable(grid);
    const canvas = $("remote-interval-canvas");
    if (!canvas || typeof canvas.getContext !== "function") return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const pad = { left: 64, right: 175, top: 44, bottom: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(pad.left, pad.top, pw, ph);

    const palette = ["#1b4965", "#2a7f62", "#b45309", "#9b2226", "#475569"];
    const models = [...new Set(grid.map((r) => r.model_id))];
    const histories = [...new Set(grid.map((r) => Number(r.history_minutes || 60)))].sort((a, b) => a - b);
    const horizons = [...new Set(grid.map((r) => Number(r.horizon_minutes || 30)))].sort((a, b) => a - b);
    const primaryHist = histories.includes(60) ? 60 : histories[0];
    const primaryCad = Number(grid[0]?.sample_interval_minutes || 5);

    if (chartMode === "horizon" || chartMode === "uncertainty") {
      const metricKey = chartMode === "horizon" ? "mae" : "mean_interval_width_mgdl";
      const subRows = grid.filter(
        (r) => Number(r.history_minutes || 60) === primaryHist && Number(r.sample_interval_minutes || 5) === primaryCad
      );
      const yVals = subRows.map((r) => Number(r[metricKey]) || 0).filter((v) => v > 0);
      const maxY = Math.max(15, ...(yVals.length ? yVals : [30])) * 1.18;

      text(
        "remote-chart-caption",
        chartMode === "horizon"
          ? `Common-origin matched MAE (mg/dL) across forecast horizons [${horizons.join(", ")} min] at ${primaryHist}m lookback (${primaryCad}m cadence) for Persistence, SVD-Ridge, GRU, and TCN.`
          : `Disjoint split-conformal Prediction Interval (PI) width (mg/dL) across horizons [${horizons.join(", ")} min]. PI bounds individual future glucose values (distinct from 95% BCa CI on paired ΔMAE).`
      );

      const xFor = (hor, idx) =>
        horizons.length === 1
          ? pad.left + pw / 2
          : pad.left + ((hor - horizons[0]) / Math.max(1, horizons[horizons.length - 1] - horizons[0])) * pw;
      const yFor = (v) => pad.top + (1 - v / maxY) * ph;

      for (let g = 0; g <= 4; g++) {
        const yv = (maxY * g) / 4;
        const py = yFor(yv);
        ctx.strokeStyle = "#eef2f6";
        ctx.beginPath();
        ctx.moveTo(pad.left, py);
        ctx.lineTo(pad.left + pw, py);
        ctx.stroke();
        ctx.fillStyle = "#475569";
        ctx.font = "11px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(yv.toFixed(1), pad.left - 8, py + 4);
      }

      horizons.forEach((hor, idx) => {
        const px = xFor(hor, idx);
        ctx.fillStyle = "#334155";
        ctx.font = "11px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`+${hor}m`, px, pad.top + ph + 20);
      });

      models.forEach((mid, mIdx) => {
        const color = palette[mIdx % palette.length];
        const pts = horizons
          .map((hor, hIdx) => {
            const match = subRows.find((r) => r.model_id === mid && Number(r.horizon_minutes || 30) === hor);
            const val = Number(match?.[metricKey]);
            return Number.isFinite(val) ? { x: xFor(hor, hIdx), y: yFor(val), val, cov: match?.empirical_coverage_pct } : null;
          })
          .filter(Boolean);
        if (!pts.length) return;

        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.stroke();

        ctx.fillStyle = color;
        pts.forEach((p) => {
          ctx.beginPath();
          ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
          ctx.fill();
        });

        const ly = pad.top + 16 + mIdx * 34;
        ctx.fillRect(pad.left + pw + 14, ly - 8, 10, 10);
        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 11px system-ui, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(shortModel(mid), pad.left + pw + 28, ly);
        const lastPt = pts[pts.length - 1];
        ctx.fillStyle = "#64748b";
        ctx.font = "10px ui-monospace, monospace";
        ctx.fillText(
          chartMode === "horizon"
            ? `MAE ${lastPt.val.toFixed(1)} mg/dL`
            : `Width ${lastPt.val.toFixed(1)} (${lastPt.cov != null ? Number(lastPt.cov).toFixed(0) + "% cov" : "—"})`,
          pad.left + pw + 28,
          ly + 14
        );
      });

      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 13px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        chartMode === "horizon"
          ? `Multi-Horizon Error Scaling (Lookback ${primaryHist} min · Cadence ${primaryCad} min)`
          : `Split-Conformal Prediction Interval Width vs Forecast Horizon`,
        pad.left,
        26
      );
    } else {
      // Lookback window comparison at longest evaluated horizon
      const targetHor = horizons[horizons.length - 1];
      const subRows = grid.filter((r) => Number(r.horizon_minutes || 30) === targetHor);
      const maxY = Math.max(15, ...subRows.map((r) => Number(r.mae) || 0)) * 1.18;
      text(
        "remote-chart-caption",
        `Effect of historical lookback duration [${histories.join(", ")} min] on +${targetHor} min MAE across architectures.`
      );

      const groupW = pw / Math.max(1, histories.length);
      histories.forEach((hist, hIdx) => {
        const gx = pad.left + hIdx * groupW + 14;
        const barW = Math.max(10, (groupW - 28) / Math.max(1, models.length));
        models.forEach((mid, mIdx) => {
          const match = subRows.find((r) => r.model_id === mid && Number(r.history_minutes || 60) === hist);
          const v = Number(match?.mae) || 0;
          const bh = (v / maxY) * (ph - 24);
          ctx.fillStyle = palette[mIdx % palette.length];
          ctx.fillRect(gx + mIdx * barW, pad.top + ph - bh, Math.max(6, barW - 3), bh);
        });
        ctx.fillStyle = "#334155";
        ctx.font = "11px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`${hist}m history`, pad.left + hIdx * groupW + groupW / 2, pad.top + ph + 20);
      });

      models.forEach((mid, mIdx) => {
        const ly = pad.top + 16 + mIdx * 24;
        ctx.fillStyle = palette[mIdx % palette.length];
        ctx.fillRect(pad.left + pw + 14, ly - 8, 10, 10);
        ctx.fillStyle = "#0f172a";
        ctx.font = "11px system-ui, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(shortModel(mid), pad.left + pw + 28, ly);
      });

      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 13px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Historical Lookback Window Comparison at +${targetHor} min Horizon`, pad.left, 26);
    }
  }

  function resetJob() {
    selected = null;
    text("remote-selected-label", "No job selected");
    text("remote-job-detail", "Select a job to inspect its actual progress, temporal-interval curves, and logs.");
    text("remote-logs", "No logs loaded.");
    $("remote-progress").value = 0;
    $("remote-analysis-box").hidden = true;
    $("remote-interval-table").replaceChildren();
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
    $("remote-dataset-key").value = aliases.includes(previous) ? previous : (aliases[0] || "");
  }

  function renderJob(payload) {
    selected = payload.job;
    const pct = Number(selected.progress_pct);
    $("remote-progress").value = Number.isFinite(pct) ? Math.min(100, Math.max(0, pct)) : 0;
    text("remote-selected-label", `${selected.experiment_name} · ${selected.status}`);
    text(
      "remote-job-detail",
      `${selected.job_id} · ${value(pct, "%")} · ${selected.progress_message || "No progress message"}${selected.error_summary ? `\n${selected.error_summary}` : ""}`
    );
    if (payload.logs) {
      text("remote-logs", `STDOUT\n${payload.logs.stdout || "No output yet."}\n\nSTDERR\n${payload.logs.stderr || "No errors reported."}`);
    }
    for (const row of $("remote-jobs").children) {
      if (row.dataset?.jobId === selected.job_id) {
        row.children[1].textContent = selected.status;
        row.children[1].className = `remote-job-state ${selected.status}`;
        row.children[2].textContent = value(selected.progress_pct, "%");
      }
    }
    drawJobAnalysis();
  }

  async function inspect(jobId) {
    const generation = epoch;
    const payload = await request("job", { job_id: jobId });
    if (epoch === generation) renderJob(payload);
  }

  async function refresh() {
    const generation = epoch;
    connected = false;
    text("remote-connection-state", "Checking…");
    text("remote-status", "Contacting the registered worker…");
    try {
      const payload = await request("refresh", selected ? { job_id: selected.job_id } : {});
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
      const payload = await call("remote_compute", { request: { action: "nodes" } });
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

  for (const id of [
    "remote-preset",
    "remote-dataset-key",
    "remote-horizon",
    "remote-history",
    "remote-cadence",
    "remote-conformal-level",
    "remote-seed-count",
    "remote-tensorrt"
  ]) {
    $(id).addEventListener("change", availability);
  }
  for (const id of ["remote-horizons", "remote-histories", "remote-cadences"]) {
    $(id).addEventListener("input", updateProtocolPreview);
  }

  for (const [id, mode] of [
    ["remote-chart-horizon-btn", "horizon"],
    ["remote-chart-uncertainty-btn", "uncertainty"],
    ["remote-chart-lookback-btn", "lookback"]
  ]) {
    $(id).addEventListener("click", () => {
      chartMode = mode;
      drawJobAnalysis();
    });
  }

  $("remote-output-browse-btn").addEventListener("click", pickFolder);
  $("remote-job-refresh-btn").addEventListener("click", () => run(() => inspect(selected.job_id)));

  $("remote-submit-btn").addEventListener("click", () => run(async () => {
    if (!connected) throw new Error("Check the remote connection first.");
    const preset = $("remote-preset").value || "synthetic_baselines";
    const ohio = preset === "ohio_study" || preset === "ohio_interval_sweep";
    const isSweep = preset.includes("interval_sweep");
    const payload = {
      preset,
      seed: numeric("remote-seed", 0, 2147483647),
      subjects: numeric("remote-subjects", 2, 50),
      epochs: numeric("remote-epochs", 1, 200),
      seed_count: Number($("remote-seed-count").value || 1),
      conformal_level: Number($("remote-conformal-level").value || 90),
      compile_tensorrt_fp16: $("remote-tensorrt").checked !== false,
    };
    if (isSweep) {
      payload.horizons_minutes = parseIntList("remote-horizons", "15,30,45,60,90", 5, 180, 10, "Horizons");
      payload.history_minutes_list = parseIntList("remote-histories", "30,60,120", 15, 360, 6, "Lookbacks");
      payload.sample_intervals_minutes = parseIntList("remote-cadences", "5", 1, 30, 4, "Cadences");
    } else if (preset !== "edge_benchmark") {
      payload.horizon_minutes = Number($("remote-horizon").value || 30);
      payload.history_minutes = Number($("remote-history").value || 60);
      payload.sample_interval_minutes = Number($("remote-cadence").value || 5);
    }
    if (ohio) {
      payload.dataset_key = $("remote-dataset-key").value;
      if (!aliases.includes(payload.dataset_key)) throw new Error("Choose a registered remote dataset alias.");
    }
    text("remote-submit-status", "Submitting… If the connection drops, inspect the queue before retrying.");
    const result = await request("submit", payload);
    renderJob(result);
    text("remote-submit-status", `Accepted by worker: ${result.job.job_id}. You may close this app; the Jetson owns this job.`);
    await refresh();
  }, "remote-submit-status"));

  $("remote-cancel-btn").addEventListener("click", () => run(async () => {
    const payload = await request("cancel", { job_id: selected.job_id });
    renderJob(payload);
    await refresh();
  }));

  $("remote-download-btn").addEventListener("click", () => run(async () => {
    imported = null;
    text("remote-download-status", "Downloading into quarantine and checking every artifact…");
    const payload = await request("download", { job_id: selected.job_id, output_dir: $("remote-output").value.trim() });
    if (payload.integrity?.verified !== true || !payload.study_dir) throw new Error("Download did not pass integrity verification.");
    imported = payload;
    text("remote-download-status", `SHA-256 verified · ${payload.integrity.checked_files} files · ${payload.download_dir}`);
    await openStudy(payload.study_dir);
  }, "remote-download-status"));

  $("remote-open-study-btn").addEventListener("click", () => run(() => openStudy(imported.study_dir)));

  availability();
  return { load, setVisible(state) { visible = state; schedule(); } };
}
