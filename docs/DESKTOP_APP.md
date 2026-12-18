---
title: IINTS-AF Research Workbench (Desktop App)
---

<div class="doc-intro">
  <p class="doc-intro__meta">Native Tauri + Rust Desktop Application · Beta 0.2.17 · Python SDK v1.5.40</p>
  <h1>IINTS-AF Research Workbench</h1>
  <p class="doc-intro__lead">
    A native desktop interface around the IINTS-AF Python SDK. Run curated protocols, inspect full-file 5-band TIR and GRI diagnostics, scrub compartment models, evaluate quantized forecasters, connect to a remote NVIDIA Jetson, and export FAIR RO-Crate bundles.
  </p>
  <div class="doc-actions">
    <a class="doc-btn doc-btn--primary" href="../RESEARCH_WORKBENCH_GUIDE/">Complete User Guide</a>
    <a class="doc-btn doc-btn--outline" href="../APP_WEGWIJZER_NL/">Nederlandse wegwijzer</a>
    <a class="doc-btn doc-btn--outline" href="../APP_INSTALL/">Install &amp; Gatekeeper</a>
    <a class="doc-btn doc-btn--outline" href="../releases/tauri-beta-v0.2.17/">v0.2.17 notes</a>
  </div>
</div>

<div class="doc-notice">
  <strong>Research boundary:</strong> The desktop app does not contain a second physiology or safety engine. It is research software, <strong>not a medical device</strong>, and must never be used for insulin dosing, diagnosis, treatment decisions, or real-time patient care.
</div>

## Download Beta 0.2.17

Packaged installers are published on the maintained `tauri-beta-latest` release channel:

<div class="doc-installers">
  <a class="doc-installer" href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-windows-x64-setup.exe">
    <span class="doc-installer__os">Windows (x64)</span>
    <span class="doc-installer__file">...-windows-x64-setup.exe</span>
    <span class="doc-installer__note">NSIS installer with automatic private Python engine setup and signed updates.</span>
  </a>
  <a class="doc-installer" href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-macos.dmg">
    <span class="doc-installer__os">macOS</span>
    <span class="doc-installer__file">...-macos.dmg</span>
    <span class="doc-installer__note">Drag to <code>/Applications</code> so the signed in-app updater can apply future releases.</span>
  </a>
  <a class="doc-installer" href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-linux-x64.AppImage">
    <span class="doc-installer__os">Linux (x64)</span>
    <span class="doc-installer__file">...-linux-x64.AppImage</span>
    <span class="doc-installer__note">Portable bundle tested on Ubuntu, Fedora, and Omarchy Linux.</span>
  </a>
</div>

For platform-specific startup, SmartScreen/Gatekeeper steps, or manual Python configuration, read [Desktop App Installation](APP_INSTALL.md).

## Workspace Walkthrough

All 9 figures below were captured directly from **Research Workbench `0.2.17`** backed by **Python SDK `v1.5.40`**.

### 1. Overview &amp; Engine Diagnostics

<figure class="doc-shot" markdown="1">

![Overview workspace in IINTS-AF Research Workbench 0.2.17](assets/workbench/v0217/01-overview.png)

<figcaption><strong>Figure 1 — Overview.</strong> Confirms the active SDK version, Python runtime, protocol library count, saved local runs, and output folder before starting an experiment.</figcaption>
</figure>

### 2. Protocols &amp; Deterministic Results

<div class="doc-shot-grid" markdown="1">
<figure class="doc-shot" markdown="1">

![Protocol selector and seed controls in Research Workbench 0.2.17](assets/workbench/v0217/02-new-experiment.png)

<figcaption><strong>Figure 2 — New experiment.</strong> Choose from 7 seeded protocols (including <code>NextGen v3 AID + Guard C</code>), set an output folder, and optionally enable automatic data checks and RO-Crate generation.</figcaption>
</figure>

<figure class="doc-shot" markdown="1">

![Results and insights trajectory view in Research Workbench 0.2.17](assets/workbench/v0217/03-results-trajectory.png)

<figcaption><strong>Figure 3 — Results &amp; insights.</strong> Full-CSV summary metrics (Duration, Mean, CV, TIR, TBR, TAR) alongside the recorded glucose trace and 70–180 mg/dL reference band.</figcaption>
</figure>
</div>

### 3. Consensus 5-Band TIR, GRI &amp; Grounded MedGemma 2 Briefing

<figure class="doc-shot" markdown="1">

![Consensus 5-band TIR, Glycemia Risk Index, and MedGemma 2 briefing panel](assets/workbench/v0217/04-medgemma-digest.png)

<figcaption><strong>Figure 4 — Visual digest.</strong> International 5-band TIR (Battelino et al., 2023), Glycemia Risk Index Zone A–E (Klonoff et al., 2023), LBGI/HBGI/GMI, event keyframes, and a deterministic or local MedGemma 2 / Ollama summary audited for 100% numeric grounding.</figcaption>
</figure>

### 4. Interactive Physiology Map &amp; Forecasting Lab

<div class="doc-shot-grid" markdown="1">
<figure class="doc-shot" markdown="1">

![Interactive physiology compartment map at 470 minutes](assets/workbench/v0217/05-physiology-map.png)

<figcaption><strong>Figure 5 — Physiology compartment map.</strong> Scrub recorded timestamps to inspect signed meal absorption, endogenous glucose production, subcutaneous insulin depot, and plasma states.</figcaption>
</figure>

<figure class="doc-shot" markdown="1">

![Forecasting lab multi-horizon prediction fan and MCU footprint](assets/workbench/v0217/06-forecasting-lab.png)

<figcaption><strong>Figure 6 — Forecasting lab.</strong> Multi-horizon (+15/+30/+60/+90 min) conformal intervals, <code>Physics-Gated Lazy Hybrid INT8</code> footprint (<code>3,196 B</code>), and native Rust latency (<code>42.6 µs</code>).</figcaption>
</figure>
</div>

### 5. Remote NVIDIA Jetson Compute

<figure class="doc-shot" markdown="1">

![Remote NVIDIA Jetson Orin Nano workspace over Tailscale SSH](assets/workbench/v0217/07-remote-jetson.png)

<figcaption><strong>Figure 7 — Remote Jetson.</strong> Tailscale SSH connection to an NVIDIA Jetson Orin Nano (CUDA / TensorRT FP16) with live RAM/disk telemetry, temporal-interval experiment design, and remote job queue. See <a href="../REMOTE_JETSON_TAURI_NL/">Remote Jetson Guide (NL)</a>.</figcaption>
</figure>

### 6. Reproducibility &amp; Cross-Scale Biology Labs

<div class="doc-shot-grid" markdown="1">
<figure class="doc-shot" markdown="1">

![Reproducibility RO-Crate packaging screen in Research Workbench 0.2.17](assets/workbench/v0217/08-reproducibility.png)

<figcaption><strong>Figure 8 — Reproducibility.</strong> Writes local FAIR RO-Crate metadata, SHA-256 checksums, source snapshots, ORCID authorship, and an academic audit checklist.</figcaption>
</figure>

<figure class="doc-shot" markdown="1">

![Interactive 3D AlphaFold insulin backbone viewer in Research Workbench 0.2.17](assets/workbench/v0217/09-research-biology.png)

<figcaption><strong>Figure 9 — Cross-scale research tools.</strong> Interactive 3D AlphaFold C-alpha backbone coloured by pLDDT alongside separate SBML, COPASI, CellML, FMI, and BindingDB labs.</figcaption>
</figure>
</div>

## Architecture &amp; Security Boundary

```mermaid
flowchart LR
    UI["Tauri Native UI"] --> RUST["Audited Rust Command Boundary"]
    RUST --> BRIDGE["Fixed Python Bridge (PYTHONSAFEPATH=1)"]
    BRIDGE --> SDK["IINTS-AF Python SDK v1.5.40"]
    SDK --> FILES["Local CSV, PDF, MDMP &amp; RO-Crate"]
    FILES --> UI
    UI -. "optional bounded context" .-> OLLAMA["Local Ollama / MedGemma 2"]
    OLLAMA -. "numeric-filtered advisory text" .-> UI
```

- **Restricted capabilities:** No unrestricted shell, filesystem, or general HTTP plugins. External biology portals open only through an explicit HTTPS allowlist in the system browser.
- **Private Python engine:** **Settings → Install or update Python SDK** creates an isolated environment at `~/.iints-af/python-engine` using `iints-sdk-python35[tauri-engine]`.
- **Separate updates:** App updates are signed and verified against the embedded public key; Python SDK updates stay separate so changes to the scientific engine remain explicit.

For Tauri development, install the engine profile directly:

```bash
python -m pip install --upgrade "iints-sdk-python35[tauri-engine]"
```

## Desktop App vs. CLI

| Use case | Recommended tool |
| --- | --- |
| Interactive run review, 5-band TIR / GRI digest, Physiology map, live lab &amp; jury demos | Research Workbench (`0.2.17`) |
| Batch sweeps, CI verification, multi-cohort benchmarks, headless servers | Python CLI (`iints`) |

Both interfaces execute the same Python SDK code paths and produce identical run bundles.

## Related Documentation

<div class="doc-dir">
  <a class="doc-dir__item" href="../RESEARCH_WORKBENCH_GUIDE/">
    <span class="doc-dir__title">Complete User Guide (English)</span>
    <span class="doc-dir__desc">Detailed workflow per screen, protocol reference table, troubleshooting, and update rules.</span>
  </a>
  <a class="doc-dir__item" href="../APP_WEGWIJZER_NL/">
    <span class="doc-dir__title">App-Wegwijzer (Nederlands)</span>
    <span class="doc-dir__desc">Heldere uitleg per scherm, knop, grafiek, MDMP-certificaat en lokale AI-beoordeling.</span>
  </a>
  <a class="doc-dir__item" href="../TAURI_DESKTOP/">
    <span class="doc-dir__title">Tauri Desktop Engineering</span>
    <span class="doc-dir__desc">Rust bridge contract, process timeouts, capability isolation, and signing workflow.</span>
  </a>
  <a class="doc-dir__item" href="../governance/TAURI_THREAT_MODEL/">
    <span class="doc-dir__title">Tauri Threat Model</span>
    <span class="doc-dir__desc">Security boundaries for local files, Ollama prompts, FMU execution, and external portals.</span>
  </a>
</div>
