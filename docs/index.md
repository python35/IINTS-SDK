---
title: IINTS-AF SDK & Research Workbench
hide:
  - navigation
  - toc
---

<div class="doc-intro">
  <p class="doc-intro__meta">IINTS-AF SDK v1.5.40 · Research Workbench beta 0.2.17 · Python 3.10–3.14 · Apache-2.0</p>
  <h1>IINTS-AF SDK &amp; Research Workbench</h1>
  <p class="doc-intro__lead">
    Open-source software for reproducible diabetes-technology research. Combines deterministic virtual-patient simulation, 118 machine-checked Lean 4 proofs, causally constrained glucose forecasters, edge hardware bridges, and a native desktop workbench.
  </p>
  <div class="doc-actions">
    <a class="doc-btn doc-btn--primary" href="QUICKSTART/">Quickstart (5 min)</a>
    <a class="doc-btn doc-btn--outline" href="DESKTOP_APP/">Desktop App (0.2.17)</a>
    <a class="doc-btn doc-btn--outline" href="FORMAL_VERIFICATION_AND_CAUSAL_SAFETY/">Formal Verification (Lean 4)</a>
    <a class="doc-btn doc-btn--outline" href="APP_WEGWIJZER_NL/">Nederlandse app-wegwijzer</a>
  </div>
  <div class="doc-downloads">
    <span>Desktop installers (v0.2.17):</span>
    <a href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-windows-x64-setup.exe">Windows .exe</a>
    <span>/</span>
    <a href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-macos.dmg">macOS .dmg</a>
    <span>/</span>
    <a href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-linux-x64.AppImage">Linux .AppImage</a>
    <span>·</span>
    <a href="releases/v1.5.40/">Release notes</a>
  </div>
</div>

<figure class="doc-shot" markdown="1">

![IINTS-AF Research Workbench 0.2.17 overview screen](assets/workbench/v0217/01-overview.png)

<figcaption><strong>IINTS-AF Research Workbench (beta 0.2.17)</strong> running locally on Python SDK <code>v1.5.40</code>. The desktop shell calls the Python SDK directly through a fixed Rust command boundary.</figcaption>
</figure>

<div class="doc-facts">
  <div>
    <span class="doc-fact__value">118 theorems</span>
    <span class="doc-fact__label">Lean 4 kernel suite (0 <code>sorry</code>, 0 custom axioms)</span>
  </div>
  <div>
    <span class="doc-fact__value">21.37 mg/dL</span>
    <span class="doc-fact__label">OhioT1DM zero-shot +30 min RMSE (N = 12)</span>
  </div>
  <div>
    <span class="doc-fact__value">3,196 B INT8</span>
    <span class="doc-fact__label">Zero-float C99 &amp; <code>#![no_std]</code> Rust (42.6 µs)</span>
  </div>
  <div>
    <span class="doc-fact__value">7 protocols</span>
    <span class="doc-fact__label">Seeded desktop &amp; CLI presets with RO-Crate export</span>
  </div>
</div>

<div class="doc-notice">
  <strong>Research boundary:</strong> IINTS-AF is pre-clinical research and education software. It is <strong>not a medical device</strong> and must never be used for insulin dosing, diagnosis, treatment decisions, or real-time patient care.
</div>

## Documentation Structure

Organized around what you need to do — following the Diátaxis documentation structure:

<div class="doc-dir">
  <a class="doc-dir__item" href="QUICKSTART/">
    <span class="doc-dir__title">Start — Tutorials &amp; First Run</span>
    <span class="doc-dir__desc">Install <code>iints-sdk-python35</code>, verify with <code>iints doctor</code>, run your first seeded experiment, and read outputs.</span>
  </a>
  <a class="doc-dir__item" href="DESKTOP_APP/">
    <span class="doc-dir__title">Desktop App — Research Workbench 0.2.17</span>
    <span class="doc-dir__desc">Native installers for Windows, macOS, and Linux, 9 workspace screenshots, English guide, and Nederlandse app-wegwijzer.</span>
  </a>
  <a class="doc-dir__item" href="WORKFLOWS/">
    <span class="doc-dir__title">Guides — Workflows, AI, MDMP &amp; Hardware</span>
    <span class="doc-dir__desc">Task-oriented how-to guides for MedGemma 2 / Ollama review, MDMP certification, RO-Crate bundles, Jetson, and Raspberry Pi.</span>
  </a>
  <a class="doc-dir__item" href="FORMAL_VERIFICATION_AND_CAUSAL_SAFETY/">
    <span class="doc-dir__title">Science — Lean 4 Proofs, Forecasting &amp; Physiology</span>
    <span class="doc-dir__desc">118 audited Lean 4 theorems, <code>SCI-1..SCI-5</code> causal benchmarks, physiological ODEs, Dutch control theory, and EUCYS dossier.</span>
  </a>
  <a class="doc-dir__item" href="REFERENCE_OVERVIEW/">
    <span class="doc-dir__title">Reference — API, CLI, Architecture &amp; Governance</span>
    <span class="doc-dir__desc">Python API index, CLI cheatsheet, architecture docs, EU research compliance, full manual, and release archive.</span>
  </a>
  <a class="doc-dir__item" href="APP_WEGWIJZER_NL/">
    <span class="doc-dir__title">Nederlands — App-Wegwijzer &amp; Regeltheorie</span>
    <span class="doc-dir__desc">Uitleg per scherm in het Nederlands voor de desktop-app (<code>0.2.17</code>), naast de 6-delige regeltheorie- en validatiereeks.</span>
  </a>
</div>

## Inside Research Workbench 0.2.17

Live captures from the native desktop application backed by Python SDK `v1.5.40`. See all 9 workspaces on the [Desktop App page](DESKTOP_APP.md) or read the [Nederlandse app-wegwijzer](APP_WEGWIJZER_NL.md).

<div class="doc-shot-grid" markdown="1">
<figure class="doc-shot" markdown="1">

![Results and glucose trajectory in Research Workbench 0.2.17](assets/workbench/v0217/03-results-trajectory.png)

<figcaption><strong>Results &amp; insights.</strong> Full-CSV deterministic metrics (Duration, Mean, CV, TIR, TBR, TAR) and glucose trajectory with 70–180 mg/dL reference band.</figcaption>
</figure>

<figure class="doc-shot" markdown="1">

![Consensus 5-band TIR, Glycemia Risk Index, and grounded briefing](assets/workbench/v0217/04-medgemma-digest.png)

<figcaption><strong>5-Band TIR, GRI &amp; grounded briefing.</strong> Battelino 2023 five-band split, Klonoff 2023 GRI (Zone A–E), event keyframes, and 100% numerically audited narrative.</figcaption>
</figure>

<figure class="doc-shot" markdown="1">

![Interactive physiology compartment map in Research Workbench 0.2.17](assets/workbench/v0217/05-physiology-map.png)

<figcaption><strong>Physiology compartment map.</strong> Scrub recorded timestamps to inspect signed meal absorption, endogenous production, plasma states, and insulin depot.</figcaption>
</figure>

<figure class="doc-shot" markdown="1">

![Forecasting lab multi-horizon CQR fan in Research Workbench 0.2.17](assets/workbench/v0217/06-forecasting-lab.png)

<figcaption><strong>Forecasting lab.</strong> Multi-horizon (+15/+30/+60/+90 min) conformal quantile fan and native Rust <code>&lt;2 KB INT8</code> inference benchmark.</figcaption>
</figure>
</div>

## Quick Installation

=== "macOS / Linux"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install "iints-sdk-python35[full,mdmp]"

    iints doctor --smoke-run
    iints demo quick --seed 42 --output-dir results/first_run
    ```

=== "Windows PowerShell"

    ```powershell
    py -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install "iints-sdk-python35[full,mdmp]"

    iints doctor --smoke-run
    iints demo quick --seed 42 --output-dir results/first_run
    ```

=== "Omarchy Linux"

    ```bash
    bash tools/install/install_omarchy.sh --profile standard
    ```

    See [Omarchy Linux Install](OMARCHY_INSTALL.md) for `.AppImage` integration.

=== "Desktop App"

    Download an installer above. From **Settings → Install or update Python SDK**, the app sets up an isolated Python engine at `~/.iints-af/python-engine` automatically.

## System Separation

```mermaid
flowchart LR
    A["Virtual Patient &amp; Scenario"] --> B["ODE Simulation Engine"]
    B --> C["Candidate Algorithm / Forecaster"]
    C --> D["Lean 4 Verified Safety Shield"]
    D --> E["SHA-256 Bundle &amp; RO-Crate"]
    E --> F["Reports &amp; Grounded MedGemma 2"]
```

1. **Simulation engine** advances virtual physiological compartments deterministically from an explicit seed.
2. **Candidate algorithm / forecaster** proposes experimental actions or multi-horizon glucose forecasts.
3. **Deterministic safety layer** enforces fixed, reviewable bounds (`118` Lean 4 theorems, 2-compartment `PhysioSafePredictiveShieldQ18`, hard hypo shutoff).
4. **Evidence layer** writes raw CSV trajectories, SHA-256 manifests, MDMP certificates, and FAIR RO-Crate metadata.
5. **Optional local AI layer** (MedGemma 2 / Ollama) summarizes validated runs through a numeric-grounding filter and never modifies numerical outputs.

## By Role

| Role | Starting Points |
| --- | --- |
| New users &amp; students | [Learning Path](LEARNING_PATH.md) · [Plain-Language Overview](PLAIN_LANGUAGE_GUIDE.md) · [Core Concepts](CORE_CONCEPTS.md) |
| Desktop users (EN / NL) | [Desktop App](DESKTOP_APP.md) · [Complete User Guide](RESEARCH_WORKBENCH_GUIDE.md) · [App-Wegwijzer (NL)](APP_WEGWIJZER_NL.md) |
| Scientific reviewers &amp; EUCYS jury | [Formal Verification](FORMAL_VERIFICATION_AND_CAUSAL_SAFETY.md) · [EUCYS Jury Dossier](eucys/index.md) · [Scientific Workflow](SCIENTIFIC_WORKFLOW.md) |
| ML &amp; control engineers | [Glucose Forecast Model](GLUCOSE_MODEL.md) · [External Couplings (NL)](EXTERNAL_COUPLINGS_AND_INTEROP_NL.md) · [Control Theory Series (NL)](REGELTHEORIE_1_GELINEARISEERD_MODEL_NL.md) |
| Hardware &amp; embedded labs | [Edge Hardware Matrix](EDGE_HARDWARE.md) · [Remote Jetson (NL)](REMOTE_JETSON_TAURI_NL.md) · [Raspberry Pi Digital Patient](DIGITAL_PATIENT_PI.md) |

Project site: [iints.org](https://iints.org) · Source repository: [github.com/python35/IINTS-SDK](https://github.com/python35/IINTS-SDK)
