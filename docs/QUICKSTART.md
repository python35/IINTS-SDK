# First Run (5 Minutes)

Verify your `IINTS-AF SDK v1.5.40` installation and generate your first deterministic, reproducible simulation bundle.

<div class="doc-notice">
  <strong>Research boundary:</strong> Every command below runs on an in-silico virtual patient with an explicit random seed. It does not connect to a person or medical device and must never be used for treatment decisions.
</div>

!!! tip "Prefer the desktop interface?"
    Download **[IINTS-AF Research Workbench beta 0.2.17](DESKTOP_APP.md)** for Windows, macOS, or Linux — it sets up a private Python engine automatically and runs the exact same protocols with interactive trajectories, 5-band TIR / GRI diagnostics, and Physiology compartment maps.

## 1. Create a Virtual Environment &amp; Install

=== "macOS / Linux"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install "iints-sdk-python35[full,mdmp]"
    ```

=== "Windows PowerShell"

    ```powershell
    py -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install "iints-sdk-python35[full,mdmp]"
    ```

=== "Omarchy Linux"

    ```bash
    bash tools/install/install_omarchy.sh --profile standard
    ```

    See [Omarchy Linux Install Guide](OMARCHY_INSTALL.md) for `.AppImage` launcher setup.

## 2. Verify the Installation

```bash
iints --version
iints doctor --smoke-run
```

Resolve any blocking errors before continuing. Warnings about optional hardware bridges (Jetson, Pico, CareLink) or local Ollama are expected when those tools are not installed.

## 3. Run Your First Deterministic Experiment

```bash
iints demo quick --seed 42 --output-dir results/first_run
```

This runs a bundled virtual patient, scenario, clinical baseline algorithm, deterministic safety supervisor, and continuous-time trapezoidal Time-in-Range calculation using seed `42`.

## 4. Inspect the Evidence Bundle

=== "macOS / Linux"

    ```bash
    ls -la results/first_run
    ```

=== "Windows PowerShell"

    ```powershell
    Get-ChildItem results\first_run
    ```

| Artifact | Purpose |
| --- | --- |
| `results.csv` | Complete 5-minute time-series record (glucose, IOB, COB, insulin delivery, predictions, safety flags) |
| `report.pdf` | Structured AGP-style research report with continuous-time 5-band TIR &amp; Kovatchev LBGI/HBGI/BGRI |
| `run_manifest.json` | SHA-256 cryptographic hashes of all generated artifacts and SDK/environment provenance |

Open `report.pdf` for orientation and inspect `results.csv` alongside `run_manifest.json` before citing any numbers.

## 5. Confirm Bit-for-Bit Reproducibility

Run the same command into a second folder and verify both folders match:

```bash
iints demo quick --seed 42 --output-dir results/repeat_run
```

## Next Steps

<div class="doc-dir">
  <a class="doc-dir__item" href="../DESKTOP_APP/">
    <span class="doc-dir__title">Explore Research Workbench 0.2.17</span>
    <span class="doc-dir__desc">Open <code>results.csv</code> in the native Tauri app for 5-band TIR, GRI gauges, and Physiology compartment maps.</span>
  </a>
  <a class="doc-dir__item" href="../RUN_OUTPUTS/">
    <span class="doc-dir__title">Understand Every Column &amp; Metric</span>
    <span class="doc-dir__desc">How continuous-time trapezoidal TIR, Kovatchev risk, and safety-supervisor events are computed.</span>
  </a>
  <a class="doc-dir__item" href="../FORMAL_VERIFICATION_AND_CAUSAL_SAFETY/">
    <span class="doc-dir__title">118 Lean 4 Proofs &amp; Causal Safety</span>
    <span class="doc-dir__desc">Zero-sorry Lean 4 suite, monotone symbolic forecasters, and 2-compartment physiological shield.</span>
  </a>
  <a class="doc-dir__item" href="../GETTING_STARTED/">
    <span class="doc-dir__title">Complete First Workflow</span>
    <span class="doc-dir__desc">Compare candidate algorithms, run MDMP certification, and bundle reproducible evidence.</span>
  </a>
</div>
