# Installation

IINTS-AF (`v1.5.40`) supports **Python 3.10 through 3.14** on Windows, macOS, and Linux. Always install inside a virtual environment so research dependencies stay isolated from system Python.

Looking for the graphical desktop studio instead of the CLI? Go directly to [Install Desktop App (Beta 0.2.17)](APP_INSTALL.md) — it manages its own private Python engine automatically.

## Choose an Install Profile

| Need | Package profile | Recommended for |
| --- | --- | --- |
| Simulation, reports &amp; MDMP data contracts | `iints-sdk-python35[full,mdmp]` | Most CLI &amp; Python users |
| Forecasting training, ONNX, Parquet &amp; Plotly | `iints-sdk-python35[full,mdmp,research]` | ML workstations &amp; NVIDIA Jetson |
| Desktop Workbench private Python engine | `iints-sdk-python35[tauri-engine]` | Native Tauri app (`0.2.17`) backend |
| Serial &amp; embedded bench hardware | `iints-sdk-python35[edge,mdmp]` | Raspberry Pi, Pico, UNO Q, FPGA |
| SDK development &amp; test suite | `pip install -e ".[dev,full,mdmp]"` | Contributors working from source |

Check [System Requirements](SYSTEM_REQUIREMENTS.md) before enabling GPU training or local LLMs.

## Standard Installation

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

    Use the dedicated Omarchy installer (uses `omarchy pkg add` and Mise instead of altering system Python):

    ```bash
    omarchy update
    curl -fsSLO https://raw.githubusercontent.com/python35/IINTS-SDK/main/tools/install/install_omarchy.sh
    less install_omarchy.sh
    bash install_omarchy.sh --profile standard
    ```

    Use `--profile desktop` to also install the `.AppImage` launcher. See [Omarchy Linux Install](OMARCHY_INSTALL.md).

Verify your installation:

```bash
iints --version
iints doctor --smoke-run
```

## Optional Profiles

### Research &amp; Forecasting Stack

```bash
python -m pip install "iints-sdk-python35[full,mdmp,research]"
```

Adds model-training libraries, ONNX export, Parquet/HDF5 support, and interactive Plotly dashboards. It does not download private datasets or pretrained weights.

### Edge Hardware

```bash
python -m pip install "iints-sdk-python35[edge,mdmp]"
iints edge doctor
```

Continue with the [Hardware Hub](HARDWARE.md).

### Local Ollama AI (MedGemma 2 / Ministral 3)

Installing the Python package does not install Ollama automatically. Follow [Local AI Assistant & MedGemma 2](AI_ASSISTANT.md), then verify with:

```bash
iints ai local-check
```

## Install From Source (Contributors)

Use an editable install only when modifying the SDK itself, always from the repository root (the folder containing `pyproject.toml`):

```bash
git clone https://github.com/python35/IINTS-SDK.git
cd IINTS-SDK
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,full,mdmp]"
```

Run quick verification:

```bash
tools/dev/sdk_check.sh quick
```

### Building the Tauri Desktop App From Source

Requires **Node.js** and **Rust / Cargo** alongside Python:

```bash
cd apps/iints-tauri
npm install
npm run check
cargo check --manifest-path src-tauri/Cargo.toml
```

See [Tauri Desktop Engineering](TAURI_DESKTOP.md) for architecture and packaging.

## Update or Remove

- **Update:** Run `iints update --dry-run`, then `iints update` and `iints doctor --smoke-run`. See [Updating The SDK](UPDATING.md).
- **Remove cleanly:** Preview first with `iints delete --dry-run` before confirming. Archive any irreplaceable study outputs separately.

## Common Installation Issues

| Problem | Fix |
| --- | --- |
| `iints: command not found` | Activate `.venv` first, then run `python -m pip show iints-sdk-python35`. |
| Unsupported Python version | Check `python --version`; recreate `.venv` with Python `3.10`–`3.14`. |
| `pip install -e .` says "not a Python project" | Run `cd` into the cloned `IINTS-SDK` root folder containing `pyproject.toml`. |
| Missing optional extra | Install the required extra in the active venv, e.g. `pip install "iints-sdk-python35[research]"`. |

Next steps: [First Run (5 Minutes)](QUICKSTART.md) · [Core Concepts](CORE_CONCEPTS.md) · [Troubleshooting](TROUBLESHOOTING.md)
