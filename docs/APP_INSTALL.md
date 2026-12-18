# Install Desktop App

The **IINTS-AF Research Workbench (`beta 0.2.17`)** is the native Tauri/Rust desktop application for **Python SDK `v1.5.40`**. All simulation, verification, reporting, and data-contract calculations remain inside the Python SDK.

<div class="doc-notice">
  <strong>Research boundary:</strong> IINTS-AF is pre-clinical research and education software. It is <strong>not a medical device</strong> and must never be used for diagnosis, insulin dosing, treatment decisions, or real-time patient care.
</div>

## 1. Download the Installer (Beta 0.2.17)

The `tauri-beta-latest` links below always point to the newest verified build:

<div class="doc-installers">
  <a class="doc-installer" href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-windows-x64-setup.exe">
    <span class="doc-installer__os">Windows (x64)</span>
    <span class="doc-installer__file">windows-x64-setup.exe</span>
    <span class="doc-installer__note">Run setup, then open IINTS-AF Research Workbench from Start.</span>
  </a>
  <a class="doc-installer" href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-macos.dmg">
    <span class="doc-installer__os">macOS</span>
    <span class="doc-installer__file">macos.dmg</span>
    <span class="doc-installer__note">Drag the app to <code>/Applications</code> before opening.</span>
  </a>
  <a class="doc-installer" href="https://github.com/python35/IINTS-SDK/releases/download/tauri-beta-latest/IINTS-AF-Research-Workbench-linux-x64.AppImage">
    <span class="doc-installer__os">Linux (x64)</span>
    <span class="doc-installer__file">linux-x64.AppImage</span>
    <span class="doc-installer__note">Run <code>chmod +x</code> and launch directly, or use the Omarchy script.</span>
  </a>
</div>

Every installer has a matching `.sha256` checksum on the release page. See [Signing & Distribution](DESKTOP_SIGNING.md) for checksum verification and Windows SmartScreen / macOS Gatekeeper notes.

## 2. Platform Setup Notes

=== "Windows"

    1. Download and run `IINTS-AF-Research-Workbench-windows-x64-setup.exe`.
    2. If Microsoft Defender SmartScreen displays an unrecognized-publisher prompt on a beta build, verify the `.sha256` checksum against GitHub Releases before continuing.
    3. Make sure Python `3.10`–`3.14` is installed (from [python.org](https://www.python.org/downloads/) with **Add Python to PATH** checked).

=== "macOS"

    1. Open `IINTS-AF-Research-Workbench-macos.dmg` and drag the app into `/Applications`. Do **not** run the app directly from inside the read-only DMG if you want in-app updates to work.
    2. Beta builds without an Apple Developer ID certificate use an ad-hoc signature, which can trigger a macOS Gatekeeper prompt on first open. Always verify the `.sha256` checksum first (see [Signing & Distribution](DESKTOP_SIGNING.md)). Never disable Gatekeeper system-wide.
    3. Python `3.10`–`3.14` is discovered automatically across Homebrew, MacPorts, and Python.org installs even when launched from Finder.

=== "Linux & Omarchy"

    For standard Linux distributions (Ubuntu, Debian, Fedora, Arch):

    ```bash
    chmod +x IINTS-AF-Research-Workbench-linux-x64.AppImage
    ./IINTS-AF-Research-Workbench-linux-x64.AppImage
    ```

    Debian/Ubuntu systems need `python3-venv` installed so the private Python engine can be created.

    For **Omarchy Linux**, install the AppImage, checksum check, private Python engine, and menu icon in one command:

    ```bash
    omarchy update
    curl -fsSLO https://raw.githubusercontent.com/python35/IINTS-SDK/main/tools/install/install_omarchy.sh
    less install_omarchy.sh
    bash install_omarchy.sh --profile desktop
    ```

    See [Omarchy Linux Install](OMARCHY_INSTALL.md) for full details.

## 3. First Launch & Private Python Engine

The desktop app uses an isolated Python environment at `~/.iints-af/python-engine` so it never conflicts with your other Python projects.

1. Open **IINTS-AF Research Workbench**.
2. If **Overview** reports *Python bridge unavailable*, click **Install Python engine** (or go to **Settings → Install or update Python SDK**).
3. Wait for the visible maintenance terminal to finish installing `iints-sdk-python35[tauri-engine]`.
4. Return to the app, click **Refresh versions**, and click **Run diagnostics**.

Advanced users can override Python discovery via `IINTS_PYTHON`, or create the private engine manually:

=== "macOS / Linux"

    ```bash
    python3 -m venv "$HOME/.iints-af/python-engine"
    "$HOME/.iints-af/python-engine/bin/python" -m pip install --upgrade pip "iints-sdk-python35[tauri-engine]"
    ```

=== "Windows PowerShell"

    ```powershell
    py -3 -m venv "$HOME\.iints-af\python-engine"
    & "$HOME\.iints-af\python-engine\Scripts\python.exe" -m pip install --upgrade pip "iints-sdk-python35[tauri-engine]"
    ```

## 4. Optional External Tools

The private Python engine installs all core simulation, reporting, MDMP, Plotly, libRoadRunner, and FMPy libraries. Separate native applications are **never** silently downloaded:

- **Ollama** (for local MedGemma 2 / Ministral 3 briefings)
- **COPASI** and **OpenCOR** (for external systems-biology labs)
- **Tailscale / SSH** (only if connecting to a remote NVIDIA Jetson)

Missing optional tools only affect the specific lab that needs them; normal simulations and reports always work offline.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Python bridge unavailable` | Click **Install Python engine**, wait for completion, then click **Refresh versions**. |
| `Python 3.10–3.14 was not found` | Install Python from [python.org](https://www.python.org/downloads/), reopen the app, and repeat setup. |
| `No module named iints_desktop` | Click **Settings → Install or update Python SDK** to repair `~/.iints-af/python-engine`. |
| Protocol list is empty | Click **Refresh versions**, run **Run diagnostics**, then click **Refresh protocols**. |
| In-app update fails on macOS | Move the app out of the mounted `.dmg` into `/Applications` first. |

??? note "Legacy Python Qt interface (`iints-desktop`)"
    The older PySide6/Qt interface remains in source for compatibility testing (`pip install "iints-sdk-python35[desktop]"`), but is no longer published as a desktop release. Use the native Tauri Research Workbench above.

Next step: [Complete User Guide (EN)](RESEARCH_WORKBENCH_GUIDE.md) or [App-Wegwijzer (Nederlands)](APP_WEGWIJZER_NL.md).
