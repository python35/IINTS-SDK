# IINTS-AF Research Workbench beta 0.2.17

Companion desktop app for SDK **1.5.40**. Update the application and the Python engine separately in Settings. The desktop Python engine requires Python 3.11–3.14 for security-fixed Pillow 13; core SDK and headless Jetson workers support Python 3.10–3.14.

## Security & scientific workbench highlights

- **RustSec security patch (`0.2.17`):** upgraded `serde_json` to `1.0.157` (`RUSTSEC-2026-0649`, `RUSTSEC-2026-0650`, `RUSTSEC-2026-0659`) and refreshed `serde` (`1.0.230`), `pin-project-lite` (`0.2.19`) and `sha2` (`0.11.3`) in `Cargo.lock`.
- **Deterministic MedGemma / local-AI result digest:** continuous-time trapezoidal Time-in-Range (`<54`, `54–70`, `70–180`, `180–250`, `>250 mg/dL`), Kovatchev `LBGI`/`HBGI`/`BGRI`, nadir/peak event extraction and visual chart context grounding for local Ollama / MedGemma reviews (`medgemma_results.py`).
- **Windows atomic progress & preview resilience:** resolved `PermissionError: [WinError 5]` file-locking collisions when polling `progress.json` during `os.replace` in `tauri_bridge.py`.
- **Causally hardened forecasting & `118` Lean 4 theorems (`SDK 1.5.40`):** biophysically monotone and causally sign-constrained `Symbolic 11p`, `SymbolicSparse 61p`, `Symbolic_context 133p`, `A_niveau_CGM 25f`, 2-compartment `PhysioSafePredictiveShieldQ18` (`tau = 55 min`), Generation v3 pediatric/FPU `WhiteBoxAIDPumpAlgorithm` presets, and zero-float `#![no_std]` MCU firmware (`symbolic_physio_shield`).

## Downloads

- Windows: `IINTS-AF-Research-Workbench-windows-x64-setup.exe`
- macOS: `IINTS-AF-Research-Workbench-macos.dmg`
- Linux: `IINTS-AF-Research-Workbench-linux-x64.AppImage`

Matching `.sha256` checksums accompany the installers. Platform signing depends on the certificates configured for the build; updater signatures are separate.

Research and education only. Software proofs and in-silico tests are not clinical validation. Not a medical device; never use for insulin dosing, diagnosis or treatment decisions.
