# IINTS-AF Research Workbench beta 0.2.16

Companion desktop app for SDK **1.5.39**. Update the application and the Python engine separately in Settings. The desktop Python engine requires Python 3.11–3.14 for security-fixed Pillow 13; core SDK and headless Jetson workers support Python 3.10–3.14.

## Scientific & local-AI workbench improvements

- **Deterministic MedGemma / local-AI result digest:** structured continuous-time trapezoidal Time-in-Range (`<54`, `54–70`, `70–180`, `180–250`, `>250 mg/dL`), Kovatchev `LBGI`/`HBGI`/`BGRI`, nadir/peak event extraction and visual chart context grounding for local Ollama / MedGemma result reviews. Advisory narratives remain strictly anchored to deterministic SDK numbers.
- **Windows atomic progress & preview resilience:** resolved `PermissionError: [WinError 5]` file-locking collisions when Windows Defender or the UI polls `progress.json` during `os.replace` in `tauri_bridge.py`, and improved missing-artifact diagnostics when opening moved or deleted run directories.
- **Generation v3 & causally hardened forecasting models (`SDK 1.5.39`):** exposes the biophysically monotone and causally sign-constrained `Symbolic 11p`, `SymbolicSparse 61p`, `Symbolic_context 133p`, `A_niveau_CGM 25f` forecasters, 2-compartment `PhysioSafePredictiveShieldQ18` (`tau = 55 min`), Generation v3 pediatric/FPU `WhiteBoxAIDPumpAlgorithm` presets, and `#![no_std]` MCU crate (`iints-mcu-glucose-int8` with zero-float `symbolic_physio_shield`).

## Formal & empirical verification

- Backed by **`118` kernel-verified Lean 4 theorems (`0` `sorry`, `0` custom axioms)** in `formal/lean_sdk_proofs/`, `0-LSB` differential parity across Python, freestanding ANSI C99, `#![no_std]` Rust and Lean 4, zero-lookahead causal perturbation tests, and external retrospective evaluation on all `12` `OhioT1DM` clinical subjects (`29,875` test windows).

## Downloads

- Windows: `IINTS-AF-Research-Workbench-windows-x64-setup.exe`
- macOS: `IINTS-AF-Research-Workbench-macos.dmg`
- Linux: `IINTS-AF-Research-Workbench-linux-x64.AppImage`

Matching `.sha256` checksums accompany the installers. Platform signing depends on the certificates configured for the build; updater signatures are separate.

Research and education only. Software proofs and in-silico tests are not clinical validation. Not a medical device; never use for insulin dosing, diagnosis or treatment decisions.
