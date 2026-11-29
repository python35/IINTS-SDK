# IINTS-AF Research Workbench beta 0.2.15

Companion desktop app for SDK **1.5.38**. Update the application and the Python engine separately in Settings. The desktop Python engine now requires Python 3.11–3.14 for security-fixed Pillow 13; the headless Jetson worker continues to support Python 3.10.

## Remote Jetson

- Connect using the existing registered SSH/HTTP compute node.
- Inspect actual CUDA/GPU, TensorRT, memory, disk and timestamped tegrastats readings.
- Submit synthetic studies, server-registered OhioT1DM studies or edge benchmarks.
- Inspect queued/running/completed tasks, bounded worker logs and progress; cancel active tasks.
- Download completed results into quarantine, verify the remote manifest and file SHA-256 checks, then open the study in Forecasting lab and the 12-point CGM sandbox.
- Jobs remain owned by the remote worker when the desktop app closes. No local patient files are uploaded by the desktop submission form.

## Interface and correctness

- Clearer workspace navigation, collapsible advanced tools and reduced-motion-aware feedback.
- Independent content scrolling, a full-height sidebar and a compact bottom status bar.
- Failed or changed result/study imports clear stale metrics, certificates, sandbox predictions and edge-bundle paths. Late replies from earlier studies are ignored.
- Correct interval duration, explicit seed-zero handling and actual runtime availability reporting.
- Updated Rust dependencies to address the security advisories detected by the release audit; the audit remains enabled.

## Downloads

- Windows: `IINTS-AF-Research-Workbench-windows-x64-setup.exe`
- macOS: `IINTS-AF-Research-Workbench-macos.dmg`
- Linux: `IINTS-AF-Research-Workbench-linux-x64.AppImage`

Checksums accompany the installers. Platform signing depends on the certificates configured for the build; updater signatures are separate. See the desktop signing documentation for platform-specific details.

The remote workflow was exercised against a real Jetson Orin Nano using synthetic data, including GUI submission, worker completion, verified download and automatic study opening. Software tests are not clinical validation.

Research and education only. Not a medical device; never use it for insulin dosing, diagnosis or treatment decisions.
