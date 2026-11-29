# IINTS SDK 2.0 — Remote Jetson AI Research Server Architecture

> **Scope & Pre-Clinical Boundary:** Research, education, and in-silico algorithm evaluation only (`clinical_use=False`, `medical_device=False`). Never connected to insulin delivery hardware.

## 1. Phase 1 Audit — Reused vs. Newly Introduced Components

Before introducing `iints.compute`, the existing SDK was audited to maximize reuse and prevent architectural duplication:

| Existing Module | Status | Role in Remote Jetson Architecture |
| --- | --- | --- |
| `src/iints/forecasting/training/trainer.py` | **Reused directly** | Multi-seed `Persistence`, `SVD-Ridge`, `GRU`, and `TCN` training with chronological embargo and Model Registry persistence. |
| `src/iints/forecasting/evaluation/robustness.py` | **Reused directly** | Phase 4 CGM sensor-fault benchmark (dropout+LOCF, Gaussian noise, interstitial delay). |
| `src/iints/forecasting/deployment/onnx_export.py` | **Reused directly** | Static `(1, 12, C)` ONNX opset-17 export, `trtexec --fp16` TensorRT `.plan` compilation, and numerical parity verification. |
| `src/iints/forecasting/deployment/edge_worker.py` | **Reused directly** | `TegrastatsMonitor` (`VDD_IN` mW, `GR3D_FREQ` %, thermal rails) and batch-size-1 `benchmark_edge_inference()`. |
| `src/iints/jetson/endurance.py` | **Reused directly** | `collect_jetson_hardware_info()` for device-tree board model and Tegra metadata. |
| `src/iints/sdk2/reproducibility.py` | **Reused directly** | `sha256_file`, `sha256_json`, and single-experiment execution (`run_single_experiment`). |
| `src/iints/compute/*` | **New (SDK 2.0)** | Compute-node registry, capability probe, SQLite WAL job queue, isolated subprocess runner, loopback SSH bridge, and authenticated FastAPI worker. |
| `src/iints/cli/compute_cli.py` | **New (SDK 2.0)** | `iints compute` and `iints experiment` CLI command groups, sharing `ComputeNodeClient` with `iints.studio`. |

## 2. JetPack 6.2.1 (`L4T R36.4.7`) & Linux ARM64 Constraints

1. **Tegra Unified Memory (7.4 GiB shared CPU/GPU):**
   - Unlike discrete desktop GPUs, the Orin Nano shares physical LPDDR5 across Linux, CUDA contexts, TensorRT builders, and Python processes.
   - Running concurrent training or `trtexec` jobs risks Linux OOM-killer invocations; therefore `ComputeWorkerEngine` enforces **strict single-GPU FIFO execution (`max_concurrent_gpu_jobs = 1`)** and systemd `MemoryMax=5600M`.
2. **ARM64 Wheel Provenance (`nv24.08` / JetPack 6 CUDA 12.6):**
   - Standard PyPI `torch` `aarch64` wheels target SBSA server GPUs and report `torch.cuda.is_available() == False` on Jetson Tegra iGPUs.
   - `deploy/jetson/bootstrap_jetson_worker.sh` installs `iints-sdk-python35` into `~/.venv-jetson` (`--system-site-packages` for native TensorRT `10.3.0`) using `--no-build-isolation --no-deps -e .`, preserving NVIDIA's verified Tegra `torch 2.5.0a0+nv24.8` and `onnxruntime-gpu 1.24.0` (`TensorrtExecutionProvider`, `CUDAExecutionProvider`).
   - `pyproject.toml` pins (`setuptools>=68.0.0,<85.0.0`, `cryptography>=42.0.0,<52.0.0`) are aligned with both Ubuntu 22.04 Python 3.10 (`aarch64`) and Windows Python 3.14 (`x86_64`).

## 3. System Topology & Zero-Public-Port Transport

```mermaid
flowchart LR
    subgraph Laptop["Windows Laptop (University / Home)"]
        CLI["iints compute / experiment CLI"]
        Studio["Research Studio 2.0 & Tauri Workbench"]
        Client["ComputeNodeClient (SHA-256 Verifier)"]
        CLI --> Client
        Studio --> Client
    end

    subgraph Tailnet["Encrypted WireGuard Mesh (Tailscale)"]
        SSH["Tailscale + Ed25519 SSH (Port 22, BatchMode)"]
    end

    subgraph Jetson["NVIDIA Jetson Orin Nano Super (Home)"]
        Bridge["iints.compute.ssh_bridge (stdin JSON -> 127.0.0.1)"]
        Daemon["FastAPI Worker (127.0.0.1:8775, Bearer HMAC)"]
        DB[("SQLite WAL (jobs.sqlite3)")]
        Runner["Isolated Child Process (iints.compute.job_runner)"]
        GPU["Orin GPU: PyTorch CUDA 12.6 / ORT / TensorRT 10.3 + tegrastats"]

        Bridge --> Daemon
        Daemon --> DB
        Daemon --> Runner
        Runner --> GPU
    end

    Client --> SSH --> Bridge
```

## 4. Job State Machine & Laptop-Disconnect Resilience

1. **Submission (`queued`):** Client validates `RemoteExperimentSpec` YAML locally and posts it over SSH to `127.0.0.1:8775/v1/jobs`. The worker runs security policy checks + NVMe disk-space preflight, writes immutable `spec_frozen.yaml` (`spec_sha256`), inserts the `queued` row in SQLite WAL, and returns `job_id` in `< 1 s`.
2. **Laptop Disconnect:** Because `ComputeWorkerEngine` runs under `systemd --user` with `loginctl enable-linger`, closing the laptop lid or dropping university Wi-Fi has zero impact on job execution.
3. **Isolated Execution (`running`):** Background thread claims the oldest `queued` job and spawns `python -m iints.compute.job_runner` in a new process session (`start_new_session=True`, stripped of `IINTS_WORKER_TOKEN`), streaming bounded `stdout.log` / `stderr.log` and polling `progress.json`, wall-clock timeout, and process-tree RSS memory.
4. **Completion (`succeeded` | `failed` | `cancelled` | `interrupted`):** Runner writes `environment.json`, `result_summary.json`, and `artifact_manifest.json` (per-file SHA-256 + manifest SHA-256). On worker restart after power loss, `recover_interrupted_jobs()` transitions any orphaned `running` job to `interrupted` (or re-queues it when `--requeue-interrupted` is enabled).
5. **Reconnection & Verified Retrieval:** Client calls `iints experiment artifacts JOB_ID --download-dir ./results`, streaming `bundle.tar.gz` and re-verifying every extracted file against `artifact_manifest.json`.
