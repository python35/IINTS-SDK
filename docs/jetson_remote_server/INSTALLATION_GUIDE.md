# Remote Jetson AI Research Server — Installation & Operations Guide

This guide configures an **NVIDIA Jetson Orin Nano (JetPack 6.2.1)** at home as a private, persistent IINTS SDK 2.0 research compute node accessible from a **Windows laptop at university** over Tailscale and SSH.

## Security Non-Negotiables

- **Zero router port forwarding:** Do **not** open ports on your home router or enable UPnP.
- **Zero unauthenticated HTTP:** The worker binds exclusively to `127.0.0.1:8775` and requires a `0600` 256-bit Bearer token (`~/.config/iints/worker.token`).
- **Key-authenticated SSH + Tailscale:** No hardcoded passwords, tokens, or private keys in code or YAML files.

---

## 1. Jetson Orin Nano Setup (Home)

### 1.1 Dedicated Non-Root User & Tailscale

1. Log in as your non-root Linux account (e.g. `rune` or dedicated `iints-worker` account).
2. Install Tailscale and bring up encrypted mesh connectivity:
   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo systemctl enable --now tailscaled
   sudo tailscale up --ssh --hostname=jetson-orin-01
   ```
3. In the [Tailscale Admin Console](https://login.tailscale.com/admin/machines), open the menu (`...`) next to `jetson-orin-01` and select **Disable key expiry** so unattended home operation survives across semester breaks.

### 1.2 JetPack 6.2.1 Python 3.10 GPU Virtualenv

Create the virtual environment with `--system-site-packages` so JetPack's native `tensorrt` (`10.3.0`) bindings remain accessible alongside NVIDIA's Tegra CUDA 12.6 wheels:

```bash
python3 -m venv ~/.venv-jetson --system-site-packages
source ~/.venv-jetson/bin/activate
pip install -U pip "setuptools>=68,<85" wheel
# Install Tegra CUDA 12.6 PyTorch & ONNX Runtime GPU from Jetson AI Lab index (never generic PyPI torch!)
pip install --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 torch onnxruntime-gpu
pip install "iints-sdk-python35[jetson]" --no-deps
```

### 1.3 Bootstrap Persistent `systemd` Worker

From your `~/Documents/IINTS-SDK` checkout on the Jetson:

```bash
bash deploy/jetson/bootstrap_jetson_worker.sh ~/Documents/IINTS-SDK ~/.venv-jetson
```

This script:
- Installs `iints-sdk-python35` editable (`--no-build-isolation --no-deps -e .`) without touching Tegra GPU wheels;
- Creates `0700` directories `~/.config/iints` and `~/.local/share/iints-worker`;
- Installs and starts `~/.config/systemd/user/iints-research-worker.service` (`127.0.0.1:8775`);
- Enables `loginctl enable-linger $USER` so the worker starts automatically on boot without requiring an active desktop login.

---

## 2. Windows Laptop Setup (University / Home)

### 2.1 Tailscale & Ed25519 SSH Key

1. Install Tailscale on Windows (`winget install --id Tailscale.Tailscale -e`) and sign in to the same Tailnet.
2. Generate an Ed25519 SSH keypair and install the public key onto the Jetson:
   ```powershell
   ssh-keygen -t ed25519 -f "$env:USERPROFILE\.ssh\id_ed25519" -C "iints-laptop"
   Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" | ssh rune@100.96.212.49 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
   ```
3. Add `jetson-orin-01` to `C:\Users\<You>\.ssh\config`:
   ```sshconfig
   Host jetson-orin-01
       HostName 100.96.212.49
       User rune
       IdentityFile ~/.ssh/id_ed25519
       IdentitiesOnly yes
       ServerAliveInterval 30
       ServerAliveCountMax 3
   ```

### 2.2 Register Compute Node & Run Diagnostics

```powershell
iints compute register jetson-orin-01 --transport ssh --ssh-target jetson-orin-01 --default
iints compute nodes
iints compute doctor jetson-orin-01
```

---

## 3. End-to-End University Workflow (Disconnect-Safe)

```powershell
# 1. Submit synthetic forecasting + robustness + TensorRT benchmark (returns in <1s)
iints experiment submit deploy/jetson/experiment_synthetic_demo.yaml --target jetson-orin-01

# 2. Close laptop / commute / reconnect later from university Wi-Fi
iints experiment list --target jetson-orin-01
iints experiment status <JOB_ID> --target jetson-orin-01
iints experiment logs <JOB_ID> --target jetson-orin-01

# 3. Download full artifact bundle and verify SHA-256 manifest locally
iints experiment artifacts <JOB_ID> --target jetson-orin-01 --download-dir results/jetson_runs/<JOB_ID>
```
