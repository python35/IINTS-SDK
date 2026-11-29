#!/usr/bin/env bash
# Non-destructive JetPack 6.2.1 ARM64 bootstrap for the IINTS Remote Research Worker.
# Preserves NVIDIA Tegra PyTorch (nv24.x) and ONNX Runtime GPU wheels in ~/.venv-jetson.
set -euo pipefail

REPO_DIR="${1:-$HOME/Documents/IINTS-SDK}"
VENV_DIR="${2:-$HOME/.venv-jetson}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "ERROR: Expected verified Jetson virtualenv at $VENV_DIR" >&2
  exit 1
fi

cd "$REPO_DIR"
# Editable install WITHOUT pulling generic PyPI torch/onnx wheels over Tegra CUDA builds
"$VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e .

mkdir -p "$HOME/.config/iints" "$HOME/.local/share/iints-worker" "$HOME/.config/systemd/user"
chmod 700 "$HOME/.config/iints" "$HOME/.local/share/iints-worker"

cp "$REPO_DIR/deploy/jetson/iints-research-worker.service" "$HOME/.config/systemd/user/iints-research-worker.service"

systemctl --user daemon-reload
systemctl --user enable --now iints-research-worker.service
loginctl enable-linger "$USER" 2>/dev/null || true

echo "Waiting for loopback worker readiness..."
sleep 2
systemctl --user status iints-research-worker.service --no-pager
