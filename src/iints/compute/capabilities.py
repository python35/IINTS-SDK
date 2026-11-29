"""Hardware, GPU, JetPack, CUDA, TensorRT, ONNX Runtime & Disk Capability Probe.

Records complete hardware/software provenance on both NVIDIA Jetson Orin Nano
(JetPack 6.x / L4T R36.x ARM64) and standard x86_64/ARM workstations without
assuming desktop-only tools (`nvidia-smi` is optional; Tegra `/etc/nv_tegra_release`,
`/proc/device-tree/model`, `tegrastats`, and `/usr/src/tensorrt/bin/trtexec` are
first-class citizens).
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from iints.forecasting.deployment.edge_worker import parse_tegrastats_line
from iints.jetson.endurance import collect_jetson_hardware_info

__all__ = [
    "probe_compute_capabilities",
    "check_disk_space_preflight",
]


def _run_short(cmd: List[str], timeout: float = 4.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return out if proc.returncode == 0 and out else None
    except Exception:
        return None


def _detect_container() -> Dict[str, Any]:
    in_docker = Path("/.dockerenv").exists()
    cgroup_hint = None
    cg = Path("/proc/1/cgroup")
    if cg.is_file():
        try:
            txt = cg.read_text(encoding="utf-8", errors="ignore")
            for token in ("docker", "containerd", "kubepods", "lxc"):
                if token in txt:
                    cgroup_hint = token
                    break
        except Exception:
            pass
    return {
        "is_container": bool(in_docker or cgroup_hint),
        "runtime_hint": cgroup_hint or ("docker" if in_docker else "bare_metal_host"),
        "image_env": os.environ.get("CONTAINER_IMAGE") or os.environ.get("NVIDIA_VISIBLE_DEVICES"),
    }


def _sample_single_tegrastats() -> Dict[str, Optional[float]]:
    exe = shutil.which("tegrastats") or (
        "/usr/bin/tegrastats" if Path("/usr/bin/tegrastats").is_file() else None
    )
    if not exe:
        return {}
    try:
        proc = subprocess.Popen(  # noqa: S603
            [exe, "--interval", "150"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        line = proc.stdout.readline().strip() if proc.stdout is not None else ""
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except Exception:
            proc.kill()
        return parse_tegrastats_line(line) if line else {}
    except Exception:
        return {}


def check_disk_space_preflight(workspace_dir: Path, min_free_gb: float = 2.0) -> Dict[str, float]:
    """Verify free storage in `workspace_dir` meets `min_free_gb`."""
    target = workspace_dir if workspace_dir.exists() else workspace_dir.parent
    target.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target)
    free_gb = usage.free / (1024.0**3)
    total_gb = usage.total / (1024.0**3)
    return {
        "free_gb": round(free_gb, 3),
        "total_gb": round(total_gb, 3),
        "required_free_gb": float(min_free_gb),
        "passed": float(free_gb >= min_free_gb),
    }


def probe_compute_capabilities(
    workspace_dir: Optional[Path] = None,
    *,
    node_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect comprehensive hardware, GPU, runtime, storage, and SDK capabilities."""
    import iints

    probe_path = (workspace_dir or Path.cwd()).resolve()
    probe_path.mkdir(parents=True, exist_ok=True)
    disk = check_disk_space_preflight(probe_path, min_free_gb=1.0)

    jetson_hw = collect_jetson_hardware_info()
    tegra_release = None
    tegra_file = Path("/etc/nv_tegra_release")
    if tegra_file.is_file():
        try:
            tegra_release = tegra_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
        except Exception:
            pass

    board_model = jetson_hw.get("device_model")
    if not board_model and Path("/proc/device-tree/model").is_file():
        try:
            board_model = Path("/proc/device-tree/model").read_bytes().replace(b"\x00", b"").decode("utf-8", "ignore").strip()
        except Exception:
            pass

    # PyTorch / CUDA probe
    torch_info: Dict[str, Any] = {"installed": False, "cuda_available": False}
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        dev_name = torch.cuda.get_device_name(0) if cuda_ok else None
        mem_total_mb = None
        mem_free_mb = None
        if cuda_ok:
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                mem_free_mb = round(free_b / (1024.0**2), 1)
                mem_total_mb = round(total_b / (1024.0**2), 1)
            except Exception:
                props = torch.cuda.get_device_properties(0)
                mem_total_mb = round(props.total_memory / (1024.0**2), 1)
        torch_info = {
            "installed": True,
            "version": str(torch.__version__),
            "cuda_runtime_version": getattr(torch.version, "cuda", None),
            "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "cuda_available": cuda_ok,
            "device_name": dev_name,
            "gpu_memory_total_mb": mem_total_mb,
            "gpu_memory_free_mb": mem_free_mb,
        }
    except Exception as exc:
        torch_info["error"] = f"{type(exc).__name__}: {exc}"

    # ONNX & ONNX Runtime probe
    onnx_version: Optional[str] = None
    try:
        import onnx

        onnx_version = str(onnx.__version__)
    except Exception:
        pass

    ort_info: Dict[str, Any] = {"installed": False, "providers": []}
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        ort_info = {
            "installed": True,
            "version": str(ort.__version__),
            "providers": providers,
            "cuda_ep_available": "CUDAExecutionProvider" in providers,
            "tensorrt_ep_available": "TensorrtExecutionProvider" in providers,
        }
    except Exception as exc:
        ort_info["error"] = f"{type(exc).__name__}: {exc}"

    # Native TensorRT & trtexec probe
    trt_py_version: Optional[str] = None
    try:
        import tensorrt as trt  # type: ignore[import-not-found]

        trt_py_version = str(trt.__version__)
    except Exception:
        pass

    trtexec_bin = shutil.which("trtexec") or (
        "/usr/src/tensorrt/bin/trtexec" if Path("/usr/src/tensorrt/bin/trtexec").is_file() else None
    )
    nvcc_bin = shutil.which("nvcc") or (
        "/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None
    )
    nvcc_version = _run_short([nvcc_bin, "--version"]) if nvcc_bin else None

    # System RAM probe
    ram_total_mb: Optional[float] = None
    ram_avail_mb: Optional[float] = None
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total_mb = round(vm.total / (1024.0**2), 1)
        ram_avail_mb = round(vm.available / (1024.0**2), 1)
    except Exception:
        pass

    # SQLite WAL verification
    sqlite_wal_ok = False
    try:
        with tempfile.TemporaryDirectory() as td:
            conn = sqlite3.connect(Path(td) / "probe.db")
            mode = str(conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]).lower()
            conn.close()
            sqlite_wal_ok = mode == "wal"
    except Exception:
        pass

    tegrastats_sample = _sample_single_tegrastats()

    # Git commit if running from source checkout
    repo_root = Path(__file__).resolve().parents[3]
    git_sha = _run_short(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"])

    return {
        "node_id": node_id or platform.node(),
        "hostname": platform.node(),
        "os": platform.system(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "is_jetson": bool(tegra_release or (board_model and "jetson" in board_model.lower())),
        "board_model": board_model,
        "jetpack_l4t_release": tegra_release,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "iints_sdk_version": getattr(iints, "__version__", "unknown"),
        "iints_git_commit": git_sha,
        "container": _detect_container(),
        "pytorch": torch_info,
        "onnx_version": onnx_version,
        "onnxruntime": ort_info,
        "tensorrt": {
            "python_version": trt_py_version,
            "trtexec_path": trtexec_bin,
            "available": bool(trt_py_version or trtexec_bin or ort_info.get("tensorrt_ep_available")),
        },
        "cuda_nvcc": {
            "nvcc_path": nvcc_bin,
            "version_output": nvcc_version.splitlines()[-1] if nvcc_version else None,
        },
        "memory": {
            "ram_total_mb": ram_total_mb,
            "ram_available_mb": ram_avail_mb,
        },
        "disk": disk,
        "sqlite": {
            "version": sqlite3.sqlite_version,
            "wal_supported": sqlite_wal_ok,
        },
        "tegrastats_available": bool(shutil.which("tegrastats") or Path("/usr/bin/tegrastats").is_file()),
        "tegrastats_live": tegrastats_sample,
        "clinical_use": False,
    }
