"""Unified Compute Node Client (`ssh`, `http`, and `local` transports).

Used identically by:
- `iints compute` & `iints experiment` CLI commands,
- `IINTS Research Studio 2.0` (`iints.studio`), and
- `IINTS-AF Research Workbench` (`iints_desktop.tauri_bridge`).

Verifies SHA-256 artifact integrity upon extraction of downloaded job bundles.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.parse
import urllib.request

from iints.compute.contracts import (
    ArtifactEntry,
    ComputeNodeRecord,
    ComputeSecurityError,
    JobRecord,
    RemoteExperimentSpec,
    dump_remote_experiment_yaml,
    load_node_registry,
    load_remote_experiment_yaml,
    resolve_confined_path,
    validate_safe_identifier,
)
from iints.compute.worker import ComputeWorkerEngine
from iints.sdk2.reproducibility import sha256_file

__all__ = [
    "ComputeClientError",
    "ComputeNodeClient",
    "resolve_compute_client",
]


class ComputeClientError(RuntimeError):
    """Raised on remote transport, authentication, or integrity errors."""


def _safe_extract_tar_gz(tar_bytes: bytes, dest_dir: Path) -> List[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[Path] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            out_path = resolve_confined_path(dest_dir, member.name)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is not None:
                out_path.write_bytes(src.read())
                extracted.append(out_path)
    return extracted


def _verify_downloaded_manifest(dest_dir: Path) -> Dict[str, Any]:
    manifest_file = dest_dir / "artifact_manifest.json"
    if not manifest_file.is_file():
        return {"verified": False, "checked_files": 0, "note": "No artifact_manifest.json present yet."}
    mdata = json.loads(manifest_file.read_text(encoding="utf-8"))
    entries = [ArtifactEntry.model_validate(a) for a in mdata.get("artifacts", [])]
    for entry in entries:
        fpath = resolve_confined_path(dest_dir, entry.relative_path)
        if not fpath.is_file():
            raise ComputeClientError(f"Downloaded bundle missing expected artifact '{entry.relative_path}'.")
        actual_sha = sha256_file(fpath)
        if actual_sha != entry.sha256:
            raise ComputeClientError(
                f"SHA-256 mismatch on '{entry.relative_path}': expected {entry.sha256}, got {actual_sha}."
            )
    return {
        "verified": True,
        "checked_files": len(entries),
        "manifest_sha256": mdata.get("manifest_sha256"),
    }


class ComputeNodeClient:
    """Transport-agnostic client for a registered IINTS compute node."""

    def __init__(
        self,
        node: ComputeNodeRecord,
        *,
        local_engine: Optional[ComputeWorkerEngine] = None,
        auth_token: Optional[str] = None,
    ) -> None:
        self.node = node
        self._local_engine = local_engine
        self._auth_token = auth_token

    def _get_local_engine(self) -> ComputeWorkerEngine:
        if self._local_engine is None:
            ws = Path(self.node.local_workspace or (Path.home() / ".iints" / "local_worker"))
            self._local_engine = ComputeWorkerEngine(ws, node_id=self.node.node_id)
            self._local_engine.start()
        return self._local_engine

    def _resolve_http_token(self) -> str:
        if self._auth_token:
            return self._auth_token
        env_val = os.environ.get(self.node.token_env_var, "").strip()
        if env_val:
            return env_val
        tok_file = Path(self.node.remote_token_path).expanduser()
        if tok_file.is_file():
            return tok_file.read_text(encoding="utf-8").strip()
        raise ComputeClientError(
            f"No Bearer token available for HTTP node '{self.node.node_id}'. "
            f"Set environment variable {self.node.token_env_var}."
        )

    def _http_request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        binary: bool = False,
        timeout: float = 30.0,
    ) -> Any:
        base_url = (self.node.http_url or self.node.remote_worker_url).rstrip("/")
        token = self._resolve_http_token()
        headers = {"Authorization": f"Bearer {token}"}
        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                raw = resp.read()
                return raw if binary else json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ComputeClientError(f"HTTP {exc.code} from {self.node.node_id}: {detail}") from exc
        except Exception as exc:
            raise ComputeClientError(f"Connection to {self.node.node_id} failed: {exc}") from exc

    def _ssh_request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        binary: bool = False,
        timeout: float = 45.0,
    ) -> Any:
        if not self.node.ssh_target:
            raise ComputeClientError(f"Node '{self.node.node_id}' uses transport='ssh' without ssh_target.")
        ssh_bin = shutil.which("ssh") or "ssh"
        ssh_cmd = [
            ssh_bin,
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
        ]
        if self.node.ssh_port != 22:
            ssh_cmd.extend(["-p", str(self.node.ssh_port)])
        ssh_cmd.extend(
            [
                self.node.ssh_target,
                (
                    f"if [ -f ~/Documents/IINTS-SDK/src/iints/compute/ssh_bridge.py ]; then "
                    f"exec {self.node.remote_python} ~/Documents/IINTS-SDK/src/iints/compute/ssh_bridge.py; "
                    f"else exec {self.node.remote_python} -m iints.compute.ssh_bridge; fi"
                ),
            ]
        )
        req_payload = {
            "worker_url": self.node.remote_worker_url,
            "token_path": self.node.remote_token_path,
            "method": method,
            "path": path,
            "json_body": json_body,
            "binary": binary,
            "timeout": timeout,
        }
        try:
            proc = subprocess.run(  # noqa: S603
                ssh_cmd,
                input=json.dumps(req_payload),
                capture_output=True,
                text=True,
                timeout=timeout + 15.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ComputeClientError(f"SSH request to '{self.node.ssh_target}' timed out.") from exc
        except Exception as exc:
            raise ComputeClientError(f"Failed to invoke SSH to '{self.node.ssh_target}': {exc}") from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            raise ComputeClientError(
                f"SSH transport to '{self.node.ssh_target}' exited with code {proc.returncode}: {stderr}"
            )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise ComputeClientError(f"Empty SSH bridge response from '{self.node.ssh_target}'.")
        envelope = json.loads(lines[-1])
        if not envelope.get("ok"):
            raise ComputeClientError(
                f"Remote worker on '{self.node.node_id}' returned {envelope.get('status_code')}: {envelope.get('error')}"
            )
        if binary:
            return base64.b64decode(envelope["data_b64"])
        return envelope["data"]

    def doctor(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.node.transport == "local":
            caps = self._get_local_engine().capabilities()
        elif self.node.transport == "http":
            caps = self._http_request("GET", "/v1/capabilities")
        else:
            caps = self._ssh_request("GET", "/v1/capabilities")
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "reachable": True,
            "node_id": self.node.node_id,
            "transport": self.node.transport,
            "roundtrip_ms": rtt_ms,
            "capabilities": caps,
        }

    def submit(self, spec_or_yaml: RemoteExperimentSpec | str | Path) -> JobRecord:
        if isinstance(spec_or_yaml, RemoteExperimentSpec):
            yaml_text = dump_remote_experiment_yaml(spec_or_yaml)
        else:
            _, yaml_text = load_remote_experiment_yaml(spec_or_yaml)

        if self.node.transport == "local":
            return self._get_local_engine().submit_yaml(yaml_text)
        if self.node.transport == "http":
            data = self._http_request("POST", "/v1/jobs", json_body={"experiment_yaml": yaml_text})
        else:
            data = self._ssh_request("POST", "/v1/jobs", json_body={"experiment_yaml": yaml_text})
        return JobRecord.model_validate(data)

    def list_jobs(self, *, limit: int = 50, status: Optional[str] = None) -> List[JobRecord]:
        if self.node.transport == "local":
            return self._get_local_engine().store.list_jobs(limit=limit, status=status)
        qs = f"?limit={int(limit)}" + (f"&status={urllib.parse.quote(status)}" if status else "")
        data = (
            self._http_request("GET", f"/v1/jobs{qs}")
            if self.node.transport == "http"
            else self._ssh_request("GET", f"/v1/jobs{qs}")
        )
        return [JobRecord.model_validate(j) for j in data.get("jobs", [])]

    def status(self, job_id: str) -> JobRecord:
        safe_id = validate_safe_identifier(job_id, "job_id")
        if self.node.transport == "local":
            rec = self._get_local_engine().store.get_job(safe_id)
            if rec is None:
                raise ComputeClientError(f"Job '{safe_id}' not found on local node.")
            return rec
        path = f"/v1/jobs/{safe_id}"
        data = self._http_request("GET", path) if self.node.transport == "http" else self._ssh_request("GET", path)
        return JobRecord.model_validate(data)

    def cancel(self, job_id: str) -> JobRecord:
        safe_id = validate_safe_identifier(job_id, "job_id")
        if self.node.transport == "local":
            return self._get_local_engine().cancel_job(safe_id)
        path = f"/v1/jobs/{safe_id}/cancel"
        data = self._http_request("POST", path) if self.node.transport == "http" else self._ssh_request("POST", path)
        return JobRecord.model_validate(data)

    def logs(self, job_id: str, *, tail_bytes: int = 65536) -> Dict[str, Any]:
        safe_id = validate_safe_identifier(job_id, "job_id")
        if self.node.transport == "local":
            return self._get_local_engine().read_logs(safe_id, tail_bytes=tail_bytes)
        path = f"/v1/jobs/{safe_id}/logs?tail_bytes={int(tail_bytes)}"
        return self._http_request("GET", path) if self.node.transport == "http" else self._ssh_request("GET", path)

    def artifacts(self, job_id: str, *, download_dir: Optional[Path] = None) -> Dict[str, Any]:
        safe_id = validate_safe_identifier(job_id, "job_id")
        if self.node.transport == "local":
            eng = self._get_local_engine()
            rec = eng.store.get_job(safe_id)
            if rec is None:
                raise ComputeClientError(f"Job '{safe_id}' not found.")
            info: Dict[str, Any] = {
                "job_id": safe_id,
                "artifact_manifest_sha256": rec.artifact_manifest_sha256,
                "artifacts": [a.model_dump(mode="json") for a in eng.store.get_artifacts(safe_id)],
            }
            if download_dir is not None:
                raw_tar = eng.build_bundle_tar_bytes(safe_id)
                dest = Path(download_dir).expanduser().resolve()
                files = _safe_extract_tar_gz(raw_tar, dest)
                info["downloaded_to"] = str(dest)
                info["extracted_count"] = len(files)
                info["integrity"] = _verify_downloaded_manifest(dest)
            return info

        path = f"/v1/jobs/{safe_id}/artifacts"
        info = self._http_request("GET", path) if self.node.transport == "http" else self._ssh_request("GET", path)
        if download_dir is not None:
            bpath = f"/v1/jobs/{safe_id}/bundle.tar.gz"
            raw_tar = (
                self._http_request("GET", bpath, binary=True, timeout=120.0)
                if self.node.transport == "http"
                else self._ssh_request("GET", bpath, binary=True, timeout=120.0)
            )
            dest = Path(download_dir).expanduser().resolve()
            files = _safe_extract_tar_gz(raw_tar, dest)
            info["downloaded_to"] = str(dest)
            info["extracted_count"] = len(files)
            info["integrity"] = _verify_downloaded_manifest(dest)
        return info


def resolve_compute_client(
    target: Optional[str] = None,
    *,
    registry_path: Optional[Path] = None,
) -> ComputeNodeClient:
    reg = load_node_registry(registry_path)
    chosen = target or reg.default_node
    if not chosen or chosen not in reg.nodes:
        available = sorted(reg.nodes.keys())
        raise ComputeClientError(
            f"Unknown compute target '{chosen}'. Registered nodes: {available}. "
            "Register a node with `iints compute register`."
        )
    return ComputeNodeClient(reg.nodes[chosen])
