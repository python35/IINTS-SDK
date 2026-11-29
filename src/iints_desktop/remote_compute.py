"""Desktop actions over the existing registered compute-node client.

No SSH commands, credentials, patient files or registry edits are accepted from
the webview. Downloads stay quarantined until their advertised manifest matches.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from iints.compute.client import ComputeClientError, resolve_compute_client
from iints.compute.contracts import (
    ForecastingJobParams, EdgeBenchmarkJobParams, RemoteExperimentSpec,
    load_node_registry, validate_safe_identifier, resolve_confined_path,
)
from iints.sdk2.reproducibility import sha256_json


class DesktopComputeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["nodes", "probe", "refresh", "jobs", "job", "submit", "cancel", "download"]
    node_id: str | None = None
    job_id: str | None = None
    preset: Literal["synthetic_baselines", "synthetic_study", "ohio_study", "edge_benchmark"] = "synthetic_baselines"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    subjects: int = Field(default=6, ge=2, le=50)
    epochs: int = Field(default=5, ge=1, le=100)
    dataset_key: str | None = None
    output_dir: str = Field(default="~/IINTS-Jetson-Results", max_length=2048)

    @field_validator("node_id", "job_id", "dataset_key")
    @classmethod
    def safe_id(cls, value: str | None) -> str | None:
        return validate_safe_identifier(value) if value is not None else None


def experiment_for(request: DesktopComputeRequest) -> RemoteExperimentSpec:
    preset = request.preset
    if preset == "ohio_study" and not request.dataset_key:
        raise ValueError("Choose a registered OhioT1DM dataset alias on the remote worker.")
    common = dict(experiment_name=f"desktop_{preset}_{uuid.uuid4().hex[:8]}", seed=request.seed,
                  timeout_seconds=3600, max_memory_mb=4096,
                  tags={"source": "tauri", "preset": preset})
    if preset == "edge_benchmark":
        return RemoteExperimentSpec(**common, job_type="edge_benchmark",
            edge_benchmark=EdgeBenchmarkJobParams(virtual_subjects=request.subjects,
                seed=request.seed, max_epochs=request.epochs, warmup_runs=10, benchmark_runs=50))
    return RemoteExperimentSpec(**common,
        job_type="forecasting_baselines" if preset == "synthetic_baselines" else "forecasting_study",
        forecasting=ForecastingJobParams(
            dataset="ohiot1dm" if preset == "ohio_study" else "iints_virtual",
            remote_dataset_key=request.dataset_key if preset == "ohio_study" else None,
            virtual_subjects=request.subjects, seeds=(request.seed,), max_epochs=request.epochs,
            run_robustness=preset != "synthetic_baselines", export_edge=preset != "synthetic_baselines"))


def _download(client, request: DesktopComputeRequest, job) -> dict:
    if job.status != "succeeded":
        raise ValueError("Only succeeded jobs can be imported. Inspect failed or incomplete jobs in the log viewer.")
    if not job.artifact_manifest_sha256:
        raise ComputeClientError("The completed job has no advertised artifact manifest checksum.")
    if not request.output_dir.strip():
        raise ValueError("Choose a local download folder.")
    root = Path(request.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".partial-", dir=root))
    try:
        info = client.artifacts(job.job_id, download_dir=staging)
        if not info.get("integrity", {}).get("verified"):
            raise ComputeClientError("Download has no verified artifact manifest.")
        manifest = json.loads((staging / "artifact_manifest.json").read_text(encoding="utf-8"))
        advertised = manifest.pop("manifest_sha256", None)
        expected = job.artifact_manifest_sha256
        if not (advertised == expected == info.get("artifact_manifest_sha256") == sha256_json(manifest)):
            raise ComputeClientError("Downloaded manifest does not match the remote job checksum.")
        entries = manifest.get("artifacts", [])
        listed = set()
        hashes = {}
        for entry in entries:
            path = resolve_confined_path(staging, entry["relative_path"])
            if path.stat().st_size != entry["size_bytes"]:
                raise ComputeClientError("Artifact size does not match the verified manifest.")
            listed.add(path)
            hashes[path] = entry["sha256"]
        artifact_root = staging / "artifacts"
        actual = {p.resolve() for p in artifact_root.rglob("*") if p.is_file()}
        if not actual or not actual.issubset(listed):
            raise ComputeClientError("Study artifacts are missing or not covered by the manifest.")
        # Registry references must stay inside the verified portable bundle;
        # never follow a checkpoint path back to the worker's filesystem.
        registry = artifact_root / "model_registry"
        index = registry / "registry_index.json"
        if index.is_file():
            for model in json.loads(index.read_text(encoding="utf-8")):
                checkpoint = resolve_confined_path(registry, model["checkpoint_file"])
                if checkpoint not in listed:
                    raise ComputeClientError("Registry checkpoint is not covered by the verified manifest.")
                if hashes[checkpoint] != model.get("checkpoint_sha256"):
                    raise ComputeClientError("Registry checkpoint checksum differs from the verified manifest.")
        final = root / f"{client.node.node_id}-{job.job_id}-{uuid.uuid4().hex[:8]}"
        staging.rename(final)
        return {"job_id": job.job_id, "node_id": client.node.node_id,
                "download_dir": str(final), "study_dir": str(final / "artifacts"),
                "integrity": {"verified": True, "checked_files": len(entries), "manifest_sha256": expected}}
    finally:
        # Only remove our generated quarantine directory, never the chosen root.
        if staging.exists() and staging.parent.resolve() == root:
            shutil.rmtree(staging)


def handle_desktop_compute(payload: dict) -> dict:
    request = DesktopComputeRequest.model_validate(payload)
    if request.action == "nodes":
        registry = load_node_registry()
        nodes = [node for node in registry.nodes.values() if node.transport in ("ssh", "http")]
        default = registry.default_node if any(node.node_id == registry.default_node for node in nodes) else (nodes[0].node_id if nodes else None)
        return {"default_node": default, "nodes": [
            {"node_id": node.node_id, "transport": node.transport, "description": node.description}
            for node in nodes]}
    client = resolve_compute_client(request.node_id)
    if request.action == "probe":
        return client.doctor()
    if request.action == "refresh":
        result = {"probe": client.doctor(), "jobs": [job.model_dump(mode="json") for job in client.list_jobs(limit=30)]}
        if request.job_id:
            try:
                result["selected"] = {"job": client.status(request.job_id).model_dump(mode="json"),
                                      "logs": client.logs(request.job_id, tail_bytes=65536)}
            except (ComputeClientError, KeyError) as exc:
                result["selected_error"] = str(exc)
        return result
    if request.action == "jobs":
        return {"node_id": client.node.node_id, "jobs": [job.model_dump(mode="json") for job in client.list_jobs(limit=30)]}
    if request.action == "submit":
        if client.node.transport == "local":
            raise ValueError("Desktop remote jobs require a persistent SSH/HTTP worker; the in-process local CLI worker cannot outlive this request.")
        return {"node_id": client.node.node_id, "job": client.submit(experiment_for(request)).model_dump(mode="json")}
    if not request.job_id:
        raise ValueError("Select a job first.")
    job = client.status(request.job_id)
    if request.action == "job":
        return {"node_id": client.node.node_id, "job": job.model_dump(mode="json"),
                "logs": client.logs(job.job_id, tail_bytes=65536)}
    if request.action == "cancel":
        if job.status not in ("queued", "running"):
            raise ValueError("This job is no longer queued or running.")
        return {"node_id": client.node.node_id, "job": client.cancel(job.job_id).model_dump(mode="json")}
    return _download(client, request, job)
