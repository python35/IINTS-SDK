"""Desktop actions over the existing registered compute-node client.

No SSH commands, credentials, patient files or registry edits are accepted from
the webview. Downloads stay quarantined until their advertised manifest matches.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from typing import Literal, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from iints.compute.client import ComputeClientError, resolve_compute_client
from iints.compute.contracts import (
    EdgeBenchmarkJobParams,
    ForecastingJobParams,
    RemoteExperimentSpec,
    ScientificCampaignJobParams,
    TemporalIntervalJobParams,
    load_node_registry,
    resolve_confined_path,
    validate_safe_identifier,
)
from iints.forecasting.research_campaigns import CampaignRoundName
from iints.sdk2.reproducibility import sha256_json

DesktopPreset = Literal[
    "synthetic_baselines",
    "synthetic_study",
    "ohio_study",
    "synthetic_interval_sweep",
    "ohio_interval_sweep",
    "synthetic_scientific_campaign",
    "ohio_scientific_campaign",
    "edge_benchmark",
]


def _derive_seed_tuple(base_seed: int, count: int) -> tuple[int, ...]:
    n = max(1, min(10, int(count)))
    modulus = 2**31 - 1
    return tuple(int((int(base_seed) + idx * 17) % modulus) for idx in range(n))


class DesktopComputeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["nodes", "probe", "refresh", "jobs", "job", "submit", "cancel", "download"]
    node_id: str | None = None
    job_id: str | None = None
    preset: DesktopPreset = "synthetic_baselines"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    seed_count: int = Field(default=1, ge=1, le=10)
    subjects: int = Field(default=6, ge=2, le=50)
    epochs: int = Field(default=5, ge=1, le=200)
    batch_size: int = Field(default=128, ge=8, le=1024)
    learning_rate: float = Field(default=1e-3, gt=1e-6, le=1e-1)
    horizon_minutes: int = Field(default=30, ge=5, le=180)
    history_minutes: int = Field(default=60, ge=15, le=360)
    sample_interval_minutes: int = Field(default=5, ge=1, le=30)
    horizons_minutes: tuple[int, ...] = (15, 30, 45, 60, 90)
    history_minutes_list: tuple[int, ...] = (60,)
    sample_intervals_minutes: tuple[int, ...] = (5,)
    conformal_level: Literal[80, 90, 95] = 90
    campaign_round: CampaignRoundName = "round6_quantile_cqr_and_hypo_alert"
    compile_tensorrt_fp16: bool = True
    dataset_key: str | None = None
    output_dir: str = Field(default="~/IINTS-Jetson-Results", max_length=2048)

    @field_validator("node_id", "job_id", "dataset_key")
    @classmethod
    def safe_id(cls, value: str | None) -> str | None:
        return validate_safe_identifier(value) if value is not None else None

    @field_validator("horizons_minutes")
    @classmethod
    def _validate_horizons(cls, v: Sequence[int]) -> tuple[int, ...]:
        tup = tuple(sorted({int(x) for x in v}))
        if not tup or len(tup) > 10 or any(x < 5 or x > 180 for x in tup):
            raise ValueError("horizons_minutes must contain 1..10 horizons between 5 and 180 minutes.")
        return tup

    @field_validator("history_minutes_list")
    @classmethod
    def _validate_histories(cls, v: Sequence[int]) -> tuple[int, ...]:
        tup = tuple(sorted({int(x) for x in v}))
        if not tup or len(tup) > 6 or any(x < 15 or x > 360 for x in tup):
            raise ValueError("history_minutes_list must contain 1..6 lookback windows between 15 and 360 minutes.")
        return tup

    @field_validator("sample_intervals_minutes")
    @classmethod
    def _validate_cadences(cls, v: Sequence[int]) -> tuple[int, ...]:
        tup = tuple(sorted({int(x) for x in v}))
        if not tup or len(tup) > 4 or any(x < 1 or x > 30 for x in tup):
            raise ValueError("sample_intervals_minutes must contain 1..4 sampling intervals between 1 and 30 minutes.")
        return tup


def experiment_for(request: DesktopComputeRequest) -> RemoteExperimentSpec:
    preset = request.preset
    is_ohio = preset in ("ohio_study", "ohio_interval_sweep", "ohio_scientific_campaign")
    if is_ohio and not request.dataset_key:
        raise ValueError("Choose a registered OhioT1DM dataset alias on the remote worker.")

    seeds = _derive_seed_tuple(request.seed, request.seed_count)
    alpha = round(1.0 - float(request.conformal_level) / 100.0, 2)
    common = dict(
        experiment_name=f"desktop_{preset}_{uuid.uuid4().hex[:8]}",
        seed=request.seed,
        timeout_seconds=7200 if ("interval_sweep" in preset or "scientific_campaign" in preset) else 3600,
        max_memory_mb=4800,
        tags={"source": "tauri", "preset": preset},
    )

    if preset in ("synthetic_scientific_campaign", "ohio_scientific_campaign"):
        return RemoteExperimentSpec(
            **common,
            job_type="scientific_campaign",
            scientific_campaign=ScientificCampaignJobParams(
                round_name=request.campaign_round,
                dataset="ohiot1dm" if is_ohio else "iints_virtual",
                remote_dataset_key=request.dataset_key if is_ohio else None,
                virtual_subjects=request.subjects,
                horizons_minutes=request.horizons_minutes,
                seeds=seeds,
                learning_rate=request.learning_rate,
                batch_size=request.batch_size,
                max_epochs=request.epochs,
            ),
        )

    if preset == "edge_benchmark":
        return RemoteExperimentSpec(
            **common,
            job_type="edge_benchmark",
            edge_benchmark=EdgeBenchmarkJobParams(
                virtual_subjects=request.subjects,
                seed=request.seed,
                max_epochs=request.epochs,
                compile_tensorrt_fp16=request.compile_tensorrt_fp16,
                warmup_runs=15,
                benchmark_runs=100,
            ),
        )

    if preset in ("synthetic_interval_sweep", "ohio_interval_sweep"):
        return RemoteExperimentSpec(
            **common,
            job_type="temporal_interval_study",
            temporal_intervals=TemporalIntervalJobParams(
                dataset="ohiot1dm" if is_ohio else "iints_virtual",
                remote_dataset_key=request.dataset_key if is_ohio else None,
                virtual_subjects=request.subjects,
                horizons_minutes=request.horizons_minutes,
                history_minutes_list=request.history_minutes_list,
                sample_intervals_minutes=tuple(float(c) for c in request.sample_intervals_minutes),
                seeds=seeds,
                conformal_alpha=alpha,
                learning_rate=request.learning_rate,
                batch_size=request.batch_size,
                max_epochs=request.epochs,
                export_edge=True,
                compile_tensorrt_fp16=request.compile_tensorrt_fp16,
            ),
        )

    return RemoteExperimentSpec(
        **common,
        job_type="forecasting_baselines" if preset == "synthetic_baselines" else "forecasting_study",
        forecasting=ForecastingJobParams(
            dataset="ohiot1dm" if is_ohio else "iints_virtual",
            remote_dataset_key=request.dataset_key if is_ohio else None,
            virtual_subjects=request.subjects,
            history_minutes=request.history_minutes,
            prediction_horizon_minutes=request.horizon_minutes,
            sample_interval_minutes=float(request.sample_interval_minutes),
            conformal_alpha=alpha,
            seeds=seeds,
            learning_rate=request.learning_rate,
            batch_size=request.batch_size,
            max_epochs=request.epochs,
            run_robustness=preset != "synthetic_baselines",
            export_edge=preset != "synthetic_baselines",
            compile_tensorrt_fp16=request.compile_tensorrt_fp16,
        ),
    )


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
        return {
            "job_id": job.job_id,
            "node_id": client.node.node_id,
            "download_dir": str(final),
            "study_dir": str(final / "artifacts"),
            "integrity": {"verified": True, "checked_files": len(entries), "manifest_sha256": expected},
        }
    finally:
        # Only remove our generated quarantine directory, never the chosen root.
        if staging.exists() and staging.parent.resolve() == root:
            shutil.rmtree(staging)


def handle_desktop_compute(payload: dict) -> dict:
    request = DesktopComputeRequest.model_validate(payload)
    if request.action == "nodes":
        registry = load_node_registry()
        nodes = [node for node in registry.nodes.values() if node.transport in ("ssh", "http")]
        default = (
            registry.default_node
            if any(node.node_id == registry.default_node for node in nodes)
            else (nodes[0].node_id if nodes else None)
        )
        return {
            "default_node": default,
            "nodes": [
                {"node_id": node.node_id, "transport": node.transport, "description": node.description}
                for node in nodes
            ],
        }
    client = resolve_compute_client(request.node_id)
    if request.action == "probe":
        return client.doctor()
    if request.action == "refresh":
        result = {
            "probe": client.doctor(),
            "jobs": [job.model_dump(mode="json") for job in client.list_jobs(limit=30)],
        }
        if request.job_id:
            try:
                result["selected"] = {
                    "job": client.status(request.job_id).model_dump(mode="json"),
                    "logs": client.logs(request.job_id, tail_bytes=65536),
                }
            except (ComputeClientError, KeyError) as exc:
                result["selected_error"] = str(exc)
        return result
    if request.action == "jobs":
        return {
            "node_id": client.node.node_id,
            "jobs": [job.model_dump(mode="json") for job in client.list_jobs(limit=30)],
        }
    if request.action == "submit":
        if client.node.transport == "local":
            raise ValueError(
                "Desktop remote jobs require a persistent SSH/HTTP worker; the in-process local CLI worker cannot outlive this request."
            )
        return {
            "node_id": client.node.node_id,
            "job": client.submit(experiment_for(request)).model_dump(mode="json"),
        }
    if not request.job_id:
        raise ValueError("Select a job first.")
    job = client.status(request.job_id)
    if request.action == "job":
        return {
            "node_id": client.node.node_id,
            "job": job.model_dump(mode="json"),
            "logs": client.logs(job.job_id, tail_bytes=65536),
        }
    if request.action == "cancel":
        if job.status not in ("queued", "running"):
            raise ValueError("This job is no longer queued or running.")
        return {"node_id": client.node.node_id, "job": client.cancel(job.job_id).model_dump(mode="json")}
    return _download(client, request, job)
