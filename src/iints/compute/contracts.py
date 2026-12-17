"""Strict schemas, security guards, and node registry contracts for `iints.compute`.

Enforces:
- Schema-validated remote research jobs (`extra="forbid"`).
- Explicit job-type allowlist (no arbitrary shell or Python code execution).
- Safe YAML parsing (`yaml.safe_load`) with size limits.
- Dataset safety gates (blocks personal/CareLink exports on remote servers unless
  explicitly unlocked by server policy; enforces `clinical_use=False`).
- Path-traversal protection for job IDs, node IDs, and artifact relative paths.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from iints.forecasting.schemas import FORECASTING_DISCLAIMER

__all__ = [
    "COMPUTE_DISCLAIMER",
    "JobStatus",
    "PermittedJobType",
    "TransportMode",
    "ComputeSecurityError",
    "ForecastingJobParams",
    "TemporalIntervalJobParams",
    "EdgeBenchmarkJobParams",
    "ScientificCampaignJobParams",
    "Sdk2JobParams",
    "ResearchPlanJobParams",
    "RemoteExperimentSpec",
    "ComputeNodeRecord",
    "ComputeNodeRegistryFile",
    "ArtifactEntry",
    "JobRecord",
    "WorkerSecurityPolicy",
    "utc_now_iso",
    "validate_safe_identifier",
    "resolve_confined_path",
    "load_remote_experiment_yaml",
    "dump_remote_experiment_yaml",
    "default_nodes_config_path",
    "load_node_registry",
    "save_node_registry",
]

COMPUTE_DISCLAIMER = (
    f"{FORECASTING_DISCLAIMER} Remote compute worker executes pre-clinical "
    "in-silico research jobs only and is never connected to insulin dosing hardware."
)

JobStatus = Literal[
    "queued",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "interrupted",
]

PermittedJobType = Literal[
    "forecasting_study",
    "forecasting_baselines",
    "temporal_interval_study",
    "scientific_campaign",
    "edge_benchmark",
    "sdk2_experiment",
    "research_plan",
]

TransportMode = Literal["ssh", "http", "local"]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_MAX_YAML_BYTES = 256 * 1024  # 256 KiB cap against YAML memory bombs


class ComputeSecurityError(ValueError):
    """Raised when a job, path, plugin, or dataset violates worker security policy."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    cleaned = str(value).strip()
    if not _SAFE_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ComputeSecurityError(
            f"Unsafe {field_name} '{value}': must match {_SAFE_ID_RE.pattern} without '..'."
        )
    return cleaned


def resolve_confined_path(base_dir: Path, relative_path: str | Path) -> Path:
    """Resolve `relative_path` strictly inside `base_dir`, rejecting traversal & symlinks outside root."""
    rel_str = str(relative_path).replace("\\", "/").strip()
    if not rel_str or rel_str.startswith("/") or ":" in rel_str:
        raise ComputeSecurityError(f"Artifact path must be a non-empty relative path, got '{relative_path}'.")
    parts = [p for p in rel_str.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ComputeSecurityError(f"Path traversal segment rejected in '{relative_path}'.")
    root = base_dir.resolve()
    candidate = (root / Path(*parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ComputeSecurityError(
            f"Resolved path '{candidate}' escapes confined root '{root}'."
        ) from exc
    return candidate


class ForecastingJobParams(BaseModel):
    """Parameters for `forecasting_study` and `forecasting_baselines` jobs."""

    model_config = ConfigDict(extra="forbid")

    dataset: Literal["iints_virtual", "ohiot1dm", "carelink"] = "iints_virtual"
    remote_dataset_key: Optional[str] = Field(
        default=None,
        description="Named server-registered dataset alias (e.g. 'ohiot1dm_official'), avoiding raw host paths.",
    )
    virtual_subjects: int = Field(default=12, ge=2, le=200)
    history_minutes: int = Field(default=60, ge=15, le=360)
    prediction_horizon_minutes: int = Field(default=30, ge=5, le=180)
    sample_interval_minutes: float = Field(default=5.0, gt=0.5, le=30.0)
    conformal_alpha: float = Field(default=0.10, gt=0.01, lt=0.50)
    seeds: Tuple[int, ...] = (11, 23, 42)
    gru_hidden_size: int = Field(default=32, ge=4, le=256)
    tcn_channels: int = Field(default=16, ge=4, le=256)
    tcn_kernel_size: int = Field(default=3, ge=2, le=7)
    learning_rate: float = Field(default=1e-3, gt=1e-6, le=1e-1)
    batch_size: int = Field(default=64, ge=8, le=1024)
    max_epochs: int = Field(default=35, ge=1, le=300)
    early_stopping_patience: int = Field(default=8, ge=2, le=50)
    backend: Literal["auto", "torch", "numpy"] = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    run_robustness: bool = True
    export_edge: bool = True
    compile_tensorrt_fp16: bool = True
    edge_warmup_runs: int = Field(default=30, ge=1, le=500)
    edge_benchmark_runs: int = Field(default=200, ge=10, le=5000)

    @field_validator("seeds")
    @classmethod
    def _validate_seeds(cls, v: Sequence[int]) -> Tuple[int, ...]:
        tup = tuple(int(s) for s in v)
        if not tup or len(tup) > 20:
            raise ValueError("seeds must contain between 1 and 20 integer seeds.")
        if any(s < 0 or s > 2**31 - 1 for s in tup):
            raise ValueError("All seeds must lie in [0, 2^31 - 1].")
        return tup

    @field_validator("remote_dataset_key")
    @classmethod
    def _validate_ds_key(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return validate_safe_identifier(v, "remote_dataset_key")


class TemporalIntervalJobParams(BaseModel):
    """Factorial multi-horizon, lookback-window & sampling-cadence research specification."""

    model_config = ConfigDict(extra="forbid")

    dataset: Literal["iints_virtual", "ohiot1dm", "carelink"] = "iints_virtual"
    remote_dataset_key: Optional[str] = None
    virtual_subjects: int = Field(default=8, ge=2, le=200)
    horizons_minutes: Tuple[int, ...] = (15, 30, 45, 60, 90)
    history_minutes_list: Tuple[int, ...] = (60,)
    sample_intervals_minutes: Tuple[float, ...] = (5.0,)
    architectures: Tuple[Literal["persistence", "ridge", "gru", "tcn"], ...] = (
        "persistence",
        "ridge",
        "gru",
        "tcn",
    )
    seeds: Tuple[int, ...] = (11, 23, 42)
    conformal_alpha: float = Field(default=0.10, gt=0.01, lt=0.50)
    gru_hidden_size: int = Field(default=32, ge=4, le=256)
    tcn_channels: int = Field(default=16, ge=4, le=256)
    tcn_kernel_size: int = Field(default=3, ge=2, le=7)
    learning_rate: float = Field(default=1e-3, gt=1e-6, le=1e-1)
    batch_size: int = Field(default=64, ge=8, le=1024)
    max_epochs: int = Field(default=30, ge=1, le=300)
    early_stopping_patience: int = Field(default=7, ge=2, le=50)
    backend: Literal["auto", "torch", "numpy"] = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    export_edge: bool = True
    compile_tensorrt_fp16: bool = True
    edge_warmup_runs: int = Field(default=20, ge=1, le=500)
    edge_benchmark_runs: int = Field(default=150, ge=10, le=5000)

    @field_validator("horizons_minutes")
    @classmethod
    def _check_horizons(cls, v: Sequence[int]) -> Tuple[int, ...]:
        tup = tuple(sorted({int(x) for x in v}))
        if not tup or len(tup) > 10:
            raise ValueError("horizons_minutes must contain between 1 and 10 unique horizons.")
        if any(x < 5 or x > 180 for x in tup):
            raise ValueError("Each horizon in horizons_minutes must lie in [5, 180] minutes.")
        return tup

    @field_validator("history_minutes_list")
    @classmethod
    def _check_histories(cls, v: Sequence[int]) -> Tuple[int, ...]:
        tup = tuple(sorted({int(x) for x in v}))
        if not tup or len(tup) > 6:
            raise ValueError("history_minutes_list must contain between 1 and 6 unique lookback lengths.")
        if any(x < 15 or x > 360 for x in tup):
            raise ValueError("Each lookback in history_minutes_list must lie in [15, 360] minutes.")
        return tup

    @field_validator("sample_intervals_minutes")
    @classmethod
    def _check_cadences(cls, v: Sequence[float]) -> Tuple[float, ...]:
        tup = tuple(sorted({float(x) for x in v}))
        if not tup or len(tup) > 4:
            raise ValueError("sample_intervals_minutes must contain between 1 and 4 unique cadences.")
        if any(x < 1.0 or x > 30.0 for x in tup):
            raise ValueError("Each cadence in sample_intervals_minutes must lie in [1.0, 30.0] minutes.")
        return tup

    @field_validator("seeds")
    @classmethod
    def _check_seeds(cls, v: Sequence[int]) -> Tuple[int, ...]:
        tup = tuple(int(s) for s in v)
        if not tup or len(tup) > 20 or any(s < 0 or s > 2**31 - 1 for s in tup):
            raise ValueError("seeds must contain 1..20 valid non-negative 31-bit integers.")
        return tup

    @field_validator("remote_dataset_key")
    @classmethod
    def _check_ds_key(cls, v: Optional[str]) -> Optional[str]:
        return validate_safe_identifier(v, "remote_dataset_key") if v is not None else None


class EdgeBenchmarkJobParams(BaseModel):
    """Parameters for standalone GPU/TensorRT/ONNX `edge_benchmark` jobs."""

    model_config = ConfigDict(extra="forbid")

    architectures: Tuple[Literal["persistence", "ridge", "gru", "tcn"], ...] = (
        "persistence",
        "ridge",
        "gru",
        "tcn",
    )
    virtual_subjects: int = Field(default=6, ge=2, le=50)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    max_epochs: int = Field(default=15, ge=1, le=150)
    compile_tensorrt_fp16: bool = True
    warmup_runs: int = Field(default=50, ge=5, le=500)
    benchmark_runs: int = Field(default=300, ge=20, le=5000)
    parity_tolerance_mgdl: float = Field(default=0.05, gt=1e-5, le=2.0)


class ScientificCampaignJobParams(BaseModel):
    """Schema-validated multi-round OhioT1DM scientific campaign parameters."""

    model_config = ConfigDict(extra="forbid")

    round_name: Literal[
        "round1_conformal_calibration",
        "round2_risk_loss_and_atcn",
        "round3_multivariate_pkpd_ablation",
        "round4_patient_personalization",
        "round5_real_fault_robustness_and_trt_fp16",
        "round6_quantile_cqr_and_hypo_alert",
        "round7_mini_neural_pareto_distillation",
        "round8_fault_hardened_int8_mcu",
        "round9_dual_head_physics_gate_and_episode_replay",
    ] = "round1_conformal_calibration"
    dataset: Literal["iints_virtual", "ohiot1dm", "carelink"] = "ohiot1dm"
    remote_dataset_key: Optional[str] = "ohiot1dm"
    virtual_subjects: int = Field(default=6, ge=2, le=50)
    horizons_minutes: Tuple[int, ...] = (15, 30, 60, 90)
    seeds: Tuple[int, ...] = (42, 59, 76)
    max_epochs: int = Field(default=20, ge=1, le=200)
    batch_size: int = Field(default=1024, ge=8, le=2048)
    learning_rate: float = Field(default=0.002, gt=1e-6, le=1e-1)
    device: Literal["auto", "cuda", "cpu"] = "auto"

    @field_validator("remote_dataset_key")
    @classmethod
    def _check_key(cls, v: Optional[str]) -> Optional[str]:
        return validate_safe_identifier(v, "remote_dataset_key") if v is not None else None


class Sdk2JobParams(BaseModel):
    """Embedded `iints.sdk2.ExperimentSpec` payload for remote simulation."""

    model_config = ConfigDict(extra="forbid")

    experiment_spec: Dict[str, Any]


class ResearchPlanJobParams(BaseModel):
    """Embedded pre-approved `iints.research.ResearchPlan` payload."""

    model_config = ConfigDict(extra="forbid")

    research_plan: Dict[str, Any]
    max_workers: int = Field(default=2, ge=1, le=8)


class RemoteExperimentSpec(BaseModel):
    """Top-level declarative YAML/JSON contract submitted to a compute node."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["iints.remote_experiment.v1"] = "iints.remote_experiment.v1"
    experiment_name: str = Field(default="jetson_forecasting_study", min_length=2, max_length=96)
    job_type: PermittedJobType = "forecasting_study"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    timeout_seconds: int = Field(default=1800, ge=10, le=86400)
    max_memory_mb: int = Field(default=4096, ge=256, le=32768)
    requires_gpu: bool = False
    clinical_use: Literal[False] = False
    plugin_modules: Tuple[str, ...] = ()
    tags: Dict[str, str] = Field(default_factory=dict)

    forecasting: Optional[ForecastingJobParams] = None
    temporal_intervals: Optional[TemporalIntervalJobParams] = None
    scientific_campaign: Optional[ScientificCampaignJobParams] = None
    edge_benchmark: Optional[EdgeBenchmarkJobParams] = None
    sdk2: Optional[Sdk2JobParams] = None
    research_plan: Optional[ResearchPlanJobParams] = None

    @field_validator("experiment_name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return validate_safe_identifier(v, "experiment_name")

    @model_validator(mode="after")
    def _check_job_payload(self) -> "RemoteExperimentSpec":
        if self.job_type in ("forecasting_study", "forecasting_baselines"):
            if self.forecasting is None:
                object.__setattr__(self, "forecasting", ForecastingJobParams())
        elif self.job_type == "temporal_interval_study":
            if self.temporal_intervals is None:
                object.__setattr__(self, "temporal_intervals", TemporalIntervalJobParams())
        elif self.job_type == "scientific_campaign":
            if self.scientific_campaign is None:
                object.__setattr__(self, "scientific_campaign", ScientificCampaignJobParams())
        elif self.job_type == "edge_benchmark":
            if self.edge_benchmark is None:
                object.__setattr__(self, "edge_benchmark", EdgeBenchmarkJobParams())
        elif self.job_type == "sdk2_experiment":
            if self.sdk2 is None:
                raise ValueError("job_type='sdk2_experiment' requires the 'sdk2' section.")
        elif self.job_type == "research_plan":
            if self.research_plan is None:
                raise ValueError("job_type='research_plan' requires the 'research_plan' section.")
        return self


class WorkerSecurityPolicy(BaseModel):
    """Server-side enforcement rules configured on the Jetson worker."""

    model_config = ConfigDict(extra="forbid")

    allow_personal_exploratory_data: bool = False
    allow_user_plugins: bool = False
    allowed_plugin_modules: Tuple[str, ...] = ()
    min_free_disk_gb: float = Field(default=2.0, ge=0.1, le=500.0)
    max_job_timeout_seconds: int = Field(default=14400, ge=30, le=172800)
    max_job_memory_mb: int = Field(default=5600, ge=256, le=65536)
    max_log_bytes_per_stream: int = Field(default=10 * 1024 * 1024, ge=65536)
    max_retained_jobs: int = Field(default=200, ge=5, le=10000)
    dataset_aliases: Dict[str, str] = Field(default_factory=dict)

    def validate_submission(self, spec: RemoteExperimentSpec) -> None:
        if spec.plugin_modules:
            if not self.allow_user_plugins:
                raise ComputeSecurityError(
                    "User-supplied research plugins are disabled by worker security policy "
                    "(allow_user_plugins=False). Untrusted executable code is rejected."
                )
            disallowed = [m for m in spec.plugin_modules if m not in self.allowed_plugin_modules]
            if disallowed:
                raise ComputeSecurityError(
                    f"Plugin module(s) {disallowed} are not in worker allowlist."
                )

        if spec.timeout_seconds > self.max_job_timeout_seconds:
            raise ComputeSecurityError(
                f"Requested timeout_seconds={spec.timeout_seconds} exceeds worker policy ceiling "
                f"({self.max_job_timeout_seconds}s)."
            )
        if spec.max_memory_mb > self.max_job_memory_mb:
            raise ComputeSecurityError(
                f"Requested max_memory_mb={spec.max_memory_mb} exceeds worker policy ceiling "
                f"({self.max_job_memory_mb} MiB)."
            )

        for ds_cfg in (spec.forecasting, spec.temporal_intervals, spec.scientific_campaign):
            if ds_cfg is not None:
                if ds_cfg.dataset == "carelink" and not self.allow_personal_exploratory_data:
                    raise ComputeSecurityError(
                        "Personal CareLink datasets are blocked on this research worker "
                        "(allow_personal_exploratory_data=False)."
                    )
                if ds_cfg.dataset == "ohiot1dm":
                    key = ds_cfg.remote_dataset_key or "ohiot1dm"
                    if key not in self.dataset_aliases:
                        raise ComputeSecurityError(
                            f"Dataset alias '{key}' is not registered on this worker. "
                            f"Available aliases: {sorted(self.dataset_aliases.keys())}."
                        )


class ArtifactEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relative_path: str
    size_bytes: int
    sha256: str


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    experiment_name: str
    job_type: PermittedJobType
    status: JobStatus
    node_id: str
    spec_sha256: str
    submitted_utc: str
    started_utc: Optional[str] = None
    finished_utc: Optional[str] = None
    progress_pct: float = 0.0
    progress_message: str = "Queued"
    pid: Optional[int] = None
    exit_code: Optional[int] = None
    error_summary: Optional[str] = None
    recovery_notes: Optional[str] = None
    metrics_summary: Dict[str, Any] = Field(default_factory=dict)
    environment_summary: Dict[str, Any] = Field(default_factory=dict)
    artifact_count: int = 0
    artifact_manifest_sha256: Optional[str] = None
    clinical_use: Literal[False] = False
    disclaimer: str = COMPUTE_DISCLAIMER


class ComputeNodeRecord(BaseModel):
    """Client-side connection descriptor for a local or remote IINTS compute node."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    transport: TransportMode = "ssh"
    ssh_target: Optional[str] = Field(
        default=None,
        description="SSH user@host or SSH config alias (e.g. 'rune@100.96.212.49' or 'jetson-orin-01').",
    )
    ssh_port: int = Field(default=22, ge=1, le=65535)
    remote_python: str = "~/.venv-jetson/bin/python"
    remote_worker_url: str = "http://127.0.0.1:8775"
    remote_token_path: str = "~/.config/iints/worker.token"
    http_url: Optional[str] = None
    token_env_var: str = "IINTS_WORKER_TOKEN"
    local_workspace: Optional[str] = None
    description: str = "NVIDIA Jetson Orin Nano AI Research Worker"

    @field_validator("node_id")
    @classmethod
    def _check_node_id(cls, v: str) -> str:
        return validate_safe_identifier(v, "node_id")


class ComputeNodeRegistryFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_node: Optional[str] = None
    nodes: Dict[str, ComputeNodeRecord] = Field(default_factory=dict)


def load_remote_experiment_yaml(path_or_yaml: str | Path) -> Tuple[RemoteExperimentSpec, str]:
    """Load and validate a `RemoteExperimentSpec` from a YAML file or raw YAML string.

    Returns ``(validated_spec, canonical_yaml_text)``. Uses ``yaml.safe_load`` exclusively.
    """
    if isinstance(path_or_yaml, Path) or (
        isinstance(path_or_yaml, str) and "\n" not in path_or_yaml and Path(path_or_yaml).is_file()
    ):
        raw_bytes = Path(path_or_yaml).read_bytes()
        if len(raw_bytes) > _MAX_YAML_BYTES:
            raise ComputeSecurityError(
                f"Experiment YAML exceeds {_MAX_YAML_BYTES} byte safety limit ({len(raw_bytes)} bytes)."
            )
        raw_text = raw_bytes.decode("utf-8")
    else:
        raw_text = str(path_or_yaml)
        if len(raw_text.encode("utf-8")) > _MAX_YAML_BYTES:
            raise ComputeSecurityError(f"Experiment YAML exceeds {_MAX_YAML_BYTES} byte safety limit.")

    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Remote experiment YAML must deserialize to a mapping.")
    spec = RemoteExperimentSpec.model_validate(parsed)
    canonical_yaml = dump_remote_experiment_yaml(spec)
    return spec, canonical_yaml


def dump_remote_experiment_yaml(spec: RemoteExperimentSpec) -> str:
    payload = spec.model_dump(mode="json", exclude_none=True)
    return yaml.safe_dump(payload, sort_keys=True, allow_unicode=True)


def default_nodes_config_path() -> Path:
    override = os.environ.get("IINTS_COMPUTE_NODES_FILE")
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".iints" / "compute_nodes.yaml").resolve()


def load_node_registry(path: Optional[Path] = None) -> ComputeNodeRegistryFile:
    cfg_path = path or default_nodes_config_path()
    if not cfg_path.is_file():
        return ComputeNodeRegistryFile(
            default_node="local",
            nodes={
                "local": ComputeNodeRecord(
                    node_id="local",
                    transport="local",
                    local_workspace=str((Path.home() / ".iints" / "local_worker").resolve()),
                    description="Local host worker (in-process/subprocess fallback)",
                )
            },
        )
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return ComputeNodeRegistryFile.model_validate(raw)


def save_node_registry(reg: ComputeNodeRegistryFile, path: Optional[Path] = None) -> Path:
    cfg_path = path or default_nodes_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(reg.model_dump(mode="json", exclude_none=True), sort_keys=True),
        encoding="utf-8",
    )
    return cfg_path
