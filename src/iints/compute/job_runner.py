"""Isolated child-process job executor (`python -m iints.compute.job_runner`).

Runs outside the privileged HTTP/queue daemon process so memory leaks, CUDA
contexts, timeouts, or uncaught exceptions in an experiment never destabilize
the persistent research worker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from iints.compute.capabilities import probe_compute_capabilities
from iints.compute.contracts import (
    ArtifactEntry,
    ComputeSecurityError,
    RemoteExperimentSpec,
    WorkerSecurityPolicy,
    load_remote_experiment_yaml,
    utc_now_iso,
)
from iints.forecasting.models.base import WindowForecaster
from iints.forecasting import (
    ForecastingExperimentConfig,
    GRUGlucosePredictor,
    NeuralTrainingConfig,
    PersistencePredictor,
    RidgeCGMPredictor,
    TCNGlucosePredictor,
    TemporalIntervalConfig,
    WindowSpec,
    benchmark_edge_inference,
    build_partitioned_windows,
    convert_onnx_to_tensorrt,
    export_model_for_edge,
    load_ohiot1dm_dataset,
    load_virtual_benchmark_dataset,
    run_cgm_robustness_benchmark,
    run_phase2_baseline_benchmark,
    run_temporal_interval_study,
    train_and_compare_all_models,
)
from iints.research.designer import PlanNotApprovedError, ResearchPlan
from iints.research.reports import generate_verifiable_report_bundle
from iints.research.runner import execute_research_plan
from iints.research.statistics import analyze_research_results
from iints.sdk2.contracts import ExperimentSpec
from iints.sdk2.reproducibility import run_single_experiment, sha256_file, sha256_json


def _write_progress(job_dir: Path, pct: float, message: str) -> None:
    import time

    tmp = job_dir / ".progress.json.tmp"
    target = job_dir / "progress.json"
    payload = json.dumps(
        {
            "updated_utc": utc_now_iso(),
            "progress_pct": round(float(max(0.0, min(100.0, pct))), 1),
            "progress_message": str(message),
        }
    )
    for attempt in range(5):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(target)
            return
        except OSError:
            time.sleep(0.02 * (attempt + 1))
    try:
        target.write_text(payload, encoding="utf-8")
    except OSError:
        pass


def _inventory_artifacts(artifacts_dir: Path, job_dir: Path) -> tuple[List[ArtifactEntry], str]:
    entries: List[ArtifactEntry] = []
    for path in sorted(artifacts_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(job_dir).as_posix()
            entries.append(
                ArtifactEntry(
                    relative_path=rel,
                    size_bytes=int(path.stat().st_size),
                    sha256=sha256_file(path),
                )
            )
    for meta_name in ("spec_frozen.yaml", "environment.json", "result_summary.json"):
        mp = job_dir / meta_name
        if mp.is_file():
            entries.append(
                ArtifactEntry(
                    relative_path=meta_name,
                    size_bytes=int(mp.stat().st_size),
                    sha256=sha256_file(mp),
                )
            )
    entries.sort(key=lambda e: e.relative_path)
    manifest_payload = {
        "generated_utc": utc_now_iso(),
        "artifact_count": len(entries),
        "artifacts": [e.model_dump(mode="json") for e in entries],
    }
    manifest_sha = sha256_json(manifest_payload)
    manifest_payload["manifest_sha256"] = manifest_sha
    (job_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return entries, manifest_sha


def _json_clean(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    return value


def _resolve_dataset_params(
    dataset: str,
    remote_dataset_key: str | None,
    virtual_subjects: int,
    seed: int,
    policy: WorkerSecurityPolicy,
) -> tuple[pd.DataFrame, Any]:
    if dataset == "iints_virtual":
        return load_virtual_benchmark_dataset(n_subjects=virtual_subjects, seed=seed)
    if dataset == "ohiot1dm":
        alias = remote_dataset_key or "ohiot1dm"
        if alias not in policy.dataset_aliases:
            raise ComputeSecurityError(f"Dataset alias '{alias}' is not configured on this worker.")
        ds_dir = Path(policy.dataset_aliases[alias]).expanduser().resolve()
        if not ds_dir.exists():
            raise FileNotFoundError(f"Configured dataset alias '{alias}' path does not exist: {ds_dir}")
        return load_ohiot1dm_dataset(ds_dir)
    raise ComputeSecurityError(f"Dataset '{dataset}' is not permitted on this research worker.")


def _resolve_forecasting_dataset(
    spec: RemoteExperimentSpec,
    policy: WorkerSecurityPolicy,
) -> tuple[pd.DataFrame, Any]:
    fc = spec.forecasting
    assert fc is not None
    return _resolve_dataset_params(fc.dataset, fc.remote_dataset_key, fc.virtual_subjects, spec.seed, policy)


def _execute_forecasting_study(
    spec: RemoteExperimentSpec,
    policy: WorkerSecurityPolicy,
    job_dir: Path,
    artifacts_dir: Path,
    env_info: Dict[str, Any],
) -> Dict[str, Any]:
    fc = spec.forecasting
    assert fc is not None

    _write_progress(job_dir, 10.0, f"Loading & auditing dataset ({fc.dataset})")
    canonical, quality = _resolve_forecasting_dataset(spec, policy)
    wspec = WindowSpec.from_intervals(
        history_minutes=fc.history_minutes,
        prediction_horizon_minutes=fc.prediction_horizon_minutes,
        sample_interval_minutes=fc.sample_interval_minutes,
    )
    part = build_partitioned_windows(canonical, wspec)

    if spec.job_type == "forecasting_baselines":
        _write_progress(job_dir, 40.0, "Evaluating Persistence & SVD-Ridge baselines")
        data_arg = (
            policy.dataset_aliases[fc.remote_dataset_key or "ohiot1dm"]
            if fc.dataset == "ohiot1dm"
            else None
        )
        res = run_phase2_baseline_benchmark(
            dataset=fc.dataset,
            data_path=data_arg,
            output_dir=artifacts_dir,
            config=ForecastingExperimentConfig(
                dataset=fc.dataset,
                prediction_horizon_minutes=fc.prediction_horizon_minutes,
            ),
            virtual_subjects=fc.virtual_subjects,
            seed=spec.seed,
        )
        return {
            "job_type": spec.job_type,
            "dataset_id": quality.dataset_id,
            "is_synthetic": quality.is_synthetic,
            "split_counts": part.split_counts(),
            "summary": res["pooled_summary"].to_dict(orient="records"),
        }

    resolved_device = fc.device
    if resolved_device == "auto":
        resolved_device = "cuda" if env_info.get("pytorch", {}).get("cuda_available") else "cpu"

    _write_progress(
        job_dir,
        25.0,
        f"Training Persistence, SVD-Ridge, GRU & TCN (seeds={list(fc.seeds)}, device={resolved_device})",
    )
    train_cfg = NeuralTrainingConfig(
        seeds=fc.seeds,
        gru_hidden_size=fc.gru_hidden_size,
        tcn_channels=fc.tcn_channels,
        tcn_kernel_size=fc.tcn_kernel_size,
        learning_rate=fc.learning_rate,
        batch_size=fc.batch_size,
        max_epochs=fc.max_epochs,
        early_stopping_patience=fc.early_stopping_patience,
        backend=fc.backend,
        device=resolved_device,
    )
    tr_out = train_and_compare_all_models(part, quality, artifacts_dir, train_cfg=train_cfg)

    rob_summary: List[Dict[str, Any]] = []
    if fc.run_robustness:
        _write_progress(job_dir, 65.0, "Running Phase 4 CGM sensor-fault robustness benchmark")
        rob = run_cgm_robustness_benchmark(
            part.test,
            tr_out["models"],
            is_synthetic=quality.is_synthetic,
            dataset_id=quality.dataset_id,
            output_dir=artifacts_dir / "robustness",
        )
        rob_summary = rob["paired_degradation"].to_dict(orient="records")

    edge_rows: List[Dict[str, Any]] = []
    if fc.export_edge:
        _write_progress(job_dir, 82.0, "Exporting ONNX / TensorRT & benchmarking batch-size-1 inference")
        edge_dir = artifacts_dir / "edge_exports"
        trtexec_path = env_info.get("tensorrt", {}).get("trtexec_path")
        for mid, model in tr_out["models"].items():
            exp = export_model_for_edge(model, edge_dir, reference_windows=part.test.X[:64])
            trt_status = "not_requested"
            if fc.compile_tensorrt_fp16 and exp.get("onnx_path") is not None and trtexec_path:
                onnx_p = Path(exp["onnx_path"])
                plan_p = onnx_p.with_suffix(".fp16.plan")
                trt_res = convert_onnx_to_tensorrt(onnx_p, plan_p, precision="fp16")
                trt_status = "compiled_fp16" if trt_res.get("converted") else f"failed_rc_{trt_res.get('returncode')}"

            bench = benchmark_edge_inference(
                exp["edge_bundle_path"],
                sample_windows=part.test.X[: min(256, len(part.test.X))],
                n_warmup=fc.edge_warmup_runs,
                n_runs=fc.edge_benchmark_runs,
                output_json_path=edge_dir / f"{mid}_benchmark.json",
            )
            edge_rows.append(
                {
                    "model_id": mid,
                    "onnx_status": exp["onnx_status"],
                    "tensorrt_plan_status": trt_status,
                    "runtime": bench["runtime"],
                    "max_parity_diff_mgdl": exp["parity"]["max_abs_diff_mgdl"],
                    "parity_passed": exp["parity"]["passed"],
                    "median_latency_ms": bench["median_latency_ms"],
                    "p95_latency_ms": bench["p95_latency_ms"],
                    "p99_latency_ms": bench["p99_latency_ms"],
                    "throughput_preds_per_sec": bench["throughput_preds_per_sec"],
                    "peak_ram_mb": bench["peak_ram_mb"],
                    "energy_per_prediction_mj": bench["energy_per_prediction_mj"],
                    "mean_vdd_in_mw": bench["telemetry"].get("mean_vdd_in_mw"),
                    "max_gpu_temp_c": bench["telemetry"].get("max_gpu_temp_c"),
                }
            )
        pd.DataFrame(edge_rows).to_csv(edge_dir / "edge_benchmark_summary.csv", index=False)

    return {
        "job_type": spec.job_type,
        "dataset_id": quality.dataset_id,
        "is_synthetic": quality.is_synthetic,
        "device_used": resolved_device,
        "split_counts": part.split_counts(),
        "models_test_summary": tr_out["summary_table"].to_dict(orient="records"),
        "edge_benchmarks": edge_rows,
        "robustness_rows": len(rob_summary),
    }


def _execute_edge_benchmark(
    spec: RemoteExperimentSpec,
    job_dir: Path,
    artifacts_dir: Path,
    env_info: Dict[str, Any],
) -> Dict[str, Any]:
    eb = spec.edge_benchmark
    assert eb is not None
    _write_progress(job_dir, 15.0, "Generating synthetic calibration windows for edge benchmark")
    canonical, quality = load_virtual_benchmark_dataset(n_subjects=eb.virtual_subjects, seed=eb.seed)
    part = build_partitioned_windows(canonical, WindowSpec())
    tr_X, tr_y = part.train_fit.X, part.train_fit.y
    va_X = part.val.X if len(part.val) > 0 else None
    va_y = part.val.y if len(part.val) > 0 else None

    use_dev = "cuda" if env_info.get("pytorch", {}).get("cuda_available") else "cpu"
    trtexec_path = env_info.get("tensorrt", {}).get("trtexec_path")
    results: List[Dict[str, Any]] = []

    m: WindowForecaster
    for idx, arch in enumerate(eb.architectures):
        _write_progress(
            job_dir,
            25.0 + 65.0 * (idx / max(1, len(eb.architectures))),
            f"Fitting, exporting & benchmarking {arch} on {use_dev}",
        )
        if arch == "persistence":
            m = PersistencePredictor().fit(tr_X, tr_y, va_X, va_y)
        elif arch == "ridge":
            m = RidgeCGMPredictor().fit(tr_X, tr_y, va_X, va_y)
        elif arch == "gru":
            m = GRUGlucosePredictor(max_epochs=eb.max_epochs, seed=eb.seed, device=use_dev).fit(
                tr_X, tr_y, va_X, va_y
            )
        else:
            m = TCNGlucosePredictor(max_epochs=eb.max_epochs, seed=eb.seed, device=use_dev).fit(
                tr_X, tr_y, va_X, va_y
            )

        exp = export_model_for_edge(
            m,
            artifacts_dir,
            reference_windows=part.test.X[:64],
            parity_tolerance_mgdl=eb.parity_tolerance_mgdl,
        )
        trt_status = "not_applicable"
        if eb.compile_tensorrt_fp16 and exp.get("onnx_path") is not None and trtexec_path:
            onnx_p = Path(exp["onnx_path"])
            trt_res = convert_onnx_to_tensorrt(onnx_p, onnx_p.with_suffix(".fp16.plan"), precision="fp16")
            trt_status = "compiled_fp16" if trt_res.get("converted") else f"failed_rc_{trt_res.get('returncode')}"

        bench = benchmark_edge_inference(
            exp["edge_bundle_path"],
            sample_windows=part.test.X[: min(256, len(part.test.X))],
            n_warmup=eb.warmup_runs,
            n_runs=eb.benchmark_runs,
            output_json_path=artifacts_dir / f"{m.model_id}_benchmark.json",
        )
        results.append(
            {
                "model_id": m.model_id,
                "architecture": arch,
                "onnx_status": exp["onnx_status"],
                "tensorrt_plan_status": trt_status,
                "runtime": bench["runtime"],
                "max_parity_diff_mgdl": exp["parity"]["max_abs_diff_mgdl"],
                "parity_passed": exp["parity"]["passed"],
                "median_latency_ms": bench["median_latency_ms"],
                "p95_latency_ms": bench["p95_latency_ms"],
                "p99_latency_ms": bench["p99_latency_ms"],
                "throughput_preds_per_sec": bench["throughput_preds_per_sec"],
                "peak_ram_mb": bench["peak_ram_mb"],
                "energy_per_prediction_mj": bench["energy_per_prediction_mj"],
                "mean_vdd_in_mw": bench["telemetry"].get("mean_vdd_in_mw"),
                "max_gpu_temp_c": bench["telemetry"].get("max_gpu_temp_c"),
            }
        )

    pd.DataFrame(results).to_csv(artifacts_dir / "edge_benchmark_summary.csv", index=False)
    return {
        "job_type": "edge_benchmark",
        "dataset_id": quality.dataset_id,
        "is_synthetic": True,
        "device_used": use_dev,
        "benchmarks": results,
    }


def _execute_temporal_interval_study(
    spec: RemoteExperimentSpec,
    policy: WorkerSecurityPolicy,
    job_dir: Path,
    artifacts_dir: Path,
    env_info: Dict[str, Any],
) -> Dict[str, Any]:
    ti = spec.temporal_intervals
    assert ti is not None
    _write_progress(job_dir, 8.0, f"Loading dataset ({ti.dataset}) for temporal interval sweep")
    canonical, quality = _resolve_dataset_params(
        ti.dataset, ti.remote_dataset_key, ti.virtual_subjects, spec.seed, policy
    )
    resolved_device = ti.device
    if resolved_device == "auto":
        resolved_device = "cuda" if env_info.get("pytorch", {}).get("cuda_available") else "cpu"

    cfg = TemporalIntervalConfig(
        horizons_minutes=ti.horizons_minutes,
        history_minutes_list=ti.history_minutes_list,
        sample_intervals_minutes=ti.sample_intervals_minutes,
        architectures=ti.architectures,
        seeds=ti.seeds,
        conformal_alpha=ti.conformal_alpha,
        gru_hidden_size=ti.gru_hidden_size,
        tcn_channels=ti.tcn_channels,
        tcn_kernel_size=ti.tcn_kernel_size,
        learning_rate=ti.learning_rate,
        batch_size=ti.batch_size,
        max_epochs=ti.max_epochs,
        early_stopping_patience=ti.early_stopping_patience,
        backend=ti.backend,
        device=resolved_device,
        export_edge=ti.export_edge,
        compile_tensorrt_fp16=ti.compile_tensorrt_fp16,
        trtexec_available=bool(env_info.get("tensorrt", {}).get("trtexec_path")),
        edge_warmup_runs=ti.edge_warmup_runs,
        edge_benchmark_runs=ti.edge_benchmark_runs,
    )
    out = run_temporal_interval_study(
        canonical,
        quality,
        artifacts_dir,
        cfg=cfg,
        progress_callback=lambda pct, msg: _write_progress(job_dir, pct, msg),
    )
    return {
        "job_type": "temporal_interval_study",
        "dataset_id": quality.dataset_id,
        "is_synthetic": quality.is_synthetic,
        "device_used": resolved_device,
        "common_origin_matched": True,
        "calibration_split": "disjoint_embargoed_val_cal",
        "horizons_minutes": list(ti.horizons_minutes),
        "history_minutes_list": list(ti.history_minutes_list),
        "sample_intervals_minutes": list(ti.sample_intervals_minutes),
        "conformal_level_pct": round(100.0 * (1.0 - ti.conformal_alpha), 1),
        "interval_grid_summary": out["grid_summary"].to_dict(orient="records"),
        "interval_paired_tests": out["interval_paired_tests"].to_dict(orient="records"),
        "horizon_paired_tests": out["paired_tests"].to_dict(orient="records"),
        "architecture_costs": out["architecture_costs"].to_dict(orient="records"),
        "edge_benchmarks": out["edge_benchmarks"].to_dict(orient="records"),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IINTS isolated remote job runner.")
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--expected-spec-sha256", required=True, type=str)
    parser.add_argument("--policy-file", required=True, type=Path)
    parser.add_argument("--node-id", required=True, type=str)
    args = parser.parse_args(argv)

    job_dir = args.job_dir.resolve()
    artifacts_dir = job_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    try:
        spec_file = job_dir / "spec_frozen.yaml"
        spec, canonical_yaml = load_remote_experiment_yaml(spec_file)
        actual_sha = sha256_json(spec.model_dump(mode="json"))
        if actual_sha != args.expected_spec_sha256:
            raise ComputeSecurityError(
                f"Immutable spec integrity check failed: expected {args.expected_spec_sha256}, got {actual_sha}."
            )
        # Re-freeze canonical YAML on disk
        spec_file.write_text(canonical_yaml, encoding="utf-8")

        policy = WorkerSecurityPolicy.model_validate(
            json.loads(args.policy_file.read_text(encoding="utf-8"))
        )
        policy.validate_submission(spec)

        _write_progress(job_dir, 5.0, "Probing hardware, CUDA, TensorRT & JetPack environment")
        env_info = probe_compute_capabilities(job_dir, node_id=args.node_id)
        (job_dir / "environment.json").write_text(
            json.dumps(env_info, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        if spec.requires_gpu and not (
            env_info.get("pytorch", {}).get("cuda_available")
            or env_info.get("onnxruntime", {}).get("cuda_ep_available")
            or env_info.get("onnxruntime", {}).get("tensorrt_ep_available")
        ):
            raise RuntimeError(
                "Experiment set requires_gpu=True, but neither PyTorch CUDA nor ONNX Runtime GPU is available."
            )

        if spec.job_type in ("forecasting_study", "forecasting_baselines"):
            summary = _execute_forecasting_study(spec, policy, job_dir, artifacts_dir, env_info)
        elif spec.job_type == "temporal_interval_study":
            summary = _execute_temporal_interval_study(spec, policy, job_dir, artifacts_dir, env_info)
        elif spec.job_type == "scientific_campaign":
            from iints.forecasting.research_campaigns import run_scientific_campaign_round

            sc = spec.scientific_campaign
            assert sc is not None
            resolved_dev = sc.device
            if resolved_dev == "auto":
                resolved_dev = "cuda" if env_info.get("pytorch", {}).get("cuda_available") else "cpu"
            ds_root: Optional[Path] = None
            if sc.dataset == "ohiot1dm":
                alias = sc.remote_dataset_key or "ohiot1dm"
                if alias not in policy.dataset_aliases:
                    raise ComputeSecurityError(f"Unknown dataset alias '{alias}'.")
                ds_root = Path(policy.dataset_aliases[alias]).expanduser().resolve()
            summary = run_scientific_campaign_round(
                sc.round_name,
                artifacts_dir,
                dataset="ohiot1dm" if sc.dataset == "ohiot1dm" else "iints_virtual",
                data_root=ds_root,
                horizons_minutes=sc.horizons_minutes,
                seeds=sc.seeds,
                max_epochs=sc.max_epochs,
                batch_size=sc.batch_size,
                learning_rate=sc.learning_rate,
                device=resolved_dev,
                virtual_subjects=sc.virtual_subjects,
                seed=spec.seed,
                progress_callback=lambda pct, msg: _write_progress(job_dir, pct, msg),
            )
        elif spec.job_type == "edge_benchmark":
            summary = _execute_edge_benchmark(spec, job_dir, artifacts_dir, env_info)
        elif spec.job_type == "sdk2_experiment":
            assert spec.sdk2 is not None
            _write_progress(job_dir, 30.0, "Running single SDK 2.0 virtual-patient experiment")
            exp_spec = ExperimentSpec.model_validate(spec.sdk2.experiment_spec)
            res = run_single_experiment(exp_spec, output_dir=artifacts_dir)
            summary = {
                "job_type": "sdk2_experiment",
                "experiment_id": exp_spec.id,
                "metrics": res["metrics"].to_dict(orient="records"),
            }
        elif spec.job_type == "research_plan":
            assert spec.research_plan is not None
            _write_progress(job_dir, 25.0, "Validating & executing pre-approved ResearchPlan")
            plan = ResearchPlan.model_validate(spec.research_plan.research_plan)
            if plan.status != "approved" or not plan.plan_lock_sha256:
                raise PlanNotApprovedError("Remote worker refuses unapproved ResearchPlan.")
            run_out = execute_research_plan(
                plan,
                artifacts_dir,
                max_workers=spec.research_plan.max_workers,
                resume=True,
            )
            analysis = analyze_research_results(run_out["cell_metrics"], plan)
            generate_verifiable_report_bundle(run_out, analysis)
            summary = {
                "job_type": "research_plan",
                "plan_id": plan.plan_id,
                "completed_cells": len(run_out["cell_metrics"]),
                "paired_vs_control": analysis["paired_vs_control"].to_dict(orient="records"),
            }
        else:
            raise ComputeSecurityError(f"Unsupported job_type '{spec.job_type}'.")

        _write_progress(job_dir, 96.0, "Computing SHA-256 artifact manifest")
        cleaned_summary = _json_clean(summary)
        (job_dir / "result_summary.json").write_text(
            json.dumps(cleaned_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        _inventory_artifacts(artifacts_dir, job_dir)
        _write_progress(job_dir, 100.0, "Completed successfully")
        print(f"[IINTS-JOB-OK] {spec.experiment_name} ({spec.job_type}) finished cleanly.")
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        err_payload = {"error": f"{type(exc).__name__}: {exc}", "failed_utc": utc_now_iso()}
        (job_dir / "error.json").write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
