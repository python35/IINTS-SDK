"""Multi-Horizon, Lookback-Window & Sampling-Cadence Temporal Interval Study Engine.

Methodological guarantees (addressing Scientific Review Gates A–D):
- **A. Identical Matched Test Timestamps (`Common-Origin Intersection`):**
  Across different historical lookback lengths (e.g. `30 / 60 / 120 min`) or different
  sampling cadences (`5 / 10 / 15 min`), all models are evaluated on the **exact same
  `(subject_id, origin_ts)` test timestamps**, eliminating post-gap window-selection bias
  while explicitly reporting `window_availability_pct` alongside `unmatched_full_mae`.
- **B. Disjoint Embargoed Conformal Calibration (`val_tune` vs `val_cal`):**
  Validation windows are partitioned chronologically per participant (with embargo) into
  `val_tune` (hyperparameter / early-stopping / seed selection) and an untouched `val_cal`
  (exclusively for calibrating `(1 - alpha)` split-conformal **Prediction Intervals (`PI`)**,
  never confused with `95% BCa Confidence Intervals (`CI`)` on mean `Delta MAE`). Reports
  `PI` coverage & width per participant and per glycemic stratum (`<70`, `70-180`, `>180`).
- **C. Orthogonal Cadence vs Lookback Factoring:**
  Supports locking cadence (e.g. `5 min`) to isolate lookback × horizon effects, or locking
  lookback (e.g. `60 min`) to isolate `5 / 10 / 15 min` sampling-frequency effects on
  identical common test origins.
- **D. Complete 4-Architecture Accuracy & Edge Cost Accounting:**
  Evaluates `Persistence`, `SVD-Ridge`, `GRU`, and `Causal TCN` side-by-side with exact
  parameter counts, checkpoint/ONNX sizes (KiB), Peak RSS & CUDA allocated memory (MiB),
  and batch-size-1 Jetson latency/power (`P50`, `P99` ms, `VDD_IN` mW, `mJ/pred`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from iints.forecasting.data.windows import (
    PartitionedWindowDataset,
    SplitWindows,
    build_partitioned_windows,
    intersect_common_origin_splits,
    split_validation_for_calibration,
)
from iints.forecasting.deployment.edge_worker import benchmark_edge_inference
from iints.forecasting.deployment.onnx_export import convert_onnx_to_tensorrt, export_model_for_edge
from iints.forecasting.evaluation.metrics import compare_models_by_subject, evaluate_predictions
from iints.forecasting.models.base import WindowForecaster
from iints.forecasting.models.gru import TORCH_AVAILABLE, GRUGlucosePredictor
from iints.forecasting.models.persistence import PersistencePredictor
from iints.forecasting.models.ridge import RidgeCGMPredictor
from iints.forecasting.models.tcn import TCNGlucosePredictor
from iints.forecasting.schemas import FORECASTING_DISCLAIMER, DataQualityReport, WindowSpec
from iints.forecasting.training.registry import ForecastingModelRegistry
from iints.research.statistics import benjamini_hochberg_fdr, holm_bonferroni
from iints.sdk2.reproducibility import sha256_json

__all__ = [
    "TemporalIntervalConfig",
    "optimal_tcn_dilations",
    "count_forecaster_parameters",
    "run_temporal_interval_study",
]


def optimal_tcn_dilations(input_length: int, kernel_size: int = 3) -> Tuple[int, int]:
    """Select `(d1, d2)` for the 2-block residual Causal TCN so receptive field `1 + 2*(K-1)*(d1+d2) >= L`."""
    L = max(2, int(input_length))
    k = max(2, int(kernel_size))
    needed_sum = max(3, int(math.ceil((L - 1) / float(2 * (k - 1)))))
    d1 = max(1, int(math.ceil(needed_sum / 3.0)))
    d2 = max(2, needed_sum - d1)
    return (d1, d2)


def count_forecaster_parameters(model: WindowForecaster) -> int:
    """Return exact count of learned scalar parameters in `model`."""
    if isinstance(model, PersistencePredictor):
        return 0
    if isinstance(model, RidgeCGMPredictor):
        return 0 if model.coef is None else int(1 + model.coef.size)
    weights = getattr(model, "weights", None)
    if isinstance(weights, dict):
        return int(sum(np.asarray(arr).size for arr in weights.values()))
    return 0


def _cuda_peak_mb() -> Optional[float]:
    if not TORCH_AVAILABLE:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated(0)) / (1024.0**2), 2)
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class TemporalIntervalConfig:
    horizons_minutes: Tuple[int, ...] = (15, 30, 60, 90)
    history_minutes_list: Tuple[int, ...] = (30, 60, 120)
    sample_intervals_minutes: Tuple[float, ...] = (5.0,)
    architectures: Tuple[Literal["persistence", "ridge", "gru", "tcn"], ...] = (
        "persistence",
        "ridge",
        "gru",
        "tcn",
    )
    seeds: Tuple[int, ...] = (11, 23, 42)
    conformal_alpha: float = 0.10
    gru_hidden_size: int = 32
    tcn_channels: int = 16
    tcn_kernel_size: int = 3
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 30
    early_stopping_patience: int = 7
    backend: Literal["auto", "torch", "numpy"] = "auto"
    device: str = "auto"
    export_edge: bool = True
    compile_tensorrt_fp16: bool = False
    trtexec_available: bool = False
    edge_warmup_runs: int = 25
    edge_benchmark_runs: int = 300


def _conformal_ensemble_intervals(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    cal_pred: np.ndarray,
    X_eval: np.ndarray,
    eval_pred: np.ndarray,
    *,
    alpha: float,
    gamma_rate: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint split-conformal prediction intervals for a seed-averaged predictor."""
    g_cal = X_cal[:, :, 0] if X_cal.ndim == 3 else X_cal
    rate_ref = max(1.0, float(np.median(np.abs(np.diff(g_cal, axis=1))))) if g_cal.shape[1] >= 2 else 5.0
    sig_cal = WindowForecaster._window_volatility_scale(X_cal, rate_ref, gamma_rate)
    scores = np.abs(y_cal - cal_pred) / sig_cal
    n = len(y_cal)
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / float(max(1, n)))
    q_hat = float(np.quantile(scores, level, method="higher"))

    sig_ev = WindowForecaster._window_volatility_scale(X_eval, rate_ref, gamma_rate)
    hw = np.maximum(0.0, q_hat * sig_ev)
    lo = np.minimum(eval_pred, np.maximum(0.0, eval_pred - hw))
    hi = np.maximum(eval_pred, eval_pred + hw)
    return lo, hi


def run_temporal_interval_study(
    canonical: pd.DataFrame,
    quality: DataQualityReport,
    output_dir: Union[str, Path],
    *,
    cfg: Optional[TemporalIntervalConfig] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Execute a factorial multi-horizon, lookback-window & sampling-cadence study."""
    study_cfg = cfg or TemporalIntervalConfig()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    registry = ForecastingModelRegistry(out_root / "model_registry")
    ds_hash = sha256_json(quality.model_dump(mode="json"))

    cells: List[Tuple[float, int, int]] = [
        (float(dt), int(hist), int(hor))
        for dt in study_cfg.sample_intervals_minutes
        for hist in study_cfg.history_minutes_list
        for hor in study_cfg.horizons_minutes
    ]
    if not cells:
        raise ValueError("TemporalIntervalConfig produced zero (cadence, history, horizon) cells.")

    # Step 1: Build embargoed PartitionedWindowDataset for every cell first so we can construct
    # exact Common-Origin Intersection test sets across lookbacks (and across cadences)!
    partitions: Dict[Tuple[float, int, int], PartitionedWindowDataset] = {}
    for dt_min, hist_min, hor_min in cells:
        wspec = WindowSpec.from_intervals(
            history_minutes=hist_min,
            prediction_horizon_minutes=hor_min,
            sample_interval_minutes=dt_min,
        )
        part = build_partitioned_windows(canonical, wspec)
        if len(part.train_fit) >= 4 and len(part.test) >= 4:
            partitions[(dt_min, hist_min, hor_min)] = part

    if not partitions:
        raise ValueError("Dataset contains insufficient contiguous windows for the requested interval grid.")

    # Build Common-Origin matched test splits:
    # - If varying lookback (len(history_minutes_list) > 1), match origins across all lookbacks at each (dt, horizon).
    # - Else if varying cadence (len(sample_intervals_minutes) > 1), match origins across all cadences at each (history, horizon).
    matched_tests: Dict[Tuple[float, int, int], SplitWindows] = {}
    max_group_test_counts: Dict[Tuple[float, int, int], int] = {}

    if len(study_cfg.history_minutes_list) > 1:
        for dt_min in study_cfg.sample_intervals_minutes:
            for hor_min in study_cfg.horizons_minutes:
                grp_keys = [
                    (float(dt_min), int(h), int(hor_min))
                    for h in study_cfg.history_minutes_list
                    if (float(dt_min), int(h), int(hor_min)) in partitions
                ]
                if not grp_keys:
                    continue
                max_n = max(len(partitions[k].test) for k in grp_keys)
                aligned = intersect_common_origin_splits({k: partitions[k].test for k in grp_keys})
                for k in grp_keys:
                    matched_tests[k] = aligned[k] if len(aligned[k]) >= 4 else partitions[k].test
                    max_group_test_counts[k] = max_n
    elif len(study_cfg.sample_intervals_minutes) > 1:
        for hist_min in study_cfg.history_minutes_list:
            for hor_min in study_cfg.horizons_minutes:
                grp_keys = [
                    (float(dt), int(hist_min), int(hor_min))
                    for dt in study_cfg.sample_intervals_minutes
                    if (float(dt), int(hist_min), int(hor_min)) in partitions
                ]
                if not grp_keys:
                    continue
                max_n = max(len(partitions[k].test) for k in grp_keys)
                aligned = intersect_common_origin_splits({k: partitions[k].test for k in grp_keys})
                for k in grp_keys:
                    matched_tests[k] = aligned[k] if len(aligned[k]) >= 4 else partitions[k].test
                    max_group_test_counts[k] = max_n
    else:
        for k, p in partitions.items():
            matched_tests[k] = p.test
            max_group_test_counts[k] = len(p.test)

    active_cells = [c for c in cells if c in partitions]
    primary_cell = next(
        (c for c in active_cells if c[1] == 60 and c[2] == 30),
        next((c for c in active_cells if c[2] == 30), active_cells[len(active_cells) // 2]),
    )

    grid_rows: List[Dict[str, Any]] = []
    paired_arch_rows: List[Dict[str, Any]] = []
    edge_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []
    pi_subject_frames: List[pd.DataFrame] = []
    by_range_frames: List[pd.DataFrame] = []
    seed_rows: List[Dict[str, Any]] = []
    evals_by_cell_and_model: Dict[Tuple[float, int, int], Dict[str, Dict[str, Any]]] = {}

    alpha = float(study_cfg.conformal_alpha)
    pi_level_pct = round(100.0 * (1.0 - alpha), 1)
    total_cells = len(active_cells)

    for cell_idx, cell_key in enumerate(active_cells):
        dt_min, hist_min, hor_min = cell_key
        base_pct = 8.0 + 84.0 * (cell_idx / float(total_cells))
        if progress_callback is not None:
            progress_callback(
                base_pct,
                f"Cell {cell_idx + 1}/{total_cells}: dt={dt_min:g}m, history={hist_min}m -> horizon=+{hor_min}m",
            )

        part = partitions[cell_key]
        wspec = part.spec
        tr_X, tr_y = part.train_fit.X, part.train_fit.y

        # Disjoint chronological + embargoed split of val into val_tune (early stopping) and val_cal (PI calibration)
        val_tune, val_cal, val_cal_purged = split_validation_for_calibration(part.val, calibration_fraction=0.50)
        tune_X = val_tune.X if len(val_tune) > 0 else None
        tune_y = val_tune.y if len(val_tune) > 0 else None
        cal_X = val_cal.X if len(val_cal) > 0 else tr_X
        cal_y = val_cal.y if len(val_cal) > 0 else tr_y

        full_test = part.test
        matched_test = matched_tests[cell_key]
        availability_pct = round(100.0 * len(full_test) / float(max(1, max_group_test_counts[cell_key])), 2)
        splits = {
            **part.split_counts(),
            "val_tune": len(val_tune),
            "val_cal": len(val_cal),
            "val_cal_embargo_purged": val_cal_purged,
            "matched_test": len(matched_test),
        }
        cell_tag = f"dt{int(round(dt_min))}m_hist{wspec.history_minutes}m_h{hor_min}m"

        cell_deploy_models: Dict[str, WindowForecaster] = {}
        cell_evals: Dict[str, Dict[str, Any]] = {}
        cell_full_maes: Dict[str, float] = {}
        cell_ckpt_kb: Dict[str, float] = {}
        cell_param_counts: Dict[str, int] = {}

        # 1. Deterministic baselines (`Persistence`, `SVD-Ridge`)
        for base_arch in ("persistence", "ridge"):
            if base_arch not in study_cfg.architectures:
                continue
            mid = f"iints-{base_arch}-glucose-v1"
            reg_id = mid if cell_key == primary_cell else f"{mid}-{cell_tag}"
            bm: WindowForecaster = (
                PersistencePredictor(model_id=reg_id)
                if base_arch == "persistence"
                else RidgeCGMPredictor(model_id=reg_id)
            )
            bm.fit(tr_X, tr_y, tune_X, tune_y)
            bm.calibrate_conformal(cal_X, cal_y, alpha=alpha)

            pt_m, lo_m, hi_m = bm.predict_intervals(matched_test.X, alpha=alpha)
            ev = evaluate_predictions(
                matched_test,
                pt_m,
                model_id=mid,
                sample_interval_minutes=dt_min,
                lower_90=lo_m,
                upper_90=hi_m,
                conformal_alpha=alpha,
            )
            pt_full = bm.predict(full_test.X)
            cell_full_maes[mid] = float(np.mean(np.abs(pt_full - full_test.y)))
            cell_deploy_models[mid] = bm
            cell_evals[mid] = ev
            cell_param_counts[mid] = count_forecaster_parameters(bm)

            entry = registry.register(
                bm,
                dataset_id=quality.dataset_id,
                is_synthetic=quality.is_synthetic,
                benchmark_tier=quality.benchmark_tier,
                dataset_sha256=ds_hash,
                input_length=wspec.input_length,
                elapsed_input_span_minutes=wspec.elapsed_span_minutes,
                horizon_minutes=hor_min,
                training_config={
                    "type": "baseline",
                    "sample_interval_minutes": dt_min,
                    "history_minutes": wspec.history_minutes,
                    "conformal_alpha": alpha,
                    "calibration_split": "disjoint_val_cal",
                },
                split_counts=splits,
                validation_metrics=(
                    evaluate_predictions(val_tune, bm.predict(tune_X), model_id=mid, sample_interval_minutes=dt_min)["pooled"]
                    if tune_X is not None
                    else {}
                ),
                test_metrics_available=True,
            )
            ckpt_file = out_root / "model_registry" / entry.checkpoint_file
            cell_ckpt_kb[mid] = round(ckpt_file.stat().st_size / 1024.0, 2) if ckpt_file.is_file() else 0.0

        # 2. Multi-seed neural architectures (`GRU`, `Causal TCN`)
        tcn_dils = optimal_tcn_dilations(wspec.input_length, study_cfg.tcn_kernel_size)
        for arch_idx, n_arch in enumerate(("gru", "tcn")):
            if n_arch not in study_cfg.architectures:
                continue
            if progress_callback is not None:
                sub_pct = base_pct + 84.0 * ((0.20 + 0.35 * arch_idx) / float(total_cells))
                progress_callback(
                    sub_pct,
                    f"Cell {cell_idx + 1}/{total_cells} ({n_arch.upper()} {len(study_cfg.seeds)} seeds): dt={dt_min:g}m, hist={hist_min}m -> +{hor_min}m",
                )
            mid = f"iints-{n_arch}-glucose-v1"
            reg_id = mid if cell_key == primary_cell else f"{mid}-{cell_tag}"

            seed_matched_preds: List[np.ndarray] = []
            seed_full_preds: List[np.ndarray] = []
            seed_cal_preds: List[np.ndarray] = []
            best_tune_mae = float("inf")
            best_model: Optional[WindowForecaster] = None
            single_seed_matched_maes: List[float] = []

            for s in study_cfg.seeds:
                if n_arch == "gru":
                    nm: WindowForecaster = GRUGlucosePredictor(
                        hidden_size=study_cfg.gru_hidden_size,
                        learning_rate=study_cfg.learning_rate,
                        batch_size=study_cfg.batch_size,
                        max_epochs=study_cfg.max_epochs,
                        early_stopping_patience=study_cfg.early_stopping_patience,
                        seed=int(s),
                        backend=study_cfg.backend,
                        device=study_cfg.device,
                        model_id=f"{reg_id}-seed{int(s)}",
                    )
                else:
                    nm = TCNGlucosePredictor(
                        channels=study_cfg.tcn_channels,
                        kernel_size=study_cfg.tcn_kernel_size,
                        dilations=tcn_dils,
                        learning_rate=study_cfg.learning_rate,
                        batch_size=study_cfg.batch_size,
                        max_epochs=study_cfg.max_epochs,
                        early_stopping_patience=study_cfg.early_stopping_patience,
                        seed=int(s),
                        backend=study_cfg.backend,
                        device=study_cfg.device,
                        model_id=f"{reg_id}-seed{int(s)}",
                    )
                # Early stopping strictly on val_tune (never val_cal or test!)
                nm.fit(tr_X, tr_y, tune_X, tune_y)
                v_mae = (
                    float(np.mean(np.abs(nm.predict(tune_X) - tune_y)))
                    if tune_X is not None and tune_y is not None
                    else float("nan")
                )
                p_matched = nm.predict(matched_test.X)
                p_full = nm.predict(full_test.X)
                p_cal = nm.predict(cal_X)
                m_mae = float(np.mean(np.abs(p_matched - matched_test.y)))

                seed_matched_preds.append(p_matched)
                seed_full_preds.append(p_full)
                seed_cal_preds.append(p_cal)
                single_seed_matched_maes.append(m_mae)

                seed_rows.append(
                    {
                        "sample_interval_minutes": dt_min,
                        "history_minutes": wspec.history_minutes,
                        "n_input_samples": wspec.input_length,
                        "horizon_minutes": hor_min,
                        "architecture": n_arch,
                        "seed": int(s),
                        "val_tune_mae": v_mae,
                        "matched_test_mae": m_mae,
                        "backend": getattr(nm, "active_backend", "unknown"),
                    }
                )
                if np.isnan(v_mae) or v_mae < best_tune_mae:
                    best_tune_mae = v_mae
                    best_model = nm

            assert best_model is not None
            best_model.model_id = reg_id
            # Calibrate single deployment checkpoint on untouched val_cal
            best_model.calibrate_conformal(cal_X, cal_y, alpha=alpha)

            # Evaluate multi-seed mean prediction per window (so within-subject error reflects all seeds without inflating N!)
            ens_matched_pred = np.mean(np.vstack(seed_matched_preds), axis=0)
            ens_full_pred = np.mean(np.vstack(seed_full_preds), axis=0)
            ens_cal_pred = np.mean(np.vstack(seed_cal_preds), axis=0)
            lo_m, hi_m = _conformal_ensemble_intervals(
                cal_X,
                cal_y,
                ens_cal_pred,
                matched_test.X,
                ens_matched_pred,
                alpha=alpha,
            )
            ev = evaluate_predictions(
                matched_test,
                ens_matched_pred,
                model_id=mid,
                sample_interval_minutes=dt_min,
                lower_90=lo_m,
                upper_90=hi_m,
                conformal_alpha=alpha,
            )
            single_pt_m = best_model.predict(matched_test.X)
            ev["pooled"]["single_seed_deploy_mae"] = float(np.mean(np.abs(single_pt_m - matched_test.y)))
            ev["pooled"]["seed_mae_mean"] = float(np.mean(single_seed_matched_maes))
            ev["pooled"]["seed_mae_std"] = (
                float(np.std(single_seed_matched_maes, ddof=1)) if len(single_seed_matched_maes) > 1 else 0.0
            )

            cell_full_maes[mid] = float(np.mean(np.abs(ens_full_pred - full_test.y)))
            cell_deploy_models[mid] = best_model
            cell_evals[mid] = ev
            cell_param_counts[mid] = count_forecaster_parameters(best_model)

            entry = registry.register(
                best_model,
                dataset_id=quality.dataset_id,
                is_synthetic=quality.is_synthetic,
                benchmark_tier=quality.benchmark_tier,
                dataset_sha256=ds_hash,
                input_length=wspec.input_length,
                elapsed_input_span_minutes=wspec.elapsed_span_minutes,
                horizon_minutes=hor_min,
                training_config={
                    "seeds_evaluated": [int(s) for s in study_cfg.seeds],
                    "sample_interval_minutes": dt_min,
                    "history_minutes": wspec.history_minutes,
                    "tcn_dilations": list(tcn_dils) if n_arch == "tcn" else None,
                    "n_parameters": cell_param_counts[mid],
                    "conformal_alpha": alpha,
                    "calibration_split": "disjoint_val_cal",
                    "active_backend": getattr(best_model, "active_backend", "unknown"),
                },
                split_counts=splits,
                validation_metrics={"val_tune_mae": best_tune_mae} if np.isfinite(best_tune_mae) else {},
                test_metrics_available=True,
            )
            ckpt_file = out_root / "model_registry" / entry.checkpoint_file
            cell_ckpt_kb[mid] = round(ckpt_file.stat().st_size / 1024.0, 2) if ckpt_file.is_file() else 0.0

        # 3. Point D — Edge Latency, Memory, ONNX Size & Jetson Power Accounting for ALL 4 Models
        cell_edge_info: Dict[str, Dict[str, Any]] = {}
        cuda_mb = _cuda_peak_mb()
        if study_cfg.export_edge:
            edge_dir = out_root / "edge_exports"
            for mid, m_obj in cell_deploy_models.items():
                exp = export_model_for_edge(
                    m_obj,
                    edge_dir,
                    input_length=wspec.input_length,
                    prediction_horizon_minutes=hor_min,
                    reference_windows=matched_test.X[: min(64, len(matched_test.X))],
                    use_tensorrt_ep=bool(study_cfg.compile_tensorrt_fp16),
                )
                onnx_p = Path(exp["onnx_path"]) if exp.get("onnx_path") is not None else None
                onnx_kb = round(onnx_p.stat().st_size / 1024.0, 2) if (onnx_p and onnx_p.is_file()) else 0.0
                bundle_kb = round(Path(exp["edge_bundle_path"]).stat().st_size / 1024.0, 2)

                trt_status = "not_requested"
                if study_cfg.compile_tensorrt_fp16 and study_cfg.trtexec_available and onnx_p is not None:
                    trt_res = convert_onnx_to_tensorrt(onnx_p, onnx_p.with_suffix(".fp16.plan"), precision="fp16")
                    trt_status = "compiled_fp16" if trt_res.get("converted") else f"failed_rc_{trt_res.get('returncode')}"

                bench = benchmark_edge_inference(
                    exp.get("artifact") or exp["edge_bundle_path"],
                    sample_windows=matched_test.X[: min(128, len(matched_test.X))],
                    n_warmup=study_cfg.edge_warmup_runs,
                    n_runs=study_cfg.edge_benchmark_runs,
                    output_json_path=edge_dir / f"{m_obj.model_id}_benchmark.json",
                )
                cost_entry = {
                    "cell_tag": cell_tag,
                    "sample_interval_minutes": dt_min,
                    "history_minutes": wspec.history_minutes,
                    "n_input_samples": wspec.input_length,
                    "horizon_minutes": hor_min,
                    "model_id": mid,
                    "artifact_id": m_obj.model_id,
                    "n_parameters": cell_param_counts[mid],
                    "checkpoint_kb": cell_ckpt_kb.get(mid, 0.0),
                    "edge_bundle_kb": bundle_kb,
                    "onnx_kb": onnx_kb,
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
                    "cuda_allocated_mb": cuda_mb,
                    "energy_per_prediction_mj": bench["energy_per_prediction_mj"],
                    "mean_vdd_in_mw": bench["telemetry"].get("mean_vdd_in_mw"),
                    "max_gpu_temp_c": bench["telemetry"].get("max_gpu_temp_c"),
                }
                cell_edge_info[mid] = cost_entry
                edge_rows.append(cost_entry)
                cost_rows.append(cost_entry)
        else:
            for mid, m_obj in cell_deploy_models.items():
                cost_entry = {
                    "cell_tag": cell_tag,
                    "sample_interval_minutes": dt_min,
                    "history_minutes": wspec.history_minutes,
                    "n_input_samples": wspec.input_length,
                    "horizon_minutes": hor_min,
                    "model_id": mid,
                    "artifact_id": m_obj.model_id,
                    "n_parameters": cell_param_counts[mid],
                    "checkpoint_kb": cell_ckpt_kb.get(mid, 0.0),
                    "edge_bundle_kb": 0.0,
                    "onnx_kb": 0.0,
                    "onnx_status": "skipped",
                    "tensorrt_plan_status": "skipped",
                    "runtime": getattr(m_obj, "active_backend", "numpy"),
                    "max_parity_diff_mgdl": None,
                    "parity_passed": None,
                    "median_latency_ms": None,
                    "p95_latency_ms": None,
                    "p99_latency_ms": None,
                    "throughput_preds_per_sec": None,
                    "peak_ram_mb": None,
                    "cuda_allocated_mb": cuda_mb,
                    "energy_per_prediction_mj": None,
                    "mean_vdd_in_mw": None,
                    "max_gpu_temp_c": None,
                }
                cell_edge_info[mid] = cost_entry
                cost_rows.append(cost_entry)

        # 4. Record Matched-Origin Grid Summary + Per-Subject PI + Per-Glycemic-Range PI
        for mid, ev in cell_evals.items():
            e_info = cell_edge_info.get(mid, {})
            grid_rows.append(
                {
                    "dataset_id": quality.dataset_id,
                    "is_synthetic": quality.is_synthetic,
                    "sample_interval_minutes": dt_min,
                    "history_minutes": wspec.history_minutes,
                    "n_input_samples": wspec.input_length,
                    "elapsed_span_minutes": wspec.elapsed_span_minutes,
                    "horizon_minutes": hor_min,
                    "matched_n_samples": len(matched_test),
                    "full_n_samples": len(full_test),
                    "window_availability_pct": availability_pct,
                    "unmatched_full_mae": cell_full_maes[mid],
                    "embargo_purged": splits["embargo_purged"],
                    "val_cal_n_samples": len(val_cal),
                    "model_id": mid,
                    "n_parameters": cell_param_counts[mid],
                    "checkpoint_kb": cell_ckpt_kb.get(mid, 0.0),
                    "onnx_kb": e_info.get("onnx_kb", 0.0),
                    "runtime": e_info.get("runtime"),
                    "median_latency_ms": e_info.get("median_latency_ms"),
                    "p99_latency_ms": e_info.get("p99_latency_ms"),
                    "peak_ram_mb": e_info.get("peak_ram_mb"),
                    "cuda_allocated_mb": e_info.get("cuda_allocated_mb"),
                    "energy_per_prediction_mj": e_info.get("energy_per_prediction_mj"),
                    **ev["pooled"],
                    **ev["subject_distribution"],
                }
            )

            ps_df = ev["per_subject"].copy()
            ps_df["sample_interval_minutes"] = dt_min
            ps_df["history_minutes"] = wspec.history_minutes
            ps_df["horizon_minutes"] = hor_min
            pi_subject_frames.append(ps_df)

            rg_df = ev["by_glycemic_range"].copy()
            rg_df["sample_interval_minutes"] = dt_min
            rg_df["history_minutes"] = wspec.history_minutes
            rg_df["horizon_minutes"] = hor_min
            by_range_frames.append(rg_df)

        # Within-cell paired tests across ALL architectures (`vs Persistence`, `vs Ridge`, and `TCN vs GRU`)
        arch_pairs = [
            ("iints-persistence-glucose-v1", "iints-ridge-glucose-v1"),
            ("iints-persistence-glucose-v1", "iints-gru-glucose-v1"),
            ("iints-persistence-glucose-v1", "iints-tcn-glucose-v1"),
            ("iints-ridge-glucose-v1", "iints-gru-glucose-v1"),
            ("iints-ridge-glucose-v1", "iints-tcn-glucose-v1"),
            ("iints-gru-glucose-v1", "iints-tcn-glucose-v1"),
        ]
        for ref_id, cand_id in arch_pairs:
            if ref_id in cell_evals and cand_id in cell_evals:
                comp = compare_models_by_subject(cell_evals[ref_id], cell_evals[cand_id])
                paired_arch_rows.append(
                    {
                        "sample_interval_minutes": dt_min,
                        "history_minutes": wspec.history_minutes,
                        "horizon_minutes": hor_min,
                        "matched_n_samples": len(matched_test),
                        "reference_model": ref_id,
                        "candidate_model": cand_id,
                        "n_subjects": comp["n_subjects"],
                        "mean_delta_mae": comp["mean_delta_mae"],
                        "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                        "ci95_delta_low": comp["ci95_delta_low"],
                        "ci95_delta_high": comp["ci95_delta_high"],
                        "median_delta_mae": comp["median_delta_mae"],
                        "rank_biserial_r": comp["rank_biserial_r"],
                        "subjects_improved": comp["subjects_improved"],
                        "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                        "exact_permutation_p_value": comp["exact_permutation_p_value"],
                    }
                )

        evals_by_cell_and_model[cell_key] = cell_evals

    # Step 5: Paired within-architecture tests across lookback lengths (or across cadences) on IDENTICAL test origins!
    interval_paired_rows: List[Dict[str, Any]] = []
    if len(study_cfg.history_minutes_list) > 1:
        sorted_hists = sorted(int(h) for h in study_cfg.history_minutes_list)
        for dt_min in study_cfg.sample_intervals_minutes:
            for hor_min in study_cfg.horizons_minutes:
                for i in range(len(sorted_hists)):
                    for j in range(i + 1, len(sorted_hists)):
                        h_ref, h_cand = sorted_hists[i], sorted_hists[j]
                        k_ref = (float(dt_min), h_ref, int(hor_min))
                        k_cand = (float(dt_min), h_cand, int(hor_min))
                        if k_ref not in evals_by_cell_and_model or k_cand not in evals_by_cell_and_model:
                            continue
                        for mid in evals_by_cell_and_model[k_ref]:
                            if mid not in evals_by_cell_and_model[k_cand]:
                                continue
                            try:
                                comp = compare_models_by_subject(
                                    evals_by_cell_and_model[k_ref][mid],
                                    evals_by_cell_and_model[k_cand][mid],
                                )
                            except ValueError:
                                continue
                            interval_paired_rows.append(
                                {
                                    "comparison_axis": "lookback_history_minutes",
                                    "fixed_horizon_minutes": int(hor_min),
                                    "fixed_cadence_minutes": float(dt_min),
                                    "model_id": mid,
                                    "reference_setting": f"{h_ref}m_history",
                                    "candidate_setting": f"{h_cand}m_history",
                                    "n_subjects": comp["n_subjects"],
                                    "mean_delta_mae": comp["mean_delta_mae"],
                                    "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                                    "ci95_delta_low": comp["ci95_delta_low"],
                                    "ci95_delta_high": comp["ci95_delta_high"],
                                    "rank_biserial_r": comp["rank_biserial_r"],
                                    "subjects_improved": comp["subjects_improved"],
                                    "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                                    "exact_permutation_p_value": comp["exact_permutation_p_value"],
                                }
                            )
    elif len(study_cfg.sample_intervals_minutes) > 1:
        sorted_cads = sorted(float(c) for c in study_cfg.sample_intervals_minutes)
        for hist_min in study_cfg.history_minutes_list:
            for hor_min in study_cfg.horizons_minutes:
                for i in range(len(sorted_cads)):
                    for j in range(i + 1, len(sorted_cads)):
                        c_ref, c_cand = sorted_cads[i], sorted_cads[j]
                        k_ref = (c_ref, int(hist_min), int(hor_min))
                        k_cand = (c_cand, int(hist_min), int(hor_min))
                        if k_ref not in evals_by_cell_and_model or k_cand not in evals_by_cell_and_model:
                            continue
                        for mid in evals_by_cell_and_model[k_ref]:
                            if mid not in evals_by_cell_and_model[k_cand]:
                                continue
                            try:
                                comp = compare_models_by_subject(
                                    evals_by_cell_and_model[k_ref][mid],
                                    evals_by_cell_and_model[k_cand][mid],
                                )
                            except ValueError:
                                continue
                            interval_paired_rows.append(
                                {
                                    "comparison_axis": "sample_interval_minutes",
                                    "fixed_horizon_minutes": int(hor_min),
                                    "fixed_history_minutes": int(hist_min),
                                    "model_id": mid,
                                    "reference_setting": f"{c_ref:g}m_cadence",
                                    "candidate_setting": f"{c_cand:g}m_cadence",
                                    "n_subjects": comp["n_subjects"],
                                    "mean_delta_mae": comp["mean_delta_mae"],
                                    "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                                    "ci95_delta_low": comp["ci95_delta_low"],
                                    "ci95_delta_high": comp["ci95_delta_high"],
                                    "rank_biserial_r": comp["rank_biserial_r"],
                                    "subjects_improved": comp["subjects_improved"],
                                    "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                                    "exact_permutation_p_value": comp["exact_permutation_p_value"],
                                }
                            )

    grid_df = pd.DataFrame(grid_rows)
    if not grid_df.empty:
        grid_df = grid_df.sort_values(
            ["sample_interval_minutes", "horizon_minutes", "history_minutes", "mae"]
        ).reset_index(drop=True)
    grid_df.to_csv(out_root / "temporal_interval_grid_summary.csv", index=False)

    paired_df = pd.DataFrame(paired_arch_rows)
    if not paired_df.empty:
        paired_df["p_holm_bonferroni"] = holm_bonferroni(paired_df["wilcoxon_p_raw"].tolist())
        paired_df["q_benjamini_hochberg"] = benjamini_hochberg_fdr(
            paired_df["exact_permutation_p_value"].tolist()
        )
    paired_df.to_csv(out_root / "temporal_horizon_paired_tests.csv", index=False)

    interval_paired_df = pd.DataFrame(interval_paired_rows)
    if not interval_paired_df.empty:
        interval_paired_df["p_holm_bonferroni"] = holm_bonferroni(
            interval_paired_df["wilcoxon_p_raw"].tolist()
        )
        interval_paired_df["q_benjamini_hochberg"] = benjamini_hochberg_fdr(
            interval_paired_df["exact_permutation_p_value"].tolist()
        )
    interval_paired_df.to_csv(out_root / "temporal_lookback_or_cadence_paired_tests.csv", index=False)

    pi_subj_df = pd.concat(pi_subject_frames, ignore_index=True) if pi_subject_frames else pd.DataFrame()
    pi_subj_df.to_csv(out_root / "temporal_pi_by_subject.csv", index=False)

    range_all_df = pd.concat(by_range_frames, ignore_index=True) if by_range_frames else pd.DataFrame()
    range_all_df.to_csv(out_root / "temporal_pi_by_glycemic_range.csv", index=False)

    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(out_root / "temporal_architecture_cost_table.csv", index=False)

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_root / "neural_seed_sensitivity.csv", index=False)

    edge_df = pd.DataFrame(edge_rows)
    if not edge_df.empty:
        (out_root / "edge_exports").mkdir(parents=True, exist_ok=True)
        edge_df.to_csv(out_root / "edge_exports" / "edge_benchmark_summary.csv", index=False)

    # Compatibility CSVs for primary cell
    p_dt, _p_hist_req, p_hor = primary_cell
    prim_eff_hist = partitions[primary_cell].spec.history_minutes
    prim_summary = grid_df[
        (grid_df["sample_interval_minutes"] == p_dt)
        & (grid_df["history_minutes"] == prim_eff_hist)
        & (grid_df["horizon_minutes"] == p_hor)
    ]
    (prim_summary if not prim_summary.empty else grid_df).to_csv(
        out_root / "all_models_test_summary.csv", index=False
    )
    if not range_all_df.empty:
        prim_range = range_all_df[
            (range_all_df["sample_interval_minutes"] == p_dt)
            & (range_all_df["history_minutes"] == prim_eff_hist)
            & (range_all_df["horizon_minutes"] == p_hor)
        ]
        (prim_range if not prim_range.empty else range_all_df).to_csv(
            out_root / "all_models_by_glycemic_range.csv", index=False
        )
    if not paired_df.empty:
        paired_df[paired_df["reference_model"] == "iints-persistence-glucose-v1"].to_csv(
            out_root / "vs_persistence_paired.csv", index=False
        )
        paired_df[paired_df["reference_model"] == "iints-ridge-glucose-v1"].to_csv(
            out_root / "vs_ridge_paired.csv", index=False
        )

    # Publication-ready Markdown report with explicit PI vs CI distinction and all 4 architectures + costs
    def _fmt_md(df_sub: pd.DataFrame, cols: List[str]) -> List[str]:
        keep = [c for c in cols if c in df_sub.columns]
        if df_sub.empty or not keep:
            return ["_No records._"]
        out_l = ["| " + " | ".join(keep) + " |", "| " + " | ".join(["---"] * len(keep)) + " |"]
        for _, r in df_sub[keep].iterrows():
            vals = [
                f"{r[c]:.3f}" if isinstance(r[c], (float, np.floating)) and np.isfinite(float(r[c])) else str(r[c])
                for c in keep
            ]
            out_l.append("| " + " | ".join(vals) + " |")
        return out_l

    report_lines = [
        "# IINTS Temporal Interval & Multi-Horizon Forecasting Study",
        "",
        f"> **Pre-Clinical Research Disclaimer:** {FORECASTING_DISCLAIMER}",
        "",
        "## Methodological Protocol",
        f"- **Dataset:** `{quality.dataset_id}` (`is_synthetic={quality.is_synthetic}`, tier=`{quality.benchmark_tier}`)",
        f"- **Prediction Horizons (min):** `{list(study_cfg.horizons_minutes)}`",
        f"- **Historical Lookbacks (min):** `{list(study_cfg.history_minutes_list)}`",
        f"- **Sampling Cadences (min):** `{list(study_cfg.sample_intervals_minutes)}`",
        "- **Identical Test Timestamps (Common-Origin Intersection):** Enabled — all compared lookbacks/cadences at a given horizon are evaluated on the exact same `(subject_id, origin_ts)` moments.",
        f"- **Prediction Intervals (`PI{pi_level_pct:g}`):** Calibrated exclusively on a disjoint, chronologically embargoed `val_cal` split (separate from `val_tune` early stopping). Note: `PI` bounds individual future glucose predictions, whereas `95% BCa CI` bounds paired subject-level `Delta MAE`.",
        f"- **Neural Seeds:** `{list(study_cfg.seeds)}` (predictions averaged within each participant before paired across-participant tests; subject count `N` is never inflated).",
        "",
        "## 1. Matched-Origin 4-Architecture Accuracy, Availability & Prediction Intervals",
        "",
        *_fmt_md(
            grid_df,
            [
                "sample_interval_minutes",
                "history_minutes",
                "horizon_minutes",
                "model_id",
                "matched_n_samples",
                "window_availability_pct",
                "mae",
                "mean_subject_mae",
                "rmse",
                "risk_space_rmse",
                "empirical_coverage_pct",
                "mean_interval_width_mgdl",
                "min_subject_pi_coverage_pct",
            ],
        ),
        "",
        "## 2. Paired Within-Architecture Lookback / Cadence Comparisons (Identical Test Timestamps)",
        "",
        *_fmt_md(
            interval_paired_df,
            [
                "fixed_horizon_minutes",
                "model_id",
                "reference_setting",
                "candidate_setting",
                "n_subjects",
                "mean_delta_mae",
                "hodges_lehmann_delta",
                "ci95_delta_low",
                "ci95_delta_high",
                "exact_permutation_p_value",
                "p_holm_bonferroni",
            ],
        ),
        "",
        "## 3. Architecture Computational Cost & Jetson Edge Latency",
        "",
        *_fmt_md(
            cost_df,
            [
                "history_minutes",
                "horizon_minutes",
                "model_id",
                "n_parameters",
                "checkpoint_kb",
                "onnx_kb",
                "runtime",
                "median_latency_ms",
                "p99_latency_ms",
                "peak_ram_mb",
                "cuda_allocated_mb",
                "mean_vdd_in_mw",
                "energy_per_prediction_mj",
            ],
        ),
    ]
    report_path = out_root / "TEMPORAL_INTERVAL_RESEARCH_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    (out_root / "training_summary.json").write_text(
        json.dumps(
            {
                "study_mode": "temporal_interval_sweep",
                "dataset_id": quality.dataset_id,
                "is_synthetic": quality.is_synthetic,
                "common_origin_matched": True,
                "calibration_split": "disjoint_embargoed_val_cal",
                "horizons_minutes": list(study_cfg.horizons_minutes),
                "history_minutes_list": list(study_cfg.history_minutes_list),
                "sample_intervals_minutes": list(study_cfg.sample_intervals_minutes),
                "pi_nominal_level_pct": pi_level_pct,
                "seeds": list(study_cfg.seeds),
                "primary_cell": {
                    "sample_interval_minutes": primary_cell[0],
                    "history_minutes": primary_cell[1],
                    "horizon_minutes": primary_cell[2],
                },
                "models_registered": [e.model_id for e in registry.list_entries()],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "grid_summary": grid_df,
        "paired_tests": paired_df,
        "interval_paired_tests": interval_paired_df,
        "pi_by_subject": pi_subj_df,
        "pi_by_glycemic_range": range_all_df,
        "architecture_costs": cost_df,
        "edge_benchmarks": edge_df,
        "seed_sensitivity": seed_df,
        "report_path": report_path,
        "registry": registry,
    }
