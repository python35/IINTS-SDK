"""Multi-Round Scientific Research Campaigns for Real-Data OhioT1DM on Remote Jetson (`iints.forecasting.research_campaigns`).

Implements five leakage-proof, pre-registered experimental rounds designed to
advance short- and medium-horizon (`+15` to `+90 min`) glucose forecasting:

- **Round 1 (`round1_conformal_calibration`)**:
  Symmetric vs Asymmetric vs Origin-Mondrian vs Lag-Safe Per-Participant Adaptive Conformal Inference (`ACI`).
- **Round 2 (`round2_risk_loss_and_atcn`)**:
  Multi-Scale Squeeze-and-Excitation `CausalAttentionTCN` (`iints-atcn-glucose-v1`) + `val_tune`-selected
  Kovatchev composite clinical risk loss across `+15, +30, +60, +90 min`.
- **Round 3 (`round3_multivariate_pkpd_ablation`)**:
  Controlled 4-tier physiological feature ablation (`CGM-only` vs `+Circadian` vs `+Insulin PK/IOB`
  vs `+Full PK/PD IOB+COB+Circadian`) on identical Common-Origin matched test timestamps.
- **Round 4 (`round4_patient_personalization`)**:
  Population model vs Per-Participant Residual-Ridge & L2-Anchored Proximal Fine-Tuning
  (strictly fitted on each subject's chronological `train_fit` and safety-gated on `val_tune`).
- **Round 5 (`round5_real_fault_robustness_and_trt_fp16`)**:
  10-condition real-data OhioT1DM CGM sensor fault benchmark (comparing univariate, PK/PD multivariate,
  and fault-augmented models) + native JetPack TensorRT 10.3 FP16 `.plan` compilation & energy profiling.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from iints.forecasting.conformal import (
    CausalConformalCalibrator,
    ConformalMethod,
    LagSafeCQRCalibrator,
    evaluate_interval_calibration,
)
from iints.forecasting.data.ohio_adapter import (
    OHIOT1DM_2018_IDS,
    OHIOT1DM_2020_IDS,
    load_ohiot1dm_dataset,
    load_virtual_benchmark_dataset,
)
from iints.forecasting.data.ohio_physiological import (
    MultivariateChannelScaler,
    _extract_multivariate_stream_windows,
    build_multivariate_partitioned_windows,
    load_ohiot1dm_multivariate_dataset,
)
from iints.forecasting.data.windows import (
    PartitionedWindowDataset,
    SplitWindows,
    build_partitioned_windows,
    intersect_common_origin_splits,
    split_validation_for_calibration,
)
from iints.forecasting.deployment.edge_worker import benchmark_edge_inference
from iints.forecasting.deployment.mcu_export import export_mini_tcn_to_mcu
from iints.forecasting.deployment.onnx_export import convert_onnx_to_tensorrt, export_model_for_edge
from iints.forecasting.evaluation.episode_replay import (
    calibrate_alarm_threshold,
    composite_multihorizon_hypo_risk,
    evaluate_episode_alarm_stream,
    extract_hypoglycemia_episodes,
    inject_nocturnal_pisa_stream_events,
    linear_trend_hypo_risk,
)
from iints.forecasting.evaluation.metrics import (
    compare_models_by_subject,
    evaluate_hypo_event_detection,
    evaluate_predictions,
)
from iints.forecasting.evaluation.robustness import (
    DEFAULT_ROBUSTNESS_CONDITIONS,
    EXTENDED_MCU_ROBUSTNESS_CONDITIONS,
    PerturbationSpec,
    perturb_windows,
    run_cgm_robustness_benchmark,
)
from iints.forecasting.evaluation.temporal_sweep import count_forecaster_parameters
from iints.forecasting.models.base import WindowForecaster
from iints.forecasting.models.gru import GRUGlucosePredictor
from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor
from iints.forecasting.models.persistence import PersistencePredictor
from iints.forecasting.models.physics_gate_tcn import (
    CausalPhysicsInnovationGate,
    DualHeadSharedMiniTCN,
    LagSafeStreamingPersonalizer,
    PhysicsGatedSpecialistPair,
)
from iints.forecasting.models.physio_tcn import CausalAttentionTCNPredictor
from iints.forecasting.models.quantile_tcn import QuantileCQRTCNPredictor
from iints.forecasting.models.ridge import RidgeCGMPredictor
from iints.forecasting.models.tcn import TCNGlucosePredictor
from iints.forecasting.schemas import DataQualityReport, WindowSpec
from iints.research.statistics import benjamini_hochberg_fdr, holm_bonferroni

__all__ = [
    "CampaignRoundName",
    "run_scientific_campaign_round",
]

CampaignRoundName = Literal[
    "round1_conformal_calibration",
    "round2_risk_loss_and_atcn",
    "round3_multivariate_pkpd_ablation",
    "round4_patient_personalization",
    "round5_real_fault_robustness_and_trt_fp16",
    "round6_quantile_cqr_and_hypo_alert",
    "round7_mini_neural_pareto_distillation",
    "round8_fault_hardened_int8_mcu",
    "round9_dual_head_physics_gate_and_episode_replay",
]


def _finalize_paired_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if not df.empty and "wilcoxon_p_raw" in df.columns:
        df["p_holm_bonferroni"] = holm_bonferroni(df["wilcoxon_p_raw"].tolist())
        if "exact_permutation_p_value" in df.columns:
            df["q_benjamini_hochberg"] = benjamini_hochberg_fdr(df["exact_permutation_p_value"].tolist())
    return df


def _load_source_for_campaign(
    dataset: str,
    data_root: Optional[Path],
    *,
    multivariate: bool = False,
    virtual_subjects: int = 6,
    seed: int = 42,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    if dataset == "ohiot1dm":
        if data_root is None:
            raise ValueError("OhioT1DM campaign requires a resolved server dataset path.")
        if multivariate:
            return load_ohiot1dm_multivariate_dataset(data_root)
        return load_ohiot1dm_dataset(data_root)
    canonical, quality = load_virtual_benchmark_dataset(n_subjects=virtual_subjects, train_days=4.0, test_days=2.0, seed=seed)
    if multivariate:
        ts_pd = pd.DatetimeIndex(canonical["timestamp"])
        mins = ts_pd.hour.to_numpy(dtype=float) * 60.0 + ts_pd.minute.to_numpy(dtype=float)
        ang = 2.0 * np.pi * (mins / 1440.0)
        canonical = canonical.copy()
        canonical["iob_units"] = np.maximum(0.0, np.sin(ang - 0.5))
        canonical["insulin_activity"] = 0.05 * canonical["iob_units"]
        canonical["cob_grams"] = np.maximum(0.0, 25.0 * np.cos(ang))
        canonical["carb_ra"] = 0.08 * canonical["cob_grams"]
        canonical["circadian_sin"] = np.sin(ang)
        canonical["circadian_cos"] = np.cos(ang)
    return canonical, quality


# =============================================================================
# ROUND 1: Mondrian Asymmetric & Lag-Safe Causal ACI Conformal Calibration
# =============================================================================
def _run_round1_conformal(
    canonical: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    methods: Tuple[ConformalMethod, ...] = (
        "symmetric_rate",
        "asymmetric_level_rate",
        "mondrian_origin_asymmetric",
        "mondrian_causal_aci",
        "mondrian_hypo_protected_aci",
    )
    summary_rows: List[Dict[str, Any]] = []
    subj_rows: List[Dict[str, Any]] = []
    paired_winkler_rows: List[Dict[str, Any]] = []

    for h_idx, hor in enumerate(horizons):
        if progress:
            progress(10.0 + 80.0 * (h_idx / max(1, len(horizons))), f"Round 1 Conformal (+{hor}m horizon)")
        wspec = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=int(hor), sample_interval_minutes=5.0)
        part = build_partitioned_windows(canonical, wspec)
        vt, vc, purged = split_validation_for_calibration(part.val, calibration_fraction=0.50)
        te = part.test

        # Train 4 architectures (3-seed ensembles for GRU & TCN)
        preds_cal: Dict[str, np.ndarray] = {}
        preds_te: Dict[str, np.ndarray] = {}

        pers = PersistencePredictor().fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
        ridge = RidgeCGMPredictor().fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
        preds_cal[pers.model_id] = pers.predict(vc.X)
        preds_te[pers.model_id] = pers.predict(te.X)
        preds_cal[ridge.model_id] = ridge.predict(vc.X)
        preds_te[ridge.model_id] = ridge.predict(te.X)

        for arch in ("gru", "tcn"):
            mid = f"iints-{arch}-glucose-v1"
            c_list, t_list = [], []
            for s in seeds:
                nm: WindowForecaster = (
                    GRUGlucosePredictor(hidden_size=32, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                    if arch == "gru"
                    else TCNGlucosePredictor(channels=16, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                )
                nm.fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
                c_list.append(nm.predict(vc.X))
                t_list.append(nm.predict(te.X))
            preds_cal[mid] = np.mean(np.vstack(c_list), axis=0)
            preds_te[mid] = np.mean(np.vstack(t_list), axis=0)

        for mid in preds_te:
            method_subj_winkler: Dict[str, pd.DataFrame] = {}
            for meth in methods:
                calibrator = CausalConformalCalibrator(method=meth, alpha=0.10).fit(
                    vc.X,
                    vc.y,
                    preds_cal[mid],
                    subject_ids=vc.subject_ids,
                    origin_ts=vc.origin_ts,
                    target_ts=vc.target_ts,
                )
                lo, hi = calibrator.predict_intervals(
                    te.X,
                    preds_te[mid],
                    y_eval_for_causal_aci=te.y if meth in ("mondrian_causal_aci", "mondrian_hypo_protected_aci") else None,
                    subject_ids=te.subject_ids,
                    origin_ts=te.origin_ts,
                    target_ts=te.target_ts,
                )
                diag = evaluate_interval_calibration(te.y, lo, hi, te.subject_ids, alpha=0.10)
                ev = evaluate_predictions(te, preds_te[mid], model_id=mid, lower_90=lo, upper_90=hi, conformal_alpha=0.10)

                summary_rows.append(
                    {
                        "dataset_id": quality.dataset_id,
                        "is_synthetic": quality.is_synthetic,
                        "horizon_minutes": int(hor),
                        "val_cal_n": len(vc),
                        "val_cal_purged": purged,
                        "test_n": len(te),
                        "model_id": mid,
                        "conformal_method": meth,
                        "mae": ev["pooled"]["mae"],
                        **diag,
                    }
                )
                ps = ev["per_subject"].copy()
                ps["horizon_minutes"] = int(hor)
                ps["conformal_method"] = meth
                subj_rows.extend(ps.to_dict(orient="records"))
                method_subj_winkler[meth] = ps

            # Paired per-subject comparison of Winkler interval score vs symmetric_rate baseline
            ref_ps = method_subj_winkler["symmetric_rate"].set_index("subject_id")
            for cand_m in (
                "asymmetric_level_rate",
                "mondrian_origin_asymmetric",
                "mondrian_causal_aci",
                "mondrian_hypo_protected_aci",
            ):
                cand_ps = method_subj_winkler[cand_m].set_index("subject_id").loc[ref_ps.index]
                fake_ref = {"model_id": "symmetric_rate", "per_subject": ref_ps.reset_index()[["subject_id", "n_samples", "winkler_interval_score", "rmse"]].rename(columns={"winkler_interval_score": "mae"})}
                fake_cand = {"model_id": cand_m, "per_subject": cand_ps.reset_index()[["subject_id", "n_samples", "winkler_interval_score", "rmse"]].rename(columns={"winkler_interval_score": "mae"})}
                comp = compare_models_by_subject(fake_ref, fake_cand)
                paired_winkler_rows.append(
                    {
                        "horizon_minutes": int(hor),
                        "model_id": mid,
                        "reference_conformal": "symmetric_rate",
                        "candidate_conformal": cand_m,
                        "n_subjects": comp["n_subjects"],
                        "mean_delta_winkler": comp["mean_delta_mae"],
                        "hodges_lehmann_delta_winkler": comp["hodges_lehmann_delta"],
                        "ci95_low": comp["ci95_delta_low"],
                        "ci95_high": comp["ci95_delta_high"],
                        "subjects_improved_winkler": comp["subjects_improved"],
                        "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                        "exact_permutation_p_value": comp["exact_permutation_p_value"],
                    }
                )

    sum_df = pd.DataFrame(summary_rows)
    subj_df = pd.DataFrame(subj_rows)
    pw_df = _finalize_paired_df(paired_winkler_rows)
    sum_df.to_csv(out_dir / "round1_conformal_methods_summary.csv", index=False)
    subj_df.to_csv(out_dir / "round1_conformal_by_subject.csv", index=False)
    pw_df.to_csv(out_dir / "round1_winkler_paired_tests.csv", index=False)
    return {
        "round": "round1_conformal_calibration",
        "summary": sum_df.to_dict(orient="records"),
        "winkler_paired_tests": pw_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 2: Multi-Scale SE-Attention TCN (`ATCN`) & Val-Selected Kovatchev Risk Loss
# =============================================================================
def _run_round2_risk_and_atcn(
    canonical: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    summary_rows: List[Dict[str, Any]] = []
    range_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    tuning_rows: List[Dict[str, Any]] = []

    kov_grid = (0.0, 0.25, 0.45)

    for h_idx, hor in enumerate(horizons):
        if progress:
            progress(10.0 + 80.0 * (h_idx / max(1, len(horizons))), f"Round 2 ATCN & Kovatchev Risk Loss (+{hor}m)")
        wspec = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=int(hor), sample_interval_minutes=5.0)
        part = build_partitioned_windows(canonical, wspec)
        vt, vc, _ = split_validation_for_calibration(part.val, calibration_fraction=0.50)
        te = part.test

        evals_h: Dict[str, Dict[str, Any]] = {}

        # Baselines & Round 0 neural references
        pers = PersistencePredictor().fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
        ridge = RidgeCGMPredictor().fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
        for bm in (pers, ridge):
            cal = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
                vc.X, vc.y, bm.predict(vc.X), subject_ids=vc.subject_ids, origin_ts=vc.origin_ts, target_ts=vc.target_ts
            )
            pt = bm.predict(te.X)
            lo, hi = cal.predict_intervals(te.X, pt, y_eval_for_causal_aci=te.y, subject_ids=te.subject_ids, origin_ts=te.origin_ts, target_ts=te.target_ts)
            evals_h[bm.model_id] = evaluate_predictions(te, pt, model_id=bm.model_id, lower_90=lo, upper_90=hi)

        for arch in ("gru", "tcn"):
            mid = f"iints-{arch}-glucose-v1"
            c_p, t_p = [], []
            for s in seeds:
                nm: WindowForecaster = (
                    GRUGlucosePredictor(hidden_size=32, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                    if arch == "gru"
                    else TCNGlucosePredictor(channels=16, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                )
                nm.fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
                c_p.append(nm.predict(vc.X))
                t_p.append(nm.predict(te.X))
            ens_c, ens_t = np.mean(np.vstack(c_p), axis=0), np.mean(np.vstack(t_p), axis=0)
            cal = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
                vc.X, vc.y, ens_c, subject_ids=vc.subject_ids, origin_ts=vc.origin_ts, target_ts=vc.target_ts
            )
            lo, hi = cal.predict_intervals(te.X, ens_t, y_eval_for_causal_aci=te.y, subject_ids=te.subject_ids, origin_ts=te.origin_ts, target_ts=te.target_ts)
            evals_h[mid] = evaluate_predictions(te, ens_t, model_id=mid, lower_90=lo, upper_90=hi)

        # Select optimal nonzero Kovatchev weight strictly on val_tune Risk-RMSE (never touching test!)
        best_lam = 0.25
        best_vt_risk = float("inf")
        for cand_lam in (0.25, 0.45):
            probe_m = CausalAttentionTCNPredictor(
                channels=24, kovatchev_loss_weight=cand_lam, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(seeds[0]), device=device
            ).fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
            vt_ev = evaluate_predictions(vt, probe_m.predict(vt.X), model_id="probe")
            vt_risk = float(vt_ev["pooled"]["risk_space_rmse"])
            tuning_rows.append(
                {
                    "horizon_minutes": int(hor),
                    "kovatchev_loss_weight": cand_lam,
                    "val_tune_mae": vt_ev["pooled"]["mae"],
                    "val_tune_risk_rmse": vt_risk,
                }
            )
            if vt_risk < best_vt_risk:
                best_vt_risk = vt_risk
                best_lam = cand_lam

        # Train 3-seed ATCN (standard Huber lam=0.0) AND 3-seed ATCN (val_tune-selected Kovatchev Risk Loss)
        for variant_id, lam_val in (
            ("iints-atcn-huber-v1", 0.0),
            ("iints-atcn-kovatchev-v1", best_lam),
        ):
            c_p, t_p = [], []
            n_params = 0
            for s in seeds:
                am = CausalAttentionTCNPredictor(
                    channels=24,
                    kovatchev_loss_weight=lam_val,
                    learning_rate=lr,
                    batch_size=batch_size,
                    max_epochs=epochs,
                    seed=int(s),
                    device=device,
                    model_id=f"{variant_id}-seed{int(s)}",
                ).fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
                n_params = count_forecaster_parameters(am)
                c_p.append(am.predict(vc.X))
                t_p.append(am.predict(te.X))
            ens_c, ens_t = np.mean(np.vstack(c_p), axis=0), np.mean(np.vstack(t_p), axis=0)
            cal = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
                vc.X, vc.y, ens_c, subject_ids=vc.subject_ids, origin_ts=vc.origin_ts, target_ts=vc.target_ts
            )
            lo, hi = cal.predict_intervals(te.X, ens_t, y_eval_for_causal_aci=te.y, subject_ids=te.subject_ids, origin_ts=te.origin_ts, target_ts=te.target_ts)
            ev = evaluate_predictions(te, ens_t, model_id=variant_id, lower_90=lo, upper_90=hi)
            ev["pooled"]["n_parameters"] = n_params
            ev["pooled"]["selected_kovatchev_weight"] = lam_val
            evals_h[variant_id] = ev

        for mid, ev in evals_h.items():
            hypo_sub = ev["by_glycemic_range"][ev["by_glycemic_range"]["glycemic_range"] == "hypo"]
            hypo_mae = float(hypo_sub["mae"].iloc[0]) if not hypo_sub.empty else float("nan")
            summary_rows.append(
                {
                    "dataset_id": quality.dataset_id,
                    "is_synthetic": quality.is_synthetic,
                    "horizon_minutes": int(hor),
                    "model_id": mid,
                    "hypo_lt70_mae": hypo_mae,
                    **ev["pooled"],
                    **ev["subject_distribution"],
                }
            )
            rg = ev["by_glycemic_range"].copy()
            rg["horizon_minutes"] = int(hor)
            range_rows.extend(rg.to_dict(orient="records"))

        for ref_id, cand_id in (
            ("iints-tcn-glucose-v1", "iints-atcn-huber-v1"),
            ("iints-tcn-glucose-v1", "iints-atcn-kovatchev-v1"),
            ("iints-atcn-huber-v1", "iints-atcn-kovatchev-v1"),
            ("iints-gru-glucose-v1", "iints-atcn-huber-v1"),
        ):
            comp = compare_models_by_subject(evals_h[ref_id], evals_h[cand_id])
            paired_rows.append(
                {
                    "horizon_minutes": int(hor),
                    "reference_model": ref_id,
                    "candidate_model": cand_id,
                    "n_subjects": comp["n_subjects"],
                    "mean_delta_mae": comp["mean_delta_mae"],
                    "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                    "ci95_low": comp["ci95_delta_low"],
                    "ci95_high": comp["ci95_delta_high"],
                    "subjects_improved": comp["subjects_improved"],
                    "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                    "exact_permutation_p_value": comp["exact_permutation_p_value"],
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    rg_df = pd.DataFrame(range_rows)
    pr_df = _finalize_paired_df(paired_rows)
    tn_df = pd.DataFrame(tuning_rows)
    sum_df.to_csv(out_dir / "round2_atcn_and_risk_summary.csv", index=False)
    rg_df.to_csv(out_dir / "round2_by_glycemic_range.csv", index=False)
    pr_df.to_csv(out_dir / "round2_paired_tests.csv", index=False)
    tn_df.to_csv(out_dir / "round2_val_tune_kovatchev_selection.csv", index=False)
    return {
        "round": "round2_risk_loss_and_atcn",
        "summary": sum_df.to_dict(orient="records"),
        "paired_tests": pr_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 3: Physiological PK/PD Multivariate Ablation (`CGM` + `IOB` + `COB` + `Circadian`)
# =============================================================================
def _run_round3_multivariate_pkpd(
    canonical_mv: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    tiers: List[Tuple[str, Tuple[str, ...]]] = [
        ("T0_cgm_only", ()),
        ("T1_cgm_circadian", ("circadian_sin", "circadian_cos")),
        ("T2_cgm_insulin_pk", ("iob_units", "insulin_activity")),
        (
            "T3_cgm_full_pkpd",
            ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos"),
        ),
    ]

    summary_rows: List[Dict[str, Any]] = []
    range_rows: List[Dict[str, Any]] = []
    paired_ablation_rows: List[Dict[str, Any]] = []

    for h_idx, hor in enumerate(horizons):
        if progress:
            progress(8.0 + 84.0 * (h_idx / max(1, len(horizons))), f"Round 3 Multivariate PK/PD Ablation (+{hor}m)")
        wspec = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=int(hor), sample_interval_minutes=5.0)

        tier_parts: Dict[str, PartitionedWindowDataset] = {}
        for t_name, cols in tiers:
            part_t, _ = build_multivariate_partitioned_windows(canonical_mv, cols, wspec, standardize_exogenous=True)
            tier_parts[t_name] = part_t

        # Guarantee 100% identical (subject_id, origin_ts) test moments across all 4 feature tiers!
        matched_tests = intersect_common_origin_splits({t_name: tier_parts[t_name].test for t_name, _ in tiers})

        tier_evals: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for t_name, cols in tiers:
            part_t = tier_parts[t_name]
            vt, vc, _ = split_validation_for_calibration(part_t.val, calibration_fraction=0.50)
            te_m = matched_tests[t_name]

            # SVD-Ridge (linear multivariate control)
            ridge = RidgeCGMPredictor(model_id=f"ridge-{t_name}").fit(part_t.train_fit.X, part_t.train_fit.y, vt.X, vt.y)
            r_pt = ridge.predict(te_m.X)
            r_cal = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
                vc.X, vc.y, ridge.predict(vc.X), subject_ids=vc.subject_ids, origin_ts=vc.origin_ts, target_ts=vc.target_ts
            )
            r_lo, r_hi = r_cal.predict_intervals(te_m.X, r_pt, y_eval_for_causal_aci=te_m.y, subject_ids=te_m.subject_ids, origin_ts=te_m.origin_ts, target_ts=te_m.target_ts)
            tier_evals[(t_name, "ridge")] = evaluate_predictions(te_m, r_pt, model_id="ridge", lower_90=r_lo, upper_90=r_hi)

            # 3-seed GRU, TCN, and SE-Attention ATCN
            for arch in ("gru", "tcn", "atcn"):
                c_p, t_p = [], []
                for s in seeds:
                    if arch == "gru":
                        nm: WindowForecaster = GRUGlucosePredictor(hidden_size=32, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                    elif arch == "tcn":
                        nm = TCNGlucosePredictor(channels=16, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                    else:
                        nm = CausalAttentionTCNPredictor(channels=24, kovatchev_loss_weight=0.25, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device)
                    nm.fit(part_t.train_fit.X, part_t.train_fit.y, vt.X, vt.y)
                    c_p.append(nm.predict(vc.X))
                    t_p.append(nm.predict(te_m.X))
                ens_c, ens_t = np.mean(np.vstack(c_p), axis=0), np.mean(np.vstack(t_p), axis=0)
                cal = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
                    vc.X, vc.y, ens_c, subject_ids=vc.subject_ids, origin_ts=vc.origin_ts, target_ts=vc.target_ts
                )
                lo, hi = cal.predict_intervals(te_m.X, ens_t, y_eval_for_causal_aci=te_m.y, subject_ids=te_m.subject_ids, origin_ts=te_m.origin_ts, target_ts=te_m.target_ts)
                tier_evals[(t_name, arch)] = evaluate_predictions(te_m, ens_t, model_id=arch, lower_90=lo, upper_90=hi)

            for arch in ("ridge", "gru", "tcn", "atcn"):
                ev = tier_evals[(t_name, arch)]
                hypo_sub = ev["by_glycemic_range"][ev["by_glycemic_range"]["glycemic_range"] == "hypo"]
                hypo_mae = float(hypo_sub["mae"].iloc[0]) if not hypo_sub.empty else float("nan")
                summary_rows.append(
                    {
                        "dataset_id": quality.dataset_id,
                        "is_synthetic": quality.is_synthetic,
                        "horizon_minutes": int(hor),
                        "feature_tier": t_name,
                        "n_channels": 1 + len(cols),
                        "architecture": arch,
                        "matched_n_samples": len(te_m),
                        "hypo_lt70_mae": hypo_mae,
                        **ev["pooled"],
                        **ev["subject_distribution"],
                    }
                )
                rg = ev["by_glycemic_range"].copy()
                rg["horizon_minutes"] = int(hor)
                rg["feature_tier"] = t_name
                rg["architecture"] = arch
                range_rows.extend(rg.to_dict(orient="records"))

        # Within-architecture paired tests: every physiological tier vs T0_cgm_only on identical test timestamps!
        for arch in ("ridge", "gru", "tcn", "atcn"):
            for cand_tier in ("T1_cgm_circadian", "T2_cgm_insulin_pk", "T3_cgm_full_pkpd"):
                comp = compare_models_by_subject(tier_evals[("T0_cgm_only", arch)], tier_evals[(cand_tier, arch)])
                paired_ablation_rows.append(
                    {
                        "horizon_minutes": int(hor),
                        "architecture": arch,
                        "reference_tier": "T0_cgm_only",
                        "candidate_tier": cand_tier,
                        "n_subjects": comp["n_subjects"],
                        "mean_delta_mae": comp["mean_delta_mae"],
                        "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                        "ci95_low": comp["ci95_delta_low"],
                        "ci95_high": comp["ci95_delta_high"],
                        "subjects_improved": comp["subjects_improved"],
                        "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                        "exact_permutation_p_value": comp["exact_permutation_p_value"],
                    }
                )

    sum_df = pd.DataFrame(summary_rows)
    rg_df = pd.DataFrame(range_rows)
    pa_df = _finalize_paired_df(paired_ablation_rows)
    sum_df.to_csv(out_dir / "round3_pkpd_ablation_summary.csv", index=False)
    rg_df.to_csv(out_dir / "round3_pkpd_by_glycemic_range.csv", index=False)
    pa_df.to_csv(out_dir / "round3_pkpd_paired_tests.csv", index=False)
    return {
        "round": "round3_multivariate_pkpd_ablation",
        "summary": sum_df.to_dict(orient="records"),
        "paired_tests": pa_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 4: Population vs Chronological Per-Participant Personalization
# =============================================================================
def _fit_subject_residual_ridge(
    X_tr: np.ndarray,
    res_tr: np.ndarray,
    X_va: np.ndarray,
    res_va: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Fit L2-shrinkage residual corrector strictly on subject's `train_fit`, gated by `val_tune`."""
    g_tr = X_tr.reshape(len(X_tr), -1)
    g_va = X_va.reshape(len(X_va), -1)
    m = np.mean(g_tr, axis=0)
    s = np.where(np.std(g_tr, axis=0) > 1e-6, np.std(g_tr, axis=0), 1.0)
    z_tr = (g_tr - m[None, :]) / s[None, :]
    z_va = (g_va - m[None, :]) / s[None, :]

    zero_mae = float(np.mean(np.abs(res_va)))
    best_mae = zero_mae
    best_b0 = 0.0
    best_w = np.zeros(z_tr.shape[1], dtype=np.float64)

    design = np.column_stack([np.ones(len(z_tr)), z_tr])
    eye = np.eye(design.shape[1])
    eye[0, 0] = 0.0  # mild or unpenalized bias shift check
    xtx = design.T @ design
    xty = design.T @ res_tr

    for lam in (50.0, 200.0, 1000.0, 5000.0):
        reg = lam * np.eye(design.shape[1])
        reg[0, 0] = 0.1 * lam
        theta = np.linalg.solve(xtx + reg, xty)
        pred_r = theta[0] + z_va @ theta[1:]
        cand_mae = float(np.mean(np.abs(res_va - pred_r)))
        if cand_mae < best_mae - 1e-4:
            best_mae = cand_mae
            best_b0 = float(theta[0])
            best_w = theta[1:] / s
            best_b0 = float(theta[0] - np.dot(m, best_w))
    return best_b0, best_w


def _run_round4_personalization(
    canonical_mv: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    summary_rows: List[Dict[str, Any]] = []
    per_subj_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    for h_idx, hor in enumerate(horizons):
        if progress:
            progress(10.0 + 80.0 * (h_idx / max(1, len(horizons))), f"Round 4 Personalization (+{hor}m)")
        wspec = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=int(hor), sample_interval_minutes=5.0)

        for modality, cols in (("cgm_only", ()), ("full_pkpd", pkpd_cols)):
            part, _ = build_multivariate_partitioned_windows(canonical_mv, cols, wspec, standardize_exogenous=True)
            vt, vc, _ = split_validation_for_calibration(part.val, calibration_fraction=0.50)
            te = part.test

            # 1. Population 3-seed ATCN
            pop_models: List[CausalAttentionTCNPredictor] = []
            for s in seeds:
                pm = CausalAttentionTCNPredictor(
                    channels=24, kovatchev_loss_weight=0.25, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device
                ).fit(part.train_fit.X, part.train_fit.y, vt.X, vt.y)
                pop_models.append(pm)

            pop_cal_pred = np.mean(np.vstack([m.predict(vc.X) for m in pop_models]), axis=0)
            pop_te_pred = np.mean(np.vstack([m.predict(te.X) for m in pop_models]), axis=0)

            # 2. Personalized Residual-Ridge & 3. Personalized L2-Anchored Fine-Tuning per Subject
            rr_cal_pred = pop_cal_pred.copy()
            rr_te_pred = pop_te_pred.copy()
            ft_cal_pred = pop_cal_pred.copy()
            ft_te_pred = pop_te_pred.copy()

            pop_tr_pred = np.mean(np.vstack([m.predict(part.train_fit.X) for m in pop_models]), axis=0)
            pop_vt_pred = np.mean(np.vstack([m.predict(vt.X) for m in pop_models]), axis=0)

            for sid in sorted(set(te.subject_ids.tolist())):
                m_tr = part.train_fit.subject_ids == sid
                m_vt = vt.subject_ids == sid
                m_vc = vc.subject_ids == sid
                m_te = te.subject_ids == sid
                if np.sum(m_tr) < 32 or np.sum(m_vt) < 16:
                    continue

                # Mode B: Residual Ridge on subject's train_fit, gated on subject's val_tune
                b0_s, w_s = _fit_subject_residual_ridge(
                    part.train_fit.X[m_tr],
                    part.train_fit.y[m_tr] - pop_tr_pred[m_tr],
                    vt.X[m_vt],
                    vt.y[m_vt] - pop_vt_pred[m_vt],
                )
                if np.any(m_vc):
                    rr_cal_pred[m_vc] = np.clip(pop_cal_pred[m_vc] + b0_s + vc.X[m_vc].reshape(int(np.sum(m_vc)), -1) @ w_s, 20.0, 600.0)
                rr_te_pred[m_te] = np.clip(pop_te_pred[m_te] + b0_s + te.X[m_te].reshape(int(np.sum(m_te)), -1) @ w_s, 20.0, 600.0)

                # Mode C: L2-Anchored Proximal Fine-Tuning across seeds, gated strictly on subject's val_tune
                ft_c_seeds, ft_t_seeds = [], []
                for pm in pop_models:
                    sm = pm.finetune_for_subject(
                        part.train_fit.X[m_tr],
                        part.train_fit.y[m_tr],
                        vt.X[m_vt],
                        vt.y[m_vt],
                        lr=3e-4,
                        max_epochs=12,
                        anchor_mu=0.02,
                    )
                    if np.any(m_vc):
                        ft_c_seeds.append(sm.predict(vc.X[m_vc]))
                    ft_t_seeds.append(sm.predict(te.X[m_te]))
                if np.any(m_vc) and ft_c_seeds:
                    ft_cal_pred[m_vc] = np.mean(np.vstack(ft_c_seeds), axis=0)
                ft_te_pred[m_te] = np.mean(np.vstack(ft_t_seeds), axis=0)

            mode_evals: Dict[str, Dict[str, Any]] = {}
            for mode_name, c_pred, t_pred in (
                ("population_atcn", pop_cal_pred, pop_te_pred),
                ("personalized_residual_ridge", rr_cal_pred, rr_te_pred),
                ("personalized_l2_finetune", ft_cal_pred, ft_te_pred),
            ):
                cal = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
                    vc.X, vc.y, c_pred, subject_ids=vc.subject_ids, origin_ts=vc.origin_ts, target_ts=vc.target_ts
                )
                lo, hi = cal.predict_intervals(te.X, t_pred, y_eval_for_causal_aci=te.y, subject_ids=te.subject_ids, origin_ts=te.origin_ts, target_ts=te.target_ts)
                ev = evaluate_predictions(te, t_pred, model_id=f"{modality}_{mode_name}", lower_90=lo, upper_90=hi)
                mode_evals[mode_name] = ev

                summary_rows.append(
                    {
                        "dataset_id": quality.dataset_id,
                        "is_synthetic": quality.is_synthetic,
                        "horizon_minutes": int(hor),
                        "modality": modality,
                        "personalization_mode": mode_name,
                        **ev["pooled"],
                        **ev["subject_distribution"],
                    }
                )
                ps = ev["per_subject"].copy()
                ps["horizon_minutes"] = int(hor)
                ps["modality"] = modality
                ps["personalization_mode"] = mode_name
                per_subj_rows.extend(ps.to_dict(orient="records"))

            for cand_mode in ("personalized_residual_ridge", "personalized_l2_finetune"):
                comp = compare_models_by_subject(mode_evals["population_atcn"], mode_evals[cand_mode])
                paired_rows.append(
                    {
                        "horizon_minutes": int(hor),
                        "modality": modality,
                        "reference_mode": "population_atcn",
                        "candidate_mode": cand_mode,
                        "n_subjects": comp["n_subjects"],
                        "mean_delta_mae": comp["mean_delta_mae"],
                        "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                        "ci95_low": comp["ci95_delta_low"],
                        "ci95_high": comp["ci95_delta_high"],
                        "subjects_improved": comp["subjects_improved"],
                        "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                        "exact_permutation_p_value": comp["exact_permutation_p_value"],
                    }
                )

    sum_df = pd.DataFrame(summary_rows)
    ps_df = pd.DataFrame(per_subj_rows)
    pr_df = _finalize_paired_df(paired_rows)
    sum_df.to_csv(out_dir / "round4_personalization_summary.csv", index=False)
    ps_df.to_csv(out_dir / "round4_personalization_by_subject.csv", index=False)
    pr_df.to_csv(out_dir / "round4_personalization_paired_tests.csv", index=False)
    return {
        "round": "round4_patient_personalization",
        "summary": sum_df.to_dict(orient="records"),
        "paired_tests": pr_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 5: Real-Data CGM Fault Robustness & Native TensorRT 10.3 FP16 Study
# =============================================================================
def _augment_training_with_cgm_faults(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Create causal dropout + noise augmented training set strictly from `train_fit`."""
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    idx_drop15 = rng.choice(n, size=max(8, n // 4), replace=False)
    idx_noise = rng.choice(n, size=max(8, n // 4), replace=False)
    x_d15, _ = perturb_windows(X_tr[idx_drop15], PerturbationSpec("aug_d15", "dropout_locf", 15.0, "locf_imputed"), seed=seed)
    x_ns, _ = perturb_windows(X_tr[idx_noise], PerturbationSpec("aug_n8", "sensor_noise", 8.0, "degraded"), seed=seed + 1)
    return np.concatenate([X_tr, x_d15, x_ns], axis=0), np.concatenate([y_tr, y_tr[idx_drop15], y_tr[idx_noise]], axis=0)


def _measure_trtexec_fp16(onnx_path: Path, plan_path: Path) -> Dict[str, Any]:
    trtexec = Path("/usr/src/tensorrt/bin/trtexec")
    if not trtexec.is_file():
        return {"trt_compiled": False, "plan_kb": None, "trt_gpu_median_ms": None, "trt_e2e_median_ms": None, "trt_e2e_p99_ms": None}
    proc = subprocess.run(
        [str(trtexec), f"--onnx={onnx_path}", f"--saveEngine={plan_path}", "--fp16", "--warmUp=200", "--iterations=500"],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m_gpu = re.search(r"GPU Compute Time:.*median\s*=\s*([0-9.]+)\s*ms", txt)
    m_e2e = re.search(r"Latency:.*median\s*=\s*([0-9.]+)\s*ms.*percentile\(99%\)\s*=\s*([0-9.]+)\s*ms", txt)
    return {
        "trt_compiled": proc.returncode == 0 and plan_path.is_file(),
        "plan_kb": round(plan_path.stat().st_size / 1024.0, 2) if plan_path.is_file() else None,
        "trt_gpu_median_ms": float(m_gpu.group(1)) if m_gpu else None,
        "trt_e2e_median_ms": float(m_e2e.group(1)) if m_e2e else None,
        "trt_e2e_p99_ms": float(m_e2e.group(2)) if m_e2e else None,
    }


def _run_round5_robustness_and_trt(
    canonical_mv: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    wspec = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=30, sample_interval_minutes=5.0)

    if progress:
        progress(12.0, "Round 5: Building matched univariate & multivariate +30m OhioT1DM splits")
    part_uni, _ = build_multivariate_partitioned_windows(canonical_mv, (), wspec, standardize_exogenous=False)
    part_mv, _ = build_multivariate_partitioned_windows(canonical_mv, pkpd_cols, wspec, standardize_exogenous=True)
    # Squeeze univariate to 2D so Persistence/Ridge/GRU/TCN match standard 2D signature
    uni_tr_X = part_uni.train_fit.X[:, :, 0]
    vt_u_raw, _, _ = split_validation_for_calibration(part_uni.val, calibration_fraction=0.50)
    vt_m, _, _ = split_validation_for_calibration(part_mv.val, calibration_fraction=0.50)
    vt_u_X = vt_u_raw.X[:, :, 0]

    matched = intersect_common_origin_splits({"uni": part_uni.test, "mv": part_mv.test})
    te_uni = SplitWindows(matched["uni"].X[:, :, 0], matched["uni"].y, matched["uni"].subject_ids, matched["uni"].window_start_ts, matched["uni"].origin_ts, matched["uni"].target_ts)
    te_mv = matched["mv"]

    if progress:
        progress(25.0, "Round 5: Training standard, fault-augmented & PK/PD models on OhioT1DM")
    s0 = int(seeds[0])
    models_uni: Dict[str, WindowForecaster] = {
        "iints-persistence-glucose-v1": PersistencePredictor().fit(uni_tr_X, part_uni.train_fit.y, vt_u_X, vt_u_raw.y),
        "iints-ridge-glucose-v1": RidgeCGMPredictor().fit(uni_tr_X, part_uni.train_fit.y, vt_u_X, vt_u_raw.y),
        "iints-gru-glucose-v1": GRUGlucosePredictor(hidden_size=32, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=s0, device=device).fit(uni_tr_X, part_uni.train_fit.y, vt_u_X, vt_u_raw.y),
        "iints-tcn-glucose-v1": TCNGlucosePredictor(channels=16, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=s0, device=device).fit(uni_tr_X, part_uni.train_fit.y, vt_u_X, vt_u_raw.y),
        "iints-atcn-uni-v1": CausalAttentionTCNPredictor(channels=24, kovatchev_loss_weight=0.25, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=s0, device=device, model_id="iints-atcn-uni-v1").fit(uni_tr_X, part_uni.train_fit.y, vt_u_X, vt_u_raw.y),
    }

    # Fault-augmented univariate ATCN (trained with causal dropout + sensor noise strictly on train_fit!)
    aug_uni_X, aug_uni_y = _augment_training_with_cgm_faults(uni_tr_X, part_uni.train_fit.y, seed=s0)
    models_uni["iints-atcn-fault-aug-uni-v1"] = CausalAttentionTCNPredictor(
        channels=24, kovatchev_loss_weight=0.25, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=s0, device=device, model_id="iints-atcn-fault-aug-uni-v1"
    ).fit(aug_uni_X, aug_uni_y, vt_u_X, vt_u_raw.y)

    # Multivariate PK/PD ATCN & Fault-Augmented PK/PD ATCN
    atcn_mv = CausalAttentionTCNPredictor(
        channels=24, kovatchev_loss_weight=0.25, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=s0, device=device, model_id="iints-atcn-pkpd-v1"
    ).fit(part_mv.train_fit.X, part_mv.train_fit.y, vt_m.X, vt_m.y)
    aug_mv_X, aug_mv_y = _augment_training_with_cgm_faults(part_mv.train_fit.X, part_mv.train_fit.y, seed=s0)
    atcn_mv_aug = CausalAttentionTCNPredictor(
        channels=24, kovatchev_loss_weight=0.25, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=s0, device=device, model_id="iints-atcn-pkpd-fault-aug-v1"
    ).fit(aug_mv_X, aug_mv_y, vt_m.X, vt_m.y)

    if progress:
        progress(55.0, "Round 5: Evaluating 10-condition CGM fault robustness across univariate & PK/PD models")
    rob_uni = run_cgm_robustness_benchmark(
        te_uni, models_uni, conditions=DEFAULT_ROBUSTNESS_CONDITIONS, is_synthetic=quality.is_synthetic, dataset_id=quality.dataset_id
    )
    rob_mv = run_cgm_robustness_benchmark(
        te_mv,
        {"iints-atcn-pkpd-v1": atcn_mv, "iints-atcn-pkpd-fault-aug-v1": atcn_mv_aug},
        conditions=DEFAULT_ROBUSTNESS_CONDITIONS,
        is_synthetic=quality.is_synthetic,
        dataset_id=quality.dataset_id,
    )

    comb_summary = pd.concat([rob_uni["condition_summary"], rob_mv["condition_summary"]], ignore_index=True)
    comb_deg = pd.concat([rob_uni["paired_degradation"], rob_mv["paired_degradation"]], ignore_index=True)
    comb_summary.to_csv(out_dir / "round5_fault_robustness_summary.csv", index=False)
    comb_deg.to_csv(out_dir / "round5_fault_paired_degradation.csv", index=False)

    if progress:
        progress(78.0, "Round 5: Exporting ONNX opset-17 & compiling native TensorRT 10.3 FP16 .plan engines")
    edge_dir = out_dir / "edge_trt_fp16"
    edge_dir.mkdir(parents=True, exist_ok=True)
    trt_rows: List[Dict[str, Any]] = []

    bench_targets: List[Tuple[WindowForecaster, np.ndarray, int]] = [
        (models_uni["iints-persistence-glucose-v1"], te_uni.X[:128], 1),
        (models_uni["iints-ridge-glucose-v1"], te_uni.X[:128], 1),
        (models_uni["iints-gru-glucose-v1"], te_uni.X[:128], 1),
        (models_uni["iints-tcn-glucose-v1"], te_uni.X[:128], 1),
        (models_uni["iints-atcn-uni-v1"], te_uni.X[:128], 1),
        (atcn_mv, te_mv.X[:128], te_mv.X.shape[2]),
    ]
    for m_obj, ref_win, n_ch in bench_targets:
        exp = export_model_for_edge(
            m_obj,
            edge_dir,
            input_length=12,
            n_channels=n_ch,
            prediction_horizon_minutes=30,
            reference_windows=ref_win[:64],
            use_tensorrt_ep=False,
        )
        bench = benchmark_edge_inference(
            exp.get("artifact") or exp["edge_bundle_path"],
            sample_windows=ref_win,
            n_warmup=30,
            n_runs=300,
            output_json_path=edge_dir / f"{m_obj.model_id}_ort_bench.json",
        )
        onnx_p = Path(exp["onnx_path"]) if exp.get("onnx_path") is not None else None
        trt_m = {"trt_compiled": False, "plan_kb": None, "trt_gpu_median_ms": None, "trt_e2e_median_ms": None, "trt_e2e_p99_ms": None}
        if onnx_p and onnx_p.is_file():
            trt_m = _measure_trtexec_fp16(onnx_p, onnx_p.with_suffix(".fp16.plan"))

        trt_rows.append(
            {
                "model_id": m_obj.model_id,
                "architecture": m_obj.architecture,
                "n_channels": n_ch,
                "n_parameters": count_forecaster_parameters(m_obj),
                "onnx_kb": round(onnx_p.stat().st_size / 1024.0, 2) if (onnx_p and onnx_p.is_file()) else 0.0,
                "max_parity_diff_mgdl": exp["parity"]["max_abs_diff_mgdl"],
                "parity_passed": exp["parity"]["passed"],
                "ort_runtime": bench["runtime"],
                "ort_p50_ms": bench["median_latency_ms"],
                "ort_p99_ms": bench["p99_latency_ms"],
                "mean_vdd_in_mw": bench["telemetry"].get("mean_vdd_in_mw"),
                "ort_energy_mj": bench["energy_per_prediction_mj"],
                **trt_m,
            }
        )

    trt_df = pd.DataFrame(trt_rows)
    trt_df.to_csv(out_dir / "round5_tensorrt_fp16_benchmark.csv", index=False)
    return {
        "round": "round5_real_fault_robustness_and_trt_fp16",
        "fault_summary": comb_summary.to_dict(orient="records"),
        "tensorrt_benchmarks": trt_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 6: Non-Crossing Quantile-TCN, Lag-Safe CQR & Pre-Emptive Hypo Alerts
# =============================================================================
def _run_round6_quantile_cqr_and_hypo_alert(
    canonical: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    from scipy.special import ndtr

    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    summary_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    for h_idx, hor in enumerate(horizons):
        if progress:
            progress(10.0 + 82.0 * (h_idx / max(1, len(horizons))), f"Round 6 Quantile-CQR & Hypo Alert (+{hor}m)")
        wspec = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=int(hor), sample_interval_minutes=5.0)
        part_uni, _ = build_multivariate_partitioned_windows(canonical, (), wspec, standardize_exogenous=True)
        part_pkpd, _ = build_multivariate_partitioned_windows(canonical, pkpd_cols, wspec, standardize_exogenous=True)

        matched_te = intersect_common_origin_splits({"uni": part_uni.test, "pkpd": part_pkpd.test})
        te_uni = matched_te["uni"]
        te_pkpd = matched_te["pkpd"]

        vt_uni, vc_uni, purged = split_validation_for_calibration(part_uni.val, calibration_fraction=0.50)
        vt_pkpd, vc_pkpd, _ = split_validation_for_calibration(part_pkpd.val, calibration_fraction=0.50)

        # 1. Standard symmetric-loss Causal TCN ensemble (3 seeds, CGM-only)
        tcn_cal_list, tcn_te_list = [], []
        for s in seeds:
            m_tcn = TCNGlucosePredictor(
                channels=16, learning_rate=lr, batch_size=batch_size, max_epochs=epochs, seed=int(s), device=device
            ).fit(part_uni.train_fit.X, part_uni.train_fit.y, vt_uni.X, vt_uni.y)
            tcn_cal_list.append(m_tcn.predict(vc_uni.X))
            tcn_te_list.append(m_tcn.predict(te_uni.X))
        tcn_cal = np.mean(np.vstack(tcn_cal_list), axis=0)
        tcn_te = np.mean(np.vstack(tcn_te_list), axis=0)
        res_sd = float(max(4.0, np.std(vc_uni.y - tcn_cal)))
        tcn_hypo_prob = ndtr((70.0 - tcn_te) / res_sd)

        # 2. Univariate Non-Crossing 7-Quantile SE-TCN ensemble (3 seeds, CGM-only)
        q_cal_list, q_te_list, p_hypo_list = [], [], []
        for s in seeds:
            m_q = QuantileCQRTCNPredictor(
                channels=24, learning_rate=lr, batch_size=min(batch_size, 512), max_epochs=epochs, seed=int(s), device=device
            ).fit(part_uni.train_fit.X, part_uni.train_fit.y, vt_uni.X, vt_uni.y)
            qt_s = m_q.predict_quantiles(te_uni.X)
            q_cal_list.append(m_q.predict_quantiles(vc_uni.X))
            q_te_list.append(qt_s)
            p_hypo_list.append(QuantileCQRTCNPredictor.hypo_probability_from_quantiles(qt_s, threshold_mgdl=70.0))
        q_cal = np.mean(np.stack(q_cal_list, axis=0), axis=0)
        q_te = np.mean(np.stack(q_te_list, axis=0), axis=0)
        q_hypo_prob = np.mean(np.vstack(p_hypo_list), axis=0)
        q_med_te = q_te[:, 3]
        q_kov_te = QuantileCQRTCNPredictor._kovatchev_mix_from_quantiles(q_te, risk_aversion=1.0)

        # 3. Full Causal PK/PD 7-Channel Non-Crossing 7-Quantile SE-TCN ensemble (3 seeds)
        qp_cal_list, qp_te_list, pp_hypo_list = [], [], []
        for s in seeds:
            m_qp = QuantileCQRTCNPredictor(
                channels=24,
                learning_rate=lr,
                batch_size=min(batch_size, 512),
                max_epochs=epochs,
                seed=int(s),
                device=device,
                model_id="iints-qctcn-pkpd-glucose-v1",
            ).fit(part_pkpd.train_fit.X, part_pkpd.train_fit.y, vt_pkpd.X, vt_pkpd.y)
            qpt_s = m_qp.predict_quantiles(te_pkpd.X)
            qp_cal_list.append(m_qp.predict_quantiles(vc_pkpd.X))
            qp_te_list.append(qpt_s)
            pp_hypo_list.append(QuantileCQRTCNPredictor.hypo_probability_from_quantiles(qpt_s, threshold_mgdl=70.0))
        qp_cal = np.mean(np.stack(qp_cal_list, axis=0), axis=0)
        qp_te = np.mean(np.stack(qp_te_list, axis=0), axis=0)
        qp_hypo_prob = np.mean(np.vstack(pp_hypo_list), axis=0)
        qp_med_te = qp_te[:, 3]
        qp_kov_te = QuantileCQRTCNPredictor._kovatchev_mix_from_quantiles(qp_te, risk_aversion=1.0)

        # Calibrators strictly fitted on val_cal
        cal_aci = CausalConformalCalibrator("mondrian_causal_aci", alpha=0.10).fit(
            vc_uni.X, vc_uni.y, tcn_cal, subject_ids=vc_uni.subject_ids, origin_ts=vc_uni.origin_ts, target_ts=vc_uni.target_ts
        )
        lo_aci, hi_aci = cal_aci.predict_intervals(
            te_uni.X, tcn_te, y_eval_for_causal_aci=te_uni.y, subject_ids=te_uni.subject_ids, origin_ts=te_uni.origin_ts, target_ts=te_uni.target_ts
        )

        cal_hp = CausalConformalCalibrator("mondrian_hypo_protected_aci", alpha=0.10).fit(
            vc_uni.X, vc_uni.y, tcn_cal, subject_ids=vc_uni.subject_ids, origin_ts=vc_uni.origin_ts, target_ts=vc_uni.target_ts
        )
        lo_hp, hi_hp = cal_hp.predict_intervals(
            te_uni.X, tcn_te, y_eval_for_causal_aci=te_uni.y, subject_ids=te_uni.subject_ids, origin_ts=te_uni.origin_ts, target_ts=te_uni.target_ts
        )

        cal_cqr = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
            q_cal[:, 0], q_cal[:, 6], vc_uni.y, subject_ids=vc_uni.subject_ids, origin_ts=vc_uni.origin_ts, target_ts=vc_uni.target_ts
        )
        lo_cqr, hi_cqr = cal_cqr.predict_intervals(
            q_te[:, 0], q_te[:, 6], y_eval_for_causal_aci=te_uni.y, subject_ids=te_uni.subject_ids, origin_ts=te_uni.origin_ts, target_ts=te_uni.target_ts
        )

        cal_pkpd_cqr = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
            qp_cal[:, 0], qp_cal[:, 6], vc_pkpd.y, subject_ids=vc_pkpd.subject_ids, origin_ts=vc_pkpd.origin_ts, target_ts=vc_pkpd.target_ts
        )
        lo_pkpd_cqr, hi_pkpd_cqr = cal_pkpd_cqr.predict_intervals(
            qp_te[:, 0], qp_te[:, 6], y_eval_for_causal_aci=te_pkpd.y, subject_ids=te_pkpd.subject_ids, origin_ts=te_pkpd.origin_ts, target_ts=te_pkpd.target_ts
        )

        variants = [
            ("tcn_mondrian_aci", te_uni, tcn_te, lo_aci, hi_aci, tcn_hypo_prob),
            ("tcn_hypo_protected_aci", te_uni, tcn_te, lo_hp, hi_hp, tcn_hypo_prob),
            ("qctcn_median_cqr", te_uni, q_med_te, lo_cqr, hi_cqr, q_hypo_prob),
            ("qctcn_kovatchev_bayes_cqr", te_uni, q_kov_te, lo_cqr, hi_cqr, q_hypo_prob),
            ("qctcn_pkpd_median_cqr", te_pkpd, qp_med_te, lo_pkpd_cqr, hi_pkpd_cqr, qp_hypo_prob),
            ("qctcn_pkpd_kovatchev_bayes_cqr", te_pkpd, qp_kov_te, lo_pkpd_cqr, hi_pkpd_cqr, qp_hypo_prob),
        ]

        evals_by_var: Dict[str, Dict[str, Any]] = {}
        for vname, te_ref, y_hat, lo_b, hi_b, p_hypo in variants:
            ev = evaluate_predictions(te_ref, y_hat, model_id=vname, lower_90=lo_b, upper_90=hi_b, conformal_alpha=0.10)
            idiag = evaluate_interval_calibration(te_ref.y, lo_b, hi_b, te_ref.subject_ids, alpha=0.10)
            hdiag = evaluate_hypo_event_detection(te_ref.y, p_hypo, threshold_mgdl=70.0)
            by_r = ev["by_glycemic_range"].set_index("glycemic_range")
            hypo_mae = float(by_r.loc["hypo", "mae"]) if "hypo" in by_r.index else float("nan")
            hypo_bias = float(by_r.loc["hypo", "bias"]) if "hypo" in by_r.index else float("nan")
            hypo_clarke = float(by_r.loc["hypo", "clarke_ab_pct"]) if "hypo" in by_r.index else float("nan")
            evals_by_var[vname] = ev

            summary_rows.append(
                {
                    "dataset_id": quality.dataset_id,
                    "is_synthetic": quality.is_synthetic,
                    "horizon_minutes": int(hor),
                    "matched_n_samples": len(te_ref),
                    "val_cal_purged": purged,
                    "variant": vname,
                    "mae": ev["pooled"]["mae"],
                    "rmse": ev["pooled"]["rmse"],
                    "kovatchev_risk_rmse": ev["pooled"]["risk_space_rmse"],
                    "clarke_ab_pct": ev["pooled"]["clarke_ab_pct"],
                    "hypo_mae": hypo_mae,
                    "hypo_bias": hypo_bias,
                    "hypo_clarke_ab_pct": hypo_clarke,
                    "pooled_coverage_pct": idiag["pooled_coverage_pct"],
                    "lower_miss_pct": idiag["lower_miss_pct"],
                    "upper_miss_pct": idiag["upper_miss_pct"],
                    "hypo_pi_cov_pct": idiag["hypo_cov_pct"],
                    "hyper_pi_cov_pct": idiag["hyper_cov_pct"],
                    "mean_width_mgdl": idiag["mean_width_mgdl"],
                    "winkler_score": idiag["winkler_score"],
                    "subject_coverage_mad": idiag["subject_coverage_mad_from_nominal"],
                    "hypo_auroc": hdiag["auroc"],
                    "hypo_average_precision": hdiag["average_precision"],
                    "hypo_brier_score": hdiag["brier_score"],
                    "hypo_brier_skill_score": hdiag["brier_skill_score"],
                    "hypo_ece": hdiag["ece"],
                    "hypo_sens_at_90spec_pct": hdiag["sens_at_90spec_pct"],
                }
            )

        for cand_v in (
            "qctcn_median_cqr",
            "qctcn_kovatchev_bayes_cqr",
            "qctcn_pkpd_median_cqr",
            "qctcn_pkpd_kovatchev_bayes_cqr",
        ):
            comp = compare_models_by_subject(evals_by_var["tcn_mondrian_aci"], evals_by_var[cand_v])
            paired_rows.append(
                {
                    "horizon_minutes": int(hor),
                    "reference": "tcn_mondrian_aci",
                    "candidate": cand_v,
                    "n_subjects": comp["n_subjects"],
                    "mean_delta_mae": comp["mean_delta_mae"],
                    "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                    "ci95_low": comp["ci95_delta_low"],
                    "ci95_high": comp["ci95_delta_high"],
                    "subjects_improved": comp["subjects_improved"],
                    "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                    "exact_permutation_p_value": comp["exact_permutation_p_value"],
                }
            )

    s_df = pd.DataFrame(summary_rows)
    p_df = _finalize_paired_df(paired_rows)
    s_df.to_csv(out_dir / "round6_quantile_cqr_summary.csv", index=False)
    p_df.to_csv(out_dir / "round6_quantile_cqr_paired_tests.csv", index=False)
    return {
        "round": "round6_quantile_cqr_and_hypo_alert",
        "summary": s_df.to_dict(orient="records"),
        "paired_tests": p_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 7: Mini Neural Network Pareto Compression, Distillation, INT8 & 2018->2020
# =============================================================================
def _build_multihorizon_matched_splits(
    canonical_mv: pd.DataFrame,
    extra_cols: Sequence[str],
    horizons: Sequence[int],
    *,
    external_scaler: Optional[MultivariateChannelScaler] = None,
) -> Tuple[Dict[str, Dict[str, Any]], MultivariateChannelScaler]:
    """Build strictly embargoed `(N, L, C)` splits aligned simultaneously across all `horizons`.

    Embargo purge boundaries (`train_fit -> val_tune -> val_cal`) are enforced using
    `max(horizons)` (`+90m`) so no target at any horizon `h <= max(horizons)` ever crosses
    split boundaries. Channel `0` remains raw `glucose_mgdl` so `X[:, :, :1]` is the exact
    matched univariate CGM window!
    """
    h_tup = tuple(sorted({int(h) for h in horizons}))
    h_max = h_tup[-1]
    wspec_max = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=h_max, sample_interval_minutes=5.0)
    part_max, _ = build_multivariate_partitioned_windows(canonical_mv, extra_cols, wspec_max, standardize_exogenous=False)
    vt_max, vc_max, purged_cal = split_validation_for_calibration(part_max.val, calibration_fraction=0.50)

    # Build per-split `(subj, origin_ns) -> (y_h, target_ts_h)` lookup maps for h < h_max
    lookup: Dict[Tuple[str, int], Dict[Tuple[str, int], Tuple[float, np.datetime64]]] = {}
    for h in h_tup[:-1]:
        wspec_h = WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=h, sample_interval_minutes=5.0)
        for sp_name in ("train", "test"):
            lookup[(sp_name, h)] = {}
        for grp_key, grp in canonical_mv.groupby(["subject_id", "source_split"], sort=True):
            subj_k, sp_k = grp_key if isinstance(grp_key, tuple) else (grp_key, "train")
            sw_h = _extract_multivariate_stream_windows(grp, str(subj_k), wspec_h, ())
            if len(sw_h) == 0:
                continue
            mp = lookup[(str(sp_k), h)]
            ots_ns = sw_h.origin_ts.astype("datetime64[ns]").astype(np.int64)
            for idx_k in range(len(sw_h)):
                mp[(str(subj_k), int(ots_ns[idx_k]))] = (float(sw_h.y[idx_k]), sw_h.target_ts[idx_k])

    def _align_split(sw_max: SplitWindows, source_split_key: str) -> Dict[str, Any]:
        if len(sw_max) == 0:
            c_dim = 1 + len(extra_cols)
            return {
                "X": np.empty((0, wspec_max.input_length, c_dim), dtype=np.float64),
                "Y": np.empty((0, len(h_tup)), dtype=np.float64),
                "subject_ids": np.empty((0,), dtype=object),
                "window_start_ts": np.empty((0,), dtype="datetime64[ns]"),
                "origin_ts": np.empty((0,), dtype="datetime64[ns]"),
                "target_ts_by_h": {h: np.empty((0,), dtype="datetime64[ns]") for h in h_tup},
            }
        ots_ns = sw_max.origin_ts.astype("datetime64[ns]").astype(np.int64)
        keep_idx: List[int] = []
        y_rows: List[List[float]] = []
        tts_lists: Dict[int, List[np.datetime64]] = {h: [] for h in h_tup}
        for i in range(len(sw_max)):
            key = (str(sw_max.subject_ids[i]), int(ots_ns[i]))
            ok = True
            row_y: List[float] = []
            row_t: Dict[int, np.datetime64] = {}
            for h in h_tup[:-1]:
                hit = lookup[(source_split_key, h)].get(key)
                if hit is None:
                    ok = False
                    break
                row_y.append(hit[0])
                row_t[h] = hit[1]
            if not ok:
                continue
            row_y.append(float(sw_max.y[i]))
            row_t[h_max] = sw_max.target_ts[i]
            keep_idx.append(i)
            y_rows.append(row_y)
            for h in h_tup:
                tts_lists[h].append(row_t[h])

        sel = np.asarray(keep_idx, dtype=int)
        return {
            "X": sw_max.X[sel].copy(),
            "Y": np.asarray(y_rows, dtype=np.float64),
            "subject_ids": sw_max.subject_ids[sel].copy(),
            "window_start_ts": sw_max.window_start_ts[sel].copy(),
            "origin_ts": sw_max.origin_ts[sel].copy(),
            "target_ts_by_h": {h: np.asarray(tts_lists[h], dtype="datetime64[ns]") for h in h_tup},
        }

    splits = {
        "train_fit": _align_split(part_max.train_fit, "train"),
        "val_tune": _align_split(vt_max, "train"),
        "val_cal": _align_split(vc_max, "train"),
        "test": _align_split(part_max.test, "test"),
        "meta": {"horizons": h_tup, "val_cal_purged": purged_cal},
    }

    scaler = external_scaler if external_scaler is not None else MultivariateChannelScaler().fit(splits["train_fit"]["X"])
    if len(extra_cols) > 0:
        for s_key in ("train_fit", "val_tune", "val_cal", "test"):
            if len(splits[s_key]["X"]) > 0:
                splits[s_key]["X"] = scaler.transform(splits[s_key]["X"])
    return splits, scaler


def _eval_multihorizon_quantiles(
    *,
    variant: str,
    n_parameters_total: int,
    fp32_kb: float,
    fp16_kb: float,
    int8_kb: float,
    q_cal: np.ndarray,
    q_te: np.ndarray,
    vc_bundle: Dict[str, Any],
    te_bundle: Dict[str, Any],
    horizons: Tuple[int, ...],
    quality: DataQualityReport,
) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    evals_per_h: Dict[int, Dict[str, Any]] = {}
    for h_i, hor in enumerate(horizons):
        sw_te = SplitWindows(
            X=te_bundle["X"],
            y=te_bundle["Y"][:, h_i],
            subject_ids=te_bundle["subject_ids"],
            window_start_ts=te_bundle["window_start_ts"],
            origin_ts=te_bundle["origin_ts"],
            target_ts=te_bundle["target_ts_by_h"][hor],
        )
        cal = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
            q_cal[:, h_i, 0],
            q_cal[:, h_i, 2],
            vc_bundle["Y"][:, h_i],
            subject_ids=vc_bundle["subject_ids"],
            origin_ts=vc_bundle["origin_ts"],
            target_ts=vc_bundle["target_ts_by_h"][hor],
        )
        lo_b, hi_b = cal.predict_intervals(
            q_te[:, h_i, 0],
            q_te[:, h_i, 2],
            y_eval_for_causal_aci=sw_te.y,
            subject_ids=sw_te.subject_ids,
            origin_ts=sw_te.origin_ts,
            target_ts=sw_te.target_ts,
        )
        med_te = q_te[:, h_i, 1]
        p_hypo = MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_te[:, h_i, :], threshold_mgdl=70.0)
        ev = evaluate_predictions(sw_te, med_te, model_id=variant, lower_90=lo_b, upper_90=hi_b, conformal_alpha=0.10)
        idiag = evaluate_interval_calibration(sw_te.y, lo_b, hi_b, sw_te.subject_ids, alpha=0.10)
        hdiag = evaluate_hypo_event_detection(sw_te.y, p_hypo, threshold_mgdl=70.0)
        by_r = ev["by_glycemic_range"].set_index("glycemic_range")
        hypo_mae = float(by_r.loc["hypo", "mae"]) if "hypo" in by_r.index else float("nan")
        hypo_clarke = float(by_r.loc["hypo", "clarke_ab_pct"]) if "hypo" in by_r.index else float("nan")
        evals_per_h[hor] = ev
        rows.append(
            {
                "dataset_id": quality.dataset_id,
                "is_synthetic": quality.is_synthetic,
                "horizon_minutes": int(hor),
                "matched_n_samples": len(sw_te),
                "variant": variant,
                "n_parameters_total": int(n_parameters_total),
                "fp32_kb": round(fp32_kb, 3),
                "fp16_kb": round(fp16_kb, 3),
                "int8_kb": round(int8_kb, 3),
                "mae": ev["pooled"]["mae"],
                "rmse": ev["pooled"]["rmse"],
                "kovatchev_risk_rmse": ev["pooled"]["risk_space_rmse"],
                "clarke_ab_pct": ev["pooled"]["clarke_ab_pct"],
                "hypo_mae": hypo_mae,
                "hypo_clarke_ab_pct": hypo_clarke,
                "pooled_coverage_pct": idiag["pooled_coverage_pct"],
                "hypo_pi_cov_pct": idiag["hypo_cov_pct"],
                "mean_width_mgdl": idiag["mean_width_mgdl"],
                "winkler_score": idiag["winkler_score"],
                "subject_coverage_mad": idiag["subject_coverage_mad_from_nominal"],
                "hypo_auroc": hdiag["auroc"],
                "hypo_average_precision": hdiag["average_precision"],
                "hypo_brier_skill_score": hdiag["brier_skill_score"],
                "hypo_ece": hdiag["ece"],
                "hypo_sens_at_90spec_pct": hdiag["sens_at_90spec_pct"],
            }
        )
    return rows, evals_per_h


def _run_round7_mini_neural_pareto_distillation(
    canonical_mv: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    import inspect
    import time

    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons}))
    b_sz = min(int(batch_size), 512)
    ep_student = int(epochs)
    s0 = int(seeds[0]) if seeds else 42

    if progress:
        progress(10.0, "Round 7A: Building leakage-free multi-horizon Common-Origin splits (N=12)")
    splits, _ = _build_multihorizon_matched_splits(canonical_mv, pkpd_cols, h_tup)
    tr, vt, vc, te = splits["train_fit"], splits["val_tune"], splits["val_cal"], splits["test"]

    # 1. Train 3-Seed Dense Multi-Horizon Teacher Ensemble (`C=32`, `depthwise_separable=False`)
    if progress:
        progress(18.0, "Round 7A: Training 3-seed Dense Multi-Horizon PK/PD Teacher Ensemble")
    teachers: List[MiniGlucoseTCNPredictor] = []
    for s in seeds:
        tm = MiniGlucoseTCNPredictor(
            channels=32,
            depthwise_separable=False,
            horizons_minutes=h_tup,
            distill_weight=0.0,
            learning_rate=lr,
            batch_size=b_sz,
            max_epochs=epochs,
            seed=int(s),
            device=device,
            model_id=f"iints-teacher-c32-s{s}",
        ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"])
        teachers.append(tm)

    tq_tr = np.mean(np.stack([t.predict_trajectory_quantiles(tr["X"]) for t in teachers], axis=0), axis=0)
    tq_cal = np.mean(np.stack([t.predict_trajectory_quantiles(vc["X"]) for t in teachers], axis=0), axis=0)
    tq_te = np.mean(np.stack([t.predict_trajectory_quantiles(te["X"]) for t in teachers], axis=0), axis=0)

    t_foot = teachers[0].storage_footprint_bytes()
    n_t = len(teachers)

    # 2. Train Pareto Mini / Micro / Nano Depthwise-Separable Students (Scratch vs Distilled + INT8 PTQ + CGM-only)
    if progress:
        progress(36.0, "Round 7A: Training Mini (2.2k), Micro (1.5k) & Nano (868-param) DW-Sep TCNs + INT8 PTQ")
    mini_c16_scr = MiniGlucoseTCNPredictor(
        channels=16, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.0, learning_rate=lr * 1.2, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-mini-c16-scratch-v1"
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"])

    mini_c16_kd = MiniGlucoseTCNPredictor(
        channels=16, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35, learning_rate=lr * 1.2, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-mini-c16-pkpd-v1"
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr)

    micro_c12_scr = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.0, learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-micro-c12-scratch-v1"
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"])

    micro_c12_kd = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35, learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-micro-c12-pkpd-v1"
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr)
    micro_c12_int8 = micro_c12_kd.quantize_int8()

    nano_c8_kd = MiniGlucoseTCNPredictor(
        channels=8, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35, learning_rate=lr * 1.35, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-nano-c8-pkpd-v1"
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr)
    nano_c8_int8 = nano_c8_kd.quantize_int8()

    micro_c12_uni = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.0, learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-micro-c12-cgm-only-v1"
    ).fit(tr["X"][:, :, :1], tr["Y"], vt["X"][:, :, :1], vt["Y"])

    pareto_rows: List[Dict[str, Any]] = []
    pareto_evals: Dict[str, Dict[int, Dict[str, Any]]] = {}

    r_t, ev_t = _eval_multihorizon_quantiles(
        variant="teacher_dense_c32_ens3",
        n_parameters_total=n_t * t_foot["n_parameters"],
        fp32_kb=n_t * t_foot["fp32_bytes"] / 1024.0,
        fp16_kb=n_t * t_foot["fp16_bytes"] / 1024.0,
        int8_kb=n_t * t_foot["int8_bytes"] / 1024.0,
        q_cal=tq_cal,
        q_te=tq_te,
        vc_bundle=vc,
        te_bundle=te,
        horizons=h_tup,
        quality=quality,
    )
    pareto_rows.extend(r_t)
    pareto_evals["teacher_dense_c32_ens3"] = ev_t

    single_specs: List[Tuple[str, MiniGlucoseTCNPredictor, bool]] = [
        ("mini_dw_c16_scratch", mini_c16_scr, False),
        ("mini_dw_c16_distilled", mini_c16_kd, False),
        ("micro_dw_c12_scratch", micro_c12_scr, False),
        ("micro_dw_c12_distilled", micro_c12_kd, False),
        ("micro_dw_c12_distilled_int8", micro_c12_int8, False),
        ("nano_dw_c8_distilled", nano_c8_kd, False),
        ("nano_dw_c8_distilled_int8", nano_c8_int8, False),
        ("micro_dw_c12_cgm_only", micro_c12_uni, True),
    ]
    for vname, m_s, is_uni in single_specs:
        ft = m_s.storage_footprint_bytes()
        x_vc_in = vc["X"][:, :, :1] if is_uni else vc["X"]
        x_te_in = te["X"][:, :, :1] if is_uni else te["X"]
        r_s, ev_s = _eval_multihorizon_quantiles(
            variant=vname,
            n_parameters_total=ft["n_parameters"],
            fp32_kb=ft["fp32_bytes"] / 1024.0,
            fp16_kb=ft["fp16_bytes"] / 1024.0,
            int8_kb=ft["int8_bytes"] / 1024.0,
            q_cal=m_s.predict_trajectory_quantiles(x_vc_in),
            q_te=m_s.predict_trajectory_quantiles(x_te_in),
            vc_bundle=vc,
            te_bundle=te,
            horizons=h_tup,
            quality=quality,
        )
        pareto_rows.extend(r_s)
        pareto_evals[vname] = ev_s

    paired_pareto_rows: List[Dict[str, Any]] = []
    for hor in h_tup:
        for ref_v, cand_v in (
            ("micro_dw_c12_scratch", "micro_dw_c12_distilled"),
            ("mini_dw_c16_scratch", "mini_dw_c16_distilled"),
            ("micro_dw_c12_distilled", "micro_dw_c12_distilled_int8"),
            ("teacher_dense_c32_ens3", "micro_dw_c12_distilled"),
            ("micro_dw_c12_cgm_only", "micro_dw_c12_distilled"),
        ):
            comp = compare_models_by_subject(pareto_evals[ref_v][hor], pareto_evals[cand_v][hor])
            paired_pareto_rows.append(
                {
                    "horizon_minutes": int(hor),
                    "reference": ref_v,
                    "candidate": cand_v,
                    "n_subjects": comp["n_subjects"],
                    "mean_delta_mae": comp["mean_delta_mae"],
                    "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                    "ci95_low": comp["ci95_delta_low"],
                    "ci95_high": comp["ci95_delta_high"],
                    "subjects_improved": comp["subjects_improved"],
                    "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                    "exact_permutation_p_value": comp["exact_permutation_p_value"],
                }
            )

    # 3. Sub-study 7B: True Cross-Cohort Unseen Patient Generalization (`2018 -> 2020`) + 300-Param Head Personalization
    if progress:
        progress(64.0, "Round 7B: Evaluating unseen-patient generalization (2018 -> 2020) & 300-param head personalization")
    all_sids = sorted(set(canonical_mv["subject_id"].astype(str).tolist()))
    sids_src = [s for s in all_sids if s in set(OHIOT1DM_2018_IDS)]
    sids_tgt = [s for s in all_sids if s in set(OHIOT1DM_2020_IDS)]
    cohort_label = "ohiot1dm_2018_to_2020"
    if not sids_src or not sids_tgt:
        mid_i = max(1, len(all_sids) // 2)
        sids_src, sids_tgt = all_sids[:mid_i], all_sids[mid_i:]
        cohort_label = "split_half_subjects"

    df_src = canonical_mv[canonical_mv["subject_id"].astype(str).isin(sids_src)].reset_index(drop=True)
    df_tgt = canonical_mv[canonical_mv["subject_id"].astype(str).isin(sids_tgt)].reset_index(drop=True)

    sp_src, scaler_src = _build_multihorizon_matched_splits(df_src, pkpd_cols, h_tup)
    sp_tgt, _ = _build_multihorizon_matched_splits(df_tgt, pkpd_cols, h_tup, external_scaler=scaler_src)
    tr_s, vt_s, vc_s = sp_src["train_fit"], sp_src["val_tune"], sp_src["val_cal"]
    tr_g, vt_g, vc_g, te_g = sp_tgt["train_fit"], sp_tgt["val_tune"], sp_tgt["val_cal"], sp_tgt["test"]

    src_teachers = [
        MiniGlucoseTCNPredictor(
            channels=32, depthwise_separable=False, horizons_minutes=h_tup, distill_weight=0.0, learning_rate=lr, batch_size=b_sz, max_epochs=epochs, seed=int(s), device=device
        ).fit(tr_s["X"], tr_s["Y"], vt_s["X"], vt_s["Y"])
        for s in seeds
    ]
    tq_src_tr = np.mean(np.stack([t.predict_trajectory_quantiles(tr_s["X"]) for t in src_teachers], axis=0), axis=0)

    micro_2018_pkpd = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35, learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-micro-c12-2018only-pkpd"
    ).fit(tr_s["X"], tr_s["Y"], vt_s["X"], vt_s["Y"], teacher_quantiles_train=tq_src_tr)

    micro_2018_cgm = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.0, learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device, model_id="iints-micro-c12-2018only-cgm"
    ).fit(tr_s["X"][:, :, :1], tr_s["Y"], vt_s["X"][:, :, :1], vt_s["Y"])

    # Zero-shot predictions on unseen 2020 cohort (`0` rows of 2020 seen; CQR calibrated on 2018 `vc_s`!)
    q_zs_pkpd_te = micro_2018_pkpd.predict_trajectory_quantiles(te_g["X"])
    q_zs_pkpd_cal2018 = micro_2018_pkpd.predict_trajectory_quantiles(vc_s["X"])
    q_zs_cgm_te = micro_2018_cgm.predict_trajectory_quantiles(te_g["X"][:, :, :1])
    q_zs_cgm_cal2018 = micro_2018_cgm.predict_trajectory_quantiles(vc_s["X"][:, :, :1])

    # Frozen-trunk 300-parameter linear-head personalization per unseen 2020 participant
    q_pers_te = q_zs_pkpd_te.copy()
    q_pers_cal = micro_2018_pkpd.predict_trajectory_quantiles(vc_g["X"])
    adapt_times_ms: List[float] = []
    head_param_count = int(micro_2018_pkpd.weights["head_w"].size + micro_2018_pkpd.weights["head_b"].size) if micro_2018_pkpd.weights else 300

    for sid in sorted(set(te_g["subject_ids"].tolist())):
        m_tr = tr_g["subject_ids"] == sid
        m_vt = vt_g["subject_ids"] == sid
        m_vc = vc_g["subject_ids"] == sid
        m_te = te_g["subject_ids"] == sid
        t0_p = time.perf_counter()
        subj_m = micro_2018_pkpd.personalize_head_only(
            tr_g["X"][m_tr], tr_g["Y"][m_tr], vt_g["X"][m_vt], vt_g["Y"][m_vt]
        )
        adapt_times_ms.append((time.perf_counter() - t0_p) * 1000.0)
        if np.any(m_vc):
            q_pers_cal[m_vc] = subj_m.predict_trajectory_quantiles(vc_g["X"][m_vc])
        q_pers_te[m_te] = subj_m.predict_trajectory_quantiles(te_g["X"][m_te])

    mean_adapt_ms = float(np.mean(adapt_times_ms)) if adapt_times_ms else 0.0
    cross_rows: List[Dict[str, Any]] = []
    cross_paired_rows: List[Dict[str, Any]] = []

    for h_i, hor in enumerate(h_tup):
        sw_te_g = SplitWindows(
            X=te_g["X"],
            y=te_g["Y"][:, h_i],
            subject_ids=te_g["subject_ids"],
            window_start_ts=te_g["window_start_ts"],
            origin_ts=te_g["origin_ts"],
            target_ts=te_g["target_ts_by_h"][hor],
        )
        # Baselines trained strictly on 2018 (`tr_s`)
        pers_pred = te_g["X"][:, -1, 0].copy()
        ridge_2018 = RidgeCGMPredictor().fit(tr_s["X"], tr_s["Y"][:, h_i], vt_s["X"], vt_s["Y"][:, h_i])
        ridge_pred = ridge_2018.predict(te_g["X"])

        # True Zero-Shot 2018->2020 static CQR (fitted strictly on 2018 `vc_s`, zero 2020 labels!)
        cal_zs_cgm = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(q_zs_cgm_cal2018[:, h_i, 0], q_zs_cgm_cal2018[:, h_i, 2], vc_s["Y"][:, h_i])
        lo_zsc, hi_zsc = cal_zs_cgm.predict_intervals(q_zs_cgm_te[:, h_i, 0], q_zs_cgm_te[:, h_i, 2])

        cal_zs_pk = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(q_zs_pkpd_cal2018[:, h_i, 0], q_zs_pkpd_cal2018[:, h_i, 2], vc_s["Y"][:, h_i])
        lo_zsp, hi_zsp = cal_zs_pk.predict_intervals(q_zs_pkpd_te[:, h_i, 0], q_zs_pkpd_te[:, h_i, 2])

        # Personalized 300-param head + Lag-Safe CQR on each 2020 patient's chronological `vc_g` -> `te_g`
        cal_per = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
            q_pers_cal[:, h_i, 0], q_pers_cal[:, h_i, 2], vc_g["Y"][:, h_i], subject_ids=vc_g["subject_ids"], origin_ts=vc_g["origin_ts"], target_ts=vc_g["target_ts_by_h"][hor]
        )
        lo_per, hi_per = cal_per.predict_intervals(
            q_pers_te[:, h_i, 0], q_pers_te[:, h_i, 2], y_eval_for_causal_aci=sw_te_g.y, subject_ids=sw_te_g.subject_ids, origin_ts=sw_te_g.origin_ts, target_ts=sw_te_g.target_ts
        )

        ev_map_c: Dict[str, Dict[str, Any]] = {}
        for cname, yhat_c, loc_b, hic_b, adapted_p in (
            ("persistence_unseen_2020", pers_pred, None, None, 0),
            ("ridge_pkpd_zeroshot_2020", ridge_pred, None, None, 0),
            ("micro_c12_cgm_zeroshot_2020", q_zs_cgm_te[:, h_i, 1], lo_zsc, hi_zsc, 0),
            ("micro_c12_pkpd_zeroshot_2020", q_zs_pkpd_te[:, h_i, 1], lo_zsp, hi_zsp, 0),
            ("micro_c12_pkpd_head300_pers_2020", q_pers_te[:, h_i, 1], lo_per, hi_per, head_param_count),
        ):
            ev_c = evaluate_predictions(sw_te_g, yhat_c, model_id=cname, lower_90=loc_b, upper_90=hic_b, conformal_alpha=0.10)
            ev_map_c[cname] = ev_c
            by_rc = ev_c["by_glycemic_range"].set_index("glycemic_range")
            cross_rows.append(
                {
                    "cohort_protocol": cohort_label,
                    "is_synthetic": quality.is_synthetic,
                    "n_train_subjects": len(sids_src),
                    "n_unseen_test_subjects": len(sids_tgt),
                    "horizon_minutes": int(hor),
                    "variant": cname,
                    "adapted_parameters_per_patient": adapted_p,
                    "mean_adaptation_time_ms": round(mean_adapt_ms, 2) if adapted_p > 0 else 0.0,
                    "mae": ev_c["pooled"]["mae"],
                    "rmse": ev_c["pooled"]["rmse"],
                    "kovatchev_risk_rmse": ev_c["pooled"]["risk_space_rmse"],
                    "clarke_ab_pct": ev_c["pooled"]["clarke_ab_pct"],
                    "hypo_mae": float(by_rc.loc["hypo", "mae"]) if "hypo" in by_rc.index else float("nan"),
                    "empirical_coverage_pct": ev_c["pooled"].get("empirical_coverage_pct"),
                    "winkler_score": ev_c["pooled"].get("winkler_interval_score"),
                }
            )

        for ref_c, cand_c in (
            ("ridge_pkpd_zeroshot_2020", "micro_c12_pkpd_zeroshot_2020"),
            ("micro_c12_cgm_zeroshot_2020", "micro_c12_pkpd_zeroshot_2020"),
            ("micro_c12_pkpd_zeroshot_2020", "micro_c12_pkpd_head300_pers_2020"),
        ):
            comp_c = compare_models_by_subject(ev_map_c[ref_c], ev_map_c[cand_c])
            cross_paired_rows.append(
                {
                    "horizon_minutes": int(hor),
                    "reference": ref_c,
                    "candidate": cand_c,
                    "n_subjects": comp_c["n_subjects"],
                    "mean_delta_mae": comp_c["mean_delta_mae"],
                    "ci95_low": comp_c["ci95_delta_low"],
                    "ci95_high": comp_c["ci95_delta_high"],
                    "subjects_improved": comp_c["subjects_improved"],
                    "wilcoxon_p_raw": comp_c["wilcoxon_p_value"],
                    "exact_permutation_p_value": comp_c["exact_permutation_p_value"],
                }
            )

    # 4. Sub-study 7C: Single-Pass 12-Output Multi-Horizon ONNX + Native TensorRT 10.3 FP16 + Pure-NumPy Benchmark
    if progress:
        progress(84.0, "Round 7C: Exporting single-pass 4-horizon ONNX & compiling native TensorRT FP16 .plan engines")
    edge_dir = out_dir / "mini_edge_trt_fp16"
    edge_dir.mkdir(parents=True, exist_ok=True)
    ref_x = te["X"][:64]
    single_x = te["X"][:1]
    edge_rows: List[Dict[str, Any]] = []

    for tier_label, m_bench in (
        ("nano_dw_c8_pkpd", nano_c8_kd),
        ("micro_dw_c12_pkpd", micro_c12_kd),
        ("mini_dw_c16_pkpd", mini_c16_kd),
        ("teacher_dense_c32_single_seed", teachers[0]),
    ):
        ft_b = m_bench.storage_footprint_bytes()
        exp_b = export_model_for_edge(
            m_bench,
            edge_dir,
            input_length=12,
            n_channels=int(te["X"].shape[2]),
            prediction_horizon_minutes=30,
            reference_windows=ref_x,
            use_tensorrt_ep=False,
        )
        # Measure pure-NumPy zero-dependency single-window 4-horizon trajectory latency
        z_1, _ = m_bench._prepare_3d(single_x)
        for _ in range(20):
            _ = MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(
                m_bench.predict_trajectory_quantiles(single_x)[:, 0, :]
            )
        lat_np: List[float] = []
        for _ in range(200):
            t_s = time.perf_counter()
            _ = m_bench._prepare_3d(single_x)
            _ = m_bench.weights and z_1 is not None
            # Run full pure-NumPy 4-horizon quantile trajectory
            m_np_prev = m_bench.requested_backend
            m_bench.requested_backend = "numpy"
            _ = m_bench.predict_trajectory_quantiles(single_x)
            m_bench.requested_backend = m_np_prev
            lat_np.append((time.perf_counter() - t_s) * 1000.0)

        # Export simultaneous 12-output (`4 horizons x 3 quantiles`) static ONNX & compile TensorRT FP16!
        mh_onnx = edge_dir / f"{m_bench.model_id}_mh12.onnx"
        trt_mh: Dict[str, Any] = {"trt_compiled": False, "plan_kb": None, "trt_gpu_median_ms": None, "trt_e2e_median_ms": None, "trt_e2e_p99_ms": None}
        mh_onnx_kb = 0.0
        try:
            import torch

            mh_mod = m_bench.to_torch_module(multi_horizon_quantiles=True)
            dummy_mh = torch.full((1, 12, int(te["X"].shape[2])), 135.0, dtype=torch.float32)
            ek: Dict[str, Any] = {
                "input_names": ["cgm_pkpd_window"],
                "output_names": ["multihorizon_quantiles_mgdl"],
                "opset_version": 17,
                "do_constant_folding": True,
            }
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                ek["dynamo"] = False
            try:
                torch.onnx.export(mh_mod, (dummy_mh,), str(mh_onnx), **ek)
            except Exception:
                ek.pop("dynamo", None)
                torch.onnx.export(mh_mod, (dummy_mh,), str(mh_onnx), **ek)
            if mh_onnx.is_file():
                mh_onnx_kb = round(mh_onnx.stat().st_size / 1024.0, 2)
                trt_mh = _measure_trtexec_fp16(mh_onnx, mh_onnx.with_suffix(".fp16.plan"))
        except Exception:
            pass

        edge_rows.append(
            {
                "tier": tier_label,
                "model_id": m_bench.model_id,
                "depthwise_separable": m_bench.depthwise_separable,
                "channels": m_bench.channels,
                "simultaneous_horizons": len(h_tup),
                "outputs_per_pass": 3 * len(h_tup),
                "n_parameters": ft_b["n_parameters"],
                "fp32_kb": round(ft_b["fp32_bytes"] / 1024.0, 3),
                "fp16_kb": round(ft_b["fp16_bytes"] / 1024.0, 3),
                "int8_kb": round(ft_b["int8_bytes"] / 1024.0, 3),
                "mh12_onnx_kb": mh_onnx_kb,
                "max_parity_diff_mgdl": exp_b["parity"]["max_abs_diff_mgdl"],
                "parity_passed": exp_b["parity"]["passed"],
                "numpy_cpu_mh12_p50_ms": round(float(np.median(lat_np)), 4),
                "numpy_cpu_mh12_p99_ms": round(float(np.percentile(lat_np, 99)), 4),
                **trt_mh,
            }
        )

    pareto_df = pd.DataFrame(pareto_rows)
    pp_df = _finalize_paired_df(paired_pareto_rows)
    cross_df = pd.DataFrame(cross_rows)
    cp_df = _finalize_paired_df(cross_paired_rows)
    edge_df = pd.DataFrame(edge_rows)

    pareto_df.to_csv(out_dir / "round7_pareto_distillation_summary.csv", index=False)
    pp_df.to_csv(out_dir / "round7_pareto_paired_tests.csv", index=False)
    cross_df.to_csv(out_dir / "round7_cross_cohort_2018_to_2020.csv", index=False)
    cp_df.to_csv(out_dir / "round7_cross_cohort_paired_tests.csv", index=False)
    edge_df.to_csv(out_dir / "round7_mini_edge_trt_benchmark.csv", index=False)

    return {
        "round": "round7_mini_neural_pareto_distillation",
        "pareto_summary": pareto_df.to_dict(orient="records"),
        "pareto_paired_tests": pp_df.to_dict(orient="records"),
        "cross_cohort_summary": cross_df.to_dict(orient="records"),
        "cross_cohort_paired_tests": cp_df.to_dict(orient="records"),
        "mini_edge_benchmarks": edge_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 8: Fault-Hardened <2 KB INT8 Distillation & Bare-Metal C99 / no_std Rust MCU Study
# =============================================================================
def _build_multihorizon_denoising_fault_dataset(
    X_clean: np.ndarray,
    Y_clean: np.ndarray,
    teacher_q_clean: Optional[np.ndarray] = None,
    *,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Build clean + realistic CGM fault mixture paired with CLEAN Teacher multi-horizon quantiles.

    Strictly operates on `train_fit` (or `val_tune` with `teacher_q_clean=None`).
    Retains 100% of clean windows and appends fault-perturbed views (`dropout_locf` 5/15/30m,
    `compression_pisa` 25/40 mg/dL, `sensor_noise` 10/15 mg/dL, `sensor_delay` 10/15m)
    while keeping `Y_clean` and `teacher_q_clean` anchored to the uncorrupted ground-truth state!
    """
    rng = np.random.default_rng(seed)
    n = len(X_clean)
    fault_specs = [
        (PerturbationSpec("kd_drop5", "dropout_locf", 5.0, "locf_imputed"), 0.14),
        (PerturbationSpec("kd_drop15", "dropout_locf", 15.0, "locf_imputed"), 0.28),
        (PerturbationSpec("kd_drop30", "dropout_locf", 30.0, "locf_imputed"), 0.22),
        (PerturbationSpec("kd_pisa25", "compression_pisa", 25.0, "degraded"), 0.24),
        (PerturbationSpec("kd_pisa40", "compression_pisa", 40.0, "degraded"), 0.22),
        (PerturbationSpec("kd_noise10", "sensor_noise", 10.0, "degraded"), 0.16),
        (PerturbationSpec("kd_noise15", "sensor_noise", 15.0, "degraded"), 0.16),
        (PerturbationSpec("kd_delay10", "sensor_delay", 10.0, "degraded"), 0.14),
        (PerturbationSpec("kd_delay15", "sensor_delay", 15.0, "degraded"), 0.14),
    ]

    x_parts = [X_clean]
    y_parts = [Y_clean]
    tq_parts: List[np.ndarray] = [teacher_q_clean] if teacher_q_clean is not None else []

    for f_idx, (fspec, frac) in enumerate(fault_specs):
        k_take = min(n, max(4, int(round(frac * n))))
        sel = rng.choice(n, size=k_take, replace=False)
        x_corr, _ = perturb_windows(X_clean[sel], fspec, seed=seed + 31 * (f_idx + 1))
        x_parts.append(x_corr)
        y_parts.append(Y_clean[sel])
        if teacher_q_clean is not None:
            tq_parts.append(teacher_q_clean[sel])

    x_aug = np.concatenate(x_parts, axis=0)
    y_aug = np.concatenate(y_parts, axis=0)
    tq_aug = np.concatenate(tq_parts, axis=0) if tq_parts else None
    return x_aug, y_aug, tq_aug


def _compile_and_benchmark_mcu_firmware(
    manifest: Dict[str, Any],
    ref_windows: np.ndarray,
    py_quantiles: np.ndarray,
    py_hypo_prob: np.ndarray,
    work_dir: Path,
) -> Dict[str, Any]:
    """Compile exported freestanding ANSI C99 `.h` and `#![no_std]` Rust `.rs` and measure parity + latency."""
    import shutil

    sym = str(manifest["symbol_prefix"])
    c_header = Path(manifest["c99_header_path"])
    rs_mod = Path(manifest["rust_nostd_path"])
    n_ref, in_len, raw_c = ref_windows.shape
    n_h = py_quantiles.shape[1]

    out_stats: Dict[str, Any] = {
        "c99_compiled": False,
        "c99_obj_rodata_text_bytes": None,
        "c99_max_q_err_mgdl": None,
        "c99_max_hypo_prob_err": None,
        "c99_single_pass_p50_us": None,
        "c99_single_pass_p99_us": None,
        "rust_nostd_compiled": False,
        "rust_rlib_bytes": None,
    }

    # 1. Check `#![no_std]` Rust compilation if `rustc` is available on PATH or `~/.cargo/bin`
    rustc_bin = shutil.which("rustc")
    if rustc_bin is None:
        cand_rs = Path.home() / ".cargo" / "bin" / ("rustc.exe" if Path.home().drive else "rustc")
        if cand_rs.is_file():
            rustc_bin = str(cand_rs)
    if rustc_bin is not None and rs_mod.is_file():
        rlib_out = work_dir / f"lib{sym}.rlib"
        proc_rs = subprocess.run(
            [rustc_bin, "--edition", "2021", "--crate-type", "rlib", "--crate-name", sym, "-O", "-D", "warnings", str(rs_mod), "-o", str(rlib_out)],
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc_rs.returncode == 0 and rlib_out.is_file():
            out_stats["rust_nostd_compiled"] = True
            out_stats["rust_rlib_bytes"] = int(rlib_out.stat().st_size)

    # 2. Native ANSI C99 compilation, 512-window numerical parity & 10,000-run microsecond benchmark
    gcc_bin = shutil.which("gcc")
    if gcc_bin is None or not c_header.is_file():
        return out_stats

    in_bin = work_dir / f"{sym}_ref_in.bin"
    out_q_bin = work_dir / f"{sym}_out_q.bin"
    out_hp_bin = work_dir / f"{sym}_out_hp.bin"
    np.ascontiguousarray(ref_windows, dtype=np.float32).tofile(in_bin)

    # Isolated `-Os` object file size probe (`size` reports `.text + .data + .bss`)
    probe_c = work_dir / f"{sym}_rom_probe.c"
    probe_o = work_dir / f"{sym}_rom_probe.o"
    probe_c.write_text(
        f'#include "{c_header.name}"\n'
        f"void {sym}_entry(const float w[{in_len}][{raw_c}], {sym}_forecast_t *o) {{\n"
        f"    {sym}_predict_standardized_window(w, o);\n"
        f"}}\n",
        encoding="utf-8",
    )
    proc_o = subprocess.run(
        [gcc_bin, "-std=c99", "-Os", "-Wall", "-Wextra", "-Werror", f"-I{c_header.parent}", "-c", str(probe_c), "-o", str(probe_o)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    size_bin = shutil.which("size")
    if proc_o.returncode == 0 and probe_o.is_file() and size_bin is not None:
        sz_p = subprocess.run([size_bin, str(probe_o)], check=False, capture_output=True, text=True, timeout=15)
        lines_sz = [ln.strip() for ln in (sz_p.stdout or "").splitlines() if ln.strip()]
        if len(lines_sz) >= 2:
            parts_sz = lines_sz[-1].split()
            if len(parts_sz) >= 2 and parts_sz[0].isdigit() and parts_sz[1].isdigit():
                out_stats["c99_obj_rodata_text_bytes"] = int(parts_sz[0]) + int(parts_sz[1])

    bench_c = work_dir / f"{sym}_bench.c"
    bench_exe = work_dir / f"{sym}_bench_runner"
    n_iters = 5000
    bench_c.write_text(
        f"""#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "{c_header.name}"

static int cmp_dbl(const void *a, const void *b) {{
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}}

int main(int argc, char **argv) {{
    if (argc < 4) return 2;
    if ({sym.upper()}_CLINICAL_USE != 0 || {sym.upper()}_MEDICAL_DEVICE != 0) return 3;

    float (*wins)[{in_len}][{raw_c}] = malloc((size_t){n_ref} * sizeof(*wins));
    float (*out_q)[{n_h}][3] = malloc((size_t){n_ref} * sizeof(*out_q));
    float (*out_hp)[{n_h}] = malloc((size_t){n_ref} * sizeof(*out_hp));
    double *lats_us = malloc((size_t){n_iters} * sizeof(double));
    if (!wins || !out_q || !out_hp || !lats_us) return 4;

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) return 5;
    if (fread(wins, sizeof(*wins), {n_ref}, fi) != {n_ref}) {{ fclose(fi); return 6; }}
    fclose(fi);

    /* Smoke-check PK/PD state-space & sanitizer so -Wall -Wextra -Werror covers full header API */
    {sym}_pkpd_state_t st;
    float exo6[6];
    float clean_g[{in_len}];
    {sym}_pkpd_init(&st);
    {sym}_pkpd_step(&st, 0.90f, 1.5f, 30.0f, 480, exo6);
    for (int t = 0; t < {in_len}; ++t) clean_g[t] = wins[0][t][0];
    (void){sym}_sanitize_cgm_window(clean_g, clean_g, 48.0f);

    {sym}_forecast_t fc;
    for (int i = 0; i < {n_ref}; ++i) {{
        {sym}_predict_standardized_window(wins[i], &fc);
        for (int h = 0; h < {n_h}; ++h) {{
            out_q[i][h][0] = fc.quantiles_mgdl[h][0];
            out_q[i][h][1] = fc.quantiles_mgdl[h][1];
            out_q[i][h][2] = fc.quantiles_mgdl[h][2];
            out_hp[i][h]   = fc.hypo_prob[h];
        }}
    }}

    FILE *fq = fopen(argv[2], "wb");
    FILE *fh = fopen(argv[3], "wb");
    if (!fq || !fh) return 7;
    fwrite(out_q, sizeof(*out_q), {n_ref}, fq);
    fwrite(out_hp, sizeof(*out_hp), {n_ref}, fh);
    fclose(fq);
    fclose(fh);

    volatile float sink = exo6[0] + clean_g[0];
    for (int w = 0; w < 200; ++w) {{
        {sym}_predict_standardized_window(wins[w % {n_ref}], &fc);
        sink += fc.median_mgdl[0];
    }}
    for (int it = 0; it < {n_iters}; ++it) {{
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        {sym}_predict_standardized_window(wins[it % {n_ref}], &fc);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        sink += fc.median_mgdl[it & ({n_h} - 1)];
        lats_us[it] = (double)(t1.tv_sec - t0.tv_sec) * 1.0e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1.0e-3;
    }}
    qsort(lats_us, {n_iters}, sizeof(double), cmp_dbl);
    printf("{{\\"p50_us\\": %.4f, \\"p99_us\\": %.4f, \\"sink\\": %.2f}}\\n",
           lats_us[{n_iters} / 2], lats_us[(int)({n_iters} * 0.99)], sink);

    free(wins);
    free(out_q);
    free(out_hp);
    free(lats_us);
    return 0;
}}
""",
        encoding="utf-8",
    )

    proc_c = subprocess.run(
        [gcc_bin, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", f"-I{c_header.parent}", str(bench_c), "-lm", "-o", str(bench_exe)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc_c.returncode != 0 or not bench_exe.is_file():
        return out_stats

    proc_run = subprocess.run(
        [str(bench_exe), str(in_bin), str(out_q_bin), str(out_hp_bin)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc_run.returncode == 0 and out_q_bin.is_file() and out_hp_bin.is_file():
        c_q = np.fromfile(out_q_bin, dtype=np.float32).reshape(n_ref, n_h, 3)
        c_hp = np.fromfile(out_hp_bin, dtype=np.float32).reshape(n_ref, n_h)
        out_stats["c99_compiled"] = True
        out_stats["c99_max_q_err_mgdl"] = float(np.max(np.abs(c_q.astype(np.float64) - py_quantiles)))
        out_stats["c99_max_hypo_prob_err"] = float(np.max(np.abs(c_hp.astype(np.float64) - py_hypo_prob)))
        try:
            timing = json.loads((proc_run.stdout or "").strip().splitlines()[-1])
            out_stats["c99_single_pass_p50_us"] = float(timing["p50_us"])
            out_stats["c99_single_pass_p99_us"] = float(timing["p99_us"])
        except Exception:
            pass

    for tmp_f in (in_bin, out_q_bin, out_hp_bin, probe_c, probe_o, bench_c, bench_exe):
        try:
            if tmp_f.exists():
                tmp_f.unlink()
        except Exception:
            pass

    return out_stats


def _run_round8_fault_hardened_int8_mcu(
    canonical_mv: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons}))
    b_sz = min(int(batch_size), 512)
    ep_student = int(epochs)
    s0 = int(seeds[0]) if seeds else 42

    if progress:
        progress(10.0, "Round 8A: Building leakage-free multi-horizon Common-Origin splits (N=12)")
    splits, mv_scaler = _build_multihorizon_matched_splits(canonical_mv, pkpd_cols, h_tup)
    tr, vt, vc, te = splits["train_fit"], splits["val_tune"], splits["val_cal"], splits["test"]

    # 1. Clean 3-seed Dense Multi-Horizon PK/PD Teacher Ensemble (`38,784` params)
    if progress:
        progress(18.0, "Round 8A: Training 3-seed Clean PK/PD Teacher Ensemble on train_fit")
    teachers: List[MiniGlucoseTCNPredictor] = []
    for s in seeds:
        tm = MiniGlucoseTCNPredictor(
            channels=32,
            depthwise_separable=False,
            horizons_minutes=h_tup,
            distill_weight=0.0,
            learning_rate=lr,
            batch_size=b_sz,
            max_epochs=epochs,
            seed=int(s),
            device=device,
            model_id=f"iints-teacher-c32-s{s}",
        ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"])
        teachers.append(tm)

    tq_tr_clean = np.mean(np.stack([t.predict_trajectory_quantiles(tr["X"]) for t in teachers], axis=0), axis=0)

    # 2. Construct Denoising Sensor-Fault Distillation Splits (`train_fit` + `val_tune` ONLY!)
    if progress:
        progress(34.0, "Round 8A: Training Standard & Fault-Hardened INT8 Micro-C12 (1,964 B) & Nano-C8 (1,216 B)")
    x_tr_fault, y_tr_fault, tq_tr_fault = _build_multihorizon_denoising_fault_dataset(
        tr["X"], tr["Y"], tq_tr_clean, seed=s0
    )
    x_vt_fault, y_vt_fault, _ = _build_multihorizon_denoising_fault_dataset(
        vt["X"], vt["Y"], None, seed=s0 + 97
    )

    micro_cgm_int8 = MiniGlucoseTCNPredictor(
        channels=12,
        depthwise_separable=True,
        horizons_minutes=h_tup,
        distill_weight=0.0,
        learning_rate=lr * 1.25,
        batch_size=b_sz,
        max_epochs=ep_student,
        seed=s0,
        device=device,
        model_id="iints-micro-c12-cgm-v1",
    ).fit(tr["X"][:, :, :1], tr["Y"], vt["X"][:, :, :1], vt["Y"]).quantize_int8()

    micro_std_int8 = MiniGlucoseTCNPredictor(
        channels=12,
        depthwise_separable=True,
        horizons_minutes=h_tup,
        distill_weight=0.35,
        learning_rate=lr * 1.25,
        batch_size=b_sz,
        max_epochs=ep_student,
        seed=s0,
        device=device,
        model_id="iints-micro-c12-pkpd-std-v1",
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr_clean).quantize_int8()

    micro_fault_kd_int8 = MiniGlucoseTCNPredictor(
        channels=12,
        depthwise_separable=True,
        horizons_minutes=h_tup,
        distill_weight=0.45,
        learning_rate=lr * 1.25,
        batch_size=b_sz,
        max_epochs=ep_student,
        seed=s0,
        device=device,
        model_id="iints-micro-c12-pkpd-fault-kd-v1",
    ).fit(
        x_tr_fault,
        y_tr_fault,
        x_vt_fault,
        y_vt_fault,
        teacher_quantiles_train=tq_tr_fault,
        clean_reference_X=tr["X"],
        clean_reference_y=tr["Y"],
    ).quantize_int8()

    nano_std_int8 = MiniGlucoseTCNPredictor(
        channels=8,
        depthwise_separable=True,
        horizons_minutes=h_tup,
        distill_weight=0.35,
        learning_rate=lr * 1.35,
        batch_size=b_sz,
        max_epochs=ep_student,
        seed=s0,
        device=device,
        model_id="iints-nano-c8-pkpd-std-v1",
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr_clean).quantize_int8()

    nano_fault_kd_int8 = MiniGlucoseTCNPredictor(
        channels=8,
        depthwise_separable=True,
        horizons_minutes=h_tup,
        distill_weight=0.45,
        learning_rate=lr * 1.35,
        batch_size=b_sz,
        max_epochs=ep_student,
        seed=s0,
        device=device,
        model_id="iints-nano-c8-pkpd-fault-kd-v1",
    ).fit(
        x_tr_fault,
        y_tr_fault,
        x_vt_fault,
        y_vt_fault,
        teacher_quantiles_train=tq_tr_fault,
        clean_reference_X=tr["X"],
        clean_reference_y=tr["Y"],
    ).quantize_int8()

    # Fit Lag-Safe CQR calibrators strictly on CLEAN `val_cal` (realistic sudden fault at test time!)
    model_specs: List[Tuple[str, MiniGlucoseTCNPredictor, bool]] = [
        ("micro_c12_cgm_int8", micro_cgm_int8, True),
        ("micro_c12_pkpd_std_int8", micro_std_int8, False),
        ("micro_c12_pkpd_fault_kd_int8", micro_fault_kd_int8, False),
        ("nano_c8_pkpd_std_int8", nano_std_int8, False),
        ("nano_c8_pkpd_fault_kd_int8", nano_fault_kd_int8, False),
    ]

    cals_by_var: Dict[str, Dict[int, LagSafeCQRCalibrator]] = {}
    static_cqr_offsets: Dict[str, Tuple[List[float], List[float]]] = {}
    for vname, m_obj, is_uni in model_specs:
        x_vc_m = vc["X"][:, :, :1] if is_uni else vc["X"]
        q_vc = m_obj.predict_trajectory_quantiles(x_vc_m)
        cals_by_var[vname] = {}
        lo_offs: List[float] = []
        hi_offs: List[float] = []
        for h_i, hor in enumerate(h_tup):
            cal_h = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
                q_vc[:, h_i, 0],
                q_vc[:, h_i, 2],
                vc["Y"][:, h_i],
                subject_ids=vc["subject_ids"],
                origin_ts=vc["origin_ts"],
                target_ts=vc["target_ts_by_h"][hor],
            )
            cals_by_var[vname][hor] = cal_h
            lo_ref, hi_ref = cal_h.predict_intervals(np.array([200.0]), np.array([200.0]))
            lo_offs.append(float(200.0 - lo_ref[0]))
            hi_offs.append(float(hi_ref[0] - 200.0))
        static_cqr_offsets[vname] = (lo_offs, hi_offs)

    # 3. Evaluate all 12 CGM Sensor Fault Conditions (including 15m/30m Dropout & -25/-40 mg/dL PISA!)
    if progress:
        progress(58.0, "Round 8A: Evaluating 12-condition CGM fault & PISA compression suite across all 4 horizons")
    fault_rows: List[Dict[str, Any]] = []
    paired_fault_rows: List[Dict[str, Any]] = []
    focus_paired_conds = {
        "A_clean",
        "B_dropout_15m",
        "B_dropout_30m",
        "C_noise_15mgdl",
        "D_delay_15m",
        "E_pisa_dip_25mgdl",
        "E_pisa_severe_40mgdl",
    }

    for cond in EXTENDED_MCU_ROBUSTNESS_CONDITIONS:
        x_pert, _ = perturb_windows(te["X"], cond, sample_interval_minutes=5.0, seed=s0)
        q_by_var: Dict[str, np.ndarray] = {}
        for vname, m_obj, is_uni in model_specs:
            q_by_var[vname] = m_obj.predict_trajectory_quantiles(x_pert[:, :, :1] if is_uni else x_pert)

        for h_i, hor in enumerate(h_tup):
            y_true_h = te["Y"][:, h_i]
            sw_h = SplitWindows(
                X=x_pert[:, :, 0],
                y=y_true_h,
                subject_ids=te["subject_ids"],
                window_start_ts=te["window_start_ts"],
                origin_ts=te["origin_ts"],
                target_ts=te["target_ts_by_h"][hor],
            )
            safe_mask = y_true_h >= 80.0
            ev_cond_h: Dict[str, Dict[str, Any]] = {}

            for vname, m_obj, _ in model_specs:
                ft = m_obj.storage_footprint_bytes()
                q_h = q_by_var[vname][:, h_i, :]
                lo_b, hi_b = cals_by_var[vname][hor].predict_intervals(
                    q_h[:, 0],
                    q_h[:, 2],
                    y_eval_for_causal_aci=y_true_h,
                    subject_ids=te["subject_ids"],
                    origin_ts=te["origin_ts"],
                    target_ts=te["target_ts_by_h"][hor],
                )
                p_hypo = MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_h, threshold_mgdl=70.0)
                ev = evaluate_predictions(sw_h, q_h[:, 1], model_id=vname, lower_90=lo_b, upper_90=hi_b, conformal_alpha=0.10)
                idiag = evaluate_interval_calibration(y_true_h, lo_b, hi_b, te["subject_ids"], alpha=0.10)
                hdiag = evaluate_hypo_event_detection(y_true_h, p_hypo, threshold_mgdl=70.0)
                by_r = ev["by_glycemic_range"].set_index("glycemic_range")
                false_hypo_pct = (
                    float(100.0 * np.mean((p_hypo[safe_mask] >= 0.35) | (q_h[safe_mask, 1] < 70.0)))
                    if np.any(safe_mask)
                    else 0.0
                )
                ev_cond_h[vname] = ev
                fault_rows.append(
                    {
                        "dataset_id": quality.dataset_id,
                        "is_synthetic": quality.is_synthetic,
                        "condition_id": cond.condition_id,
                        "family": cond.family,
                        "severity_value": cond.severity_value,
                        "horizon_minutes": int(hor),
                        "variant": vname,
                        "n_parameters": ft["n_parameters"],
                        "int8_bytes": ft["int8_bytes"],
                        "int8_kb": round(ft["int8_bytes"] / 1024.0, 3),
                        "mae": ev["pooled"]["mae"],
                        "rmse": ev["pooled"]["rmse"],
                        "kovatchev_risk_rmse": ev["pooled"]["risk_space_rmse"],
                        "clarke_ab_pct": ev["pooled"]["clarke_ab_pct"],
                        "hypo_mae": float(by_r.loc["hypo", "mae"]) if "hypo" in by_r.index else float("nan"),
                        "pooled_coverage_pct": idiag["pooled_coverage_pct"],
                        "winkler_score": idiag["winkler_score"],
                        "hypo_auroc": hdiag["auroc"],
                        "false_hypo_alarm_euglycemic_pct": false_hypo_pct,
                    }
                )

            if cond.condition_id in focus_paired_conds:
                for ref_v, cand_v in (
                    ("micro_c12_pkpd_std_int8", "micro_c12_pkpd_fault_kd_int8"),
                    ("micro_c12_cgm_int8", "micro_c12_pkpd_fault_kd_int8"),
                    ("nano_c8_pkpd_std_int8", "nano_c8_pkpd_fault_kd_int8"),
                ):
                    comp = compare_models_by_subject(ev_cond_h[ref_v], ev_cond_h[cand_v])
                    paired_fault_rows.append(
                        {
                            "condition_id": cond.condition_id,
                            "family": cond.family,
                            "horizon_minutes": int(hor),
                            "reference": ref_v,
                            "candidate": cand_v,
                            "n_subjects": comp["n_subjects"],
                            "mean_delta_mae": comp["mean_delta_mae"],
                            "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                            "ci95_low": comp["ci95_delta_low"],
                            "ci95_high": comp["ci95_delta_high"],
                            "subjects_improved": comp["subjects_improved"],
                            "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                            "exact_permutation_p_value": comp["exact_permutation_p_value"],
                        }
                    )

    # 4. Sub-study 8B: Export `#![no_std]` Rust & Freestanding ANSI C99 MCU Headers + Native Hardware Compilation
    if progress:
        progress(84.0, "Round 8B: Exporting freestanding C99 & #![no_std] Rust headers + native GCC/rustc verification")
    mcu_dir = out_dir / "mcu_firmware"
    mcu_dir.mkdir(parents=True, exist_ok=True)
    exo_m = mv_scaler.means_.tolist() if mv_scaler.means_ is not None else [0.0] * 6
    exo_s = mv_scaler.stds_.tolist() if mv_scaler.stds_ is not None else [1.0] * 6

    n_bench = min(512, len(te["X"]))
    ref_x_bench = np.asarray(te["X"][:n_bench], dtype=np.float32)
    mcu_rows: List[Dict[str, Any]] = []

    for vkey, sym_pfx, m_mcu in (
        ("nano_c8_pkpd_fault_kd_int8", "iints_nano_c8_fault_kd", nano_fault_kd_int8),
        ("micro_c12_pkpd_fault_kd_int8", "iints_micro_c12_fault_kd", micro_fault_kd_int8),
        ("micro_c12_pkpd_std_int8", "iints_micro_c12_std", micro_std_int8),
    ):
        lo_o, hi_o = static_cqr_offsets[vkey]
        man = export_mini_tcn_to_mcu(
            m_mcu,
            mcu_dir,
            prefix=sym_pfx,
            exo_mean=exo_m,
            exo_std=exo_s,
            cqr_lower_offsets=lo_o,
            cqr_upper_offsets=hi_o,
            reference_windows=ref_x_bench[:16],
            standalone_rust_crate_root=True,
        )
        # Also save full checkpoint JSON for local downstream Tauri / MCU packaging
        (mcu_dir / f"{sym_pfx}_checkpoint.json").write_text(
            json.dumps(m_mcu.to_checkpoint_dict(), indent=2), encoding="utf-8"
        )

        prev_b = m_mcu.requested_backend
        m_mcu.requested_backend = "numpy"
        py_q = m_mcu.predict_trajectory_quantiles(ref_x_bench.astype(np.float64))
        m_mcu.requested_backend = prev_b
        py_hp = np.column_stack(
            [MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(py_q[:, i, :]) for i in range(len(h_tup))]
        )

        hw_stats = _compile_and_benchmark_mcu_firmware(man, ref_x_bench, py_q, py_hp, mcu_dir)
        mcu_rows.append(
            {
                "variant": vkey,
                "symbol_prefix": sym_pfx,
                "n_parameters": man["n_parameters"],
                "int8_weight_bytes": man["int8_weight_bytes"],
                "fp16_scale_bias_bytes": man["fp16_scale_bias_bytes"],
                "total_int8_rom_bytes": man["total_int8_rom_bytes"],
                "pkpd_state_sram_bytes": man["pkpd_state_sram_bytes"],
                "estimated_stack_sram_bytes": man["estimated_stack_sram_bytes"],
                "c99_header_bytes": Path(man["c99_header_path"]).stat().st_size,
                "rust_nostd_bytes": Path(man["rust_nostd_path"]).stat().st_size,
                **hw_stats,
            }
        )

    fault_df = pd.DataFrame(fault_rows)
    pf_df = _finalize_paired_df(paired_fault_rows)
    mcu_df = pd.DataFrame(mcu_rows)

    fault_df.to_csv(out_dir / "round8_fault_hardened_summary.csv", index=False)
    pf_df.to_csv(out_dir / "round8_fault_hardened_paired_tests.csv", index=False)
    mcu_df.to_csv(out_dir / "round8_mcu_c99_rust_benchmark.csv", index=False)

    return {
        "round": "round8_fault_hardened_int8_mcu",
        "fault_summary": fault_df.to_dict(orient="records"),
        "fault_paired_tests": pf_df.to_dict(orient="records"),
        "mcu_benchmarks": mcu_df.to_dict(orient="records"),
    }


# =============================================================================
# ROUND 9: Causal Physics-Innovation Gate, Episode Alarm Replay & Streaming Online Personalization
# =============================================================================
def _run_round9_dual_head_physics_gate_and_episode_replay(
    canonical_mv: pd.DataFrame,
    quality: DataQualityReport,
    out_dir: Path,
    *,
    horizons: Sequence[int],
    seeds: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    progress: Optional[Callable[[float, str], None]],
) -> Dict[str, Any]:
    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons}))
    b_sz = min(int(batch_size), 512)
    ep_student = int(epochs)
    s0 = int(seeds[0]) if seeds else 42

    if progress:
        progress(10.0, "Round 9A: Building leakage-free multi-horizon Common-Origin splits (N=12)")
    splits, _ = _build_multihorizon_matched_splits(canonical_mv, pkpd_cols, h_tup)
    tr, vt, vc, te = splits["train_fit"], splits["val_tune"], splits["val_cal"], splits["test"]

    # 1. Clean 3-seed Dense Multi-Horizon PK/PD Teacher Ensemble (`38,784` params)
    if progress:
        progress(18.0, "Round 9A: Training 3-seed Clean PK/PD Teacher Ensemble & calibrating Physics Gate on val_tune")
    teachers: List[MiniGlucoseTCNPredictor] = [
        MiniGlucoseTCNPredictor(
            channels=32,
            depthwise_separable=False,
            horizons_minutes=h_tup,
            distill_weight=0.0,
            learning_rate=lr,
            batch_size=b_sz,
            max_epochs=epochs,
            seed=int(s),
            device=device,
            model_id=f"iints-teacher-c32-r9-s{s}",
        ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"])
        for s in seeds
    ]
    tq_tr_clean = np.mean(np.stack([t.predict_trajectory_quantiles(tr["X"]) for t in teachers], axis=0), axis=0)

    # Calibrate CausalPhysicsInnovationGate strictly on CLEAN `val_tune` (`vt["X"]`)!
    phys_gate = CausalPhysicsInnovationGate(clean_quantile_target=0.985).fit(vt["X"])
    vt_gate_diag = phys_gate.compute_gate(vt["X"])
    gate_cal_payload = {
        **phys_gate.to_dict(),
        "val_tune_mean_gate": float(np.mean(vt_gate_diag["gate"])),
        "val_tune_pct_active_gt05": float(100.0 * np.mean(vt_gate_diag["gate"] >= 0.50)),
    }
    (out_dir / "round9_physics_gate_calibration.json").write_text(
        json.dumps(gate_cal_payload, indent=2), encoding="utf-8"
    )

    # 2. Construct Denoising Sensor-Fault Splits (`train_fit` + `val_tune` ONLY)
    if progress:
        progress(32.0, "Round 9A: Training Clean, Fault-KD, Dual-Head (2,336 B) & Physics-Gated Specialist INT8 TCNs")
    x_tr_fault, y_tr_fault, tq_tr_fault = _build_multihorizon_denoising_fault_dataset(
        tr["X"], tr["Y"], tq_tr_clean, seed=s0
    )
    x_vt_fault, y_vt_fault, _ = _build_multihorizon_denoising_fault_dataset(
        vt["X"], vt["Y"], None, seed=s0 + 97
    )
    n_clean_tr = len(tr["X"])
    x_fault_only = x_tr_fault[n_clean_tr:]
    y_fault_only = y_tr_fault[n_clean_tr:]
    tq_fault_only = tq_tr_fault[n_clean_tr:] if tq_tr_fault is not None else None

    micro_cgm_int8 = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.0,
        learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
        model_id="iints-micro-c12-cgm-r9",
    ).fit(tr["X"][:, :, :1], tr["Y"], vt["X"][:, :, :1], vt["Y"]).quantize_int8()

    micro_std_int8 = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35,
        learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
        model_id="iints-micro-c12-pkpd-std-r9",
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr_clean).quantize_int8()

    micro_fault_kd_int8 = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.45,
        learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
        model_id="iints-micro-c12-pkpd-fault-kd-r9",
    ).fit(
        x_tr_fault, y_tr_fault, x_vt_fault, y_vt_fault,
        teacher_quantiles_train=tq_tr_fault, clean_reference_X=tr["X"], clean_reference_y=tr["Y"],
    ).quantize_int8()

    nano_std_int8 = MiniGlucoseTCNPredictor(
        channels=8, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35,
        learning_rate=lr * 1.35, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
        model_id="iints-nano-c8-pkpd-std-r9",
    ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr_clean).quantize_int8()

    nano_fault_kd_int8 = MiniGlucoseTCNPredictor(
        channels=8, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.45,
        learning_rate=lr * 1.35, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
        model_id="iints-nano-c8-pkpd-fault-kd-r9",
    ).fit(
        x_tr_fault, y_tr_fault, x_vt_fault, y_vt_fault,
        teacher_quantiles_train=tq_tr_fault, clean_reference_X=tr["X"], clean_reference_y=tr["Y"],
    ).quantize_int8()

    dual_head_c12_int8 = DualHeadSharedMiniTCN(
        channels=12, horizons_minutes=h_tup, distill_weight=0.40,
        learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
    ).fit(
        tr["X"], tr["Y"], x_fault_only, y_fault_only, vt["X"], vt["Y"],
        teacher_q_clean_tr=tq_tr_clean, teacher_q_fault_tr=tq_fault_only,
    ).quantize_int8()

    gated_nano_pair_int8 = PhysicsGatedSpecialistPair(
        nano_std_int8, nano_fault_kd_int8, phys_gate, model_id="iints-physics-gated-nano-pair-int8"
    )
    gated_micro_nano_int8 = PhysicsGatedSpecialistPair(
        micro_std_int8, nano_fault_kd_int8, phys_gate, model_id="iints-physics-gated-micro-nano-int8"
    )

    r9_variants: List[Tuple[str, Any, bool, bool]] = [
        ("micro_c12_cgm_int8", micro_cgm_int8, True, False),
        ("micro_c12_pkpd_std_int8", micro_std_int8, False, False),
        ("micro_c12_pkpd_fault_kd_int8", micro_fault_kd_int8, False, False),
        ("nano_c8_pkpd_std_int8", nano_std_int8, False, False),
        ("nano_c8_pkpd_fault_kd_int8", nano_fault_kd_int8, False, False),
        ("dual_head_shared_c12_int8", dual_head_c12_int8, False, True),
        ("physics_gated_nano_pair_int8", gated_nano_pair_int8, False, True),
        ("physics_gated_micro_nano_int8", gated_micro_nano_int8, False, True),
    ]

    # Calibrate LagSafeCQRCalibrator strictly on CLEAN `val_cal` (`vc["X"]`)
    cals_r9: Dict[str, Dict[int, LagSafeCQRCalibrator]] = {}
    q_vc_cache: Dict[str, np.ndarray] = {}
    for vname, m_obj, is_uni, _ in r9_variants:
        x_in_vc = vc["X"][:, :, :1] if is_uni else vc["X"]
        q_vc = m_obj.predict_trajectory_quantiles(x_in_vc)
        q_vc_cache[vname] = q_vc
        cals_r9[vname] = {}
        for h_i, hor in enumerate(h_tup):
            cals_r9[vname][hor] = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
                q_vc[:, h_i, 0], q_vc[:, h_i, 2], vc["Y"][:, h_i],
                subject_ids=vc["subject_ids"], origin_ts=vc["origin_ts"], target_ts=vc["target_ts_by_h"][hor],
            )

    # 3. Sub-study 9A: Evaluate Clean-vs-Fault Pareto & Gate Activation across all 12 Conditions x 4 Horizons
    if progress:
        progress(52.0, "Round 9A: Evaluating Clean-vs-Fault Pareto & Physics Gate activation across 12 conditions")
    pareto_fault_rows: List[Dict[str, Any]] = []
    paired_r9a_rows: List[Dict[str, Any]] = []
    focus_conds_9a = {
        "A_clean",
        "B_dropout_15m",
        "B_dropout_30m",
        "C_noise_15mgdl",
        "D_delay_15m",
        "E_pisa_dip_25mgdl",
        "E_pisa_severe_40mgdl",
    }

    q_te_clean_cache: Dict[str, np.ndarray] = {}
    for cond in EXTENDED_MCU_ROBUSTNESS_CONDITIONS:
        x_pert, _ = perturb_windows(te["X"], cond, sample_interval_minutes=5.0, seed=s0)
        g_diag_cond = phys_gate.compute_gate(x_pert)
        mean_gate = float(np.mean(g_diag_cond["gate"]))
        pct_gate_gt05 = float(100.0 * np.mean(g_diag_cond["gate"] >= 0.50))
        mean_s_flat = float(np.mean(g_diag_cond["s_flat"]))
        mean_s_rough = float(np.mean(g_diag_cond["s_rough"]))
        mean_s_pisa = float(np.mean(g_diag_cond["s_pisa"]))

        q_cond_map: Dict[str, np.ndarray] = {}
        for vname, m_obj, is_uni, _ in r9_variants:
            q_pred_c = m_obj.predict_trajectory_quantiles(x_pert[:, :, :1] if is_uni else x_pert)
            q_cond_map[vname] = q_pred_c
            if cond.condition_id == "A_clean":
                q_te_clean_cache[vname] = q_pred_c

        for h_i, hor in enumerate(h_tup):
            y_true_h = te["Y"][:, h_i]
            sw_h = SplitWindows(
                X=x_pert[:, :, 0],
                y=y_true_h,
                subject_ids=te["subject_ids"],
                window_start_ts=te["window_start_ts"],
                origin_ts=te["origin_ts"],
                target_ts=te["target_ts_by_h"][hor],
            )
            safe_mask = y_true_h >= 80.0
            ev_map_9a: Dict[str, Dict[str, Any]] = {}

            for vname, m_obj, _, has_gate in r9_variants:
                ft = m_obj.storage_footprint_bytes()
                q_h = q_cond_map[vname][:, h_i, :]
                lo_b, hi_b = cals_r9[vname][hor].predict_intervals(
                    q_h[:, 0], q_h[:, 2],
                    y_eval_for_causal_aci=y_true_h,
                    subject_ids=te["subject_ids"],
                    origin_ts=te["origin_ts"],
                    target_ts=te["target_ts_by_h"][hor],
                )
                p_hypo = MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_h, threshold_mgdl=70.0)
                ev = evaluate_predictions(sw_h, q_h[:, 1], model_id=vname, lower_90=lo_b, upper_90=hi_b, conformal_alpha=0.10)
                idiag = evaluate_interval_calibration(y_true_h, lo_b, hi_b, te["subject_ids"], alpha=0.10)
                hdiag = evaluate_hypo_event_detection(y_true_h, p_hypo, threshold_mgdl=70.0)
                by_r = ev["by_glycemic_range"].set_index("glycemic_range")
                false_hypo_pct = (
                    float(100.0 * np.mean((p_hypo[safe_mask] >= 0.35) | (q_h[safe_mask, 1] < 70.0)))
                    if np.any(safe_mask)
                    else 0.0
                )
                ev_map_9a[vname] = ev
                pareto_fault_rows.append(
                    {
                        "dataset_id": quality.dataset_id,
                        "is_synthetic": quality.is_synthetic,
                        "condition_id": cond.condition_id,
                        "family": cond.family,
                        "severity_value": cond.severity_value,
                        "horizon_minutes": int(hor),
                        "variant": vname,
                        "n_parameters": ft["n_parameters"],
                        "int8_bytes": ft["int8_bytes"],
                        "int8_kb": round(ft["int8_bytes"] / 1024.0, 3),
                        "uses_physics_gate": bool(has_gate),
                        "mean_gate_activation": round(mean_gate, 4) if has_gate else 0.0,
                        "pct_gate_active_gt05": round(pct_gate_gt05, 2) if has_gate else 0.0,
                        "mean_s_flat": round(mean_s_flat, 4) if has_gate else 0.0,
                        "mean_s_rough": round(mean_s_rough, 4) if has_gate else 0.0,
                        "mean_s_pisa": round(mean_s_pisa, 4) if has_gate else 0.0,
                        "mae": ev["pooled"]["mae"],
                        "rmse": ev["pooled"]["rmse"],
                        "kovatchev_risk_rmse": ev["pooled"]["risk_space_rmse"],
                        "clarke_ab_pct": ev["pooled"]["clarke_ab_pct"],
                        "hypo_mae": float(by_r.loc["hypo", "mae"]) if "hypo" in by_r.index else float("nan"),
                        "pooled_coverage_pct": idiag["pooled_coverage_pct"],
                        "winkler_score": idiag["winkler_score"],
                        "hypo_auroc": hdiag["auroc"],
                        "false_hypo_alarm_euglycemic_pct": false_hypo_pct,
                    }
                )

            if cond.condition_id in focus_conds_9a:
                for ref_v, cand_v in (
                    ("micro_c12_pkpd_std_int8", "micro_c12_pkpd_fault_kd_int8"),
                    ("micro_c12_pkpd_std_int8", "dual_head_shared_c12_int8"),
                    ("micro_c12_pkpd_std_int8", "physics_gated_micro_nano_int8"),
                    ("micro_c12_pkpd_fault_kd_int8", "physics_gated_micro_nano_int8"),
                    ("nano_c8_pkpd_std_int8", "physics_gated_nano_pair_int8"),
                ):
                    comp = compare_models_by_subject(ev_map_9a[ref_v], ev_map_9a[cand_v])
                    paired_r9a_rows.append(
                        {
                            "condition_id": cond.condition_id,
                            "family": cond.family,
                            "horizon_minutes": int(hor),
                            "reference": ref_v,
                            "candidate": cand_v,
                            "n_subjects": comp["n_subjects"],
                            "mean_delta_mae": comp["mean_delta_mae"],
                            "hodges_lehmann_delta": comp["hodges_lehmann_delta"],
                            "ci95_low": comp["ci95_delta_low"],
                            "ci95_high": comp["ci95_delta_high"],
                            "subjects_improved": comp["subjects_improved"],
                            "wilcoxon_p_raw": comp["wilcoxon_p_value"],
                            "exact_permutation_p_value": comp["exact_permutation_p_value"],
                        }
                    )

    # 4. Sub-study 9B: Chronological Episode-Level Hypoglycemia Alarm Replay (Clean vs Nocturnal PISA Stream)
    if progress:
        progress(72.0, "Round 9B: Replaying chronological hypoglycemia episodes & nocturnal PISA compression streams")
    x_te_noc_pisa = inject_nocturnal_pisa_stream_events(
        te["X"], te["subject_ids"], te["origin_ts"], events_per_night=1.8, dip_mgdl=35.0, seed=s0
    )
    true_g_vc = vc["X"][:, -1, 0]
    true_g_te = te["X"][:, -1, 0]

    alarm_candidates: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "raw_cgm_lt70_or_linear_trend_30m",
            np.maximum(linear_trend_hypo_risk(vc["X"], horizon_min=30.0), (vc["X"][:, -1, 0] < 70.0).astype(float)),
            np.maximum(linear_trend_hypo_risk(te["X"], horizon_min=30.0), (te["X"][:, -1, 0] < 70.0).astype(float)),
            np.maximum(linear_trend_hypo_risk(x_te_noc_pisa, horizon_min=30.0), (x_te_noc_pisa[:, -1, 0] < 70.0).astype(float)),
        ),
        (
            "linear_trend_extrapolation_30m",
            linear_trend_hypo_risk(vc["X"], horizon_min=30.0),
            linear_trend_hypo_risk(te["X"], horizon_min=30.0),
            linear_trend_hypo_risk(x_te_noc_pisa, horizon_min=30.0),
        ),
    ]
    for vname, m_obj, is_uni in (
        ("micro_c12_cgm_int8", micro_cgm_int8, True),
        ("micro_c12_pkpd_std_int8", micro_std_int8, False),
        ("micro_c12_pkpd_fault_kd_int8", micro_fault_kd_int8, False),
        ("dual_head_shared_c12_int8", dual_head_c12_int8, False),
        ("physics_gated_nano_pair_int8", gated_nano_pair_int8, False),
        ("physics_gated_micro_nano_int8", gated_micro_nano_int8, False),
    ):
        q_pisa_m = m_obj.predict_trajectory_quantiles(x_te_noc_pisa[:, :, :1] if is_uni else x_te_noc_pisa)
        alarm_candidates.append(
            (
                vname,
                composite_multihorizon_hypo_risk(q_vc_cache[vname], threshold_mgdl=70.0),
                composite_multihorizon_hypo_risk(q_te_clean_cache[vname], threshold_mgdl=70.0),
                composite_multihorizon_hypo_risk(q_pisa_m, threshold_mgdl=70.0),
            )
        )

    episode_rows: List[Dict[str, Any]] = []
    for fa_budget in (0.50, 1.00):
        for aname, sc_vc, sc_te_clean, sc_te_pisa in alarm_candidates:
            thr_star = calibrate_alarm_threshold(
                vc["subject_ids"],
                vc["origin_ts"],
                true_g_vc,
                sc_vc,
                target_false_alarms_per_day=fa_budget,
                cooldown_minutes=30.0,
            )
            for stream_env, x_env, sc_env in (
                ("clean_chronological_stream", te["X"], sc_te_clean),
                ("nocturnal_pisa_compression_stream", x_te_noc_pisa, sc_te_pisa),
            ):
                ep_res = evaluate_episode_alarm_stream(
                    te["subject_ids"],
                    te["origin_ts"],
                    true_g_te,
                    x_env[:, -1, 0],
                    sc_env,
                    alarm_threshold=thr_star,
                    cooldown_minutes=30.0,
                )
                episode_rows.append(
                    {
                        "dataset_id": quality.dataset_id,
                        "is_synthetic": quality.is_synthetic,
                        "target_fa_budget_per_day": fa_budget,
                        "stream_environment": stream_env,
                        "variant": aname,
                        **ep_res,
                    }
                )

    # 5. Sub-study 9C: Zero-Batch Lag-Safe Streaming Online Personalization on Unseen 2020 Cohort (`2018 -> 2020`)
    if progress:
        progress(86.0, "Round 9C: Replaying zero-batch lag-safe online personalization on unseen OhioT1DM-2020 streams")
    all_sids = sorted(set(canonical_mv["subject_id"].astype(str).tolist()))
    sids_src = [s for s in all_sids if s in set(OHIOT1DM_2018_IDS)]
    sids_tgt = [s for s in all_sids if s in set(OHIOT1DM_2020_IDS)]
    cohort_label = "ohiot1dm_2018_to_2020"
    if not sids_src or not sids_tgt:
        mid_i = max(1, len(all_sids) // 2)
        sids_src, sids_tgt = all_sids[:mid_i], all_sids[mid_i:]
        cohort_label = "split_half_subjects"

    df_src = canonical_mv[canonical_mv["subject_id"].astype(str).isin(sids_src)].reset_index(drop=True)
    df_tgt = canonical_mv[canonical_mv["subject_id"].astype(str).isin(sids_tgt)].reset_index(drop=True)

    sp_src, scaler_src = _build_multihorizon_matched_splits(df_src, pkpd_cols, h_tup)
    sp_tgt, _ = _build_multihorizon_matched_splits(df_tgt, pkpd_cols, h_tup, external_scaler=scaler_src)
    tr_s, vt_s, vc_s = sp_src["train_fit"], sp_src["val_tune"], sp_src["val_cal"]
    tr_g, vt_g, vc_g, te_g = sp_tgt["train_fit"], sp_tgt["val_tune"], sp_tgt["val_cal"], sp_tgt["test"]

    src_teachers = [
        MiniGlucoseTCNPredictor(
            channels=32, depthwise_separable=False, horizons_minutes=h_tup, distill_weight=0.0,
            learning_rate=lr, batch_size=b_sz, max_epochs=epochs, seed=int(s), device=device,
        ).fit(tr_s["X"], tr_s["Y"], vt_s["X"], vt_s["Y"])
        for s in seeds
    ]
    tq_src_tr = np.mean(np.stack([t.predict_trajectory_quantiles(tr_s["X"]) for t in src_teachers], axis=0), axis=0)

    micro_2018_int8 = MiniGlucoseTCNPredictor(
        channels=12, depthwise_separable=True, horizons_minutes=h_tup, distill_weight=0.35,
        learning_rate=lr * 1.25, batch_size=b_sz, max_epochs=ep_student, seed=s0, device=device,
        model_id="iints-micro-c12-2018only-int8",
    ).fit(tr_s["X"], tr_s["Y"], vt_s["X"], vt_s["Y"], teacher_quantiles_train=tq_src_tr).quantize_int8()

    q_vc2018 = micro_2018_int8.predict_trajectory_quantiles(vc_s["X"])
    init_lo_2018: List[float] = []
    init_hi_2018: List[float] = []
    cals_zs_2018: Dict[int, LagSafeCQRCalibrator] = {}
    for h_i, hor in enumerate(h_tup):
        cal_2018 = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
            q_vc2018[:, h_i, 0], q_vc2018[:, h_i, 2], vc_s["Y"][:, h_i]
        )
        cals_zs_2018[hor] = cal_2018
        lo_r, hi_r = cal_2018.predict_intervals(np.array([200.0]), np.array([200.0]))
        init_lo_2018.append(float(200.0 - lo_r[0]))
        init_hi_2018.append(float(hi_r[0] - 200.0))

    # Variant 1: Frozen Zero-Shot 2018 INT8 (`0 B` mutable SRAM)
    q_zs_te2020 = micro_2018_int8.predict_trajectory_quantiles(te_g["X"])

    # Variant 2: Cold-Start Test-Only Lag-Safe Streaming (`1,232 B` SRAM, starts cold at t=0 of `te_g`)
    personalizer = LagSafeStreamingPersonalizer(micro_2018_int8, init_lo_2018, init_hi_2018)
    sram_bytes = personalizer.sram_mutable_bytes()
    q_stream_cold = np.empty_like(q_zs_te2020)
    lo_stream_cold = np.empty((len(te_g["X"]), len(h_tup)), dtype=np.float64)
    hi_stream_cold = np.empty((len(te_g["X"]), len(h_tup)), dtype=np.float64)

    # Variant 3: Continuous Wear Day-1-to-Test Lag-Safe Streaming (`1,232 B` SRAM, 1 pass, 0 batch storage!)
    q_stream_wear = np.empty_like(q_zs_te2020)
    lo_stream_wear = np.empty((len(te_g["X"]), len(h_tup)), dtype=np.float64)
    hi_stream_wear = np.empty((len(te_g["X"]), len(h_tup)), dtype=np.float64)

    # Variant 4: Offline 80-epoch Batch Head-300 Personalization Reference (`Round 7B` benchmark)
    q_batch_pers = q_zs_te2020.copy()
    q_batch_vc = micro_2018_int8.predict_trajectory_quantiles(vc_g["X"])

    for sid in sorted(set(te_g["subject_ids"].tolist())):
        m_te = te_g["subject_ids"] == sid
        sub_tts_te = {hor: te_g["target_ts_by_h"][hor][m_te] for hor in h_tup}
        res_cold = personalizer.replay_subject_stream(
            te_g["X"][m_te], te_g["Y"][m_te], te_g["origin_ts"][m_te], sub_tts_te
        )
        q_stream_cold[m_te] = res_cold["quantiles_mgdl"]
        lo_stream_cold[m_te] = res_cold["lower_90"]
        hi_stream_cold[m_te] = res_cold["upper_90"]

        # Concatenate full chronological wear (`tr_g -> vt_g -> vc_g -> te_g`) for single-pass online wear
        m_tr = tr_g["subject_ids"] == sid
        m_vt = vt_g["subject_ids"] == sid
        m_vc = vc_g["subject_ids"] == sid
        x_full = np.concatenate([tr_g["X"][m_tr], vt_g["X"][m_vt], vc_g["X"][m_vc], te_g["X"][m_te]], axis=0)
        y_full = np.concatenate([tr_g["Y"][m_tr], vt_g["Y"][m_vt], vc_g["Y"][m_vc], te_g["Y"][m_te]], axis=0)
        ots_full = np.concatenate([tr_g["origin_ts"][m_tr], vt_g["origin_ts"][m_vt], vc_g["origin_ts"][m_vc], te_g["origin_ts"][m_te]], axis=0)
        tts_full = {
            hor: np.concatenate(
                [
                    tr_g["target_ts_by_h"][hor][m_tr],
                    vt_g["target_ts_by_h"][hor][m_vt],
                    vc_g["target_ts_by_h"][hor][m_vc],
                    te_g["target_ts_by_h"][hor][m_te],
                ],
                axis=0,
            )
            for hor in h_tup
        }
        res_wear = personalizer.replay_subject_stream(x_full, y_full, ots_full, tts_full)
        n_te_sub = int(np.sum(m_te))
        q_stream_wear[m_te] = res_wear["quantiles_mgdl"][-n_te_sub:]
        lo_stream_wear[m_te] = res_wear["lower_90"][-n_te_sub:]
        hi_stream_wear[m_te] = res_wear["upper_90"][-n_te_sub:]

        # Offline batch personalization reference
        subj_batch_m = micro_2018_int8.personalize_head_only(
            tr_g["X"][m_tr], tr_g["Y"][m_tr], vt_g["X"][m_vt], vt_g["Y"][m_vt]
        )
        if np.any(m_vc):
            q_batch_vc[m_vc] = subj_batch_m.predict_trajectory_quantiles(vc_g["X"][m_vc])
        q_batch_pers[m_te] = subj_batch_m.predict_trajectory_quantiles(te_g["X"][m_te])

    stream_rows: List[Dict[str, Any]] = []
    stream_paired_rows: List[Dict[str, Any]] = []
    for h_i, hor in enumerate(h_tup):
        sw_te_g = SplitWindows(
            X=te_g["X"][:, :, 0],
            y=te_g["Y"][:, h_i],
            subject_ids=te_g["subject_ids"],
            window_start_ts=te_g["window_start_ts"],
            origin_ts=te_g["origin_ts"],
            target_ts=te_g["target_ts_by_h"][hor],
        )
        lo_zs, hi_zs = cals_zs_2018[hor].predict_intervals(q_zs_te2020[:, h_i, 0], q_zs_te2020[:, h_i, 2])
        cal_bp = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
            q_batch_vc[:, h_i, 0], q_batch_vc[:, h_i, 2], vc_g["Y"][:, h_i],
            subject_ids=vc_g["subject_ids"], origin_ts=vc_g["origin_ts"], target_ts=vc_g["target_ts_by_h"][hor],
        )
        lo_bp, hi_bp = cal_bp.predict_intervals(
            q_batch_pers[:, h_i, 0], q_batch_pers[:, h_i, 2],
            y_eval_for_causal_aci=sw_te_g.y, subject_ids=sw_te_g.subject_ids,
            origin_ts=sw_te_g.origin_ts, target_ts=sw_te_g.target_ts,
        )

        ev_s_map: Dict[str, Dict[str, Any]] = {}
        for sname, q_med, lo_s, hi_s, mut_b, batch_req in (
            ("zeroshot_2018_int8", q_zs_te2020[:, h_i, 1], lo_zs, hi_zs, 0, False),
            ("streaming_coldstart_10d_int8", q_stream_cold[:, h_i, 1], lo_stream_cold[:, h_i], hi_stream_cold[:, h_i], sram_bytes, False),
            ("streaming_continuous_wear_int8", q_stream_wear[:, h_i, 1], lo_stream_wear[:, h_i], hi_stream_wear[:, h_i], sram_bytes, False),
            ("offline_batch_head300_pers_int8", q_batch_pers[:, h_i, 1], lo_bp, hi_bp, 1200, True),
        ):
            ev_s = evaluate_predictions(sw_te_g, q_med, model_id=sname, lower_90=lo_s, upper_90=hi_s, conformal_alpha=0.10)
            idiag_s = evaluate_interval_calibration(sw_te_g.y, lo_s, hi_s, sw_te_g.subject_ids, alpha=0.10)
            by_rs = ev_s["by_glycemic_range"].set_index("glycemic_range")
            ev_s_map[sname] = ev_s
            stream_rows.append(
                {
                    "cohort_protocol": cohort_label,
                    "is_synthetic": quality.is_synthetic,
                    "horizon_minutes": int(hor),
                    "variant": sname,
                    "mutable_sram_bytes": int(mut_b),
                    "requires_historical_batch_storage": bool(batch_req),
                    "mae": ev_s["pooled"]["mae"],
                    "rmse": ev_s["pooled"]["rmse"],
                    "kovatchev_risk_rmse": ev_s["pooled"]["risk_space_rmse"],
                    "clarke_ab_pct": ev_s["pooled"]["clarke_ab_pct"],
                    "hypo_mae": float(by_rs.loc["hypo", "mae"]) if "hypo" in by_rs.index else float("nan"),
                    "pooled_coverage_pct": idiag_s["pooled_coverage_pct"],
                    "winkler_score": idiag_s["winkler_score"],
                }
            )

        for ref_s, cand_s in (
            ("zeroshot_2018_int8", "streaming_coldstart_10d_int8"),
            ("zeroshot_2018_int8", "streaming_continuous_wear_int8"),
            ("offline_batch_head300_pers_int8", "streaming_continuous_wear_int8"),
        ):
            comp_s = compare_models_by_subject(ev_s_map[ref_s], ev_s_map[cand_s])
            stream_paired_rows.append(
                {
                    "horizon_minutes": int(hor),
                    "reference": ref_s,
                    "candidate": cand_s,
                    "n_subjects": comp_s["n_subjects"],
                    "mean_delta_mae": comp_s["mean_delta_mae"],
                    "hodges_lehmann_delta": comp_s["hodges_lehmann_delta"],
                    "ci95_low": comp_s["ci95_delta_low"],
                    "ci95_high": comp_s["ci95_delta_high"],
                    "subjects_improved": comp_s["subjects_improved"],
                    "wilcoxon_p_raw": comp_s["wilcoxon_p_value"],
                    "exact_permutation_p_value": comp_s["exact_permutation_p_value"],
                }
            )

    pf9_df = pd.DataFrame(pareto_fault_rows)
    pp9_df = _finalize_paired_df(paired_r9a_rows)
    ep9_df = pd.DataFrame(episode_rows)
    st9_df = pd.DataFrame(stream_rows)
    sp9_df = _finalize_paired_df(stream_paired_rows)

    pf9_df.to_csv(out_dir / "round9_dual_head_fault_pareto.csv", index=False)
    pp9_df.to_csv(out_dir / "round9_dual_head_paired_tests.csv", index=False)
    ep9_df.to_csv(out_dir / "round9_episode_alarm_replay.csv", index=False)
    st9_df.to_csv(out_dir / "round9_streaming_online_2018_to_2020.csv", index=False)
    sp9_df.to_csv(out_dir / "round9_streaming_paired_tests.csv", index=False)

    return {
        "round": "round9_dual_head_physics_gate_and_episode_replay",
        "physics_gate_calibration": gate_cal_payload,
        "dual_head_fault_pareto": pf9_df.to_dict(orient="records"),
        "dual_head_paired_tests": pp9_df.to_dict(orient="records"),
        "episode_alarm_replay": ep9_df.to_dict(orient="records"),
        "streaming_online_summary": st9_df.to_dict(orient="records"),
        "streaming_paired_tests": sp9_df.to_dict(orient="records"),
    }


def run_scientific_campaign_round(
    round_name: CampaignRoundName,
    output_dir: Union[str, Path],
    *,
    dataset: Literal["ohiot1dm", "iints_virtual"] = "ohiot1dm",
    data_root: Optional[Union[str, Path]] = None,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    seeds: Sequence[int] = (42, 59, 76),
    max_epochs: int = 20,
    batch_size: int = 1024,
    learning_rate: float = 0.002,
    device: str = "auto",
    virtual_subjects: int = 6,
    seed: int = 42,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    d_root = Path(data_root) if data_root is not None else None
    need_mv = round_name in (
        "round3_multivariate_pkpd_ablation",
        "round4_patient_personalization",
        "round5_real_fault_robustness_and_trt_fp16",
        "round6_quantile_cqr_and_hypo_alert",
        "round7_mini_neural_pareto_distillation",
        "round8_fault_hardened_int8_mcu",
        "round9_dual_head_physics_gate_and_episode_replay",
    )

    if progress_callback:
        progress_callback(6.0, f"Loading {dataset} dataset (multivariate={need_mv}) for {round_name}")
    canonical, quality = _load_source_for_campaign(
        dataset, d_root, multivariate=need_mv, virtual_subjects=virtual_subjects, seed=seed
    )

    if round_name == "round1_conformal_calibration":
        res = _run_round1_conformal(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round2_risk_loss_and_atcn":
        res = _run_round2_risk_and_atcn(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round3_multivariate_pkpd_ablation":
        res = _run_round3_multivariate_pkpd(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round4_patient_personalization":
        res = _run_round4_personalization(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round5_real_fault_robustness_and_trt_fp16":
        res = _run_round5_robustness_and_trt(
            canonical, quality, out, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round6_quantile_cqr_and_hypo_alert":
        res = _run_round6_quantile_cqr_and_hypo_alert(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round7_mini_neural_pareto_distillation":
        res = _run_round7_mini_neural_pareto_distillation(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round8_fault_hardened_int8_mcu":
        res = _run_round8_fault_hardened_int8_mcu(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    elif round_name == "round9_dual_head_physics_gate_and_episode_replay":
        res = _run_round9_dual_head_physics_gate_and_episode_replay(
            canonical, quality, out, horizons=horizons_minutes, seeds=seeds, epochs=max_epochs, batch_size=batch_size, lr=learning_rate, device=device, progress=progress_callback
        )
    else:
        raise ValueError(f"Unsupported scientific campaign round: {round_name}")

    (out / "campaign_metadata.json").write_text(
        json.dumps(
            {
                "round_name": round_name,
                "dataset_id": quality.dataset_id,
                "is_synthetic": quality.is_synthetic,
                "clinical_use": False,
                "horizons_minutes": list(horizons_minutes),
                "seeds": list(seeds),
                "max_epochs": max_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return res
