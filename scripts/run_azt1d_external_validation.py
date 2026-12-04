"""Single-Shot Frozen External Validation on Official AZT1D (2025) Cohort.

Executes Protocol `IINTS-AZT1D-EXTVAL-FROZEN-V1` (`clinical_use=False`, `medical_device=False`):
1. Cryptographically verifies `preregistered_azt1d_protocol.json` + `.sha256`, the official
   Mendeley `AZT1D_2025_official.zip` archive (`CC BY 4.0`), `azt1d_adapter.py`, and all three
   frozen Round 8 `OhioT1DM` checkpoints (`Micro-C12 Std`, `Micro-C12 Fault-KD`, `Nano-C8 Fault-KD`)
   BEFORE running a single prediction.
2. Evaluates all `25 / 25` canonical `AZT1D` participants (`AZ01`..`AZ25`, zero post-hoc exclusions,
   zero retraining, zero scaler refitting, zero CQR recalibration, zero alarm threshold tuning).
3. Separates naturally measured real sensor/data issues (`synthetic_fault_superimposed=False`) from
   synthetically superimposed faults (`synthetic_fault_superimposed=True`).
4. Emits pooled, subgroup/domain-shift, paired statistical (`N=25`), natural-vs-synthetic fault,
   and continuous chronological episode-level replay tables (pooled + per participant), plus golden
   external `AZT1D` vectors for `#![no_std]` Rust/C99 parity verification and a full SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from iints.analysis.glycemic_math import winkler_interval_score  # noqa: E402
from iints.forecasting.conformal import evaluate_interval_calibration  # noqa: E402
from iints.forecasting.data.azt1d_adapter import (  # noqa: E402
    AZT1D_OFFICIAL_DOI,
    AZT1D_OFFICIAL_LICENSE,
    AZT1D_OFFICIAL_ZIP_SHA256,
    extract_azt1d_multihorizon_eval_bundle,
    load_azt1d_multivariate_dataset,
)
from iints.forecasting.data.windows import SplitWindows  # noqa: E402
from iints.forecasting.evaluation.episode_replay import (  # noqa: E402
    composite_multihorizon_hypo_risk,
    evaluate_episode_alarm_stream,
    inject_nocturnal_pisa_stream_events,
    linear_trend_hypo_risk,
)
from iints.forecasting.evaluation.metrics import (  # noqa: E402
    compare_models_by_subject,
    evaluate_hypo_event_detection,
    evaluate_predictions,
)
from iints.forecasting.evaluation.robustness import PerturbationSpec, perturb_windows  # noqa: E402
from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor  # noqa: E402
from iints.research.statistics import benjamini_hochberg_fdr, holm_bonferroni  # noqa: E402

# Published participant metadata from Khamesian et al. (2025) Manuscript.pdf Table I
AZT1D_PUBLISHED_DEMOGRAPHICS: Dict[str, Dict[str, Any]] = {
    "AZ01": {"a1c_pct": 7.2, "sex": "Male", "age_yr": 65},
    "AZ02": {"a1c_pct": 6.6, "sex": "Female", "age_yr": 67},
    "AZ03": {"a1c_pct": 5.1, "sex": "Male", "age_yr": 65},
    "AZ04": {"a1c_pct": 7.2, "sex": "Female", "age_yr": 69},
    "AZ05": {"a1c_pct": 6.5, "sex": "Male", "age_yr": 80},
    "AZ06": {"a1c_pct": 6.6, "sex": "Female", "age_yr": 77},
    "AZ07": {"a1c_pct": 6.8, "sex": "Male", "age_yr": 36},
    "AZ08": {"a1c_pct": 7.2, "sex": "Female", "age_yr": 66},
    "AZ09": {"a1c_pct": 8.2, "sex": "Female", "age_yr": 54},
    "AZ10": {"a1c_pct": 7.7, "sex": "Female", "age_yr": 71},
    "AZ11": {"a1c_pct": 7.3, "sex": "Male", "age_yr": 59},
    "AZ12": {"a1c_pct": 6.6, "sex": "Male", "age_yr": 43},
    "AZ13": {"a1c_pct": 6.7, "sex": "Male", "age_yr": 80},
    "AZ14": {"a1c_pct": 5.0, "sex": "Female", "age_yr": 32},
    "AZ15": {"a1c_pct": 5.9, "sex": "Female", "age_yr": 52},
    "AZ16": {"a1c_pct": 6.3, "sex": "Male", "age_yr": 40},
    "AZ17": {"a1c_pct": 7.1, "sex": "Female", "age_yr": 66},
    "AZ18": {"a1c_pct": 6.9, "sex": "Male", "age_yr": 65},
    "AZ19": {"a1c_pct": 6.2, "sex": "Male", "age_yr": 27},
    "AZ20": {"a1c_pct": 6.7, "sex": "Female", "age_yr": 61},
    "AZ21": {"a1c_pct": 6.4, "sex": "Female", "age_yr": 46},
    "AZ22": {"a1c_pct": 6.5, "sex": "Female", "age_yr": 46},
    "AZ23": {"a1c_pct": 5.7, "sex": "Female", "age_yr": 67},
    "AZ24": {"a1c_pct": 6.7, "sex": "Male", "age_yr": 74},
    "AZ25": {"a1c_pct": 6.8, "sex": "Male", "age_yr": 72},
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inject_stream_dropout_events(
    X_clean: np.ndarray,
    subject_ids: np.ndarray,
    origin_ts: np.ndarray,
    *,
    events_per_day: float = 2.5,
    dropout_steps: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Inject realistic 15-min (`3`-step) causal LOCF packet dropouts along continuous patient streams."""
    rng = np.random.default_rng(seed + 404)
    x_out = np.asarray(X_clean, dtype=np.float64).copy()
    sids = np.asarray(subject_ids, dtype=object)
    ots = np.asarray(origin_ts, dtype="datetime64[ns]")
    L = x_out.shape[1]

    for sid in sorted(set(sids.tolist())):
        idx = np.flatnonzero(sids == sid)
        order = idx[np.argsort(ots[idx], kind="mergesort")]
        n_days = max(1.0, len(order) * 5.0 / 1440.0)
        n_ev = max(1, int(round(events_per_day * n_days)))
        chosen: List[int] = []
        for pos in rng.permutation(len(order)):
            p_i = int(pos)
            if 4 <= p_i < len(order) - dropout_steps and all(abs(p_i - c) >= 16 for c in chosen):
                chosen.append(p_i)
                if len(chosen) >= n_ev:
                    break

        g_stream = x_out[order, -1, 0].copy()
        for c_pos in sorted(chosen):
            anchor_val = g_stream[c_pos - 1]
            g_stream[c_pos : c_pos + dropout_steps] = anchor_val

        t_ns = ots[order].astype(np.int64)
        for k_loc in range(len(order)):
            g_row = order[k_loc]
            cur_ns = t_ns[k_loc]
            for m_col in range(L):
                target_lag_ns = cur_ns - int((L - 1 - m_col) * 5 * 60 * 1_000_000_000)
                pos_lag = int(np.searchsorted(t_ns, target_lag_ns, side="left"))
                if 0 <= pos_lag < len(order) and abs(int(t_ns[pos_lag]) - target_lag_ns) <= int(90 * 1_000_000_000):
                    x_out[g_row, m_col, 0] = g_stream[pos_lag]
    return x_out


def _firmware_static_pi90(
    q_nh3: np.ndarray,
    cqr_lo: Sequence[float],
    cqr_hi: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact bare-metal C99/Rust `#![no_std]` static PI90 calculation (`zero` test-time recalibration)."""
    n, n_h, _ = q_nh3.shape
    lo = np.empty((n, n_h), dtype=np.float64)
    hi = np.empty((n, n_h), dtype=np.float64)
    for h_i in range(n_h):
        q05 = q_nh3[:, h_i, 0]
        q50 = q_nh3[:, h_i, 1]
        q95 = q_nh3[:, h_i, 2]
        lo[:, h_i] = np.clip(q05 - float(cqr_lo[h_i]), 20.0, q50)
        hi[:, h_i] = np.clip(q95 + float(cqr_hi[h_i]), q50, 600.0)
    return lo, hi


def _damped_linear_trend_multihorizon(X_win: np.ndarray, horizons: Sequence[int]) -> np.ndarray:
    """Causal 10-min velocity damped linear extrapolation baseline `G_t + min(h, 30) * dG/dt`."""
    g = np.asarray(X_win[:, :, 0], dtype=np.float64)
    vel = (g[:, -1] - g[:, -3]) / 10.0
    preds = [np.clip(g[:, -1] + min(float(h), 30.0) * vel, 20.0, 600.0) for h in horizons]
    return np.stack(preds, axis=1)


def _hypo_classification_metrics(y_true: np.ndarray, hypo_prob: np.ndarray, thr: float = 70.0) -> Tuple[float, float]:
    hd = evaluate_hypo_event_detection(y_true, hypo_prob, threshold_mgdl=thr)
    return float(hd["auroc"]), float(hd["average_precision"])


def run_external_validation(
    azt1d_extracted_root: Path,
    azt1d_zip_path: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    proto_path = out_dir / "preregistered_azt1d_protocol.json"
    proto_lock_path = out_dir / "preregistered_azt1d_protocol.sha256"
    if not proto_path.exists() or not proto_lock_path.exists():
        raise RuntimeError("ABORT: Pre-registered protocol lock files must exist BEFORE running external validation!")

    locked_lines = proto_lock_path.read_text(encoding="utf-8").strip().splitlines()
    expected_proto_sha = locked_lines[0].split()[0].strip()
    actual_proto_sha = _sha256(proto_path)
    if actual_proto_sha != expected_proto_sha:
        raise RuntimeError(
            f"ABORT: Protocol SHA-256 mismatch! Expected {expected_proto_sha}, found {actual_proto_sha}."
        )

    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    assert proto["clinical_use"] is False and proto["medical_device"] is False

    # 1. Cryptographically verify official AZT1D archive & adapter
    if azt1d_zip_path.exists():
        zip_sha = _sha256(azt1d_zip_path)
        assert zip_sha == AZT1D_OFFICIAL_ZIP_SHA256 == proto["external_dataset"]["official_zip_sha256"], (
            f"Official AZT1D ZIP SHA-256 mismatch: {zip_sha}"
        )
    else:
        raise FileNotFoundError(f"Official AZT1D ZIP missing at {azt1d_zip_path}")

    adapter_path = REPO_ROOT / proto["adapter_specification"]["module_path"]
    adapter_sha = _sha256(adapter_path)
    assert adapter_sha == proto["adapter_specification"]["adapter_sha256"], "Adapter modified after pre-registration!"

    # 2. Load & verify all 3 frozen Round 8 INT8 checkpoints BEFORE loading/predicting AZT1D
    frozen_predictors: Dict[str, MiniGlucoseTCNPredictor] = {}
    frozen_cqr: Dict[str, Tuple[List[float], List[float]]] = {}
    frozen_meta: Dict[str, Dict[str, Any]] = {}

    for m_spec in proto["frozen_models"]:
        vkey = str(m_spec["variant_key"])
        ckpt_path = REPO_ROOT / m_spec["checkpoint_relpath"]
        ckpt_sha = _sha256(ckpt_path)
        if ckpt_sha != m_spec["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch for {vkey}: {ckpt_sha}")
        ckpt_dict = json.loads(ckpt_path.read_text(encoding="utf-8"))
        pred = MiniGlucoseTCNPredictor.from_checkpoint_dict(ckpt_dict)
        assert pred.is_int8_quantized is True
        fp_bytes = pred.storage_footprint_bytes()["int8_bytes"]
        assert fp_bytes == int(m_spec["int8_rom_bytes"]), f"ROM footprint mismatch on {vkey}: {fp_bytes}"
        frozen_predictors[vkey] = pred
        frozen_cqr[vkey] = (list(m_spec["static_firmware_cqr_lo_mgdl"]), list(m_spec["static_firmware_cqr_hi_mgdl"]))
        frozen_meta[vkey] = m_spec

    # 3. Load all 25 canonical AZT1D subjects (`0` exclusions)
    horizons = tuple(int(h) for h in proto["inclusion_criteria"]["horizons_minutes"])
    exo_mean = proto["frozen_preprocessing_and_pkpd"]["frozen_ohiot1dm_train_fit_exo_mean"]
    exo_std = proto["frozen_preprocessing_and_pkpd"]["frozen_ohiot1dm_train_fit_exo_std"]

    canonical_mv, quality, modality_reports = load_azt1d_multivariate_dataset(azt1d_extracted_root)
    assert quality.is_synthetic is False
    assert quality.n_subjects == 25, f"Expected all 25 AZT1D subjects, got {quality.n_subjects}"

    bundle = extract_azt1d_multihorizon_eval_bundle(
        canonical_mv,
        exo_mean,
        exo_std,
        horizons_minutes=horizons,
        history_minutes=int(proto["inclusion_criteria"]["window_history_minutes"]),
        sample_interval_minutes=float(proto["inclusion_criteria"]["nominal_cadence_minutes"]),
    )
    X_std = bundle["X"]
    X_phys = bundle["X_unscaled_exo"]
    Y_all = bundle["Y"]
    sids = bundle["subject_ids"]
    ots = bundle["origin_ts"]
    ws_ts = bundle["window_start_ts"]
    tts_by_h = bundle["target_ts_by_h"]

    unique_subjects = sorted(set(sids.tolist()))
    assert len(unique_subjects) == 25, f"All 25 subjects must contribute windows; got {len(unique_subjects)}"

    # Identify naturally occurring real sensor anomalies on unmodified AZT1D windows
    g_win = X_std[:, :, 0]
    acc = g_win[:, 2:] - 2.0 * g_win[:, 1:-1] + g_win[:, :-2]
    rms_acc = np.sqrt(np.mean(acc * acc, axis=1))
    drop20 = g_win[:, -1] - g_win[:, -5]
    z_iact = X_std[:, -1, 2]
    nat_rough_mask = rms_acc >= 15.0
    nat_vdip_mask = (drop20 <= -20.0) & (z_iact <= 0.5) & ((Y_all[:, 1] - g_win[:, -1]) >= 15.0)

    # Identify windows whose window_start_ts occurred within 60 minutes after a real telemetry gap (`dt_prev_min > 6.5`)
    gap_ts_by_subj: Dict[str, np.ndarray] = {}
    for sid_k, grp_k in canonical_mv.groupby("subject_id", sort=True):
        gm = grp_k["dt_prev_min"].to_numpy(dtype=float) > 6.5
        gap_ts_by_subj[str(sid_k)] = grp_k.loc[gm, "timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)

    ws_ns = ws_ts.astype("datetime64[ns]").astype(np.int64)
    nat_post_gap_mask = np.zeros(len(X_std), dtype=bool)
    sixty_m_ns = int(60 * 60 * 1_000_000_000)
    for idx_w in range(len(X_std)):
        g_arr = gap_ts_by_subj.get(str(sids[idx_w]))
        if g_arr is not None and g_arr.size > 0:
            pos = int(np.searchsorted(g_arr, ws_ns[idx_w], side="right")) - 1
            if pos >= 0 and 0 <= (ws_ns[idx_w] - int(g_arr[pos])) <= sixty_m_ns:
                nat_post_gap_mask[idx_w] = True

    # Emit Table 1: Per-subject modality completeness, demographics & natural issues (`N=25`)
    mod_rows: List[Dict[str, Any]] = []
    for mr in modality_reports:
        sid = mr.subject_id
        dem = AZT1D_PUBLISHED_DEMOGRAPHICS[sid]
        m_sub = sids == sid
        sub_canon = canonical_mv[(canonical_mv["subject_id"] == sid) & (canonical_mv["is_valid"])]
        g_valid = sub_canon["glucose_mgdl"].to_numpy(dtype=float)
        mod_rows.append(
            {
                "subject_id": sid,
                "age_yr": dem["age_yr"],
                "age_ge_65": bool(dem["age_yr"] >= 65),
                "sex": dem["sex"],
                "published_a1c_pct": dem["a1c_pct"],
                "raw_filename": mr.raw_filename,
                "file_sha256_prefix": mr.file_sha256_prefix,
                "cgm_column_name": mr.cgm_column_name,
                "duration_days": mr.duration_days,
                "raw_row_count": mr.raw_row_count,
                "deduplicated_row_count": mr.deduplicated_row_count,
                "valid_cgm_row_count": mr.valid_cgm_row_count,
                "exact_duplicate_rows_dropped": mr.exact_duplicate_rows_dropped,
                "conflicting_timestamp_rows_rejected": mr.conflicting_timestamp_rows,
                "telemetry_gaps_gt6_5m": mr.telemetry_gaps_gt6_5m,
                "basal_valid_fraction": mr.basal_valid_fraction,
                "basal_ocr_out_of_bounds_rows_masked": mr.basal_ocr_out_of_bounds_rows,
                "bolus_event_count": mr.bolus_event_count,
                "total_bolus_units": mr.total_bolus_units,
                "mean_daily_bolus_units": round(mr.total_bolus_units / max(1.0, mr.duration_days), 2),
                "carb_event_count": mr.carb_event_count,
                "total_carbs_grams": mr.total_carbs_grams,
                "mean_daily_logged_carbs_g": round(mr.total_carbs_grams / max(1.0, mr.duration_days), 1),
                "tir_70_180_pct": round(100.0 * float(np.mean((g_valid >= 70.0) & (g_valid <= 180.0))), 2),
                "tbr_lt70_pct": round(100.0 * float(np.mean(g_valid < 70.0)), 2),
                "tbr_lt54_pct": round(100.0 * float(np.mean(g_valid < 54.0)), 2),
                "tar_gt180_pct": round(100.0 * float(np.mean(g_valid > 180.0)), 2),
                "n_eval_windows": int(np.sum(m_sub)),
                "natural_high_roughness_windows": int(np.sum(nat_rough_mask & m_sub)),
                "natural_spontaneous_vdip_windows": int(np.sum(nat_vdip_mask & m_sub)),
                "natural_post_gap_60m_windows": int(np.sum(nat_post_gap_mask & m_sub)),
                "max_iob_zscore_ohio_scaler": round(float(np.max(X_std[m_sub, -1, 1])), 2),
                "max_cob_zscore_ohio_scaler": round(float(np.max(X_std[m_sub, -1, 3])), 2),
            }
        )
    df_modality = pd.DataFrame(mod_rows)
    df_modality.to_csv(out_dir / "azt1d_subject_modality_and_natural_issues.csv", index=False)

    # 4. Run SINGLE-SHOT frozen predictions on unmodified clean AZT1D (`0` retraining / `0` tuning)
    q_clean_by_model: Dict[str, np.ndarray] = {}
    lo_static_by_model: Dict[str, np.ndarray] = {}
    hi_static_by_model: Dict[str, np.ndarray] = {}
    hypo_prob_by_model: Dict[str, np.ndarray] = {}

    for vkey, pred in frozen_predictors.items():
        q_nh3 = pred.predict_trajectory_quantiles(X_std)
        c_lo, c_hi = frozen_cqr[vkey]
        lo_s, hi_s = _firmware_static_pi90(q_nh3, c_lo, c_hi)
        hp = np.stack(
            [MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_nh3[:, h_i, :], threshold_mgdl=70.0) for h_i in range(len(horizons))],
            axis=1,
        )
        q_clean_by_model[vkey] = q_nh3
        lo_static_by_model[vkey] = lo_s
        hi_static_by_model[vkey] = hi_s
        hypo_prob_by_model[vkey] = hp

    y_pers = np.repeat(X_std[:, -1:, 0], len(horizons), axis=1)
    y_lin = _damped_linear_trend_multihorizon(X_std, horizons)

    # Evaluate clean multi-horizon summary + store evaluate_predictions objects for paired tests
    eval_objs: Dict[Tuple[int, str], Dict[str, Any]] = {}
    clean_summary_rows: List[Dict[str, Any]] = []
    per_subj_rows: List[Dict[str, Any]] = []
    interval_mode_rows: List[Dict[str, Any]] = []

    all_variants: List[Tuple[str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int]] = [
        ("persistence", y_pers, None, None, None, 0),
        ("linear_trend_damped", y_lin, None, None, None, 0),
    ]
    for vkey in ("iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"):
        all_variants.append(
            (
                vkey,
                q_clean_by_model[vkey][:, :, 1],
                lo_static_by_model[vkey],
                hi_static_by_model[vkey],
                hypo_prob_by_model[vkey],
                int(frozen_meta[vkey]["int8_rom_bytes"]),
            )
        )

    for h_i, hor in enumerate(horizons):
        sw_h = SplitWindows(
            X=X_std,
            y=Y_all[:, h_i],
            subject_ids=sids,
            window_start_ts=ws_ts,
            origin_ts=ots,
            target_ts=tts_by_h[hor],
        )
        y_h = Y_all[:, h_i]
        m_lt70 = y_h < 70.0
        m_lt54 = y_h < 54.0

        for vkey, y_mat, lo_mat, hi_mat, hp_mat, rom_b in all_variants:
            lo_h = lo_mat[:, h_i] if lo_mat is not None else None
            hi_h = hi_mat[:, h_i] if hi_mat is not None else None
            ev = evaluate_predictions(sw_h, y_mat[:, h_i], model_id=vkey, lower_90=lo_h, upper_90=hi_h)
            eval_objs[(hor, vkey)] = ev

            hypo70_mae = float(np.mean(np.abs(y_mat[m_lt70, h_i] - y_h[m_lt70]))) if np.any(m_lt70) else float("nan")
            hypo54_mae = float(np.mean(np.abs(y_mat[m_lt54, h_i] - y_h[m_lt54]))) if np.any(m_lt54) else float("nan")
            if hp_mat is not None:
                auroc, auprc = _hypo_classification_metrics(y_h, hp_mat[:, h_i], thr=70.0)
            elif vkey == "linear_trend_damped":
                auroc, auprc = _hypo_classification_metrics(y_h, linear_trend_hypo_risk(X_std, horizon_min=float(min(hor, 30))), thr=70.0)
            else:
                auroc, auprc = _hypo_classification_metrics(
                    y_h, np.clip((600.0 - y_mat[:, h_i]) / 580.0, 0.0, 1.0), thr=70.0
                )

            p_d = ev["pooled"]
            s_d = ev["subject_distribution"]
            clean_summary_rows.append(
                {
                    "horizon_minutes": hor,
                    "variant": vkey,
                    "int8_rom_bytes": rom_b,
                    "n_subjects": s_d["n_subjects"],
                    "n_windows": p_d["n_samples"],
                    "pooled_mae_mgdl": round(p_d["mae"], 4),
                    "subject_mean_mae_mgdl": round(s_d["mean_subject_mae"], 4),
                    "subject_sd_mae_mgdl": round(s_d["sd_subject_mae"], 4),
                    "subject_median_mae_mgdl": round(s_d["median_subject_mae"], 4),
                    "subject_iqr_mae_mgdl": round(s_d["iqr_subject_mae"], 4),
                    "pooled_rmse_mgdl": round(p_d["rmse"], 4),
                    "median_abs_error_mgdl": round(p_d["median_abs_error"], 4),
                    "bias_mgdl": round(p_d["bias"], 4),
                    "clarke_ab_pct": round(p_d["clarke_ab_pct"], 2),
                    "hypo_lt70_n": int(np.sum(m_lt70)),
                    "hypo_lt70_mae_mgdl": round(hypo70_mae, 4),
                    "hypo_lt54_n": int(np.sum(m_lt54)),
                    "hypo_lt54_mae_mgdl": round(hypo54_mae, 4),
                    "hypo_lt70_auroc": round(auroc, 4) if np.isfinite(auroc) else None,
                    "hypo_lt70_auprc": round(auprc, 4) if np.isfinite(auprc) else None,
                    "static_pi90_coverage_pct": round(p_d["coverage_90_pct"], 2) if lo_h is not None else None,
                    "static_pi90_subject_min_cov_pct": round(s_d["min_subject_pi_coverage_pct"], 2) if lo_h is not None else None,
                    "static_pi90_subject_median_cov_pct": round(s_d["median_subject_pi_coverage_pct"], 2) if lo_h is not None else None,
                    "static_pi90_subject_max_cov_pct": round(s_d["max_subject_pi_coverage_pct"], 2) if lo_h is not None else None,
                    "static_pi90_width_mgdl": round(p_d["mean_interval_width_mgdl"], 2) if lo_h is not None else None,
                    "static_pi90_winkler": round(p_d["winkler_90_score"], 2) if lo_h is not None else None,
                }
            )

            # Record per-participant metrics for +30m and +60m across all 25 subjects
            if hor in (30, 60):
                ps_df = ev["per_subject"].set_index("subject_id")
                for sid in unique_subjects:
                    m_s = sids == sid
                    m_s_h70 = m_s & m_lt70
                    dem = AZT1D_PUBLISHED_DEMOGRAPHICS[sid]
                    row_ps = ps_df.loc[sid]
                    per_subj_rows.append(
                        {
                            "horizon_minutes": hor,
                            "subject_id": sid,
                            "age_yr": dem["age_yr"],
                            "sex": dem["sex"],
                            "published_a1c_pct": dem["a1c_pct"],
                            "variant": vkey,
                            "n_windows": int(row_ps["n_samples"]),
                            "mae_mgdl": round(float(row_ps["mae"]), 4),
                            "rmse_mgdl": round(float(row_ps["rmse"]), 4),
                            "median_abs_error_mgdl": round(float(row_ps["median_abs_error"]), 4),
                            "bias_mgdl": round(float(row_ps["bias"]), 4),
                            "clarke_ab_pct": round(float(row_ps["clarke_ab_pct"]), 2),
                            "n_hypo_lt70": int(np.sum(m_s_h70)),
                            "hypo_lt70_mae_mgdl": round(float(np.mean(np.abs(y_mat[m_s_h70, h_i] - y_h[m_s_h70]))), 4)
                            if np.any(m_s_h70)
                            else None,
                            "static_pi90_coverage_pct": round(float(row_ps["coverage_90_pct"]), 2)
                            if lo_h is not None
                            else None,
                            "static_pi90_width_mgdl": round(float(row_ps["mean_interval_width_mgdl"]), 2)
                            if lo_h is not None
                            else None,
                        }
                    )

        # Interval calibration diagnostic (`raw_q05_q95_uncalibrated` vs `firmware_static_ohio_cqr`)
        for vkey in ("iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"):
            q_h = q_clean_by_model[vkey][:, h_i, :]
            for mode_lbl, lo_v, hi_v in (
                ("raw_uncalibrated_q05_q95", q_h[:, 0], q_h[:, 2]),
                ("firmware_static_ohio_cqr_zero_feedback", lo_static_by_model[vkey][:, h_i], hi_static_by_model[vkey][:, h_i]),
            ):
                ic = evaluate_interval_calibration(y_h, lo_v, hi_v, sids, alpha=0.10)
                interval_mode_rows.append(
                    {
                        "horizon_minutes": hor,
                        "variant": vkey,
                        "interval_mode": mode_lbl,
                        "pooled_coverage_pct": round(ic["pooled_coverage_pct"], 2),
                        "lower_miss_pct": round(100.0 * float(np.mean(y_h < lo_v)), 2),
                        "upper_miss_pct": round(100.0 * float(np.mean(y_h > hi_v)), 2),
                        "min_subject_coverage_pct": round(ic["min_subject_coverage_pct"], 2),
                        "median_subject_coverage_pct": round(ic["median_subject_coverage_pct"], 2),
                        "max_subject_coverage_pct": round(ic["max_subject_coverage_pct"], 2),
                        "hypo_lt70_coverage_pct": round(ic["hypo_cov_pct"], 2),
                        "mean_width_mgdl": round(ic["mean_width_mgdl"], 2),
                        "winkler_score": round(ic["winkler_score"], 2),
                    }
                )

    pd.DataFrame(clean_summary_rows).to_csv(out_dir / "azt1d_clean_multihorizon_summary.csv", index=False)
    pd.DataFrame(per_subj_rows).to_csv(out_dir / "azt1d_per_participant_metrics_30m_60m.csv", index=False)
    pd.DataFrame(interval_mode_rows).to_csv(out_dir / "azt1d_interval_calibration_modes.csv", index=False)

    # 5. Pre-specified domain-shift & subgroup stratification (`+30m` & `+60m`)
    ocr_affected_sids = {r["subject_id"] for r in mod_rows if r["basal_ocr_out_of_bounds_rows_masked"] > 0}
    age_ge65_sids = {sid for sid, d in AZT1D_PUBLISHED_DEMOGRAPHICS.items() if d["age_yr"] >= 65}
    high_tdd_sids = {"AZ01", "AZ11"}
    unann_meal_sids = {"AZ23"}
    standard_22_sids = set(unique_subjects) - high_tdd_sids - unann_meal_sids

    strata_defs: List[Tuple[str, set[str]]] = [
        ("all_25_subjects_primary", set(unique_subjects)),
        ("standard_logging_and_tdd_n22", standard_22_sids),
        ("high_insulin_tdd_AZ01_AZ11_n2", high_tdd_sids),
        ("zero_logged_carbs_AZ23_n1", unann_meal_sids),
        ("age_lt_65_n11", set(unique_subjects) - age_ge65_sids),
        ("age_ge_65_elderly_n14", age_ge65_sids),
        ("basal_ocr_clean_n17", set(unique_subjects) - ocr_affected_sids),
        ("basal_ocr_masked_n8", ocr_affected_sids),
    ]
    strata_rows: List[Dict[str, Any]] = []
    for st_name, st_sids in strata_defs:
        m_st = np.isin(sids, sorted(st_sids))
        for h_i, hor in ((1, 30), (2, 60)):
            y_st = Y_all[m_st, h_i]
            for vkey, y_mat, lo_mat, hi_mat, _hp_mat, _rb in all_variants:
                p_st = y_mat[m_st, h_i]
                cov_st = (
                    float(100.0 * np.mean((y_st >= lo_mat[m_st, h_i]) & (y_st <= hi_mat[m_st, h_i])))
                    if lo_mat is not None
                    else None
                )
                strata_rows.append(
                    {
                        "stratum": st_name,
                        "n_subjects": len(st_sids),
                        "n_windows": int(np.sum(m_st)),
                        "horizon_minutes": hor,
                        "variant": vkey,
                        "pooled_mae_mgdl": round(float(np.mean(np.abs(p_st - y_st))), 4),
                        "pooled_rmse_mgdl": round(float(np.sqrt(np.mean((p_st - y_st) ** 2))), 4),
                        "bias_mgdl": round(float(np.mean(p_st - y_st)), 4),
                        "static_pi90_coverage_pct": round(cov_st, 2) if cov_st is not None else None,
                    }
                )
    pd.DataFrame(strata_rows).to_csv(out_dir / "azt1d_domain_shift_strata.csv", index=False)

    # 6. Natural vs Synthetically Superimposed Sensor Fault Benchmark (`+30m` & `+60m`)
    fault_rows: List[Dict[str, Any]] = []
    fault_conditions: List[Tuple[str, bool, Any]] = [
        ("N1_all_unmodified_azt1d_windows", False, np.ones(len(X_std), dtype=bool)),
        ("N2_natural_high_roughness_rms_d2g_ge_15mgdl", False, nat_rough_mask),
        ("N3_natural_spontaneous_vdip_rebound", False, nat_vdip_mask),
        ("N4_natural_post_telemetry_gap_60m", False, nat_post_gap_mask),
        ("S_B1_synthetic_dropout_15m", True, PerturbationSpec("B_dropout_15m", "dropout_locf", 15.0, "locf_imputed")),
        ("S_B2_synthetic_dropout_30m", True, PerturbationSpec("B_dropout_30m", "dropout_locf", 30.0, "locf_imputed")),
        ("S_C1_synthetic_noise_15mgdl", True, PerturbationSpec("C_noise_15mgdl", "sensor_noise", 15.0, "degraded")),
        ("S_E1_synthetic_pisa_dip_25mgdl", True, PerturbationSpec("E_pisa_dip_25mgdl", "compression_pisa", 25.0, "degraded")),
        ("S_E2_synthetic_pisa_severe_40mgdl", True, PerturbationSpec("E_pisa_severe_40mgdl", "compression_pisa", 40.0, "degraded")),
    ]

    pisa40_eval_objs_30m: Dict[str, Dict[str, Any]] = {}

    for subset_id, is_syn, mask_or_spec in fault_conditions:
        if isinstance(mask_or_spec, np.ndarray):
            x_f = X_std[mask_or_spec]
            y_f = Y_all[mask_or_spec]
            sids_f = sids[mask_or_spec]
            ws_f = ws_ts[mask_or_spec]
            ots_f = ots[mask_or_spec]
            tts30_f = tts_by_h[30][mask_or_spec]
        else:
            x_f, _ = perturb_windows(X_std, mask_or_spec, sample_interval_minutes=5.0, seed=42)
            y_f = Y_all
            sids_f = sids
            ws_f = ws_ts
            ots_f = ots
            tts30_f = tts_by_h[30]

        if len(x_f) == 0:
            continue

        preds_f: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = {
            "persistence": (np.repeat(x_f[:, -1:, 0], len(horizons), axis=1), None, None),
            "linear_trend_damped": (_damped_linear_trend_multihorizon(x_f, horizons), None, None),
        }
        for vkey, pred in frozen_predictors.items():
            qf = pred.predict_trajectory_quantiles(x_f)
            clo, chi = frozen_cqr[vkey]
            lof, hif = _firmware_static_pi90(qf, clo, chi)
            preds_f[vkey] = (qf[:, :, 1], lof, hif)

            if subset_id == "S_E2_synthetic_pisa_severe_40mgdl":
                sw_p40 = SplitWindows(
                    X=x_f, y=y_f[:, 1], subject_ids=sids_f, window_start_ts=ws_f, origin_ts=ots_f, target_ts=tts30_f
                )
                pisa40_eval_objs_30m[vkey] = evaluate_predictions(sw_p40, qf[:, 1, 1], model_id=vkey)

        m_h70_30 = y_f[:, 1] < 70.0
        for vkey, (ym_f, lof, hif) in preds_f.items():
            cov30 = float(100.0 * np.mean((y_f[:, 1] >= lof[:, 1]) & (y_f[:, 1] <= hif[:, 1]))) if lof is not None else None
            wid30 = float(np.mean(hif[:, 1] - lof[:, 1])) if lof is not None else None
            wink30 = float(winkler_interval_score(y_f[:, 1], lof[:, 1], hif[:, 1], alpha=0.10)) if lof is not None else None
            fault_rows.append(
                {
                    "subset_id": subset_id,
                    "synthetic_fault_superimposed": is_syn,
                    "n_windows": int(len(x_f)),
                    "n_subjects_present": int(len(set(sids_f.tolist()))),
                    "variant": vkey,
                    "mae_30m_mgdl": round(float(np.mean(np.abs(ym_f[:, 1] - y_f[:, 1]))), 4),
                    "rmse_30m_mgdl": round(float(np.sqrt(np.mean((ym_f[:, 1] - y_f[:, 1]) ** 2))), 4),
                    "mae_60m_mgdl": round(float(np.mean(np.abs(ym_f[:, 2] - y_f[:, 2]))), 4),
                    "hypo_lt70_30m_mae_mgdl": round(float(np.mean(np.abs(ym_f[m_h70_30, 1] - y_f[m_h70_30, 1]))), 4)
                    if np.any(m_h70_30)
                    else None,
                    "static_pi90_30m_coverage_pct": round(cov30, 2) if cov30 is not None else None,
                    "static_pi90_30m_width_mgdl": round(wid30, 2) if wid30 is not None else None,
                    "static_pi90_30m_winkler": round(wink30, 2) if wink30 is not None else None,
                }
            )
    pd.DataFrame(fault_rows).to_csv(out_dir / "azt1d_natural_vs_synthetic_fault_benchmark.csv", index=False)

    # 7. Subject-Level (`N=25`) Paired Statistical Comparisons with Holm & BH Multiplicity Control
    paired_specs: List[Tuple[str, int, Dict[str, Any], Dict[str, Any]]] = [
        ("clean_30m_micro_std_vs_persistence", 30, eval_objs[(30, "persistence")], eval_objs[(30, "iints_micro_c12_std")]),
        ("clean_30m_micro_fault_kd_vs_persistence", 30, eval_objs[(30, "persistence")], eval_objs[(30, "iints_micro_c12_fault_kd")]),
        ("clean_30m_nano_fault_kd_vs_persistence", 30, eval_objs[(30, "persistence")], eval_objs[(30, "iints_nano_c8_fault_kd")]),
        ("clean_30m_micro_std_vs_linear_trend", 30, eval_objs[(30, "linear_trend_damped")], eval_objs[(30, "iints_micro_c12_std")]),
        ("clean_30m_micro_fault_kd_vs_linear_trend", 30, eval_objs[(30, "linear_trend_damped")], eval_objs[(30, "iints_micro_c12_fault_kd")]),
        ("clean_30m_micro_fault_kd_vs_micro_std", 30, eval_objs[(30, "iints_micro_c12_std")], eval_objs[(30, "iints_micro_c12_fault_kd")]),
        ("clean_60m_micro_std_vs_persistence", 60, eval_objs[(60, "persistence")], eval_objs[(60, "iints_micro_c12_std")]),
        ("clean_60m_micro_fault_kd_vs_persistence", 60, eval_objs[(60, "persistence")], eval_objs[(60, "iints_micro_c12_fault_kd")]),
        ("pisa40_30m_micro_fault_kd_vs_micro_std", 30, pisa40_eval_objs_30m["iints_micro_c12_std"], pisa40_eval_objs_30m["iints_micro_c12_fault_kd"]),
        ("pisa40_30m_nano_fault_kd_vs_micro_std", 30, pisa40_eval_objs_30m["iints_micro_c12_std"], pisa40_eval_objs_30m["iints_nano_c8_fault_kd"]),
    ]

    paired_rows: List[Dict[str, Any]] = []
    raw_pvals: List[float] = []
    for cmp_id, hor, ref_ev, cand_ev in paired_specs:
        cmp_res = compare_models_by_subject(ref_ev, cand_ev, seed=42)
        pv = float(cmp_res["wilcoxon_p_value"])
        raw_pvals.append(pv)
        paired_rows.append(
            {
                "comparison_id": cmp_id,
                "horizon_minutes": hor,
                "reference_model": cmp_res["reference_model"],
                "candidate_model": cmp_res["candidate_model"],
                "n_subjects": cmp_res["n_subjects"],
                "mean_mae_delta_mgdl": round(float(cmp_res["mean_delta_mae"]), 4),
                "median_mae_delta_mgdl": round(float(cmp_res["median_delta_mae"]), 4),
                "hodges_lehmann_delta_mgdl": round(float(cmp_res["hodges_lehmann_delta"]), 4),
                "bca_ci95_low_mgdl": round(float(cmp_res["ci95_delta_low"]), 4),
                "bca_ci95_high_mgdl": round(float(cmp_res["ci95_delta_high"]), 4),
                "subjects_improved_count": int(cmp_res["subjects_improved"]),
                "matched_rank_biserial": round(float(cmp_res["rank_biserial_r"]), 4),
                "wilcoxon_p_raw": pv,
                "sign_flip_p_raw": float(cmp_res["exact_permutation_p_value"]),
            }
        )
    p_holm = holm_bonferroni(raw_pvals)
    p_bh = benjamini_hochberg_fdr(raw_pvals)
    for idx_p, r_p in enumerate(paired_rows):
        r_p["wilcoxon_p_holm"] = float(p_holm[idx_p])
        r_p["wilcoxon_q_bh_fdr"] = float(p_bh[idx_p])
    pd.DataFrame(paired_rows).to_csv(out_dir / "azt1d_paired_statistical_tests.csv", index=False)

    # 8. Continuous Chronological Episode-Level Warning Replay (`N=25` Pooled + Per Participant)
    x_noc_pisa = inject_nocturnal_pisa_stream_events(
        X_std, sids, ots, events_per_night=1.8, dip_mgdl=35.0, seed=42
    )
    x_drop15 = _inject_stream_dropout_events(
        X_std, sids, ots, events_per_day=2.5, dropout_steps=3, seed=42
    )
    stream_envs = [
        ("R1_real_unmodified_azt1d", False, X_std),
        ("S1_real_azt1d_plus_synthetic_nocturnal_pisa_35mgdl", True, x_noc_pisa),
        ("S2_real_azt1d_plus_synthetic_15m_dropouts", True, x_drop15),
    ]
    fixed_rules = [
        (str(r["rule_id"]), float(r["threshold"]))
        for r in proto["fixed_episode_alarm_protocol"]["fixed_rules"]
    ]
    true_g = X_std[:, -1, 0]

    pooled_ep_rows: List[Dict[str, Any]] = []
    per_subj_ep_rows: List[Dict[str, Any]] = []

    for env_id, is_syn_env, x_env in stream_envs:
        stream_scores: List[Tuple[str, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]] = [
            ("linear_trend_damped", linear_trend_hypo_risk(x_env, horizon_min=30.0), None),
        ]
        for vkey, pred in frozen_predictors.items():
            q_env = pred.predict_trajectory_quantiles(x_env)
            clo, chi = frozen_cqr[vkey]
            lo_e, hi_e = _firmware_static_pi90(q_env, clo, chi)
            stream_scores.append(
                (vkey, composite_multihorizon_hypo_risk(q_env, threshold_mgdl=70.0), (lo_e[:, 1], hi_e[:, 1]))
            )

        for rule_id, f_thr in fixed_rules:
            for vkey, sc_vec, pi30_pair in stream_scores:
                p_ep = evaluate_episode_alarm_stream(
                    sids, ots, true_g, x_env[:, -1, 0], sc_vec,
                    alarm_threshold=f_thr, cooldown_minutes=30.0,
                )
                pooled_ep_rows.append(
                    {
                        "stream_environment": env_id,
                        "synthetic_fault_superimposed": is_syn_env,
                        "alarm_rule": rule_id,
                        "fixed_threshold": f_thr,
                        "variant": vkey,
                        **p_ep,
                    }
                )

                for sid in unique_subjects:
                    m_s = sids == sid
                    dem = AZT1D_PUBLISHED_DEMOGRAPHICS[sid]
                    s_ep = evaluate_episode_alarm_stream(
                        sids[m_s], ots[m_s], true_g[m_s], x_env[m_s, -1, 0], sc_vec[m_s],
                        alarm_threshold=f_thr, cooldown_minutes=30.0,
                    )
                    pi_cov = None
                    pi_wid = None
                    if pi30_pair is not None:
                        lo_s, hi_s = pi30_pair[0][m_s], pi30_pair[1][m_s]
                        y30_s = Y_all[m_s, 1]
                        pi_cov = round(float(100.0 * np.mean((y30_s >= lo_s) & (y30_s <= hi_s))), 2)
                        pi_wid = round(float(np.mean(hi_s - lo_s)), 2)

                    per_subj_ep_rows.append(
                        {
                            "subject_id": sid,
                            "age_yr": dem["age_yr"],
                            "sex": dem["sex"],
                            "stream_environment": env_id,
                            "synthetic_fault_superimposed": is_syn_env,
                            "alarm_rule": rule_id,
                            "fixed_threshold": f_thr,
                            "variant": vkey,
                            "patient_days": s_ep["patient_days"],
                            "n_preemptable_episodes_lt70": s_ep["n_preemptable_episodes_lt70"],
                            "n_preemptable_episodes_lt54": s_ep["n_preemptable_episodes_lt54"],
                            "episode_recall_lt70_pct": s_ep["episode_recall_lt70_pct"],
                            "episode_recall_lt54_pct": s_ep["episode_recall_lt54_pct"],
                            "median_lead_time_min": s_ep["median_lead_time_min"],
                            "false_alarms_per_day": s_ep["false_alarms_per_day"],
                            "nocturnal_false_alarms_per_night": s_ep["nocturnal_false_alarms_per_night"],
                            "alarm_ppv_pct": s_ep["alarm_ppv_pct"],
                            "static_pi90_cov_30m_pct": pi_cov,
                            "static_pi90_width_30m_mgdl": pi_wid,
                        }
                    )

    pd.DataFrame(pooled_ep_rows).to_csv(out_dir / "azt1d_episode_replay_pooled.csv", index=False)
    pd.DataFrame(per_subj_ep_rows).to_csv(out_dir / "azt1d_episode_replay_per_participant.csv", index=False)

    # 9. Export 25 representative real AZT1D physical windows (1 per subject) for `#![no_std]` Rust/C99 parity check
    parity_vectors: List[Dict[str, Any]] = []
    for sid in unique_subjects:
        first_idx = int(np.flatnonzero(sids == sid)[0])
        rec: Dict[str, Any] = {
            "subject_id": sid,
            "origin_ts": str(ots[first_idx]),
            "physical_window": X_phys[first_idx].round(6).tolist(),
            "standardized_window": X_std[first_idx].round(6).tolist(),
            "python_outputs": {},
        }
        for vkey in ("iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"):
            rec["python_outputs"][vkey] = {
                "quantiles_mgdl": q_clean_by_model[vkey][first_idx].round(5).tolist(),
                "pi90_lower_mgdl": lo_static_by_model[vkey][first_idx].round(5).tolist(),
                "pi90_upper_mgdl": hi_static_by_model[vkey][first_idx].round(5).tolist(),
                "hypo_prob": hypo_prob_by_model[vkey][first_idx].round(6).tolist(),
            }
        parity_vectors.append(rec)
    (out_dir / "azt1d_mcu_parity_vectors_25subjects.json").write_text(
        json.dumps({"clinical_use": False, "n_vectors": len(parity_vectors), "vectors": parity_vectors}, indent=2),
        encoding="utf-8",
    )

    # 10. High-level machine-readable validation summary + cryptographic artifact manifest
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    summary_payload = {
        "protocol_id": proto["protocol_id"],
        "protocol_sha256_verified_before_run": actual_proto_sha,
        "clinical_use": False,
        "medical_device": False,
        "retrained_on_azt1d": False,
        "recalibrated_on_azt1d": False,
        "threshold_tuned_on_azt1d": False,
        "git_head": git_head,
        "dataset": {
            "dataset_id": quality.dataset_id,
            "doi": AZT1D_OFFICIAL_DOI,
            "license": AZT1D_OFFICIAL_LICENSE,
            "official_zip_sha256": AZT1D_OFFICIAL_ZIP_SHA256,
            "n_subjects_evaluated": len(unique_subjects),
            "post_hoc_exclusions": 0,
            "total_deduplicated_rows": int(len(canonical_mv)),
            "total_valid_cgm_rows": int(quality.total_valid_rows),
            "total_common_origin_windows": int(len(X_std)),
            "total_patient_days_in_windows": round(float(len(X_std) * 5.0 / 1440.0), 2),
            "subjects_aged_ge_65": int(sum(1 for d in AZT1D_PUBLISHED_DEMOGRAPHICS.values() if d["age_yr"] >= 65)),
            "subjects_with_basal_ocr_outliers_masked": int(len(ocr_affected_sids)),
            "total_basal_ocr_outlier_rows_masked": int(sum(r["basal_ocr_out_of_bounds_rows_masked"] for r in mod_rows)),
            "total_conflicting_duplicate_rows_rejected": int(sum(r["conflicting_timestamp_rows_rejected"] for r in mod_rows)),
            "total_telemetry_gaps_gt6_5m": int(sum(r["telemetry_gaps_gt6_5m"] for r in mod_rows)),
            "natural_high_roughness_windows": int(np.sum(nat_rough_mask)),
            "natural_spontaneous_vdip_windows": int(np.sum(nat_vdip_mask)),
            "natural_post_gap_60m_windows": int(np.sum(nat_post_gap_mask)),
        },
    }
    (out_dir / "azt1d_validation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    code_files = [
        "src/iints/forecasting/data/azt1d_adapter.py",
        "src/iints/forecasting/models/mini_tcn.py",
        "src/iints/forecasting/evaluation/metrics.py",
        "src/iints/forecasting/evaluation/episode_replay.py",
        "src/iints/forecasting/evaluation/robustness.py",
        "scripts/run_azt1d_external_validation.py",
        "docs/neural_forecasting/PREREGISTERED_AZT1D_PROTOCOL.md",
    ]
    code_hashes = {rel: _sha256(REPO_ROOT / rel) for rel in code_files}
    out_files = []
    for f in sorted(out_dir.iterdir()):
        if f.is_file() and f.name != "artifact_manifest.json":
            out_files.append({"file": f.name, "size_bytes": f.stat().st_size, "sha256": _sha256(f)})

    manifest = {
        "protocol_id": proto["protocol_id"],
        "clinical_use": False,
        "medical_device": False,
        "git_head": git_head,
        "official_azt1d_zip_sha256": AZT1D_OFFICIAL_ZIP_SHA256,
        "preregistered_protocol_sha256": actual_proto_sha,
        "frozen_model_checkpoints": {
            m["variant_key"]: m["checkpoint_sha256"] for m in proto["frozen_models"]
        },
        "code_sha256": code_hashes,
        "output_artifacts": out_files,
    }
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-shot frozen external validation on AZT1D 2025.")
    parser.add_argument(
        "--azt1d-root",
        default=str(REPO_ROOT / "data" / "external" / "azt1d_2025" / "extracted" / "AZT1D 2025"),
    )
    parser.add_argument(
        "--azt1d-zip",
        default=str(REPO_ROOT / "data" / "external" / "azt1d_2025" / "AZT1D_2025_official.zip"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "results" / "azt1d_external_validation"),
    )
    args = parser.parse_args()
    summary = run_external_validation(Path(args.azt1d_root), Path(args.azt1d_zip), Path(args.output_dir))
    print("AZT1D_EXTERNAL_VALIDATION_COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
