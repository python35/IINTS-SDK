"""Generation v2 Evaluation: AZT1D Diagnostic Verification + Untouched HUPA-UCM External Validation.

Executes Protocol `IINTS-V2-HUPA-UCM-EXTVAL-FROZEN-V1` (`clinical_use=False`, `medical_device=False`):
1. Cryptographically verifies `preregistered_hupa_v2_protocol.json` + `.sha256`, all 25 official
   Mendeley `HUPA-UCM` publisher SHA-256s (`CC BY 4.0`), adapter/model SHA-256s, and frozen Round 8
   `OhioT1DM` checkpoints BEFORE running a single prediction on `HUPA-UCM`.
2. Leaves `results/azt1d_external_validation/` (`v1`) 100% immutable; writes diagnostic `v1 vs v2`
   results on `AZT1D` (`N=25`) to `results/azt1d_v2_diagnostic_comparison/` and untouched third-cohort
   external validation results on `HUPA-UCM` (`25` canonical CSVs) to `results/hupa_ucm_external_validation/`.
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
from iints.forecasting.data.azt1d_adapter import (  # noqa: E402
    extract_azt1d_multihorizon_eval_bundle,
    load_azt1d_multivariate_dataset,
)
from iints.forecasting.data.hupa_ucm_adapter import (  # noqa: E402
    HUPA_NATIVE_5MIN_CGM_SUBJECTS,
    extract_hupa_ucm_multihorizon_eval_bundle,
    load_hupa_ucm_multivariate_dataset,
)
from iints.forecasting.data.windows import SplitWindows  # noqa: E402
from iints.forecasting.evaluation.episode_replay import (  # noqa: E402
    composite_multihorizon_hypo_risk,
    evaluate_episode_alarm_stream,
    extract_hypoglycemia_episodes,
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
from iints.forecasting.models.tdd_adaptive_v2 import (  # noqa: E402
    CausalTDDAdaptiveExogenousScaler,
    FaultSafeOnlineStreamingV2,
    HypoPreservingPhysicsGatedV2,
)
from iints.research.statistics import benjamini_hochberg_fdr, holm_bonferroni  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _firmware_static_pi90(q_nh3: np.ndarray, cqr_lo: Sequence[float], cqr_hi: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    n, n_h, _ = q_nh3.shape
    lo = np.empty((n, n_h), dtype=np.float64)
    hi = np.empty((n, n_h), dtype=np.float64)
    for h_i in range(n_h):
        q05, q50, q95 = q_nh3[:, h_i, 0], q_nh3[:, h_i, 1], q_nh3[:, h_i, 2]
        lo[:, h_i] = np.clip(q05 - float(cqr_lo[h_i]), 20.0, q50)
        hi[:, h_i] = np.clip(q95 + float(cqr_hi[h_i]), q50, 600.0)
    return lo, hi


def _damped_linear_trend_multihorizon(X_win: np.ndarray, horizons: Sequence[int]) -> np.ndarray:
    g = np.asarray(X_win[:, :, 0], dtype=np.float64)
    vel = (g[:, -1] - g[:, -3]) / 10.0
    return np.stack([np.clip(g[:, -1] + min(float(h), 30.0) * vel, 20.0, 600.0) for h in horizons], axis=1)


def _evaluate_cadence_aware_episodes(
    subject_ids: np.ndarray,
    origin_ts: np.ndarray,
    true_clean_g: np.ndarray,
    risk_scores: np.ndarray,
    *,
    alarm_threshold: float,
    cooldown_minutes: float = 30.0,
    is_hupa_mixed_cadence: bool = False,
) -> Dict[str, Any]:
    """Cadence-accurate wrapper around episode replay (handles 15-min FreeStyle anchors cleanly)."""
    if not is_hupa_mixed_cadence:
        return evaluate_episode_alarm_stream(
            subject_ids, origin_ts, true_clean_g, true_clean_g, risk_scores,
            alarm_threshold=alarm_threshold, cooldown_minutes=cooldown_minutes,
        )

    sids = np.asarray(subject_ids, dtype=object)
    ots = np.asarray(origin_ts, dtype="datetime64[ns]")
    g_true = np.asarray(true_clean_g, dtype=np.float64)
    scores = np.asarray(risk_scores, dtype=np.float64)

    # On 15-min FreeStyle anchors, 2 consecutive anchors <70 = 30 min (<70 consensus >=15 min),
    # and pre-emptable requires >=1 prior >=70 anchor (15 min euglycemia)
    episodes = extract_hypoglycemia_episodes(
        sids, ots, g_true, threshold_mgdl=70.0, min_samples=2, merge_gap_minutes=30.0, max_segment_break_minutes=20.0
    )
    # Also mark episodes preceded by >=1 euglycemic 15-min anchor as pre-emptable
    cooldown_ns = int(cooldown_minutes * 60.0 * 1e9)
    max_lead_ns = int(90.0 * 60.0 * 1e9)
    min_lead_ns = int(5.0 * 60.0 * 1e9)

    dt_pd = pd.DatetimeIndex(ots)
    hr = dt_pd.hour.to_numpy(dtype=np.int32)
    noc_mask = (hr >= 23) | (hr < 6)
    step_mins = np.where(np.isin(sids, list(HUPA_NATIVE_5MIN_CGM_SUBJECTS)), 5.0, 15.0)
    patient_days = max(1e-6, float(np.sum(step_mins)) / 1440.0)
    nocturnal_nights = max(1e-6, float(np.sum(step_mins[noc_mask])) / 420.0)

    alarms_by_subj: Dict[str, List[int]] = {}
    n_true = 0
    n_false = 0
    n_noc_false = 0

    for sid in sorted(set(sids.tolist())):
        idx = np.flatnonzero(sids == sid)
        order = idx[np.argsort(ots[idx], kind="mergesort")]
        t_ns = ots[order].astype(np.int64)
        gt_s = g_true[order]
        sc_s = scores[order]
        nc_s = noc_mask[order]
        last_a = -10**18
        sa: List[int] = []
        for k in range(len(order)):
            cur_ns = int(t_ns[k])
            if (cur_ns - last_a) < cooldown_ns or gt_s[k] < 70.0:
                continue
            if sc_s[k] >= float(alarm_threshold):
                last_a = cur_ns
                sa.append(cur_ns)
                ew = np.searchsorted(t_ns, cur_ns + max_lead_ns, side="right")
                fut = gt_s[k + 1 : ew]
                if fut.size > 0 and np.any(fut < 70.0):
                    n_true += 1
                else:
                    n_false += 1
                    if nc_s[k]:
                        n_noc_false += 1
        alarms_by_subj[str(sid)] = sa

    pre_eps = [ep for ep in episodes if ep.pre_emptable]
    pre_l2 = [ep for ep in pre_eps if ep.is_level2_lt54]
    w70 = 0
    w54 = 0
    leads: List[float] = []
    for ep in pre_eps:
        ons = int(ep.onset_ts.astype("datetime64[ns]").astype(np.int64))
        hits = [a for a in alarms_by_subj.get(ep.subject_id, []) if (ons - max_lead_ns) <= a <= (ons - min_lead_ns)]
        if hits:
            w70 += 1
            if ep.is_level2_lt54:
                w54 += 1
            leads.append(float((ons - min(hits)) / (60.0 * 1e9)))

    tot_a = n_true + n_false
    l_arr = np.asarray(leads, dtype=np.float64)
    return {
        "alarm_threshold": float(alarm_threshold),
        "patient_days": round(patient_days, 2),
        "nocturnal_nights": round(nocturnal_nights, 2),
        "n_preemptable_episodes_lt70": len(pre_eps),
        "n_preemptable_episodes_lt54": len(pre_l2),
        "episode_recall_lt70_pct": (100.0 * w70 / len(pre_eps)) if pre_eps else float("nan"),
        "episode_recall_lt54_pct": (100.0 * w54 / len(pre_l2)) if pre_l2 else float("nan"),
        "median_lead_time_min": float(np.median(l_arr)) if l_arr.size else 0.0,
        "iqr25_lead_time_min": float(np.quantile(l_arr, 0.25)) if l_arr.size else 0.0,
        "iqr75_lead_time_min": float(np.quantile(l_arr, 0.75)) if l_arr.size else 0.0,
        "false_alarms_per_day": float(n_false / patient_days),
        "nocturnal_false_alarms_per_night": float(n_noc_false / nocturnal_nights),
        "total_alarms_per_day": float(tot_a / patient_days),
        "alarm_ppv_pct": (100.0 * n_true / tot_a) if tot_a > 0 else 0.0,
    }


def _evaluate_cohort_v1_vs_v2(
    *,
    cohort_name: str,
    bundle: Dict[str, Any],
    out_dir: Path,
    m_std: MiniGlucoseTCNPredictor,
    m_fkd: MiniGlucoseTCNPredictor,
    m_nano: MiniGlucoseTCNPredictor,
    cqr_map: Dict[str, Tuple[List[float], List[float]]],
    tdd_scaler: CausalTDDAdaptiveExogenousScaler,
    gated_v2: HypoPreservingPhysicsGatedV2,
    is_hupa_mixed_cadence: bool,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    horizons = (15, 30, 60, 90)
    X_v1 = bundle["X"]
    X_phys = bundle["X_unscaled_exo"]
    Y_all = bundle["Y"]
    sids = bundle["subject_ids"]
    ots = bundle["origin_ts"]
    ws_ts = bundle["window_start_ts"]
    tts_by_h = bundle["target_ts_by_h"]
    uniq_sids = sorted(set(sids.tolist()))

    # 1. Causal TDD-adaptive standardization (`16 B` SRAM)
    X_v2, rho_hist = tdd_scaler.transform_physical_streams(X_phys, sids, ots)

    # 2. Predictions on clean unmodified cohort
    y_pers = np.repeat(X_v1[:, -1:, 0], 4, axis=1)
    y_lin = _damped_linear_trend_multihorizon(X_v1, horizons)

    q_std = m_std.predict_trajectory_quantiles(X_v1)
    lo_std, hi_std = _firmware_static_pi90(q_std, *cqr_map["std"])
    hp_std = np.stack([MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_std[:, i, :], threshold_mgdl=70.0) for i in range(4)], axis=1)

    q_fkd = m_fkd.predict_trajectory_quantiles(X_v1)
    lo_fkd, hi_fkd = _firmware_static_pi90(q_fkd, *cqr_map["fkd"])
    hp_fkd = np.stack([MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_fkd[:, i, :], threshold_mgdl=70.0) for i in range(4)], axis=1)

    q_nano = m_nano.predict_trajectory_quantiles(X_v1)
    lo_nano, hi_nano = _firmware_static_pi90(q_nano, *cqr_map["nano"])
    hp_nano = np.stack([MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_nano[:, i, :], threshold_mgdl=70.0) for i in range(4)], axis=1)

    res_v2_stat = gated_v2.predict_standardized(X_v2)
    streamer = FaultSafeOnlineStreamingV2(gated_v2)
    res_v2_onl = streamer.replay_cohort_streams(X_v2, sids, ots, tts_by_h)

    variants = [
        ("persistence", y_pers, None, None, None, 0, 0),
        ("linear_trend_damped", y_lin, None, None, None, 0, 0),
        ("v1_micro_c12_std", q_std[:, :, 1], lo_std, hi_std, hp_std, 1964, 16),
        ("v1_micro_c12_fault_kd", q_fkd[:, :, 1], lo_fkd, hi_fkd, hp_fkd, 1964, 16),
        ("v1_nano_c8_fault_kd", q_nano[:, :, 1], lo_nano, hi_nano, hp_nano, 1216, 16),
        ("v2_tdd_physics_gated_static", res_v2_stat["quantiles_mgdl"][:, :, 1], res_v2_stat["lower_90"], res_v2_stat["upper_90"], res_v2_stat["hypo_prob"], 3196, 32),
        ("v2_tdd_physics_gated_online_quarantined", res_v2_onl["quantiles_mgdl"][:, :, 1], res_v2_onl["lower_90"], res_v2_onl["upper_90"], res_v2_onl["hypo_prob"], 3196, 1264),
    ]

    eval_objs: Dict[Tuple[int, str], Dict[str, Any]] = {}
    clean_rows: List[Dict[str, Any]] = []
    subj_rows: List[Dict[str, Any]] = []

    for h_i, hor in enumerate(horizons):
        y_h = Y_all[:, h_i]
        m_lt70 = y_h < 70.0
        m_lt54 = y_h < 54.0
        sw_h = SplitWindows(X=X_v1, y=y_h, subject_ids=sids, window_start_ts=ws_ts, origin_ts=ots, target_ts=tts_by_h[hor])

        for vkey, y_mat, lo_m, hi_m, hp_m, rom_b, sram_b in variants:
            lo_h = lo_m[:, h_i] if lo_m is not None else None
            hi_h = hi_m[:, h_i] if hi_m is not None else None
            ev = evaluate_predictions(sw_h, y_mat[:, h_i], model_id=vkey, lower_90=lo_h, upper_90=hi_h)
            eval_objs[(hor, vkey)] = ev

            if hp_m is not None:
                hd = evaluate_hypo_event_detection(y_h, hp_m[:, h_i], threshold_mgdl=70.0)
            elif vkey == "linear_trend_damped":
                hd = evaluate_hypo_event_detection(y_h, linear_trend_hypo_risk(X_v1, horizon_min=float(min(hor, 30))), threshold_mgdl=70.0)
            else:
                hd = evaluate_hypo_event_detection(y_h, np.clip((600.0 - y_mat[:, h_i]) / 580.0, 0.0, 1.0), threshold_mgdl=70.0)

            pd_m = ev["pooled"]
            sd_m = ev["subject_distribution"]
            clean_rows.append(
                {
                    "cohort": cohort_name,
                    "horizon_minutes": hor,
                    "variant": vkey,
                    "int8_rom_bytes": rom_b,
                    "persistent_sram_bytes": sram_b,
                    "n_subjects": sd_m["n_subjects"],
                    "n_windows": pd_m["n_samples"],
                    "pooled_mae_mgdl": round(pd_m["mae"], 4),
                    "subject_mean_mae_mgdl": round(sd_m["mean_subject_mae"], 4),
                    "subject_sd_mae_mgdl": round(sd_m["sd_subject_mae"], 4),
                    "subject_median_mae_mgdl": round(sd_m["median_subject_mae"], 4),
                    "pooled_rmse_mgdl": round(pd_m["rmse"], 4),
                    "bias_mgdl": round(pd_m["bias"], 4),
                    "clarke_ab_pct": round(pd_m["clarke_ab_pct"], 2),
                    "hypo_lt70_n": int(np.sum(m_lt70)),
                    "hypo_lt70_mae_mgdl": round(float(np.mean(np.abs(y_mat[m_lt70, h_i] - y_h[m_lt70]))), 4) if np.any(m_lt70) else None,
                    "hypo_lt54_n": int(np.sum(m_lt54)),
                    "hypo_lt54_mae_mgdl": round(float(np.mean(np.abs(y_mat[m_lt54, h_i] - y_h[m_lt54]))), 4) if np.any(m_lt54) else None,
                    "hypo_lt70_auroc": round(float(hd["auroc"]), 4) if np.isfinite(hd["auroc"]) else None,
                    "hypo_lt70_auprc": round(float(hd["average_precision"]), 4) if np.isfinite(hd["average_precision"]) else None,
                    "pi90_coverage_pct": round(pd_m["coverage_90_pct"], 2) if lo_h is not None else None,
                    "pi90_subject_min_cov_pct": round(sd_m["min_subject_pi_coverage_pct"], 2) if lo_h is not None else None,
                    "pi90_subject_median_cov_pct": round(sd_m["median_subject_pi_coverage_pct"], 2) if lo_h is not None else None,
                    "pi90_subject_max_cov_pct": round(sd_m["max_subject_pi_coverage_pct"], 2) if lo_h is not None else None,
                    "pi90_width_mgdl": round(pd_m["mean_interval_width_mgdl"], 2) if lo_h is not None else None,
                    "pi90_winkler": round(pd_m["winkler_90_score"], 2) if lo_h is not None else None,
                }
            )

            if hor in (30, 60):
                ps_df = ev["per_subject"].set_index("subject_id")
                for sid in uniq_sids:
                    m_s = sids == sid
                    m_sh70 = m_s & m_lt70
                    rps = ps_df.loc[sid]
                    subj_rows.append(
                        {
                            "cohort": cohort_name,
                            "horizon_minutes": hor,
                            "subject_id": sid,
                            "variant": vkey,
                            "n_windows": int(rps["n_samples"]),
                            "mae_mgdl": round(float(rps["mae"]), 4),
                            "rmse_mgdl": round(float(rps["rmse"]), 4),
                            "bias_mgdl": round(float(rps["bias"]), 4),
                            "clarke_ab_pct": round(float(rps["clarke_ab_pct"]), 2),
                            "hypo_lt70_mae_mgdl": round(float(np.mean(np.abs(y_mat[m_sh70, h_i] - y_h[m_sh70]))), 4) if np.any(m_sh70) else None,
                            "pi90_coverage_pct": round(float(rps["coverage_90_pct"]), 2) if lo_h is not None else None,
                            "pi90_width_mgdl": round(float(rps["mean_interval_width_mgdl"]), 2) if lo_h is not None else None,
                            "max_v1_iob_z": round(float(np.max(X_v1[m_s, -1, 1])), 2),
                            "max_v2_iob_z": round(float(np.max(X_v2[m_s, -1, 1])), 2),
                            "max_tdd_rho_iob": round(float(np.max(rho_hist[m_s, 0])), 2),
                        }
                    )

    pd.DataFrame(clean_rows).to_csv(out_dir / f"{cohort_name}_clean_multihorizon_v1_vs_v2.csv", index=False)
    pd.DataFrame(subj_rows).to_csv(out_dir / f"{cohort_name}_per_participant_v1_vs_v2.csv", index=False)

    # 3. Natural vs Synthetic Fault Benchmark (+30m & +60m)
    g_w = X_v1[:, :, 0]
    acc = g_w[:, 2:] - 2.0 * g_w[:, 1:-1] + g_w[:, :-2]
    rms_acc = np.sqrt(np.mean(acc * acc, axis=1))
    drop20 = g_w[:, -1] - g_w[:, -5]
    nat_rough = rms_acc >= 15.0
    nat_vdip = (drop20 <= -20.0) & (X_v2[:, -1, 2] <= 0.5) & ((Y_all[:, 1] - g_w[:, -1]) >= 15.0)

    fault_specs: List[Tuple[str, bool, Any]] = [
        ("N1_all_unmodified_windows", False, np.ones(len(X_v1), dtype=bool)),
        ("N2_natural_high_roughness_gt15", False, nat_rough),
        ("N3_natural_spontaneous_vdip_rebound", False, nat_vdip),
        ("S_B1_synthetic_dropout_15m", True, PerturbationSpec("B_dropout_15m", "dropout_locf", 15.0, "locf_imputed")),
        ("S_C1_synthetic_noise_15mgdl", True, PerturbationSpec("C_noise_15mgdl", "sensor_noise", 15.0, "degraded")),
        ("S_E1_synthetic_pisa_dip_25mgdl", True, PerturbationSpec("E_pisa_dip_25mgdl", "compression_pisa", 25.0, "degraded")),
        ("S_E2_synthetic_pisa_severe_40mgdl", True, PerturbationSpec("E_pisa_severe_40mgdl", "compression_pisa", 40.0, "degraded")),
    ]

    fault_rows: List[Dict[str, Any]] = []
    pisa40_eval_30m: Dict[str, Dict[str, Any]] = {}

    for sub_id, is_syn, mask_or_spec in fault_specs:
        if isinstance(mask_or_spec, np.ndarray):
            xv1_f = X_v1[mask_or_spec]
            xv2_f = X_v2[mask_or_spec]
            y_f = Y_all[mask_or_spec]
            s_f = sids[mask_or_spec]
            ws_f = ws_ts[mask_or_spec]
            ots_f = ots[mask_or_spec]
            tts30_f = tts_by_h[30][mask_or_spec]
        else:
            xv1_f, _ = perturb_windows(X_v1, mask_or_spec, sample_interval_minutes=5.0, seed=42)
            # Identical CGM perturbation on channel 0 of X_v2!
            xv2_f = X_v2.copy()
            xv2_f[:, :, 0] = xv1_f[:, :, 0]
            y_f = Y_all
            s_f = sids
            ws_f = ws_ts
            ots_f = ots
            tts30_f = tts_by_h[30]

        if len(xv1_f) == 0:
            continue

        qf_std = m_std.predict_trajectory_quantiles(xv1_f)
        lof_s, hif_s = _firmware_static_pi90(qf_std, *cqr_map["std"])
        qf_fkd = m_fkd.predict_trajectory_quantiles(xv1_f)
        lof_f, hif_f = _firmware_static_pi90(qf_fkd, *cqr_map["fkd"])
        qf_nano = m_nano.predict_trajectory_quantiles(xv1_f)
        lof_n, hif_n = _firmware_static_pi90(qf_nano, *cqr_map["nano"])
        rv2_f = gated_v2.predict_standardized(xv2_f)

        f_variants: List[Tuple[str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = [
            ("persistence", np.repeat(xv1_f[:, -1:, 0], 4, axis=1), None, None),
            ("linear_trend_damped", _damped_linear_trend_multihorizon(xv1_f, horizons), None, None),
            ("v1_micro_c12_std", qf_std[:, :, 1], lof_s, hif_s),
            ("v1_micro_c12_fault_kd", qf_fkd[:, :, 1], lof_f, hif_f),
            ("v1_nano_c8_fault_kd", qf_nano[:, :, 1], lof_n, hif_n),
            ("v2_tdd_physics_gated_static", rv2_f["quantiles_mgdl"][:, :, 1], rv2_f["lower_90"], rv2_f["upper_90"]),
        ]
        for vkey, ym_f, lof, hif in f_variants:
            if sub_id == "S_E2_synthetic_pisa_severe_40mgdl" and vkey in ("v1_micro_c12_std", "v1_micro_c12_fault_kd", "v2_tdd_physics_gated_static"):
                sw_p = SplitWindows(X=xv1_f, y=y_f[:, 1], subject_ids=s_f, window_start_ts=ws_f, origin_ts=ots_f, target_ts=tts30_f)
                pisa40_eval_30m[vkey] = evaluate_predictions(sw_p, ym_f[:, 1], model_id=vkey)

            cov30 = float(100.0 * np.mean((y_f[:, 1] >= lof[:, 1]) & (y_f[:, 1] <= hif[:, 1]))) if lof is not None else None
            wink30 = float(winkler_interval_score(y_f[:, 1], lof[:, 1], hif[:, 1], alpha=0.10)) if lof is not None else None
            fault_rows.append(
                {
                    "cohort": cohort_name,
                    "subset_id": sub_id,
                    "synthetic_fault_superimposed": is_syn,
                    "n_windows": int(len(xv1_f)),
                    "variant": vkey,
                    "mae_30m_mgdl": round(float(np.mean(np.abs(ym_f[:, 1] - y_f[:, 1]))), 4),
                    "mae_60m_mgdl": round(float(np.mean(np.abs(ym_f[:, 2] - y_f[:, 2]))), 4),
                    "pi90_30m_coverage_pct": round(cov30, 2) if cov30 is not None else None,
                    "pi90_30m_winkler": round(wink30, 2) if wink30 is not None else None,
                }
            )
    pd.DataFrame(fault_rows).to_csv(out_dir / f"{cohort_name}_fault_benchmark_v1_vs_v2.csv", index=False)

    # 4. Continuous Chronological Episode Replay (`R1` Clean vs `S1` Nocturnal PISA — including Online Quarantined!)
    xv1_pisa = inject_nocturnal_pisa_stream_events(X_v1, sids, ots, events_per_night=1.8, dip_mgdl=35.0, seed=42)
    xv2_pisa = X_v2.copy()
    xv2_pisa[:, :, 0] = xv1_pisa[:, :, 0]

    ep_rows: List[Dict[str, Any]] = []
    true_g = X_v1[:, -1, 0]
    for env_id, is_syn_e, xv1_e, xv2_e in (
        ("R1_real_unmodified", False, X_v1, X_v2),
        ("S1_real_plus_nocturnal_pisa_35mgdl", True, xv1_pisa, xv2_pisa),
    ):
        qe_std = m_std.predict_trajectory_quantiles(xv1_e)
        qe_fkd = m_fkd.predict_trajectory_quantiles(xv1_e)
        qe_nano = m_nano.predict_trajectory_quantiles(xv1_e)
        re_v2s = gated_v2.predict_standardized(xv2_e)
        re_v2o = streamer.replay_cohort_streams(xv2_e, sids, ots, tts_by_h)

        sc_models = [
            ("linear_trend_damped", linear_trend_hypo_risk(xv1_e, horizon_min=30.0)),
            ("v1_micro_c12_std", composite_multihorizon_hypo_risk(qe_std, threshold_mgdl=70.0)),
            ("v1_micro_c12_fault_kd", composite_multihorizon_hypo_risk(qe_fkd, threshold_mgdl=70.0)),
            ("v1_nano_c8_fault_kd", composite_multihorizon_hypo_risk(qe_nano, threshold_mgdl=70.0)),
            ("v2_tdd_physics_gated_static", composite_multihorizon_hypo_risk(re_v2s["quantiles_mgdl"], threshold_mgdl=70.0)),
            ("v2_tdd_physics_gated_online_quarantined", composite_multihorizon_hypo_risk(re_v2o["quantiles_mgdl"], threshold_mgdl=70.0)),
        ]
        for rule_id, f_thr in (("Rule_F1_fixed_p50", 0.50), ("Rule_F2_fixed_p35", 0.35)):
            for vkey, sc_vec in sc_models:
                ep_m = _evaluate_cadence_aware_episodes(
                    sids, ots, true_g, sc_vec,
                    alarm_threshold=f_thr, cooldown_minutes=30.0, is_hupa_mixed_cadence=is_hupa_mixed_cadence,
                )
                ep_rows.append(
                    {
                        "cohort": cohort_name,
                        "stream_environment": env_id,
                        "synthetic_fault_superimposed": is_syn_e,
                        "alarm_rule": rule_id,
                        "variant": vkey,
                        **ep_m,
                        "online_quarantined_updates": re_v2o["fault_updates_quarantined"] if "online" in vkey else None,
                    }
                )
    pd.DataFrame(ep_rows).to_csv(out_dir / f"{cohort_name}_episode_replay_v1_vs_v2.csv", index=False)

    # 5. Subject-Level Paired Statistical Comparisons
    paired_specs = [
        ("clean_30m_v2_static_vs_persistence", 30, eval_objs[(30, "persistence")], eval_objs[(30, "v2_tdd_physics_gated_static")]),
        ("clean_30m_v2_online_vs_persistence", 30, eval_objs[(30, "persistence")], eval_objs[(30, "v2_tdd_physics_gated_online_quarantined")]),
        ("clean_30m_v2_static_vs_v1_fault_kd", 30, eval_objs[(30, "v1_micro_c12_fault_kd")], eval_objs[(30, "v2_tdd_physics_gated_static")]),
        ("clean_30m_v2_online_vs_v1_micro_std", 30, eval_objs[(30, "v1_micro_c12_std")], eval_objs[(30, "v2_tdd_physics_gated_online_quarantined")]),
        ("clean_60m_v2_static_vs_persistence", 60, eval_objs[(60, "persistence")], eval_objs[(60, "v2_tdd_physics_gated_static")]),
        ("clean_60m_v2_online_vs_v1_micro_std", 60, eval_objs[(60, "v1_micro_c12_std")], eval_objs[(60, "v2_tdd_physics_gated_online_quarantined")]),
        ("pisa40_30m_v2_static_vs_v1_micro_std", 30, pisa40_eval_30m["v1_micro_c12_std"], pisa40_eval_30m["v2_tdd_physics_gated_static"]),
    ]
    paired_rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for cid, hor, rev, cev in paired_specs:
        cr = compare_models_by_subject(rev, cev, seed=42)
        pv = float(cr["wilcoxon_p_value"])
        raw_ps.append(pv)
        paired_rows.append(
            {
                "cohort": cohort_name,
                "comparison_id": cid,
                "horizon_minutes": hor,
                "reference_model": cr["reference_model"],
                "candidate_model": cr["candidate_model"],
                "n_subjects": cr["n_subjects"],
                "mean_mae_delta_mgdl": round(float(cr["mean_delta_mae"]), 4),
                "median_mae_delta_mgdl": round(float(cr["median_delta_mae"]), 4),
                "bca_ci95_low_mgdl": round(float(cr["ci95_delta_low"]), 4),
                "bca_ci95_high_mgdl": round(float(cr["ci95_delta_high"]), 4),
                "subjects_improved_count": int(cr["subjects_improved"]),
                "wilcoxon_p_raw": pv,
                "sign_flip_p_raw": float(cr["exact_permutation_p_value"]),
            }
        )
    ph = holm_bonferroni(raw_ps)
    pb = benjamini_hochberg_fdr(raw_ps)
    for i_p, rp in enumerate(paired_rows):
        rp["wilcoxon_p_holm"] = float(ph[i_p])
        rp["wilcoxon_q_bh_fdr"] = float(pb[i_p])
    pd.DataFrame(paired_rows).to_csv(out_dir / f"{cohort_name}_paired_tests_v1_vs_v2.csv", index=False)

    return {
        "cohort": cohort_name,
        "n_subjects_with_windows": len(uniq_sids),
        "n_windows": int(len(X_v1)),
        "clean_gate_active_fraction_pct": round(100.0 * float(np.mean(res_v2_stat["diagnostics"]["fault_branch_executed"])), 2),
        "online_updates_applied": int(res_v2_onl["updates_applied"]),
        "online_fault_updates_quarantined_clean": int(res_v2_onl["fault_updates_quarantined"]),
    }


def main() -> None:
    hupa_out = REPO_ROOT / "results" / "hupa_ucm_external_validation"
    azt_out = REPO_ROOT / "results" / "azt1d_v2_diagnostic_comparison"
    proto_path = hupa_out / "preregistered_hupa_v2_protocol.json"
    lock_path = hupa_out / "preregistered_hupa_v2_protocol.sha256"

    if not proto_path.exists() or not lock_path.exists():
        raise RuntimeError("ABORT: Pre-registered v2 protocol lock missing!")
    exp_proto_sha = lock_path.read_text(encoding="utf-8").splitlines()[0].split()[0].strip()
    act_proto_sha = _sha256(proto_path)
    if act_proto_sha != exp_proto_sha:
        raise RuntimeError(f"ABORT: Protocol SHA-256 mismatch ({act_proto_sha} != {exp_proto_sha})")

    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    assert proto["clinical_use"] is False and proto["medical_device"] is False

    # Verify code & official HUPA-UCM publisher SHA-256 manifest
    locks = proto["code_and_checkpoint_sha256_locks"]
    assert _sha256(REPO_ROOT / "src/iints/forecasting/data/hupa_ucm_adapter.py") == locks["hupa_ucm_adapter_py"]
    assert _sha256(REPO_ROOT / "src/iints/forecasting/models/tdd_adaptive_v2.py") == locks["tdd_adaptive_v2_py"]
    assert _sha256(REPO_ROOT / "deploy/mcu_nostd/src/tdd_adaptive_v2.rs") == locks["tdd_adaptive_v2_rs"]

    hupa_manifest_path = REPO_ROOT / "data/external/hupa_ucm_2024/official_sha256_manifest.json"
    assert _sha256(hupa_manifest_path) == proto["external_hupa_ucm_dataset"]["official_sha256_manifest_sha256"]
    hupa_m = json.loads(hupa_manifest_path.read_text(encoding="utf-8"))
    hupa_csv_dir = REPO_ROOT / "data/external/hupa_ucm_2024/preprocessed"
    for item in hupa_m["files"]:
        fp = hupa_csv_dir / item["filename"]
        assert _sha256(fp) == item["publisher_sha256"], f"Corrupted HUPA CSV: {fp}"

    # Verify & load frozen Round 8 checkpoints
    ckpt_dir = (
        REPO_ROOT
        / "results/ohiot1dm_jetson_studies/round8_fault_hardened_int8_mcu"
        / "jetson-orin-01-job-20261130T110647Z-b146347a-61c0f984/artifacts/mcu_firmware"
    )
    p_std = ckpt_dir / "iints_micro_c12_std_checkpoint.json"
    p_fkd = ckpt_dir / "iints_micro_c12_fault_kd_checkpoint.json"
    p_nano = ckpt_dir / "iints_nano_c8_fault_kd_checkpoint.json"
    assert _sha256(p_std) == locks["iints_micro_c12_std_checkpoint_json"]
    assert _sha256(p_fkd) == locks["iints_micro_c12_fault_kd_checkpoint_json"]
    assert _sha256(p_nano) == locks["iints_nano_c8_fault_kd_checkpoint_json"]

    m_std = MiniGlucoseTCNPredictor.from_checkpoint_dict(json.loads(p_std.read_text(encoding="utf-8")))
    m_fkd = MiniGlucoseTCNPredictor.from_checkpoint_dict(json.loads(p_fkd.read_text(encoding="utf-8")))
    m_nano = MiniGlucoseTCNPredictor.from_checkpoint_dict(json.loads(p_nano.read_text(encoding="utf-8")))

    exo_mean = [2.40021999, 0.107033114, 10.0105195, 0.609199413, -0.0135827563, 0.0217431567]
    exo_std = [3.69552397, 0.148188838, 19.2100968, 1.03897184, 0.699513128, 0.714159735]
    cqr_map = {
        "std": ([5.14814785, 7.13053225, 11.0863892, 16.3371392], [-1.2308857, -0.686128064, -3.34762717, -3.98641624]),
        "fkd": ([7.63764483, 8.9131712, 9.08153101, 11.5156342], [-1.54151883, -1.78194852, -3.38202152, -4.49259353]),
        "nano": ([9.59675665, 11.9211961, 15.8803146, 18.0692634], [-1.48985199, -1.93171756, -4.21031498, -5.08991287]),
    }

    tdd_scaler = CausalTDDAdaptiveExogenousScaler(exo_mean, exo_std)
    gated_v2 = HypoPreservingPhysicsGatedV2(m_std, m_nano, *cqr_map["std"], *cqr_map["nano"])

    # A. Diagnostic Run on AZT1D (`N=25`, separate directory `results/azt1d_v2_diagnostic_comparison/`)
    azt_root = REPO_ROOT / "data/external/azt1d_2025/extracted/AZT1D 2025"
    azt_mv, _, _ = load_azt1d_multivariate_dataset(azt_root)
    azt_bundle = extract_azt1d_multihorizon_eval_bundle(azt_mv, exo_mean, exo_std)
    azt_summary = _evaluate_cohort_v1_vs_v2(
        cohort_name="azt1d_diagnostic",
        bundle=azt_bundle,
        out_dir=azt_out,
        m_std=m_std,
        m_fkd=m_fkd,
        m_nano=m_nano,
        cqr_map=cqr_map,
        tdd_scaler=tdd_scaler,
        gated_v2=gated_v2,
        is_hupa_mixed_cadence=False,
    )

    # B. Single-Shot Untouched Third External Validation on HUPA-UCM (`25` canonical CSVs)
    hupa_mv, hupa_q, hupa_reps = load_hupa_ucm_multivariate_dataset(hupa_csv_dir)
    assert hupa_q.is_synthetic is False and hupa_q.n_subjects == 25
    hupa_bundle = extract_hupa_ucm_multihorizon_eval_bundle(hupa_mv, exo_mean, exo_std)

    # Save complete 25-row modality & forensic anchor audit table for HUPA-UCM
    hupa_mod_rows: List[Dict[str, Any]] = []
    for hr in hupa_reps:
        m_sub = hupa_bundle["subject_ids"] == hr.subject_id
        n_w = int(np.sum(m_sub))
        hupa_mod_rows.append(
            {
                "subject_id": hr.subject_id,
                "raw_filename": hr.raw_filename,
                "file_sha256_prefix": hr.file_sha256_prefix,
                "sensor_cadence_mode": hr.sensor_cadence_mode,
                "carb_unit_mode": hr.carb_unit_mode,
                "duration_days": hr.duration_days,
                "raw_row_count": hr.raw_row_count,
                "valid_row_count": hr.valid_row_count,
                "synthetic_bridge_rows_rejected": hr.synthetic_bridge_rows_rejected,
                "true_anchor_row_count": hr.true_anchor_row_count,
                "telemetry_gaps_gt6_5m": hr.telemetry_gaps_gt6_5m,
                "bolus_event_count": hr.bolus_event_count,
                "total_bolus_units": hr.total_bolus_units,
                "carb_event_count": hr.carb_event_count,
                "total_carbs_grams": hr.total_carbs_grams,
                "n_eval_anchor_windows": n_w,
                "inclusion_note": "evaluated" if n_w > 0 else "0_true_sensor_windows_upstream_bgm_bridge_only",
            }
        )
    pd.DataFrame(hupa_mod_rows).to_csv(hupa_out / "hupa_subject_modality_and_anchor_audit.csv", index=False)

    hupa_summary = _evaluate_cohort_v1_vs_v2(
        cohort_name="hupa_ucm_extval",
        bundle=hupa_bundle,
        out_dir=hupa_out,
        m_std=m_std,
        m_fkd=m_fkd,
        m_nano=m_nano,
        cqr_map=cqr_map,
        tdd_scaler=tdd_scaler,
        gated_v2=gated_v2,
        is_hupa_mixed_cadence=True,
    )

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    for odir, summ in ((azt_out, azt_summary), (hupa_out, hupa_summary)):
        files_m = [
            {"file": f.name, "size_bytes": f.stat().st_size, "sha256": _sha256(f)}
            for f in sorted(odir.iterdir())
            if f.is_file() and f.name != "artifact_manifest.json"
        ]
        (odir / "artifact_manifest.json").write_text(
            json.dumps(
                {
                    "protocol_id": proto["protocol_id"],
                    "protocol_sha256": act_proto_sha,
                    "clinical_use": False,
                    "medical_device": False,
                    "git_head": git_head,
                    "summary": summ,
                    "files": files_m,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("V2_VALIDATION_COMPLETE:", json.dumps({"azt1d": azt_summary, "hupa_ucm": hupa_summary}, indent=2))


if __name__ == "__main__":
    main()
