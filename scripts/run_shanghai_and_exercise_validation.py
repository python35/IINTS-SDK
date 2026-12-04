"""Single-shot pre-registered validation on untouched Cohort 4 (`ShanghaiT1DM`) + Real Fitbit Exercise Audit (`HUPA-UCM`).

Enforces cryptographic SHA-256 verification of protocol, code, publisher datasets, and Round 8 checkpoints
strictly BEFORE running a single forward pass (`clinical_use=False`, `medical_device=False`).
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from iints.forecasting.data.hupa_ucm_adapter import (  # noqa: E402
    extract_hupa_ucm_multihorizon_eval_bundle,
    load_hupa_ucm_multivariate_dataset,
)
from iints.forecasting.data.shanghai_t1dm_adapter import (  # noqa: E402
    extract_shanghai_t1dm_multihorizon_eval_bundle,
    load_shanghai_t1dm_multivariate_dataset,
)
from iints.forecasting.data.windows import SplitWindows  # noqa: E402
from iints.forecasting.evaluation.episode_replay import (  # noqa: E402
    composite_multihorizon_hypo_risk,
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


def _evaluate_15m_anchor_episodes(
    stream_ids: np.ndarray,
    origin_ts: np.ndarray,
    true_clean_g: np.ndarray,
    risk_scores: np.ndarray,
    *,
    alarm_threshold: float,
    cooldown_minutes: float = 30.0,
) -> Dict[str, Any]:
    """Episode-level replay on native 15-min FreeStyle Libre streams (`min_samples=2` -> >=15-30m <70 consensus)."""
    sids = np.asarray(stream_ids, dtype=object)
    ots = np.asarray(origin_ts, dtype="datetime64[ns]")
    g_true = np.asarray(true_clean_g, dtype=np.float64)
    scores = np.asarray(risk_scores, dtype=np.float64)

    episodes = extract_hypoglycemia_episodes(
        sids, ots, g_true, threshold_mgdl=70.0, min_samples=2, merge_gap_minutes=30.0, max_segment_break_minutes=20.0
    )
    cooldown_ns = int(cooldown_minutes * 60.0 * 1e9)
    max_lead_ns = int(90.0 * 60.0 * 1e9)
    min_lead_ns = int(5.0 * 60.0 * 1e9)

    dt_pd = pd.DatetimeIndex(ots)
    hr = dt_pd.hour.to_numpy(dtype=np.int32)
    noc_mask = (hr >= 23) | (hr < 6)
    patient_days = max(1e-6, float(len(ots) * 15.0) / 1440.0)
    nocturnal_nights = max(1e-6, float(int(np.sum(noc_mask)) * 15.0) / 420.0)

    alarms_by_stream: Dict[str, List[int]] = {}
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
        alarms_by_stream[str(sid)] = sa

    # On 15-min streams, mark episodes preceded by >=1 euglycemic 15-min anchor (>=70) within 20m as pre-emptable
    pre_eps = []
    for ep in episodes:
        if ep.pre_emptable:
            pre_eps.append(ep)
            continue
        idx = np.flatnonzero(sids == ep.subject_id)
        order = idx[np.argsort(ots[idx], kind="mergesort")]
        t_ns = ots[order].astype(np.int64)
        gt_s = g_true[order]
        ons_ns = int(ep.onset_ts.astype("datetime64[ns]").astype(np.int64))
        pos = int(np.searchsorted(t_ns, ons_ns, side="left"))
        if pos >= 1 and (ons_ns - int(t_ns[pos - 1])) <= int(20 * 60 * 1e9) and gt_s[pos - 1] >= 70.0:
            pre_eps.append(ep)

    pre_l2 = [ep for ep in pre_eps if ep.is_level2_lt54]
    w70 = 0
    w54 = 0
    leads: List[float] = []
    for ep in pre_eps:
        ons = int(ep.onset_ts.astype("datetime64[ns]").astype(np.int64))
        hits = [a for a in alarms_by_stream.get(ep.subject_id, []) if (ons - max_lead_ns) <= a <= (ons - min_lead_ns)]
        if hits:
            w70 += 1
            leads.append((ons - min(hits)) / (60.0 * 1e9))
            if ep.is_level2_lt54:
                w54 += 1

    tot_al = n_true + n_false
    return {
        "n_episodes_total": len(episodes),
        "n_preemptable_lt70": len(pre_eps),
        "n_preemptable_lt54": len(pre_l2),
        "episode_recall_lt70": round(w70 / len(pre_eps), 4) if pre_eps else float("nan"),
        "episode_recall_lt54": round(w54 / len(pre_l2), 4) if pre_l2 else float("nan"),
        "median_lead_time_min": round(float(np.median(leads)), 2) if leads else 0.0,
        "false_alarms_per_patient_day": round(float(n_false) / patient_days, 4),
        "nocturnal_false_alarms_per_night": round(float(n_noc_false) / nocturnal_nights, 4),
        "episode_alarm_ppv": round(float(n_true) / float(tot_al), 4) if tot_al > 0 else float("nan"),
        "patient_days": round(patient_days, 2),
    }


def _evaluate_all_models_on_bundle(
    X_v1: np.ndarray,
    X_raw: np.ndarray,
    sids: np.ndarray,
    ots: np.ndarray,
    tgt_by_h: Dict[int, np.ndarray],
    horizons: List[int],
    m_std: MiniGlucoseTCNPredictor,
    m_fkd: MiniGlucoseTCNPredictor,
    m_nano: MiniGlucoseTCNPredictor,
    cqr_map: Dict[str, Tuple[List[float], List[float]]],
    tdd_scaler: CausalTDDAdaptiveExogenousScaler,
    gated_v2: HypoPreservingPhysicsGatedV2,
) -> Tuple[Dict[str, Dict[str, Any]], np.ndarray, Dict[str, Any], Dict[str, Any]]:
    X_v2, rho_hist = tdd_scaler.transform_physical_streams(X_raw, sids, ots)

    p_pers = np.repeat(X_v1[:, -1:, 0], len(horizons), axis=1)
    p_lin = _damped_linear_trend_multihorizon(X_v1, horizons)

    q_std = m_std.predict_trajectory_quantiles(X_v1)
    lo_std, hi_std = _firmware_static_pi90(q_std, *cqr_map["std"])
    hp_std = np.stack([MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_std[:, i, :], threshold_mgdl=70.0) for i in range(len(horizons))], axis=1)

    q_fkd = m_fkd.predict_trajectory_quantiles(X_v1)
    lo_fkd, hi_fkd = _firmware_static_pi90(q_fkd, *cqr_map["fkd"])
    hp_fkd = np.stack([MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_fkd[:, i, :], threshold_mgdl=70.0) for i in range(len(horizons))], axis=1)

    q_nano = m_nano.predict_trajectory_quantiles(X_v1)
    lo_nano, hi_nano = _firmware_static_pi90(q_nano, *cqr_map["nano"])
    hp_nano = np.stack([MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_nano[:, i, :], threshold_mgdl=70.0) for i in range(len(horizons))], axis=1)

    res_v2_stat = gated_v2.predict_standardized(X_v2)
    online_runner = FaultSafeOnlineStreamingV2(gated_v2)
    res_v2_onl = online_runner.replay_cohort_streams(X_v2, sids, ots, tgt_by_h)

    preds = {
        "persistence": {"med": p_pers, "lo": None, "hi": None, "hp": (p_pers < 70.0).astype(float), "quant": None},
        "damped_linear_trend": {"med": p_lin, "lo": None, "hi": None, "hp": None, "quant": None},
        "v1_micro_c12_std_int8": {"med": q_std[:, :, 1], "lo": lo_std, "hi": hi_std, "hp": hp_std, "quant": q_std},
        "v1_micro_c12_fault_kd_int8": {"med": q_fkd[:, :, 1], "lo": lo_fkd, "hi": hi_fkd, "hp": hp_fkd, "quant": q_fkd},
        "v1_nano_c8_fault_kd_int8": {"med": q_nano[:, :, 1], "lo": lo_nano, "hi": hi_nano, "hp": hp_nano, "quant": q_nano},
        "v2_tdd_physics_gated_static_int8": {
            "med": res_v2_stat["quantiles_mgdl"][:, :, 1],
            "lo": res_v2_stat["lower_90"],
            "hi": res_v2_stat["upper_90"],
            "hp": res_v2_stat["hypo_prob"],
            "quant": res_v2_stat["quantiles_mgdl"],
        },
        "v2_tdd_physics_gated_online_quarantined_int8": {
            "med": res_v2_onl["quantiles_mgdl"][:, :, 1],
            "lo": res_v2_onl["lower_90"],
            "hi": res_v2_onl["upper_90"],
            "hp": res_v2_onl["hypo_prob"],
            "quant": res_v2_onl["quantiles_mgdl"],
        },
    }
    return preds, rho_hist, res_v2_stat, res_v2_onl


def _run_shanghai_validation(
    out_dir: Path,
    sh_mv: pd.DataFrame,
    sh_reps: List[Any],
    exo_mean: List[float],
    exo_std: List[float],
    m_std: MiniGlucoseTCNPredictor,
    m_fkd: MiniGlucoseTCNPredictor,
    m_nano: MiniGlucoseTCNPredictor,
    cqr_map: Dict[str, Tuple[List[float], List[float]]],
    tdd_scaler: CausalTDDAdaptiveExogenousScaler,
    gated_v2: HypoPreservingPhysicsGatedV2,
) -> Dict[str, Any]:
    bundle = extract_shanghai_t1dm_multihorizon_eval_bundle(sh_mv, exo_mean, exo_std)
    X_v1 = bundle["X"]
    X_raw = bundle["X_unscaled_exo"]
    Y = bundle["Y"]
    sids = bundle["subject_ids"]
    aids = bundle["admission_ids"]
    ots = bundle["origin_ts"]
    tgt_by_h = bundle["target_ts_by_h"]
    horizons = [15, 30, 60, 90]

    pd.DataFrame([asdict(r) for r in sh_reps]).to_csv(out_dir / "shanghai_modality_audit.csv", index=False)

    preds, rho_hist, res_v2_stat, res_v2_onl = _evaluate_all_models_on_bundle(
        X_v1, X_raw, sids, ots, tgt_by_h, horizons, m_std, m_fkd, m_nano, cqr_map, tdd_scaler, gated_v2
    )

    # 1. Pooled Multi-Horizon Metrics
    pooled_rows: List[Dict[str, Any]] = []
    eval_objs: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for h_i, h_min in enumerate(horizons):
        yh = Y[:, h_i]
        sw_h = SplitWindows(
            X=X_v1, y=yh, subject_ids=sids, window_start_ts=bundle["window_start_ts"], origin_ts=ots, target_ts=tgt_by_h[h_min]
        )
        for m_name, d in preds.items():
            pm = d["med"][:, h_i]
            lo_h = d["lo"][:, h_i] if d["lo"] is not None else None
            hi_h = d["hi"][:, h_i] if d["hi"] is not None else None
            ev = evaluate_predictions(sw_h, pm, model_id=m_name, lower_90=lo_h, upper_90=hi_h)
            eval_objs[(h_min, m_name)] = ev
            pd_m = ev["pooled"]
            sd_m = ev["subject_distribution"]
            hyp_m = yh < 70.0
            row: Dict[str, Any] = {
                "cohort": "shanghai_t1dm_2023",
                "model": m_name,
                "horizon_min": h_min,
                "n_subjects": int(sd_m["n_subjects"]),
                "n_windows": int(pd_m["n_samples"]),
                "mae_mgdl": round(float(pd_m["mae"]), 4),
                "subject_mean_mae_mgdl": round(float(sd_m["mean_subject_mae"]), 4),
                "rmse_mgdl": round(float(pd_m["rmse"]), 4),
                "bias_mgdl": round(float(pd_m["bias"]), 4),
                "clarke_ab_pct": round(float(pd_m["clarke_ab_pct"]), 3),
                "hypo_lt70_mae_mgdl": round(float(np.mean(np.abs(pm[hyp_m] - yh[hyp_m]))), 4) if np.any(hyp_m) else float("nan"),
                "hypo_lt70_count": int(np.sum(hyp_m)),
            }
            if lo_h is not None and hi_h is not None:
                row["pi90_coverage_pct"] = round(float(pd_m["coverage_90_pct"]), 3)
                row["pi90_subject_min_cov_pct"] = round(float(sd_m["min_subject_pi_coverage_pct"]), 2)
                row["pi90_mean_width_mgdl"] = round(float(pd_m["mean_interval_width_mgdl"]), 3)
                row["pi90_hypo_coverage_pct"] = round(100.0 * float(np.mean((yh[hyp_m] >= lo_h[hyp_m]) & (yh[hyp_m] <= hi_h[hyp_m]))), 3) if np.any(hyp_m) else float("nan")
            else:
                row["pi90_coverage_pct"] = float("nan")
                row["pi90_subject_min_cov_pct"] = float("nan")
                row["pi90_mean_width_mgdl"] = float("nan")
                row["pi90_hypo_coverage_pct"] = float("nan")

            if d["hp"] is not None and np.any(hyp_m):
                hd = evaluate_hypo_event_detection(yh, d["hp"][:, h_i], threshold_mgdl=70.0)
                row["hypo_pr_auc"] = round(float(hd["average_precision"]), 4)
                row["hypo_auroc"] = round(float(hd["auroc"]), 4)
                row["hypo_recall_p50"] = round(float(np.mean(d["hp"][hyp_m, h_i] >= 0.50)), 4)
                row["hypo_recall_p35"] = round(float(np.mean(d["hp"][hyp_m, h_i] >= 0.35)), 4)
            else:
                row["hypo_pr_auc"] = float("nan")
                row["hypo_auroc"] = float("nan")
                row["hypo_recall_p50"] = float("nan")
                row["hypo_recall_p35"] = float("nan")
            pooled_rows.append(row)
    pd.DataFrame(pooled_rows).to_csv(out_dir / "shanghai_pooled_metrics.csv", index=False)

    # 2. Per-Participant Breakdown (`SH1001`..`SH1012`)
    uniq_sids = sorted(set(sids.tolist()))
    subj_rows: List[Dict[str, Any]] = []
    for sid in uniq_sids:
        ms = sids == sid
        max_z_v1 = float(np.max(np.abs(X_v1[ms, :, 1:5])))
        max_rho = float(np.max(rho_hist[ms]))
        for m_name, d in preds.items():
            r_s: Dict[str, Any] = {
                "subject_id": str(sid),
                "model": m_name,
                "n_windows": int(np.sum(ms)),
                "max_abs_exo_z_v1": round(max_z_v1, 3),
                "max_tdd_rho_v2": round(max_rho, 3),
            }
            for h_i, h_min in enumerate(horizons):
                yh_s = Y[ms, h_i]
                pm_s = d["med"][ms, h_i]
                r_s[f"mae_{h_min}m"] = round(float(np.mean(np.abs(yh_s - pm_s))), 4)
                r_s[f"bias_{h_min}m"] = round(float(np.mean(pm_s - yh_s)), 4)
                if d["lo"] is not None and d["hi"] is not None:
                    r_s[f"pi90_cov_{h_min}m"] = round(100.0 * float(np.mean((yh_s >= d["lo"][ms, h_i]) & (yh_s <= d["hi"][ms, h_i]))), 2)
            subj_rows.append(r_s)
    pd.DataFrame(subj_rows).to_csv(out_dir / "shanghai_per_participant_metrics.csv", index=False)

    # 3. Natural (`0%` synthetic) vs Synthetic (`100%` synthetic) Fault Subsets
    g_hist = X_v1[:, :, 0]
    acc = g_hist[:, 2:] - 2.0 * g_hist[:, 1:-1] + g_hist[:, :-2]
    rms_acc = np.sqrt(np.mean(acc * acc, axis=1))
    nat_rough = rms_acc >= 10.0

    # Natural 15-min V-dip: drop <= -15 mg/dL over [-15m..0] (`g[-1] - g[-4]`) + immediate +15m rebound >= +12 mg/dL
    nat_vdip = ((g_hist[:, -1] - g_hist[:, -4]) <= -15.0) & ((Y[:, 0] - g_hist[:, -1]) >= 12.0)

    # Hospital capillary CBG vs CGM high-MARD admissions (`>= 20%` simultaneous capillary reference error!)
    high_mard_adms = {r.admission_id for r in sh_reps if r.cgm_vs_cbg_mard_pct is not None and r.cgm_vs_cbg_mard_pct >= 20.0}
    nat_high_mard = np.isin(aids, list(high_mard_adms))

    fault_rows: List[Dict[str, Any]] = []
    for subset_id, is_syn, mask in [
        ("N1_all_clean_sensor_anchors", False, np.ones(len(X_v1), dtype=bool)),
        ("N2_natural_high_roughness_rms_acc_ge_10", False, nat_rough),
        ("N3_natural_15m_v_dip_rebound", False, nat_vdip),
        ("N4_inpatient_high_cbg_mard_ge_20pct", False, nat_high_mard),
    ]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        for m_name, d in preds.items():
            fault_rows.append(
                {
                    "subset_id": subset_id,
                    "is_synthetic": is_syn,
                    "n_windows": cnt,
                    "model": m_name,
                    "mae_30m": round(float(np.mean(np.abs(Y[mask, 1] - d["med"][mask, 1]))), 4),
                    "mae_60m": round(float(np.mean(np.abs(Y[mask, 2] - d["med"][mask, 2]))), 4),
                    "bias_30m": round(float(np.mean(d["med"][mask, 1] - Y[mask, 1])), 4),
                }
            )

    X_v2_base, _ = tdd_scaler.transform_physical_streams(X_raw, sids, ots)
    syn_specs = [
        ("S1_pisa_moderate_minus25mgdl", PerturbationSpec("E_pisa_dip_25mgdl", "compression_pisa", 25.0, "degraded"), 9401),
        ("S2_pisa_severe_minus40mgdl", PerturbationSpec("E_pisa_severe_40mgdl", "compression_pisa", 40.0, "degraded"), 9402),
        ("S3_dropout_15min_nan_locf", PerturbationSpec("B_dropout_15m", "dropout_locf", 15.0, "locf_imputed"), 9403),
    ]
    pisa40_by_model: Dict[str, np.ndarray] = {}
    for syn_id, pspec, sd_k in syn_specs:
        Xp_v1, _ = perturb_windows(X_v1, pspec, sample_interval_minutes=5.0, seed=sd_k)
        Xp_v2 = X_v2_base.copy()
        Xp_v2[:, :, 0] = Xp_v1[:, :, 0]
        pm_syn: Dict[str, np.ndarray] = {
            "persistence": np.repeat(Xp_v1[:, -1:, 0], len(horizons), axis=1),
            "damped_linear_trend": _damped_linear_trend_multihorizon(Xp_v1, horizons),
            "v1_micro_c12_std_int8": m_std.predict_trajectory_quantiles(Xp_v1)[:, :, 1],
            "v1_micro_c12_fault_kd_int8": m_fkd.predict_trajectory_quantiles(Xp_v1)[:, :, 1],
            "v1_nano_c8_fault_kd_int8": m_nano.predict_trajectory_quantiles(Xp_v1)[:, :, 1],
            "v2_tdd_physics_gated_static_int8": gated_v2.predict_standardized(Xp_v2)["quantiles_mgdl"][:, :, 1],
            "v2_tdd_physics_gated_online_quarantined_int8": FaultSafeOnlineStreamingV2(gated_v2).replay_cohort_streams(
                Xp_v2, sids, ots, tgt_by_h
            )["quantiles_mgdl"][:, :, 1],
        }
        if syn_id == "S2_pisa_severe_minus40mgdl":
            pisa40_by_model = {k: v[:, 1] for k, v in pm_syn.items()}
        for m_name, mp in pm_syn.items():
            fault_rows.append(
                {
                    "subset_id": syn_id,
                    "is_synthetic": True,
                    "n_windows": int(len(Xp_v1)),
                    "model": m_name,
                    "mae_30m": round(float(np.mean(np.abs(Y[:, 1] - mp[:, 1]))), 4),
                    "mae_60m": round(float(np.mean(np.abs(Y[:, 2] - mp[:, 2]))), 4),
                    "bias_30m": round(float(np.mean(mp[:, 1] - Y[:, 1])), 4),
                }
            )
    pd.DataFrame(fault_rows).to_csv(out_dir / "shanghai_natural_vs_synthetic_faults.csv", index=False)

    # 4. Episode-Level Replay on 16 Continuous 15-min Hospital Streams (Clean vs Nocturnal PISA)
    ep_rows: List[Dict[str, Any]] = []
    true_g0 = X_v1[:, -1, 0]
    risk_clean = {
        "linear_trend_rule": linear_trend_hypo_risk(X_v1, horizon_min=30.0),
        "v1_micro_c12_std_int8": composite_multihorizon_hypo_risk(preds["v1_micro_c12_std_int8"]["quant"], threshold_mgdl=70.0),
        "v1_micro_c12_fault_kd_int8": composite_multihorizon_hypo_risk(preds["v1_micro_c12_fault_kd_int8"]["quant"], threshold_mgdl=70.0),
        "v1_nano_c8_fault_kd_int8": composite_multihorizon_hypo_risk(preds["v1_nano_c8_fault_kd_int8"]["quant"], threshold_mgdl=70.0),
        "v2_tdd_physics_gated_static_int8": composite_multihorizon_hypo_risk(preds["v2_tdd_physics_gated_static_int8"]["quant"], threshold_mgdl=70.0),
        "v2_tdd_physics_gated_online_quarantined_int8": composite_multihorizon_hypo_risk(
            preds["v2_tdd_physics_gated_online_quarantined_int8"]["quant"], threshold_mgdl=70.0
        ),
    }
    for thr in (0.50, 0.35):
        for m_name, rsc in risk_clean.items():
            rep = _evaluate_15m_anchor_episodes(aids, ots, true_g0, rsc, alarm_threshold=thr)
            ep_rows.append({"condition": "clean_observed", "threshold": thr, "model": m_name, **rep})

    X_noc_v1 = inject_nocturnal_pisa_stream_events(X_v1, aids, ots, events_per_night=1.8, dip_mgdl=35.0, seed=9410)
    noc_ev_mask = np.abs(X_noc_v1[:, -1, 0] - X_v1[:, -1, 0]) > 1e-3
    X_noc_v2 = X_v2_base.copy()
    X_noc_v2[:, :, 0] = X_noc_v1[:, :, 0]

    q_std_n = m_std.predict_trajectory_quantiles(X_noc_v1)
    q_fkd_n = m_fkd.predict_trajectory_quantiles(X_noc_v1)
    q_nan_n = m_nano.predict_trajectory_quantiles(X_noc_v1)
    risk_noc = {
        "linear_trend_rule": linear_trend_hypo_risk(X_noc_v1, horizon_min=30.0),
        "v1_micro_c12_std_int8": composite_multihorizon_hypo_risk(q_std_n, threshold_mgdl=70.0),
        "v1_micro_c12_fault_kd_int8": composite_multihorizon_hypo_risk(q_fkd_n, threshold_mgdl=70.0),
        "v1_nano_c8_fault_kd_int8": composite_multihorizon_hypo_risk(q_nan_n, threshold_mgdl=70.0),
        "v2_tdd_physics_gated_static_int8": composite_multihorizon_hypo_risk(
            gated_v2.predict_standardized(X_noc_v2)["quantiles_mgdl"], threshold_mgdl=70.0
        ),
        "v2_tdd_physics_gated_online_quarantined_int8": composite_multihorizon_hypo_risk(
            FaultSafeOnlineStreamingV2(gated_v2).replay_cohort_streams(X_noc_v2, sids, ots, tgt_by_h)["quantiles_mgdl"],
            threshold_mgdl=70.0,
        ),
    }
    for thr in (0.50, 0.35):
        for m_name, rsc in risk_noc.items():
            rep = _evaluate_15m_anchor_episodes(aids, ots, true_g0, rsc, alarm_threshold=thr)
            rep["pisa_perturbed_ticks"] = int(np.sum(noc_ev_mask))
            ep_rows.append({"condition": "synthetic_nocturnal_pisa", "threshold": thr, "model": m_name, **rep})
    pd.DataFrame(ep_rows).to_csv(out_dir / "shanghai_episode_alarm_replay.csv", index=False)

    # 5. Paired Subject-Level Non-Parametric Tests (`N = 12` unique patients, exact `2^12 = 4096` sign-flips!)
    sw_30 = SplitWindows(
        X=X_v1, y=Y[:, 1], subject_ids=sids, window_start_ts=bundle["window_start_ts"], origin_ts=ots, target_ts=tgt_by_h[30]
    )
    pisa40_eval_30 = {
        k: evaluate_predictions(sw_30, v, model_id=k) for k, v in pisa40_by_model.items()
    }
    paired_specs = [
        ("clean_30m_vs_persistence", eval_objs[(30, "persistence")], eval_objs[(30, "v2_tdd_physics_gated_static_int8")]),
        ("clean_30m_online_vs_persistence", eval_objs[(30, "persistence")], eval_objs[(30, "v2_tdd_physics_gated_online_quarantined_int8")]),
        ("clean_30m_v2_static_vs_v1_fkd", eval_objs[(30, "v1_micro_c12_fault_kd_int8")], eval_objs[(30, "v2_tdd_physics_gated_static_int8")]),
        ("clean_60m_online_vs_v1_std", eval_objs[(60, "v1_micro_c12_std_int8")], eval_objs[(60, "v2_tdd_physics_gated_online_quarantined_int8")]),
        ("pisa40_30m_v2_static_vs_v1_std", pisa40_eval_30["v1_micro_c12_std_int8"], pisa40_eval_30["v2_tdd_physics_gated_static_int8"]),
        ("pisa40_30m_online_vs_v1_std", pisa40_eval_30["v1_micro_c12_std_int8"], pisa40_eval_30["v2_tdd_physics_gated_online_quarantined_int8"]),
    ]
    paired_rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for label, rev, cev in paired_specs:
        cr = compare_models_by_subject(rev, cev, seed=9420)
        p_w = float(cr["wilcoxon_p_value"])
        raw_ps.append(p_w)
        paired_rows.append(
            {
                "comparison": label,
                "n_subjects": int(cr["n_subjects"]),
                "mean_delta_mae_mgdl": float(cr["mean_delta_mae"]),
                "median_delta_mae_mgdl": float(cr["median_delta_mae"]),
                "ci95_low_mgdl": float(cr["ci95_delta_low"]),
                "ci95_high_mgdl": float(cr["ci95_delta_high"]),
                "subjects_improved": int(cr["subjects_improved"]),
                "wilcoxon_p_raw": p_w,
                "exact_sign_flip_p": float(cr["exact_permutation_p_value"]),
            }
        )
    ph = holm_bonferroni(raw_ps)
    pb = benjamini_hochberg_fdr(raw_ps)
    for idx_p, rp in enumerate(paired_rows):
        rp["wilcoxon_p_holm"] = float(ph[idx_p])
        rp["wilcoxon_q_bh_fdr"] = float(pb[idx_p])
    pd.DataFrame(paired_rows).to_csv(out_dir / "shanghai_paired_tests.csv", index=False)

    return {
        "cohort": "shanghai_t1dm_2023",
        "n_subjects": len(uniq_sids),
        "n_admissions": len(set(aids.tolist())),
        "n_windows": int(len(X_v1)),
        "patient_days": round(float(len(X_v1) * 15.0) / 1440.0, 2),
        "clean_gate_active_pct": round(100.0 * float(np.mean(res_v2_stat["diagnostics"]["fault_branch_executed"])), 2),
        "online_updates_applied": int(res_v2_onl["updates_applied"]),
        "online_fault_updates_quarantined": int(res_v2_onl["fault_updates_quarantined"]),
    }


def _run_hupa_real_exercise_audit(
    out_dir: Path,
    hupa_csv_dir: Path,
    exo_mean: List[float],
    exo_std: List[float],
    m_std: MiniGlucoseTCNPredictor,
    m_fkd: MiniGlucoseTCNPredictor,
    m_nano: MiniGlucoseTCNPredictor,
    cqr_map: Dict[str, Tuple[List[float], List[float]]],
    tdd_scaler: CausalTDDAdaptiveExogenousScaler,
    gated_v2: HypoPreservingPhysicsGatedV2,
) -> Dict[str, Any]:
    """Evaluate `v1` vs `v2` across 100% real Fitbit Ionic physical activity & elevated heart-rate strata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hupa_mv, _, _ = load_hupa_ucm_multivariate_dataset(hupa_csv_dir)
    bundle = extract_hupa_ucm_multihorizon_eval_bundle(hupa_mv, exo_mean, exo_std)

    X_v1 = bundle["X"]
    X_raw = bundle["X_unscaled_exo"]
    Y = bundle["Y"]
    sids = bundle["subject_ids"]
    ots = bundle["origin_ts"]
    tgt_by_h = bundle["target_ts_by_h"]
    horizons = [15, 30, 60, 90]

    # Build strictly causal Fitbit `[t_0 - 30m, t_0]` and prior `[t_0 - 90m, t_0 - 30m]` lookup per subject
    steps_30m = np.zeros(len(ots), dtype=np.float64)
    hr_30m = np.full(len(ots), np.nan, dtype=np.float64)
    prior_vig_90m = np.zeros(len(ots), dtype=bool)
    prior_steps_90m = np.zeros(len(ots), dtype=np.float64)

    for csv_p in sorted(hupa_csv_dir.glob("HUPA*.csv")):
        sid = csv_p.stem
        m_sub = np.flatnonzero(sids == sid)
        if m_sub.size == 0:
            continue
        raw_df = pd.read_csv(csv_p, sep=";")
        t_raw = pd.to_datetime(raw_df["time"], errors="coerce")
        st_raw = pd.to_numeric(raw_df["steps"], errors="coerce").fillna(0.0)
        hr_raw = pd.to_numeric(raw_df["heart_rate"], errors="coerce")
        wdf = pd.DataFrame({"t": t_raw, "st": st_raw, "hr": hr_raw}).dropna(subset=["t"]).sort_values("t", kind="mergesort").drop_duplicates("t")

        # Causal rolling 30m (6 x 5m steps `<= t`)
        wdf = wdf.set_index("t")
        s_roll30 = wdf["st"].rolling("30min", closed="both").sum()
        h_roll30 = wdf["hr"].rolling("30min", closed="both").mean()
        vig_tick = (s_roll30 >= 800.0) | (h_roll30 >= 115.0)
        # Prior `[t - 90m, t - 30m]`: shift by 30m causally (`<= t - 30m`) then look back 60m!
        s_roll90 = wdf["st"].rolling("90min", closed="both").sum()

        t_idx_ns = wdf.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        s30_arr = s_roll30.to_numpy(dtype=np.float64)
        h30_arr = h_roll30.to_numpy(dtype=np.float64)
        s90_arr = s_roll90.to_numpy(dtype=np.float64)
        vig_arr = vig_tick.to_numpy(dtype=bool)

        ots_sub_ns = ots[m_sub].astype("datetime64[ns]").astype(np.int64)
        for loc_k, glob_i in enumerate(m_sub):
            o_ns = int(ots_sub_ns[loc_k])
            pos = int(np.searchsorted(t_idx_ns, o_ns, side="right")) - 1
            if pos < 0 or abs(int(t_idx_ns[pos]) - o_ns) > int(300 * 1e9):
                continue
            steps_30m[glob_i] = s30_arr[pos]
            hr_30m[glob_i] = h30_arr[pos]
            prior_steps_90m[glob_i] = s90_arr[pos]
            # Check strictly `[o_ns - 90m, o_ns - 30m]`
            p_lo = int(np.searchsorted(t_idx_ns, o_ns - int(90 * 60 * 1e9), side="left"))
            p_hi = int(np.searchsorted(t_idx_ns, o_ns - int(30 * 60 * 1e9), side="right"))
            if p_hi > p_lo and np.any(vig_arr[p_lo:p_hi]):
                prior_vig_90m[glob_i] = True

    e2_vig = (steps_30m >= 800.0) | (hr_30m >= 115.0)
    e1_mod = ((steps_30m >= 250.0) | (hr_30m >= 100.0)) & (~e2_vig)
    e3_rec = (steps_30m < 250.0) & (hr_30m < 100.0) & prior_vig_90m
    e0_rest = (steps_30m <= 30.0) & (hr_30m < 85.0) & (prior_steps_90m <= 150.0)

    preds, _, _, _ = _evaluate_all_models_on_bundle(
        X_v1, X_raw, sids, ots, tgt_by_h, horizons, m_std, m_fkd, m_nano, cqr_map, tdd_scaler, gated_v2
    )

    strata = [
        ("E0_resting_sedentary", e0_rest),
        ("E1_moderate_ambulation", e1_mod),
        ("E2_vigorous_aerobic_bout", e2_vig),
        ("E3_post_exercise_recovery_90m", e3_rec),
    ]
    ex_rows: List[Dict[str, Any]] = []
    for s_name, mask in strata:
        cnt = int(np.sum(mask))
        n_subj = len(set(sids[mask].tolist()))
        mean_st = float(np.mean(steps_30m[mask])) if cnt > 0 else 0.0
        mean_hr = float(np.nanmean(hr_30m[mask])) if cnt > 0 else 0.0
        true_d30 = float(np.mean(Y[mask, 1] - X_v1[mask, -1, 0])) if cnt > 0 else 0.0
        true_d60 = float(np.mean(Y[mask, 2] - X_v1[mask, -1, 0])) if cnt > 0 else 0.0

        for m_name, d in preds.items():
            row: Dict[str, Any] = {
                "stratum": s_name,
                "is_synthetic": False,
                "n_windows": cnt,
                "n_subjects": n_subj,
                "mean_steps_30m": round(mean_st, 1),
                "mean_hr_30m_bpm": round(mean_hr, 1),
                "mean_true_delta_30m_mgdl": round(true_d30, 3),
                "mean_true_delta_60m_mgdl": round(true_d60, 3),
                "model": m_name,
                "mae_30m": round(float(np.mean(np.abs(Y[mask, 1] - d["med"][mask, 1]))), 4),
                "mae_60m": round(float(np.mean(np.abs(Y[mask, 2] - d["med"][mask, 2]))), 4),
                "bias_30m": round(float(np.mean(d["med"][mask, 1] - Y[mask, 1])), 4),
                "bias_60m": round(float(np.mean(d["med"][mask, 2] - Y[mask, 2])), 4),
            }
            if d["lo"] is not None and d["hi"] is not None:
                row["pi90_cov_30m_pct"] = round(
                    100.0 * float(np.mean((Y[mask, 1] >= d["lo"][mask, 1]) & (Y[mask, 1] <= d["hi"][mask, 1]))), 2
                )
                row["pi90_cov_60m_pct"] = round(
                    100.0 * float(np.mean((Y[mask, 2] >= d["lo"][mask, 2]) & (Y[mask, 2] <= d["hi"][mask, 2]))), 2
                )
            else:
                row["pi90_cov_30m_pct"] = float("nan")
                row["pi90_cov_60m_pct"] = float("nan")
            if d["hp"] is not None and int(np.sum(Y[mask, 1] < 70.0)) > 0:
                hyp_sub = mask & (Y[:, 1] < 70.0)
                row["hypo_30m_recall_p50"] = round(float(np.mean(d["hp"][hyp_sub, 1] >= 0.50)), 4)
            else:
                row["hypo_30m_recall_p50"] = float("nan")
            ex_rows.append(row)
    pd.DataFrame(ex_rows).to_csv(out_dir / "hupa_real_fitbit_exercise_strata.csv", index=False)

    # Paired Wilcoxon tests on Vigorous Exercise (`E2`) and Moderate+Vigorous (`E1 | E2`)
    act_all = e1_mod | e2_vig
    ex_paired: List[Dict[str, Any]] = []
    for label, m_sub, h_i, m_ref, m_cand in [
        ("E2_vigorous_30m_v2_online_vs_persistence", e2_vig, 1, "persistence", "v2_tdd_physics_gated_online_quarantined_int8"),
        ("E2_vigorous_30m_v2_online_vs_linear_trend", e2_vig, 1, "damped_linear_trend", "v2_tdd_physics_gated_online_quarantined_int8"),
        ("E2_vigorous_60m_v2_online_vs_v1_std", e2_vig, 2, "v1_micro_c12_std_int8", "v2_tdd_physics_gated_online_quarantined_int8"),
        ("E1E2_active_60m_v2_online_vs_v1_std", act_all, 2, "v1_micro_c12_std_int8", "v2_tdd_physics_gated_online_quarantined_int8"),
        ("E3_post_ex_60m_v2_online_vs_v1_std", e3_rec, 2, "v1_micro_c12_std_int8", "v2_tdd_physics_gated_online_quarantined_int8"),
    ]:
        h_min_ex = horizons[h_i]
        sw_sub = SplitWindows(
            X=X_v1[m_sub],
            y=Y[m_sub, h_i],
            subject_ids=sids[m_sub],
            window_start_ts=bundle["window_start_ts"][m_sub],
            origin_ts=ots[m_sub],
            target_ts=tgt_by_h[h_min_ex][m_sub],
        )
        ev_ref = evaluate_predictions(sw_sub, preds[m_ref]["med"][m_sub, h_i], model_id=m_ref)
        ev_cand = evaluate_predictions(sw_sub, preds[m_cand]["med"][m_sub, h_i], model_id=m_cand)
        cr = compare_models_by_subject(ev_ref, ev_cand, seed=9430)
        ex_paired.append(
            {
                "comparison": label,
                "n_subjects": int(cr["n_subjects"]),
                "n_windows": int(np.sum(m_sub)),
                "mean_delta_mae_mgdl": float(cr["mean_delta_mae"]),
                "subjects_improved": int(cr["subjects_improved"]),
                "wilcoxon_p_raw": float(cr["wilcoxon_p_value"]),
                "exact_sign_flip_p": float(cr["exact_permutation_p_value"]),
            }
        )
    raw_ps = [r["wilcoxon_p_raw"] for r in ex_paired]
    ph = holm_bonferroni(raw_ps)
    for i_r, r_d in enumerate(ex_paired):
        r_d["wilcoxon_p_holm"] = float(ph[i_r])
    pd.DataFrame(ex_paired).to_csv(out_dir / "hupa_real_fitbit_exercise_paired_tests.csv", index=False)

    return {
        "n_windows_total": int(len(ots)),
        "strata_counts": {k: int(np.sum(m)) for k, m in strata},
    }


def main() -> None:
    sh_out = REPO_ROOT / "results" / "shanghai_t1dm_external_validation"
    ex_out = REPO_ROOT / "results" / "hupa_ucm_exercise_stress_audit"
    proto_path = sh_out / "preregistered_shanghai_protocol.json"
    lock_path = sh_out / "preregistered_shanghai_protocol.sha256"

    if not proto_path.exists() or not lock_path.exists():
        raise RuntimeError("ABORT: Pre-registered ShanghaiT1DM + Exercise protocol lock missing!")
    exp_sha = lock_path.read_text(encoding="utf-8").splitlines()[0].split()[0].strip()
    act_sha = _sha256(proto_path)
    if act_sha != exp_sha:
        raise RuntimeError(f"ABORT: Protocol SHA-256 mismatch ({act_sha} != {exp_sha})")

    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    assert proto["clinical_use"] is False and proto["medical_device"] is False

    locks = proto["code_and_checkpoint_sha256_locks"]
    assert _sha256(REPO_ROOT / "src/iints/forecasting/data/shanghai_t1dm_adapter.py") == locks["shanghai_t1dm_adapter_py"]
    assert _sha256(REPO_ROOT / "src/iints/forecasting/data/hupa_ucm_adapter.py") == locks["hupa_ucm_adapter_py"]
    assert _sha256(REPO_ROOT / "src/iints/forecasting/models/tdd_adaptive_v2.py") == locks["tdd_adaptive_v2_py"]
    assert _sha256(REPO_ROOT / "deploy/mcu_nostd/src/online_quarantined_v2.rs") == locks["online_quarantined_v2_rs"]
    assert _sha256(REPO_ROOT / "deploy/mcu_nostd/c99/iints_v2_online_quarantined_mcu.h") == locks["iints_v2_online_quarantined_mcu_h"]

    sh_zip = REPO_ROOT / "data/external/shanghai_t1dm_2023/diabetes_datasets.zip"
    assert _sha256(sh_zip) == locks["shanghai_official_zip"]
    assert hashlib.md5(sh_zip.read_bytes()).hexdigest() == proto["external_cohort_4_shanghai_t1dm"]["publisher_md5"]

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

    # A. Untouched Cohort 4 (`ShanghaiT1DM`, `N=12`, `16` admissions)
    sh_ext = REPO_ROOT / "data/external/shanghai_t1dm_2023/extracted"
    sh_mv, sh_qual, sh_reps = load_shanghai_t1dm_multivariate_dataset(sh_ext)
    sh_summary = _run_shanghai_validation(
        sh_out, sh_mv, sh_reps, exo_mean, exo_std, m_std, m_fkd, m_nano, cqr_map, tdd_scaler, gated_v2
    )
    sh_summary["total_valid_5m_rows"] = int(sh_qual.total_valid_rows)

    # B. Real Measured Fitbit Physical Activity & Heart-Rate Audit (`HUPA-UCM`, `0%` synthetic)
    hupa_csv_dir = REPO_ROOT / "data/external/hupa_ucm_2024/preprocessed"
    ex_summary = _run_hupa_real_exercise_audit(
        ex_out, hupa_csv_dir, exo_mean, exo_std, m_std, m_fkd, m_nano, cqr_map, tdd_scaler, gated_v2
    )

    # Write SHA-256 manifests for both output bundles
    for d_out, meta_d in [(sh_out, sh_summary), (ex_out, ex_summary)]:
        (d_out / "validation_summary.json").write_text(
            json.dumps({"clinical_use": False, "medical_device": False, "protocol_sha256": act_sha, **meta_d}, indent=2),
            encoding="utf-8",
        )
        man = {p.name: _sha256(p) for p in sorted(d_out.iterdir()) if p.is_file() and p.name != "artifact_manifest.json"}
        (d_out / "artifact_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    print("COMPLETED SHANGHAI T1DM:", json.dumps(sh_summary, indent=2))
    print("COMPLETED HUPA EXERCISE:", json.dumps(ex_summary, indent=2))


if __name__ == "__main__":
    main()
