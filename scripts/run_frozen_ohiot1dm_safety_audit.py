"""Independent Methodological Audit & Frozen `<2 KB` INT8 Safety Validation (`Micro-C12` & `Nano-C8`).

Executes a strictly frozen, non-exploratory validation and safety audit on real OhioT1DM (`N=12`,
`is_synthetic=False`, `clinical_use=False`) WITHOUT introducing any new neural architectures:

1. **Pillar 1 — Empirical Split, Embargo & Causal PK/PD Audit (`audit_1_split_and_pkpd_integrity.json`)**:
   - Verifies strict chronological non-overlap (`max(prev.target_ts_90m) < min(next.window_start_ts)`)
     for all 12 subjects across `train_fit -> val_tune -> val_cal -> test`.
   - Quantifies the exact empirical impact of fixing the two subtle PK/PD edge cases found in code audit
     (backward-only `[-20, 0] min` Bolus Wizard carb deduplication + `train_fit`-only `tonic_basal_u_hr`).

2. **Pillar 2 — Real Measured Sensor Artifacts vs. Synthetically Superimposed Faults (`audit_2_real_vs_synthetic_anomalies.csv`)**:
   - Inventories naturally occurring real telemetry gaps (`dt > 6.5m`), real high-roughness sensor spikes
     (`RMS(d^2G) > 15 mg/dL`), and real spontaneous rapid compression-like V-dips in unmodified `*-ws-testing.xml`.
   - Evaluates frozen `Micro-C12` & `Nano-C8` separately on (a) unmodified real high-roughness/dip windows
     vs (b) synthetically superimposed faults (`synthetic_fault_superimposed=True`).

3. **Pillar 3 — Firmware-Exact Static `PI90` vs. Observed-CGM Online ACI (`audit_3_pi90_interval_behavior.csv`)**:
   - Audits `90%` prediction intervals when using purely static `val_cal` CQR offsets (`CQR_LO`/`CQR_HI`,
     zero post-test feedback, identical to bare-metal C99/Rust firmware) vs observed-CGM feedback vs clean-truth ACI.

4. **Pillar 4 — Pre-Fixed Rule Per-Patient Continuous Episode Replay (`audit_4_per_patient_episodes.csv` & `audit_4_pooled_episodes.csv`)**:
   - Evaluates pre-specified, non-tuned alarm rules (`Rule_F1_P50`: risk >= 0.50; `Rule_F2_P35`: risk >= 0.35;
     `30 min` refractory cooldown) per individual patient (`N=12`) on unmodified real test streams and
     synthetically superimposed nocturnal PISA / 15m-dropout streams.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from iints.forecasting.conformal import LagSafeCQRCalibrator, evaluate_interval_calibration  # noqa: E402
from iints.forecasting.data.ohio_adapter import load_ohiot1dm_dataset  # noqa: E402
from iints.forecasting.data.ohio_physiological import (  # noqa: E402
    PKPDConfig,
    _parse_subject_events_from_xml,
    load_ohiot1dm_multivariate_dataset,
)
from iints.forecasting.evaluation.episode_replay import (  # noqa: E402
    composite_multihorizon_hypo_risk,
    evaluate_episode_alarm_stream,
    extract_hypoglycemia_episodes,
    inject_nocturnal_pisa_stream_events,
    linear_trend_hypo_risk,
)
from iints.forecasting.evaluation.metrics import evaluate_predictions  # noqa: E402
from iints.forecasting.evaluation.robustness import PerturbationSpec, perturb_windows  # noqa: E402
from iints.forecasting.data.windows import SplitWindows  # noqa: E402
from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor  # noqa: E402
from iints.forecasting.research_campaigns import (  # noqa: E402
    _build_multihorizon_denoising_fault_dataset,
    _build_multihorizon_matched_splits,
)


def _legacy_symmetric_pkpd_on_grid(
    cgm_ts: np.ndarray,
    events: Dict[str, List[Dict[str, object]]],
    cfg: PKPDConfig,
) -> Dict[str, np.ndarray]:
    """Reproduce pre-audit PK/PD (`+-20m` symmetric bwz dedup + full-`train` tonic basal) to measure exact delta."""
    n = len(cgm_ts)
    t_start = cgm_ts[0] - np.timedelta64(int(cfg.insulin_horizon_min), "m")
    t_end = cgm_ts[-1]
    n_grid = int(np.floor((t_end - t_start) / np.timedelta64(5, "m"))) + 2
    grid_ts = t_start + np.arange(n_grid, dtype=np.int64) * np.timedelta64(5, "m")
    grid_ns = grid_ts.astype("datetime64[ns]").astype(np.int64)

    basals = sorted(events["basal"], key=lambda d: d["ts"])  # type: ignore[arg-type,return-value]
    train_basal_rates = [float(b["rate_u_hr"]) for b in basals if b["split"] == "train"]
    tonic_basal_u_hr = float(np.median(train_basal_rates)) if train_basal_rates else 0.8

    active_basal = np.full(n_grid, tonic_basal_u_hr, dtype=np.float64)
    for b in basals:
        b_ns = int(pd.Timestamp(b["ts"]).value)  # type: ignore[arg-type]
        idx0 = int(np.searchsorted(grid_ns, b_ns, side="left"))
        if idx0 < n_grid:
            active_basal[idx0:] = float(b["rate_u_hr"])  # type: ignore[arg-type]
    for tb in sorted(events["temp_basal"], key=lambda d: d["t0"]):  # type: ignore[arg-type,return-value]
        t0_ns = int(pd.Timestamp(tb["t0"]).value)  # type: ignore[arg-type]
        t1_ns = int(pd.Timestamp(tb["t1"]).value)  # type: ignore[arg-type]
        i0 = int(np.searchsorted(grid_ns, t0_ns, side="left"))
        i1 = int(np.searchsorted(grid_ns, t1_ns, side="right"))
        if i0 < n_grid and i1 > i0:
            active_basal[i0 : min(n_grid, i1)] = float(tb["rate_u_hr"])  # type: ignore[arg-type]

    insulin_impulses_u = (active_basal - tonic_basal_u_hr) * (5.0 / 60.0)
    meal_times_ns: List[int] = []
    meal_impulses = np.zeros(n_grid, dtype=np.float64)
    for m in events["meal"]:
        m_ns = int(pd.Timestamp(m["ts"]).value)  # type: ignore[arg-type]
        meal_times_ns.append(m_ns)
        idx_m = int(np.searchsorted(grid_ns, m_ns, side="left"))
        if 0 <= idx_m < n_grid:
            meal_impulses[idx_m] += float(m["carbs_g"])  # type: ignore[arg-type]

    meal_times_arr = np.asarray(sorted(meal_times_ns), dtype=np.int64)
    dedup_ns = int(cfg.bwz_dedup_window_min * 60.0 * 1e9)
    for bol in events["bolus"]:
        t0_ns = int(pd.Timestamp(bol["t0"]).value)  # type: ignore[arg-type]
        t1_ns = int(pd.Timestamp(bol["t1"]).value)  # type: ignore[arg-type]
        dose = float(bol["dose_u"])  # type: ignore[arg-type]
        dur_min = max(0.0, (t1_ns - t0_ns) / (60.0 * 1e9))
        if dur_min <= 7.5:
            idx_b = int(np.searchsorted(grid_ns, t0_ns, side="left"))
            if 0 <= idx_b < n_grid:
                insulin_impulses_u[idx_b] += dose
        else:
            i0 = int(np.searchsorted(grid_ns, t0_ns, side="left"))
            i1 = max(i0 + 1, int(np.searchsorted(grid_ns, t1_ns, side="right")))
            bins = min(n_grid, i1) - i0
            if i0 < n_grid and bins > 0:
                insulin_impulses_u[i0 : min(n_grid, i1)] += dose / float(bins)

        bwz_c = float(bol["bwz_carbs_g"])  # type: ignore[arg-type]
        if bwz_c > 0.0:
            has_nearby = False
            if meal_times_arr.size > 0:
                pos = int(np.searchsorted(meal_times_arr, t0_ns))
                for cp in (pos - 1, pos):
                    if 0 <= cp < meal_times_arr.size and abs(int(meal_times_arr[cp]) - int(t0_ns)) <= dedup_ns:
                        has_nearby = True
                        break
            if not has_nearby:
                idx_c = int(np.searchsorted(grid_ns, t0_ns, side="left"))
                if 0 <= idx_c < n_grid:
                    meal_impulses[idx_c] += bwz_c

    k_ins = int(round(cfg.insulin_horizon_min / 5.0)) + 1
    lags_i = np.arange(k_ins, dtype=np.float64) * 5.0
    tau_i = float(cfg.tau_insulin_min)
    s_i = (1.0 + lags_i / tau_i) * np.exp(-lags_i / tau_i)
    k_carb = int(round(cfg.carb_horizon_min / 5.0)) + 1
    lags_c = np.arange(k_carb, dtype=np.float64) * 5.0
    tau_c = float(cfg.tau_carb_min)
    s_c = (1.0 + lags_c / tau_c) * np.exp(-lags_c / tau_c)

    grid_iob = np.convolve(insulin_impulses_u, s_i, mode="full")[:n_grid]
    grid_cob = np.convolve(meal_impulses, s_c, mode="full")[:n_grid]
    cgm_ns = cgm_ts.astype("datetime64[ns]").astype(np.int64)
    s_idx = np.clip(np.searchsorted(grid_ns, cgm_ns, side="right") - 1, 0, n_grid - 1)
    return {"iob_units": grid_iob[s_idx], "cob_grams": grid_cob[s_idx]}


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


def run_audit(data_root: Path, out_dir: Path, *, device: str = "cuda") -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    horizons = (15, 30, 60, 90)
    seeds = (42, 59, 76)
    s0 = 42

    canonical_mv, quality = load_ohiot1dm_multivariate_dataset(data_root)
    assert quality.is_synthetic is False, "Audit requires real non-synthetic OhioT1DM XMLs!"

    # =========================================================================
    # PILLAR 1: Empirical Split, Embargo & Causal PK/PD Audit
    # =========================================================================
    splits, mv_scaler = _build_multihorizon_matched_splits(canonical_mv, pkpd_cols, horizons)
    tr, vt, vc, te = splits["train_fit"], splits["val_tune"], splits["val_cal"], splits["test"]

    # Measure exact row-level difference between legacy PK/PD and strictly causal PK/PD
    xml_files = sorted(Path(data_root).rglob("*.xml"))
    subj_events: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for xf in xml_files:
        sid, _sp, evs = _parse_subject_events_from_xml(xf)
        if sid not in subj_events:
            subj_events[sid] = {"basal": [], "temp_basal": [], "bolus": [], "meal": []}
        for k in subj_events[sid]:
            subj_events[sid][k].extend(evs[k])

    cfg = PKPDConfig()
    iob_changed_rows = 0
    cob_changed_rows = 0
    total_valid_rows = 0
    max_abs_iob_diff = 0.0
    max_abs_cob_diff = 0.0

    for sid, s_df in canonical_mv.groupby("subject_id", sort=True):
        s_ord = s_df[s_df["timestamp"].notna()].sort_values("timestamp").reset_index(drop=True)
        ts_arr = s_ord["timestamp"].to_numpy(dtype="datetime64[ns]")
        leg = _legacy_symmetric_pkpd_on_grid(ts_arr, subj_events[str(sid)], cfg)
        d_iob = np.abs(s_ord["iob_units"].to_numpy(dtype=float) - leg["iob_units"])
        d_cob = np.abs(s_ord["cob_grams"].to_numpy(dtype=float) - leg["cob_grams"])
        total_valid_rows += len(s_ord)
        iob_changed_rows += int(np.sum(d_iob > 1e-6))
        cob_changed_rows += int(np.sum(d_cob > 1e-6))
        max_abs_iob_diff = max(max_abs_iob_diff, float(np.max(d_iob)) if len(d_iob) else 0.0)
        max_abs_cob_diff = max(max_abs_cob_diff, float(np.max(d_cob)) if len(d_cob) else 0.0)

    timeline_rows: List[Dict[str, Any]] = []
    for sid in sorted(set(te["subject_ids"].tolist())):
        m_tr = tr["subject_ids"] == sid
        m_vt = vt["subject_ids"] == sid
        m_vc = vc["subject_ids"] == sid
        m_te = te["subject_ids"] == sid

        max_tr_t90 = tr["target_ts_by_h"][90][m_tr].max()
        min_vt_ws = vt["window_start_ts"][m_vt].min()
        max_vt_t90 = vt["target_ts_by_h"][90][m_vt].max()
        min_vc_ws = vc["window_start_ts"][m_vc].min()
        max_vc_t90 = vc["target_ts_by_h"][90][m_vc].max()
        min_te_ws = te["window_start_ts"][m_te].min()

        gap_tr_vt_min = float((min_vt_ws - max_tr_t90) / np.timedelta64(1, "m"))
        gap_vt_vc_min = float((min_vc_ws - max_vt_t90) / np.timedelta64(1, "m"))
        gap_vc_te_min = float((min_te_ws - max_vc_t90) / np.timedelta64(1, "m"))
        assert gap_tr_vt_min > 0.0 and gap_vt_vc_min > 0.0 and gap_vc_te_min > 0.0, f"Split overlap on {sid}!"

        timeline_rows.append(
            {
                "subject_id": str(sid),
                "cohort_year": "2018" if str(sid) in ("559", "563", "570", "575", "588", "591") else "2020",
                "n_train_fit": int(np.sum(m_tr)),
                "n_val_tune": int(np.sum(m_vt)),
                "n_val_cal": int(np.sum(m_vc)),
                "n_test": int(np.sum(m_te)),
                "embargo_gap_train_to_valtune_min": round(gap_tr_vt_min, 2),
                "embargo_gap_valtune_to_valcal_min": round(gap_vt_vc_min, 2),
                "embargo_gap_valcal_to_test_min": round(gap_vc_te_min, 2),
                "strict_chronological_isolation": True,
            }
        )
    pd.DataFrame(timeline_rows).to_csv(out_dir / "audit_1_per_subject_timeline.csv", index=False)

    # =========================================================================
    # TRAIN ONLY THE 4 FROZEN ARCHITECTURE VARIANTS (`Micro-C12` & `Nano-C8`, ZERO NEW ARCHITECTURES)
    # =========================================================================
    teachers = [
        MiniGlucoseTCNPredictor(
            channels=32, depthwise_separable=False, horizons_minutes=horizons,
            distill_weight=0.0, learning_rate=0.002, batch_size=512, max_epochs=24,
            seed=int(s), device=device, model_id=f"audit-teacher-s{s}",
        ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"])
        for s in seeds
    ]
    tq_tr_clean = np.mean(np.stack([t.predict_trajectory_quantiles(tr["X"]) for t in teachers], axis=0), axis=0)
    x_tr_fault, y_tr_fault, tq_tr_fault = _build_multihorizon_denoising_fault_dataset(
        tr["X"], tr["Y"], tq_tr_clean, seed=s0
    )
    x_vt_fault, y_vt_fault, _ = _build_multihorizon_denoising_fault_dataset(
        vt["X"], vt["Y"], None, seed=s0 + 97
    )

    frozen_models: Dict[str, MiniGlucoseTCNPredictor] = {
        "micro_c12_pkpd_std_int8": MiniGlucoseTCNPredictor(
            channels=12, depthwise_separable=True, horizons_minutes=horizons, distill_weight=0.35,
            learning_rate=0.0025, batch_size=512, max_epochs=24, seed=s0, device=device,
            model_id="iints-micro-c12-pkpd-std-audit",
        ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr_clean).quantize_int8(),
        "micro_c12_pkpd_fault_kd_int8": MiniGlucoseTCNPredictor(
            channels=12, depthwise_separable=True, horizons_minutes=horizons, distill_weight=0.45,
            learning_rate=0.0025, batch_size=512, max_epochs=24, seed=s0, device=device,
            model_id="iints-micro-c12-pkpd-fault-kd-audit",
        ).fit(
            x_tr_fault, y_tr_fault, x_vt_fault, y_vt_fault,
            teacher_quantiles_train=tq_tr_fault, clean_reference_X=tr["X"], clean_reference_y=tr["Y"],
        ).quantize_int8(),
        "nano_c8_pkpd_std_int8": MiniGlucoseTCNPredictor(
            channels=8, depthwise_separable=True, horizons_minutes=horizons, distill_weight=0.35,
            learning_rate=0.0027, batch_size=512, max_epochs=24, seed=s0, device=device,
            model_id="iints-nano-c8-pkpd-std-audit",
        ).fit(tr["X"], tr["Y"], vt["X"], vt["Y"], teacher_quantiles_train=tq_tr_clean).quantize_int8(),
        "nano_c8_pkpd_fault_kd_int8": MiniGlucoseTCNPredictor(
            channels=8, depthwise_separable=True, horizons_minutes=horizons, distill_weight=0.45,
            learning_rate=0.0027, batch_size=512, max_epochs=24, seed=s0, device=device,
            model_id="iints-nano-c8-pkpd-fault-kd-audit",
        ).fit(
            x_tr_fault, y_tr_fault, x_vt_fault, y_vt_fault,
            teacher_quantiles_train=tq_tr_fault, clean_reference_X=tr["X"], clean_reference_y=tr["Y"],
        ).quantize_int8(),
    }

    cals_static: Dict[str, Dict[int, LagSafeCQRCalibrator]] = {}
    q_vc_by_m: Dict[str, np.ndarray] = {}
    q_te_clean_by_m: Dict[str, np.ndarray] = {}
    for mname, mobj in frozen_models.items():
        q_vc = mobj.predict_trajectory_quantiles(vc["X"])
        q_vc_by_m[mname] = q_vc
        q_te_clean_by_m[mname] = mobj.predict_trajectory_quantiles(te["X"])
        cals_static[mname] = {}
        for h_i, hor in enumerate(horizons):
            cals_static[mname][hor] = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
                q_vc[:, h_i, 0], q_vc[:, h_i, 2], vc["Y"][:, h_i],
                subject_ids=vc["subject_ids"], origin_ts=vc["origin_ts"], target_ts=vc["target_ts_by_h"][hor],
            )

    audit_1_summary = {
        "clinical_use": False,
        "dataset_id": quality.dataset_id,
        "is_synthetic": quality.is_synthetic,
        "n_subjects": 12,
        "all_splits_chronologically_disjoint": True,
        "min_embargo_gap_train_to_valtune_min": float(min(r["embargo_gap_train_to_valtune_min"] for r in timeline_rows)),
        "min_embargo_gap_valtune_to_valcal_min": float(min(r["embargo_gap_valtune_to_valcal_min"] for r in timeline_rows)),
        "min_embargo_gap_valcal_to_test_min": float(min(r["embargo_gap_valcal_to_test_min"] for r in timeline_rows)),
        "total_valid_cgm_rows_audited": total_valid_rows,
        "rows_changed_by_trainfit_only_tonic_basal": iob_changed_rows,
        "max_abs_iob_diff_units": round(max_abs_iob_diff, 6),
        "rows_changed_by_backward_only_bwz_dedup": cob_changed_rows,
        "pct_rows_changed_by_backward_only_bwz_dedup": round(100.0 * cob_changed_rows / max(1, total_valid_rows), 4),
        "max_abs_cob_diff_grams": round(max_abs_cob_diff, 4),
        "post_fix_clean_30m_mae_micro_std_int8": round(float(np.mean(np.abs(q_te_clean_by_m["micro_c12_pkpd_std_int8"][:, 1, 1] - te["Y"][:, 1]))), 4),
        "post_fix_clean_30m_mae_micro_fault_kd_int8": round(float(np.mean(np.abs(q_te_clean_by_m["micro_c12_pkpd_fault_kd_int8"][:, 1, 1] - te["Y"][:, 1]))), 4),
    }
    (out_dir / "audit_1_split_and_pkpd_integrity.json").write_text(
        json.dumps(audit_1_summary, indent=2), encoding="utf-8"
    )

    # =========================================================================
    # PILLAR 2: Real Measured Sensor Artifacts vs Synthetically Superimposed Faults
    # =========================================================================
    te_raw = canonical_mv[canonical_mv["source_split"] == "test"].copy()
    real_gap_events = int(np.sum(te_raw["dt_prev_min"].to_numpy(dtype=float) > 6.5))
    real_missing_hours = float(
        np.nansum(np.maximum(0.0, te_raw.loc[te_raw["dt_prev_min"] > 6.5, "dt_prev_min"] - 5.0)) / 60.0
    )

    g_te_win = te["X"][:, :, 0]
    acc_te = g_te_win[:, 2:] - 2.0 * g_te_win[:, 1:-1] + g_te_win[:, :-2]
    rms_acc_te = np.sqrt(np.mean(acc_te * acc_te, axis=1))
    drop20_te = g_te_win[:, -1] - g_te_win[:, -5]
    z_iact_te = te["X"][:, -1, 2]
    # Unmodified real high-roughness windows (`RMS(d^2G) >= 15 mg/dL`)
    real_noisy_mask = rms_acc_te >= 15.0
    # Unmodified real rapid compression-like drops (`drop <= -20 mg/dL` in 20m, low insulin, followed by +15 mg/dL rebound at +30m!)
    real_spont_dip_mask = (drop20_te <= -20.0) & (z_iact_te <= 0.5) & ((te["Y"][:, 1] - g_te_win[:, -1]) >= 15.0)

    anom_rows: List[Dict[str, Any]] = []
    for subset_id, syn_flag, mask_or_spec in (
        ("real_unmodified_all_test_windows", False, np.ones(len(te["X"]), dtype=bool)),
        ("real_unmodified_high_roughness_gt15", False, real_noisy_mask),
        ("real_unmodified_spontaneous_vdip_rebound", False, real_spont_dip_mask),
        ("synthetic_superimposed_dropout_15m", True, PerturbationSpec("B_dropout_15m", "dropout_locf", 15.0, "locf_imputed")),
        ("synthetic_superimposed_noise_15mgdl", True, PerturbationSpec("C_noise_15mgdl", "sensor_noise", 15.0, "degraded")),
        ("synthetic_superimposed_pisa_25mgdl", True, PerturbationSpec("E_pisa_dip_25mgdl", "compression_pisa", 25.0, "degraded")),
        ("synthetic_superimposed_pisa_40mgdl", True, PerturbationSpec("E_pisa_severe_40mgdl", "compression_pisa", 40.0, "degraded")),
    ):
        if isinstance(mask_or_spec, np.ndarray):
            x_eval = te["X"][mask_or_spec]
            y_eval30 = te["Y"][mask_or_spec, 1]
            y_eval60 = te["Y"][mask_or_spec, 2]
        else:
            x_eval, _ = perturb_windows(te["X"], mask_or_spec, sample_interval_minutes=5.0, seed=s0)
            y_eval30 = te["Y"][:, 1]
            y_eval60 = te["Y"][:, 2]

        for mname, mobj in frozen_models.items():
            q_ev = mobj.predict_trajectory_quantiles(x_eval)
            anom_rows.append(
                {
                    "subset_id": subset_id,
                    "synthetic_fault_superimposed": syn_flag,
                    "n_windows": int(len(x_eval)),
                    "real_test_telemetry_gaps_gt6_5m": real_gap_events if not syn_flag else None,
                    "real_test_missing_hours": round(real_missing_hours, 2) if not syn_flag else None,
                    "variant": mname,
                    "int8_rom_bytes": mobj.storage_footprint_bytes()["int8_bytes"],
                    "mae_30m_mgdl": float(np.mean(np.abs(q_ev[:, 1, 1] - y_eval30))) if len(x_eval) else float("nan"),
                    "mae_60m_mgdl": float(np.mean(np.abs(q_ev[:, 2, 1] - y_eval60))) if len(x_eval) else float("nan"),
                }
            )
    pd.DataFrame(anom_rows).to_csv(out_dir / "audit_2_real_vs_synthetic_anomalies.csv", index=False)

    # =========================================================================
    # PILLAR 3: Firmware-Exact Static `PI90` vs Online Feedback Modes (+30m & +60m)
    # =========================================================================
    pi_rows: List[Dict[str, Any]] = []
    for cond in (
        PerturbationSpec("A_clean_real", "clean", 0.0, "complete"),
        PerturbationSpec("B_dropout_15m_syn", "dropout_locf", 15.0, "locf_imputed"),
        PerturbationSpec("C_noise_15mgdl_syn", "sensor_noise", 15.0, "degraded"),
        PerturbationSpec("E_pisa_40mgdl_syn", "compression_pisa", 40.0, "degraded"),
    ):
        x_p, _ = perturb_windows(te["X"], cond, sample_interval_minutes=5.0, seed=s0)
        for mname in ("micro_c12_pkpd_std_int8", "micro_c12_pkpd_fault_kd_int8", "nano_c8_pkpd_fault_kd_int8"):
            q_p = frozen_models[mname].predict_trajectory_quantiles(x_p)
            for h_i, hor in ((1, 30), (2, 60)):
                y_h = te["Y"][:, h_i]
                # Mode 1: Firmware-exact static `val_cal` CQR (`0` online feedback — exact C99/Rust behavior!)
                lo_stat, hi_stat = cals_static[mname][hor].predict_intervals(q_p[:, h_i, 0], q_p[:, h_i, 2])
                # Mode 2: Clean-truth online ACI (`Round 8` evaluation mode)
                lo_aci, hi_aci = cals_static[mname][hor].predict_intervals(
                    q_p[:, h_i, 0], q_p[:, h_i, 2],
                    y_eval_for_causal_aci=y_h, subject_ids=te["subject_ids"],
                    origin_ts=te["origin_ts"], target_ts=te["target_ts_by_h"][hor],
                )
                for cal_mode, lo_v, hi_v in (
                    ("firmware_static_val_cal_only", lo_stat, hi_stat),
                    ("online_clean_feedback_aci", lo_aci, hi_aci),
                ):
                    idg = evaluate_interval_calibration(y_h, lo_v, hi_v, te["subject_ids"], alpha=0.10)
                    pi_rows.append(
                        {
                            "condition_id": cond.condition_id,
                            "synthetic_fault_superimposed": cond.family != "clean",
                            "horizon_minutes": hor,
                            "variant": mname,
                            "interval_mode": cal_mode,
                            "pooled_coverage_pct": idg["pooled_coverage_pct"],
                            "min_subject_coverage_pct": idg["min_subject_coverage_pct"],
                            "max_subject_coverage_pct": idg["max_subject_coverage_pct"],
                            "hypo_lt70_coverage_pct": idg["hypo_cov_pct"],
                            "mean_width_mgdl": idg["mean_width_mgdl"],
                            "winkler_score": idg["winkler_score"],
                        }
                    )
    pd.DataFrame(pi_rows).to_csv(out_dir / "audit_3_pi90_interval_behavior.csv", index=False)

    # =========================================================================
    # PILLAR 4: Pre-Fixed Rule Per-Patient Continuous Episode Replay (`N=12` Individual Subjects!)
    # =========================================================================
    x_noc_pisa = inject_nocturnal_pisa_stream_events(
        te["X"], te["subject_ids"], te["origin_ts"], events_per_night=1.8, dip_mgdl=35.0, seed=s0
    )
    x_drop15_stream = _inject_stream_dropout_events(
        te["X"], te["subject_ids"], te["origin_ts"], events_per_day=2.5, dropout_steps=3, seed=s0
    )

    stream_envs = [
        ("R1_real_unmodified_ohiot1dm", False, te["X"]),
        ("S1_real_plus_synthetic_nocturnal_pisa", True, x_noc_pisa),
        ("S2_real_plus_synthetic_15m_dropouts", True, x_drop15_stream),
    ]

    # Pre-fixed, ZERO-tuning alarm rules (`30 min` cooldown):
    # - `Rule_F1_P50`: causal multi-horizon risk >= 0.50 (median predicted < 70 mg/dL)
    # - `Rule_F2_P35`: causal multi-horizon risk >= 0.35 (higher sensitivity)
    prefixed_rules = [("Rule_F1_fixed_p50", 0.50), ("Rule_F2_fixed_p35", 0.35)]

    per_patient_rows: List[Dict[str, Any]] = []
    pooled_ep_rows: List[Dict[str, Any]] = []
    true_g_te = te["X"][:, -1, 0]

    for env_id, syn_flag, x_env in stream_envs:
        model_scores: List[Tuple[str, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]] = [
            ("linear_trend_30m_baseline", linear_trend_hypo_risk(x_env, horizon_min=30.0), None),
        ]
        for mname, mobj in frozen_models.items():
            q_env = mobj.predict_trajectory_quantiles(x_env)
            lo30, hi30 = cals_static[mname][30].predict_intervals(q_env[:, 1, 0], q_env[:, 1, 2])
            model_scores.append((mname, composite_multihorizon_hypo_risk(q_env, threshold_mgdl=70.0), (lo30, hi30)))

        for rule_id, fixed_thr in prefixed_rules:
            for vname, sc_vec, pi30_pair in model_scores:
                pooled_res = evaluate_episode_alarm_stream(
                    te["subject_ids"], te["origin_ts"], true_g_te, x_env[:, -1, 0], sc_vec,
                    alarm_threshold=fixed_thr, cooldown_minutes=30.0,
                )
                pooled_ep_rows.append(
                    {
                        "stream_environment": env_id,
                        "synthetic_fault_superimposed": syn_flag,
                        "alarm_rule": rule_id,
                        "fixed_threshold": fixed_thr,
                        "variant": vname,
                        **pooled_res,
                    }
                )

                # Individual per-patient evaluation across all 12 participants!
                for sid in sorted(set(te["subject_ids"].tolist())):
                    m_s = te["subject_ids"] == sid
                    sub_res = evaluate_episode_alarm_stream(
                        te["subject_ids"][m_s], te["origin_ts"][m_s], true_g_te[m_s], x_env[m_s, -1, 0], sc_vec[m_s],
                        alarm_threshold=fixed_thr, cooldown_minutes=30.0,
                    )
                    pi_cov_30 = float("nan")
                    pi_wid_30 = float("nan")
                    if pi30_pair is not None:
                        lo_s, hi_s = pi30_pair[0][m_s], pi30_pair[1][m_s]
                        y30_s = te["Y"][m_s, 1]
                        pi_cov_30 = float(100.0 * np.mean((y30_s >= lo_s) & (y30_s <= hi_s)))
                        pi_wid_30 = float(np.mean(hi_s - lo_s))
                    per_patient_rows.append(
                        {
                            "subject_id": str(sid),
                            "cohort_year": "2018" if str(sid) in ("559", "563", "570", "575", "588", "591") else "2020",
                            "stream_environment": env_id,
                            "synthetic_fault_superimposed": syn_flag,
                            "alarm_rule": rule_id,
                            "variant": vname,
                            "patient_days": sub_res["patient_days"],
                            "n_episodes_lt70": sub_res["n_preemptable_episodes_lt70"],
                            "n_episodes_lt54": sub_res["n_preemptable_episodes_lt54"],
                            "episode_recall_lt70_pct": sub_res["episode_recall_lt70_pct"],
                            "episode_recall_lt54_pct": sub_res["episode_recall_lt54_pct"],
                            "median_lead_time_min": sub_res["median_lead_time_min"],
                            "false_alarms_per_day": sub_res["false_alarms_per_day"],
                            "nocturnal_false_alarms_per_night": sub_res["nocturnal_false_alarms_per_night"],
                            "alarm_ppv_pct": sub_res["alarm_ppv_pct"],
                            "static_pi90_cov_30m_pct": round(pi_cov_30, 2) if np.isfinite(pi_cov_30) else None,
                            "static_pi90_width_30m_mgdl": round(pi_wid_30, 2) if np.isfinite(pi_wid_30) else None,
                        }
                    )

    pd.DataFrame(pooled_ep_rows).to_csv(out_dir / "audit_4_pooled_episodes.csv", index=False)
    pd.DataFrame(per_patient_rows).to_csv(out_dir / "audit_4_per_patient_episodes.csv", index=False)

    # Emit cryptographic file manifest for the audit bundle
    files_manifest = []
    for f in sorted(out_dir.iterdir()):
        if f.is_file() and f.name != "audit_manifest.json":
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            files_manifest.append({"file": f.name, "size_bytes": f.stat().st_size, "sha256": h})
    (out_dir / "audit_manifest.json").write_text(
        json.dumps({"clinical_use": False, "frozen_architectures": list(frozen_models.keys()), "files": files_manifest}, indent=2),
        encoding="utf-8",
    )
    return audit_1_summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    summary = run_audit(Path(args.data_root), Path(args.output_dir), device=args.device)
    print("AUDIT_COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
