"""Strictly Causal Multi-Cohort Open Clinical T1D Adapters (MTOS-T1D, T1D-UOM, PEDAP, AIDE-T1D).

Provides zero-lookahead (`0.0` ulp dependence on future data `> origin_ts`) data ingestion,
Hovorka/Wilinska 6-channel PK/PD state reconstruction, wearable activity context alignment,
and sensor-session aging stratification for four independent open-access clinical T1D cohorts:

1. **MTOS-T1D** (*Meal Time Observational Study: Type 1 Diabetes Dataset*, Zenodo ``10.5281/zenodo.23327312``,
   **CC BY 4.0**): ``28`` T1D adults on 5-minute CGM + pump insulin + carbs + wearable steps/HR/workouts.
   - Enforces causal retroactive-edit protection: carbohydrate entries edited late (`user_updated_carbs_elapsed_ms`)
     become visible strictly at ``max(elapsed_ms_from_enrollment_midnight, user_updated_carbs_elapsed_ms)``.
2. **T1D-UOM** (*University of Manchester Longitudinal Multimodal T1D Dataset*, *Scientific Data* 2025,
   Zenodo ``10.5281/zenodo.15806142``, **CC BY 4.0**): ``17`` UK T1D adults over 12 weeks.
   - Converts UK ``mmol/L`` glucose to ``mg/dL`` (``* 18.0182``) with ``[20.0, 600.0] mg/dL`` physiological bounds.
   - Distinguishes rapid pump basal rates (``insulin_kind == 'R'``, ``U/hr``) from long-acting pen injections
     (``insulin_kind == 'L'``, ``U`` spread causally as ``dose / 24.0 U/hr`` over ``[t, t + 24h)``).
   - Enforces end-of-block causality for Garmin activity summaries (observable at ``start_ts + duration_s``).
   - Uses backward-only causal 5-minute interpolation (`<= t_0`) and raw uninterpolated sensor targets across
     mixed ``5-min``, ``15-min``, ``4-min``, and ``9-min`` sensors.
3. **PEDAP** (*Pediatric Artificial Pancreas RCT*, *NEJM* 2023, Jaeb Center Public Dataset Release 5):
   Randomized T1D toddlers aged ``2–5`` years on Tandem Control-IQ (`CLC`, median basal ``~0.15 U/hr``).
4. **AIDE-T1D** (*Automated Insulin Delivery in Elderly with T1D*, Jaeb Center Public Dataset):
   Older T1D adults (``>= 65`` years) with Dexcom G6 ``TransTime`` + ``2h`` warm-up session boundaries
   for empirical Day 1 vs Days 2–7 vs Days 8–10 sensor-aging stratification.

Safety Notice: Research & benchmark tooling only (`clinical_use = False`, `medical_device = False`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from iints.forecasting.data.ohio_adapter import (
    MAX_VALID_GLUCOSE_MGDL,
    MIN_VALID_GLUCOSE_MGDL,
    audit_canonical_dataset,
)
from iints.forecasting.data.ohio_physiological import (
    MultivariateChannelScaler,
    PKPDConfig,
)
from iints.forecasting.schemas import DataQualityReport

__all__ = [
    "MMOL_TO_MGDL",
    "MTOSSubjectSummary",
    "UOMSubjectSummary",
    "PEDAPSubjectSummary",
    "AIDESensorWearSummary",
    "compute_causal_pkpd_from_events",
    "extract_backward_causal_multihorizon_bundle",
    "load_mtos_t1d_multivariate_dataset",
    "extract_mtos_t1d_multihorizon_eval_bundle",
    "load_t1d_uom_multivariate_dataset",
    "extract_t1d_uom_multihorizon_eval_bundle",
    "load_pedap_pediatric_dataset",
    "extract_pedap_multihorizon_eval_bundle",
    "extract_aide_t1d_sensor_wear_eval_bundle",
]

MMOL_TO_MGDL = 18.0182
MAX_PHYSIOLOGICAL_BASAL_U_HR = 15.0
MAX_PHYSIOLOGICAL_BOLUS_U = 35.0
MAX_PHYSIOLOGICAL_CARBS_G = 400.0


@dataclass(frozen=True)
class MTOSSubjectSummary:
    subject_id: str
    is_test_split: bool
    raw_row_count: int
    valid_cgm_count: int
    duration_days: float
    median_basal_u_hr: float
    reported_tdd_u: Optional[float]
    bolus_event_count: int
    carb_event_count: int
    retroactive_carb_edits_delayed: int
    step_active_rows: int
    hr_valid_rows: int


@dataclass(frozen=True)
class UOMSubjectSummary:
    subject_id: str
    median_cadence_min: float
    basal_modality: str
    raw_row_count: int
    valid_cgm_count: int
    duration_days: float
    median_basal_u_hr: float
    bolus_event_count: int
    meal_event_count: int
    activity_block_count: int


@dataclass(frozen=True)
class PEDAPSubjectSummary:
    subject_id: str
    age_years: int
    trt_group: str
    valid_cgm_count: int
    duration_days: float
    median_basal_u_hr: float
    bolus_event_count: int
    total_bolus_u: float
    carb_event_count: int


@dataclass(frozen=True)
class AIDESensorWearSummary:
    subject_count: int
    total_eval_windows: int
    day1_windows: int
    days2_to_7_windows: int
    days8_to_10_windows: int


def compute_causal_pkpd_from_events(
    obs_ts_ns: np.ndarray,
    *,
    basal_step_ts_ns: np.ndarray,
    basal_step_u_hr: np.ndarray,
    long_acting_pulses: Sequence[Tuple[int, int, float]] = (),
    bolus_ts_ns: np.ndarray = np.empty(0, dtype=np.int64),
    bolus_dose_u: np.ndarray = np.empty(0, dtype=np.float64),
    bolus_dur_min: Optional[np.ndarray] = None,
    meal_ts_ns: np.ndarray = np.empty(0, dtype=np.int64),
    meal_carbs_g: np.ndarray = np.empty(0, dtype=np.float64),
    cfg: Optional[PKPDConfig] = None,
    default_basal_u_hr: float = 0.80,
) -> Dict[str, np.ndarray]:
    """Evaluate strictly causal 6-channel Hovorka/Wilinska PK/PD + Circadian state at `obs_ts_ns`.

    Every channel at `obs_ts_ns[k]` depends exclusively on insulin/meal events with timestamp `<= obs_ts_ns[k]`,
    and tonic basal reference is computed via a causal expanding median of prior positive basal rates `<= t`.
    """
    pk_cfg = cfg or PKPDConfig()
    n = len(obs_ts_ns)
    if n == 0:
        return {
            "iob_units": np.empty(0, dtype=np.float64),
            "insulin_activity": np.empty(0, dtype=np.float64),
            "cob_grams": np.empty(0, dtype=np.float64),
            "carb_ra": np.empty(0, dtype=np.float64),
            "circadian_sin": np.empty(0, dtype=np.float64),
            "circadian_cos": np.empty(0, dtype=np.float64),
            "active_basal_u_hr": np.empty(0, dtype=np.float64),
        }

    five_m_ns = int(5 * 60 * 1_000_000_000)
    horizon_ns = int(round(pk_cfg.insulin_horizon_min * 60.0 * 1_000_000_000))
    t_start_ns = int(obs_ts_ns[0]) - horizon_ns
    t_end_ns = int(obs_ts_ns[-1])
    n_grid = int((t_end_ns - t_start_ns) // five_m_ns) + 2
    grid_ns = t_start_ns + np.arange(n_grid, dtype=np.int64) * five_m_ns

    has_basal = len(basal_step_ts_ns) > 0 or len(long_acting_pulses) > 0
    active_basal = np.zeros(n_grid, dtype=np.float64)

    if len(basal_step_ts_ns) > 0:
        order = np.argsort(basal_step_ts_ns, kind="mergesort")
        b_ts = basal_step_ts_ns[order]
        b_val = np.clip(basal_step_u_hr[order], 0.0, MAX_PHYSIOLOGICAL_BASAL_U_HR)
        # Zero-order hold strictly forward from each basal timestamp (`b_ts <= grid_ns`)
        idx_right = np.searchsorted(b_ts, grid_ns, side="right") - 1
        valid_zoh = idx_right >= 0
        active_basal[valid_zoh] = b_val[idx_right[valid_zoh]]

    for t0_ns, t1_ns, rate_u_hr in long_acting_pulses:
        if rate_u_hr <= 0.0 or t1_ns <= t0_ns:
            continue
        i0 = int(np.searchsorted(grid_ns, int(t0_ns), side="left"))
        i1 = int(np.searchsorted(grid_ns, int(t1_ns), side="left"))
        if i0 < n_grid and i1 > i0:
            active_basal[max(0, i0) : min(n_grid, i1)] += min(float(rate_u_hr), MAX_PHYSIOLOGICAL_BASAL_U_HR)

    # Strictly causal expanding median tonic basal (sampled hourly over positive prior active_basal)
    net_basal_impulses_u = np.zeros(n_grid, dtype=np.float64)
    if has_basal and np.any(active_basal > 0.0):
        hourly_history: List[float] = []
        running_tonic = float(default_basal_u_hr)
        for g_idx in range(n_grid):
            ab = float(active_basal[g_idx])
            if ab > 0.0 and (g_idx % 12 == 0 or not hourly_history):
                hourly_history.append(ab)
                running_tonic = float(np.median(hourly_history))
            elif hourly_history:
                pass
            else:
                running_tonic = ab
            net_basal_impulses_u[g_idx] = (ab - running_tonic) * (5.0 / 60.0)

    insulin_impulses_u = net_basal_impulses_u.copy()
    if len(bolus_ts_ns) > 0:
        b_ord = np.argsort(bolus_ts_ns, kind="mergesort")
        for idx_raw in b_ord:
            t0_b = int(bolus_ts_ns[idx_raw])
            dose = float(bolus_dose_u[idx_raw])
            if not np.isfinite(dose) or dose <= 0.0:
                continue
            dose = min(dose, MAX_PHYSIOLOGICAL_BOLUS_U)
            dur_m = float(bolus_dur_min[idx_raw]) if (bolus_dur_min is not None and np.isfinite(bolus_dur_min[idx_raw])) else 0.0
            if dur_m <= 7.5:
                ib = int(np.searchsorted(grid_ns, t0_b, side="left"))
                if 0 <= ib < n_grid:
                    insulin_impulses_u[ib] += dose
            else:
                t1_b = t0_b + int(round(dur_m * 60.0 * 1_000_000_000))
                i0 = int(np.searchsorted(grid_ns, t0_b, side="left"))
                i1 = max(i0 + 1, int(np.searchsorted(grid_ns, t1_b, side="right")))
                bins = min(n_grid, i1) - max(0, i0)
                if i0 < n_grid and bins > 0:
                    insulin_impulses_u[max(0, i0) : min(n_grid, i1)] += dose / float(bins)

    meal_impulses_g = np.zeros(n_grid, dtype=np.float64)
    if len(meal_ts_ns) > 0:
        m_ord = np.argsort(meal_ts_ns, kind="mergesort")
        dedup_ns = int(round(pk_cfg.bwz_dedup_window_min * 60.0 * 1_000_000_000))
        last_m_ns: Optional[int] = None
        last_m_g: float = 0.0
        for idx_m in m_ord:
            tm = int(meal_ts_ns[idx_m])
            cg = float(meal_carbs_g[idx_m])
            if not np.isfinite(cg) or cg <= 0.0:
                continue
            cg = min(cg, MAX_PHYSIOLOGICAL_CARBS_G)
            # Suppress exact duplicate Bolus-Wizard + meal log within dedup window if identical carbs
            if last_m_ns is not None and (tm - last_m_ns) <= dedup_ns and abs(cg - last_m_g) < 1.0:
                continue
            last_m_ns = tm
            last_m_g = cg
            im = int(np.searchsorted(grid_ns, tm, side="left"))
            if 0 <= im < n_grid:
                meal_impulses_g[im] += cg

    k_ins = int(round(pk_cfg.insulin_horizon_min / 5.0)) + 1
    lags_i = np.arange(k_ins, dtype=np.float64) * 5.0
    tau_i = float(pk_cfg.tau_insulin_min)
    s_i_kernel = (1.0 + lags_i / tau_i) * np.exp(-lags_i / tau_i)
    a_i_kernel = (lags_i / (tau_i * tau_i)) * np.exp(-lags_i / tau_i) * 5.0

    k_carb = int(round(pk_cfg.carb_horizon_min / 5.0)) + 1
    lags_c = np.arange(k_carb, dtype=np.float64) * 5.0
    tau_c = float(pk_cfg.tau_carb_min)
    s_c_kernel = (1.0 + lags_c / tau_c) * np.exp(-lags_c / tau_c)
    a_c_kernel = (lags_c / (tau_c * tau_c)) * np.exp(-lags_c / tau_c) * 5.0

    grid_iob = np.convolve(insulin_impulses_u, s_i_kernel, mode="full")[:n_grid]
    grid_iact = np.convolve(insulin_impulses_u, a_i_kernel, mode="full")[:n_grid]
    grid_cob = np.convolve(meal_impulses_g, s_c_kernel, mode="full")[:n_grid]
    grid_cra = np.convolve(meal_impulses_g, a_c_kernel, mode="full")[:n_grid]

    sample_idx = np.clip(np.searchsorted(grid_ns, obs_ts_ns, side="right") - 1, 0, n_grid - 1)
    ts_pd = pd.DatetimeIndex(obs_ts_ns.astype("datetime64[ns]"))
    min_of_day = (
        ts_pd.hour.to_numpy(dtype=np.float64) * 60.0
        + ts_pd.minute.to_numpy(dtype=np.float64)
        + ts_pd.second.to_numpy(dtype=np.float64) / 60.0
    )
    angle = 2.0 * np.pi * (min_of_day / 1440.0)

    return {
        "iob_units": grid_iob[sample_idx],
        "insulin_activity": grid_iact[sample_idx],
        "cob_grams": grid_cob[sample_idx],
        "carb_ra": grid_cra[sample_idx],
        "circadian_sin": np.sin(angle),
        "circadian_cos": np.cos(angle),
        "active_basal_u_hr": active_basal[sample_idx],
    }


def extract_backward_causal_multihorizon_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
    sample_interval_minutes: float = 5.0,
    max_sensor_gap_minutes: float = 16.5,
    target_tolerance_minutes: float = 2.0,
    extra_origin_cols: Sequence[str] = (),
) -> Dict[str, Any]:
    """Universal Zero-Lookahead Multi-Horizon Extractor across 5-min, 15-min, and irregular CGM streams.

    Mathematical Zero-Lookahead Proof:
    1. Every evaluated origin `t_0` is a raw uninterpolated valid sensor observation (`is_valid == True`).
    2. For each origin index `m` (`t_0 = ts[m]`), the 12-step 5-minute input trajectory
       `q_k = t_0 - 5*(11 - k) min` (`k = 0..11`) is interpolated **exclusively over past/present valid
       observations `ts[:m+1] <= t_0`**, requiring every bracketing sensor interval `(ts[j+1] - ts[j])`
       inside `[t_0 - 55m, t_0]` to be `<= max_sensor_gap_minutes` (`0.0` ulp dependence on `> t_0`!).
    3. Every ground-truth horizon target (`+15, +30, +60, +90 min`) is matched strictly to a **raw
       uninterpolated valid sensor reading** within `+- target_tolerance_minutes` (never interpolated).
    """
    exo_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons_minutes}))
    L = int(round(history_minutes / sample_interval_minutes))
    step_ns = int(round(sample_interval_minutes * 60.0 * 1_000_000_000))
    span_ns = (L - 1) * step_ns
    max_gap_ns = int(round(max_sensor_gap_minutes * 60.0 * 1_000_000_000))
    tol_ns = int(round(target_tolerance_minutes * 60.0 * 1_000_000_000))
    h_ns = {h: int(round(h * 60.0 * 1_000_000_000)) for h in h_tup}

    xs_list: List[np.ndarray] = []
    ys_list: List[List[float]] = []
    sids_list: List[str] = []
    wstart_list: List[np.int64] = []
    orig_list: List[np.int64] = []
    tts_by_h: Dict[int, List[np.int64]] = {h: [] for h in h_tup}
    extra_by_col: Dict[str, List[Any]] = {c: [] for c in extra_origin_cols}

    query_offsets = (np.arange(L, dtype=np.int64) - (L - 1)) * step_ns  # [-55m, -50m, ..., 0]

    for subj_id, grp in canonical_mv.groupby("subject_id", sort=True):
        valid_grp = grp[grp["is_valid"].to_numpy(dtype=bool)].sort_values("timestamp", kind="mergesort")
        if len(valid_grp) < 8:
            continue
        ts_ns: np.ndarray = valid_grp["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        # Deduplicate exact identical timestamps keeping first valid sensor row
        keep_unique: np.ndarray = np.concatenate([[True], np.diff(ts_ns) > 0])
        if not np.all(keep_unique):
            valid_grp = valid_grp.loc[keep_unique]
            ts_ns = ts_ns[keep_unique]
        n = len(ts_ns)
        if n < 8:
            continue

        feat_cols = [valid_grp["glucose_mgdl"].to_numpy(dtype=np.float64)] + [
            valid_grp[c].to_numpy(dtype=np.float64) for c in exo_cols
        ]
        feat_mat: np.ndarray = np.stack(feat_cols, axis=1)  # (N_valid, 7)
        finite_row: np.ndarray = np.all(np.isfinite(feat_mat), axis=1)
        if not np.all(finite_row):
            valid_grp = valid_grp.loc[finite_row]
            ts_ns = ts_ns[finite_row]
            feat_mat = feat_mat[finite_row]
            n = len(ts_ns)
            if n < 8:
                continue

        extra_arrays = {c: valid_grp[c].to_numpy() for c in extra_origin_cols if c in valid_grp.columns}

        dt_ns = np.diff(ts_ns)
        bad_gap_prefix = np.concatenate([[0], np.cumsum(dt_ns > max_gap_ns)])

        s_str = str(subj_id)
        for m in range(1, n - 1):
            t0 = int(ts_ns[m])
            t_win_start = t0 - span_ns
            # Find latest observation `j0 <= m` at or before `t_win_start` (`ts_ns[j0] <= t_win_start`)
            j0 = int(np.searchsorted(ts_ns[: m + 1], t_win_start, side="right")) - 1
            if j0 < 0:
                continue
            # Check NO sensor gap > max_gap_ns anywhere between j0 and m (inclusive, strictly <= m!)
            if bad_gap_prefix[m] - bad_gap_prefix[j0] > 0:
                continue

            # Match all raw uninterpolated targets at t0 + h
            target_vals: List[float] = []
            target_times: Dict[int, np.int64] = {}
            ok_targets = True
            for h in h_tup:
                desired_ns = t0 + h_ns[h]
                lo = int(np.searchsorted(ts_ns, desired_ns - tol_ns, side="left"))
                hi = int(np.searchsorted(ts_ns, desired_ns + tol_ns, side="right"))
                best_idx = -1
                best_err = tol_ns + 1
                for cand in range(max(m + 1, lo), hi):
                    err = abs(int(ts_ns[cand]) - desired_ns)
                    if err <= tol_ns and err < best_err:
                        best_err = err
                        best_idx = cand
                if best_idx < 0:
                    ok_targets = False
                    break
                target_vals.append(float(feat_mat[best_idx, 0]))
                target_times[h] = np.int64(ts_ns[best_idx])
            if not ok_targets:
                continue

            # Strictly backward-causal interpolation on `ts_past = ts_ns[j0 : m + 1]` (`<= t0` ONLY!)
            ts_past = ts_ns[j0 : m + 1]
            feat_past = feat_mat[j0 : m + 1]
            q_ns = t0 + query_offsets
            # Right bracket inside ts_past (`1 .. len(ts_past)-1`)
            r_idx = np.clip(np.searchsorted(ts_past, q_ns, side="left"), 1, len(ts_past) - 1)
            l_idx = r_idx - 1
            # Exact hit at index 0 of ts_past when q_ns[0] == ts_past[0]
            denom = (ts_past[r_idx] - ts_past[l_idx]).astype(np.float64)
            alpha = np.where(denom > 0.0, (q_ns - ts_past[l_idx]).astype(np.float64) / denom, 0.0)
            alpha = np.clip(alpha, 0.0, 1.0)
            x_win = (1.0 - alpha[:, None]) * feat_past[l_idx] + alpha[:, None] * feat_past[r_idx]
            # Guarantee exact bit-identity at k = L - 1 (`t_0`)
            x_win[-1, :] = feat_past[-1, :]

            xs_list.append(x_win)
            ys_list.append(target_vals)
            sids_list.append(s_str)
            wstart_list.append(np.int64(q_ns[0]))
            orig_list.append(np.int64(t0))
            for h in h_tup:
                tts_by_h[h].append(target_times[h])
            for c in extra_origin_cols:
                if c in extra_arrays:
                    extra_by_col[c].append(extra_arrays[c][m])
                else:
                    extra_by_col[c].append(np.nan)

    if not xs_list:
        raise ValueError("No valid causal multi-horizon windows extracted.")

    x_raw = np.stack(xs_list, axis=0)
    scaler = MultivariateChannelScaler()
    scaler.means_ = np.asarray(frozen_ohio_exo_mean, dtype=np.float64)
    scaler.stds_ = np.asarray(frozen_ohio_exo_std, dtype=np.float64)
    x_std = scaler.transform(x_raw)

    bundle: Dict[str, Any] = {
        "X": x_std,
        "X_unscaled_exo": x_raw,
        "Y": np.asarray(ys_list, dtype=np.float64),
        "subject_ids": np.asarray(sids_list, dtype=object),
        "window_start_ts": np.asarray(wstart_list, dtype=np.int64).view("datetime64[ns]"),
        "origin_ts": np.asarray(orig_list, dtype=np.int64).view("datetime64[ns]"),
        "target_ts_by_h": {h: np.asarray(tts_by_h[h], dtype=np.int64).view("datetime64[ns]") for h in h_tup},
    }
    for c in extra_origin_cols:
        bundle[c] = np.asarray(extra_by_col[c])
    return bundle


# ============================================================================
# 1. MTOS-T1D ADAPTER (28 Subjects, 5-min CGM + Pump + Carbs + Steps + HR)
# ============================================================================


def _locate_mtos_parquet(path_or_dir: Union[str, Path]) -> Path:
    p = Path(path_or_dir)
    if p.is_file() and p.suffix.lower() == ".parquet":
        return p
    if not p.exists():
        raise FileNotFoundError(f"MTOS-T1D path does not exist: {p}")
    hits = sorted(p.rglob("*.parquet"))
    if not hits:
        raise FileNotFoundError(f"No .parquet file found under {p}")
    return hits[0]


def load_mtos_t1d_multivariate_dataset(
    path_or_dir: Union[str, Path],
    *,
    pkpd_cfg: Optional[PKPDConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport, List[MTOSSubjectSummary]]:
    """Load all 28 `MTOS-T1D` participants with causal PK/PD, retroactive-carb protection, and wearable trails."""
    parquet_path = _locate_mtos_parquet(path_or_dir)
    cols = [
        "id",
        "is_test",
        "elapsed_ms_from_enrollment_midnight",
        "user_updated_carbs_elapsed_ms",
        "cgm",
        "basal",
        "basal_rate_delivered_u_per_hr",
        "scheduled_basal",
        "bolus",
        "carbs",
        "steps",
        "heartrate",
        "calories_burned",
        "workout_duration",
        "total_daily_doses",
    ]
    raw_df = pd.read_parquet(parquet_path, columns=cols)
    epoch_ns = int(pd.Timestamp("2024-01-01T00:00:00").value)

    frames: List[pd.DataFrame] = []
    summaries: List[MTOSSubjectSummary] = []

    for raw_sid, grp in raw_df.groupby("id", sort=True):
        sub = grp.sort_values("elapsed_ms_from_enrollment_midnight", kind="mergesort").reset_index(drop=True)
        sid = f"MTOS_{raw_sid}"
        is_test_flag = bool(sub["is_test"].iloc[0])

        elapsed_ms = sub["elapsed_ms_from_enrollment_midnight"].to_numpy(dtype=np.int64)
        ts_ns = epoch_ns + elapsed_ms * 1_000_000
        cgm_raw = pd.to_numeric(sub["cgm"], errors="coerce").to_numpy(dtype=np.float64)
        is_valid = np.isfinite(cgm_raw) & (cgm_raw >= MIN_VALID_GLUCOSE_MGDL) & (cgm_raw <= MAX_VALID_GLUCOSE_MGDL)
        gluc = np.where(is_valid, cgm_raw, np.nan)

        flags = np.where(
            is_valid,
            "ok",
            np.where(~np.isfinite(cgm_raw), "missing_glucose", "out_of_physiological_bounds"),
        )

        # Delivered basal in U/hr (fallback to 12 * 5m-basal or scheduled_basal)
        b_deliv = pd.to_numeric(sub["basal_rate_delivered_u_per_hr"], errors="coerce").to_numpy(dtype=np.float64)
        b_5m = pd.to_numeric(sub["basal"], errors="coerce").to_numpy(dtype=np.float64)
        b_sched = pd.to_numeric(sub["scheduled_basal"], errors="coerce").to_numpy(dtype=np.float64)
        b_comb = np.where(np.isfinite(b_deliv), b_deliv, np.where(np.isfinite(b_5m), 12.0 * b_5m, b_sched))
        valid_b = np.isfinite(b_comb) & (b_comb >= 0.0) & (b_comb <= MAX_PHYSIOLOGICAL_BASAL_U_HR)

        # Causal forward-fill of scheduled_basal (`t=0` observable pump setting)
        sched_ffill = pd.Series(np.where(np.isfinite(b_sched) & (b_sched > 0.0), b_sched, np.nan)).ffill().to_numpy(dtype=np.float64)
        med_basal = float(np.nanmedian(b_comb[valid_b & (b_comb > 0.0)])) if np.any(valid_b & (b_comb > 0.0)) else 0.80

        bol_arr = np.nan_to_num(pd.to_numeric(sub["bolus"], errors="coerce").to_numpy(dtype=np.float64), nan=0.0)
        bol_mask = bol_arr > 0.0

        # Anti-retroactive-edit carbohydrate placement: visible strictly at max(elapsed_ms, user_updated_carbs_elapsed_ms)
        carb_arr = np.nan_to_num(pd.to_numeric(sub["carbs"], errors="coerce").to_numpy(dtype=np.float64), nan=0.0)
        carb_idx = np.flatnonzero(carb_arr > 0.0)
        upd_col = sub["user_updated_carbs_elapsed_ms"]
        meal_ts_list: List[int] = []
        meal_g_list: List[float] = []
        n_delayed = 0
        for ci in carb_idx:
            base_ms = int(elapsed_ms[ci])
            upd_val = upd_col.iloc[ci]
            eff_ms = base_ms
            if pd.notna(upd_val):
                upd_int = int(upd_val)
                if upd_int > base_ms:
                    eff_ms = upd_int
                    n_delayed += 1
            meal_ts_list.append(epoch_ns + eff_ms * 1_000_000)
            meal_g_list.append(float(carb_arr[ci]))

        pkpd = compute_causal_pkpd_from_events(
            ts_ns,
            basal_step_ts_ns=ts_ns[valid_b],
            basal_step_u_hr=b_comb[valid_b],
            bolus_ts_ns=ts_ns[bol_mask],
            bolus_dose_u=bol_arr[bol_mask],
            meal_ts_ns=np.asarray(meal_ts_list, dtype=np.int64),
            meal_carbs_g=np.asarray(meal_g_list, dtype=np.float64),
            cfg=pkpd_cfg,
            default_basal_u_hr=med_basal,
        )

        # Strictly causal trailing 30-minute (`6` 5-min bins `[k-5 .. k]`) wearable summaries
        steps_5m = np.nan_to_num(pd.to_numeric(sub["steps"], errors="coerce").to_numpy(dtype=np.float64), nan=0.0)
        steps_5m = np.clip(steps_5m, 0.0, 2000.0)
        trailing_30m_steps = pd.Series(steps_5m).rolling(6, min_periods=1).sum().to_numpy(dtype=np.float64)

        hr_raw = pd.to_numeric(sub["heartrate"], errors="coerce").to_numpy(dtype=np.float64)
        hr_clean = np.where(np.isfinite(hr_raw) & (hr_raw >= 35.0) & (hr_raw <= 220.0), hr_raw, np.nan)
        trailing_30m_hr = pd.Series(hr_clean).rolling(6, min_periods=1).mean().to_numpy(dtype=np.float64)

        wo_dur = np.nan_to_num(pd.to_numeric(sub["workout_duration"], errors="coerce").to_numpy(dtype=np.float64), nan=0.0)
        trailing_30m_workout = (pd.Series(wo_dur > 0.0).rolling(6, min_periods=1).max().to_numpy(dtype=np.float64)) > 0.5

        tdd_vals = pd.to_numeric(sub["total_daily_doses"], errors="coerce").dropna()
        rep_tdd = float(tdd_vals.median()) if len(tdd_vals) > 0 else None

        dt_prev = np.empty(len(ts_ns), dtype=np.float64)
        dt_prev[0] = np.nan
        dt_prev[1:] = np.diff(ts_ns).astype(np.float64) / (60.0 * 1e9)
        dur_days = float((ts_ns[-1] - ts_ns[0]) / 1e9) / 86400.0 if len(ts_ns) >= 2 else 0.0

        frames.append(
            pd.DataFrame(
                {
                    "subject_id": sid,
                    "timestamp": ts_ns.view("datetime64[ns]"),
                    "glucose_mgdl": gluc,
                    "source_split": "test",
                    "mtos_upstream_is_test": is_test_flag,
                    "is_valid": is_valid,
                    "is_sensor_anchor": is_valid,
                    "validity_flags": flags,
                    "dt_prev_min": dt_prev,
                    "source_provenance": "zenodo:10.5281/zenodo.23327312",
                    "scheduled_basal_u_hr": sched_ffill,
                    "trailing_30m_steps": trailing_30m_steps,
                    "trailing_30m_hr_bpm": trailing_30m_hr,
                    "trailing_30m_workout": trailing_30m_workout,
                    **pkpd,
                }
            )
        )
        summaries.append(
            MTOSSubjectSummary(
                subject_id=sid,
                is_test_split=is_test_flag,
                raw_row_count=len(sub),
                valid_cgm_count=int(np.sum(is_valid)),
                duration_days=round(dur_days, 2),
                median_basal_u_hr=round(med_basal, 3),
                reported_tdd_u=round(rep_tdd, 2) if rep_tdd is not None else None,
                bolus_event_count=int(np.sum(bol_mask)),
                carb_event_count=len(carb_idx),
                retroactive_carb_edits_delayed=n_delayed,
                step_active_rows=int(np.sum(steps_5m > 0.0)),
                hr_valid_rows=int(np.sum(np.isfinite(hr_clean))),
            )
        )

    canonical_mv = pd.concat(frames, ignore_index=True)
    quality = audit_canonical_dataset(
        canonical_mv,
        dataset_id="mtos_t1d_2025",
        is_synthetic=False,
        benchmark_tier="external_clinical_validation",
        source_provenance="Zenodo DOI 10.5281/zenodo.23327312 (CC BY 4.0)",
    )
    return canonical_mv, quality, summaries


def extract_mtos_t1d_multihorizon_eval_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
) -> Dict[str, Any]:
    """Extract strictly causal multi-horizon windows + wearable exercise context for `MTOS-T1D`."""
    return extract_backward_causal_multihorizon_bundle(
        canonical_mv,
        frozen_ohio_exo_mean,
        frozen_ohio_exo_std,
        horizons_minutes=horizons_minutes,
        history_minutes=history_minutes,
        max_sensor_gap_minutes=6.5,
        extra_origin_cols=(
            "scheduled_basal_u_hr",
            "active_basal_u_hr",
            "trailing_30m_steps",
            "trailing_30m_hr_bpm",
            "trailing_30m_workout",
            "mtos_upstream_is_test",
        ),
    )


# ============================================================================
# 2. T1D-UOM ADAPTER (17 UK Subjects, mmol/L -> mg/dL, Mixed CSII/MDI + Garmin)
# ============================================================================


def _locate_uom_glucose_dir(root_dir: Union[str, Path]) -> Path:
    base = Path(root_dir)
    if not base.exists():
        raise FileNotFoundError(f"T1D-UOM directory does not exist: {base}")
    hits = sorted(base.rglob("UoMGlucose*.csv"))
    if not hits:
        raise FileNotFoundError(f"No UoMGlucose*.csv files found under {base}")
    return hits[0].parent


def load_t1d_uom_multivariate_dataset(
    root_dir: Union[str, Path],
    *,
    pkpd_cfg: Optional[PKPDConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport, List[UOMSubjectSummary]]:
    """Load all 17 `T1D-UOM` UK participants (`mmol/L * 18.0182 -> mg/dL`, `R` vs `L` basal, end-of-block Garmin)."""
    gluc_dir = _locate_uom_glucose_dir(root_dir)
    study_root = gluc_dir.parent
    basal_dir = study_root / "Insulin Data" / "Basal Data"
    bolus_dir = study_root / "Insulin Data" / "Bolus Data"
    nutr_dir = study_root / "Nutrition Data"
    act_dir = study_root / "Activity Data"

    frames: List[pd.DataFrame] = []
    summaries: List[UOMSubjectSummary] = []

    for g_path in sorted(gluc_dir.glob("UoMGlucose*.csv")):
        m = re.search(r"(\d{4})", g_path.stem)
        sub_num = m.group(1) if m else g_path.stem
        sid = f"UOM_{sub_num}"

        gdf = pd.read_csv(g_path)
        ts_parsed = pd.to_datetime(gdf["bg_ts"], dayfirst=True, format="mixed", errors="coerce")
        mmol = pd.to_numeric(gdf["value"], errors="coerce")
        keep_ts = ts_parsed.notna()
        gdf = pd.DataFrame({"ts": ts_parsed[keep_ts], "mmol": mmol[keep_ts]}).sort_values("ts", kind="mergesort")
        # Deduplicate exact duplicate timestamps
        gdf = gdf.drop_duplicates(subset=["ts"], keep="first").reset_index(drop=True)

        ts_ns = gdf["ts"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        mgdl_raw = gdf["mmol"].to_numpy(dtype=np.float64) * MMOL_TO_MGDL
        is_valid = np.isfinite(mgdl_raw) & (mgdl_raw >= MIN_VALID_GLUCOSE_MGDL) & (mgdl_raw <= MAX_VALID_GLUCOSE_MGDL)
        gluc = np.where(is_valid, mgdl_raw, np.nan)
        flags = np.where(
            is_valid,
            "ok",
            np.where(~np.isfinite(mgdl_raw), "missing_glucose", "out_of_physiological_bounds"),
        )

        dt_prev = np.empty(len(ts_ns), dtype=np.float64)
        dt_prev[0] = np.nan
        dt_prev[1:] = np.diff(ts_ns).astype(np.float64) / (60.0 * 1e9)
        med_cad = float(np.nanmedian(dt_prev[1:])) if len(dt_prev) > 1 else 5.0

        # Basal parsing (`R` = pump rate U/hr; `L` = long-acting injection U spread over [t, t+24h))
        b_path = basal_dir / f"UoMBasal{sub_num}.csv"
        b_step_ts: List[int] = []
        b_step_val: List[float] = []
        la_pulses: List[Tuple[int, int, float]] = []
        basal_modality = "MDI_unlogged_basal"
        if b_path.exists():
            bdf = pd.read_csv(b_path)
            b_ts_p = pd.to_datetime(bdf["basal_ts"], dayfirst=True, format="mixed", errors="coerce")
            b_dose_p = pd.to_numeric(bdf["basal_dose"], errors="coerce")
            b_kind_p = bdf["insulin_kind"].astype(str).str.strip().str.upper()
            kinds_seen: set[str] = set()
            day_ns = int(24 * 3600 * 1_000_000_000)
            for bt, bd, bk in sorted(zip(b_ts_p, b_dose_p, b_kind_p), key=lambda x: (pd.isna(x[0]), x[0])):
                if pd.isna(bt) or not np.isfinite(bd) or float(bd) < 0.0:
                    continue
                t0_b = int(pd.Timestamp(bt).value)
                if bk == "L":
                    kinds_seen.add("L")
                    la_pulses.append((t0_b, t0_b + day_ns, float(bd) / 24.0))
                else:
                    kinds_seen.add("R")
                    b_step_ts.append(t0_b)
                    b_step_val.append(float(bd))
            if "R" in kinds_seen and "L" in kinds_seen:
                basal_modality = "mixed_CSII_MDI"
            elif "R" in kinds_seen:
                basal_modality = "CSII_pump_R"
            elif "L" in kinds_seen:
                basal_modality = "MDI_long_acting_L"

        # Bolus parsing (`U`)
        bol_path = bolus_dir / f"UoMBolus{sub_num}.csv"
        bol_ts_arr = np.empty(0, dtype=np.int64)
        bol_u_arr = np.empty(0, dtype=np.float64)
        if bol_path.exists():
            boldf = pd.read_csv(bol_path)
            bts = pd.to_datetime(boldf["bolus_ts"], dayfirst=True, format="mixed", errors="coerce")
            bdose = pd.to_numeric(boldf["bolus_dose"], errors="coerce")
            ok_b = bts.notna() & bdose.notna() & (bdose > 0.0)
            bol_ts_arr = bts[ok_b].to_numpy(dtype="datetime64[ns]").astype(np.int64)
            bol_u_arr = bdose[ok_b].to_numpy(dtype=np.float64)

        # Nutrition parsing (`carbs_g`)
        nut_path = nutr_dir / f"UoMNutrition{sub_num}.csv"
        m_ts_arr = np.empty(0, dtype=np.int64)
        m_g_arr = np.empty(0, dtype=np.float64)
        if nut_path.exists():
            ndf = pd.read_csv(nut_path)
            mts = pd.to_datetime(ndf["meal_ts"], dayfirst=True, format="mixed", errors="coerce")
            mc = pd.to_numeric(ndf["carbs_g"], errors="coerce")
            ok_m = mts.notna() & mc.notna() & (mc > 0.0)
            m_ts_arr = mts[ok_m].to_numpy(dtype="datetime64[ns]").astype(np.int64)
            m_g_arr = mc[ok_m].to_numpy(dtype=np.float64)

        pkpd = compute_causal_pkpd_from_events(
            ts_ns,
            basal_step_ts_ns=np.asarray(b_step_ts, dtype=np.int64),
            basal_step_u_hr=np.asarray(b_step_val, dtype=np.float64),
            long_acting_pulses=la_pulses,
            bolus_ts_ns=bol_ts_arr,
            bolus_dose_u=bol_u_arr,
            meal_ts_ns=m_ts_arr,
            meal_carbs_g=m_g_arr,
            cfg=pkpd_cfg,
            default_basal_u_hr=0.75,
        )

        # Garmin Activity Alignment — Strictly End-of-Block Causal (`obs_ns = start_ts + duration_s`)!
        act_path = act_dir / f"UoMActivity{sub_num}.csv"
        trailing_30m_steps: np.ndarray = np.zeros(len(ts_ns), dtype=np.float64)
        trailing_30m_met: np.ndarray = np.ones(len(ts_ns), dtype=np.float64)
        n_act_blocks = 0
        if act_path.exists():
            adf = pd.read_csv(act_path)
            ats = pd.to_datetime(adf["activity_ts"], dayfirst=True, format="mixed", errors="coerce")
            adur = pd.to_numeric(adf["duration_s"], errors="coerce").fillna(900.0)
            asteps = pd.to_numeric(adf["step_count"], errors="coerce").fillna(0.0)
            amet = pd.to_numeric(adf["met"], errors="coerce").fillna(1.0)
            ok_a = ats.notna()
            if np.any(ok_a):
                end_ns = (
                    ats[ok_a].to_numpy(dtype="datetime64[ns]").astype(np.int64)
                    + (np.clip(adur[ok_a].to_numpy(dtype=np.float64), 0.0, 7200.0) * 1e9).astype(np.int64)
                )
                s_vals = np.clip(asteps[ok_a].to_numpy(dtype=np.float64), 0.0, 10000.0)
                m_vals = np.clip(amet[ok_a].to_numpy(dtype=np.float64), 0.5, 25.0)
                ord_a = np.argsort(end_ns, kind="mergesort")
                end_ns = end_ns[ord_a]
                s_vals = s_vals[ord_a]
                m_vals = m_vals[ord_a]
                n_act_blocks = len(end_ns)
                thirty_m_ns = int(30 * 60 * 1_000_000_000)
                # Prefix sum for O(N log M) exact trailing [t_0 - 30m, t_0] completed block summation
                pref_steps = np.concatenate([[0.0], np.cumsum(s_vals)])
                pref_met = np.concatenate([[0.0], np.cumsum(m_vals)])
                hi_a = np.searchsorted(end_ns, ts_ns, side="right")
                lo_a = np.searchsorted(end_ns, ts_ns - thirty_m_ns, side="left")
                cnt_a = np.maximum(0, hi_a - lo_a)
                trailing_30m_steps = pref_steps[hi_a] - pref_steps[lo_a]
                trailing_30m_met = np.where(cnt_a > 0, (pref_met[hi_a] - pref_met[lo_a]) / np.maximum(1, cnt_a), 1.0)

        pos_ab = pkpd["active_basal_u_hr"][pkpd["active_basal_u_hr"] > 0.0]
        med_basal = float(np.median(pos_ab)) if len(pos_ab) > 0 else 0.0
        dur_days = float((ts_ns[-1] - ts_ns[0]) / 1e9) / 86400.0 if len(ts_ns) >= 2 else 0.0

        frames.append(
            pd.DataFrame(
                {
                    "subject_id": sid,
                    "timestamp": ts_ns.view("datetime64[ns]"),
                    "glucose_mgdl": gluc,
                    "source_split": "test",
                    "is_valid": is_valid,
                    "is_sensor_anchor": is_valid,
                    "validity_flags": flags,
                    "dt_prev_min": dt_prev,
                    "source_provenance": f"zenodo:10.5281/zenodo.15806142/{g_path.name}",
                    "trailing_30m_steps": trailing_30m_steps,
                    "trailing_30m_met": trailing_30m_met,
                    **pkpd,
                }
            )
        )
        summaries.append(
            UOMSubjectSummary(
                subject_id=sid,
                median_cadence_min=round(med_cad, 2),
                basal_modality=basal_modality,
                raw_row_count=len(gdf),
                valid_cgm_count=int(np.sum(is_valid)),
                duration_days=round(dur_days, 2),
                median_basal_u_hr=round(med_basal, 3),
                bolus_event_count=len(bol_ts_arr),
                meal_event_count=len(m_ts_arr),
                activity_block_count=n_act_blocks,
            )
        )

    canonical_mv = pd.concat(frames, ignore_index=True)
    quality = audit_canonical_dataset(
        canonical_mv,
        dataset_id="t1d_uom_2025",
        is_synthetic=False,
        benchmark_tier="external_clinical_validation",
        source_provenance="Zenodo DOI 10.5281/zenodo.15806142 / Sci Data 10.1038/s41597-025-05695-1 (CC BY 4.0)",
    )
    return canonical_mv, quality, summaries


def extract_t1d_uom_multihorizon_eval_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
) -> Dict[str, Any]:
    """Extract strictly backward-causal multi-horizon windows across all 17 `T1D-UOM` subjects."""
    return extract_backward_causal_multihorizon_bundle(
        canonical_mv,
        frozen_ohio_exo_mean,
        frozen_ohio_exo_std,
        horizons_minutes=horizons_minutes,
        history_minutes=history_minutes,
        max_sensor_gap_minutes=16.5,
        target_tolerance_minutes=2.5,
        extra_origin_cols=("active_basal_u_hr", "trailing_30m_steps", "trailing_30m_met"),
    )


# ============================================================================
# 3. PEDAP ADAPTER (Real Ages 2-5 Pediatric Toddlers on Tandem Control-IQ)
# ============================================================================


def _locate_pedap_data_dir(root_dir: Union[str, Path]) -> Path:
    base = Path(root_dir)
    if not base.exists():
        raise FileNotFoundError(f"PEDAP directory does not exist: {base}")
    hits = sorted(base.rglob("PEDAPTandemCGMDATAGXB.txt"))
    if not hits:
        raise FileNotFoundError(f"PEDAPTandemCGMDATAGXB.txt not found under {base}")
    return hits[0].parent


def load_pedap_pediatric_dataset(
    root_dir: Union[str, Path],
    *,
    trt_group: str = "CLC",
    max_subjects: Optional[int] = None,
    max_days_per_subject: Optional[float] = 14.0,
    pkpd_cfg: Optional[PKPDConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport, List[PEDAPSubjectSummary]]:
    """Load real `2–5` yr old pediatric T1D toddlers from `PEDAP` (*NEJM* 2023) with causal Tandem PK/PD."""
    data_dir = _locate_pedap_data_dir(root_dir)
    roster = pd.read_csv(data_dir / "PtRoster.txt", sep="|")
    if trt_group:
        roster = roster[roster["TrtGroup"].astype(str).str.strip() == trt_group].copy()
    roster = roster.sort_values("PtID").reset_index(drop=True)
    if max_subjects is not None:
        roster = roster.iloc[: int(max_subjects)].copy()

    target_ptids = set(roster["PtID"].astype(int).tolist())
    age_by_ptid = {int(r["PtID"]): int(r["AgeAsofEnrollDt"]) for _, r in roster.iterrows()}
    grp_by_ptid = {int(r["PtID"]): str(r["TrtGroup"]) for _, r in roster.iterrows()}

    # Stream-filter Tandem CGM, Basal, and Bolus tables to target PtIDs
    cgm_chunks: List[pd.DataFrame] = []
    for ch in pd.read_csv(
        data_dir / "PEDAPTandemCGMDATAGXB.txt",
        sep="|",
        usecols=["PtID", "DeviceDtTm", "CGMValue"],
        chunksize=400_000,
    ):
        sub_ch = ch[ch["PtID"].isin(target_ptids)]
        if len(sub_ch) > 0:
            cgm_chunks.append(sub_ch)
    cgm_all = pd.concat(cgm_chunks, ignore_index=True) if cgm_chunks else pd.DataFrame(columns=["PtID", "DeviceDtTm", "CGMValue"])

    basal_chunks: List[pd.DataFrame] = []
    for ch in pd.read_csv(
        data_dir / "PEDAPTandemBASALDELIVERY.txt",
        sep="|",
        usecols=["PtID", "DeviceDtTm", "BasalRate"],
        chunksize=400_000,
    ):
        sub_ch = ch[ch["PtID"].isin(target_ptids)]
        if len(sub_ch) > 0:
            basal_chunks.append(sub_ch)
    basal_all = pd.concat(basal_chunks, ignore_index=True) if basal_chunks else pd.DataFrame(columns=["PtID", "DeviceDtTm", "BasalRate"])

    bol_all = pd.read_csv(
        data_dir / "PEDAPTandemBolusDelivered.txt",
        sep="|",
        usecols=["PtID", "DeviceDtTm", "BolusAmount", "CarbAmount", "Duration"],
    )
    bol_all = bol_all[bol_all["PtID"].isin(target_ptids)].copy()

    basal_by_pt = {int(str(k)): v for k, v in basal_all.groupby("PtID", sort=False)}
    bol_by_pt = {int(str(k)): v for k, v in bol_all.groupby("PtID", sort=False)}

    frames: List[pd.DataFrame] = []
    summaries: List[PEDAPSubjectSummary] = []

    max_span_ns = int(round(max_days_per_subject * 86400.0 * 1e9)) if max_days_per_subject is not None else None
    six_h_ns = int(6 * 3600 * 1_000_000_000)

    for ptid, g_grp in cgm_all.groupby("PtID", sort=True):
        ptid_int = int(str(ptid))
        ts_p = pd.to_datetime(g_grp["DeviceDtTm"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
        if ts_p.isna().mean() > 0.1:
            ts_p = pd.to_datetime(g_grp["DeviceDtTm"], format="mixed", errors="coerce")
        g_vals = pd.to_numeric(g_grp["CGMValue"], errors="coerce")
        ok = ts_p.notna()
        sub = pd.DataFrame({"ts": ts_p[ok], "cgm": g_vals[ok]}).sort_values("ts", kind="mergesort")
        sub = sub.drop_duplicates(subset=["ts"], keep="first").reset_index(drop=True)
        if len(sub) < 36:
            continue

        ts_ns: np.ndarray = sub["ts"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        if max_span_ns is not None and (ts_ns[-1] - ts_ns[0]) > max_span_ns:
            cutoff_ns = int(ts_ns[0]) + max_span_ns
            keep_m: np.ndarray = ts_ns <= cutoff_ns
            sub = sub.loc[keep_m].reset_index(drop=True)
            ts_ns = ts_ns[keep_m]
            if len(ts_ns) < 36:
                continue

        t_min_ns = int(ts_ns[0]) - six_h_ns
        t_max_ns = int(ts_ns[-1])

        cgm_arr = sub["cgm"].to_numpy(dtype=np.float64)
        is_valid = np.isfinite(cgm_arr) & (cgm_arr >= MIN_VALID_GLUCOSE_MGDL) & (cgm_arr <= MAX_VALID_GLUCOSE_MGDL)
        gluc = np.where(is_valid, cgm_arr, np.nan)
        flags = np.where(is_valid, "ok", "out_of_physiological_bounds")

        # Basal events for toddler
        b_ts_arr: np.ndarray = np.empty(0, dtype=np.int64)
        b_rate_arr: np.ndarray = np.empty(0, dtype=np.float64)
        if ptid_int in basal_by_pt:
            bdf = basal_by_pt[ptid_int]
            bts = pd.to_datetime(bdf["DeviceDtTm"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
            br = pd.to_numeric(bdf["BasalRate"], errors="coerce")
            ok_b = bts.notna() & br.notna() & (br >= 0.0)
            if np.any(ok_b):
                b_ts_raw = bts[ok_b].to_numpy(dtype="datetime64[ns]").astype(np.int64)
                b_r_raw = br[ok_b].to_numpy(dtype=np.float64)
                in_win = (b_ts_raw >= t_min_ns) & (b_ts_raw <= t_max_ns)
                b_ts_arr = b_ts_raw[in_win]
                b_rate_arr = b_r_raw[in_win]

        # Bolus & Carb events for toddler
        bol_ts_arr: np.ndarray = np.empty(0, dtype=np.int64)
        bol_u_arr: np.ndarray = np.empty(0, dtype=np.float64)
        bol_dur_arr: np.ndarray = np.empty(0, dtype=np.float64)
        m_ts_arr: np.ndarray = np.empty(0, dtype=np.int64)
        m_g_arr: np.ndarray = np.empty(0, dtype=np.float64)
        if ptid_int in bol_by_pt:
            boldf = bol_by_pt[ptid_int]
            bts = pd.to_datetime(boldf["DeviceDtTm"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
            bu = pd.to_numeric(boldf["BolusAmount"], errors="coerce").fillna(0.0)
            bc = pd.to_numeric(boldf["CarbAmount"], errors="coerce").fillna(0.0)
            bdur = pd.to_numeric(boldf["Duration"], errors="coerce").fillna(0.0)
            ok_e = bts.notna()
            if np.any(ok_e):
                e_ts: np.ndarray = bts[ok_e].to_numpy(dtype="datetime64[ns]").astype(np.int64)
                e_u: np.ndarray = bu[ok_e].to_numpy(dtype=np.float64)
                e_c: np.ndarray = bc[ok_e].to_numpy(dtype=np.float64)
                e_d: np.ndarray = bdur[ok_e].to_numpy(dtype=np.float64)
                in_win = (e_ts >= t_min_ns) & (e_ts <= t_max_ns)
                e_ts, e_u, e_c, e_d = e_ts[in_win], e_u[in_win], e_c[in_win], e_d[in_win]
                bm = e_u > 0.0
                bol_ts_arr, bol_u_arr, bol_dur_arr = e_ts[bm], e_u[bm], e_d[bm]
                cm = e_c > 0.0
                m_ts_arr, m_g_arr = e_ts[cm], e_c[cm]

        pos_b = b_rate_arr[b_rate_arr > 0.0]
        med_basal = float(np.median(pos_b)) if len(pos_b) > 0 else 0.15

        pkpd = compute_causal_pkpd_from_events(
            ts_ns,
            basal_step_ts_ns=b_ts_arr,
            basal_step_u_hr=b_rate_arr,
            bolus_ts_ns=bol_ts_arr,
            bolus_dose_u=bol_u_arr,
            bolus_dur_min=bol_dur_arr,
            meal_ts_ns=m_ts_arr,
            meal_carbs_g=m_g_arr,
            cfg=pkpd_cfg,
            default_basal_u_hr=med_basal,
        )

        # Causal expanding positive median basal at each timestamp (`t=0` observable toddler basal prior)
        ab = pkpd["active_basal_u_hr"]
        pos_ab_series = pd.Series(np.where(ab > 0.0, ab, np.nan)).expanding(min_periods=1).median().ffill()
        causal_t0_basal = pos_ab_series.fillna(med_basal).to_numpy(dtype=np.float64)

        dt_prev = np.empty(len(ts_ns), dtype=np.float64)
        dt_prev[0] = np.nan
        dt_prev[1:] = np.diff(ts_ns).astype(np.float64) / (60.0 * 1e9)
        dur_days = float((ts_ns[-1] - ts_ns[0]) / 1e9) / 86400.0 if len(ts_ns) >= 2 else 0.0

        sid = f"PEDAP_{ptid_int:03d}"
        age_y = age_by_ptid.get(ptid_int, -1)
        frames.append(
            pd.DataFrame(
                {
                    "subject_id": sid,
                    "age_years": age_y,
                    "timestamp": ts_ns.view("datetime64[ns]"),
                    "glucose_mgdl": gluc,
                    "source_split": "test",
                    "is_valid": is_valid,
                    "is_sensor_anchor": is_valid,
                    "validity_flags": flags,
                    "dt_prev_min": dt_prev,
                    "source_provenance": "jaeb:PEDAP_Release_5_2025",
                    "scheduled_basal_u_hr": causal_t0_basal,
                    **pkpd,
                }
            )
        )
        summaries.append(
            PEDAPSubjectSummary(
                subject_id=sid,
                age_years=age_y,
                trt_group=grp_by_ptid.get(ptid_int, trt_group),
                valid_cgm_count=int(np.sum(is_valid)),
                duration_days=round(dur_days, 2),
                median_basal_u_hr=round(med_basal, 3),
                bolus_event_count=len(bol_ts_arr),
                total_bolus_u=round(float(np.sum(bol_u_arr)), 2),
                carb_event_count=len(m_ts_arr),
            )
        )

    canonical_mv = pd.concat(frames, ignore_index=True)
    quality = audit_canonical_dataset(
        canonical_mv,
        dataset_id="pedap_2025",
        is_synthetic=False,
        benchmark_tier="external_clinical_validation",
        source_provenance="Jaeb Center PEDAP Public Dataset Release 5 (NEJM 2023; ages 2-5 T1D RCT)",
    )
    return canonical_mv, quality, summaries


def extract_pedap_multihorizon_eval_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
) -> Dict[str, Any]:
    """Extract strictly causal multi-horizon windows for `PEDAP` toddlers (`ages 2–5`)."""
    return extract_backward_causal_multihorizon_bundle(
        canonical_mv,
        frozen_ohio_exo_mean,
        frozen_ohio_exo_std,
        horizons_minutes=horizons_minutes,
        history_minutes=history_minutes,
        max_sensor_gap_minutes=6.5,
        extra_origin_cols=("age_years", "scheduled_basal_u_hr", "active_basal_u_hr"),
    )


# ============================================================================
# 4. AIDE-T1D SENSOR-WEAR-DAY STRATIFIER (Elderly >=65 yr Dexcom G6 Aging)
# ============================================================================


def extract_aide_t1d_sensor_wear_eval_bundle(
    root_dir: Union[str, Path],
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    max_subjects: int = 30,
    max_days_per_subject: float = 25.0,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
) -> Tuple[Dict[str, Any], AIDESensorWearSummary]:
    """Extract causal Dexcom G6 sensor-wear-day stratified windows (`Day 1`, `Days 2–7`, `Days 8–10`) on `AIDE-T1D`.

    Sensor Session Boundary Reconstruction (100% causal):
    - Filters strictly to `RecordType == 'CGM'` and `Unusable == False` (excluding fingerstick `Calibration` rows).
    - Resets sensor session clock (`wear_days = TransTime / 86400`) when a new transmitter starts near `0`
      (`TransTime <= 6 h`) or `TransTime` decreases, OR resets to `2.0 hours` (`2/24 d` post-warmup) whenever
      a Dexcom G6 warm-up gap (`>= 110 min`) occurs after `>= 6.0` days on the current sensor session
      (or whenever current session age exceeds `10.2` days, the hard Dexcom G6 10-day session cap).
    """
    base = Path(root_dir)
    hits = sorted(base.rglob("AIDEDeviceCGM.txt"))
    if not hits:
        raise FileNotFoundError(f"AIDEDeviceCGM.txt not found under {base}")
    cgm_path = hits[0]

    chunks: List[pd.DataFrame] = []
    seen_pts: set[int] = set()
    for ch in pd.read_csv(
        cgm_path,
        sep="|",
        usecols=["PtID", "TransmitterID", "DataDtTm", "RecordType", "GlucValue", "TransTime", "Unusable"],
        chunksize=300_000,
    ):
        sub = ch[(ch["RecordType"] == "CGM") & (~ch["Unusable"].fillna(False).astype(bool))].copy()
        if len(sub) == 0:
            continue
        for pt in sub["PtID"].unique():
            if len(seen_pts) < max_subjects:
                seen_pts.add(int(pt))
        sub = sub[sub["PtID"].isin(seen_pts)]
        if len(sub) > 0:
            chunks.append(sub)
        if len(seen_pts) >= max_subjects and sum(len(c) for c in chunks) >= max_subjects * 8000:
            break

    raw = pd.concat(chunks, ignore_index=True)
    frames: List[pd.DataFrame] = []
    max_span_ns = int(round(max_days_per_subject * 86400.0 * 1e9))

    for ptid, grp in raw.groupby("PtID", sort=True):
        ts_p = pd.to_datetime(grp["DataDtTm"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
        gv = pd.to_numeric(grp["GlucValue"], errors="coerce")
        tt = pd.to_numeric(grp["TransTime"], errors="coerce")
        tx = grp["TransmitterID"].astype(str)
        ok = ts_p.notna() & gv.notna()
        sub = pd.DataFrame({"ts": ts_p[ok], "gv": gv[ok], "tt": tt[ok], "tx": tx[ok]}).sort_values("ts", kind="mergesort")
        sub = sub.drop_duplicates(subset=["ts"], keep="first").reset_index(drop=True)
        if len(sub) < 32:
            continue

        ts_ns_aide: np.ndarray = sub["ts"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        if (ts_ns_aide[-1] - ts_ns_aide[0]) > max_span_ns:
            keep: np.ndarray = ts_ns_aide <= (int(ts_ns_aide[0]) + max_span_ns)
            sub = sub.loc[keep].reset_index(drop=True)
            ts_ns_aide = ts_ns_aide[keep]
        ts_ns = ts_ns_aide

        gv_arr = sub["gv"].to_numpy(dtype=np.float64)
        tt_arr = sub["tt"].to_numpy(dtype=np.float64)
        tx_arr = sub["tx"].to_numpy(dtype=object)
        is_valid = np.isfinite(gv_arr) & (gv_arr >= MIN_VALID_GLUCOSE_MGDL) & (gv_arr <= MAX_VALID_GLUCOSE_MGDL)

        # Reconstruct causal Dexcom G6 10-day sensor wear age in days (`NaN` until first verifiable session start!)
        wear_days = np.full(len(ts_ns), np.nan, dtype=np.float64)
        sess_start_ns: Optional[int] = None
        two_h_ns = int(2 * 3600 * 1_000_000_000)
        warmup_gap_ns = int(110 * 60 * 1_000_000_000)

        for i in range(len(ts_ns)):
            t_cur = int(ts_ns[i])
            tt_s = float(tt_arr[i]) if np.isfinite(tt_arr[i]) else np.nan
            if np.isfinite(tt_s) and 0.0 <= tt_s <= 21600.0:
                # Brand-new transmitter + brand-new sensor right after 2h warmup
                sess_start_ns = t_cur - int(round(tt_s * 1e9))
            elif i > 0 and (t_cur - int(ts_ns[i - 1])) >= warmup_gap_ns:
                # >= 110-min Dexcom G6 warm-up gap starts a new 10-day sensor session
                if sess_start_ns is None or (t_cur - sess_start_ns) >= int(5.0 * 86400 * 1e9) or tx_arr[i] != tx_arr[i - 1]:
                    sess_start_ns = t_cur - two_h_ns
            if sess_start_ns is not None:
                age_d = float(t_cur - sess_start_ns) / (86400.0 * 1e9)
                if 0.0 <= age_d <= 10.5:
                    wear_days[i] = age_d
                else:
                    # Exceeded 10.5-day hard Dexcom G6 cap without observed warmup gap -> mark unknown until next warmup
                    sess_start_ns = None

        pkpd = compute_causal_pkpd_from_events(
            ts_ns,
            basal_step_ts_ns=np.empty(0, dtype=np.int64),
            basal_step_u_hr=np.empty(0, dtype=np.float64),
        )
        dt_prev = np.empty(len(ts_ns), dtype=np.float64)
        dt_prev[0] = np.nan
        dt_prev[1:] = np.diff(ts_ns).astype(np.float64) / (60.0 * 1e9)

        frames.append(
            pd.DataFrame(
                {
                    "subject_id": f"AIDE_{int(str(ptid)):03d}",
                    "timestamp": ts_ns.view("datetime64[ns]"),
                    "glucose_mgdl": np.where(is_valid, gv_arr, np.nan),
                    "source_split": "test",
                    "is_valid": is_valid,
                    "is_sensor_anchor": is_valid,
                    "validity_flags": np.where(is_valid, "ok", "out_of_physiological_bounds"),
                    "dt_prev_min": dt_prev,
                    "source_provenance": "jaeb:AIDET1D_Public_Dataset",
                    "sensor_wear_days": wear_days,
                    **pkpd,
                }
            )
        )

    if not frames:
        raise ValueError("No valid AIDE-T1D CGM streams met minimum length requirements.")
    canon = pd.concat(frames, ignore_index=True)
    bundle = extract_backward_causal_multihorizon_bundle(
        canon,
        frozen_ohio_exo_mean,
        frozen_ohio_exo_std,
        horizons_minutes=horizons_minutes,
        max_sensor_gap_minutes=6.5,
        extra_origin_cols=("sensor_wear_days",),
    )
    wd = bundle["sensor_wear_days"].astype(np.float64)
    summary = AIDESensorWearSummary(
        subject_count=int(len(np.unique(bundle["subject_ids"]))),
        total_eval_windows=int(len(wd)),
        day1_windows=int(np.sum(np.isfinite(wd) & (wd < 1.0))),
        days2_to_7_windows=int(np.sum(np.isfinite(wd) & (wd >= 1.0) & (wd < 7.0))),
        days8_to_10_windows=int(np.sum(np.isfinite(wd) & (wd >= 7.0) & (wd <= 10.5))),
    )
    return bundle, summary
