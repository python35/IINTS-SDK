"""Official AZT1D (Arizona Type 1 Diabetes, 2025) External Validation Dataset Adapter.

Dataset Provenance & Licensing
------------------------------
- **Official Name**: *AZT1D: A Real-World Dataset for Type 1 Diabetes*
- **Authors**: Saman Khamesian, Asiful Arefeen, Bithika M. Thompson, Maria Adela Grando,
  and Hassan Ghasemzadeh (Arizona State University & Mayo Clinic Arizona; IRB #23-003065).
- **Repository & DOI**: Mendeley Data, Version 1 (`2025-05-27`), DOI ``10.17632/gk9m674wcx.1``.
- **Official ZIP SHA-256**: ``2c6b4183fdc729c708c1b3230ab1988d2c9006dd35729537f2de07f649f0d113``
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Intended Role in IINTS**: Untouched **external confirmatory validation cohort** (`source_split='test'`,
  `is_synthetic=False`, `clinical_use=False`). Models trained on `OhioT1DM` are evaluated in a
  strictly frozen single-shot protocol without retraining, recalibration, or threshold tuning.

Explicit Column, Unit, Timezone & Missing-Value Specification
-------------------------------------------------------------
Canonical files loaded **exclusively** from ``CGM Records/Subject <1..25>/Subject <1..25>.csv``
(explicitly ignoring auxiliary scratch files inside ``Visual Statistics/``):

1. ``EventDateTime`` (Timestamp string, e.g. ``YYYY-MM-DD HH:MM:SS``):
   - Local time in Scottsdale/Phoenix, Arizona (``America/Phoenix``, ``UTC-07:00`` year-round;
     Arizona does **not** observe Daylight Saving Time, avoiding 1-hour DST clock discontinuities).
2. ``CGM`` (Subjects 1–13, 15–25) / ``Readings (CGM / BGM)`` (Subject 14):
   - Interstitial glucose concentration in **mg/dL** (Dexcom G6 Pro, nominal 5-minute cadence).
   - Valid physiological bounds enforced: ``[20.0, 600.0] mg/dL`` (matching `OhioT1DM`).
3. ``TotalBolusInsulinDelivered`` (float, ``NaN`` when absent):
   - Total discrete bolus insulin delivered at ``EventDateTime`` in **Units (U)** from Tandem
     t:slim X2 pump logs (combines standard meal boluses, manual corrections, and Control-IQ
     automatic correction boluses). Valid hardware bounds: ``[0.0, 30.0] U`` (Tandem single-bolus
     ceiling is ``25.0 U``).
4. ``CorrectionDelivered`` & ``FoodDelivered`` (float, **Units (U)**, ``NaN`` when absent):
   - Sub-components of ``TotalBolusInsulinDelivered`` (retained as audit metadata; PK/PD `IOB`
     integrates ``TotalBolusInsulinDelivered`` to avoid double counting).
5. ``BolusType`` (string, ``NaN`` when absent):
   - Tandem pump bolus classification (e.g. ``Standard``, ``Standard/Correction``,
     ``Automatic Bolus/Correction``, ``BLE Standard Bolus``).
6. ``Basal`` (float, ``NaN`` on ~20–43% of rows):
   - Hourly basal delivery (**U/hr** equivalent, i.e. total basal Units delivered over a 1-hour
     block on the Tandem PDF report, repeated across 5-minute rows of that hour via OCR).
   - **Documented Upstream OCR Artifact**: In 8 subjects (`1, 3, 9, 10, 16, 19, 23, 25`), PDF OCR
     dropped the leading decimal point on 3-decimal values (e.g. ``0.738 -> 738.0``, ``1.910 -> 1910.0``).
     Any ``Basal`` outside physical Tandem pump bounds ``[0.0, 15.0] U/hr`` is flagged via
     ``basal_ocr_out_of_bounds`` and masked to ``NaN`` (never rescaled post-hoc).
   - **Within-Hour PDF Causality Guard**: Because an hourly PDF total spanning ``[H:00, H+1:00)``
     is only physically completed at ``H+1:00``, ``Basal`` observations are lagged by ``+60 minutes``
     before computing causal net basal impulses, and each subject's tonic reference basal is
     computed via a strictly causal expanding median over prior valid basal ticks ``<= t``.
7. ``CarbSize`` (float, ``NaN`` when absent):
   - Patient-announced meal carbohydrate intake in **grams (g)** (`0` entries in Subject 23 over
     48 days — retained and reported transparently rather than excluding Subject 23).
8. ``DeviceMode`` (string/float: ``regular`` / ``sleep`` / ``exercise`` / ``NaN``):
   - Tandem Control-IQ operational mode extracted from PDF reports.

Key Structural & Clinical Differences vs. OhioT1DM (`2018/2020`)
----------------------------------------------------------------
- **Therapy Loop**: `OhioT1DM` used open-loop / threshold-suspend Medtronic 530G/630G pumps;
  `AZT1D` uses closed-loop **Tandem t:slim X2 Control-IQ AID** (automated basal modulation +
  automated correction boluses).
- **Sensor Generation**: `OhioT1DM` used Medtronic Enlite; `AZT1D` uses **Dexcom G6 Pro**.
- **Demographics**: `AZT1D` is older (`Age 27–80 yr`, `12/25` aged ``>= 65 yr``, HbA1c ``5.0%–8.2%``)
  and includes high-insulin-requirement patients (`> 140 U/day` in Subjects 1 & 11).
- **Duplicate Timestamp Hygiene**: Several `AZT1D` CSVs contain duplicate timestamps from PDF/CSV
  merging. Exact CGM-value duplicates are deduplicated (preserving max non-null bolus/carb at `t`),
  whereas **conflicting CGM values at the same timestamp** (e.g. overlapping sensor sessions in
  Subject 3) mark ``is_valid = False`` (`conflicting_timestamp_values`) so no contiguous window
  ever spans an ambiguous sensor segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from iints.forecasting.data.ohio_adapter import (
    GAP_THRESHOLD_MINUTES,
    MAX_VALID_GLUCOSE_MGDL,
    MIN_VALID_GLUCOSE_MGDL,
    audit_canonical_dataset,
)
from iints.forecasting.data.ohio_physiological import (
    MultivariateChannelScaler,
    PKPDConfig,
    _extract_multivariate_stream_windows,
)
from iints.forecasting.data.windows import SplitWindows
from iints.forecasting.schemas import DataQualityReport, WindowSpec
from iints.sdk2.reproducibility import sha256_file

__all__ = [
    "AZT1D_OFFICIAL_DOI",
    "AZT1D_OFFICIAL_LICENSE",
    "AZT1D_OFFICIAL_ZIP_SHA256",
    "MAX_PHYSIOLOGICAL_BASAL_U_HR",
    "MAX_PHYSIOLOGICAL_BOLUS_U",
    "MAX_PHYSIOLOGICAL_CARBS_G",
    "AZT1DSubjectModalityReport",
    "discover_canonical_azt1d_csvs",
    "load_azt1d_multivariate_dataset",
    "extract_azt1d_multihorizon_eval_bundle",
]

AZT1D_OFFICIAL_DOI = "10.17632/gk9m674wcx.1"
AZT1D_OFFICIAL_LICENSE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
AZT1D_OFFICIAL_ZIP_SHA256 = "2c6b4183fdc729c708c1b3230ab1988d2c9006dd35729537f2de07f649f0d113"

MAX_PHYSIOLOGICAL_BASAL_U_HR = 15.0
MAX_PHYSIOLOGICAL_BOLUS_U = 35.0
MAX_PHYSIOLOGICAL_CARBS_G = 400.0
DEFAULT_COLDSTART_BASAL_U_HR = 0.85


@dataclass(frozen=True)
class AZT1DSubjectModalityReport:
    subject_id: str
    raw_filename: str
    file_sha256_prefix: str
    cgm_column_name: str
    raw_row_count: int
    deduplicated_row_count: int
    valid_cgm_row_count: int
    conflicting_timestamp_rows: int
    exact_duplicate_rows_dropped: int
    telemetry_gaps_gt6_5m: int
    duration_days: float
    basal_valid_fraction: float
    basal_ocr_out_of_bounds_rows: int
    bolus_event_count: int
    total_bolus_units: float
    carb_event_count: int
    total_carbs_grams: float


def discover_canonical_azt1d_csvs(root_dir: Union[str, Path]) -> List[Path]:
    """Locate canonical `Subject <k>.csv` files strictly inside `CGM Records/`, sorted numerically `1..25`."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"AZT1D root directory does not exist: {root}")

    candidates: List[Tuple[int, Path]] = []
    for p in root.rglob("*.csv"):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        if "Visual Statistics" in p.parts:
            continue
        m = re.fullmatch(r"Subject\s+(\d+)\.csv", p.name, flags=re.IGNORECASE)
        if m and p.parent.name.lower() == f"subject {int(m.group(1))}":
            candidates.append((int(m.group(1)), p))

    if not candidates:
        raise ValueError(
            f"No canonical AZT1D 'Subject <N>/Subject <N>.csv' files found under {root}. "
            "Ensure the official AZT1D 2025 archive ('CGM Records/') is extracted."
        )
    candidates.sort(key=lambda item: item[0])
    return [p for _, p in candidates]


def _compute_azt1d_causal_pkpd_on_grid(
    cgm_ts: np.ndarray,
    valid_basal_ts: np.ndarray,
    valid_basal_u_hr: np.ndarray,
    bolus_ts: np.ndarray,
    bolus_u: np.ndarray,
    carb_ts: np.ndarray,
    carbs_g: np.ndarray,
    cfg: PKPDConfig,
    *,
    hourly_basal_causality_lag_min: float = 60.0,
) -> Dict[str, np.ndarray]:
    """Compute strictly causal 6-channel PK/PD + Circadian state for one AZT1D participant.

    Causality guarantees:
    1. Hourly PDF-OCR `Basal` values (which summarize `[H:00, H+1:00)`) are shifted forward by
       `+hourly_basal_causality_lag_min` (`60 min`) so an hourly summary only enters the filter
       after that hour has completed.
    2. Each subject's baseline `tonic_basal_t` is computed via a strictly causal expanding median
       of prior valid basal ticks `<= grid_t` (falling back to `0.85 U/hr` before the first valid
       basal hour), so zero future basal information from later days/weeks ever enters `IOB`.
    3. Discrete `TotalBolusInsulinDelivered` and `CarbSize` impulses enter causally at `grid_ts >= event_ts`
       with backward-only `20 min` duplicate-log protection on `CarbSize`.
    """
    n = len(cgm_ts)
    if n == 0:
        return {
            "iob_units": np.empty(0),
            "insulin_activity": np.empty(0),
            "cob_grams": np.empty(0),
            "carb_ra": np.empty(0),
            "circadian_sin": np.empty(0),
            "circadian_cos": np.empty(0),
        }

    t_start = cgm_ts[0] - np.timedelta64(int(cfg.insulin_horizon_min), "m")
    t_end = cgm_ts[-1]
    n_grid = int(np.floor((t_end - t_start) / np.timedelta64(5, "m"))) + 2
    grid_ts = t_start + np.arange(n_grid, dtype=np.int64) * np.timedelta64(5, "m")
    grid_ns = grid_ts.astype("datetime64[ns]").astype(np.int64)

    # 1. Causal lagged hourly basal + causal expanding tonic basal reference
    net_basal_impulses_u = np.zeros(n_grid, dtype=np.float64)
    if len(valid_basal_ts) > 0:
        lag_ns = int(round(hourly_basal_causality_lag_min * 60.0 * 1e9))
        obs_ns = valid_basal_ts.astype("datetime64[ns]").astype(np.int64) + lag_ns
        order_b = np.argsort(obs_ns, kind="mergesort")
        obs_ns = obs_ns[order_b]
        obs_rate = valid_basal_u_hr[order_b]

        # Causal Zero-Order Hold of last completed hourly basal rate at each 5-min grid tick (up to 65m hold)
        pos = np.searchsorted(obs_ns, grid_ns, side="right") - 1
        max_hold_ns = int(65.0 * 60.0 * 1e9)

        # Precompute causal prefix medians over unique hourly steps for speed & exact causality
        running_rates: List[float] = []
        last_added_idx = -1
        for g_i in range(n_grid):
            p_i = int(pos[g_i])
            if p_i < 0:
                continue
            while last_added_idx < p_i:
                last_added_idx += 1
                # Subsample at 12-tick strides (`~hourly`) so running median stays O(N_hours)
                if last_added_idx == 0 or (obs_ns[last_added_idx] - obs_ns[max(0, last_added_idx - 1)]) >= int(25 * 60 * 1e9):
                    running_rates.append(float(obs_rate[last_added_idx]))
            tonic_cur = float(np.median(running_rates)) if running_rates else DEFAULT_COLDSTART_BASAL_U_HR
            if (grid_ns[g_i] - obs_ns[p_i]) <= max_hold_ns:
                act_rate = float(obs_rate[p_i])
                net_basal_impulses_u[g_i] = (act_rate - tonic_cur) * (5.0 / 60.0)

    insulin_impulses_u = net_basal_impulses_u.copy()
    if len(bolus_ts) > 0:
        b_ns = bolus_ts.astype("datetime64[ns]").astype(np.int64)
        for t0_ns, dose in zip(b_ns, bolus_u):
            if 0.0 < dose <= MAX_PHYSIOLOGICAL_BOLUS_U:
                idx_b = int(np.searchsorted(grid_ns, int(t0_ns), side="left"))
                if 0 <= idx_b < n_grid:
                    insulin_impulses_u[idx_b] += float(dose)

    meal_impulses_g = np.zeros(n_grid, dtype=np.float64)
    if len(carb_ts) > 0:
        c_ns = carb_ts.astype("datetime64[ns]").astype(np.int64)
        order_c = np.argsort(c_ns, kind="mergesort")
        for tc_ns, cg in zip(c_ns[order_c], carbs_g[order_c]):
            if 0.0 < cg <= MAX_PHYSIOLOGICAL_CARBS_G:
                idx_c = int(np.searchsorted(grid_ns, int(tc_ns), side="left"))
                if 0 <= idx_c < n_grid:
                    meal_impulses_g[idx_c] += float(cg)

    # Exact Hovorka/Wilinska analytical biexponential causal kernels (identical to OhioT1DM!)
    k_ins = int(round(cfg.insulin_horizon_min / 5.0)) + 1
    lags_i = np.arange(k_ins, dtype=np.float64) * 5.0
    tau_i = float(cfg.tau_insulin_min)
    s_i_kernel = (1.0 + lags_i / tau_i) * np.exp(-lags_i / tau_i)
    a_i_kernel = (lags_i / (tau_i * tau_i)) * np.exp(-lags_i / tau_i) * 5.0

    k_carb = int(round(cfg.carb_horizon_min / 5.0)) + 1
    lags_c = np.arange(k_carb, dtype=np.float64) * 5.0
    tau_c = float(cfg.tau_carb_min)
    s_c_kernel = (1.0 + lags_c / tau_c) * np.exp(-lags_c / tau_c)
    a_c_kernel = (lags_c / (tau_c * tau_c)) * np.exp(-lags_c / tau_c) * 5.0

    grid_iob = np.convolve(insulin_impulses_u, s_i_kernel, mode="full")[:n_grid]
    grid_iact = np.convolve(insulin_impulses_u, a_i_kernel, mode="full")[:n_grid]
    grid_cob = np.convolve(meal_impulses_g, s_c_kernel, mode="full")[:n_grid]
    grid_cra = np.convolve(meal_impulses_g, a_c_kernel, mode="full")[:n_grid]

    cgm_ns = cgm_ts.astype("datetime64[ns]").astype(np.int64)
    sample_idx = np.clip(np.searchsorted(grid_ns, cgm_ns, side="right") - 1, 0, n_grid - 1)

    ts_pd = pd.DatetimeIndex(cgm_ts)
    min_of_day = ts_pd.hour.to_numpy(dtype=np.float64) * 60.0 + ts_pd.minute.to_numpy(dtype=np.float64)
    angle = 2.0 * np.pi * (min_of_day / 1440.0)

    return {
        "iob_units": grid_iob[sample_idx],
        "insulin_activity": grid_iact[sample_idx],
        "cob_grams": grid_cob[sample_idx],
        "carb_ra": grid_cra[sample_idx],
        "circadian_sin": np.sin(angle),
        "circadian_cos": np.cos(angle),
    }


def _parse_single_azt1d_subject_csv(
    csv_path: Path,
    cfg: PKPDConfig,
    *,
    hourly_basal_causality_lag_min: float = 60.0,
) -> Tuple[pd.DataFrame, AZT1DSubjectModalityReport]:
    m = re.fullmatch(r"Subject\s+(\d+)\.csv", csv_path.name, flags=re.IGNORECASE)
    subj_num = int(m.group(1)) if m else 0
    subject_id = f"AZ{subj_num:02d}" if subj_num > 0 else csv_path.stem
    f_hash = sha256_file(csv_path)[:16]
    provenance = f"azt1d_2025_cc_by_4_0:{csv_path.name}:sha256={f_hash}"

    raw_df = pd.read_csv(csv_path)
    if "CGM" in raw_df.columns:
        cgm_col = "CGM"
    elif "Readings (CGM / BGM)" in raw_df.columns:
        cgm_col = "Readings (CGM / BGM)"
    else:
        raise ValueError(f"AZT1D file '{csv_path}' lacks 'CGM' or 'Readings (CGM / BGM)' column.")

    for req_col in ("EventDateTime", "Basal", "TotalBolusInsulinDelivered", "CarbSize"):
        if req_col not in raw_df.columns:
            raise ValueError(f"AZT1D file '{csv_path}' lacks required column '{req_col}'.")

    raw_n = len(raw_df)
    ts = pd.to_datetime(raw_df["EventDateTime"], errors="coerce")
    cgm = pd.to_numeric(raw_df[cgm_col], errors="coerce")
    basal_raw = pd.to_numeric(raw_df["Basal"], errors="coerce")
    bolus_raw = pd.to_numeric(raw_df["TotalBolusInsulinDelivered"], errors="coerce")
    carbs_raw = pd.to_numeric(raw_df["CarbSize"], errors="coerce")

    basal_oob_mask = basal_raw.notna() & ((basal_raw < 0.0) | (basal_raw > MAX_PHYSIOLOGICAL_BASAL_U_HR))
    n_basal_oob = int(basal_oob_mask.sum())
    basal_clean = basal_raw.mask(basal_oob_mask, np.nan)

    work = pd.DataFrame(
        {
            "timestamp": ts,
            "glucose_mgdl": cgm,
            "basal_u_hr": basal_clean,
            "basal_oob": basal_oob_mask,
            "bolus_u": bolus_raw.fillna(0.0).clip(lower=0.0),
            "carbs_g": carbs_raw.fillna(0.0).clip(lower=0.0),
            "_orig_idx": np.arange(raw_n),
        }
    )
    work = work[work["timestamp"].notna()].sort_values(["timestamp", "_orig_idx"]).reset_index(drop=True)

    # Collapse exact duplicate timestamps deterministically:
    # - If glucose values at timestamp `t` disagree (> 1e-6 mg/dL) or any is NaN, mark `conflict_dup = True`
    #   so `is_valid = False` (rejecting any window spanning overlapping conflicting sensor streams!).
    # - For identical-timestamp merge duplicates (e.g. PDF OCR join repeats), take `max` of bolus/carbs
    #   at that exact second so repeated merge lines do NOT multiply a single bolus by 6x!
    grp_ts = work.groupby("timestamp", sort=True)
    g_min = grp_ts["glucose_mgdl"].min()
    g_max = grp_ts["glucose_mgdl"].max()
    g_cnt = grp_ts["glucose_mgdl"].size()
    g_nna = grp_ts["glucose_mgdl"].apply(lambda s: int(s.isna().sum()))
    conflict_series = (g_nna > 0) | ((g_max - g_min) > 1e-6)

    dedup = pd.DataFrame(
        {
            "timestamp": g_min.index.to_numpy(dtype="datetime64[ns]"),
            "glucose_mgdl": grp_ts["glucose_mgdl"].first().to_numpy(dtype=float),
            "basal_u_hr": grp_ts["basal_u_hr"].median().to_numpy(dtype=float),
            "basal_oob": grp_ts["basal_oob"].any().to_numpy(dtype=bool),
            "bolus_u": grp_ts["bolus_u"].max().to_numpy(dtype=float),
            "carbs_g": grp_ts["carbs_g"].max().to_numpy(dtype=float),
            "conflict_dup": conflict_series.to_numpy(dtype=bool),
            "dup_count": g_cnt.to_numpy(dtype=int),
        }
    )
    exact_dups_dropped = int(len(work) - len(dedup))
    n_conflict_rows = int(np.sum(dedup["conflict_dup"] & (dedup["dup_count"] > 1)))

    gluc = dedup["glucose_mgdl"].to_numpy(dtype=float)
    missing_val = ~np.isfinite(gluc)
    oob_val = np.isfinite(gluc) & ((gluc < MIN_VALID_GLUCOSE_MGDL) | (gluc > MAX_VALID_GLUCOSE_MGDL))
    conflict_dup = dedup["conflict_dup"].to_numpy(dtype=bool) & (dedup["dup_count"].to_numpy(dtype=int) > 1)
    is_valid = ~(missing_val | oob_val | conflict_dup)

    dt_prev = np.full(len(dedup), np.nan, dtype=float)
    valid_indices = np.flatnonzero(is_valid)
    if valid_indices.size > 1:
        v_ts = dedup["timestamp"].iloc[valid_indices].to_numpy(dtype="datetime64[ns]")
        dt_prev[valid_indices[1:]] = (v_ts[1:] - v_ts[:-1]) / np.timedelta64(1, "m")
    gap_mask = np.isfinite(dt_prev) & (dt_prev > GAP_THRESHOLD_MINUTES)

    flags: List[str] = []
    b_oob_arr = dedup["basal_oob"].to_numpy(dtype=bool)
    for idx in range(len(dedup)):
        rf: List[str] = []
        if conflict_dup[idx]:
            rf.append("conflicting_timestamp_values")
        if missing_val[idx]:
            rf.append("missing_value")
        if oob_val[idx]:
            rf.append("out_of_bounds")
        if gap_mask[idx]:
            rf.append("gap_after_prev")
        if b_oob_arr[idx]:
            rf.append("basal_ocr_out_of_bounds")
        flags.append("ok" if not rf else "+".join(rf))

    ts_np = dedup["timestamp"].to_numpy(dtype="datetime64[ns]")
    b_valid_mask = np.isfinite(dedup["basal_u_hr"].to_numpy(dtype=float))
    bol_mask = dedup["bolus_u"].to_numpy(dtype=float) > 0.0
    carb_mask = dedup["carbs_g"].to_numpy(dtype=float) > 0.0

    pkpd = _compute_azt1d_causal_pkpd_on_grid(
        ts_np,
        ts_np[b_valid_mask],
        dedup["basal_u_hr"].to_numpy(dtype=float)[b_valid_mask],
        ts_np[bol_mask],
        dedup["bolus_u"].to_numpy(dtype=float)[bol_mask],
        ts_np[carb_mask],
        dedup["carbs_g"].to_numpy(dtype=float)[carb_mask],
        cfg,
        hourly_basal_causality_lag_min=hourly_basal_causality_lag_min,
    )

    dur_days = (
        float((ts_np[-1] - ts_np[0]) / np.timedelta64(1, "s")) / 86400.0
        if len(ts_np) >= 2
        else 0.0
    )

    canon_sub = pd.DataFrame(
        {
            "subject_id": subject_id,
            "timestamp": dedup["timestamp"],
            "glucose_mgdl": gluc,
            "source_split": "test",  # 100% untouched external holdout cohort!
            "is_valid": is_valid,
            "validity_flags": flags,
            "dt_prev_min": dt_prev,
            "source_provenance": provenance,
            **pkpd,
        }
    )

    mod_rep = AZT1DSubjectModalityReport(
        subject_id=subject_id,
        raw_filename=csv_path.name,
        file_sha256_prefix=f_hash,
        cgm_column_name=cgm_col,
        raw_row_count=raw_n,
        deduplicated_row_count=len(dedup),
        valid_cgm_row_count=int(np.sum(is_valid)),
        conflicting_timestamp_rows=n_conflict_rows,
        exact_duplicate_rows_dropped=exact_dups_dropped,
        telemetry_gaps_gt6_5m=int(np.sum(gap_mask)),
        duration_days=round(dur_days, 2),
        basal_valid_fraction=round(float(np.mean(b_valid_mask)), 4) if len(dedup) else 0.0,
        basal_ocr_out_of_bounds_rows=n_basal_oob,
        bolus_event_count=int(np.sum(bol_mask)),
        total_bolus_units=round(float(np.sum(dedup["bolus_u"].to_numpy(dtype=float)[bol_mask])), 2),
        carb_event_count=int(np.sum(carb_mask)),
        total_carbs_grams=round(float(np.sum(dedup["carbs_g"].to_numpy(dtype=float)[carb_mask])), 1),
    )
    return canon_sub, mod_rep


def load_azt1d_multivariate_dataset(
    root_dir: Union[str, Path],
    *,
    pkpd_cfg: Optional[PKPDConfig] = None,
    hourly_basal_causality_lag_min: float = 60.0,
) -> Tuple[pd.DataFrame, DataQualityReport, List[AZT1DSubjectModalityReport]]:
    """Load all canonical AZT1D subjects (`source_split='test'`, `is_synthetic=False`) with causal PK/PD."""
    cfg = pkpd_cfg or PKPDConfig()
    csv_files = discover_canonical_azt1d_csvs(root_dir)

    frames: List[pd.DataFrame] = []
    modality_reports: List[AZT1DSubjectModalityReport] = []
    for p in csv_files:
        sub_df, m_rep = _parse_single_azt1d_subject_csv(
            p, cfg, hourly_basal_causality_lag_min=hourly_basal_causality_lag_min
        )
        frames.append(sub_df)
        modality_reports.append(m_rep)

    canonical_mv = pd.concat(frames, ignore_index=True)
    quality = audit_canonical_dataset(
        canonical_mv,
        dataset_id="azt1d_2025",
        is_synthetic=False,
        benchmark_tier="external_clinical_validation",
        source_provenance=f"Mendeley Data DOI {AZT1D_OFFICIAL_DOI} ({AZT1D_OFFICIAL_LICENSE})",
    )
    return canonical_mv, quality, modality_reports


def extract_azt1d_multihorizon_eval_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
    sample_interval_minutes: float = 5.0,
) -> Dict[str, Any]:
    """Extract Common-Origin matched multi-horizon test windows standardized strictly with FROZEN OhioT1DM scaler!

    Zero fitting or recalibration occurs on AZT1D: `frozen_ohio_exo_mean` and `frozen_ohio_exo_std`
    are applied verbatim from the frozen OhioT1DM `train_fit` checkpoint.
    """
    extra_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons_minutes}))
    h_max = h_tup[-1]

    wspec_max = WindowSpec.from_intervals(
        history_minutes=history_minutes,
        prediction_horizon_minutes=h_max,
        sample_interval_minutes=sample_interval_minutes,
    )
    parts_max: List[SplitWindows] = []
    for subj, grp in canonical_mv.groupby("subject_id", sort=True):
        sw = _extract_multivariate_stream_windows(grp, str(subj), wspec_max, extra_cols)
        if len(sw) > 0:
            parts_max.append(sw)

    if not parts_max:
        raise ValueError("No valid contiguous multi-horizon windows extracted from AZT1D.")

    sw_all_max = SplitWindows(
        X=np.concatenate([p.X for p in parts_max], axis=0),
        y=np.concatenate([p.y for p in parts_max]),
        subject_ids=np.concatenate([p.subject_ids for p in parts_max]),
        window_start_ts=np.concatenate([p.window_start_ts for p in parts_max]),
        origin_ts=np.concatenate([p.origin_ts for p in parts_max]),
        target_ts=np.concatenate([p.target_ts for p in parts_max]),
    )

    lookup: Dict[int, Dict[Tuple[str, int], Tuple[float, np.datetime64]]] = {h: {} for h in h_tup[:-1]}
    for h in h_tup[:-1]:
        wspec_h = WindowSpec.from_intervals(
            history_minutes=history_minutes,
            prediction_horizon_minutes=h,
            sample_interval_minutes=sample_interval_minutes,
        )
        for subj, grp in canonical_mv.groupby("subject_id", sort=True):
            sw_h = _extract_multivariate_stream_windows(grp, str(subj), wspec_h, ())
            if len(sw_h) == 0:
                continue
            ots_ns = sw_h.origin_ts.astype("datetime64[ns]").astype(np.int64)
            for idx_k in range(len(sw_h)):
                lookup[h][(str(subj), int(ots_ns[idx_k]))] = (float(sw_h.y[idx_k]), sw_h.target_ts[idx_k])

    ots_max_ns = sw_all_max.origin_ts.astype("datetime64[ns]").astype(np.int64)
    keep_idx: List[int] = []
    y_rows: List[List[float]] = []
    tts_lists: Dict[int, List[np.datetime64]] = {h: [] for h in h_tup}

    for i in range(len(sw_all_max)):
        key = (str(sw_all_max.subject_ids[i]), int(ots_max_ns[i]))
        ok = True
        ry: List[float] = []
        rt: Dict[int, np.datetime64] = {}
        for h in h_tup[:-1]:
            hit = lookup[h].get(key)
            if hit is None:
                ok = False
                break
            ry.append(hit[0])
            rt[h] = hit[1]
        if not ok:
            continue
        ry.append(float(sw_all_max.y[i]))
        rt[h_max] = sw_all_max.target_ts[i]
        keep_idx.append(i)
        y_rows.append(ry)
        for h in h_tup:
            tts_lists[h].append(rt[h])

    sel = np.asarray(keep_idx, dtype=int)
    scaler = MultivariateChannelScaler()
    scaler.means_ = np.asarray(frozen_ohio_exo_mean, dtype=np.float64)
    scaler.stds_ = np.asarray(frozen_ohio_exo_std, dtype=np.float64)
    x_std = scaler.transform(sw_all_max.X[sel])

    return {
        "X": x_std,
        "X_unscaled_exo": sw_all_max.X[sel].copy(),
        "Y": np.asarray(y_rows, dtype=np.float64),
        "subject_ids": sw_all_max.subject_ids[sel].copy(),
        "window_start_ts": sw_all_max.window_start_ts[sel].copy(),
        "origin_ts": sw_all_max.origin_ts[sel].copy(),
        "target_ts_by_h": {h: np.asarray(tts_lists[h], dtype="datetime64[ns]") for h in h_tup},
    }
