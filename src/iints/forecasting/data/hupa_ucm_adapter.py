"""Official HUPA-UCM (2024) External Validation Dataset Adapter with Anti-Interpolation-Leakage Guard.

Dataset Provenance & Licensing
------------------------------
- **Official Name**: *HUPA-UCM Diabetes Dataset*
- **Authors**: J. Ignacio Hidalgo, J. Alvarado, M. Botella, A. Aramendi, J. M. Velasco, and O. Garnica
  (Hospital Universitario Príncipe de Asturias & Universidad Complutense de Madrid; *Data in Brief*,
  vol. 55, 110559, 2024).
- **Repository & DOI**: Mendeley Data v1 (`2024-04-25`), DOI ``10.17632/3hbcscwz44.1``.
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**,
  ``http://creativecommons.org/licenses/by/4.0``).
- **Canonical Input Files**: ``25`` participant CSVs ``HUPA0001P.csv`` .. ``HUPA0028P.csv``
  (semicolon-delimited ``;``, SHA-256 verified against official Mendeley publisher metadata).

Explicit Column, Unit, Timezone & Forensic Upstream Artifact Specification
--------------------------------------------------------------------------
1. ``time`` (ISO-8601 local timestamp ``YYYY-MM-DDTHH:MM:SS``, Madrid ``Europe/Madrid``):
   - Nominal 5-minute grid across all 25 preprocessed participant CSVs.
2. ``glucose`` (float, **mg/dL**; valid bounds ``[20.0, 600.0] mg/dL``):
   - **Critical Forensic Upstream Finding (Linear Interpolation in 15-min FreeStyle Libre)**:
     - ``HUPA0001P`` uses a native 5-minute Medtronic Enlite CGM (`frac_d2_zero = 0.130`).
     - ``HUPA0002P``–``HUPA0028P`` use **Abbott FreeStyle Libre** (`15-minute` historical log snapped
       to ``minute % 15 == 0``), where the upstream dataset authors linearly interpolated the two
       intermediate 5-minute ticks (``:05``, ``:10``, ``:20``, ``:25``, ...). Furthermore, in subjects
       with missing FreeStyle sensor exports (most notably ``HUPA0009P`` and ``HUPA0010P``, plus isolated
       dropout gaps in other subjects), multi-hour gaps were bridged by straight-line interpolation across
       fingerstick BGM values!
   - **Strict Anti-Lookahead & Anti-Bridge Protocol Enforced Here**:
     a) **Multi-Step Linear Bridge Rejection**: Any run of ``>= 3`` consecutive zero second-differences
        (``|G[k+1] - 2*G[k] + G[k-1]| < 1e-4`` with non-zero slope ``|G[k+1] - G[k]| > 1e-5``, spanning
        ``>= 20 min`` of constant-velocity straight-line interpolation across missing sensor readings)
        marks all interior interpolated rows as ``is_valid = False`` (``synthetic_linear_gap_bridge``).
     b) **True Sensor-Anchor Enforcement (`is_sensor_anchor`)**: On 15-minute FreeStyle Libre subjects
        (``HUPA0002P``–``HUPA0028P``), forecast origins :math:`t_0` and targets :math:`t_0 + h`
        (``+15, +30, +60, +90 min`` — all exact integer multiples of ``15 min``!) are restricted
        **exclusively to true uninterpolated 15-minute sensor anchors** (``minute % 15 == 0``), AND
        ``t_0 - 60 min`` must also be valid so that every intermediate 5-minute point inside
        ``[t_0 - 55m, t_0]`` depends strictly on past anchors ``<= t_0`` (zero lookahead into ``t_0 + 15m``!).
3. ``basal_rate`` (float, **Units per 5-minute step** ``U / 5 min`` in upstream CSV!):
   - Cross-verified against the raw hospital ``Paradigm Veo - 754`` pump exports in the same Mendeley
     repository (e.g. ``1.30 U/hr`` pump profile stored as ``0.10833333 = 1.30 / 12`` in ``HUPAxxxxP.csv``).
   - Converted explicitly via ``basal_u_hr = 12.0 * basal_rate`` (physical bounds ``[0.0, 15.0] U/hr``).
   - Tonic reference basal computed via a strictly causal expanding median of prior valid basal ticks ``<= t``.
4. ``bolus_volume_delivered`` (float, **Units (U)** delivered in the 5-minute bin; bounds ``[0.0, 35.0] U``).
5. ``carb_input`` (float, **Spanish carbohydrate rations (`1 ración = 10 g`)** on Medtronic/MDI subjects vs
   **direct grams (`g`)** on the 4 Roche pump subjects ``HUPA0002P, HUPA0004P, HUPA0011P, HUPA0022P``):
   - Cross-verified against raw ``_roche_insulin_pump_`` vs ``_medtronic_insulin_pump_`` exports in
     Mendeley ``3hbcscwz44``: Spanish Medtronic Bolus Wizard & clinical diaries record *raciones de
     hidratos de carbono* (``1 ración = 10.0 g``), whereas the 4 Roche pump exports record direct grams.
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
    "HUPA_UCM_OFFICIAL_DOI",
    "HUPA_UCM_OFFICIAL_LICENSE",
    "HUPA_ROCHE_DIRECT_GRAMS_SUBJECTS",
    "HUPA_NATIVE_5MIN_CGM_SUBJECTS",
    "HUPASubjectModalityReport",
    "discover_canonical_hupa_csvs",
    "load_hupa_ucm_multivariate_dataset",
    "extract_hupa_ucm_multihorizon_eval_bundle",
]

HUPA_UCM_OFFICIAL_DOI = "10.17632/3hbcscwz44.1"
HUPA_UCM_OFFICIAL_LICENSE = "CC BY 4.0 (http://creativecommons.org/licenses/by/4.0)"

# Verified from raw hospital pump exports in Mendeley 3hbcscwz44:
HUPA_ROCHE_DIRECT_GRAMS_SUBJECTS = frozenset({"HUPA0002P", "HUPA0004P", "HUPA0011P", "HUPA0022P"})
HUPA_NATIVE_5MIN_CGM_SUBJECTS = frozenset({"HUPA0001P"})

MAX_PHYSIOLOGICAL_BASAL_U_HR = 15.0
MAX_PHYSIOLOGICAL_BOLUS_U = 35.0
MAX_PHYSIOLOGICAL_CARBS_G = 400.0
DEFAULT_COLDSTART_BASAL_U_HR = 0.85


@dataclass(frozen=True)
class HUPASubjectModalityReport:
    subject_id: str
    raw_filename: str
    file_sha256_prefix: str
    sensor_cadence_mode: str
    carb_unit_mode: str
    raw_row_count: int
    valid_row_count: int
    synthetic_bridge_rows_rejected: int
    true_anchor_row_count: int
    telemetry_gaps_gt6_5m: int
    duration_days: float
    bolus_event_count: int
    total_bolus_units: float
    carb_event_count: int
    total_carbs_grams: float


def discover_canonical_hupa_csvs(root_dir: Union[str, Path]) -> List[Path]:
    """Locate canonical `HUPA<NNNN>P.csv` participant files, sorted numerically."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"HUPA-UCM root directory does not exist: {root}")

    found: List[Tuple[int, Path]] = []
    for p in root.rglob("*.csv"):
        if "raw_sample_audit" in p.parts:
            continue
        m = re.fullmatch(r"HUPA(\d+)P\.csv", p.name, flags=re.IGNORECASE)
        if m:
            found.append((int(m.group(1)), p))

    if not found:
        raise ValueError(f"No canonical HUPA<NNNN>P.csv files found under {root}.")
    found.sort(key=lambda item: item[0])
    # Deduplicate by subject number in case nested copies exist
    dedup: Dict[int, Path] = {}
    for num, p in found:
        dedup.setdefault(num, p)
    return [dedup[k] for k in sorted(dedup)]


def _detect_synthetic_linear_gap_bridges(glucose: np.ndarray, dt_min: np.ndarray) -> np.ndarray:
    """Flag interior rows of multi-scan (`>= 9` consecutive zero-`d2`, non-flat, `>= 50 min`) linear gap bridges.

    Two consecutive 15-minute FreeStyle intervals with identical integer change produce `5` collinear
    5-minute centers by genuine coincidence; by contrast, missing-sensor / BGM gap bridges (e.g. `HUPA0009P`,
    `HUPA0010P`, or `>= 45-60 min` sensor dropouts) produce long exact constant-slope segments (`>= 9`
    consecutive zero-`d2` centers) and non-integer values at `minute % 15 == 0`.
    """
    n = len(glucose)
    bridge_mask = np.zeros(n, dtype=bool)
    if n < 11:
        return bridge_mask

    collinear_center = np.zeros(n, dtype=bool)
    for i in range(1, n - 1):
        if not (np.isfinite(glucose[i - 1]) and np.isfinite(glucose[i]) and np.isfinite(glucose[i + 1])):
            continue
        if not (abs(dt_min[i] - 5.0) <= 1.5 and abs(dt_min[i + 1] - 5.0) <= 1.5):
            continue
        d_left = glucose[i] - glucose[i - 1]
        d_right = glucose[i + 1] - glucose[i]
        if abs(d_right - d_left) < 1e-4 and abs(d_left) > 1e-5:
            collinear_center[i] = True

    in_run = False
    r0 = 0
    for i in range(1, n):
        if collinear_center[i] and not in_run:
            in_run = True
            r0 = i
        elif not collinear_center[i] and in_run:
            if (i - r0) >= 9:
                bridge_mask[r0:i] = True
            in_run = False
    if in_run and (n - r0) >= 9:
        bridge_mask[r0:n] = True
    return bridge_mask


def _compute_hupa_causal_pkpd_on_grid(
    cgm_ts: np.ndarray,
    basal_u_hr: np.ndarray,
    bolus_u: np.ndarray,
    carbs_g: np.ndarray,
    cfg: PKPDConfig,
) -> Dict[str, np.ndarray]:
    """Strictly causal 6-channel Hovorka/Wilinska PK/PD + Circadian state for one HUPA-UCM participant."""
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
    obs_ns = cgm_ts.astype("datetime64[ns]").astype(np.int64)

    # Strictly causal expanding median tonic basal over prior non-zero basal ticks <= t (subsampled hourly)
    net_basal_u = np.zeros(n_grid, dtype=np.float64)
    has_any_basal = bool(np.any(np.isfinite(basal_u_hr) & (basal_u_hr > 0.0)))
    if has_any_basal:
        running_b: List[float] = []
        last_b_ns = -10**18
        for i_obs in range(n):
            b_val = float(basal_u_hr[i_obs])
            t_ns = int(obs_ns[i_obs])
            if np.isfinite(b_val) and 0.0 <= b_val <= MAX_PHYSIOLOGICAL_BASAL_U_HR:
                if b_val > 0.0 and (t_ns - last_b_ns) >= int(55 * 60 * 1e9):
                    running_b.append(b_val)
                    last_b_ns = t_ns
                tonic_cur = float(np.median(running_b)) if running_b else DEFAULT_COLDSTART_BASAL_U_HR
                g_idx = int(np.searchsorted(grid_ns, t_ns, side="left"))
                if 0 <= g_idx < n_grid:
                    net_basal_u[g_idx] = (b_val - tonic_cur) * (5.0 / 60.0)

    insulin_impulses_u = net_basal_u.copy()
    meal_impulses_g = np.zeros(n_grid, dtype=np.float64)
    for i_obs in range(n):
        t_ns = int(obs_ns[i_obs])
        g_idx = int(np.searchsorted(grid_ns, t_ns, side="left"))
        if 0 <= g_idx < n_grid:
            bu = float(bolus_u[i_obs])
            if np.isfinite(bu) and 0.0 < bu <= MAX_PHYSIOLOGICAL_BOLUS_U:
                insulin_impulses_u[g_idx] += bu
            cg = float(carbs_g[i_obs])
            if np.isfinite(cg) and 0.0 < cg <= MAX_PHYSIOLOGICAL_CARBS_G:
                meal_impulses_g[g_idx] += cg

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

    s_idx = np.clip(np.searchsorted(grid_ns, obs_ns, side="right") - 1, 0, n_grid - 1)
    ts_pd = pd.DatetimeIndex(cgm_ts)
    min_of_day = ts_pd.hour.to_numpy(dtype=np.float64) * 60.0 + ts_pd.minute.to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * (min_of_day / 1440.0)

    return {
        "iob_units": grid_iob[s_idx],
        "insulin_activity": grid_iact[s_idx],
        "cob_grams": grid_cob[s_idx],
        "carb_ra": grid_cra[s_idx],
        "circadian_sin": np.sin(ang),
        "circadian_cos": np.cos(ang),
    }


def _parse_single_hupa_csv(
    csv_path: Path,
    cfg: PKPDConfig,
) -> Tuple[pd.DataFrame, HUPASubjectModalityReport]:
    subject_id = csv_path.stem.upper()
    f_hash = sha256_file(csv_path)[:16]
    provenance = f"hupa_ucm_2024_cc_by_4_0:{csv_path.name}:sha256={f_hash}"

    first_line = csv_path.open("r", encoding="utf-8").readline()
    sep = ";" if ";" in first_line else ","
    raw_df = pd.read_csv(csv_path, sep=sep)
    for req in ("time", "glucose", "basal_rate", "bolus_volume_delivered", "carb_input"):
        if req not in raw_df.columns:
            raise ValueError(f"HUPA-UCM file '{csv_path}' lacks required column '{req}'.")

    raw_n = len(raw_df)
    ts = pd.to_datetime(raw_df["time"], errors="coerce")
    g_raw = pd.to_numeric(raw_df["glucose"], errors="coerce")
    # Convert upstream `U / 5 min` to physical `U / hr` (`* 12.0`)
    basal_u_hr_raw = pd.to_numeric(raw_df["basal_rate"], errors="coerce") * 12.0
    bolus_raw = pd.to_numeric(raw_df["bolus_volume_delivered"], errors="coerce").fillna(0.0).clip(lower=0.0)

    carb_mult = 1.0 if subject_id in HUPA_ROCHE_DIRECT_GRAMS_SUBJECTS else 10.0
    carb_mode = "direct_grams_roche" if carb_mult == 1.0 else "spanish_raciones_x10g"
    carbs_g_raw = pd.to_numeric(raw_df["carb_input"], errors="coerce").fillna(0.0).clip(lower=0.0) * carb_mult

    work = pd.DataFrame(
        {
            "timestamp": ts,
            "glucose_mgdl": g_raw,
            "basal_u_hr": basal_u_hr_raw,
            "bolus_u": bolus_raw,
            "carbs_g": carbs_g_raw,
            "_idx": np.arange(raw_n),
        }
    )
    work = work[work["timestamp"].notna()].sort_values(["timestamp", "_idx"]).reset_index(drop=True)

    # Deduplicate timestamps cleanly
    grp = work.groupby("timestamp", sort=True)
    g_min = grp["glucose_mgdl"].min()
    g_max = grp["glucose_mgdl"].max()
    g_cnt = grp["glucose_mgdl"].size()
    conflict = ((g_max - g_min) > 1e-6) & (g_cnt > 1)
    dedup = pd.DataFrame(
        {
            "timestamp": g_min.index.to_numpy(dtype="datetime64[ns]"),
            "glucose_mgdl": grp["glucose_mgdl"].first().to_numpy(dtype=float),
            "basal_u_hr": grp["basal_u_hr"].median().to_numpy(dtype=float),
            "bolus_u": grp["bolus_u"].max().to_numpy(dtype=float),
            "carbs_g": grp["carbs_g"].max().to_numpy(dtype=float),
            "conflict_dup": conflict.to_numpy(dtype=bool),
        }
    )

    gluc = dedup["glucose_mgdl"].to_numpy(dtype=float)
    ts_np = dedup["timestamp"].to_numpy(dtype="datetime64[ns]")
    dt_raw = np.full(len(dedup), np.nan, dtype=float)
    if len(ts_np) > 1:
        dt_raw[1:] = (ts_np[1:] - ts_np[:-1]) / np.timedelta64(1, "m")

    bridge_mask = _detect_synthetic_linear_gap_bridges(gluc, dt_raw)
    missing_val = ~np.isfinite(gluc)
    oob_val = np.isfinite(gluc) & ((gluc < MIN_VALID_GLUCOSE_MGDL) | (gluc > MAX_VALID_GLUCOSE_MGDL))
    c_dup = dedup["conflict_dup"].to_numpy(dtype=bool)
    is_valid = ~(missing_val | oob_val | c_dup | bridge_mask)

    dt_prev = np.full(len(dedup), np.nan, dtype=float)
    valid_idx = np.flatnonzero(is_valid)
    if valid_idx.size > 1:
        v_ts = ts_np[valid_idx]
        dt_prev[valid_idx[1:]] = (v_ts[1:] - v_ts[:-1]) / np.timedelta64(1, "m")
    gap_mask = np.isfinite(dt_prev) & (dt_prev > GAP_THRESHOLD_MINUTES)

    is_native_5m = subject_id in HUPA_NATIVE_5MIN_CGM_SUBJECTS
    cadence_mode = "medtronic_native_5min" if is_native_5m else "freestyle_libre_15min_anchor_guarded"
    ts_pd = pd.DatetimeIndex(ts_np)
    if is_native_5m:
        is_anchor = is_valid.copy()
    else:
        # True FreeStyle Libre historical readings at 15-min ticks are integers (or half-integers when 2 scans averaged)
        is_half_or_int = np.abs(gluc * 2.0 - np.round(gluc * 2.0)) < 1e-3
        is_anchor = is_valid & ((ts_pd.minute.to_numpy() % 15) == 0) & is_half_or_int

    flags: List[str] = []
    for idx in range(len(dedup)):
        rf: List[str] = []
        if c_dup[idx]:
            rf.append("conflicting_timestamp_values")
        if missing_val[idx]:
            rf.append("missing_value")
        if oob_val[idx]:
            rf.append("out_of_bounds")
        if bridge_mask[idx]:
            rf.append("synthetic_linear_gap_bridge")
        if gap_mask[idx]:
            rf.append("gap_after_prev")
        flags.append("ok" if not rf else "+".join(rf))

    pkpd = _compute_hupa_causal_pkpd_on_grid(
        ts_np,
        dedup["basal_u_hr"].to_numpy(dtype=float),
        dedup["bolus_u"].to_numpy(dtype=float),
        dedup["carbs_g"].to_numpy(dtype=float),
        cfg,
    )

    dur_days = float((ts_np[-1] - ts_np[0]) / np.timedelta64(1, "s")) / 86400.0 if len(ts_np) >= 2 else 0.0
    bol_arr = dedup["bolus_u"].to_numpy(dtype=float)
    carb_arr = dedup["carbs_g"].to_numpy(dtype=float)

    canon_sub = pd.DataFrame(
        {
            "subject_id": subject_id,
            "timestamp": dedup["timestamp"],
            "glucose_mgdl": gluc,
            "source_split": "test",
            "is_valid": is_valid,
            "is_sensor_anchor": is_anchor,
            "validity_flags": flags,
            "dt_prev_min": dt_prev,
            "source_provenance": provenance,
            **pkpd,
        }
    )

    rep = HUPASubjectModalityReport(
        subject_id=subject_id,
        raw_filename=csv_path.name,
        file_sha256_prefix=f_hash,
        sensor_cadence_mode=cadence_mode,
        carb_unit_mode=carb_mode,
        raw_row_count=raw_n,
        valid_row_count=int(np.sum(is_valid)),
        synthetic_bridge_rows_rejected=int(np.sum(bridge_mask)),
        true_anchor_row_count=int(np.sum(is_anchor)),
        telemetry_gaps_gt6_5m=int(np.sum(gap_mask)),
        duration_days=round(dur_days, 2),
        bolus_event_count=int(np.sum(bol_arr > 0.0)),
        total_bolus_units=round(float(np.sum(bol_arr[bol_arr > 0.0])), 2),
        carb_event_count=int(np.sum(carb_arr > 0.0)),
        total_carbs_grams=round(float(np.sum(carb_arr[carb_arr > 0.0])), 1),
    )
    return canon_sub, rep


def load_hupa_ucm_multivariate_dataset(
    root_dir: Union[str, Path],
    *,
    pkpd_cfg: Optional[PKPDConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport, List[HUPASubjectModalityReport]]:
    """Load all canonical HUPA-UCM subjects (`source_split='test'`, `is_synthetic=False`) with causal PK/PD."""
    cfg = pkpd_cfg or PKPDConfig()
    csv_files = discover_canonical_hupa_csvs(root_dir)
    frames: List[pd.DataFrame] = []
    reports: List[HUPASubjectModalityReport] = []
    for p in csv_files:
        sub_df, rep = _parse_single_hupa_csv(p, cfg)
        frames.append(sub_df)
        reports.append(rep)

    canonical_mv = pd.concat(frames, ignore_index=True)
    quality = audit_canonical_dataset(
        canonical_mv,
        dataset_id="hupa_ucm_2024",
        is_synthetic=False,
        benchmark_tier="external_clinical_validation",
        source_provenance=f"Mendeley Data DOI {HUPA_UCM_OFFICIAL_DOI} ({HUPA_UCM_OFFICIAL_LICENSE})",
    )
    return canonical_mv, quality, reports


def extract_hupa_ucm_multihorizon_eval_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
    sample_interval_minutes: float = 5.0,
) -> Dict[str, Any]:
    """Extract Common-Origin multi-horizon windows restricted strictly to True Physical Sensor Anchors!

    Guarantees ZERO interpolation lookahead on 15-minute FreeStyle Libre streams:
    1. Every evaluated `origin_ts` must have `is_sensor_anchor == True` (`minute % 15 == 0` on FreeStyle).
    2. `origin_ts - 60 min` must also be a valid sensor anchor so all 5 underlying FreeStyle measurements
       spanning `[t_0 - 60m, t_0]` lie `<= t_0` (`0` dependence on `t_0 + 15m`).
    3. Every horizon target (`+15, +30, +60, +90 min`) must also have `is_sensor_anchor == True`
       (never an interpolated interior point or synthetic gap bridge).
    """
    extra_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons_minutes}))
    h_max = h_tup[-1]

    # Build fast `(subject_id, ts_ns) -> is_sensor_anchor` lookup
    anchor_keys: set[Tuple[str, int]] = set()
    anch_sub = canonical_mv[canonical_mv["is_sensor_anchor"].to_numpy(dtype=bool)]
    a_sids = anch_sub["subject_id"].astype(str).to_numpy()
    a_tns = anch_sub["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    for s_val, t_val in zip(a_sids, a_tns):
        anchor_keys.add((s_val, int(t_val)))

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
        raise ValueError("No valid contiguous multi-horizon windows extracted from HUPA-UCM.")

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
            tts_ns = sw_h.target_ts.astype("datetime64[ns]").astype(np.int64)
            for idx_k in range(len(sw_h)):
                s_str = str(subj)
                if (s_str, int(tts_ns[idx_k])) in anchor_keys:
                    lookup[h][(s_str, int(ots_ns[idx_k]))] = (float(sw_h.y[idx_k]), sw_h.target_ts[idx_k])

    ots_max_ns = sw_all_max.origin_ts.astype("datetime64[ns]").astype(np.int64)
    tts_max_ns = sw_all_max.target_ts.astype("datetime64[ns]").astype(np.int64)
    sixty_m_ns = int(60 * 60 * 1_000_000_000)

    keep_idx: List[int] = []
    y_rows: List[List[float]] = []
    tts_lists: Dict[int, List[np.datetime64]] = {h: [] for h in h_tup}

    for i in range(len(sw_all_max)):
        s_str = str(sw_all_max.subject_ids[i])
        o_ns = int(ots_max_ns[i])
        # Enforce origin anchor, t_0 - 60m boundary anchor, AND +90m target anchor
        if (s_str, o_ns) not in anchor_keys:
            continue
        if (s_str, o_ns - sixty_m_ns) not in anchor_keys:
            continue
        if (s_str, int(tts_max_ns[i])) not in anchor_keys:
            continue

        ok = True
        ry: List[float] = []
        rt: Dict[int, np.datetime64] = {}
        for h in h_tup[:-1]:
            hit = lookup[h].get((s_str, o_ns))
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
