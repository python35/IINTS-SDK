"""Strictly Causal Pharmacokinetic/Pharmacodynamic (PK/PD) Multivariate Adapter for OhioT1DM.

Extracts insulin delivery (`<basal>`, `<temp_basal>`, `<bolus>`) and carbohydrate
intake (`<meal>` + non-duplicate pump Bolus Wizard `bwz_carb_input`) from official
OhioT1DM XML files and maps them onto causal 5-minute physiological state channels:

1. **Net Active Insulin-on-Board (`iob_units`) & Subcutaneous Insulin Activity (`insulin_activity`):**
   Uses exact analytical two-compartment biexponential PK impulse response
   (Hovorka et al., *Physiol Meas* 2004; Wilinska et al., *JDST* 2010):
   .. math::
       a_I(\\Delta t) = \\frac{\\Delta t}{\\tau_I^2} e^{-\\Delta t / \\tau_I}, \\qquad
       S_I(\\Delta t) = \\left(1 + \\frac{\\Delta t}{\\tau_I}\\right) e^{-\\Delta t / \\tau_I}
   applied strictly over past delivery events :math:`t_{\\text{event}} \\le t` (zero lookahead!).
   Net basal deviations (`active_basal - train_median_basal`) are integrated alongside
   discrete boluses so temporary pump suspensions (`temp_basal = 0`) accurately produce
   causal negative basal IOB deficits.

2. **Active Carbohydrates-on-Board (`cob_grams`) & Gut Glucose Appearance (`carb_ra`):**
   Uses two-compartment gut absorption (:math:`\\tau_C = 40\\text{ min}`) strictly over
   past meals :math:`t_{\\text{meal}} \\le t`, deduplicating `<meal>` entries against
   simultaneous `<bolus bwz_carb_input="...">` entries within :math:`\\pm 20\\text{ min}`.

3. **Circadian Phase (`circadian_sin`, `circadian_cos`):**
   Exact smooth 24-hour harmonic encoding of time-of-day.

Anti-leakage guarantees:
- Tonic basal reference rate per subject is computed **exclusively on `train` events**.
- Feature standardization (`MultivariateChannelScaler`) fits **exclusively on `train_fit`**
  and leaves channel 0 (`glucose_mgdl`) in raw physical mg/dL units so neural models and
  ONNX/TensorRT graphs retain exact mg/dL delta anchors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from defusedxml import ElementTree as DET
import numpy as np
import pandas as pd

from iints.forecasting.data.ohio_adapter import (
    _infer_split_from_filename,
    audit_canonical_dataset,
    load_ohiot1dm_dataset,
)
from iints.forecasting.data.windows import (
    DataLeakageError,
    PartitionedWindowDataset,
    SplitWindows,
    _slice_split,
)
from iints.forecasting.schemas import DataQualityReport, WindowSpec

__all__ = [
    "PKPDConfig",
    "MultivariateChannelScaler",
    "load_ohiot1dm_multivariate_dataset",
    "build_multivariate_partitioned_windows",
]


@dataclass(frozen=True)
class PKPDConfig:
    tau_insulin_min: float = 55.0
    insulin_horizon_min: float = 360.0
    tau_carb_min: float = 40.0
    carb_horizon_min: float = 300.0
    bwz_dedup_window_min: float = 20.0


def _parse_ohio_ts(raw_ts: Optional[str]) -> Optional[pd.Timestamp]:
    if not raw_ts or not str(raw_ts).strip():
        return None
    ts = pd.to_datetime(str(raw_ts).strip(), format="%d-%m-%Y %H:%M:%S", errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(str(raw_ts).strip(), dayfirst=True, errors="coerce")
    return None if pd.isna(ts) else ts


def _parse_subject_events_from_xml(xml_path: Path) -> Tuple[str, str, Dict[str, List[Dict[str, object]]]]:
    split = _infer_split_from_filename(xml_path)
    if split not in {"train", "test"}:
        raise ValueError(f"Cannot determine train/test split for {xml_path.name}")
    root = DET.parse(str(xml_path)).getroot()
    assert root is not None
    sid = str(root.attrib.get("id") or "").strip()
    if not sid:
        m = re.match(r"^(\d{3})", xml_path.name)
        sid = m.group(1) if m else xml_path.stem

    events: Dict[str, List[Dict[str, object]]] = {
        "basal": [],
        "temp_basal": [],
        "bolus": [],
        "meal": [],
    }

    b_node = root.find("basal")
    if b_node is not None:
        for ev in b_node.findall("event"):
            ts = _parse_ohio_ts(ev.attrib.get("ts"))
            val = pd.to_numeric(ev.attrib.get("value"), errors="coerce")
            if ts is not None and np.isfinite(val):
                events["basal"].append({"ts": ts, "rate_u_hr": float(val), "split": split})

    tb_node = root.find("temp_basal")
    if tb_node is not None:
        for ev in tb_node.findall("event"):
            t0 = _parse_ohio_ts(ev.attrib.get("ts_begin"))
            t1 = _parse_ohio_ts(ev.attrib.get("ts_end"))
            val = pd.to_numeric(ev.attrib.get("value"), errors="coerce")
            if t0 is not None and t1 is not None and t1 >= t0 and np.isfinite(val):
                events["temp_basal"].append({"t0": t0, "t1": t1, "rate_u_hr": float(val), "split": split})

    bol_node = root.find("bolus")
    if bol_node is not None:
        for ev in bol_node.findall("event"):
            t0 = _parse_ohio_ts(ev.attrib.get("ts_begin"))
            t1 = _parse_ohio_ts(ev.attrib.get("ts_end")) or t0
            dose = pd.to_numeric(ev.attrib.get("dose"), errors="coerce")
            bwz_carbs = pd.to_numeric(ev.attrib.get("bwz_carb_input"), errors="coerce")
            if t0 is not None and np.isfinite(dose):
                events["bolus"].append(
                    {
                        "t0": t0,
                        "t1": t1 if (t1 is not None and t1 >= t0) else t0,
                        "dose_u": max(0.0, float(dose)),
                        "bwz_carbs_g": max(0.0, float(bwz_carbs)) if np.isfinite(bwz_carbs) else 0.0,
                        "split": split,
                    }
                )

    meal_node = root.find("meal")
    if meal_node is not None:
        for ev in meal_node.findall("event"):
            ts = _parse_ohio_ts(ev.attrib.get("ts"))
            carbs = pd.to_numeric(ev.attrib.get("carbs"), errors="coerce")
            if ts is not None and np.isfinite(carbs) and float(carbs) > 0.0:
                events["meal"].append({"ts": ts, "carbs_g": float(carbs), "split": split})

    return sid, split, events


def _compute_subject_causal_pkpd_on_grid(
    cgm_ts: np.ndarray,
    events: Dict[str, List[Dict[str, object]]],
    cfg: PKPDConfig,
    *,
    train_fit_cutoff_ns: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate strictly causal IOB, Insulin Activity, COB, Carb Ra & Circadian channels at `cgm_ts`."""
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

    # Build a 5-minute causal simulation lattice covering [min_ts - 6h, max_ts]
    t_start = cgm_ts[0] - np.timedelta64(int(cfg.insulin_horizon_min), "m")
    t_end = cgm_ts[-1]
    n_grid = int(np.floor((t_end - t_start) / np.timedelta64(5, "m"))) + 2
    grid_ts = t_start + np.arange(n_grid, dtype=np.int64) * np.timedelta64(5, "m")
    grid_ns = grid_ts.astype("datetime64[ns]").astype(np.int64)

    # 1. Active Basal Rate on 5-min grid (Zero-Order Hold strictly from past basal changes <= grid_ts)
    basals: List[Dict[str, Any]] = sorted(events["basal"], key=lambda d: str(d["ts"]))
    if train_fit_cutoff_ns is not None:
        train_basal_rates = [
            float(b["rate_u_hr"])
            for b in basals
            if b["split"] == "train" and int(pd.Timestamp(b["ts"]).value) <= train_fit_cutoff_ns
        ]
    else:
        train_basal_rates = [float(b["rate_u_hr"]) for b in basals if b["split"] == "train"]
    if not train_basal_rates:
        train_basal_rates = [float(b["rate_u_hr"]) for b in basals if b["split"] == "train"]
    tonic_basal_u_hr = float(np.median(train_basal_rates)) if train_basal_rates else (
        float(basals[0]["rate_u_hr"]) if basals else 0.8
    )

    active_basal = np.full(n_grid, tonic_basal_u_hr, dtype=np.float64)
    for b in basals:
        b_ns = int(pd.Timestamp(b["ts"]).value)  # type: ignore[arg-type]
        idx0 = int(np.searchsorted(grid_ns, b_ns, side="left"))
        if idx0 < n_grid:
            active_basal[idx0:] = float(b["rate_u_hr"])  # type: ignore[arg-type]

    # Apply temporary basal overrides causally over [t0, t1]
    for tb in sorted(events["temp_basal"], key=lambda d: d["t0"]):  # type: ignore[arg-type,return-value]
        t0_ns = int(pd.Timestamp(tb["t0"]).value)  # type: ignore[arg-type]
        t1_ns = int(pd.Timestamp(tb["t1"]).value)  # type: ignore[arg-type]
        i0 = int(np.searchsorted(grid_ns, t0_ns, side="left"))
        i1 = int(np.searchsorted(grid_ns, t1_ns, side="right"))
        if i0 < n_grid and i1 > i0:
            active_basal[i0 : min(n_grid, i1)] = float(tb["rate_u_hr"])  # type: ignore[arg-type]

    # Net 5-minute insulin impulse relative to subject's tonic train_fit basal (Units per 5-min bin)
    insulin_impulses_u = (active_basal - tonic_basal_u_hr) * (5.0 / 60.0)

    # Add discrete & extended square-wave boluses strictly at causal bin >= bolus timestamp
    carb_candidates: List[Tuple[int, int, float]] = []  # (ts_ns, priority: 0=meal / 1=bwz, carbs_g)
    for m in events["meal"]:
        m_ns = int(pd.Timestamp(m["ts"]).value)  # type: ignore[arg-type]
        carb_candidates.append((m_ns, 0, float(m["carbs_g"])))  # type: ignore[arg-type]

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
            # Extended dual/square-wave bolus spread causally across bins in [t0, t1]
            i0 = int(np.searchsorted(grid_ns, t0_ns, side="left"))
            i1 = max(i0 + 1, int(np.searchsorted(grid_ns, t1_ns, side="right")))
            bins = min(n_grid, i1) - i0
            if i0 < n_grid and bins > 0:
                insulin_impulses_u[i0 : min(n_grid, i1)] += dose / float(bins)

        bwz_c = float(bol["bwz_carbs_g"])  # type: ignore[arg-type]
        if bwz_c > 0.0:
            carb_candidates.append((t0_ns, 1, bwz_c))

    # Strictly causal backward-only carbohydrate deduplication:
    # An entry at `t_c` is suppressed ONLY if an earlier/simultaneous entry in `[t_c - 20m, t_c]`
    # was already accepted — future `<meal>` or `<bolus>` logs NEVER alter past COB/Carb-Ra!
    carb_candidates.sort(key=lambda item: (item[0], item[1]))
    meal_impulses = np.zeros(n_grid, dtype=np.float64)
    last_accepted_carb_ns: Optional[int] = None
    for c_ns, _prio, carbs_g in carb_candidates:
        if last_accepted_carb_ns is not None and (c_ns - last_accepted_carb_ns) <= dedup_ns:
            continue
        last_accepted_carb_ns = c_ns
        idx_c = int(np.searchsorted(grid_ns, c_ns, side="left"))
        if 0 <= idx_c < n_grid:
            meal_impulses[idx_c] += carbs_g

    # 2. Causal Discrete Convolution with Analytical Biexponential Kernels (lags >= 0 ONLY!)
    k_ins = int(round(cfg.insulin_horizon_min / 5.0)) + 1
    lags_i = np.arange(k_ins, dtype=np.float64) * 5.0
    tau_i = float(cfg.tau_insulin_min)
    s_i_kernel = (1.0 + lags_i / tau_i) * np.exp(-lags_i / tau_i)
    a_i_kernel = (lags_i / (tau_i * tau_i)) * np.exp(-lags_i / tau_i) * 5.0  # scaled to U per 5m

    k_carb = int(round(cfg.carb_horizon_min / 5.0)) + 1
    lags_c = np.arange(k_carb, dtype=np.float64) * 5.0
    tau_c = float(cfg.tau_carb_min)
    s_c_kernel = (1.0 + lags_c / tau_c) * np.exp(-lags_c / tau_c)
    a_c_kernel = (lags_c / (tau_c * tau_c)) * np.exp(-lags_c / tau_c) * 5.0  # grams absorbed per 5m

    # np.convolve(..., mode='full')[:n_grid] is strictly causal because kernel[0..K] has non-negative lags!
    grid_iob = np.convolve(insulin_impulses_u, s_i_kernel, mode="full")[:n_grid]
    grid_iact = np.convolve(insulin_impulses_u, a_i_kernel, mode="full")[:n_grid]
    grid_cob = np.convolve(meal_impulses, s_c_kernel, mode="full")[:n_grid]
    grid_cra = np.convolve(meal_impulses, a_c_kernel, mode="full")[:n_grid]

    # Sample causally at each CGM timestamp using last completed/simultaneous grid index (side='right' - 1)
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


def load_ohiot1dm_multivariate_dataset(
    root_dir: Union[str, Path],
    *,
    pkpd_cfg: Optional[PKPDConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """Load canonical OhioT1DM DataFrame augmented with strictly causal PK/PD & circadian channels."""
    canonical, report = load_ohiot1dm_dataset(root_dir)
    cfg = pkpd_cfg or PKPDConfig()
    root = Path(root_dir)
    xml_files = sorted(root.rglob("*.xml"))

    subj_events: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for xf in xml_files:
        sid, _sp, evs = _parse_subject_events_from_xml(xf)
        if sid not in subj_events:
            subj_events[sid] = {"basal": [], "temp_basal": [], "bolus": [], "meal": []}
        for k in subj_events[sid]:
            subj_events[sid][k].extend(evs[k])

    aug_frames: List[pd.DataFrame] = []
    for grp_sid, s_df in canonical.groupby("subject_id", sort=False):
        s_ord = s_df.sort_values("timestamp").reset_index(drop=True)
        valid_ts_mask = s_ord["timestamp"].notna().to_numpy(dtype=bool)
        for col in ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos"):
            s_ord[col] = 0.0
        if np.any(valid_ts_mask):
            ts_arr = s_ord.loc[valid_ts_mask, "timestamp"].to_numpy(dtype="datetime64[ns]")
            tr_ts = s_ord.loc[valid_ts_mask & (s_ord["source_split"] == "train"), "timestamp"].to_numpy(dtype="datetime64[ns]")
            tf_cut_ns: Optional[int] = None
            if tr_ts.size >= 4:
                cut_pos = max(0, min(tr_ts.size - 1, int(np.floor(tr_ts.size * 0.85)) - 1))
                tf_cut_ns = int(tr_ts[cut_pos].astype("datetime64[ns]").astype(np.int64))
            evs = subj_events.get(str(grp_sid), {"basal": [], "temp_basal": [], "bolus": [], "meal": []})
            ch_dict = _compute_subject_causal_pkpd_on_grid(ts_arr, evs, cfg, train_fit_cutoff_ns=tf_cut_ns)
            for col, vals in ch_dict.items():
                s_ord.loc[valid_ts_mask, col] = vals
        aug_frames.append(s_ord)

    full_df = pd.concat(aug_frames, ignore_index=True)
    # Re-audit to guarantee identical integrity checks
    _ = audit_canonical_dataset(
        full_df,
        dataset_id=report.dataset_id,
        is_synthetic=report.is_synthetic,
        benchmark_tier=report.benchmark_tier,
        source_provenance=report.source_provenance,
    )
    return full_df, report


class MultivariateChannelScaler:
    """Standardize exogenous channels `1..C-1` strictly on `train_fit`, preserving raw mg/dL in channel `0`."""

    def __init__(self) -> None:
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "MultivariateChannelScaler":
        arr = np.asarray(X_train, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[2] < 1:
            raise ValueError(f"Expected 3D [N, L, C] array, got {arr.shape}")
        if arr.shape[2] == 1:
            self.means_ = np.empty(0, dtype=np.float64)
            self.stds_ = np.empty(0, dtype=np.float64)
            return self
        exo = arr[:, :, 1:].reshape(-1, arr.shape[2] - 1)
        self.means_ = np.mean(exo, axis=0)
        raw_std = np.std(exo, axis=0)
        self.stds_ = np.where(raw_std > 1e-6, raw_std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64).copy()
        if arr.ndim != 3 or self.means_ is None or self.stds_ is None:
            raise RuntimeError("MultivariateChannelScaler must be fitted on 3D train_fit windows first.")
        if arr.shape[2] > 1:
            arr[:, :, 1:] = (arr[:, :, 1:] - self.means_[None, None, :]) / self.stds_[None, None, :]
        return arr


def _extract_multivariate_stream_windows(
    stream_df: pd.DataFrame,
    subject_id: str,
    spec: WindowSpec,
    extra_columns: Sequence[str],
) -> SplitWindows:
    L = spec.input_length
    C = 1 + len(extra_columns)
    is_secondary_dup = stream_df["validity_flags"].astype(str).apply(
        lambda s: "duplicate_timestamp" in s.split("+")
    )
    ordered = (
        stream_df[stream_df["timestamp"].notna() & ~is_secondary_dup]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    if len(ordered) <= L:
        return SplitWindows(
            X=np.empty((0, L, C), dtype=float),
            y=np.empty((0,), dtype=float),
            subject_ids=np.empty((0,), dtype=object),
            window_start_ts=np.empty((0,), dtype="datetime64[ns]"),
            origin_ts=np.empty((0,), dtype="datetime64[ns]"),
            target_ts=np.empty((0,), dtype="datetime64[ns]"),
        )

    ts = ordered["timestamp"].to_numpy(dtype="datetime64[ns]")
    g = ordered["glucose_mgdl"].to_numpy(dtype=float)
    mat_cols = [g] + [ordered[col].to_numpy(dtype=float) for col in extra_columns]
    feat_mat = np.stack(mat_cols, axis=1)  # (N_rows, C)
    row_valid = ordered["is_valid"].to_numpy(dtype=bool) & np.all(np.isfinite(feat_mat), axis=1)
    t_min = (ts - ts[0]) / np.timedelta64(1, "m")

    min_step = spec.sample_interval_minutes - spec.step_tolerance_minutes
    max_step = spec.sample_interval_minutes + spec.step_tolerance_minutes
    expected_span = spec.elapsed_span_minutes
    span_tol = float(spec.max_span_drift_minutes)

    step_diffs = np.diff(t_min)
    step_ok = (step_diffs >= min_step) & (step_diffs <= max_step)
    bad_steps_prefix = np.concatenate([[0], np.cumsum(~step_ok)])
    bad_rows_prefix = np.concatenate([[0], np.cumsum(~row_valid)])

    h_min = float(spec.prediction_horizon_minutes)
    t_tol = float(spec.target_tolerance_minutes)

    xs: List[np.ndarray] = []
    ys: List[float] = []
    w_starts: List[np.datetime64] = []
    origins: List[np.datetime64] = []
    targets: List[np.datetime64] = []

    n = len(g)
    for i in range(L - 1, n - 1):
        start_i = i - L + 1
        if bad_rows_prefix[i + 1] - bad_rows_prefix[start_i] > 0:
            continue
        if bad_steps_prefix[i] - bad_steps_prefix[start_i] > 0:
            continue
        if abs((t_min[i] - t_min[start_i]) - expected_span) > span_tol + 1e-9:
            continue

        desired_target_min = t_min[i] + h_min
        lo = max(i + 1, int(np.searchsorted(t_min, desired_target_min - t_tol - 1e-9, side="left")))
        hi = int(np.searchsorted(t_min, desired_target_min + t_tol + 1e-9, side="right"))
        best_r = -1
        best_err = t_tol + 1.0
        for cand in range(lo, hi):
            if not row_valid[cand]:
                continue
            err = abs(t_min[cand] - desired_target_min)
            if err <= t_tol + 1e-9 and err < best_err:
                best_err = err
                best_r = cand
        if best_r < 0:
            continue

        xs.append(feat_mat[start_i : i + 1, :].copy())
        ys.append(float(g[best_r]))
        w_starts.append(ts[start_i])
        origins.append(ts[i])
        targets.append(ts[best_r])

    if not ys:
        return SplitWindows(
            X=np.empty((0, L, C), dtype=float),
            y=np.empty((0,), dtype=float),
            subject_ids=np.empty((0,), dtype=object),
            window_start_ts=np.empty((0,), dtype="datetime64[ns]"),
            origin_ts=np.empty((0,), dtype="datetime64[ns]"),
            target_ts=np.empty((0,), dtype="datetime64[ns]"),
        )

    return SplitWindows(
        X=np.stack(xs, axis=0),
        y=np.asarray(ys, dtype=float),
        subject_ids=np.full(len(ys), str(subject_id), dtype=object),
        window_start_ts=np.asarray(w_starts, dtype="datetime64[ns]"),
        origin_ts=np.asarray(origins, dtype="datetime64[ns]"),
        target_ts=np.asarray(targets, dtype="datetime64[ns]"),
    )


def _concat_mv_splits(parts: List[SplitWindows], L: int, C: int) -> SplitWindows:
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return SplitWindows(
            X=np.empty((0, L, C), dtype=float),
            y=np.empty((0,), dtype=float),
            subject_ids=np.empty((0,), dtype=object),
            window_start_ts=np.empty((0,), dtype="datetime64[ns]"),
            origin_ts=np.empty((0,), dtype="datetime64[ns]"),
            target_ts=np.empty((0,), dtype="datetime64[ns]"),
        )
    return SplitWindows(
        X=np.concatenate([p.X for p in non_empty], axis=0),
        y=np.concatenate([p.y for p in non_empty]),
        subject_ids=np.concatenate([p.subject_ids for p in non_empty]),
        window_start_ts=np.concatenate([p.window_start_ts for p in non_empty]),
        origin_ts=np.concatenate([p.origin_ts for p in non_empty]),
        target_ts=np.concatenate([p.target_ts for p in non_empty]),
    )


def build_multivariate_partitioned_windows(
    canonical_mv: pd.DataFrame,
    extra_columns: Sequence[str],
    spec: Optional[WindowSpec] = None,
    *,
    standardize_exogenous: bool = True,
) -> Tuple[PartitionedWindowDataset, MultivariateChannelScaler]:
    """Build embargoed `(N, L, 1 + len(extra_columns))` splits with train-only exogenous scaling."""
    wspec = spec or WindowSpec()
    L = wspec.input_length
    C = 1 + len(extra_columns)

    valid_ts_df = canonical_mv[canonical_mv["timestamp"].notna()]
    for subj, s_grp in valid_ts_df.groupby("subject_id", sort=True):
        tr_sub = s_grp[s_grp["source_split"] == "train"]["timestamp"]
        te_sub = s_grp[s_grp["source_split"] == "test"]["timestamp"]
        if not tr_sub.empty and not te_sub.empty and te_sub.min() <= tr_sub.max():
            raise DataLeakageError(f"Cross-split temporal overlap for subject '{subj}'.")

    train_fit_parts: List[SplitWindows] = []
    val_parts: List[SplitWindows] = []
    test_parts: List[SplitWindows] = []
    purged_total = 0

    for grp_key, grp in canonical_mv.groupby(["subject_id", "source_split"], sort=True):
        subj_key, split = grp_key if isinstance(grp_key, tuple) else (grp_key, "train")
        sw = _extract_multivariate_stream_windows(grp, str(subj_key), wspec, extra_columns)
        if len(sw) == 0:
            continue
        if split == "test":
            test_parts.append(sw)
        elif split == "train":
            n_w = len(sw)
            cut_idx = max(1, int(np.floor(n_w * (1.0 - wspec.validation_fraction))))
            if cut_idx >= n_w:
                train_fit_parts.append(sw)
                continue
            cutoff_target_ts = sw.target_ts[cut_idx - 1]
            is_train_fit = sw.target_ts <= cutoff_target_ts
            max_train_target = sw.target_ts[is_train_fit].max()
            is_val = sw.window_start_ts > max_train_target
            purged_total += int(np.sum(~is_train_fit & ~is_val))
            if np.any(is_train_fit):
                train_fit_parts.append(_slice_split(sw, is_train_fit))
            if np.any(is_val):
                val_parts.append(_slice_split(sw, is_val))

    tr_sw = _concat_mv_splits(train_fit_parts, L, C)
    va_sw = _concat_mv_splits(val_parts, L, C)
    te_sw = _concat_mv_splits(test_parts, L, C)

    scaler = MultivariateChannelScaler().fit(tr_sw.X)
    if standardize_exogenous and C > 1:
        tr_sw = SplitWindows(scaler.transform(tr_sw.X), tr_sw.y, tr_sw.subject_ids, tr_sw.window_start_ts, tr_sw.origin_ts, tr_sw.target_ts)
        if len(va_sw) > 0:
            va_sw = SplitWindows(scaler.transform(va_sw.X), va_sw.y, va_sw.subject_ids, va_sw.window_start_ts, va_sw.origin_ts, va_sw.target_ts)
        if len(te_sw) > 0:
            te_sw = SplitWindows(scaler.transform(te_sw.X), te_sw.y, te_sw.subject_ids, te_sw.window_start_ts, te_sw.origin_ts, te_sw.target_ts)

    return (
        PartitionedWindowDataset(
            spec=wspec,
            train_fit=tr_sw,
            val=va_sw,
            test=te_sw,
            embargo_purged_count=purged_total,
        ),
        scaler,
    )
