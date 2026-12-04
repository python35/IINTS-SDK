"""Chronological Hypoglycemia Episode & Refractory Alarm Stream Replay (`iints.forecasting.evaluation.episode_replay`).

Evaluates continuous time-ordered CGM forecasts the way a wearable receiver or sensor patch
actually operates in daily life (Battelino et al., *Diabetes Care* 2019 consensus episodes +
refractory alarm cooldown):

1. **Consensus Hypoglycemia Episode Extraction (`extract_hypoglycemia_episodes`)**:
   - Identifies contiguous `< 70 mg/dL` excursions (`>= 15 min` = 3 samples @ 5 min, or Level 2
     nadir `< 54 mg/dL`), merging brief recoveries `<= 30 min` within the same physiological event.
   - Marks episodes as `pre_emptable` when preceded by `>= 15 min` of euglycemia (`>= 70 mg/dL`)
     inside the same uninterrupted sensor segment.

2. **Leakage-Free Refractory Alarm Calibration & Replay (`calibrate_alarm_threshold`, `evaluate_episode_alarm_stream`)**:
   - Calibrates the risk threshold :math:`\\theta^*` **exclusively on `val_cal`** to respect a target
     false-alarm budget (`target_fa_per_day`, default `0.65` FA/day) with a `30 min` refractory cooldown.
   - Replays held-out `test` streams chronologically against **unperturbed ground-truth glucose**,
     quantifying:
     - `episode_recall_lt70_pct` & `episode_recall_lt54_pct`
     - `median_lead_time_min` (`[IQR25, IQR75]`) prior to `< 70 mg/dL` crossing
     - `false_alarms_per_day` & `nocturnal_false_alarms_per_night` (`23:00–06:00`)
     - `alarm_ppv_pct` (fraction of pre-emptive alarms followed by true `< 70 mg/dL` within `90 min`).

Pre-clinical research evaluation only (`clinical_use=False`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "HypoEpisode",
    "composite_multihorizon_hypo_risk",
    "linear_trend_hypo_risk",
    "extract_hypoglycemia_episodes",
    "calibrate_alarm_threshold",
    "evaluate_episode_alarm_stream",
    "inject_nocturnal_pisa_stream_events",
]


@dataclass(frozen=True)
class HypoEpisode:
    subject_id: str
    onset_ts: np.datetime64
    end_ts: np.datetime64
    duration_minutes: float
    nadir_mgdl: float
    is_level2_lt54: bool
    is_nocturnal: bool
    pre_emptable: bool


def composite_multihorizon_hypo_risk(q_traj_nh3: np.ndarray, *, threshold_mgdl: float = 70.0) -> np.ndarray:
    """Combine `+15m, +30m, +60m` 3-quantile hypo probabilities into a single causal warning score."""
    from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor

    n, n_h, _ = q_traj_nh3.shape
    p15 = MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_traj_nh3[:, 0, :], threshold_mgdl=threshold_mgdl)
    p30 = (
        MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_traj_nh3[:, min(1, n_h - 1), :], threshold_mgdl=threshold_mgdl)
        if n_h >= 2
        else p15
    )
    p60 = (
        MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_traj_nh3[:, min(2, n_h - 1), :], threshold_mgdl=threshold_mgdl)
        if n_h >= 3
        else p30
    )
    return np.maximum.reduce([p15, 0.90 * p30, 0.60 * p60])


def linear_trend_hypo_risk(X_window: np.ndarray, *, horizon_min: float = 30.0, sigma_mgdl: float = 14.0) -> np.ndarray:
    """Classic non-neural CGM linear rate-of-change extrapolation baseline (`G_t + h * dG/dt < 70`)."""
    from scipy.special import ndtr

    arr = np.asarray(X_window, dtype=np.float64)
    g = arr[:, :, 0] if arr.ndim == 3 else arr
    # Causal 10-minute smoothed velocity `(G_t - G_{t-10m}) / 10 min`
    vel_per_min = (g[:, -1] - g[:, -3]) / 10.0 if g.shape[1] >= 3 else np.zeros(len(g))
    proj = g[:, -1] + float(horizon_min) * vel_per_min
    return np.clip(ndtr((70.0 - proj) / max(2.0, float(sigma_mgdl))), 0.0, 1.0)


def _is_nocturnal_ts(ts_arr: np.ndarray) -> np.ndarray:
    dt = pd.DatetimeIndex(ts_arr)
    hr = dt.hour.to_numpy(dtype=np.int32)
    return (hr >= 23) | (hr < 6)


def extract_hypoglycemia_episodes(
    subject_ids: np.ndarray,
    origin_ts: np.ndarray,
    true_clean_g: np.ndarray,
    *,
    threshold_mgdl: float = 70.0,
    min_samples: int = 3,
    merge_gap_minutes: float = 30.0,
    max_segment_break_minutes: float = 20.0,
) -> List[HypoEpisode]:
    """Extract consensus `<70` and `<54 mg/dL` episodes along each subject's chronological timeline."""
    sids = np.asarray(subject_ids, dtype=object)
    ots = np.asarray(origin_ts, dtype="datetime64[ns]")
    g = np.asarray(true_clean_g, dtype=np.float64)
    episodes: List[HypoEpisode] = []

    max_break_ns = int(max_segment_break_minutes * 60.0 * 1e9)
    merge_ns = int(merge_gap_minutes * 60.0 * 1e9)

    for sid in sorted(set(sids.tolist())):
        idx = np.flatnonzero(sids == sid)
        if idx.size < min_samples:
            continue
        order = idx[np.argsort(ots[idx], kind="mergesort")]
        t_s = ots[order]
        g_s = g[order]
        t_ns = t_s.astype(np.int64)

        # Partition into uninterrupted sensor segments (`dt <= 20 min`)
        breaks = np.flatnonzero(np.diff(t_ns) > max_break_ns) + 1
        seg_starts = [0] + breaks.tolist()
        seg_ends = breaks.tolist() + [len(t_s)]

        for s0, s1 in zip(seg_starts, seg_ends):
            if s1 - s0 < min_samples:
                continue
            ts_seg = t_s[s0:s1]
            tns_seg = t_ns[s0:s1]
            g_seg = g_seg_raw = g_s[s0:s1]
            below = g_seg < float(threshold_mgdl)
            if not np.any(below):
                continue

            # Raw contiguous `< 70` runs inside segment
            raw_runs: List[Tuple[int, int]] = []
            in_run = False
            r_start = 0
            for k in range(len(below)):
                if below[k] and not in_run:
                    in_run = True
                    r_start = k
                elif not below[k] and in_run:
                    raw_runs.append((r_start, k - 1))
                    in_run = False
            if in_run:
                raw_runs.append((r_start, len(below) - 1))

            # Merge runs separated by `<= merge_gap_minutes`
            merged: List[Tuple[int, int]] = []
            for a, b in raw_runs:
                if merged and (tns_seg[a] - tns_seg[merged[-1][1]]) <= merge_ns:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))

            for a, b in merged:
                n_pts = b - a + 1
                nadir = float(np.min(g_seg_raw[a : b + 1]))
                if n_pts < min_samples and nadir >= 54.0:
                    continue
                dur_min = float((tns_seg[b] - tns_seg[a]) / (60.0 * 1e9)) + 5.0
                # Pre-emptable iff we have >= 3 euglycemic readings (`>= 15 min`) before `a` in this segment
                pre_ok = bool(a >= 3 and np.all(g_seg_raw[a - 3 : a] >= float(threshold_mgdl)))
                is_noc = bool(_is_nocturnal_ts(ts_seg[a : a + 1])[0])
                episodes.append(
                    HypoEpisode(
                        subject_id=str(sid),
                        onset_ts=ts_seg[a],
                        end_ts=ts_seg[b],
                        duration_minutes=dur_min,
                        nadir_mgdl=nadir,
                        is_level2_lt54=bool(nadir < 54.0),
                        is_nocturnal=is_noc,
                        pre_emptable=pre_ok,
                    )
                )
    return episodes


def evaluate_episode_alarm_stream(
    subject_ids: np.ndarray,
    origin_ts: np.ndarray,
    true_clean_g: np.ndarray,
    observed_current_g: np.ndarray,
    risk_scores: np.ndarray,
    *,
    alarm_threshold: float,
    cooldown_minutes: float = 30.0,
    max_warning_lead_minutes: float = 90.0,
    min_warning_lead_minutes: float = 5.0,
    hypo_threshold_mgdl: float = 70.0,
) -> Dict[str, Any]:
    """Replay causal refractory alarms along chronological streams and compute clinical episode metrics."""
    sids = np.asarray(subject_ids, dtype=object)
    ots = np.asarray(origin_ts, dtype="datetime64[ns]")
    g_true = np.asarray(true_clean_g, dtype=np.float64)
    g_obs = np.asarray(observed_current_g, dtype=np.float64)
    scores = np.asarray(risk_scores, dtype=np.float64)

    episodes = extract_hypoglycemia_episodes(sids, ots, g_true, threshold_mgdl=hypo_threshold_mgdl)
    pre_eps = [ep for ep in episodes if ep.pre_emptable]
    pre_l2 = [ep for ep in pre_eps if ep.is_level2_lt54]

    cooldown_ns = int(cooldown_minutes * 60.0 * 1e9)
    max_lead_ns = int(max_warning_lead_minutes * 60.0 * 1e9)
    min_lead_ns = int(min_warning_lead_minutes * 60.0 * 1e9)

    total_steps = len(ots)
    nocturnal_mask = _is_nocturnal_ts(ots)
    patient_days = max(1e-6, float(total_steps) * 5.0 / 1440.0)
    nocturnal_nights = max(1e-6, float(np.sum(nocturnal_mask)) * 5.0 / 420.0)  # 7-hour night equivalents

    alarms_by_subj: Dict[str, List[int]] = {}
    n_true_alarms = 0
    n_false_alarms = 0
    n_nocturnal_false_alarms = 0

    for sid in sorted(set(sids.tolist())):
        idx = np.flatnonzero(sids == sid)
        order = idx[np.argsort(ots[idx], kind="mergesort")]
        t_ns = ots[order].astype(np.int64)
        gt_s = g_true[order]
        go_s = g_obs[order]
        sc_s = scores[order]
        noc_s = nocturnal_mask[order]

        last_alarm_ns = -10**18
        subj_alarms: List[int] = []

        for k in range(len(order)):
            cur_ns = int(t_ns[k])
            # Pre-emptive warning fires when not already overtly <70 on clean truth (or when sensor compressed!)
            # and outside refractory cooldown.
            if (cur_ns - last_alarm_ns) < cooldown_ns:
                continue
            if gt_s[k] < hypo_threshold_mgdl:
                # Patient is already in true overt hypoglycemia (handled by immediate threshold alarm, not forecast)
                continue
            # Trigger strictly on the model's causal warning risk score >= calibrated threshold
            if sc_s[k] >= float(alarm_threshold):
                last_alarm_ns = cur_ns
                subj_alarms.append(cur_ns)
                # Check whether true clean glucose drops < 70 within (cur_ns, cur_ns + 90m]
                end_win = np.searchsorted(t_ns, cur_ns + max_lead_ns, side="right")
                future_true = gt_s[k + 1 : end_win]
                if future_true.size > 0 and np.any(future_true < hypo_threshold_mgdl):
                    n_true_alarms += 1
                else:
                    n_false_alarms += 1
                    if noc_s[k]:
                        n_nocturnal_false_alarms += 1

        alarms_by_subj[str(sid)] = subj_alarms

    # Score episode-level recall & pre-emptive warning lead time
    warned_lt70 = 0
    warned_lt54 = 0
    lead_times_min: List[float] = []

    for ep in pre_eps:
        onset_ns = int(ep.onset_ts.astype("datetime64[ns]").astype(np.int64))
        s_alarms = alarms_by_subj.get(ep.subject_id, [])
        matching = [a for a in s_alarms if (onset_ns - max_lead_ns) <= a <= (onset_ns - min_lead_ns)]
        if matching:
            warned_lt70 += 1
            if ep.is_level2_lt54:
                warned_lt54 += 1
            earliest_warn = min(matching)
            lead_times_min.append(float((onset_ns - earliest_warn) / (60.0 * 1e9)))

    tot_alarms = n_true_alarms + n_false_alarms
    lead_arr = np.asarray(lead_times_min, dtype=np.float64)
    return {
        "alarm_threshold": float(alarm_threshold),
        "patient_days": round(patient_days, 2),
        "nocturnal_nights": round(nocturnal_nights, 2),
        "n_preemptable_episodes_lt70": len(pre_eps),
        "n_preemptable_episodes_lt54": len(pre_l2),
        "episode_recall_lt70_pct": (100.0 * warned_lt70 / len(pre_eps)) if pre_eps else float("nan"),
        "episode_recall_lt54_pct": (100.0 * warned_lt54 / len(pre_l2)) if pre_l2 else float("nan"),
        "median_lead_time_min": float(np.median(lead_arr)) if lead_arr.size else 0.0,
        "iqr25_lead_time_min": float(np.quantile(lead_arr, 0.25)) if lead_arr.size else 0.0,
        "iqr75_lead_time_min": float(np.quantile(lead_arr, 0.75)) if lead_arr.size else 0.0,
        "false_alarms_per_day": float(n_false_alarms / patient_days),
        "nocturnal_false_alarms_per_night": float(n_nocturnal_false_alarms / nocturnal_nights),
        "total_alarms_per_day": float(tot_alarms / patient_days),
        "alarm_ppv_pct": (100.0 * n_true_alarms / tot_alarms) if tot_alarms > 0 else 0.0,
    }


def calibrate_alarm_threshold(
    subject_ids_cal: np.ndarray,
    origin_ts_cal: np.ndarray,
    true_clean_g_cal: np.ndarray,
    risk_scores_cal: np.ndarray,
    *,
    target_false_alarms_per_day: float = 0.65,
    cooldown_minutes: float = 30.0,
) -> float:
    """Select risk threshold strictly on `val_cal` achieving `<= target_false_alarms_per_day` with max recall."""
    grid = np.linspace(0.10, 0.92, 42)
    best_thr = 0.50
    best_rec = -1.0
    fallback_thr = 0.85
    min_fa_seen = float("inf")

    for thr in grid:
        res = evaluate_episode_alarm_stream(
            subject_ids_cal,
            origin_ts_cal,
            true_clean_g_cal,
            true_clean_g_cal,
            risk_scores_cal,
            alarm_threshold=float(thr),
            cooldown_minutes=cooldown_minutes,
        )
        fa = float(res["false_alarms_per_day"])
        rec = float(res["episode_recall_lt70_pct"]) if np.isfinite(res["episode_recall_lt70_pct"]) else 0.0
        if fa < min_fa_seen:
            min_fa_seen = fa
            fallback_thr = float(thr)
        if fa <= float(target_false_alarms_per_day) and rec >= best_rec:
            best_rec = rec
            best_thr = float(thr)

    return best_thr if best_rec >= 0.0 else fallback_thr


def inject_nocturnal_pisa_stream_events(
    X_clean: np.ndarray,
    subject_ids: np.ndarray,
    origin_ts: np.ndarray,
    *,
    events_per_night: float = 1.8,
    dip_mgdl: float = 32.0,
    seed: int = 42,
) -> np.ndarray:
    """Inject realistic stochastic nocturnal (`23:00–06:00`) PISA compression episodes along test streams."""
    rng = np.random.default_rng(seed)
    x_out = np.asarray(X_clean, dtype=np.float64).copy()
    sids = np.asarray(subject_ids, dtype=object)
    ots = np.asarray(origin_ts, dtype="datetime64[ns]")
    noc = _is_nocturnal_ts(ots)
    L = x_out.shape[1]
    # 20-min compression profile across stream time (`4` steps onset + `2` steps recovery)
    profile = np.array([0.30, 0.72, 1.00, 0.92, 0.45], dtype=np.float64)

    for sid in sorted(set(sids.tolist())):
        idx = np.flatnonzero(sids == sid)
        order = idx[np.argsort(ots[idx], kind="mergesort")]
        noc_s = noc[order]
        n_noc = int(np.sum(noc_s))
        if n_noc < 12:
            continue
        n_nights = max(1.0, n_noc * 5.0 / 420.0)
        n_events = max(1, int(round(events_per_night * n_nights)))
        cand_pos = np.flatnonzero(noc_s)
        # Space nocturnal compression events at least 18 steps (90 min) apart
        chosen: List[int] = []
        for pos in rng.permutation(cand_pos):
            p_int = int(pos)
            if p_int + len(profile) < len(order) and all(abs(p_int - c) >= 18 for c in chosen):
                chosen.append(p_int)
                if len(chosen) >= n_events:
                    break

        # Apply causal stream-consistent compression dip so sliding 12-step windows see the evolving dip!
        stream_delta = np.zeros(len(order), dtype=np.float64)
        for c_pos in chosen:
            amp = float(dip_mgdl) * float(rng.uniform(0.85, 1.20))
            stream_delta[c_pos : c_pos + len(profile)] -= amp * profile

        t_ns = ots[order].astype(np.int64)
        for k_local in range(len(order)):
            if np.all(stream_delta[max(0, k_local - L + 1) : k_local + 1] == 0.0):
                continue
            g_row_idx = order[k_local]
            cur_ns = t_ns[k_local]
            # Match lags `m = 0..L-1` (`t - 5*(L-1-m) min`) along the continuous stream
            for m_col in range(L):
                target_lag_ns = cur_ns - int((L - 1 - m_col) * 5 * 60 * 1_000_000_000)
                pos_lag = int(np.searchsorted(t_ns, target_lag_ns, side="left"))
                if 0 <= pos_lag < len(order) and abs(int(t_ns[pos_lag]) - target_lag_ns) <= int(90 * 1_000_000_000):
                    x_out[g_row_idx, m_col, 0] = np.clip(x_out[g_row_idx, m_col, 0] + stream_delta[pos_lag], 20.0, 600.0)

    return x_out
