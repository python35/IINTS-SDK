"""Distribution-free, heteroscedastic, Mondrian & Lag-Safe Adaptive Conformal Inference (`iints.forecasting.conformal`).

Implements five mathematically rigorous Prediction Interval (`PI`) calibrators
strictly separated from parameter/metric Confidence Intervals (`CI`):

1. ``symmetric_rate``:
   Standard rate-scaled split conformal (Vovk et al., 2005; Lei et al., *JASA* 2018).
2. ``asymmetric_level_rate``:
   Signed two-sided split conformal with dual glucose-level & velocity heteroscedastic
   scaling :math:`\\sigma(x) = (G_t / 120)^\\beta (1 + \\gamma |\\nabla G_t| / s_{\\text{rate}})`,
   capturing the right-skewed log-normal tail of blood glucose.
3. ``mondrian_origin_asymmetric``:
   Causal Origin-Regime Mondrian split conformal (Romano, Sesia & Candès, *NeurIPS* 2019),
   conditioning finite-sample signed quantiles strictly on the **causal origin state**
   :math:`m(x_t) \\in \\{G_t < 100,\\; [100, 180],\\; G_t > 180\\}` (never on unknown future :math:`y_{t+h}`).
4. ``mondrian_causal_aci``:
   Combines Causal Mondrian Asymmetric Conformal with **Lag-Safe Per-Participant Adaptive
   Conformal Inference (ACI)** (Gibbs & Candès, *NeurIPS* 2021). Updates each participant's
   effective miscoverage :math:`\\alpha_{s,t}` online **exclusively from past forecasts whose
   target timestamp has strictly elapsed** (:math:`\\text{target\\_ts}_j \\le \\text{origin\\_ts}_k`),
   guaranteeing zero lookahead across forecast horizon :math:`h`.
5. ``mondrian_hypo_protected_aci``:
   Risk-Asymmetric Decoupled Two-Tail Lag-Safe Causal ACI inspired by Kovatchev's glycemic
   risk asymmetry. Allocates :math:`\\alpha_{\\text{lo}}^* = \\rho \\alpha` (default :math:`\\rho = 0.25`,
   so :math:`2.5\\%` lower-tail budget at :math:`\\text{PI}_{90}`) and :math:`\\alpha_{\\text{hi}}^* = (1-\\rho)\\alpha`
   (:math:`7.5\\%` upper-tail budget), regulating lower-tail hypoglycemic misses and upper-tail
   hyperglycemic misses independently per participant with strict lag-safe feedback.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Literal, Optional, Tuple

import numpy as np

from iints.analysis.glycemic_math import winkler_interval_score

__all__ = [
    "ConformalMethod",
    "CausalConformalCalibrator",
    "LagSafeCQRCalibrator",
    "evaluate_interval_calibration",
]

ConformalMethod = Literal[
    "symmetric_rate",
    "asymmetric_level_rate",
    "mondrian_origin_asymmetric",
    "mondrian_causal_aci",
    "mondrian_hypo_protected_aci",
]


def _extract_origin_and_rate(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(X, dtype=np.float64)
    g = arr[:, :, 0] if arr.ndim == 3 else arr
    g_last = g[:, -1]
    if g.shape[1] < 2:
        return g_last, np.zeros(len(g), dtype=np.float64)
    k = min(3, g.shape[1] - 1)
    recent_jump = np.abs(g[:, -1] - g[:, -1 - k]) / float(k)
    return g_last, recent_jump


def _causal_origin_stratum(g_last: np.ndarray) -> np.ndarray:
    """Assign each window causally at origin t_0 to 0 (<100), 1 ([100, 180]), or 2 (>180 mg/dL)."""
    return np.where(g_last < 100.0, 0, np.where(g_last <= 180.0, 1, 2)).astype(int)


def _finite_sample_signed_quantiles(scores: np.ndarray, alpha_eff: float) -> Tuple[float, float]:
    """Exact finite-sample equal-tail signed quantiles (q_lo <= 0 <= q_hi typically) at miscoverage alpha_eff."""
    a = float(np.clip(alpha_eff, 0.002, 0.90))
    return _finite_sample_split_tail_quantiles(scores, 0.5 * a, 0.5 * a)


def _finite_sample_split_tail_quantiles(
    scores: np.ndarray,
    alpha_lo: float,
    alpha_hi: float,
    *,
    assume_sorted: bool = False,
) -> Tuple[float, float]:
    """Exact finite-sample asymmetric signed quantiles at lower/upper miscoverages (alpha_lo, alpha_hi)."""
    n = int(scores.size)
    if n == 0:
        return -30.0, 30.0
    a_lo = float(np.clip(alpha_lo, 0.001, 0.45))
    a_hi = float(np.clip(alpha_hi, 0.001, 0.45))
    p_hi = min(1.0, float(np.ceil((n + 1) * (1.0 - a_hi))) / float(n))
    p_lo = max(0.0, float(np.floor((n + 1) * a_lo)) / float(n))
    if assume_sorted:
        idx_lo = max(0, min(n - 1, int(np.floor(p_lo * (n - 1)))))
        idx_hi = max(0, min(n - 1, int(np.ceil(p_hi * (n - 1)))))
        return float(scores[idx_lo]), float(scores[idx_hi])
    q_lo = float(np.quantile(scores, p_lo, method="lower"))
    q_hi = float(np.quantile(scores, p_hi, method="higher"))
    return q_lo, q_hi


@dataclass
class CausalConformalCalibrator:
    """Unified causal conformal calibrator supporting symmetric, asymmetric, Mondrian, and Lag-Safe ACI."""

    method: ConformalMethod = "mondrian_causal_aci"
    alpha: float = 0.10
    gamma_rate: float = 0.25
    beta_level: float = 0.35
    aci_step_size: float = 0.015
    min_stratum_samples: int = 60
    lower_alpha_share: Optional[float] = None

    rate_ref: float = 5.0
    q_sym: float = 30.0
    pooled_signed_scores: Optional[np.ndarray] = None
    stratum_signed_scores: Optional[Dict[int, np.ndarray]] = None
    subject_initial_alpha: Optional[Dict[str, float]] = None
    subject_initial_split_alpha: Optional[Dict[str, Tuple[float, float]]] = None

    def _effective_lower_share(self) -> float:
        if self.lower_alpha_share is not None:
            rho = float(self.lower_alpha_share)
            if not (0.05 <= rho <= 0.95):
                raise ValueError("lower_alpha_share must lie in [0.05, 0.95].")
            return rho
        return 0.25 if self.method == "mondrian_hypo_protected_aci" else 0.50

    def _scale(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        g_last, recent_jump = _extract_origin_and_rate(X)
        vel_factor = 1.0 + float(self.gamma_rate) * (recent_jump / max(1e-6, float(self.rate_ref)))
        if self.method == "symmetric_rate":
            return g_last, vel_factor
        lvl_factor = np.power(np.clip(g_last, 50.0, 350.0) / 120.0, float(self.beta_level))
        return g_last, lvl_factor * vel_factor

    def fit(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        pred_cal: np.ndarray,
        *,
        subject_ids: Optional[np.ndarray] = None,
        origin_ts: Optional[np.ndarray] = None,
        target_ts: Optional[np.ndarray] = None,
    ) -> "CausalConformalCalibrator":
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1).")
        rho = self._effective_lower_share()
        x_arr = np.asarray(X_cal, dtype=np.float64)
        y_arr = np.asarray(y_cal, dtype=np.float64).ravel()
        p_arr = np.asarray(pred_cal, dtype=np.float64).ravel()
        n = int(y_arr.size)
        if n == 0 or len(x_arr) != n or len(p_arr) != n:
            raise ValueError("CausalConformalCalibrator.fit requires matching non-empty X_cal, y_cal, pred_cal.")

        g = x_arr[:, :, 0] if x_arr.ndim == 3 else x_arr
        self.rate_ref = float(max(1.0, np.median(np.abs(np.diff(g, axis=1))))) if g.shape[1] >= 2 else 5.0
        g_last, sigma = self._scale(x_arr)

        if self.method == "symmetric_rate":
            abs_scores = np.abs(y_arr - p_arr) / sigma
            lvl = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha))) / float(n))
            self.q_sym = float(np.quantile(abs_scores, lvl, method="higher"))
            return self

        signed = (y_arr - p_arr) / sigma
        self.pooled_signed_scores = np.sort(signed)
        self.stratum_signed_scores = {}

        if self.method in (
            "mondrian_origin_asymmetric",
            "mondrian_causal_aci",
            "mondrian_hypo_protected_aci",
        ):
            strata = _causal_origin_stratum(g_last)
            for m_id in (0, 1, 2):
                sub_s = signed[strata == m_id]
                if sub_s.size >= self.min_stratum_samples:
                    self.stratum_signed_scores[m_id] = np.sort(sub_s)

        self.subject_initial_alpha = {}
        self.subject_initial_split_alpha = {}
        if (
            self.method == "mondrian_causal_aci"
            and subject_ids is not None
            and origin_ts is not None
            and target_ts is not None
        ):
            # Warm-start per-subject effective alpha_s causally on val_cal (strictly lag-safe!)
            sids = np.asarray(subject_ids, dtype=object)
            ots = np.asarray(origin_ts, dtype="datetime64[ns]")
            tts = np.asarray(target_ts, dtype="datetime64[ns]")
            for sid in sorted(set(sids.tolist())):
                mask = sids == sid
                idx = np.flatnonzero(mask)
                order = idx[np.argsort(ots[idx], kind="mergesort")]
                alpha_cur = float(self.alpha)
                pending: Deque[Tuple[np.datetime64, float]] = deque()
                for j in order:
                    cur_o = ots[j]
                    while pending and pending[0][0] <= cur_o:
                        _, err_j = pending.popleft()
                        alpha_cur = float(
                            np.clip(alpha_cur + self.aci_step_size * (self.alpha - err_j), 0.01, 0.30)
                        )
                    m_j = int(_causal_origin_stratum(g_last[j : j + 1])[0])
                    q_lo, q_hi = self._quantiles_for(m_j, alpha_cur)
                    lo_j = min(p_arr[j], max(20.0, p_arr[j] + q_lo * sigma[j]))
                    hi_j = max(p_arr[j], p_arr[j] + q_hi * sigma[j])
                    miss = 0.0 if (lo_j <= y_arr[j] <= hi_j) else 1.0
                    pending.append((tts[j], miss))
                # Flush remaining val_cal targets that occur strictly before test starts
                while pending:
                    _, err_j = pending.popleft()
                    alpha_cur = float(
                        np.clip(alpha_cur + self.aci_step_size * (self.alpha - err_j), 0.01, 0.30)
                    )
                self.subject_initial_alpha[str(sid)] = alpha_cur

        elif (
            self.method == "mondrian_hypo_protected_aci"
            and subject_ids is not None
            and origin_ts is not None
            and target_ts is not None
        ):
            # Warm-start decoupled lower/upper tail effective miscoverage causally on val_cal
            a_lo_star = rho * float(self.alpha)
            a_hi_star = (1.0 - rho) * float(self.alpha)
            step_tail = 0.5 * float(self.aci_step_size)
            sids = np.asarray(subject_ids, dtype=object)
            ots = np.asarray(origin_ts, dtype="datetime64[ns]")
            tts = np.asarray(target_ts, dtype="datetime64[ns]")
            for sid in sorted(set(sids.tolist())):
                idx = np.flatnonzero(sids == sid)
                order = idx[np.argsort(ots[idx], kind="mergesort")]
                a_lo_cur = a_lo_star
                a_hi_cur = a_hi_star
                pending_split: Deque[Tuple[np.datetime64, float, float]] = deque()
                for j in order:
                    cur_o = ots[j]
                    while pending_split and pending_split[0][0] <= cur_o:
                        _, err_lo_j, err_hi_j = pending_split.popleft()
                        a_lo_cur = float(np.clip(a_lo_cur + step_tail * (a_lo_star - err_lo_j), 0.002, 0.20))
                        a_hi_cur = float(np.clip(a_hi_cur + step_tail * (a_hi_star - err_hi_j), 0.005, 0.30))
                    m_j = int(_causal_origin_stratum(g_last[j : j + 1])[0])
                    q_lo, q_hi = self._split_quantiles_for(m_j, a_lo_cur, a_hi_cur)
                    lo_j = min(p_arr[j], max(20.0, p_arr[j] + q_lo * sigma[j]))
                    hi_j = max(p_arr[j], p_arr[j] + q_hi * sigma[j])
                    err_lo = 1.0 if y_arr[j] < lo_j else 0.0
                    err_hi = 1.0 if y_arr[j] > hi_j else 0.0
                    pending_split.append((tts[j], err_lo, err_hi))
                while pending_split:
                    _, err_lo_j, err_hi_j = pending_split.popleft()
                    a_lo_cur = float(np.clip(a_lo_cur + step_tail * (a_lo_star - err_lo_j), 0.002, 0.20))
                    a_hi_cur = float(np.clip(a_hi_cur + step_tail * (a_hi_star - err_hi_j), 0.005, 0.30))
                self.subject_initial_split_alpha[str(sid)] = (a_lo_cur, a_hi_cur)

        return self

    def _pool_for_stratum(self, stratum_id: int) -> np.ndarray:
        assert self.pooled_signed_scores is not None
        pool = self.pooled_signed_scores
        if self.stratum_signed_scores and stratum_id in self.stratum_signed_scores:
            pool = self.stratum_signed_scores[stratum_id]
        return pool

    def _quantiles_for(self, stratum_id: int, alpha_eff: float) -> Tuple[float, float]:
        rho = self._effective_lower_share()
        a = float(np.clip(alpha_eff, 0.002, 0.90))
        return _finite_sample_split_tail_quantiles(
            self._pool_for_stratum(stratum_id), rho * a, (1.0 - rho) * a, assume_sorted=True
        )

    def _split_quantiles_for(self, stratum_id: int, alpha_lo: float, alpha_hi: float) -> Tuple[float, float]:
        return _finite_sample_split_tail_quantiles(
            self._pool_for_stratum(stratum_id), alpha_lo, alpha_hi, assume_sorted=True
        )

    def predict_intervals(
        self,
        X_eval: np.ndarray,
        pred_eval: np.ndarray,
        *,
        y_eval_for_causal_aci: Optional[np.ndarray] = None,
        subject_ids: Optional[np.ndarray] = None,
        origin_ts: Optional[np.ndarray] = None,
        target_ts: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `(lower, upper)` bounds in mg/dL.

        When ``method`` is ``'mondrian_causal_aci'`` or ``'mondrian_hypo_protected_aci'``
        and timestamps + ``y_eval_for_causal_aci`` are supplied, online updates use **ONLY**
        past steps ``j`` whose ``target_ts[j] <= origin_ts[k]`` (strictly causal lag-safe
        feedback; future unrevealed targets have zero influence).
        """
        x_arr = np.asarray(X_eval, dtype=np.float64)
        p_arr = np.asarray(pred_eval, dtype=np.float64).ravel()
        n = len(p_arr)
        g_last, sigma = self._scale(x_arr)

        if self.method == "symmetric_rate":
            hw = np.maximum(0.0, float(self.q_sym) * sigma)
            lo = np.minimum(p_arr, np.maximum(20.0, p_arr - hw))
            hi = np.maximum(p_arr, p_arr + hw)
            return lo, hi

        strata = _causal_origin_stratum(g_last)
        is_online_aci = self.method in ("mondrian_causal_aci", "mondrian_hypo_protected_aci")
        if (
            not is_online_aci
            or y_eval_for_causal_aci is None
            or subject_ids is None
            or origin_ts is None
            or target_ts is None
        ):
            # Static vectorized asymmetric / Mondrian intervals
            lo = np.empty(n, dtype=np.float64)
            hi = np.empty(n, dtype=np.float64)
            for m_id in (0, 1, 2):
                mask = strata == m_id
                if not np.any(mask):
                    continue
                q_lo, q_hi = self._quantiles_for(m_id, self.alpha)
                lo[mask] = np.minimum(p_arr[mask], np.maximum(20.0, p_arr[mask] + q_lo * sigma[mask]))
                hi[mask] = np.maximum(p_arr[mask], p_arr[mask] + q_hi * sigma[mask])
            return lo, hi

        # Strictly lag-safe online Causal ACI per participant
        y_true = np.asarray(y_eval_for_causal_aci, dtype=np.float64).ravel()
        sids = np.asarray(subject_ids, dtype=object)
        ots = np.asarray(origin_ts, dtype="datetime64[ns]")
        tts = np.asarray(target_ts, dtype="datetime64[ns]")

        lo = np.empty(n, dtype=np.float64)
        hi = np.empty(n, dtype=np.float64)

        if self.method == "mondrian_hypo_protected_aci":
            rho = self._effective_lower_share()
            a_lo_star = rho * float(self.alpha)
            a_hi_star = (1.0 - rho) * float(self.alpha)
            step_tail = 0.5 * float(self.aci_step_size)
            split_init = self.subject_initial_split_alpha or {}

            for sid in sorted(set(sids.tolist())):
                idx = np.flatnonzero(sids == sid)
                order = idx[np.argsort(ots[idx], kind="mergesort")]
                a_lo_cur, a_hi_cur = split_init.get(str(sid), (a_lo_star, a_hi_star))
                pending_split: list[Tuple[np.datetime64, float, float]] = []
                for k in order:
                    cur_o = ots[k]
                    still_pending_split: list[Tuple[np.datetime64, float, float]] = []
                    for rev_ts, err_lo_v, err_hi_v in pending_split:
                        if rev_ts <= cur_o:
                            a_lo_cur = float(np.clip(a_lo_cur + step_tail * (a_lo_star - err_lo_v), 0.002, 0.25))
                            a_hi_cur = float(np.clip(a_hi_cur + step_tail * (a_hi_star - err_hi_v), 0.005, 0.35))
                        else:
                            still_pending_split.append((rev_ts, err_lo_v, err_hi_v))
                    pending_split = still_pending_split

                    q_lo, q_hi = self._split_quantiles_for(int(strata[k]), a_lo_cur, a_hi_cur)
                    lo_k = min(p_arr[k], max(20.0, p_arr[k] + q_lo * sigma[k]))
                    hi_k = max(p_arr[k], p_arr[k] + q_hi * sigma[k])
                    lo[k] = lo_k
                    hi[k] = hi_k

                    err_lo_k = 1.0 if y_true[k] < lo_k else 0.0
                    err_hi_k = 1.0 if y_true[k] > hi_k else 0.0
                    pending_split.append((tts[k], err_lo_k, err_hi_k))

            return lo, hi

        init_map = self.subject_initial_alpha or {}
        for sid in sorted(set(sids.tolist())):
            idx = np.flatnonzero(sids == sid)
            order = idx[np.argsort(ots[idx], kind="mergesort")]
            alpha_cur = float(init_map.get(str(sid), self.alpha))
            pending: list[Tuple[np.datetime64, float]] = []
            for k in order:
                cur_o = ots[k]
                # Pop ONLY revealed past outcomes whose target timestamp has strictly arrived (<= cur_o)!
                still_pending: list[Tuple[np.datetime64, float]] = []
                for rev_ts, err_val in pending:
                    if rev_ts <= cur_o:
                        alpha_cur = float(
                            np.clip(alpha_cur + self.aci_step_size * (self.alpha - err_val), 0.005, 0.35)
                        )
                    else:
                        still_pending.append((rev_ts, err_val))
                pending = still_pending

                q_lo, q_hi = self._quantiles_for(int(strata[k]), alpha_cur)
                lo_k = min(p_arr[k], max(20.0, p_arr[k] + q_lo * sigma[k]))
                hi_k = max(p_arr[k], p_arr[k] + q_hi * sigma[k])
                lo[k] = lo_k
                hi[k] = hi_k

                miss_k = 0.0 if (lo_k <= y_true[k] <= hi_k) else 1.0
                pending.append((tts[k], miss_k))

        return lo, hi


def evaluate_interval_calibration(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    subject_ids: np.ndarray,
    *,
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """Compute comprehensive marginal, per-subject, tail-miss, and glycemic-stratum PI coverage & Winkler metrics."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    sids = np.asarray(subject_ids, dtype=object)

    covered = (yt >= lo) & (yt <= hi)
    lower_miss = yt < lo
    upper_miss = yt > hi
    widths = hi - lo
    nominal_pct = 100.0 * (1.0 - float(alpha))

    subj_covs = []
    subj_widths = []
    for sid in sorted(set(sids.tolist())):
        m = sids == sid
        subj_covs.append(float(np.mean(covered[m]) * 100.0))
        subj_widths.append(float(np.mean(widths[m])))

    subj_cov_arr = np.asarray(subj_covs, dtype=np.float64)
    zone_cov: Dict[str, float] = {}
    for z_name, z_mask in (
        ("hypo_cov_pct", yt < 70.0),
        ("target_cov_pct", (yt >= 70.0) & (yt <= 180.0)),
        ("hyper_cov_pct", yt > 180.0),
    ):
        zone_cov[z_name] = float(np.mean(covered[z_mask]) * 100.0) if np.any(z_mask) else float("nan")

    return {
        "nominal_coverage_pct": nominal_pct,
        "pooled_coverage_pct": float(np.mean(covered) * 100.0),
        "lower_miss_pct": float(np.mean(lower_miss) * 100.0),
        "upper_miss_pct": float(np.mean(upper_miss) * 100.0),
        "mean_width_mgdl": float(np.mean(widths)),
        "median_width_mgdl": float(np.median(widths)),
        "winkler_score": float(winkler_interval_score(yt, lo, hi, alpha=alpha)),
        "min_subject_coverage_pct": float(np.min(subj_cov_arr)),
        "median_subject_coverage_pct": float(np.median(subj_cov_arr)),
        "max_subject_coverage_pct": float(np.max(subj_cov_arr)),
        "subject_coverage_mad_from_nominal": float(np.mean(np.abs(subj_cov_arr - nominal_pct))),
        "subjects_above_89pct": int(np.sum(subj_cov_arr >= 89.0)),
        **zone_cov,
    }


def _finite_sample_upper_quantile(scores: np.ndarray, alpha_tail: float, *, assume_sorted: bool = False) -> float:
    n = int(scores.size)
    if n == 0:
        return 0.0
    a = float(np.clip(alpha_tail, 0.001, 0.45))
    lvl = min(1.0, float(np.ceil((n + 1) * (1.0 - a))) / float(n))
    if assume_sorted:
        idx = max(0, min(n - 1, int(np.ceil(lvl * (n - 1)))))
        return float(scores[idx])
    return float(np.quantile(scores, lvl, method="higher"))


@dataclass
class LagSafeCQRCalibrator:
    """Conformalized Quantile Regression (Romano et al., 2019) + Lag-Safe Decoupled Two-Tail ACI.

    Calibrates conditional quantile pairs :math:`(\\hat{q}_{\\text{lo}}(x_t), \\hat{q}_{\\text{hi}}(x_t))`
    learned by `QuantileCQRTCNPredictor` using nonconformity scores
    :math:`E_{\\text{lo}, i} = \\hat{q}_{\\text{lo}}(x_i) - y_i` and :math:`E_{\\text{hi}, i} = y_i - \\hat{q}_{\\text{hi}}(x_i)`,
    with strictly lag-safe per-subject online tail adaptation (:math:`\\text{target\\_ts}_j \\le \\text{origin\\_ts}_k`).
    """

    alpha: float = 0.10
    lower_alpha_share: float = 0.30
    aci_step_size: float = 0.015

    scores_lo: Optional[np.ndarray] = None
    scores_hi: Optional[np.ndarray] = None
    subject_initial_split_alpha: Optional[Dict[str, Tuple[float, float]]] = None

    def fit(
        self,
        q_lo_cal: np.ndarray,
        q_hi_cal: np.ndarray,
        y_cal: np.ndarray,
        *,
        subject_ids: Optional[np.ndarray] = None,
        origin_ts: Optional[np.ndarray] = None,
        target_ts: Optional[np.ndarray] = None,
    ) -> "LagSafeCQRCalibrator":
        if not (0.0 < self.alpha < 1.0) or not (0.05 <= self.lower_alpha_share <= 0.95):
            raise ValueError("Invalid alpha or lower_alpha_share for LagSafeCQRCalibrator.")
        qlo = np.asarray(q_lo_cal, dtype=np.float64).ravel()
        qhi = np.asarray(q_hi_cal, dtype=np.float64).ravel()
        yt = np.asarray(y_cal, dtype=np.float64).ravel()
        if yt.size == 0 or qlo.size != yt.size or qhi.size != yt.size:
            raise ValueError("LagSafeCQRCalibrator.fit requires matching non-empty q_lo_cal, q_hi_cal, y_cal.")

        self.scores_lo = np.sort(qlo - yt)
        self.scores_hi = np.sort(yt - qhi)
        self.subject_initial_split_alpha = {}

        if subject_ids is not None and origin_ts is not None and target_ts is not None:
            a_lo_star = float(self.lower_alpha_share) * float(self.alpha)
            a_hi_star = (1.0 - float(self.lower_alpha_share)) * float(self.alpha)
            step = 0.5 * float(self.aci_step_size)
            sids = np.asarray(subject_ids, dtype=object)
            ots = np.asarray(origin_ts, dtype="datetime64[ns]")
            tts = np.asarray(target_ts, dtype="datetime64[ns]")
            for sid in sorted(set(sids.tolist())):
                idx = np.flatnonzero(sids == sid)
                order = idx[np.argsort(ots[idx], kind="mergesort")]
                a_lo_cur, a_hi_cur = a_lo_star, a_hi_star
                pending: Deque[Tuple[np.datetime64, float, float]] = deque()
                for j in order:
                    cur_o = ots[j]
                    while pending and pending[0][0] <= cur_o:
                        _, elo_j, ehi_j = pending.popleft()
                        a_lo_cur = float(np.clip(a_lo_cur + step * (a_lo_star - elo_j), 0.002, 0.25))
                        a_hi_cur = float(np.clip(a_hi_cur + step * (a_hi_star - ehi_j), 0.005, 0.35))
                    pad_lo = _finite_sample_upper_quantile(self.scores_lo, a_lo_cur, assume_sorted=True)
                    pad_hi = _finite_sample_upper_quantile(self.scores_hi, a_hi_cur, assume_sorted=True)
                    lo_j = max(20.0, qlo[j] - pad_lo)
                    hi_j = max(lo_j, qhi[j] + pad_hi)
                    pending.append((tts[j], 1.0 if yt[j] < lo_j else 0.0, 1.0 if yt[j] > hi_j else 0.0))
                while pending:
                    _, elo_j, ehi_j = pending.popleft()
                    a_lo_cur = float(np.clip(a_lo_cur + step * (a_lo_star - elo_j), 0.002, 0.25))
                    a_hi_cur = float(np.clip(a_hi_cur + step * (a_hi_star - ehi_j), 0.005, 0.35))
                self.subject_initial_split_alpha[str(sid)] = (a_lo_cur, a_hi_cur)
        return self

    def predict_intervals(
        self,
        q_lo_eval: np.ndarray,
        q_hi_eval: np.ndarray,
        *,
        y_eval_for_causal_aci: Optional[np.ndarray] = None,
        subject_ids: Optional[np.ndarray] = None,
        origin_ts: Optional[np.ndarray] = None,
        target_ts: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.scores_lo is None or self.scores_hi is None:
            raise RuntimeError("LagSafeCQRCalibrator must be fitted before predict_intervals().")
        qlo = np.asarray(q_lo_eval, dtype=np.float64).ravel()
        qhi = np.asarray(q_hi_eval, dtype=np.float64).ravel()
        a_lo_star = float(self.lower_alpha_share) * float(self.alpha)
        a_hi_star = (1.0 - float(self.lower_alpha_share)) * float(self.alpha)

        if (
            y_eval_for_causal_aci is None
            or subject_ids is None
            or origin_ts is None
            or target_ts is None
        ):
            pad_lo = _finite_sample_upper_quantile(self.scores_lo, a_lo_star, assume_sorted=True)
            pad_hi = _finite_sample_upper_quantile(self.scores_hi, a_hi_star, assume_sorted=True)
            lo = np.maximum(20.0, qlo - pad_lo)
            hi = np.maximum(lo, qhi + pad_hi)
            return lo, hi

        yt = np.asarray(y_eval_for_causal_aci, dtype=np.float64).ravel()
        sids = np.asarray(subject_ids, dtype=object)
        ots = np.asarray(origin_ts, dtype="datetime64[ns]")
        tts = np.asarray(target_ts, dtype="datetime64[ns]")
        step = 0.5 * float(self.aci_step_size)
        init_map = self.subject_initial_split_alpha or {}

        lo = np.empty_like(qlo)
        hi = np.empty_like(qhi)
        for sid in sorted(set(sids.tolist())):
            idx = np.flatnonzero(sids == sid)
            order = idx[np.argsort(ots[idx], kind="mergesort")]
            a_lo_cur, a_hi_cur = init_map.get(str(sid), (a_lo_star, a_hi_star))
            pending: list[Tuple[np.datetime64, float, float]] = []
            for k in order:
                cur_o = ots[k]
                still_pending: list[Tuple[np.datetime64, float, float]] = []
                for rev_ts, elo_v, ehi_v in pending:
                    if rev_ts <= cur_o:
                        a_lo_cur = float(np.clip(a_lo_cur + step * (a_lo_star - elo_v), 0.002, 0.25))
                        a_hi_cur = float(np.clip(a_hi_cur + step * (a_hi_star - ehi_v), 0.005, 0.35))
                    else:
                        still_pending.append((rev_ts, elo_v, ehi_v))
                pending = still_pending

                pad_lo = _finite_sample_upper_quantile(self.scores_lo, a_lo_cur, assume_sorted=True)
                pad_hi = _finite_sample_upper_quantile(self.scores_hi, a_hi_cur, assume_sorted=True)
                lo_k = max(20.0, qlo[k] - pad_lo)
                hi_k = max(lo_k, qhi[k] + pad_hi)
                lo[k] = lo_k
                hi[k] = hi_k
                pending.append((tts[k], 1.0 if yt[k] < lo_k else 0.0, 1.0 if yt[k] > hi_k else 0.0))
        return lo, hi
