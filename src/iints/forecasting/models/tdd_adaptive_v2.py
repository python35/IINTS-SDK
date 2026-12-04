"""Generation v2 Domain-Shift & Fault-Safe Micro-Forecasting (`iints.forecasting.models.tdd_adaptive_v2`).

Resolves the three empirical bottlenecks uncovered during the untouched `v1` external validation
on `AZT1D (2025)` WITHOUT modifying frozen neural weights (`Micro-C12 Std INT8` & `Nano-C8 Fault-KD INT8`)
and WITHOUT leaking any future observations:

1. **`CausalTDDAdaptiveExogenousScaler` (`16` bytes MCU SRAM = `4 x f32`, zero lookahead)**:
   - Eliminates `>14 sigma` out-of-distribution `IOB`/`COB` extrapolation on high-insulin-dose
     patients (`>130 U/day`, e.g. `AZ01` & `AZ11`) by tracking each participant's causal second-moment
     EMA (`s2_k`, `eta = 0.0025`, ~33h physiological TDD horizon) initialized at the frozen `OhioT1DM`
     `train_fit` moments (`mu_0^2 + sigma_0^2`).
   - Applies homothetic ISF/TDD scaling `rho_k(t^-) = clamp(sqrt(s2_k(t^-) / s2_0,k), 1.0, 10.0)`
     plus a `C^1`-continuous knee at `|z| = 3.0` (`z_max = 4.5`), leaving normal-TDD ticks (`|z| <= 3.0`,
     `rho_k == 1.0`) bit-for-bit identical to `v1`.

2. **`HypoPreservingPhysicsGatedV2` (`3,196` bytes INT8 ROM + `16` bytes TDD SRAM)**:
   - Routes causally between frozen `Micro-C12 Std INT8` (`1,964 B`, optimal clean MAE & `<70` recall)
     and frozen `Nano-C8 Fault-KD INT8` (`1,216 B`, sensor-fault specialist) using the `16-byte`
     zero-lookahead biophysical gate (`s_flat`, `s_rough`, `s_pisa` with `PISA_TAU = 19.5` and
     `ROUGHNESS_TAU = 17.343587` from `OhioT1DM` `val_tune`).
   - Preserves clean accuracy and `<70 mg/dL` episode warning recall on `>97%` of clean ticks while
     suppressing dropouts, sensor spike noise, natural rapid V-dips, and nocturnal PISA plunges.

3. **`FaultSafeOnlineStreamingV2` (`1,232` bytes SRAM, anomaly-quarantined maturation)**:
   - Strictly causal (`target_ts <= origin_ts`) online Robbins-Monro CQR + L2-anchored proximal pinball
     head adaptation driven by **observed sensor CGM** (`G_obs(t)`), quarantining updates whenever
     `gate_phys(X_obs(t)) >= 0.25` so nocturnal PISA compression artifacts never corrupt online calibration.

Pre-clinical research only (`clinical_use=False`, `medical_device=False`).
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from iints.forecasting.models.mini_tcn import (
    MINI_QUANTILE_LEVELS,
    MiniGlucoseTCNPredictor,
    _MINI_LEVEL_WEIGHTS,
    _raw_to_noncrossing_3q_np,
    numpy_mini_tcn_features,
)

__all__ = [
    "CausalTDDAdaptiveExogenousScaler",
    "HypoPreservingPhysicsGatedV2",
    "FaultSafeOnlineStreamingV2",
]


def _smooth_c1_knee(z: np.ndarray, knee: float = 3.0, span: float = 1.5) -> np.ndarray:
    """Exact identity on `|z| <= knee`; smooth `C^1`-continuous tanh saturation to `knee + span` above `knee`."""
    az = np.abs(z)
    over = np.maximum(0.0, az - knee)
    sat = knee + span * np.tanh(over / span)
    return np.where(az <= knee, z, np.sign(z) * sat)


class CausalTDDAdaptiveExogenousScaler:
    """16-byte (`4 x f32`) per-participant causal homothetic TDD/meal scale tracker (`zero` lookahead)."""

    REF_ADULT_BASAL_U_HR: float = 0.85
    REF_ADULT_CARB_RATE_G_HR: float = 8.5

    def __init__(
        self,
        frozen_exo_mean: Sequence[float],
        frozen_exo_std: Sequence[float],
        *,
        ema_eta: float = 0.0025,
        knee_z: float = 3.0,
        knee_span: float = 1.5,
        min_rho: float = 1.0,
        max_rho: float = 10.0,
    ) -> None:
        self.exo_mean = np.asarray(frozen_exo_mean, dtype=np.float64)
        self.exo_std = np.asarray(frozen_exo_std, dtype=np.float64)
        if self.exo_mean.shape != (6,) or self.exo_std.shape != (6,):
            raise ValueError("Expected 6 exogenous channels `[iob, ins_act, cob, carb_ra, sin, cos]`.")
        self.ema_eta = float(ema_eta)
        self.knee_z = float(knee_z)
        self.knee_span = float(knee_span)
        self.min_rho = float(min_rho)
        self.max_rho = float(max_rho)
        if not (0.05 <= self.min_rho <= self.max_rho):
            raise ValueError(f"Expected 0.05 <= min_rho <= max_rho, got [{self.min_rho}, {self.max_rho}].")
        self.s2_init = self.exo_mean[:4] ** 2 + self.exo_std[:4] ** 2

    @classmethod
    def initial_s2_from_basal_prior(
        cls,
        s2_init: np.ndarray,
        basal_u_hr: Optional[float],
        icr_g_u: Optional[float] = None,
        *,
        min_rho: float = 0.40,
        max_rho: float = 10.0,
    ) -> np.ndarray:
        """Compute `16 B` (`4 x f32`) cold-start `s2` state from observable `t=0` pump profile settings (`zero` lookahead)."""
        base = np.asarray(s2_init, dtype=np.float64).copy()
        if basal_u_hr is None or not math.isfinite(float(basal_u_hr)) or float(basal_u_hr) <= 0.0:
            return base
        b_hr = float(basal_u_hr)
        rho_ins = float(np.clip(b_hr / cls.REF_ADULT_BASAL_U_HR, min_rho, max_rho))
        if icr_g_u is not None and math.isfinite(float(icr_g_u)) and float(icr_g_u) > 0.0:
            rho_carb = float(np.clip((b_hr * float(icr_g_u)) / cls.REF_ADULT_CARB_RATE_G_HR, min_rho, max_rho))
        else:
            rho_carb = float(np.clip(math.sqrt(rho_ins), min_rho, max_rho))
        rho_vec = np.array([rho_ins, rho_ins, rho_carb, rho_carb], dtype=np.float64)
        return (rho_vec * rho_vec) * base

    def transform_physical_streams(
        self,
        X_physical: np.ndarray,
        subject_ids: np.ndarray,
        origin_ts: np.ndarray,
        *,
        subject_basal_priors_u_hr: Optional[Dict[Any, float]] = None,
        subject_icr_priors_g_u: Optional[Dict[Any, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Causally standardize `(N, L, 7)` physical windows in chronological order per participant.

        Returns `(X_v2_standardized, rho_history_n4)`.
        """
        xp = np.asarray(X_physical, dtype=np.float64)
        sids = np.asarray(subject_ids, dtype=object)
        ots = np.asarray(origin_ts, dtype="datetime64[ns]")
        x_out = xp.copy()
        rho_hist = np.ones((len(xp), 4), dtype=np.float64)

        # Circadian channels (indices 5, 6 in 7-channel window) use fixed OhioT1DM moments
        x_out[:, :, 5] = (xp[:, :, 5] - self.exo_mean[4]) / self.exo_std[4]
        x_out[:, :, 6] = (xp[:, :, 6] - self.exo_mean[5]) / self.exo_std[5]

        eta = self.ema_eta
        mu4 = self.exo_mean[:4]
        sd4 = self.exo_std[:4]
        s2_0 = self.s2_init

        for sid in sorted(set(sids.tolist())):
            idx = np.flatnonzero(sids == sid)
            order = idx[np.argsort(ots[idx], kind="mergesort")]
            b_prior = subject_basal_priors_u_hr.get(sid) if subject_basal_priors_u_hr else None
            icr_prior = subject_icr_priors_g_u.get(sid) if subject_icr_priors_g_u else None
            s2_cur = self.initial_s2_from_basal_prior(
                s2_0,
                b_prior,
                icr_prior,
                min_rho=self.min_rho,
                max_rho=self.max_rho,
            )

            for g_i in order:
                # 1. Compute causal pre-step scale ratio `rho` strictly from past `<= t^-`
                rho = np.clip(np.sqrt(np.maximum(s2_cur, 1e-12) / s2_0), self.min_rho, self.max_rho)
                rho_hist[g_i] = rho

                # 2. Homothetically scale the 12-step causal window `[t-55m, t]` + smooth C^1 knee
                win_exo4 = xp[g_i, :, 1:5]  # (L, 4)
                z_raw = (win_exo4 - (rho * mu4)[None, :]) / (rho * sd4)[None, :]
                x_out[g_i, :, 1:5] = _smooth_c1_knee(z_raw, knee=self.knee_z, span=self.knee_span)

                # 3. Update causal 4-float EMA state from current origin physical values `xp[g_i, -1, 1:5]`
                cur_x4 = xp[g_i, -1, 1:5]
                s2_cur = (1.0 - eta) * s2_cur + eta * (cur_x4 * cur_x4)

        return x_out, rho_hist


class HypoPreservingPhysicsGatedV2:
    """Zero-lookahead `3,196 B` INT8 specialist router + `16 B` causal TDD-adaptive exogenous scaler."""

    model_id = "iints-v2-tdd-physics-gated-int8"

    def __init__(
        self,
        clean_specialist: MiniGlucoseTCNPredictor,
        fault_specialist: MiniGlucoseTCNPredictor,
        clean_cqr_lo: Sequence[float],
        clean_cqr_hi: Sequence[float],
        fault_cqr_lo: Sequence[float],
        fault_cqr_hi: Sequence[float],
        *,
        roughness_tau: float = 17.343587,
        roughness_span: float = 4.5,
        pisa_tau: float = 19.5,
        pisa_span: float = 6.0,
        gate_mode: str = "v2",
        custom_gate_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        if gate_mode not in {"v2", "evolved_v3"}:
            raise ValueError(f"Unsupported gate_mode={gate_mode!r}; expected 'v2' or 'evolved_v3'.")
        self.clean_specialist = clean_specialist
        self.fault_specialist = fault_specialist
        self.clean_cqr_lo = np.asarray(clean_cqr_lo, dtype=np.float64)
        self.clean_cqr_hi = np.asarray(clean_cqr_hi, dtype=np.float64)
        self.fault_cqr_lo = np.asarray(fault_cqr_lo, dtype=np.float64)
        self.fault_cqr_hi = np.asarray(fault_cqr_hi, dtype=np.float64)
        self.roughness_tau = float(roughness_tau)
        self.roughness_span = float(roughness_span)
        self.pisa_tau = float(pisa_tau)
        self.pisa_span = float(pisa_span)
        self.gate_mode = str(gate_mode)
        self.custom_gate_fn = custom_gate_fn
        self.horizons_minutes = clean_specialist.horizons_minutes

    def int8_rom_bytes(self) -> int:
        return (
            int(self.clean_specialist.storage_footprint_bytes()["int8_bytes"])
            + int(self.fault_specialist.storage_footprint_bytes()["int8_bytes"])
            + 16
        )

    def compute_gate_standardized(self, X_std: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute zero-lookahead biophysical gate matching `#![no_std]` Rust `tdd_adaptive_v2` (or `evolved_v3`)."""
        arr = np.asarray(X_std, dtype=np.float64)
        if self.custom_gate_fn is not None:
            ro_arr = arr.copy()
            ro_arr.setflags(write=False)
            g_custom = np.clip(
                np.nan_to_num(np.asarray(self.custom_gate_fn(ro_arr), dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            return {
                "gate": g_custom,
                "s_flat": np.zeros_like(g_custom),
                "s_rough": np.zeros_like(g_custom),
                "s_pisa": g_custom,
                "fault_branch_executed": g_custom > 1e-5,
            }
        g = arr[:, :, 0]
        n, L = g.shape

        diffs = np.abs(np.diff(g, axis=1))
        is_zero = diffs < 0.05
        k_zero = np.zeros(n, dtype=np.int32)
        active = np.ones(n, dtype=bool)
        for step_back in range(L - 2, -1, -1):
            still = active & is_zero[:, step_back]
            k_zero += still.astype(np.int32)
            active = still
            if not np.any(active):
                break
        pre_span = np.ptp(g[:, : max(2, L - 2)], axis=1)
        s_flat = np.where((k_zero >= 5) | ((k_zero >= 3) & (pre_span >= 6.0)), 1.0, 0.0)

        acc = g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]
        rms_acc = np.sqrt(np.mean(acc * acc, axis=1))
        s_rough = np.clip((rms_acc - self.roughness_tau) / self.roughness_span, 0.0, 1.0)

        drop_recent = g[:, L - 1] - g[:, L - 5]
        slope_prior = g[:, L - 5] - g[:, L - 9]
        z_iact = arr[:, L - 1, 2]
        pos_iact = np.maximum(0.0, z_iact)
        pisa_raw = np.where(
            drop_recent < -12.0,
            np.maximum(0.0, -drop_recent + 0.60 * slope_prior - 5.5 * pos_iact),
            0.0,
        )
        if self.gate_mode == "evolved_v3":
            step_cliff = -(g[:, L - 1] - g[:, L - 2])
            pisa_boost = np.maximum(
                pisa_raw,
                np.where((step_cliff > 11.0) & (pos_iact < 1.0), 1.2104 * step_cliff - 3.5 * pos_iact, 0.0),
            )
            s_pisa = np.clip((pisa_boost - 14.0) / 5.0115, 0.0, 1.0)
        else:
            s_pisa = np.clip((pisa_raw - self.pisa_tau) / self.pisa_span, 0.0, 1.0)
        gate = np.maximum.reduce([s_flat, s_rough, s_pisa])
        return {
            "gate": gate,
            "s_flat": s_flat,
            "s_rough": s_rough,
            "s_pisa": s_pisa,
            "fault_branch_executed": gate > 1e-5,
        }

    def predict_standardized(self, X_std: np.ndarray) -> Dict[str, Any]:
        """Lazy gated inference returning quantiles, static PI90 intervals, hypo probabilities & diagnostics."""
        diag = self.compute_gate_standardized(X_std)
        g_vec = diag["gate"]
        qc = self.clean_specialist.predict_trajectory_quantiles(X_std)

        n, n_h, _ = qc.shape
        lo_c = np.empty((n, n_h), dtype=np.float64)
        hi_c = np.empty((n, n_h), dtype=np.float64)
        for h_i in range(n_h):
            lo_c[:, h_i] = np.clip(qc[:, h_i, 0] - self.clean_cqr_lo[h_i], 20.0, qc[:, h_i, 1])
            hi_c[:, h_i] = np.clip(qc[:, h_i, 2] + self.clean_cqr_hi[h_i], qc[:, h_i, 1], 600.0)

        q_out = qc.copy()
        lo_out = lo_c.copy()
        hi_out = hi_c.copy()

        act = np.flatnonzero(diag["fault_branch_executed"])
        if act.size > 0:
            qf = self.fault_specialist.predict_trajectory_quantiles(X_std[act])
            lo_f = np.empty((act.size, n_h), dtype=np.float64)
            hi_f = np.empty((act.size, n_h), dtype=np.float64)
            for h_i in range(n_h):
                lo_f[:, h_i] = np.clip(qf[:, h_i, 0] - self.fault_cqr_lo[h_i], 20.0, qf[:, h_i, 1])
                hi_f[:, h_i] = np.clip(qf[:, h_i, 2] + self.fault_cqr_hi[h_i], qf[:, h_i, 1], 600.0)

            gw = g_vec[act]
            q_out[act] = (1.0 - gw[:, None, None]) * qc[act] + gw[:, None, None] * qf
            lo_out[act] = (1.0 - gw[:, None]) * lo_c[act] + gw[:, None] * lo_f
            hi_out[act] = (1.0 - gw[:, None]) * hi_c[act] + gw[:, None] * hi_f

        hp = np.stack(
            [MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_out[:, h_i, :], threshold_mgdl=70.0) for h_i in range(n_h)],
            axis=1,
        )
        return {
            "quantiles_mgdl": q_out,
            "lower_90": lo_out,
            "upper_90": hi_out,
            "hypo_prob": hp,
            "diagnostics": diag,
        }


class FaultSafeOnlineStreamingV2:
    """Strictly lag-safe (`target_ts <= origin_ts`) online head + CQR adapter using OBSERVED CGM only.

    Crucial safety improvement over naive online ACI/SGD:
    - Uses ONLY causal observed sensor glucose `G_obs(t)` when an earlier forecast matures (`t >= target_ts`),
      NEVER using oracle clean ground truth when sensor faults are present!
    - Quarantines maturation updates whenever `gate_phys(X_obs(t)) >= quarantine_gate_thr` (`0.25`),
      preventing nocturnal PISA plunges or spike artifacts from corrupting personal head weights or CQR offsets.
    """

    def __init__(
        self,
        gated_v2: HypoPreservingPhysicsGatedV2,
        *,
        head_lr: float = 3.5e-3,
        anchor_mu: float = 0.08,
        cqr_step_mgdl: float = 0.40,
        quarantine_gate_thr: float = 0.25,
        alpha: float = 0.10,
        lower_alpha_share: float = 0.25,
    ) -> None:
        self.gated_v2 = gated_v2
        self.clean_m = gated_v2.clean_specialist
        assert self.clean_m.weights is not None
        self.w0 = self.clean_m.weights["head_w"].copy()
        self.b0 = self.clean_m.weights["head_b"].copy()
        self.head_lr = float(head_lr)
        self.anchor_mu = float(anchor_mu)
        self.cqr_step_mgdl = float(cqr_step_mgdl)
        self.quarantine_gate_thr = float(quarantine_gate_thr)
        self.alpha = float(alpha)
        self.lower_alpha_share = float(lower_alpha_share)

    def replay_cohort_streams(
        self,
        X_std: np.ndarray,
        subject_ids: np.ndarray,
        origin_ts: np.ndarray,
        target_ts_by_h: Dict[int, np.ndarray],
    ) -> Dict[str, Any]:
        """Replay chronological streams across all subjects using ONLY observed `X_std[:, -1, 0]` for feedback!"""
        sids = np.asarray(subject_ids, dtype=object)
        ots = np.asarray(origin_ts, dtype="datetime64[ns]")
        horizons = list(self.clean_m.horizons_minutes)
        n_h = len(horizons)
        n = len(X_std)

        # Precompute static fault-specialist predictions on gated ticks + clean trunk features
        diag_all = self.gated_v2.compute_gate_standardized(X_std)
        gate_all = diag_all["gate"]
        z_all, last_all = self.clean_m._prepare_3d(X_std)
        assert self.clean_m.weights is not None
        feat_all = numpy_mini_tcn_features(
            z_all,
            self.clean_m.weights,
            dilations=self.clean_m.dilations,
            depthwise_separable=self.clean_m.depthwise_separable,
        )

        qf_map: Dict[int, np.ndarray] = {}
        act_idx = np.flatnonzero(diag_all["fault_branch_executed"])
        if act_idx.size > 0:
            qf_sub = self.gated_v2.fault_specialist.predict_trajectory_quantiles(X_std[act_idx])
            for k_loc, g_row in enumerate(act_idx):
                qf_map[int(g_row)] = qf_sub[k_loc]

        dscales = self.clean_m.delta_scales
        taus = np.asarray(MINI_QUANTILE_LEVELS, dtype=np.float64)
        lw_norm = _MINI_LEVEL_WEIGHTS / np.mean(_MINI_LEVEL_WEIGHTS)
        a_lo_star = self.lower_alpha_share * self.alpha
        a_hi_star = (1.0 - self.lower_alpha_share) * self.alpha

        q_preds = np.empty((n, n_h, 3), dtype=np.float64)
        lo90_preds = np.empty((n, n_h), dtype=np.float64)
        hi90_preds = np.empty((n, n_h), dtype=np.float64)
        n_updates = 0
        n_quarantined = 0

        for sid in sorted(set(sids.tolist())):
            idx_s = np.flatnonzero(sids == sid)
            order = idx_s[np.argsort(ots[idx_s], kind="mergesort")]
            t_ns_sorted = ots[order].astype(np.int64)
            g_obs_sorted = last_all[order]
            gate_sorted = gate_all[order]

            w_cur = self.w0.copy()
            b_cur = self.b0.copy()
            cqr_lo = self.gated_v2.clean_cqr_lo.copy()
            cqr_hi = self.gated_v2.clean_cqr_hi.copy()

            # Maturation queue stores `(target_ts_ns, feat_origin, g_origin, pred_lo90, pred_hi90, gate_origin)`
            pending: List[Deque[Tuple[int, np.ndarray, float, float, float, float]]] = [deque() for _ in range(n_h)]

            for pos_k, row_i in enumerate(order):
                cur_ns = int(t_ns_sorted[pos_k])

                # 1. Reveal ONLY past forecasts whose target timestamp `target_ns <= cur_ns`!
                for h_i in range(n_h):
                    pq = pending[h_i]
                    dsc = float(dscales[h_i])
                    sl = slice(3 * h_i, 3 * (h_i + 1))
                    while pq and pq[0][0] <= cur_ns:
                        tgt_ns, f_old, g_old, plo_old, phi_old, gate_old = pq.popleft()
                        # Lookup observed sensor glucose at `tgt_ns` (`<= cur_ns` strictly!)
                        hit_pos = int(np.searchsorted(t_ns_sorted[: pos_k + 1], tgt_ns, side="left"))
                        if hit_pos > pos_k or abs(int(t_ns_sorted[hit_pos]) - tgt_ns) > int(90 * 1_000_000_000):
                            continue
                        # Quarantine update if EITHER origin or maturation sensor window was fault-flagged!
                        if gate_old >= self.quarantine_gate_thr or gate_sorted[hit_pos] >= self.quarantine_gate_thr:
                            n_quarantined += 1
                            continue

                        y_obs = float(g_obs_sorted[hit_pos])
                        miss_lo = 1.0 if y_obs < plo_old else 0.0
                        miss_hi = 1.0 if y_obs > phi_old else 0.0
                        cqr_lo[h_i] = float(np.clip(cqr_lo[h_i] + self.cqr_step_mgdl * (miss_lo - a_lo_star), -10.0, 55.0))
                        cqr_hi[h_i] = float(np.clip(cqr_hi[h_i] + self.cqr_step_mgdl * (miss_hi - a_hi_star), -10.0, 75.0))

                        raw3 = w_cur[sl] @ f_old + b_cur[sl]
                        u0, u1, u2 = float(raw3[0]), float(raw3[1]), float(raw3[2])
                        sp0 = math.log1p(math.exp(-abs(u0))) + max(u0, 0.0)
                        sp2 = math.log1p(math.exp(-abs(u2))) + max(u2, 0.0)
                        sig0 = 1.0 / (1.0 + math.exp(-u0)) if u0 >= 0.0 else math.exp(u0) / (1.0 + math.exp(u0))
                        sig2 = 1.0 / (1.0 + math.exp(-u2)) if u2 >= 0.0 else math.exp(u2) / (1.0 + math.exp(u2))

                        d_pred = np.array([u1 - sp0 - 1e-3, u1, u1 + sp2 + 1e-3], dtype=np.float64)
                        d_true = (y_obs - g_old) / dsc
                        err = d_true - d_pred
                        kappa = 0.02
                        grad_d = (
                            np.where(
                                err >= 0.0,
                                -taus * np.minimum(1.0, err / kappa),
                                (1.0 - taus) * np.minimum(1.0, -err / kappa),
                            )
                            * lw_norm
                            / 3.0
                        )
                        grad_u = np.clip(
                            np.array([-grad_d[0] * sig0, grad_d[0] + grad_d[1] + grad_d[2], grad_d[2] * sig2]),
                            -1.0,
                            1.0,
                        )
                        lr_w = self.head_lr / max(1.0, 1.0 + float(f_old @ f_old))
                        lr_b = 0.60 * self.head_lr
                        mu = self.anchor_mu
                        w_cur[sl] = (1.0 - lr_w * mu) * w_cur[sl] + (lr_w * mu) * self.w0[sl] - lr_w * grad_u[:, None] * f_old[None, :]
                        b_cur[sl] = (1.0 - lr_b * 0.25 * mu) * b_cur[sl] + (lr_b * 0.25 * mu) * self.b0[sl] - lr_b * grad_u
                        n_updates += 1

                # 2. Predict causally at `cur_ns`
                f_now = feat_all[row_i]
                g_now = float(last_all[row_i])
                gw = float(gate_all[row_i])

                qd_c = _raw_to_noncrossing_3q_np((f_now @ w_cur.T + b_cur).reshape(1, n_h, 3))[0]
                qc_mgdl = np.clip(g_now + qd_c * dscales[:, None], 20.0, 600.0)
                lo_c = np.clip(qc_mgdl[:, 0] - cqr_lo, 20.0, qc_mgdl[:, 1])
                hi_c = np.clip(qc_mgdl[:, 2] + cqr_hi, qc_mgdl[:, 1], 600.0)

                if gw > 1e-5 and int(row_i) in qf_map:
                    qf_mgdl = qf_map[int(row_i)]
                    lo_f = np.clip(qf_mgdl[:, 0] - self.gated_v2.fault_cqr_lo, 20.0, qf_mgdl[:, 1])
                    hi_f = np.clip(qf_mgdl[:, 2] + self.gated_v2.fault_cqr_hi, qf_mgdl[:, 1], 600.0)
                    q_fin = (1.0 - gw) * qc_mgdl + gw * qf_mgdl
                    lo_fin = (1.0 - gw) * lo_c + gw * lo_f
                    hi_fin = (1.0 - gw) * hi_c + gw * hi_f
                else:
                    q_fin = qc_mgdl
                    lo_fin = lo_c
                    hi_fin = hi_c

                q_preds[row_i] = q_fin
                lo90_preds[row_i] = lo_fin
                hi90_preds[row_i] = hi_fin

                for h_i, hor in enumerate(horizons):
                    tgt_ns_h = int(target_ts_by_h[hor][row_i].astype("datetime64[ns]").astype(np.int64))
                    pending[h_i].append((tgt_ns_h, f_now, g_now, float(lo_fin[h_i]), float(hi_fin[h_i]), gw))

        hp = np.stack(
            [MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_preds[:, h_i, :], threshold_mgdl=70.0) for h_i in range(n_h)],
            axis=1,
        )
        return {
            "quantiles_mgdl": q_preds,
            "lower_90": lo90_preds,
            "upper_90": hi90_preds,
            "hypo_prob": hp,
            "updates_applied": n_updates,
            "fault_updates_quarantined": n_quarantined,
        }
